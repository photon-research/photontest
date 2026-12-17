"""P3-D4: the portfolio/param adapter that bridges a PortfolioConfig to the headless research
optimizers (the missing piece for research-grade run_optimize / run_walk_forward_optimize).

Covers: build-fn (engine-option overrides merged, strategies fresh per call, non-engine keys
rejected), param-space pre-validation, JSON-safe serialization of OptimizeResult/WFOResult, a full
PortfolioConfig->optimize_portfolio->serialize chain on a monkeypatched engine, and a real-engine
smoke test on synthetic data.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.research import optimizer as OPT
from photontest.research import portfolio_adapter as PA


# ----------------------------------------------------------------- fixtures

def _portfolio(qty=0.5, engine_options=None):
    return PortfolioConfig(
        name="t",
        strategies=[StrategyConfig(
            name="m", side="long",
            entry_setup="C > MA(C, 3)", exit_rule="bars_held >= 999",
            max_positions=1, qty_type="percent", quantity=qty, indicators=["ma"],
        )],
        initial_capital=100_000.0,
        engine_options=engine_options or {},
    )


def _uptrend_df(n=40):
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for i, d in enumerate(dates):
        px = 100.0 + i * 1.0
        idx.append((d, "AAA"))
        data["O"].append(px - 0.2); data["H"].append(px + 0.5)
        data["L"].append(px - 0.5); data["C"].append(px); data["V"].append(1000.0)
    return pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])).sort_index()


# ----------------------------------------------------------------- build fn

def test_build_fn_merges_engine_option_overrides():
    build = PA.make_build_fn(_portfolio(engine_options={"liquidate_on_end": True}))
    strategies, opts = build({"slippage_bps": 10.0})
    assert len(strategies) == 1
    assert getattr(strategies[0], "name", None) == "m"
    assert opts["slippage_bps"] == 10.0
    assert opts["liquidate_on_end"] is True   # base option preserved


def test_build_fn_rebuilds_fresh_strategies_each_call():
    build = PA.make_build_fn(_portfolio())
    s1, _ = build({})
    s2, _ = build({})
    assert s1 is not s2 and s1[0] is not s2[0]   # no shared mutable strategy objects across trials


def test_candidate_identity_ignores_setup_controls_copied_from_base_options():
    portfolio = _portfolio()
    plain = PA.make_build_fn(portfolio)({})
    controls = {"parallel_indicators": True, "max_workers": 4, "setup_memory_fraction": 1}
    selected = PA.make_build_fn(portfolio, base_engine_options=controls)({})
    assert selected.executed_run_identity == plain.executed_run_identity
    assert selected.options == {**controls, "core": "rust"}  # research builds default to the Rust core
    assert portfolio.engine_options == {}


def test_build_fn_rejects_non_engine_key():
    build = PA.make_build_fn(_portfolio())
    with pytest.raises(ValueError, match="not a Photon engine option"):
        build({"max_positions": 5})   # strategy attr, not an engine option


def test_build_fn_empty_portfolio_raises():
    with pytest.raises(ValueError, match="no strategies"):
        PA.make_build_fn(PortfolioConfig(name="empty", strategies=[]))


# ----------------------------------------------------------------- validate_param_space

def test_validate_param_space_accepts_valid():
    assert PA.validate_param_space({"slippage_bps": [0, 10, 50]}) == []


def test_validate_param_space_rejects_empty():
    with pytest.raises(ValueError, match="non-empty dict"):
        PA.validate_param_space({})


def test_validate_param_space_rejects_non_engine_key():
    with pytest.raises(ValueError, match="not a Photon engine option"):
        PA.validate_param_space({"initial_capital": [1000, 2000]})


def test_validate_param_space_rejects_bad_shape():
    with pytest.raises(ValueError, match="non-empty list"):
        PA.validate_param_space({"slippage_bps": 10})   # scalar, not a list


def test_validate_param_space_random_range_tuple_ok():
    assert PA.validate_param_space({"slippage_bps": (0.0, 50.0)}, method="random") == []


# ----------------------------------------------------------------- serialization

def _fake_optimize_result():
    trials = [
        OPT.Trial(0, {"slippage_bps": 0}, 110.0, {"Sharpe": 1.2, "TotalReturnPct": 10.0}, "ok"),
        OPT.Trial(1, {"slippage_bps": 10}, 105.0, {"Sharpe": 0.9}, "ok"),
        OPT.Trial(2, {"slippage_bps": 50}, None, {}, "empty"),
        OPT.Trial(3, {"slippage_bps": 99}, None, {}, "error", "boom"),
    ]
    return OPT.OptimizeResult(best=trials[0], trials=trials, n_trials=4,
                              direction="max", method="grid", seed=0)


def test_serialize_optimize_result_is_json_safe_and_ranked():
    out = PA.serialize_optimize_result(_fake_optimize_result(), top_n=10)
    json.dumps(out)  # must not raise
    assert out["best"]["config"]["slippage_bps"] == 0
    assert out["best"]["metrics"]["Sharpe"] == 1.2
    assert out["status_counts"] == {"ok": 2, "empty": 1, "error": 1}
    # top_trials ranked by objective desc (max), only ok trials with an objective
    assert [t["objective"] for t in out["top_trials"]] == [110.0, 105.0]


def test_serialize_optimize_result_coerces_nonfinite():
    trials = [OPT.Trial(0, {"x": float("inf")}, float("nan"), {"M": np.float64(3.0)}, "ok")]
    res = OPT.OptimizeResult(best=None, trials=trials, n_trials=1, direction="max", method="grid", seed=0)
    out = PA.serialize_optimize_result(res)
    json.dumps(out)
    assert out["best"] is None


def test_serialize_wfo_result_is_json_safe():
    from photontest.research.walk_forward import WFOResult, WFOWindow
    w = WFOWindow(
        index=1, is_date_range=(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10")),
        oos_date_range=(pd.Timestamp("2024-01-11"), pd.Timestamp("2024-01-20")),
        best_config={"slippage_bps": 0}, is_objective=1.5, n_is_trials=3,
        oos_equity=[100.0, 101.0, 103.0], oos_dates=[pd.Timestamp("2024-01-11")],
        oos_return=0.03, status="ok",
    )
    res = WFOResult(windows=[w], param_history=[{"slippage_bps": 0}],
                    oos_equity=[100.0, 101.0, 103.0],
                    oos_dates=[pd.Timestamp("2024-01-11")], n_windows=1, anchored=True)
    out = PA.serialize_wfo_result(res)
    json.dumps(out)
    assert out["n_ok_windows"] == 1
    assert out["windows"][0]["best_config"]["slippage_bps"] == 0
    assert abs(out["oos_return_mean"] - 0.03) < 1e-9
    assert out["oos_positive_window_ratio"] == 1.0


# ----------------------------------------------------------------- full chain (monkeypatched engine)

def test_optimize_portfolio_full_chain_monkeypatched(monkeypatch):
    # The engine result is a deterministic function of the swept engine option, so the whole chain
    # (PortfolioConfig -> build fn -> optimize -> best selection) is exercised without real data.
    def fake(strategies, cache, initial_capital, options=None):
        sl = float((options or {}).get("slippage_bps", 0.0))
        fe = 100.0 - sl  # lower slippage => higher final equity
        return {"name": "PORTFOLIO", "equity_curve": [100.0, fe], "final_equity": fe,
                "initial_capital": 100.0, "trades": []}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    res = PA.optimize_portfolio(
        _portfolio(), _uptrend_df(), {"slippage_bps": [0.0, 10.0, 50.0]},
        objective=lambda m, r: r.get("final_equity"), method="grid", direction="max",
    )
    assert res.n_trials == 3
    assert all(t.status == "ok" for t in res.trials)
    assert res.best.config["slippage_bps"] == 0.0   # lowest slippage wins
    out = PA.serialize_optimize_result(res)
    json.dumps(out)
    assert out["best"]["config"]["slippage_bps"] == 0.0


# ----------------------------------------------------------------- real engine smoke

def test_optimize_portfolio_real_engine_smoke():
    res = PA.optimize_portfolio(
        _portfolio(qty=0.9, engine_options={"liquidate_on_end": True}),
        _uptrend_df(), {"slippage_bps": [0.0, 10.0, 50.0]},
        objective=lambda m, r: r.get("final_equity"), method="grid", direction="max",
    )
    assert res.n_trials == 3
    assert all(t.status == "ok" for t in res.trials), [t.error for t in res.trials]
    assert res.best is not None
    # Lower slippage cannot produce a worse held-long result; on ties the first (0) is chosen.
    assert res.best.config["slippage_bps"] == 0.0


def test_walk_forward_optimize_portfolio_real_engine_smoke():
    res = PA.walk_forward_optimize_portfolio(
        _portfolio(qty=0.9, engine_options={"liquidate_on_end": True}),
        _uptrend_df(60), {"slippage_bps": [0.0, 50.0]},
        objective=lambda m, r: r.get("final_equity"), method="grid",
        n_windows=2, warmup_bars=3,
    )
    assert res.n_windows == 2
    out = PA.serialize_wfo_result(res)
    json.dumps(out)
    assert len(out["windows"]) == 2
    # §5.1: the serializer carries the full IS/OOS metric blocks + per-window WFE + mean WFE,
    # not just the objective, so IS-vs-OOS degradation is auditable from the payload.
    assert "mean_wfe" in out
    for w in out["windows"]:
        assert "is_metrics" in w and "oos_metrics" in w and "wfe" in w
        if w["status"] == "ok":
            assert isinstance(w["is_metrics"], dict) and "Sharpe" in w["is_metrics"]
            assert isinstance(w["oos_metrics"], dict) and "Sharpe" in w["oos_metrics"]


# ----------------------------------------------------------------- AgentSession end-to-end

def _session():
    from photontest_mcp.server import PhotonTestMCPServer
    return PhotonTestMCPServer(permissions="write_safe").session


def test_session_run_optimize_end_to_end(monkeypatch):
    sess = _session()
    cfg = _portfolio(qty=0.9, engine_options={"liquidate_on_end": True})
    monkeypatch.setattr(sess._portfolio_store, "get", lambda name: cfg if name == "t" else None)
    monkeypatch.setattr(sess, "_load_portfolio_df", lambda *a, **k: (_uptrend_df(), None))

    out = sess.run_optimize("t", {"slippage_bps": [0.0, 10.0, 50.0]}, objective="final_equity")
    assert "error" not in out, out
    json.dumps(out)
    assert out["portfolio"] == "t" and out["objective"] == "final_equity"
    assert out["best"]["config"]["slippage_bps"] == 0.0
    assert out["n_trials"] == 3


def test_session_run_optimize_portfolio_not_found(monkeypatch):
    sess = _session()
    monkeypatch.setattr(sess._portfolio_store, "get", lambda name: None)
    out = sess.run_optimize("missing", {"slippage_bps": [0.0]})
    assert "not found" in out["error"].lower()


def test_session_run_optimize_invalid_param_space(monkeypatch):
    sess = _session()
    cfg = _portfolio()
    monkeypatch.setattr(sess._portfolio_store, "get", lambda name: cfg)
    # max_positions is a strategy attr, not an engine option => rejected before any data load.
    out = sess.run_optimize("t", {"max_positions": [3, 5]})
    assert "Invalid param_space" in out["error"]


def test_session_run_walk_forward_optimize_end_to_end(monkeypatch):
    sess = _session()
    cfg = _portfolio(qty=0.9, engine_options={"liquidate_on_end": True})
    monkeypatch.setattr(sess._portfolio_store, "get", lambda name: cfg)
    monkeypatch.setattr(sess, "_load_portfolio_df", lambda *a, **k: (_uptrend_df(60), None))

    out = sess.run_walk_forward_optimize(
        "t", {"slippage_bps": [0.0, 50.0]}, objective="final_equity", n_windows=2, warmup_bars=3,
    )
    assert "error" not in out, out
    json.dumps(out)
    assert out["n_windows"] == 2 and len(out["windows"]) == 2


def test_wfo_downsampling_preserves_final_mark_and_total_return():
    from photontest.research.walk_forward import WFOResult, WFOWindow

    window = WFOWindow(index=0, is_date_range=('a', 'b'), oos_date_range=('c', 'd'),
        best_config={}, is_objective=1.0, n_is_trials=1,
        oos_equity=[100.0, 250.0], oos_dates=['c', 'd'], oos_return=1.5,
        status='ok', oos_opening_equity=100.0)
    result = WFOResult(windows=[window], param_history=[{}],
        oos_equity=[100.0] * 2001 + [250.0], oos_dates=[], n_windows=1,
        anchored=True, aggregate_opening_equity=100.0)
    serialized = PA.serialize_wfo_result(result)
    assert len(serialized['oos_equity']) <= 2000
    assert serialized['oos_equity'][-1] == 250.0
    assert serialized['oos_total_return'] == 1.5
    assert serialized['windows'][0]['oos_opening_equity'] == 100.0


# ----------------------------------------------------------------- sealed holdout (shared API)

def _last_bar_seen(monkeypatch):
    seen = []

    def fake(strategies, cache, initial_capital, options=None):
        seen.append(pd.Timestamp(cache.all_dates[-1]))
        return {"name": "PORTFOLIO", "equity_curve": [100.0, 100.0], "final_equity": 100.0,
                "initial_capital": 100.0, "trades": []}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    return seen


def test_optimize_portfolio_holdout_start_clips_the_sample(monkeypatch):
    seen = _last_bar_seen(monkeypatch)
    PA.optimize_portfolio(_portfolio(), _uptrend_df(), {"slippage_bps": [0.0]},
                          objective=lambda m, r: r.get("final_equity"),
                          holdout_start="2024-01-21")
    assert seen == [pd.Timestamp("2024-01-20")]


def test_optimize_portfolio_holdout_needs_a_dataframe():
    from photontest.shared_cache import SharedDataCache

    with pytest.raises(ValueError, match="holdout_start"):
        PA.optimize_portfolio(_portfolio(), SharedDataCache.from_df(_uptrend_df()),
                              {"slippage_bps": [0.0]}, objective=lambda m, r: 0.0,
                              holdout_start="2024-01-21")


def test_walk_forward_portfolio_holdout_start_clips_every_window(monkeypatch):
    from photontest.research import walk_forward as WF

    frames = []
    real = WF.walk_forward_optimize

    def spy(build, df, *args, **kwargs):
        frames.append(df)
        return real(build, df, *args, **kwargs)

    monkeypatch.setattr(PA, "walk_forward_optimize", spy)
    PA.walk_forward_optimize_portfolio(
        _portfolio(qty=0.9, engine_options={"liquidate_on_end": True}), _uptrend_df(60),
        {"slippage_bps": [0.0]}, objective=lambda m, r: r.get("final_equity"),
        n_windows=2, warmup_bars=3, holdout_start="2024-02-10",
    )
    assert frames[0].index.get_level_values(0).max() == pd.Timestamp("2024-02-09")


def test_optimize_portfolio_opening_is_logged_once(tmp_path, monkeypatch):
    seen = _last_bar_seen(monkeypatch)
    kwargs = dict(objective=lambda m, r: 0.0, holdout_start="2024-01-21", holdout_key="fam",
                  registry_path=tmp_path / "reg.sqlite")
    PA.optimize_portfolio(_portfolio(), _uptrend_df(), {"slippage_bps": [0.0]},
                          open_holdout="final look", **kwargs)
    assert seen == [pd.Timestamp("2024-02-09")]        # full range on an opening
    with pytest.raises(ValueError, match="already opened"):
        PA.optimize_portfolio(_portfolio(), _uptrend_df(), {"slippage_bps": [0.0]},
                              open_holdout="peek", **kwargs)
    PA.optimize_portfolio(_portfolio(), _uptrend_df(), {"slippage_bps": [0.0]},
                          open_holdout="peek", reopen=True, **kwargs)
    from photontest.research.trial_registry import TrialRegistry

    registry = TrialRegistry(tmp_path / "reg.sqlite")
    assert [row["reason"] for row in registry.holdout_opens("fam")] == ["final look", "peek"]
    registry.close()


@pytest.mark.parametrize("field", ["holdout_start", "open_holdout", "reopen"])
def test_portfolio_dict_with_holdout_fields_is_refused(field):
    # An unversioned dict used to drop unknown keys, so a holdout set here silently ran full range.
    with pytest.raises(ValueError, match=field):
        PortfolioConfig.from_dict({"name": "t", "strategies": [], field: "2024-01-21"})
