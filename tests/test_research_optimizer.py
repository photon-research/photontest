"""P3-D1: headless optimizer (photontest.research.optimizer).

One real-engine end-to-end test (grid finds the known optimum on a synthetic uptrend) + fast
monkeypatched-engine tests for the optimizer machinery: single shared cache reused across all
evals, every trial recorded (ok/empty/error), best-selection + direction, grid max_trials cap+warn,
and random-search determinism.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.research import optimizer as OPT
from photontest.research.optimizer import optimize, Trial, OptimizeResult


# ----------------------- real-engine end-to-end -----------------------

def _uptrend_cache(n=40):
    from photontest.shared_cache import SharedDataCache
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    idx, data = [], {"open": [], "high": [], "low": [], "close": [], "volume": []}
    for i, d in enumerate(dates):
        px = 100.0 + i * 1.0  # strict uptrend
        idx.append((d, "AAA"))
        data["open"].append(px - 0.2); data["high"].append(px + 0.5)
        data["low"].append(px - 0.5); data["close"].append(px); data["volume"].append(1000.0)
    df = pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])).sort_index()
    df = df.rename(columns={"open": "O", "high": "H", "low": "L", "close": "C", "volume": "V"})
    return SharedDataCache.from_df(df, dtype="float32")


def test_grid_finds_known_optimum_real_engine():
    from photontest.advanced_strategy import AdvancedStrategy
    cache = _uptrend_cache()

    def build(cfg):
        s = AdvancedStrategy(name="m", side="long", entry_setup="C > MA(C, 3)",
                             exit_rule="bars_held >= 999", max_positions=1,
                             qty_type="percent", quantity=cfg["q"])
        return [s], {"liquidate_on_end": True}

    # On a held long in an uptrend, larger deployed fraction => larger final equity => optimum = max q.
    res = optimize(build, cache, {"q": [0.1, 0.4, 0.9]},
                   objective=lambda m, r: r.get("final_equity"), method="grid", direction="max")
    assert res.n_trials == 3
    assert all(t.status == "ok" for t in res.trials)
    assert res.best is not None and res.best.config["q"] == 0.9
    # monotonic: bigger q strictly larger final equity
    by_q = {t.config["q"]: t.objective for t in res.trials}
    assert by_q[0.9] > by_q[0.4] > by_q[0.1]


# ----------------------- monkeypatched-engine machinery -----------------------

def _patch_engine(monkeypatch, fn):
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fn)


def _result_from_q(q):
    return {"equity_curve": [100.0, 100.0 + q], "final_equity": 100.0 + q,
            "initial_capital": 100.0, "trades": []}


def test_single_cache_reused_across_all_evals(monkeypatch):
    seen_cache_ids = []

    def fake(strategies, cache, initial_capital, options=None):
        seen_cache_ids.append(id(cache))
        return _result_from_q(float(strategies[0]["q"]))

    _patch_engine(monkeypatch, fake)
    cache = object()  # sentinel; the optimizer must pass THIS same object to every eval
    res = optimize(lambda cfg: ([{"q": cfg["q"]}], {}), cache, {"q": [0.1, 0.5, 0.9]},
                   objective=lambda m, r: r["final_equity"])
    assert len(seen_cache_ids) == 3
    assert set(seen_cache_ids) == {id(cache)}  # one cache, reused (no reload/clone per combo)
    assert res.best.config["q"] == 0.9


def test_records_ok_empty_and_error_trials(monkeypatch):
    def fake(strategies, cache, initial_capital, options=None):
        q = float(strategies[0]["q"])
        if q == 0.5:
            return {}  # no equity_curve -> "empty"
        return _result_from_q(q)

    def build(cfg):
        if cfg["q"] == 0.9:
            raise RuntimeError("build boom")  # -> "error"
        return [{"q": cfg["q"]}], {}

    _patch_engine(monkeypatch, fake)
    res = optimize(build, object(), {"q": [0.1, 0.5, 0.9]}, objective=lambda m, r: r["final_equity"])
    by = {t.config["q"]: t.status for t in res.trials}
    assert by == {0.1: "ok", 0.5: "empty", 0.9: "error"}
    assert res.trials[2].error and "boom" in res.trials[2].error
    assert res.best.config["q"] == 0.1  # only ok trial with an objective


def test_direction_min(monkeypatch):
    _patch_engine(monkeypatch, lambda s, c, ic, options=None: _result_from_q(float(s[0]["q"])))
    res = optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(), {"q": [0.2, 0.5, 0.9]},
                   objective=lambda m, r: r["final_equity"], direction="min")
    assert res.best.config["q"] == 0.2


def test_grid_truncates_and_warns(monkeypatch):
    _patch_engine(monkeypatch, lambda s, c, ic, options=None: _result_from_q(float(s[0]["q"])))
    with pytest.warns(UserWarning, match="truncating"):
        res = optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(),
                       {"q": [0.1, 0.2, 0.3, 0.4, 0.5]}, objective=lambda m, r: r["final_equity"],
                       max_trials=2)
    assert res.truncated is True and res.n_trials == 2


def test_objective_str_key(monkeypatch):
    # str objective => looked up in the metrics dict; here MetricsCalculator runs on the fake result.
    _patch_engine(monkeypatch, lambda s, c, ic, options=None: _result_from_q(float(s[0]["q"])))
    res = optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(), {"q": [0.5]},
                   objective="final_equity_does_not_exist")
    # unknown metric key => objective None => no best (selection requires a finite objective)
    assert res.trials[0].status == "ok" and res.trials[0].objective is None
    assert res.best is None


def test_optimizer_metrics_use_result_annualization_basis(monkeypatch):
    def result_with_calendar_year(*_args, **_kwargs):
        return {
            "equity_curve": [100.0, 101.0, 102.0],
            "initial_capital": 100.0,
            "final_equity": 102.0,
            "trading_days_per_year": 365,
            "trades": [],
        }

    _patch_engine(monkeypatch, result_with_calendar_year)
    result = optimize(
        lambda cfg: ([{"q": cfg["q"]}], {}),
        object(),
        {"q": [0.5]},
        objective="_years",
    )

    assert result.trials[0].metrics["_years"] == pytest.approx(3 / 365)


@pytest.mark.parametrize("objective", ["sharpe_oos", "legacy_alias_oos"])
def test_ordinary_optimizer_rejects_oos_labeled_objective_before_trials(monkeypatch, objective):
    def should_not_run(*_args, **_kwargs):
        raise AssertionError("optimizer must reject before trial construction")

    _patch_engine(monkeypatch, should_not_run)
    with pytest.raises(ValueError, match=r"cannot end in \*_oos"):
        optimize(
            lambda cfg: ([{"q": cfg["q"]}], {}),
            object(),
            {"q": [0.5]},
            objective=objective,
        )


# ----------------------- pure units -----------------------

def test_random_search_is_deterministic_per_seed():
    space = {"a": (0.0, 1.0), "b": [1, 2, 3]}
    c1 = OPT._random_configs(space, 10, seed=42)
    c2 = OPT._random_configs(space, 10, seed=42)
    c3 = OPT._random_configs(space, 10, seed=7)
    assert c1 == c2 and c1 != c3 and len(c1) == 10
    assert all(0.0 <= cfg["a"] <= 1.0 and cfg["b"] in (1, 2, 3) for cfg in c1)


def test_grid_configs_cartesian_size():
    cfgs = OPT._grid_configs({"a": [1, 2], "b": ["x", "y", "z"]})
    assert len(cfgs) == 6
    assert {"a": 1, "b": "x"} in cfgs and {"a": 2, "b": "z"} in cfgs
