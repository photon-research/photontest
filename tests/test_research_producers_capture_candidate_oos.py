"""R1.2b: thread candidate-OOS capture through the FIRST-CLASS producers.

The core ``walk_forward_optimize(capture_candidate_oos=True)`` /
``cross_validated_optimize(capture_candidate_returns=True)`` (R1.2/P1.5b) already capture the
candidate x period OOS matrix the overfit gate needs for honest RC/SPA/PBO (and the R1.2 DSR). But
the first-class producers (the portfolio adapter, AgentSession, MCP tool) did NOT pass the flag, so
every gate verdict downstream of them reported PBO/RC/SPA as ``insufficient_data`` BY CONSTRUCTION —
even though MCP advertises those stats.

This covers: each producer surface exposes/enables the capture flag and threads it to the core so
the captured matrix is present when ON, and ABSENT (=> gate reports unavailable, explicit, not
silently missing) when OFF (opt-in default, standard path unchanged)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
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


def _uptrend_df(n=60):
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for i, d in enumerate(dates):
        px = 100.0 + i * 1.0
        idx.append((d, "AAA"))
        data["O"].append(px - 0.2); data["H"].append(px + 0.5)
        data["L"].append(px - 0.5); data["C"].append(px); data["V"].append(1000.0)
    return pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])).sort_index()


_FINAL_EQ = lambda m, r: r.get("final_equity")


# ----------------------------------------------------------------- adapter: WFO

def test_wfo_portfolio_threads_capture_candidate_oos():
    res = PA.walk_forward_optimize_portfolio(
        _portfolio(qty=0.9, engine_options={"liquidate_on_end": True}),
        _uptrend_df(60), {"slippage_bps": [0.0, 25.0, 50.0]},
        objective=_FINAL_EQ, method="grid", n_windows=3, warmup_bars=3,
        capture_candidate_oos=True,
    )
    cm = res.candidate_oos_returns
    assert cm is not None and cm.get("matrix"), "adapter must thread capture to the core WFO"
    M = np.asarray(cm["matrix"], dtype=np.float64)
    assert M.ndim == 2 and M.shape[1] == 3, "one column per searched candidate config"


def test_wfo_portfolio_default_does_not_capture():
    res = PA.walk_forward_optimize_portfolio(
        _portfolio(qty=0.9, engine_options={"liquidate_on_end": True}),
        _uptrend_df(60), {"slippage_bps": [0.0, 50.0]},
        objective=_FINAL_EQ, method="grid", n_windows=3, warmup_bars=3,
    )
    assert res.candidate_oos_returns is None, "capture must be opt-in (default off)"


# ----------------------------------------------------------------- adapter: CV

def test_cv_portfolio_threads_capture_candidate_returns():
    res = PA.cross_validated_optimize_portfolio(
        _portfolio(qty=0.9, engine_options={"liquidate_on_end": True}),
        _uptrend_df(60), {"slippage_bps": [0.0, 25.0, 50.0]},
        objective=_FINAL_EQ, method="grid", n_splits=4,
        capture_candidate_returns=True,
    )
    assert all(getattr(s, "fold_returns", None) for s in res.scored), \
        "adapter must thread capture to the core CV"


def test_cv_portfolio_default_does_not_capture():
    res = PA.cross_validated_optimize_portfolio(
        _portfolio(qty=0.9, engine_options={"liquidate_on_end": True}),
        _uptrend_df(60), {"slippage_bps": [0.0, 50.0]},
        objective=_FINAL_EQ, method="grid", n_splits=4,
    )
    assert all(getattr(s, "fold_returns", None) is None for s in res.scored), \
        "capture must be opt-in (default off)"


# ----------------------------------------------------------------- AgentSession

def _session():
    from photontest_mcp.server import PhotonTestMCPServer
    return PhotonTestMCPServer(permissions="write_safe").session


def test_agent_wfo_threads_capture_candidate_oos(monkeypatch):
    sess = _session()
    cfg = _portfolio(qty=0.9, engine_options={"liquidate_on_end": True})
    monkeypatch.setattr(sess._portfolio_store, "get", lambda name: cfg if name == "t" else None)
    monkeypatch.setattr(sess, "_load_portfolio_df", lambda *a, **k: (_uptrend_df(60), None))
    out = sess.run_walk_forward_optimize(
        "t", {"slippage_bps": [0.0, 25.0, 50.0]}, objective="Sharpe",
        n_windows=3, warmup_bars=3, max_trials=50,
        capture_candidate_oos=True,
    )
    assert "error" not in out, out
    # the stored WFOResult (consumed by run_overfitting_gate(wfo_id=...)) must carry the matrix
    res = sess._optimize_cache.get(out["wfo_id"])
    assert res.candidate_oos_returns is not None and res.candidate_oos_returns.get("matrix")


def test_agent_wfo_default_does_not_capture(monkeypatch):
    sess = _session()
    cfg = _portfolio(qty=0.9, engine_options={"liquidate_on_end": True})
    monkeypatch.setattr(sess._portfolio_store, "get", lambda name: cfg if name == "t" else None)
    monkeypatch.setattr(sess, "_load_portfolio_df", lambda *a, **k: (_uptrend_df(60), None))
    out = sess.run_walk_forward_optimize(
        "t", {"slippage_bps": [0.0, 50.0]}, objective="Sharpe",
        n_windows=3, warmup_bars=3, max_trials=50,
    )
    assert "error" not in out, out
    res = sess._optimize_cache.get(out["wfo_id"])
    assert res.candidate_oos_returns is None, "agent WFO capture must be opt-in (default off)"


def test_agent_cv_threads_capture_candidate_returns(monkeypatch):
    sess = _session()
    cfg = _portfolio(qty=0.9, engine_options={"liquidate_on_end": True})
    monkeypatch.setattr(sess._portfolio_store, "get", lambda name: cfg if name == "t" else None)
    monkeypatch.setattr(sess, "_load_portfolio_df", lambda *a, **k: (_uptrend_df(60), None))
    out = sess.run_cv_optimize(
        "t", {"slippage_bps": [0.0, 25.0, 50.0]}, objective="Sharpe",
        n_splits=4, max_trials=50,
        capture_candidate_returns=True,
    )
    assert "error" not in out, out
    # the stored CVOptimizeResult (so the overfit gate can build the candidate matrix) carries the
    # per-fold OOS return series on every scored config
    res = sess._optimize_cache.get(out["cv_id"])
    assert all(getattr(s, "fold_returns", None) for s in res.scored)


def test_agent_cv_default_does_not_capture(monkeypatch):
    sess = _session()
    cfg = _portfolio(qty=0.9, engine_options={"liquidate_on_end": True})
    monkeypatch.setattr(sess._portfolio_store, "get", lambda name: cfg if name == "t" else None)
    monkeypatch.setattr(sess, "_load_portfolio_df", lambda *a, **k: (_uptrend_df(60), None))
    out = sess.run_cv_optimize(
        "t", {"slippage_bps": [0.0, 50.0]}, objective="Sharpe",
        n_splits=4, max_trials=50,
    )
    assert "error" not in out, out
    res = sess._optimize_cache.get(out["cv_id"])
    assert all(getattr(s, "fold_returns", None) is None for s in res.scored), \
        "agent CV capture must be opt-in (default off)"


# ----------------------------------------------------------------- MCP tool surface

def test_mcp_wfo_and_cv_tools_advertise_capture_flag():
    from photontest_mcp.server import TOOL_DEFINITIONS as TOOLS
    by_name = {t["name"]: t for t in TOOLS}
    wfo = by_name["run_walk_forward_optimize"]["parameters"]["properties"]
    cv = by_name["run_cv_optimize"]["parameters"]["properties"]
    assert "capture_candidate_oos" in wfo, "MCP WFO tool must advertise capture_candidate_oos"
    assert wfo["capture_candidate_oos"]["type"] == "boolean"
    assert wfo["capture_candidate_oos"].get("default") is False
    assert "capture_candidate_returns" in cv, "MCP CV tool must advertise capture_candidate_returns"
    assert cv["capture_candidate_returns"]["type"] == "boolean"
    assert cv["capture_candidate_returns"].get("default") is False


def test_mcp_wfo_dispatch_threads_capture(monkeypatch):
    from photontest_mcp.server import PhotonTestMCPServer
    srv = PhotonTestMCPServer(permissions="write_safe")
    seen = {}

    def _fake(portfolio_name, param_space, **kw):
        seen.update(kw)
        return {"ok": True}

    monkeypatch.setattr(srv.session, "run_walk_forward_optimize", _fake)
    srv._dispatch("run_walk_forward_optimize",
                  {"portfolio_name": "t", "param_space": {"slippage_bps": [0.0, 1.0]},
                   "capture_candidate_oos": True})
    assert seen.get("capture_candidate_oos") is True
    # default omitted => False (opt-in), never silently on
    seen.clear()
    srv._dispatch("run_walk_forward_optimize",
                  {"portfolio_name": "t", "param_space": {"slippage_bps": [0.0, 1.0]}})
    assert seen.get("capture_candidate_oos") is False


def test_mcp_cv_dispatch_threads_capture(monkeypatch):
    from photontest_mcp.server import PhotonTestMCPServer
    srv = PhotonTestMCPServer(permissions="write_safe")
    seen = {}

    def _fake(portfolio_name, param_space, **kw):
        seen.update(kw)
        return {"ok": True}

    monkeypatch.setattr(srv.session, "run_cv_optimize", _fake)
    srv._dispatch("run_cv_optimize",
                  {"portfolio_name": "t", "param_space": {"slippage_bps": [0.0, 1.0]},
                   "capture_candidate_returns": True})
    assert seen.get("capture_candidate_returns") is True
    seen.clear()
    srv._dispatch("run_cv_optimize",
                  {"portfolio_name": "t", "param_space": {"slippage_bps": [0.0, 1.0]}})
    assert seen.get("capture_candidate_returns") is False
