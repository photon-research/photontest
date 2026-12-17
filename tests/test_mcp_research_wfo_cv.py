"""MCP exposes run_cv_optimize and the relabeled run_rolling_oos_test (alias preserved)."""
from __future__ import annotations

from photontest_mcp.server import PhotonTestMCPServer, TOOL_DEFINITIONS


def test_run_cv_optimize_dispatches_write_safe():
    ws = PhotonTestMCPServer(permissions="write_safe")
    seen = {}
    def _stub(portfolio_name, param_space, **k):
        seen.update(portfolio_name=portfolio_name, param_space=param_space, **k)
        return {"best_config": {"engine.slippage_bps": 0}, "n_splits": 4}
    ws.session.run_cv_optimize = _stub  # type: ignore[attr-defined]
    resp = ws.handle_tool_call("run_cv_optimize", {
        "portfolio_name": "p", "param_space": {"engine.slippage_bps": [0, 10]}, "n_splits": 4})
    assert resp["success"] is True and seen["portfolio_name"] == "p"


def test_run_cv_optimize_blocked_read_only():
    ro = PhotonTestMCPServer(permissions="read_only")
    blocked = ro.handle_tool_call("run_cv_optimize", {
        "portfolio_name": "p", "param_space": {"engine.slippage_bps": [0]}})
    assert blocked["success"] is False and blocked["error_type"] == "PermissionError"


def test_rolling_oos_test_replaces_walk_forward_label():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert "run_rolling_oos_test" in names
    wf = next((t for t in TOOL_DEFINITIONS if t["name"] == "run_rolling_oos_test"), None)
    assert "fixed parameter" in wf["description"].lower()  # honest relabel


def test_walk_forward_optimize_produces_resolvable_wfo_id(monkeypatch):
    # Issue 2 (spec line 794): run_overfitting_gate(wfo_id=...) is the durable OOS side of the DUAL
    # API, but it is UNREACHABLE unless a producer stores a WFOResult under a wfo_id. Exercise the
    # full producer->consumer path on the REAL engine: run_walk_forward_optimize must return a wfo_id
    # whose stored WFOResult run_overfitting_gate resolves to a REAL OOS-scoped gate (not "unknown").
    import pandas as pd
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.portfolio_store import get_portfolio_store
    import photontest_agent.session as SESSION

    store = get_portfolio_store()
    store.save(PortfolioConfig(
        name="wfo_e2e", initial_capital=100_000.0, engine_options={"liquidate_on_end": True},
        strategies=[StrategyConfig(
            name="m", side="long", entry_setup="C > MA(C, 3)", exit_rule="bars_held >= 999",
            max_positions=1, qty_type="percent", quantity=0.9, indicators=["ma"])]))

    # Real synthetic uptrend so the real engine produces non-trivial OOS equity across windows.
    dates = pd.date_range("2024-01-01", periods=90, freq="D")
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for i, d in enumerate(dates):
        px = 100.0 + i * 1.0
        idx.append((d, "AAA"))
        data["O"].append(px - 0.2); data["H"].append(px + 0.5)
        data["L"].append(px - 0.5); data["C"].append(px); data["V"].append(1000.0)
    df = pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])).sort_index()
    monkeypatch.setattr(SESSION.AgentSession, "_load_portfolio_df",
                        lambda self, *a, **k: (df, None))

    ws = PhotonTestMCPServer(permissions="write_safe")
    out = ws.handle_tool_call("run_walk_forward_optimize", {
        "portfolio_name": "wfo_e2e",
        "param_space": {"slippage_bps": [0.0, 50.0]},
        "objective": "final_equity", "n_windows": 2, "warmup_bars": 3})
    assert out["success"] is True, out
    wfo_id = out["result"].get("wfo_id")
    assert isinstance(wfo_id, str) and wfo_id, out["result"]

    g = ws.handle_tool_call("run_overfitting_gate", {"wfo_id": wfo_id})
    assert g["success"] is True, g
    assert g["result"]["wfo_id"] == wfo_id
    assert g["result"]["scope"] == "oos"   # WFOResult dispatches to the OOS-honest path


def test_overfitting_gate_unknown_wfo_id_errors():
    ws = PhotonTestMCPServer(permissions="write_safe")
    g = ws.handle_tool_call("run_overfitting_gate", {"wfo_id": "wfo_does_not_exist"})
    assert g["success"] is False
    assert "wfo_id" in str(g.get("error", "")).lower()
