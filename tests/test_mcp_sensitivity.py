"""MCP exposes compute_sensitivity_surface (objective-over-grid) and
run_trade_contribution_analysis (lucky-trade removal; the honest RENAME of the old
mislabeled 'sensitivity'). Tool-level registration + dispatch + read-only access."""
from __future__ import annotations

import pytest

from photontest_mcp.server import PhotonTestMCPServer, TOOL_DEFINITIONS


def test_both_sensitivity_tools_registered():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert {"compute_sensitivity_surface", "run_trade_contribution_analysis"} <= names


def test_sensitivity_tools_are_read_only_not_blocked():
    # both are read-only computations over a STORED OptimizeResult -> must DISPATCH under read_only
    ro = PhotonTestMCPServer(permissions="read_only")
    for tool in ("compute_sensitivity_surface", "run_trade_contribution_analysis"):
        resp = ro.handle_tool_call(tool, {"optimization_id": "missing"})
        assert resp["success"] is False
        assert resp.get("error_type") != "PermissionError"   # not blocked, just unknown id


def test_compute_sensitivity_surface_dispatches(monkeypatch):
    ws = PhotonTestMCPServer(permissions="read_only")
    seen = {}
    def _stub(optimization_id, **k):
        seen.update(optimization_id=optimization_id, **k)
        return {"axes": ["strategy.trend.lookback"],
                "surface": [{"params": {"strategy.trend.lookback": 20}, "objective": 1.3}]}
    ws.session.compute_sensitivity_surface = _stub  # type: ignore[attr-defined]
    resp = ws.handle_tool_call("compute_sensitivity_surface", {"optimization_id": "opt_x"})
    assert resp["success"] is True and seen["optimization_id"] == "opt_x"
    assert resp["result"]["axes"] == ["strategy.trend.lookback"]


def test_run_trade_contribution_analysis_dispatches(monkeypatch):
    ws = PhotonTestMCPServer(permissions="read_only")
    seen = {}
    def _stub(optimization_id, *, top_k=5, **k):
        seen.update(optimization_id=optimization_id, top_k=top_k, **k)
        # objective with the top_k luckiest trades removed, vs the full objective.
        return {"objective_full": 1.30, "objective_ex_top_k": 0.20, "top_k": top_k,
                "fragile": True}
    ws.session.run_trade_contribution_analysis = _stub  # type: ignore[attr-defined]
    resp = ws.handle_tool_call(
        "run_trade_contribution_analysis", {"optimization_id": "opt_x", "top_k": 3})
    assert resp["success"] is True
    assert seen["top_k"] == 3 and resp["result"]["fragile"] is True


def test_old_mislabeled_sensitivity_name_is_gone_or_aliased():
    # the old conflated 'run_sensitivity_analysis' must NOT exist as a fresh tool;
    # if kept at all it is a deprecated alias to run_trade_contribution_analysis.
    names = {t["name"] for t in TOOL_DEFINITIONS}
    if "run_sensitivity_analysis" in names:
        wf = next(t for t in TOOL_DEFINITIONS if t["name"] == "run_sensitivity_analysis")
        assert "deprecated" in wf["description"].lower()
        assert "trade_contribution" in wf["description"].lower()
