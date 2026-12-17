"""P2.15 — run_walk_forward_optimize / run_cv_optimize forward `param_targets`.

run_optimize already threads `param_targets` (the key->`engine_option`|`strategy_var`
routing override), but the WFO/CV siblings dropped it: the MCP tool SCHEMAS omitted
the field and the session methods did not accept it, so an agent could not optimize a
strategy variable through walk-forward or cross-validation. The research layer
(`walk_forward_optimize_portfolio` / `cross_validated_optimize_portfolio`) already
accepts `param_targets`; this pins the SESSION + MCP wiring end to end.

The discriminator is a BARE param key (`lookback`, no `strategy.` prefix): without an
explicit `param_targets={"lookback": "strategy_var"}` it is rejected as "not a Photon
engine option", so a real result can only appear if `param_targets` is genuinely
forwarded to the research layer.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(
    not Path(__file__).parent.parent.joinpath("photontest/__init__.py").exists(),
    reason="photontest not available",
)


def _save_strategy_var_portfolio(name: str):
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.portfolio_store import get_portfolio_store

    store = get_portfolio_store()
    store.save(PortfolioConfig(
        name=name, initial_capital=100_000.0, engine_options={},
        strategies=[StrategyConfig(
            name="m", side="long",
            entry_setup="C > MA(C, lookback)", exit_rule="bars_held >= 999",
            max_positions=1, qty_type="percent", quantity=0.5,
            indicators=["ma"], vars={"lookback": "20"})]))


def _flat_df(periods: int = 90):
    # WFO/CV take the raw full-history DataFrame (date-sliced per window) and require the canonical
    # single-letter OHLCV contract columns.
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2022-01-03", periods=periods, freq="B"), ["AAA"]],
        names=["date", "symbol"])
    return pd.DataFrame(
        {"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1e6}, index=idx)


def _capture_engine_lookbacks(monkeypatch, seen: set):
    """Patch the optimizer's engine entry-point to record the strategy var the BUILT strategy
    carries — proves param_targets routed the bare key into vars (not engine options), independent
    of var-substitution semantics. Mirrors test_mcp_overfit_gate's proven seam."""
    import numpy as np
    import photontest.research.optimizer as OPT

    def fake_engine(strategies, cache, initial_capital, options=None):
        seen.add(getattr(strategies[0], "vars", {}).get("lookback"))
        eq = (100_000.0 * np.cumprod(1.0 + np.full(40, 0.0003))).tolist()
        return {"equity_curve": [100_000.0] + eq, "final_equity": eq[-1],
                "initial_capital": 100_000.0, "trades": []}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake_engine)


# ---- MCP tool-schema honesty -------------------------------------------------

def test_wfo_and_cv_schemas_expose_param_targets():
    from photontest_mcp.server import TOOL_DEFINITIONS

    for tool in ("run_walk_forward_optimize", "run_cv_optimize"):
        td = next(t for t in TOOL_DEFINITIONS if t["name"] == tool)
        props = td["parameters"]["properties"]
        assert "param_targets" in props, f"{tool} schema must expose param_targets"
        assert props["param_targets"]["type"] == "object"


def test_n_workers_schema_states_real_process_pool():
    # The optimizer spawns a real ProcessPoolExecutor for n_workers>1 (byte-identical
    # to serial). The old schema text ("real process pool is Task 8a; today serial")
    # is now a lie; assert it no longer claims serial-only.
    from photontest_mcp.server import TOOL_DEFINITIONS

    td = next(t for t in TOOL_DEFINITIONS if t["name"] == "run_optimize")
    desc = td["parameters"]["properties"]["n_workers"]["description"].lower()
    assert "today serial" not in desc
    assert "task 8a" not in desc
    assert "process pool" in desc or "processpool" in desc


# ---- session signatures forward param_targets --------------------------------

def test_session_wfo_and_cv_accept_param_targets():
    import inspect

    from photontest_agent.session import AgentSession

    for meth in ("run_walk_forward_optimize", "run_cv_optimize"):
        sig = inspect.signature(getattr(AgentSession, meth))
        assert "param_targets" in sig.parameters, f"{meth} must accept param_targets"


# ---- end-to-end: bare key only routes to the strategy via param_targets ------

def test_mcp_walk_forward_optimize_routes_bare_strategy_var(monkeypatch):
    import photontest_agent.session as SESSION
    from photontest_mcp.server import PhotonTestMCPServer

    _save_strategy_var_portfolio("wfo_pt_e2e")
    monkeypatch.setattr(SESSION.AgentSession, "_load_portfolio_df",
                        lambda self, *a, **k: (_flat_df(), None))
    seen: set = set()
    _capture_engine_lookbacks(monkeypatch, seen)

    ws = PhotonTestMCPServer(permissions="write_safe")
    # Bare `lookback` key: rejected as a non-engine-option UNLESS param_targets routes it.
    out = ws.handle_tool_call("run_walk_forward_optimize", {
        "portfolio_name": "wfo_pt_e2e",
        "param_space": {"lookback": [10, 30]},
        "param_targets": {"lookback": "strategy_var"},
        "objective": "final_equity", "n_windows": 2, "warmup_bars": 3})
    assert out["success"] is True, out
    assert "error" not in out["result"], out["result"]
    assert isinstance(out["result"].get("wfo_id"), str) and out["result"]["wfo_id"]
    # The override re-routed the bare key into the strategy's vars (string-coerced).
    assert seen == {"10", "30"}, seen


def test_mcp_cv_optimize_routes_bare_strategy_var(monkeypatch):
    import photontest_agent.session as SESSION
    from photontest_mcp.server import PhotonTestMCPServer

    _save_strategy_var_portfolio("cv_pt_e2e")
    monkeypatch.setattr(SESSION.AgentSession, "_load_portfolio_df",
                        lambda self, *a, **k: (_flat_df(), None))
    seen: set = set()
    _capture_engine_lookbacks(monkeypatch, seen)

    ws = PhotonTestMCPServer(permissions="write_safe")
    out = ws.handle_tool_call("run_cv_optimize", {
        "portfolio_name": "cv_pt_e2e",
        "param_space": {"lookback": [10, 30]},
        "param_targets": {"lookback": "strategy_var"},
        "objective": "final_equity", "n_splits": 2})
    assert out["success"] is True, out
    assert "error" not in out["result"], out["result"]
    assert "best_config" in out["result"], out["result"]
    assert seen == {"10", "30"}, seen


def test_cv_optimize_bare_key_rejected_without_param_targets(monkeypatch):
    # Negative control: the SAME bare key WITHOUT param_targets must NOT route to the
    # strategy (it is an engine-option key that does not exist), so the bare-key path
    # is genuinely guarded and the positive test above only passes via param_targets.
    import photontest_agent.session as SESSION
    from photontest_mcp.server import PhotonTestMCPServer

    _save_strategy_var_portfolio("cv_pt_neg")
    monkeypatch.setattr(SESSION.AgentSession, "_load_portfolio_df",
                        lambda self, *a, **k: (_flat_df(), None))

    ws = PhotonTestMCPServer(permissions="write_safe")
    out = ws.handle_tool_call("run_cv_optimize", {
        "portfolio_name": "cv_pt_neg",
        "param_space": {"lookback": [10, 30]},
        "objective": "final_equity", "n_splits": 2})
    # the research layer rejects the bare key -> {"error": ...}, reported as a failure
    assert out["success"] is False, out
    assert "error" in out["result"], out["result"]
