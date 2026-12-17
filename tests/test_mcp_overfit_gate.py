"""MCP run_optimize(overfit_gate=True) + run_overfitting_gate end-to-end. CI gate (b)."""
from __future__ import annotations

import pytest

from photontest_mcp.server import PhotonTestMCPServer, TOOL_DEFINITIONS


def test_new_research_tools_registered():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert {"run_overfitting_gate", "run_cv_optimize", "run_rolling_oos_test"} <= names


def test_run_overfitting_gate_is_read_only():
    ro = PhotonTestMCPServer(permissions="read_only")
    # read-only tool must DISPATCH (not be blocked) under read_only
    resp = ro.handle_tool_call("run_overfitting_gate", {"optimization_id": "missing"})
    assert resp["success"] is False
    assert resp.get("error_type") != "PermissionError"   # blocked would be PermissionError


def test_mcp_overfit_gate_end_to_end(monkeypatch, tmp_path):
    # CI GATE (b): a REAL end-to-end pass through the actual session code (NO stubbing of
    # run_optimize / run_overfitting_gate). We monkeypatch ONLY the two real seams the spec
    # names — the portfolio-DataFrame loader and the engine — then exercise:
    #   run_optimize(overfit_gate=True)  -> real optimize() captures returns
    #     -> real overfitting_gate_result runs -> result stored under a real optimization_id
    #   run_overfitting_gate(optimization_id) -> recomputes a verdict from the STORED result.
    import numpy as np
    import pandas as pd
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.portfolio_store import get_portfolio_store
    import photontest_agent.session as SESSION

    # A real portfolio in the store the session will look up by name.
    store = get_portfolio_store()
    pf = PortfolioConfig(
        name="e2e", initial_capital=100_000.0, engine_options={},
        strategies=[StrategyConfig(
            name="trend", side="long", entry_setup="C > MA(C, lookback)",
            exit_rule="bars_held >= 999", max_positions=1, qty_type="percent",
            quantity=0.5, indicators=["ma"], vars={"lookback": "20"})])
    store.save(pf)  # if the store API differs, use the real persistence call; do NOT stub the lookup

    # Seam 1: real loader -> return a small deterministic MultiIndex (date,symbol) OHLCV frame.
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2022-01-03", periods=120, freq="B"), ["AAA"]], names=["date", "symbol"])
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                       "volume": 1e6}, index=idx)
    monkeypatch.setattr(SESSION.AgentSession, "_load_portfolio_df",
                        lambda self, *a, **k: (df, None))

    # Seam 2: fake engine -> a config-dependent equity curve so trials differ (real capture path).
    import photontest.research.optimizer as OPT
    def fake_engine(strategies, cache, initial_capital, options=None):
        # lookback drives a deterministic per-config noise series; persistent ranking by lookback.
        lb = int(getattr(strategies[0], "vars", {}).get("lookback", 20))
        rng = np.random.default_rng(lb)
        rets = rng.normal(0.0004 * lb, 0.002, size=120)
        eq = (100_000.0 * np.cumprod(1.0 + rets)).tolist()
        return {"equity_curve": [100_000.0] + eq, "final_equity": eq[-1],
                "initial_capital": 100_000.0, "trades": []}
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake_engine)

    ws = PhotonTestMCPServer(permissions="write_safe")
    out = ws.handle_tool_call("run_optimize", {
        "portfolio_name": "e2e",
        "param_space": {"strategy.trend.lookback": [10, 20, 30, 40, 50, 60]},
        "objective": "car_mdd", "overfit_gate": True})
    assert out["success"] is True, out
    res = out["result"]
    # overfit_gate=True must have FORCED capture_returns and produced a real gate block + id.
    assert res["overfit"]["verdict"] in {"robust", "suspect", "overfit"}
    assert res["overfit"]["scope"] == "in_sample_only"   # single-run optimize gate is IS-only
    assert res["overfit"]["pbo"] is not None
    opt_id = res["optimization_id"]
    assert isinstance(opt_id, str) and opt_id

    # Recompute from the STORED OptimizeResult (no re-run): same pbo/verdict, deterministically.
    g = ws.handle_tool_call("run_overfitting_gate", {"optimization_id": opt_id})
    assert g["success"] is True
    assert g["result"]["verdict"] == res["overfit"]["verdict"]
    assert g["result"]["pbo"] == pytest.approx(res["overfit"]["pbo"])


def test_run_optimize_overfit_gate_honors_n_splits(monkeypatch):
    # P3.2/P3.8: run_optimize(overfit_gate=True, n_splits=N) must HONOR n_splits — thread the
    # caller's value into the in-sample gate, not silently use the hardcoded default 16.
    import inspect
    import numpy as np
    import pandas as pd
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.portfolio_store import get_portfolio_store
    import photontest_agent.session as SESSION

    # The MCP run_optimize tool must expose n_splits, and AgentSession.run_optimize must accept it.
    assert "n_splits" in inspect.signature(SESSION.AgentSession.run_optimize).parameters

    store = get_portfolio_store()
    store.save(PortfolioConfig(
        name="nsplits", initial_capital=100_000.0, engine_options={},
        strategies=[StrategyConfig(
            name="trend", side="long", entry_setup="C > MA(C, lookback)",
            exit_rule="bars_held >= 999", max_positions=1, qty_type="percent",
            quantity=0.5, indicators=["ma"], vars={"lookback": "20"})]))

    idx = pd.MultiIndex.from_product(
        [pd.date_range("2022-01-03", periods=120, freq="B"), ["AAA"]], names=["date", "symbol"])
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                       "volume": 1e6}, index=idx)
    monkeypatch.setattr(SESSION.AgentSession, "_load_portfolio_df",
                        lambda self, *a, **k: (df, None))

    import photontest.research.optimizer as OPT
    def fake_engine(strategies, cache, initial_capital, options=None):
        lb = int(getattr(strategies[0], "vars", {}).get("lookback", 20))
        rng = np.random.default_rng(lb)
        rets = rng.normal(0.0004 * lb, 0.002, size=120)
        eq = (100_000.0 * np.cumprod(1.0 + rets)).tolist()
        return {"equity_curve": [100_000.0] + eq, "final_equity": eq[-1],
                "initial_capital": 100_000.0, "trades": []}
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake_engine)

    # Spy on the pure gate fn the session's overfit_gate branch calls. The branch does
    # Patch the canonical module used by the MCP path.
    import photontest.research.overfitting_gate as RESHIM_OG
    seen: dict = {}
    real = RESHIM_OG.overfitting_gate_result
    def spy(result, **kwargs):
        seen["n_splits"] = kwargs.get("n_splits")
        return real(result, **kwargs)
    monkeypatch.setattr(RESHIM_OG, "overfitting_gate_result", spy)

    ws = PhotonTestMCPServer(permissions="write_safe")
    out = ws.handle_tool_call("run_optimize", {
        "portfolio_name": "nsplits",
        "param_space": {"strategy.trend.lookback": [10, 20, 30, 40, 50, 60]},
        "objective": "car_mdd", "overfit_gate": True, "n_splits": 8})
    assert out["success"] is True, out
    assert seen.get("n_splits") == 8, "run_optimize dropped n_splits instead of honoring it"


def test_run_optimize_param_targets_override_routes_bare_key(monkeypatch):
    # Issue 1 (spec line 791): a caller-supplied param_targets override must be THREADED through
    # run_optimize -> optimize_portfolio/validate_param_space -> make_build_fn, not silently dropped.
    # A bare/ambiguous key ("lookback") defaults to an engine option (parse_param_target), so forcing
    # it to "strategy_var" must actually re-route it to the strategy's vars (and NOT raise an
    # engine-option validation error for a non-engine key).
    import numpy as np
    import pandas as pd
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.portfolio_store import get_portfolio_store
    import photontest_agent.session as SESSION

    store = get_portfolio_store()
    store.save(PortfolioConfig(
        name="pt_route", initial_capital=100_000.0, engine_options={},
        strategies=[StrategyConfig(
            name="trend", side="long", entry_setup="C > MA(C, lookback)",
            exit_rule="bars_held >= 999", max_positions=1, qty_type="percent",
            quantity=0.5, indicators=["ma"], vars={"lookback": "20"})]))

    idx = pd.MultiIndex.from_product(
        [pd.date_range("2022-01-03", periods=60, freq="B"), ["AAA"]], names=["date", "symbol"])
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                       "volume": 1e6}, index=idx)
    monkeypatch.setattr(SESSION.AgentSession, "_load_portfolio_df",
                        lambda self, *a, **k: (df, None))

    seen_lookbacks: set[str] = set()
    import photontest.research.optimizer as OPT
    def fake_engine(strategies, cache, initial_capital, options=None):
        seen_lookbacks.add(getattr(strategies[0], "vars", {}).get("lookback"))
        eq = (100_000.0 * np.cumprod(1.0 + np.full(40, 0.0003))).tolist()
        return {"equity_curve": [100_000.0] + eq, "final_equity": eq[-1],
                "initial_capital": 100_000.0, "trades": []}
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake_engine)

    ws = PhotonTestMCPServer(permissions="write_safe")
    out = ws.handle_tool_call("run_optimize", {
        "portfolio_name": "pt_route",
        "param_space": {"lookback": [10, 30]},               # BARE key -> defaults to engine option
        "param_targets": {"lookback": "strategy_var"},        # caller override -> route to strategy var
        "objective": "final_equity"})
    assert out["success"] is True, out
    # The override actually re-routed the bare key into the strategy's vars (string-coerced).
    assert seen_lookbacks == {"10", "30"}, seen_lookbacks
