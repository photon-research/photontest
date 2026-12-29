"""P3-D4 (partial): MCP registration of the recon-neutral research tools.

compute_overfitting_stats (D3) and calibrate_slippage (P2-D6) are pure computations, exposed as
read-only MCP tools so headless agents can call them. (run_optimize / run_walk_forward need a
portfolio/param adapter and are a follow-on.)
"""
from __future__ import annotations

import numpy as np

from photontest_mcp.server import PhotonTestMCPServer, TOOL_DEFINITIONS


def test_research_tools_registered():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert "compute_overfitting_stats" in names
    assert "calibrate_slippage" in names


def test_read_only_denies_unknown_tools_by_default():
    server = PhotonTestMCPServer(permissions="read_only")
    assert server._is_tool_allowed("__new_future_write_tool__") is False


def test_read_only_allows_known_pure_analysis_tools():
    server = PhotonTestMCPServer(permissions="read_only")
    for tool in [
        "list_datasets",
        "describe_dataset",
        "validate_portfolio",
        "probe_signals",
        "run_overfitting_gate",
        "compute_sensitivity_surface",
        "run_trade_contribution_analysis",
    ]:
        assert server._is_tool_allowed(tool) is True


def test_read_only_denies_run_starters_writers_and_live_mutators():
    server = PhotonTestMCPServer(permissions="read_only")
    for tool in [
        "start_run",
        "run_backtest",
        "run_optimize",
        "run_walk_forward_optimize",
        "generate_html_report",
        "export_metrics_csv",
        "sync_binancevision_daily",
        "live_enable_deployment",
        "live_trigger_run",
        "live_kill_switch_activate",
    ]:
        assert server._is_tool_allowed(tool) is False


def test_run_parameter_sweep_registered_and_dispatches():
    # D4.2: the agent's grid param-sweep is now exposed via MCP.
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert "run_parameter_sweep" in names

    # It starts backtests => blocked under read_only.
    ro = PhotonTestMCPServer(permissions="read_only")
    blocked = ro.handle_tool_call("run_parameter_sweep", {
        "portfolio_name": "p", "data_source": "d", "start_date": "2020-01-01",
        "end_date": "2020-02-01", "param_ranges": {"max_positions": [3, 5]},
    })
    assert blocked["success"] is False and blocked["error_type"] == "PermissionError"

    # Under write_safe it dispatches to session.run_parameter_sweep with the parsed args.
    ws = PhotonTestMCPServer(permissions="write_safe")
    seen = {}

    def _stub(portfolio_name, data_source, start_date, end_date, param_ranges, initial_capital=100000.0):
        seen.update(dict(portfolio_name=portfolio_name, data_source=data_source, start_date=start_date,
                         end_date=end_date, param_ranges=param_ranges, initial_capital=initial_capital))
        return {"results": [], "best": None, "total_runs": 0}

    ws.session.run_parameter_sweep = _stub  # type: ignore[attr-defined]
    resp = ws.handle_tool_call("run_parameter_sweep", {
        "portfolio_name": "mr", "data_source": "flexdata://x", "start_date": "2021-01-01",
        "end_date": "2021-06-01", "param_ranges": {"max_positions": [3, 5, 10]}, "initial_capital": 50000.0,
    })
    assert resp["success"] is True
    assert seen["portfolio_name"] == "mr" and seen["param_ranges"] == {"max_positions": [3, 5, 10]}
    assert seen["initial_capital"] == 50000.0


def test_run_optimize_registered_dispatch_and_gating():
    # P3-D4: research-grade in-process optimizer exposed via MCP.
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert "run_optimize" in names

    # Runs backtests => blocked under read_only.
    ro = PhotonTestMCPServer(permissions="read_only")
    blocked = ro.handle_tool_call("run_optimize", {
        "portfolio_name": "p", "param_space": {"slippage_bps": [0, 10]},
    })
    assert blocked["success"] is False and blocked["error_type"] == "PermissionError"

    # Under write_safe it dispatches to session.run_optimize with parsed args.
    ws = PhotonTestMCPServer(permissions="write_safe")
    seen = {}

    def _stub(portfolio_name, param_space, objective="Sharpe", method="grid", direction="max",
              data_source=None, start_date=None, end_date=None, n_iter=50, seed=0, max_trials=500,
              initial_capital=None, top_n=20, **_kw):  # **_kw: new overfit_gate/capture_returns/etc.
        seen.update(dict(portfolio_name=portfolio_name, param_space=param_space, objective=objective,
                         method=method, direction=direction, max_trials=max_trials, top_n=top_n))
        return {"best": None, "n_trials": 0}

    ws.session.run_optimize = _stub  # type: ignore[attr-defined]
    resp = ws.handle_tool_call("run_optimize", {
        "portfolio_name": "mr", "param_space": {"slippage_bps": [0, 10, 50]},
        "objective": "TotalReturnPct", "method": "random", "max_trials": 123, "top_n": 5,
    })
    assert resp["success"] is True
    assert seen["portfolio_name"] == "mr" and seen["param_space"] == {"slippage_bps": [0, 10, 50]}
    assert seen["objective"] == "TotalReturnPct" and seen["method"] == "random"
    assert seen["max_trials"] == 123 and seen["top_n"] == 5


def test_run_walk_forward_optimize_registered_dispatch_and_gating():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert "run_walk_forward_optimize" in names
    wf = next(t for t in TOOL_DEFINITIONS if t["name"] == "run_walk_forward_optimize")
    assert (
        wf["parameters"]["properties"]["param_space"]["description"]
        == "Map of engine-option or strategy-var key -> candidate values (see run_optimize)."
    )

    ro = PhotonTestMCPServer(permissions="read_only")
    blocked = ro.handle_tool_call("run_walk_forward_optimize", {
        "portfolio_name": "p", "param_space": {"slippage_bps": [0, 10]},
    })
    assert blocked["success"] is False and blocked["error_type"] == "PermissionError"

    ws = PhotonTestMCPServer(permissions="write_safe")
    seen = {}

    def _stub(portfolio_name, param_space, objective="Sharpe", method="grid", direction="max",
              n_windows=3, anchored=True, warmup_bars=0, data_source=None, start_date=None,
              end_date=None, n_iter=50, seed=0, max_trials=500, initial_capital=None,
              param_targets=None, **_kw):  # P2.15: dispatch now forwards param_targets
        seen.update(dict(portfolio_name=portfolio_name, param_space=param_space,
                         n_windows=n_windows, anchored=anchored, warmup_bars=warmup_bars,
                         param_targets=param_targets))
        return {"n_windows": n_windows, "windows": []}

    ws.session.run_walk_forward_optimize = _stub  # type: ignore[attr-defined]
    resp = ws.handle_tool_call("run_walk_forward_optimize", {
        "portfolio_name": "wf", "param_space": {"slippage_bps": [0, 50]},
        "n_windows": 4, "anchored": False, "warmup_bars": 10,
        "param_targets": {"slippage_bps": ["mr"]},
    })
    assert resp["success"] is True
    assert seen["portfolio_name"] == "wf" and seen["n_windows"] == 4
    assert seen["anchored"] is False and seen["warmup_bars"] == 10
    assert seen["param_targets"] == {"slippage_bps": ["mr"]}  # P2.15: forwarded through dispatch


def test_compute_overfitting_stats_psr_and_dsr():
    server = PhotonTestMCPServer(permissions="read_only")  # pure compute => allowed read-only
    rng = np.random.default_rng(0)
    returns = list(rng.normal(0.02, 0.01, size=300))
    trial_sharpes = list(rng.normal(0.0, 0.1, size=50))
    resp = server.handle_tool_call("compute_overfitting_stats", {
        "returns": returns, "sr_benchmark": 0.0, "trial_sharpes": trial_sharpes, "n_trials": 200,
    })
    assert resp["success"] is True
    r = resp["result"]
    assert 0.0 <= r["probabilistic_sharpe_ratio"] <= 1.0
    assert "deflated_sharpe_ratio" in r and "expected_max_sharpe" in r


def test_compute_overfitting_stats_pbo():
    server = PhotonTestMCPServer(permissions="read_only")
    rng = np.random.default_rng(1)
    M = rng.normal(0.0, 0.01, size=(200, 12))
    M[:, 0] += 0.01  # genuine edge
    resp = server.handle_tool_call("compute_overfitting_stats",
                                   {"returns_matrix": M.tolist(), "pbo_n_splits": 8})
    assert resp["success"] is True
    assert resp["result"]["pbo"]["status"] == "ok"
    assert resp["result"]["pbo"]["pbo"] < 0.3  # genuine edge => low overfit probability


def test_compute_overfitting_stats_requires_input():
    server = PhotonTestMCPServer(permissions="read_only")
    resp = server.handle_tool_call("compute_overfitting_stats", {})
    assert resp["success"] is False and "requires" in resp["error"]


def test_calibrate_slippage_tool():
    server = PhotonTestMCPServer(permissions="read_only")
    fills = [{"executed_price": 100.0 * (1 + (1 if i % 2 == 0 else -1) * 8.0 / 1e4),
              "reference_price": 100.0, "side": "buy" if i % 2 == 0 else "sell"} for i in range(60)]
    resp = server.handle_tool_call("calibrate_slippage", {"fills": fills})
    assert resp["success"] is True
    assert resp["result"]["status"] == "ok"
    assert abs(resp["result"]["proposed_slippage_bps"] - 8.0) < 0.5


def _sweep(session, monkeypatch, param_ranges, **options):
    """The options each run of a parameter sweep is started with, and the tool's answer."""
    from types import SimpleNamespace

    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

    book = PortfolioConfig(name="Costs", data_source="demo_etf", start_date="2024-01-01", end_date="2024-02-01", engine_options=options,
                           strategies=[StrategyConfig(name="S", entry_setup="C > O", exit_rule="C < O")])
    started = []
    monkeypatch.setattr(session._portfolio_store, "get", lambda name: book)
    monkeypatch.setattr(session._run_manager, "start_run",
                        lambda spec, **_: started.append(spec.engine_options) or SimpleNamespace(run_id=str(len(started))))
    return started, session.run_parameter_sweep("Costs", "demo_etf", "2024-01-01", "2024-02-01", param_ranges)


def test_a_swept_commission_is_charged(monkeypatch):
    from photontest.engine.options import validate_photon_options

    session = PhotonTestMCPServer().session
    monkeypatch.setattr(session, "wait_for_run", lambda run_id: {"status": "completed", "error": None})
    monkeypatch.setattr(session, "get_run_metrics", lambda run_id: {"Sharpe": 1.0})
    charged = lambda options: [validate_photon_options({name: value for name, value in options.items() if "fee" in name or "commission" in name})[key] for key in ("entry_fee_rate", "exit_fee_rate")]
    runs, _ = _sweep(session, monkeypatch, {"commission_rate": [0.0, 10.0]}, fee_model="commission")
    assert [charged(options) for options in runs] == [[0.0, 0.0], [10.0, 10.0]]
    runs, _ = _sweep(session, monkeypatch, {"commission_rate": [10.0]}, fee_model="commission", exit_fee_rate=2.0)  # its own stays
    assert charged(runs[0]) == [10.0, 2.0]
    runs, _ = _sweep(session, monkeypatch, {"commission_rate": [10.0], "entry_fee_rate": [3.0]}, fee_model="commission")
    assert charged(runs[0]) == [3.0, 10.0]
    text = next(tool for tool in TOOL_DEFINITIONS if tool["name"] == "run_parameter_sweep")["parameters"]["properties"]["param_ranges"]["description"]
    assert "basis points" in text and "0.001" not in text


def test_a_failed_sweep_row_says_why_and_has_no_numbers(monkeypatch):
    session = PhotonTestMCPServer().session
    monkeypatch.setattr(session, "wait_for_run", lambda run_id: {"status": "failed", "error": "no prices for S"})
    _, answer = _sweep(session, monkeypatch, {"slippage_bps": [5.0]})
    assert answer["results"] == [{"params": {"slippage_bps": 5.0}, "run_id": "1", "status": "failed", "error": "no prices for S"}]
    assert answer["best"] is None
