"""End-to-end check for the managed daily-history example."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = ROOT / "examples" / "intraday_mtf" / "managed_daily_history.py"


def _example_module():
    spec = importlib.util.spec_from_file_location(
        "managed_daily_history_example", EXAMPLE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_managed_daily_history_uses_independent_warmup_and_next_open():
    example = _example_module()
    result = example.run_example()

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade["entry_timestamp"].startswith("2025-01-07T")
    assert trade["entry_price"] == pytest.approx(102.0)

    manifest = result.input_manifest
    assert manifest is not None
    source = manifest["metadata"]["tf_data_sources"]["1d"]
    assert source["date_start"].startswith("2025-01-03")
    assert source["date_end"].startswith("2025-01-07")
    assert source["data_identity"]["content_sha256"]
    assert manifest["lookback_warmup_policy"] == "full_required_history_or_refuse"


def test_agent_tool_runs_descriptor_backed_history_with_same_economics(tmp_path, monkeypatch):
    from photontest.app_services.adapters.photontest_adapter import run_full_backtest
    from photontest.app_services.services.result_store import ResultStore
    from photontest_agent import session as session_module, tools

    example = _example_module()
    fine, daily = tmp_path / "fine.csv", tmp_path / "daily.csv"
    example._write_csv(fine, [
        (f"2025-01-{day} {hour}:00", example.SYMBOL, price, price, price, price, 1)
        for day, hour, price in ((6, 9, 100), (6, 10, 101), (7, 9, 102), (7, 10, 103))
    ])
    example._write_csv(daily, [
        (f"2025-01-{day}", example.SYMBOL, price, price, price, price, 1)
        for day, price in ((3, 600), (6, 101), (7, 103))
    ])
    spec = example._run_spec(fine, daily)
    expected = run_full_backtest("direct", spec)
    monkeypatch.setattr(session_module, "_result_store", ResultStore(tmp_path / "results"))
    agent = session_module.AgentSession(session_module.AgentSessionConfig(
        timeout_seconds=30, poll_interval=0.01, data_roots=(str(tmp_path),)))
    monkeypatch.setattr(tools, "_session", agent)
    outcome = tools.run_backtest_and_wait(
        portfolio_name=spec.portfolio_name, data_source=str(fine),
        start_date=spec.start_date, end_date=spec.end_date,
        portfolio_config_json=spec.engine_options["portfolio_config_json"],
        engine_options={k: v for k, v in spec.engine_options.items()
                        if k not in ("portfolio_config_json", "use_portfolio_config")},
    )
    assert outcome["status"] == "completed", outcome
    actual = agent.get_run_result(outcome["run_id"])
    assert len(actual.trades) == len(expected.trades) == 1
    for field in ("symbol", "shares", "entry_price", "exit_price", "pnl", "entry_timestamp", "exit_timestamp"):
        assert actual.trades[0][field] == expected.trades[0][field]
    assert actual.equity_curves == expected.equity_curves
    assert actual.temporal_contract == expected.temporal_contract
    assert actual.input_manifest["metadata"]["tf_data_sources"] == expected.input_manifest["metadata"]["tf_data_sources"]
