"""Review batch P1-14: agent sweeps, metric definitions, MCP envelopes and one trial registry."""

from __future__ import annotations

import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services import run_spec_builder
from photontest.app_services.services.engine_options_schema import ENGINE_OPTIONS_SCHEMA
from photontest.app_services.services.metric_definitions import METRIC_DEFINITIONS
from photontest_agent import AgentSession, context_pack
from photontest_agent import session as session_module
from photontest_agent.session import AgentSessionConfig
from photontest_mcp.server import PhotonTestMCPServer


def _config(**extra) -> PortfolioConfig:
    return PortfolioConfig(
        name="SweepCfg", data_source="demo_etf", start_date="2024-01-01", end_date="2024-02-01",
        strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20"),
                    StrategyConfig(name="S2", entry_setup="C < ma_20", exit_rule="C > ma_20")],
        **extra,
    )


def test_agent_sweep_keeps_all_portfolio_fields(monkeypatch) -> None:
    # AGT-00: the sweep runs the saved portfolio, not 8 of its fields.
    session = AgentSession()
    saved = _config(library={"Fast": "MA(C, 5)"}, parameters={"n": 5}, benchmark_source="yfinance:SPY",
                    tags=["kept"], account_model="usd_margin_equities")
    monkeypatch.setattr(session._portfolio_store, "get", lambda name: saved)
    captured = {}

    def fake_build(config, param_ranges, base_tags=None):
        captured["config"] = config
        return [], [], ["stop here"]

    monkeypatch.setattr(run_spec_builder, "build_sweep_run_specs", fake_build)
    out = session.run_parameter_sweep("SweepCfg", "other_source", "2023-01-01", "2023-06-01",
                                      {"shared_cash": [True]}, initial_capital=5000.0)
    assert out["error"].startswith("Sweep build error")
    config = captured["config"]
    assert (config.data_source, config.start_date, config.end_date, config.initial_capital) == (
        "other_source", "2023-01-01", "2023-06-01", 5000.0)
    assert config.library == saved.library and config.parameters == saved.parameters
    assert config.benchmark_source == "yfinance:SPY" and config.tags == ["kept"]
    assert config.account_model == "usd_margin_equities"


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("PHOTONTEST_GUI_DATA_DIR", str(tmp_path_factory.mktemp("gui")))
    try:
        session = AgentSession(AgentSessionConfig(timeout_seconds=600))
        run = session.run_backtest_and_wait(portfolio_name="MomentumDemo", data_source="demo_etf",
                                            start_date="2023-01-01", end_date="2024-06-01")
        assert run["status"] == "completed", run
        yield session, run
    finally:
        monkeypatch.undo()


def test_metric_definitions_match_demo_run(demo_run) -> None:
    # AGT-03: keys exist in the engine output and units say how to read the numbers.
    session, run = demo_run
    metrics = run["metrics"]
    result = session.get_run_result(run["run_id"])
    equity = np.asarray(result.equity_curves["Combined"], dtype=float)
    pnls = np.asarray([t["pnl"] for t in result.trades if t.get("account_participating") is not False])
    fractions = {
        "TotalReturnPct": equity[-1] / equity[0] - 1,
        "MaxDD": float(np.max(1 - equity / np.maximum.accumulate(equity))),
        "PctWins": float(np.mean(pnls > 0)),
    }
    for key, fraction in fractions.items():
        definition = METRIC_DEFINITIONS[key]
        expected = fraction * 100 if definition.unit == "percent" else fraction
        assert definition.unit in ("percent", "fraction")
        assert metrics[key] == pytest.approx(expected, rel=1e-6, abs=1e-9), key
    assert METRIC_DEFINITIONS["Trades"].unit == "count" and metrics["Trades"] == len(pnls)
    assert METRIC_DEFINITIONS["MaxDD"].warning_threshold > 0 and metrics["MaxDD"] >= 0


def test_compare_runs_defaults_exist(demo_run, monkeypatch) -> None:
    # AGT-04: every default compare key is one the engine reports.
    session, run = demo_run
    server = PhotonTestMCPServer(permissions="read_only")
    result = session.get_run_result(run["run_id"])
    monkeypatch.setattr(server.session, "get_run_result", lambda run_id: result)
    rows = server.handle_tool_call("compare_runs", {"run_id_a": "a", "run_id_b": "b"})["result"]["metrics"]
    assert rows and all(row["a"] is not None for row in rows), rows


def test_context_pack_options_validate() -> None:
    # AGT-02 / AGT-10: options the pack recommends are accepted by the app schema.
    text = "\n".join(value for value in vars(context_pack).values() if isinstance(value, str))
    for rejected in ("risk_multipliers", "rt_fillprice_pre_fee", "full_rt_compatibility", "`Exits"):
        assert rejected not in text
    knobs = context_pack.STRATEGY_SYNTAX_GUIDE.split("### Engine options knobs", 1)[1].split("\n### ", 1)[0]
    keys = set(re.findall(r"^\s*- `([a-z_]+)`", knobs + context_pack.ENGINE_OPTIONS_GUIDE, re.M))
    keys |= set(re.findall(r'engine_options\s*=\s*\{\s*"([a-z_]+)"', text))
    assert {"allocator_mode", "shared_cash", "use_library_data_block"} <= keys
    assert sorted(key for key in keys if key not in ENGINE_OPTIONS_SCHEMA) == []


def test_tool_error_is_failure_envelope() -> None:
    # AGT-05: a result that names an error is a failure.
    server = PhotonTestMCPServer(permissions="read_only")
    response = server.handle_tool_call("get_run_status", {"run_id": "nope"})
    assert response["success"] is False
    assert "not found" in response["error"]
    assert response["result"]["status"] == "not_found"


def test_module_entry_honours_permissions_flag(monkeypatch) -> None:
    # AGT-14: python -m photontest_mcp parses the CLI flags.
    import photontest_mcp.server as server_module

    seen = {}
    monkeypatch.setattr(server_module, "run_server", lambda **kwargs: seen.update(kwargs) or True)
    monkeypatch.setattr(sys, "argv", ["photontest_mcp", "--permissions", "read_only"])
    runpy.run_module("photontest_mcp", run_name="__main__")
    assert seen["permissions"] == "read_only"


def test_read_only_audit_stays_in_data_roots(tmp_path) -> None:
    # AGT-12: a read-only agent cannot point the audit at any file.
    outside = tmp_path / "x.rts"
    outside.write_text("Settings:\n")
    server = PhotonTestMCPServer(permissions="read_only")
    response = server.handle_tool_call("audit_realtest_script", {"script_path": str(outside)})
    assert response["success"] is False and "outside configured roots" in response["error"]


def _probe(session: AgentSession, monkeypatch, config: PortfolioConfig, data_source: str) -> tuple[dict, dict]:
    seen = {}
    frame = pd.DataFrame({"close": [1.0]}, index=pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), "A")], names=["date", "symbol"]))

    def fake_load(spec, emit_progress=None):
        seen["spec"] = spec
        return frame

    monkeypatch.setattr(session_module, "load_data", fake_load)
    monkeypatch.setattr(session_module, "load_timeframe_sources", lambda spec, emit_progress=None: {})
    matches = {"S1": 3, "S2": 0}
    monkeypatch.setattr(
        session_module, "probe_entry_signal_matches",
        lambda strategy, df, max_dates, engine_options: {
            "total_bars": 10, "entry_matches": matches[strategy.name], "match_rate": matches[strategy.name] / 10,
            "symbols_with_matches": int(matches[strategy.name] > 0), "total_symbols": 1, "sampled": True},
    )
    out = session.probe_signals(config, data_source, "2024-01-01", "2024-02-01")
    return out, seen


def test_probe_signals_probes_every_strategy(monkeypatch) -> None:
    # AGT-17
    out, _ = _probe(AgentSession(), monkeypatch, _config(), "demo_etf")
    assert [p["strategy"] for p in out["strategies"]] == ["S1", "S2"]
    assert [p["entry_matches"] for p in out["strategies"]] == [3, 0]
    assert out["entry_matches"] == 3 and out["total_bars"] == 10


def test_read_only_probe_never_syncs(monkeypatch) -> None:
    # AGT-12: the read-only tier reads stored FlexData only.
    session = AgentSession(AgentSessionConfig(permissions="read_only"))
    _, seen = _probe(session, monkeypatch, _config(), "flexdata:AAPL")
    assert seen["spec"].engine_options["flexdata_kwargs"]["sync"] is False


def test_one_registry_path(monkeypatch, tmp_path) -> None:
    # X-ARCH-04: agent, MCP, CLI and PhotonDesk count trials in one file.
    from types import SimpleNamespace

    from photontest.research.cli import _registry_path
    from photontest_agent.session import _open_trial_registry

    monkeypatch.delenv("PHOTONTEST_TRIAL_REGISTRY_PATH", raising=False)
    monkeypatch.delenv("PHOTONDESK_TRIAL_REGISTRY_PATH", raising=False)
    monkeypatch.setenv("PHOTONDESK_DATA_DIR", str(tmp_path / "desk"))
    expected = (tmp_path / "desk" / "trial_registry.db").resolve()
    assert _registry_path(SimpleNamespace(registry=None), {}, tmp_path) == expected
    for session in (AgentSession(), PhotonTestMCPServer().session):
        registry = _open_trial_registry(session.config.trial_registry_path)
        registry.close()
        assert registry.path == expected
