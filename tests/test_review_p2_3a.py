"""Regressions from review batch P2-3a (providers, reports and transports)."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest

from photontest.app_services.domain.llm_settings import LLMProvider, LLMSettings, LLMSettingsStore
from photontest.app_services.services.llm_provider import LLMClient


@pytest.mark.parametrize("provider", list(LLMProvider))
def test_app00_provider_accepts_photondesk_second_turn(provider):
    from photondesk.services.agent_service import _Message

    settings = LLMSettings(active_provider=provider, max_retries=0)
    settings.providers[provider.value].api_key = "test-key"
    client = LLMClient(settings)
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "next answer"}}],
            "content": [{"type": "text", "text": "next answer"}],
            "candidates": [{"content": {"parts": [{"text": "next answer"}]}}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client._http_client = http
        answer = client.chat([
            _Message("user", "first"), _Message("assistant", "first answer"),
            _Message("user", "second"),
        ])
    assert answer.content == "next answer"
    assert len(calls) == 1


@pytest.mark.parametrize("operation", ["chat", "list_models"])
def test_app02_google_key_stays_out_of_urls_even_on_errors(operation):
    from photontest.app_services.services.llm_provider import Message

    settings = LLMSettings(active_provider=LLMProvider.GOOGLE, max_retries=0)
    settings.providers["google"].api_key = "private-test-api-key"
    client = LLMClient(settings)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(400, json={"error": "bad request"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client._http_client = http
        with pytest.raises(httpx.HTTPStatusError) as caught:
            if operation == "chat":
                client.chat([Message("user", "question")])
            else:
                client.list_models()
    assert requests[0].headers.get("x-goog-api-key") == "private-test-api-key"
    assert "private-test-api-key" not in str(requests[0].url)
    assert "private-test-api-key" not in str(caught.value)


def test_app12_o1_uses_completion_tokens_without_temperature():
    from photontest.app_services.services.llm_provider import Message

    settings = LLMSettings(active_provider=LLMProvider.OPENAI, max_retries=0)
    client = LLMClient(settings)
    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client._http_client = http
        client.chat([Message("user", "hi")], model="o1-mini", max_tokens=123)
    assert payloads[0]["max_completion_tokens"] == 123
    assert "max_tokens" not in payloads[0]
    assert "temperature" not in payloads[0]


def test_app13_settings_replace_is_atomic_and_temp_is_private(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    store = LLMSettingsStore(config_dir=tmp_path)
    settings = LLMSettings()
    settings.providers["google"].api_key = "disk-key"
    store.settings_path.write_text('{"old":true}')
    replace = Path.replace
    checked = []

    def failed_replace(source, target):
        checked.append(source)
        assert source.stat().st_mode & 0o777 == 0o600
        assert json.loads(source.read_text())["providers"]["google"]["api_key"] == "disk-key"
        raise OSError("simulated interruption before replace")

    monkeypatch.setattr(Path, "replace", failed_replace)
    with pytest.raises(OSError, match="interruption"):
        store.save(settings)
    assert checked
    assert store.settings_path.read_text() == '{"old":true}'
    monkeypatch.setattr(Path, "replace", replace)
    store.save(settings)
    assert store.settings_path.stat().st_mode & 0o777 == 0o600
    assert json.loads(store.settings_path.read_text())["providers"]["google"]["api_key"] == "disk-key"


def test_app11_html_missing_metric_is_na():
    from photontest.app_services.domain.models import ResultModel
    from photontest.app_services.services import reporting

    result = ResultModel("run", {"CAGR": 0.0, "Sharpe": None}, [], {}, [], {}, [])
    html = reporting.generate_html_report(result)
    import re
    assert re.search(r">n/a</div>\s*<div class=" + '"metric-label">Sharpe', html)
    assert re.search(r">0.00%</div>\s*<div class=" + '"metric-label">CAGR', html)


def _result(equity, name="S"):
    return {"strategy_name": name, "equity_curve": equity, "initial_capital": float(equity[0]),
            "final_equity": float(equity[-1]), "trades": []}


def test_met06_numpy_curves_aggregate_and_report_without_truthiness_error():
    from photontest.metrics.intraday_aggregation import aggregate_results_to_daily
    from photontest.metrics.reporting import PortfolioReport

    intraday = {**_result(np.array([100., 110., 105., 120.])), "bar_dates": list(pd.date_range("2025-01-01", periods=4, freq="12h")),
                "session_policy": {"kind": "calendar_day"}}
    assert aggregate_results_to_daily(intraday)["equity_curve"] == [110., 120.]
    daily = {**_result([100., 110., 120.]), "equity_curve_tweq": np.array([100., 110., 120.])}
    assert not PortfolioReport([daily], portfolio_result=daily).calculate_stats().empty


def test_met07_refuse_synthetic_portfolio_without_authoritative_result():
    from photontest.metrics import PortfolioMetrics, PortfolioReport

    sleeves = [_result([100., 120., 80.], "A"), _result([100., 140.], "B")]
    with pytest.raises(ValueError, match="portfolio_result"):
        PortfolioMetrics(sleeves).calculate_all()
    with pytest.raises(ValueError, match="portfolio_result"):
        PortfolioReport(sleeves).calculate_stats()


def test_met07_authoritative_portfolio_and_variance_share_names():
    from photontest.metrics import PortfolioMetrics, calculate_metrics

    sleeves = [_result([100., 120., 80.], "A"), _result([100., 140.], "B")]
    portfolio = _result([200., 190., 210., 205.], "PORTFOLIO")
    metrics = PortfolioMetrics(sleeves, portfolio_result=portfolio).calculate_all()
    canonical = calculate_metrics(portfolio)
    for key in ("Sharpe", "MaxDD", "ROR"):
        assert metrics[key] == canonical[key]
    assert metrics["StrategyVarianceShares"] == {"A": 1.0}
    assert "RiskContributions" not in metrics
    assert "RiskConcentration" not in metrics


def test_met08_benchmark_and_headline_keep_same_partial_sessions():
    from photontest.metrics.calculator import MetricsCalculator
    from photontest.metrics.benchmark import build_benchmark_comparison
    from photontest.metrics.intraday_aggregation import reporting_session_frame

    strategy = {**_result([100., 102., 104., 105., 108., 107.]), "is_intraday": True, "timeframe": "1h",
                "bar_dates": list(pd.date_range("2025-01-01", periods=6, freq="h", tz="UTC")),
                "session_labels": [20250101, 20250102, 20250102, 20250103, 20250103, 20250104],
                "bars_per_session": 2, "session_policy": {"kind": "economic_session", "timezone": "UTC"}}
    frame = reporting_session_frame(strategy)
    headline = MetricsCalculator(strategy).equity_curve
    assert frame["value"].tolist() == list(headline) == [100., 104., 108., 107.]
    reference = {"equity_curve": [10., 11., 10., 12.], "dates": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"], "is_intraday": False}
    comparison = build_benchmark_comparison(strategy, reference, benchmark_id="fixture", benchmark_label="Fixture")
    assert comparison["interval"]["observations"] == 4
    assert comparison["strategy"]["Sharpe"] == pytest.approx(MetricsCalculator(strategy).calculate_all()["Sharpe"])


def test_met13_rolling_drawdown_uses_only_current_window():
    from photontest.charts.equity_curves import EquityCurveChart

    result = _result([100., 200., 100., 110., 120., 130., 140.])
    figure = EquityCurveChart().create_rolling_performance(result, window=3)
    trace = next(t for t in figure.data if t.name == "Max DD")
    assert list(trace.y)[-1] == pytest.approx(0.)
    assert list(trace.y)[2] == pytest.approx(-50.)


def test_met14_report_labels_fraction_and_percent_units(monkeypatch):
    from photontest.metrics import PortfolioReport
    import IPython.display

    result = _result([100., 110., 105., 115.])
    report = PortfolioReport([result], portfolio_result=result,
                             metric_keys=["ROR", "PctWins", "VaR99", "MaxDD"],
                             use_weighted_metrics=False)
    displayed = []
    monkeypatch.setattr(IPython.display, "display", lambda styled: displayed.append(styled.to_html()))
    stats = report.display_stats()
    for label in ("ROR (%)", "PctWins (fraction)", "VaR99 (fraction)", "MaxDD (%)"):
        assert label in displayed[0]
    assert stats.columns.tolist() == ["ROR", "PctWins", "VaR99", "MaxDD"]


def test_met15_preserve_identifiers_and_slash_symbols_but_redact_secrets():
    from photontest.diagnostics import redact_diagnostic_text

    identifier = "b" * 64
    text = f"run={identifier} symbol=EUR/USD/JPY token={identifier} file=/home/user/private.txt"
    redacted = redact_diagnostic_text(text)
    assert f"run={identifier}" in redacted
    assert "EUR/USD/JPY" in redacted
    assert "token=[redacted]" in redacted
    assert "/home/user/private.txt" not in redacted


def test_agt11_http_slow_tool_does_not_block_another_client(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from http.client import HTTPConnection
    from photontest_mcp import server

    entered = threading.Event()
    release = threading.Event()
    real_server = server.HTTPServer
    observed = []
    monkeypatch.setenv("PHOTONTEST_MCP_TOKEN", "fixture-capability")
    monkeypatch.delenv("PHOTONTEST_MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("PHOTONTEST_MCP_ALLOWED_ORIGINS", raising=False)

    def handle(name, arguments):
        if name == "slow":
            entered.set()
            release.wait(2.)
        return {"success": True, "name": name}

    def request(port, name, timeout):
        connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            body = json.dumps({"method": "tools/call", "params": {"name": name, "arguments": {}}})
            connection.request("POST", "/", body=body, headers={
                "Authorization": "Bearer fixture-capability", "Content-Type": "application/json",
            })
            response = connection.getresponse()
            assert response.status == 200
            return json.loads(response.read())
        finally:
            connection.close()

    class ProbeServer:
        def __init__(self, address, handler):
            self.real = real_server(address, handler)
            self.server_address = self.real.server_address
        def serve_forever(self):
            thread = threading.Thread(target=self.real.serve_forever, daemon=True)
            thread.start()
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pending = pool.submit(request, self.server_address[1], "slow", 3.)
                    try:
                        assert entered.wait(1.)
                        observed.append(request(self.server_address[1], "fast", .5))
                    finally:
                        release.set()
                        assert pending.result(timeout=3.)["name"] == "slow"
            finally:
                self.real.shutdown()
                self.real.server_close()
                thread.join(timeout=2.)

    monkeypatch.setattr(server, "HTTPServer", ProbeServer)
    monkeypatch.setattr(server, "create_server", lambda **_: SimpleNamespace(handle_tool_call=handle))
    server.run_server_http(port=0, host="127.0.0.1", permissions="read_only")
    assert observed == [{"success": True, "name": "fast"}]


def test_agt11_stdio_tools_leave_event_loop_responsive(monkeypatch):
    import mcp.server
    import mcp.server.stdio
    from photontest_mcp import server

    callbacks = {}
    entered = threading.Event()
    release = threading.Event()
    outcomes = []

    class FakeServer:
        def __init__(self, *_, **__): pass  # run_server passes instructions= (a69152d7c)
        def list_tools(self): return lambda fn: fn
        def call_tool(self): return lambda fn: callbacks.setdefault("call", fn)
        def create_initialization_options(self): return None
        async def run(self, *_):
            task = asyncio.create_task(callbacks["call"]("slow", {}))
            try:
                for _ in range(100):
                    if entered.is_set(): break
                    await asyncio.sleep(.001)
                assert entered.is_set()
                assert not task.done(), "synchronous tool blocked the event loop"
                assert await callbacks["call"]("fast", {}) == "fast"
                outcomes.append("responsive")
            finally:
                release.set()
                await task

    def handle(name, args):
        if name == "slow":
            entered.set()
            release.wait(.5)
        return name

    @asynccontextmanager
    async def stdio(): yield None, None

    monkeypatch.setattr(mcp.server, "Server", FakeServer)
    monkeypatch.setattr(mcp.server.stdio, "stdio_server", stdio)
    monkeypatch.setattr(server, "create_server", lambda **_: SimpleNamespace(handle_tool_call=handle))
    monkeypatch.setattr(server, "build_mcp_call_tool_result", lambda result: result)
    assert server.run_server()
    assert outcomes == ["responsive"]


@pytest.mark.parametrize("timeout,expected", [(None, 30.), (9999., 30.), (-1., 0.), (2., 2.)])
def test_agt11_mcp_wait_timeout_is_bounded(timeout, expected):
    from photontest_mcp.server import PhotonTestMCPServer

    server = object.__new__(PhotonTestMCPServer)
    server.session = SimpleNamespace(wait_for_run=lambda run_id, timeout: (run_id, timeout))
    assert server._dispatch("wait_for_run", {"run_id": "run", "timeout": timeout}) == ("run", expected)


def test_api04_direct_python_strategy_runs_in_process_and_can_opt_into_isolation(monkeypatch):
    from photontest.engine import python_portfolio
    from photontest.python_strategy import PythonStrategy

    class LocalStrategy(PythonStrategy):
        strategy_id = "local-not-importable"
        def compile_entries(self, cache): return np.zeros_like(cache.C, dtype=bool)
        def evaluate_exit(self, *args): return False

    monkeypatch.setattr(python_portfolio, "_run_python_path", lambda *args: args[3]["python_worker_boundary"])
    monkeypatch.setattr(python_portfolio, "_run_protocol_isolated", lambda *args: "isolated")
    assert python_portfolio.run_backtest_protocol(LocalStrategy(), pd.DataFrame()) == "in_process"
    assert python_portfolio.run_backtest_protocol(LocalStrategy(), pd.DataFrame(), options={"python_worker_boundary": "isolated_process"}) == "isolated"


def test_app13_temporary_permissions_set_before_serializing_secrets(tmp_path, monkeypatch):
    from photontest.app_services.services import io_utils

    original_dump = io_utils.json.dump
    writes = []

    def inspect_dump(data, output, **kwargs):
        assert Path(output.name).stat().st_mode & 0o777 == 0o600
        assert Path(output.name).read_bytes() == b""
        writes.append(True)
        return original_dump(data, output, **kwargs)

    monkeypatch.setattr(io_utils.json, "dump", inspect_dump)
    io_utils.atomic_write_json(tmp_path / "secret.json", {"api_key": "private"}, chmod=0o600)
    assert writes == [True]


def test_api04_managed_python_strategy_keeps_isolation(monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter
    from photontest.engine import python_portfolio
    from photontest.python_strategy import PythonStrategy

    class LocalStrategy(PythonStrategy):
        strategy_id = "local-fixture"
        def compile_entries(self, cache): return np.zeros_like(cache.C, dtype=bool)
        def evaluate_exit(self, *args): return False

    monkeypatch.setattr(adapter, "_build_engine_call_options", lambda *args: {})
    monkeypatch.setattr(adapter, "normalize_engine_results", lambda raw, *args: raw)
    monkeypatch.setattr(python_portfolio, "run_backtest_protocol", lambda *args, **kwargs: kwargs["options"])
    options = adapter._run_backtest_advanced_fast(
        SimpleNamespace(initial_capital=100.), pd.DataFrame(), lambda event: None,
        None, [LocalStrategy()], None,
    )
    assert options["python_worker_boundary"] == "isolated_process"
    assert options["strict_protocol_errors"] is True


def test_api04_locally_defined_strategy_runs_without_spawn():
    from photontest.engine.python_portfolio import run_backtest_protocol
    from photontest.python_strategy import PythonStrategy

    class LocalStrategy(PythonStrategy):
        strategy_id = "local-no-spawn-fixture"
        warmup_bars = 0
        def compile_entries(self, cache): return np.zeros_like(cache.C, dtype=bool)
        def evaluate_exit(self, *args): return False

    frame = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=4, freq="B"),
                          "symbol": "AAA", "O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.}).set_index(["date", "symbol"])
    result = run_backtest_protocol(LocalStrategy(), frame, options={
        "account_model": "usd_cash_equities",
        "instrument_metadata_by_symbol": {"AAA": {"price_currency": "USD", "point_value": 1}},
    })
    assert result["python_worker_boundary"] == "in_process"
    assert result["final_equity"] == 100_000.
    assert result.get("execution_status") != "degraded_diagnostic"


def test_agt11_zero_session_wait_does_not_use_default_timeout():
    from photontest_agent.session import AgentSession

    session = object.__new__(AgentSession)
    session.config = SimpleNamespace(timeout_seconds=300., poll_interval=.1)
    session.get_run_status = lambda run_id: pytest.fail("zero wait must return immediately")
    assert session.wait_for_run("run", timeout=0)["status"] == "timeout"


def test_cli_help_lists_legacy_rts_modes(capsys):
    from photontest.cli import main

    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    for mode in ("-test", "-scan", "-optimize", "-orders"):
        assert mode in out


def test_rt_run_reports_expected_input_errors_without_traceback(monkeypatch, capsys):
    from photontest import cli, realtest_execution

    def fail(_request):
        raise FileNotFoundError("fixture missing")

    monkeypatch.setattr(realtest_execution, "run_realtest_imported_case", fail)
    assert cli._rt_run_main(["source.rts", "--fixture-manifest", "manifest.json", "--output", "out"]) == 2
    captured = capsys.readouterr()
    assert "error: fixture missing" in captured.err
    assert "Traceback" not in captured.err


def test_catalog_csv_range_uses_sample_min_and_max(tmp_path):
    from photontest.app_services.services.data_catalog import DataCatalog

    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("date,symbol,close\n2010-01-01,AAA,1\n2024-01-01,AAA,2\n2020-01-01,ZZZ,3\n")
    info = DataCatalog([tmp_path]).get_detailed_info(str(csv_path))
    assert info.date_range == ("2010-01-01", "2024-01-01")


def test_import_store_uses_configured_default_data_dir(tmp_path, monkeypatch):
    from photontest.app_services.services.import_store import ImportStore

    configured = tmp_path / "configured"
    monkeypatch.setenv("PHOTONTEST_GUI_DATA_DIR", str(configured))
    store = ImportStore()
    assert store.storage_dir == configured / "imports"


def test_expr_parse_error_for_eof_has_plain_message_and_caret():
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    with pytest.raises(ExpressionSyntaxError) as exc_info:
        parse_expression("C >")
    message = str(exc_info.value)
    assert "Expected:" not in message
    assert "ends too early" in message
    assert "^" in message


def test_agent_run_metrics_include_units(capsys):
    from photontest_agent.__main__ import cmd_run
    from types import SimpleNamespace

    class Session:
        def run_backtest_and_wait(self, **_kwargs):
            return {"status": "completed", "metrics": {"TotalReturnPct": -7.84, "CAGR": -0.01, "Trades": 2}}

    args = SimpleNamespace(portfolio_name="demo", data_source="data", start_date="2024-01-01", end_date="2024-02-01", capital=1000)
    with pytest.raises(SystemExit) as exc_info:
        cmd_run(args, Session())
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "-7.84%" in out
    assert "-1.00%" in out


def test_agent_run_unknown_portfolio_is_plain_error(capsys):
    from photontest_agent.__main__ import cmd_run
    from types import SimpleNamespace

    class Session:
        def run_backtest_and_wait(self, **_kwargs):
            raise ValueError("Portfolio not found: absent")

    args = SimpleNamespace(portfolio_name="absent", data_source="data", start_date="2024-01-01", end_date="2024-02-01", capital=1000)
    with pytest.raises(SystemExit) as exc_info:
        cmd_run(args, Session())
    assert exc_info.value.code == 1
    out = capsys.readouterr()
    assert "Portfolio not found: absent" in out.err
    assert "Traceback" not in out.err

@pytest.mark.parametrize("expression", ["C > )", "C > @"])
def test_expr_parse_errors_show_source_and_caret(expression):
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    with pytest.raises(ExpressionSyntaxError) as exc_info:
        parse_expression(expression)
    message = str(exc_info.value)
    assert "Token(" not in message
    assert "Expected:" not in message
    assert expression in message
    assert "^" in message


def test_expr_parse_multiline_eof_caret_uses_final_line_column():
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    with pytest.raises(ExpressionSyntaxError) as exc_info:
        parse_expression("C >\n")
    lines = str(exc_info.value).splitlines()
    assert "ends too early" in lines[0]
    assert "line 2, column 1" in lines[0]
    assert lines[1] == ""
    assert lines[2] == "^"


def test_agt11_concurrent_portfolio_updates_allow_only_one_matching_version(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import hashlib
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.services.portfolio_store import PortfolioStore
    from photontest_mcp.server import PhotonTestMCPServer

    store = PortfolioStore(tmp_path)
    original = PortfolioConfig(name="p2_3a_save_race", description="original")
    path = store.save(original)

    def version(payload):
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        return hashlib.sha256(encoded).hexdigest()

    expected = version(original.to_dict())
    server = PhotonTestMCPServer(permissions="write_safe")
    monkeypatch.setattr(server.session, "validate_portfolio", lambda config: {"valid": True})
    monkeypatch.setattr(server.session, "save_portfolio", lambda config: str(store.save(config)))
    get = store.get
    first_read = threading.Event()
    second_read = threading.Event()
    read_lock = threading.Lock()
    reads = []

    def interleaved_get(name):
        current = get(name)
        with read_lock:
            reads.append(name)
            index = len(reads)
        if index == 1:
            first_read.set()
            # An unguarded second request reads the same version before either writes.
            second_read.wait(.3)
        elif index == 2:
            second_read.set()
        return current

    monkeypatch.setattr(server.session, "get_portfolio", interleaved_get)

    def save(description):
        config = PortfolioConfig(name=original.name, description=description)
        return server.handle_tool_call("save_portfolio", {
            "portfolio_config_json": config.to_json(), "expected_version": expected,
        })

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(save, "first update")
        assert first_read.wait(1.)
        second = pool.submit(save, "second update")
        responses = [first.result(timeout=3.), second.result(timeout=3.)]
    successes = [response["result"] for response in responses if response["success"]]
    conflicts = [response for response in responses if not response["success"]]
    assert len(successes) == len(conflicts) == 1, responses
    assert "expected_version does not match" in conflicts[0]["error"]
    persisted = json.loads(path.read_text())
    assert version(persisted) == successes[0]["version"]
    assert successes[0]["previous_version"] == expected
    assert PortfolioConfig.from_dict(persisted).description in {"first update", "second update"}
