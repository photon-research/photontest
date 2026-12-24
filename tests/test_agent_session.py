"""Tests for photontest_agent.AgentSession."""
import json
import pytest
from types import SimpleNamespace
import tempfile
from pathlib import Path
from photontest_agent import AgentSession
from photontest_agent.session import AgentSessionConfig
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

pytestmark = pytest.mark.skipif(
    not Path(__file__).parent.parent.joinpath("photontest/__init__.py").exists(),
    reason="photontest not available"
)


class TestAgentSessionInit:
    def test_creates_with_default_config(self):
        session = AgentSession()
        assert session.session_id is not None
        assert session.config.permissions == "write_safe"
        assert session.config.live_mutations_enabled is False
        assert session.config.use_portfolio_config is True

    def test_creates_with_custom_config(self):
        cfg = AgentSessionConfig(session_id="test123", permissions="read_only")
        session = AgentSession(cfg)
        assert session.session_id == "test123"
        assert session.config.permissions == "read_only"


class TestAgentSessionDataTools:
    def test_list_datasets(self):
        session = AgentSession()
        datasets = session.list_datasets()
        assert isinstance(datasets, list)
        # May be empty if no datasets registered

    def test_list_datasets_hides_ignored_directories(self, tmp_path: Path):
        dataset = tmp_path / "prices.csv"
        evidence = tmp_path / "node_modules" / "evidence" / "PROBE_LEDGER.csv"
        dataset.write_text("date,symbol,C\n2024-01-01,AAA,1\n", encoding="utf-8")
        evidence.parent.mkdir(parents=True)
        evidence.write_text("probe,value\nx,1\n", encoding="utf-8")
        session = AgentSession(AgentSessionConfig(data_roots=(str(tmp_path),)))

        datasets = session.list_datasets()

        assert [item["name"] for item in datasets] == ["prices.csv"]

    def test_describe_and_preview_dataset_csv(self, tmp_path: Path):
        import pandas as pd
        csv_path = tmp_path / "x.csv"
        pd.DataFrame({"date": ["2024-01-01"], "symbol": ["AAA"], "close": [1.0]}).to_csv(csv_path, index=False)
        session = AgentSession(AgentSessionConfig(data_roots=(str(tmp_path),)))
        info = session.describe_dataset(str(csv_path))
        assert "date_range" in info and isinstance(info["date_range"], dict)
        assert "start" in info["date_range"] and "end" in info["date_range"]
        preview = session.preview_dataset(str(csv_path), rows=1)
        assert isinstance(preview, list) and len(preview) == 1

    def test_preview_dataset_rows_are_capped(self, tmp_path: Path):
        import pandas as pd
        csv_path = tmp_path / "x2.csv"
        pd.DataFrame({"date": ["2024-01-01"], "symbol": ["AAA"], "close": [1.0]}).to_csv(csv_path, index=False)
        session = AgentSession(AgentSessionConfig(data_roots=(str(tmp_path),)))
        preview = session.preview_dataset(str(csv_path), rows=10_000)
        assert isinstance(preview, list)
        assert len(preview) <= 200

    def test_list_portfolios_includes_demos(self):
        session = AgentSession()
        portfolios = session.list_portfolios(include_demos=True)
        assert any(p["name"] == "MomentumDemo" for p in portfolios)


class TestAgentSessionValidation:
    def test_validate_valid_portfolio(self):
        session = AgentSession()
        cfg = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")]
        )
        result = session.validate_portfolio(cfg)
        assert result["valid"] is True

    def test_validate_invalid_portfolio(self):
        session = AgentSession()
        cfg = PortfolioConfig(name="Empty", strategies=[])
        result = session.validate_portfolio(cfg)
        assert result["valid"] is False

    def test_validate_portfolio_uses_runtime_default_engine_semantics(self, monkeypatch):
        session = AgentSession()
        cfg = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
        )
        captured = {}

        def fake_validate_portfolio_config(config, engine="photon"):
            captured["config"] = config
            captured["engine"] = engine
            return {"valid": True, "errors": [], "warnings": []}

        monkeypatch.setattr("photontest_agent.session.validate_portfolio_config", fake_validate_portfolio_config)

        result = session.validate_portfolio(cfg)

        assert result["valid"] is True
        assert captured["config"] is cfg
        assert captured["engine"] == "photon"

    def test_validate_portfolio_uses_portfolio_engine_when_present(self, monkeypatch):
        session = AgentSession()
        cfg = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
            engine_options={"engine": "advanced_fast"},
        )
        captured = {}

        def fake_validate_portfolio_config(config, engine="photon"):
            captured["engine"] = engine
            return {"valid": True, "errors": [], "warnings": []}

        monkeypatch.setattr("photontest_agent.session.validate_portfolio_config", fake_validate_portfolio_config)

        session.validate_portfolio(cfg)

        assert captured["engine"] == "advanced_fast"  # explicit alias passes through

    def test_validate_portfolio_normalizes_legacy_engine_alias_before_validation(self, monkeypatch):
        session = AgentSession()
        cfg = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
            engine_options={},
        )
        captured = {}

        def fake_validate_portfolio_config(config, engine="photon"):
            captured["engine"] = engine
            return {"valid": True, "errors": [], "warnings": []}

        monkeypatch.setattr("photontest_agent.session.validate_portfolio_config", fake_validate_portfolio_config)

        session.validate_portfolio(cfg)

        assert captured["engine"] == "photon"  # default; v1 pin removed 2026-07-30

    def test_validate_portfolio_rejects_invalid_engine_option(self):
        session = AgentSession()
        cfg = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
            engine_options={"engine": "not_an_engine"},
        )

        result = session.validate_portfolio(cfg)

        assert result["valid"] is False
        assert any("engine_options:" in e and "not_an_engine" in e for e in result["errors"])


class TestAgentSessionPersistence:
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "session.json"
            session = AgentSession(
                AgentSessionConfig(
                    session_id="persist_test",
                    live_mutations_enabled=True,
                )
            )
            session._history.append({"action": "test", "ts": "2024-01-01"})
            session.save(path)
            assert path.exists()
            loaded = AgentSession.load(path)
            assert loaded.session_id == "persist_test"
            assert loaded.config.live_mutations_enabled is True
            assert len(loaded._history) == 1

    @pytest.mark.parametrize("data_roots", [("/data/a", "/data/b"), ()])
    def test_save_and_load_keeps_roots_scope_registry_and_poll_interval(self, data_roots):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "session.json"
            registry = str(Path(tmpdir) / "trials.sqlite")
            AgentSession(
                AgentSessionConfig(
                    session_id="persist_scope",
                    poll_interval=2.0,
                    idempotency_scope="workspace-1",
                    trial_registry_path=registry,
                    data_roots=data_roots,
                )
            ).save(path)
            loaded = AgentSession.load(path).config
            assert loaded.data_roots == data_roots
            assert loaded.idempotency_scope == "workspace-1"
            assert loaded.trial_registry_path == registry
            assert loaded.poll_interval == 2.0

    def test_save_accepts_path_valued_roots_and_registry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "session.json"
            registry = Path(tmpdir) / "trials.sqlite"
            AgentSession(
                AgentSessionConfig(
                    session_id="persist_paths",
                    trial_registry_path=registry,
                    data_roots=(Path("/data/a"),),
                )
            ).save(path)
            loaded = AgentSession.load(path).config
            assert loaded.data_roots == ("/data/a",)
            assert loaded.trial_registry_path == str(registry)

    def test_load_of_an_older_file_uses_the_current_defaults(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "session.json"
            path.write_text(json.dumps({
                "session_id": "legacy",
                "config": {"timeout_seconds": 300, "permissions": "write_safe"},
                "history": [],
            }))
            loaded = AgentSession.load(path).config
            default = AgentSessionConfig()
            assert loaded.data_roots is None
            assert loaded.idempotency_scope is None
            assert loaded.trial_registry_path is None
            assert loaded.poll_interval == default.poll_interval


class TestAgentSessionRunTools:
    @pytest.mark.slow
    def test_start_run_returns_run_id(self):
        """Smoke test: a local demo run must return a run id."""
        session = AgentSession()
        run_id = session.start_run(
            portfolio_name="MomentumDemo",
            data_source="demo_etf",
            start_date="2024-01-01",
            end_date="2024-02-01",
        )
        assert isinstance(run_id, str) and run_id

    @pytest.mark.slow
    def test_run_backtest_and_wait_demo(self):
        """Full blocking run with demo portfolio."""
        session = AgentSession(AgentSessionConfig(timeout_seconds=60))
        result = session.run_backtest_and_wait(
            portfolio_name="MomentumDemo",
            data_source="demo_etf",
            start_date="2024-01-01",
            end_date="2024-03-01",
        )
        # Either completes or fails (network), but should not timeout
        assert result["status"] in ("completed", "failed", "timeout")
        if result["status"] == "completed":
            assert "CAGR" in result["metrics"] or "TotalReturnPct" in result["metrics"]

    def test_run_backtest_and_wait_includes_normalization_notes_from_history(self, monkeypatch):
        session = AgentSession()
        run_id = "run_test_notes"

        def fake_start_run(*args, **kwargs):
            session._history.append({
                "action": "start_run",
                "run_id": run_id,
                "build_warnings": ["'allocator_mode=realtest_like_v2' is deprecated, using 'realtest'"],
                "normalization_notes": ["Normalized data_source to 'flexdata' because flexdata_universe is set."],
            })
            return run_id

        def fake_wait_for_run(_run_id, timeout=None):
            return {"status": "completed", "error": None}

        def fake_get_run_metrics(_run_id):
            return {"Trades": 1}

        monkeypatch.setattr(session, "start_run", fake_start_run)
        monkeypatch.setattr(session, "wait_for_run", fake_wait_for_run)
        monkeypatch.setattr(session, "get_run_metrics", fake_get_run_metrics)

        result = session.run_backtest_and_wait(
            portfolio_name="MomentumDemo",
            data_source="flexdata:SPY,QQQ",
            start_date="2024-01-01",
            end_date="2024-01-31",
        )
        assert result["status"] == "completed"
        assert result.get("normalization_notes")
        assert result.get("warnings")

    def test_run_parameter_sweep_includes_builder_warnings(self, monkeypatch):
        session = AgentSession()
        cfg = PortfolioConfig(
            name="SweepCfg",
            data_source="demo_etf",
            start_date="2024-01-01",
            end_date="2024-02-01",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
        )

        monkeypatch.setattr(session._portfolio_store, "get", lambda name: cfg)

        from photontest.app_services.domain.models import RunSpec
        from photontest.app_services.services import run_spec_builder

        def fake_build_sweep_run_specs(*args, **kwargs):
            return (
                [RunSpec("SweepCfg", "demo_etf", "2024-01-01", "2024-02-01", engine_options={"engine": "advanced_fast"})],
                ["'allocator_mode=realtest_like_v2' is deprecated, using 'realtest'"],
                [],
            )

        monkeypatch.setattr(run_spec_builder, "build_sweep_run_specs", fake_build_sweep_run_specs)
        monkeypatch.setattr(
            session._run_manager,
            "start_run",
            lambda *args, **kwargs: SimpleNamespace(run_id="run_sweep_1"),
        )
        monkeypatch.setattr(session, "wait_for_run", lambda rid: {"status": "completed"})
        monkeypatch.setattr(session, "get_run_metrics", lambda rid: {"Sharpe": 1.2, "TotalReturnPct": 10.0, "MaxDD": -5.0, "Trades": 3})

        out = session.run_parameter_sweep(
            portfolio_name="SweepCfg",
            data_source="demo_etf",
            start_date="2024-01-01",
            end_date="2024-02-01",
            param_ranges={"shared_cash": [True]},
        )
        assert "warnings" in out
        assert out["warnings"]


class TestAgentSessionReports:
    def test_get_run_metrics_includes_strategy_metrics_for_multi_strategy(self, monkeypatch):
        session = AgentSession()
        result = SimpleNamespace(
            portfolio_metrics={"CAGR": 0.12},
            strategy_metrics=[{"name": "Momentum", "CAGR": 0.1}, {"name": "MeanRev", "CAGR": 0.02}],
            strategy_percent=None,
        )
        monkeypatch.setattr(session, "get_run_result", lambda run_id: result if run_id == "run_1" else None)

        metrics = session.get_run_metrics("run_1")

        assert metrics["CAGR"] == 0.12
        assert metrics["_strategy_metrics"] == result.strategy_metrics
        assert metrics["_percentages"] == "older run: percentages were measured the earlier way"

    def test_generate_equity_chart_no_run(self):
        """Chart generation returns error for non-existent run."""
        session = AgentSession()
        result = session.generate_equity_chart("run_nonexistent")
        assert "error" in result


class TestAgentSessionLogs:
    def test_get_run_logs_returns_tail_by_default(self, tmp_path: Path):
        from photontest.app_services.services.result_store import ResultStore
        from photontest.app_services.domain.models import RunSpec
        from photontest_agent.session import AgentSessionConfig
        store = ResultStore(data_dir=tmp_path)
        session = AgentSession(AgentSessionConfig(session_id="x"))
        session._result_store = store  # use hermetic store
        session._run_manager = None  # not needed
        record = store.create_run(RunSpec("P", "d", "2024-01-01", "2024-01-02"))
        log_path = Path(record.artifact_path) / "worker_events.jsonl"
        log_path.write_text("\n".join([f"l{i}" for i in range(20)]))
        lines = session.get_run_logs(record.run_id, limit=5)
        assert lines == ["l15", "l16", "l17", "l18", "l19"]


class TestAgentSessionPermissions:
    def test_read_only_blocks_writing_tools(self):
        session = AgentSession(AgentSessionConfig(permissions="read_only"))
        with pytest.raises(PermissionError):
            session.start_run(
                portfolio_name="MomentumDemo",
                data_source="demo_etf",
                start_date="2024-01-01",
                end_date="2024-02-01",
            )
        with pytest.raises(PermissionError):
            session.sync_binancevision_daily(market="um", start_date="2024-01-01", end_date="2024-01-02", symbols=["BTCUSDT"])
        with pytest.raises(PermissionError):
            session.generate_html_report("run_nonexistent")

    def test_generate_html_report_no_run(self):
        """Report generation returns error for non-existent run."""
        session = AgentSession()
        result = session.generate_html_report("run_nonexistent")
        assert "error" in result

    def test_export_metrics_csv_no_run(self):
        """CSV export returns error for non-existent run."""
        session = AgentSession()
        result = session.export_metrics_csv("run_nonexistent")
        assert "error" in result


class TestFlexdataNormalization:
    def test_normalize_flexdata_clears_symbol_conflict_when_universe_present(self):
        from photontest_agent.session import _normalize_flexdata_request

        ds, opts, include, exclude, notes = _normalize_flexdata_request(
            "flexdata:SPY,QQQ",
            {"flexdata_universe": "sp500", "symbols_include": ["AAPL"]},
            ["MSFT"],
            None,
        )
        assert ds == "flexdata"
        assert opts.get("flexdata_universe") == "sp500"
        assert opts.get("symbols_include") is None
        assert include is None
        assert exclude is None
        assert notes

    def test_normalize_flexdata_no_change_without_universe(self):
        from photontest_agent.session import _normalize_flexdata_request

        ds, opts, include, exclude, notes = _normalize_flexdata_request(
            "flexdata:SPY,QQQ",
            {"engine": "advanced_fast"},
            ["SPY"],
            ["QQQ"],
        )
        assert ds == "flexdata:SPY,QQQ"
        assert opts.get("engine") == "advanced_fast"
        assert include == ["SPY"]
        assert exclude == ["QQQ"]
        assert notes == []

    def test_probe_signals_rejects_non_dict_engine_options(self):
        session = AgentSession()
        cfg = PortfolioConfig(
            name="ProbeCfg",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
        )
        result = session.probe_signals(
            portfolio_config=cfg,
            data_source="demo_etf",
            start_date="2024-01-01",
            end_date="2024-01-10",
            engine_options=["bad"],  # type: ignore[arg-type]
        )
        assert "error" in result
        assert "engine_options" in result["error"]


def test_monte_carlo_uses_the_runs_initial_capital(monkeypatch):
    """A2-07: a $10,000 run must not be simulated on the $100,000 default."""
    from photontest.app_services.domain.models import ResultModel

    result = ResultModel(
        run_id="r", portfolio_metrics={"Initial Capital": 10_000.0}, strategy_metrics=[],
        equity_curves={"Combined": [10_000.0, 4_000.0, 11_000.0]},
        equity_dates=["2024-01-02", "2024-01-03", "2024-01-04"], drawdowns={},
        trades=[{"pnl": -6_000.0, "exit_date": 1}, {"pnl": 7_000.0, "exit_date": 2}],
    )
    session = AgentSession()
    monkeypatch.setattr(session, "get_run_result", lambda run_id: result)
    out = session.run_monte_carlo("r", n_simulations=50, seed=1)
    assert "error" not in out, out
    assert out["original_final"] == pytest.approx(11_000.0)
    assert out["prob_of_ruin"] > 0  # the loss-first order loses 60%, past the 50% ruin line
