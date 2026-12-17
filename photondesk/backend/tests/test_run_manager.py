"""Tests for RunManager -- photontest engine bridge.

All photontest imports are mocked since the test environment
may not have photontest installed.
"""

import json
import os
import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from photondesk.db import get_connection, init_db
from photondesk.services.run_store import RunStore
from photondesk.services.run_manager import (
    RunManager,
    _import_adapter,
    _normalize_trades,
)


@pytest.fixture()
def db_conn(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("sess1", "Test", 0, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
    )
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture()
def run_store(db_conn):
    return RunStore(db_conn)


@pytest.fixture()
def manager(run_store):
    return RunManager(run_store)


# --- Mock photontest adapter results ---

MOCK_BACKTEST_RESULT = {
    "equity_curve": [100000, 100500, 101000],
    "initial_capital": 100000,
    "final_equity": 101000,
    "trades": [
        {
            "symbol": "SPY",
            "strategy_name": "TestStrat",
            "side": "long",
            "entry_date": "2020-01-15",
            "exit_date": "2020-02-10",
            "entry_price": 320.0,
            "exit_price": 325.0,
            "pnl": 500.0,
            "pnl_pct": 0.0156,
            "bars_held": 18,
        }
    ],
    "position_history": [],
    "bar_dates": ["2020-01-02", "2020-01-03", "2020-01-06"],
}

MOCK_METRICS = {
    "CAGR": 0.12,
    "Sharpe": 1.42,
    "MaxDD": -0.08,
    "PctWins": 63.0,
    "ProfitFactor": 1.85,
    "Trades": 42,
    "Sortino": 2.1,
    "Calmar": 1.5,
    "NetProfit": 12000,
    "TotalReturnPct": 12.0,
    "AvgExposure": 0.6,
    "MaxExposure": 0.95,
}

MOCK_RESULT_MODEL_DICT = {
    "run_id": "test",
    "portfolio_metrics": MOCK_METRICS,
    "strategy_metrics": [],
    "equity_curves": {"Combined": [100000, 100500, 101000]},
    "equity_dates": ["2020-01-02", "2020-01-03", "2020-01-06"],
    "drawdowns": {"Combined": [0.0, 0.0, 0.0]},
    "trades": MOCK_BACKTEST_RESULT["trades"],
}


def _build_session_config():
    return {
        "name": "TestPortfolio",
        "description": "",
        "strategies": [
            {
                "name": "RSI2",
                "side": "long",
                "entry_setup": "RSI(2) < 15",
                "exit_rule": "RSI(2) > 50",
                "setup_score": None,
                "max_positions": 5,
                "qty_type": "percent",
                "quantity": 0.2,
                "slippage": None,
                "indicators": [],
            }
        ],
        "initial_capital": 100000,
        "data_source": "demo_etf",
        "start_date": "2020-01-01",
        "end_date": "2024-01-01",
        "engine_options": {},
    }


def test_import_adapter_exposes_bridge_functions():
    adapter = _import_adapter()

    assert callable(adapter.load_data)
    assert callable(adapter.run_backtest)
    assert callable(adapter.calculate_metrics_safe)
    assert callable(adapter.convert_to_result_model)
    assert callable(adapter.run_full_backtest)
    assert hasattr(adapter.PortfolioConfig, "from_dict")
    assert callable(adapter.RunSpec)


@pytest.mark.parametrize("refusal_rows", [[], [{"reason_code": 1, "cap_owner_type": "account"}]])
@pytest.mark.parametrize(
    ("diagnostic_options", "expected_enabled"),
    [
        ({}, False),
        ({"include_pnl_attribution": True, "include_refused_entries": True}, True),
        ({"include_pnl_attribution": False, "include_refused_entries": False}, False),
    ],
)
@patch("photondesk.services.run_manager._import_adapter")
def test_execute_run_success(mock_import, manager, run_store, diagnostic_options, expected_enabled, refusal_rows):
    """Happy path: config -> run_full_backtest -> completed run."""
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_pc = MagicMock()
    mock_adapter.PortfolioConfig.from_dict.return_value = mock_pc
    mock_rm = MagicMock()
    mock_rm.exposure = {"Combined": [0., 0.5, 0.5]}
    mock_rm.equity_dates = MOCK_RESULT_MODEL_DICT["equity_dates"]
    mock_rm.equity_curves = MOCK_RESULT_MODEL_DICT["equity_curves"]
    mock_rm.drawdowns = MOCK_RESULT_MODEL_DICT["drawdowns"]
    mock_rm.trades = MOCK_RESULT_MODEL_DICT["trades"]
    mock_rm.portfolio_metrics = MOCK_METRICS
    mock_rm.entry_signal_matches = 7
    mock_rm.pnl_attribution = {"portfolio_pnl": [1.0], "account_residual": [0.0]}
    mock_rm.refused_entries = refusal_rows
    mock_rm.input_manifest = {
        "manifest_id": "executed-manifest",
        "manifest_sha256": "executed-digest",
        "engine": "photon_v3",
        "start_date": "2020-01-01",
        "end_date": "2024-01-01",
        "session": "rth",
        "timeframe": "1d",
        "data_trust": {"pit_status": "verified"},
        "semantic_field_provenance": {},
        "data_identity": {"provider": "synthetic"},
    }
    mock_rm.run_identity = {
        "declared_hash": "declared-hash",
        "data_bound_hash": "bound-hash",
    }
    mock_adapter.run_full_backtest.return_value = mock_rm

    config = _build_session_config()
    config["engine_options"].update(diagnostic_options)
    result = manager.execute_run("sess1", config)

    assert result.status == "completed"
    assert result.metrics is not None
    assert result.metrics["Sharpe"] == 1.42
    assert result.equity_series is not None
    assert "Combined" in result.equity_series["curves"]
    assert result.equity_series["exposure"] == {"Combined": [0., 0.5, 0.5]}
    assert result.run_number == 1
    assert mock_adapter.run_full_backtest.called
    assert mock_adapter.RunSpec.call_args.kwargs["engine_options"]["engine"] == "photon"
    assert mock_adapter.RunSpec.call_args.kwargs["engine_options"]["include_pnl_attribution"] is expected_enabled
    assert mock_adapter.RunSpec.call_args.kwargs["engine_options"]["include_refused_entries"] is expected_enabled
    persisted = json.loads(
        run_store._conn.execute("SELECT result_data FROM runs WHERE id = ?", (result.id,)).fetchone()[0]
    )
    assert persisted["pnl_attribution"] == mock_rm.pnl_attribution
    assert persisted["refused_entries"] == mock_rm.refused_entries
    assert result.receipt is not None
    assert result.receipt["schema_version"] == "photontest.run-receipt.v1"
    assert result.receipt["data"]["input_manifest"]["manifest_id"] == "executed-manifest"
    assert result.receipt["data"]["run_identity"]["data_bound_hash"] == "bound-hash"
    assert result.receipt["data"]["execution_preview"]["manifest_sha256"] == "executed-digest"
    assert result.entry_signal_matches == 7


@patch("photondesk.services.run_manager._import_adapter")
def test_execute_run_stores_intraday_session_labels(mock_import, manager, run_store):
    """A2-04: stored intraday curves keep the economic-session labels beside the policy."""
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_rm = MagicMock()
    mock_rm.exposure = None
    mock_rm.equity_dates = MOCK_RESULT_MODEL_DICT["equity_dates"]
    mock_rm.equity_curves = MOCK_RESULT_MODEL_DICT["equity_curves"]
    mock_rm.drawdowns = MOCK_RESULT_MODEL_DICT["drawdowns"]
    mock_rm.trades = []
    mock_rm.portfolio_metrics = MOCK_METRICS
    policy = {"kind": "economic_session", "market": "futures", "timezone": "America/New_York",
              "boundary_time": "18:00"}
    mock_rm.temporal_contract = {"timeframe": "1h", "is_intraday": True, "bars_per_session": 23,
                                 "trading_days_per_year": 252, "session_policy": policy}
    mock_rm.session_labels = [1, 1, 2]
    mock_adapter.run_full_backtest.return_value = mock_rm

    result = manager.execute_run("sess1", _build_session_config())

    assert result.status == "completed", result.error_message
    assert result.equity_series["session_policy"] == policy
    assert result.equity_series["session_labels"] == [1, 1, 2]


@patch("photondesk.services.run_manager._import_adapter")
def test_result_size_bound_fails_without_partial_success(mock_import, run_store, tmp_path):
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_adapter.PortfolioConfig.from_dict.return_value = MagicMock()
    mock_rm = MagicMock()
    mock_rm.exposure = None
    mock_rm.equity_dates = ["2020-01-02"]
    mock_rm.equity_curves = {"Combined": [100000]}
    mock_rm.drawdowns = {"Combined": [0.0]}
    mock_rm.trades = [{"symbol": "SPY", "blob": "x" * 1000}]
    mock_rm.portfolio_metrics = MOCK_METRICS
    mock_adapter.run_full_backtest.return_value = mock_rm
    manager = RunManager(
        run_store, max_result_bytes=128, database_path=tmp_path / "db",
    )

    result = manager.execute_run("sess1", _build_session_config())

    assert result.status == "failed"
    assert "PHOTONDESK_RUN_LIMIT" in result.error_message
    assert result.metrics is None
    assert result.receipt is None


@patch("photondesk.services.run_manager._import_adapter")
def test_execute_run_preserves_explicit_engine_override(mock_import, manager, run_store):
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_pc = MagicMock()
    mock_adapter.PortfolioConfig.from_dict.return_value = mock_pc
    mock_rm = MagicMock()
    mock_rm.exposure = None
    mock_rm.equity_dates = MOCK_RESULT_MODEL_DICT["equity_dates"]
    mock_rm.equity_curves = MOCK_RESULT_MODEL_DICT["equity_curves"]
    mock_rm.drawdowns = MOCK_RESULT_MODEL_DICT["drawdowns"]
    mock_rm.trades = MOCK_RESULT_MODEL_DICT["trades"]
    mock_rm.portfolio_metrics = MOCK_METRICS
    mock_adapter.run_full_backtest.return_value = mock_rm

    config = _build_session_config()
    config["engine_options"] = {"engine": "advanced_fast"}

    result = manager.execute_run("sess1", config)

    assert result.status == "completed"
    assert mock_adapter.RunSpec.call_args.kwargs["engine_options"]["engine"] == "advanced_fast"


@patch("photondesk.services.run_manager._import_adapter")
def test_execute_run_failure(mock_import, manager, run_store):
    """Engine failure -> run marked as failed with error message."""
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_adapter.PortfolioConfig.from_dict.side_effect = ValueError("Bad config")

    config = _build_session_config()
    result = manager.execute_run("sess1", config)

    assert result.status == "failed"
    assert "Bad config" in result.error_message


@patch("photondesk.services.run_manager._import_adapter")
def test_execute_run_records_duration(mock_import, manager, run_store):
    """Duration is recorded in milliseconds."""
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_pc = MagicMock()
    mock_adapter.PortfolioConfig.from_dict.return_value = mock_pc
    mock_rm = MagicMock()
    mock_rm.exposure = None
    mock_rm.equity_dates = ["2020-01-02"]
    mock_rm.equity_curves = {"Combined": [100000]}
    mock_rm.drawdowns = {"Combined": [0.0]}
    mock_rm.trades = []
    mock_rm.portfolio_metrics = MOCK_METRICS
    mock_adapter.run_full_backtest.return_value = mock_rm

    config = _build_session_config()
    result = manager.execute_run("sess1", config)

    assert result.duration_ms is not None
    assert result.duration_ms >= 0


@patch("photondesk.services.run_manager._import_adapter")
def test_execute_run_no_photontest(mock_import, manager):
    """When photontest is not installed, run fails with clear error."""
    mock_import.side_effect = ImportError("No module named 'photontest'")

    config = _build_session_config()
    result = manager.execute_run("sess1", config)

    assert result.status == "failed"
    assert "photontest" in result.error_message.lower()


def test_run_store_persists_logs(db_conn):
    """Logs are stored on complete_run and readable via get()."""
    store = RunStore(db_conn)
    run = store.create_run("sess1", {"name": "Test"}, "demo_etf")
    test_logs = [
        {"ts": 1000, "type": "progress", "level": "info", "phase": "load_data", "percent": 0, "message": "Starting"},
        {"ts": 2000, "type": "log", "level": "warning", "message": "Missing bars"},
    ]
    store.complete_run(
        run_id=run.id, metrics={"Sharpe": 1.0}, equity_series={"dates": []},
        trades=[], duration_ms=100, logs=test_logs,
    )
    loaded = store.get(run.id)
    assert loaded.logs == test_logs


def test_run_store_persists_logs_on_failure(db_conn):
    """Logs are stored on fail_run and readable via get()."""
    store = RunStore(db_conn)
    run = store.create_run("sess1", {"name": "Test"}, "demo_etf")
    test_logs = [
        {"ts": 1000, "type": "log", "level": "info", "message": "Starting"},
        {"ts": 2000, "type": "error", "level": "error", "message": "Traceback..."},
    ]
    store.fail_run(run.id, "Boom", duration_ms=50, logs=test_logs)
    loaded = store.get(run.id)
    assert loaded.logs == test_logs
    assert loaded.status == "failed"


def test_run_store_warning_count_in_summary(db_conn):
    """list_runs returns warning_count derived from logs."""
    store = RunStore(db_conn)
    run = store.create_run("sess1", {"name": "Test"}, "demo_etf")
    logs = [
        {"ts": 1000, "type": "log", "level": "info", "message": "ok"},
        {"ts": 2000, "type": "log", "level": "warning", "message": "warn1"},
        {"ts": 3000, "type": "log", "level": "warning", "message": "warn2"},
        {"ts": 4000, "type": "error", "level": "error", "message": "err"},
    ]
    store.complete_run(
        run_id=run.id, metrics={"Sharpe": 1.0}, equity_series={"dates": []},
        trades=[], duration_ms=100, logs=logs,
    )
    summaries = store.list_runs("sess1")
    assert len(summaries) == 1
    assert summaries[0].warning_count == 3


@patch("photondesk.services.run_manager._import_adapter")
def test_execute_run_persists_logs(mock_import, manager, run_store):
    """execute_run persists adapter progress events as logs."""
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_pc = MagicMock()
    mock_adapter.PortfolioConfig.from_dict.return_value = mock_pc
    mock_rm = MagicMock()
    mock_rm.exposure = None
    mock_rm.equity_dates = ["2020-01-02"]
    mock_rm.equity_curves = {"Combined": [100000]}
    mock_rm.drawdowns = {"Combined": [0.0]}
    mock_rm.trades = []
    mock_rm.portfolio_metrics = MOCK_METRICS
    mock_adapter.run_full_backtest.return_value = mock_rm

    config = _build_session_config()
    result = manager.execute_run("sess1", config)

    assert result.status == "completed"
    assert result.logs is not None
    assert mock_adapter.run_full_backtest.called
    call_args = mock_adapter.run_full_backtest.call_args
    assert call_args.args[2] is not None  # emit callback


@patch("photondesk.services.run_manager._import_adapter")
def test_execute_run_failure_persists_traceback_in_logs(mock_import, manager, run_store):
    """On failure, traceback is stored in logs."""
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_adapter.PortfolioConfig.from_dict.side_effect = ValueError("Bad config")

    config = _build_session_config()
    result = manager.execute_run("sess1", config)

    assert result.status == "failed"
    assert result.logs is not None
    assert len(result.logs) >= 1
    error_log = result.logs[-1]
    assert error_log["type"] == "error"
    assert error_log["level"] == "error"
    assert "Bad config" in error_log["message"]


# --- Cancel-registry leak guard (FF4) ---
#
# `_run_core` flips no flag itself, but the cancel registry (`_cancelled_runs`)
# used to retain a run-id forever once cancel was requested. Over a long-lived
# server with many cancelled runs this set leaks slowly. FF4 has `_run_core`
# drop the run-id from the registry on every terminal path (completed / failed /
# cancelled) and caps the set as a backstop, mirroring the bounded `_run_replay`.


@patch("photondesk.services.run_manager._import_adapter")
def test_run_core_clears_cancel_flag_on_success(mock_import, manager, run_store):
    """A successful run must not leave its id in the cancel registry."""
    from photondesk.services import run_manager as rm

    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_adapter.PortfolioConfig.from_dict.return_value = MagicMock()
    mock_rm = MagicMock()
    mock_rm.exposure = None
    mock_rm.equity_dates = ["2020-01-02"]
    mock_rm.equity_curves = {"Combined": [100000]}
    mock_rm.drawdowns = {"Combined": [0.0]}
    mock_rm.trades = []
    mock_rm.portfolio_metrics = MOCK_METRICS
    mock_adapter.run_full_backtest.return_value = mock_rm

    result = manager.execute_run("sess1", _build_session_config())
    assert result.status == "completed"
    assert not rm.is_run_cancelled(result.id)
    assert result.id not in rm._cancelled_runs


@patch("photondesk.services.run_manager._import_adapter")
def test_run_core_clears_cancel_flag_on_failure(mock_import, manager, run_store):
    """A failed run must not leave its id in the cancel registry."""
    from photondesk.services import run_manager as rm

    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_adapter.PortfolioConfig.from_dict.side_effect = ValueError("Bad config")

    result = manager.execute_run("sess1", _build_session_config())
    assert result.status == "failed"
    assert result.id not in rm._cancelled_runs


def test_run_core_discards_cancel_flag_on_cancelled_path(run_store):
    """When cancelled, `_run_core` discards the run-id from the registry.

    The synchronous engine call can't be hard-killed, but the emit() boundary
    raises RunCancelledError; that terminal path must clear the flag so the set
    doesn't accumulate one entry per cancelled run for the life of the server.
    """
    from photondesk.services import run_manager as rm

    manager = RunManager(run_store)
    run = run_store.create_run("sess1", _build_session_config(), "demo_etf")
    rm.request_cancel(run.id)
    assert rm.is_run_cancelled(run.id)

    # Cancelled-before-start path: _run_core returns early and clears the flag.
    manager._run_core(run.id, _build_session_config())
    assert run.id not in rm._cancelled_runs


def test_cancelled_runs_set_is_bounded(run_store):
    """The cancel registry can't grow without bound across many cancelled runs."""
    from photondesk.services import run_manager as rm

    rm._cancelled_runs.clear()
    try:
        cap = rm._CANCELLED_MAX_RUNS
        for i in range(cap + 50):
            rm.request_cancel(f"cancel-{i}")
        assert len(rm._cancelled_runs) <= cap
    finally:
        rm._cancelled_runs.clear()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group assertion")
def test_cancel_run_terminates_owned_worker_process(run_store):
    manager = RunManager(run_store)
    run = run_store.create_run("sess1", _build_session_config(), "demo_etf")
    assert run_store.mark_running(run.id)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    with manager._process_lock:
        manager._active_processes[run.id] = proc
    cancelled = manager.cancel_run(run.id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert proc.poll() is not None


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group fixture")
@patch("photondesk.services.run_manager._import_adapter")
def test_cancelled_worker_releases_capacity_slot(mock_import, run_store, monkeypatch):
    monkeypatch.setenv("PHOTONTEST_PERSISTENT_WORKER", "0")  # the fresh-subprocess path
    manager = RunManager(run_store, max_concurrent_runs=1)
    run = run_store.create_run("sess1", _build_session_config(), "demo_etf")
    adapter = MagicMock()
    pc = MagicMock()
    pc.name = "TestPortfolio"
    pc.data_source = "demo_etf"
    pc.start_date = "2020-01-01"
    pc.end_date = "2024-01-01"
    pc.initial_capital = 100000
    pc.to_json.return_value = "{}"
    adapter.PortfolioConfig.from_dict.return_value = pc
    adapter.RunSpec.return_value.to_json.return_value = "{}"
    mock_import.return_value = adapter

    real_popen = subprocess.Popen
    sleeper = lambda *args, **kwargs: real_popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    with patch("photondesk.services.run_manager.subprocess.Popen", side_effect=sleeper):
        thread = threading.Thread(
            target=manager._run_worker_core,
            args=(run.id, _build_session_config()),
        )
        thread.start()
        deadline = time.monotonic() + 5
        while run.id not in manager._active_processes and time.monotonic() < deadline:
            time.sleep(0.01)
        assert run.id in manager._active_processes
        manager.cancel_run(run.id)
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert manager._slots.acquire(blocking=False)
    manager._slots.release()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group fixture")
@patch("photondesk.services.run_manager._import_adapter")
def test_cancel_on_the_long_lived_worker_kills_it_and_the_next_run_gets_a_fresh_one(
    mock_import, run_store, monkeypatch, tmp_path,
):
    monkeypatch.setenv("PHOTONTEST_GUI_DUMMY_STEP_SECONDS", "5")
    manager = RunManager(run_store, max_concurrent_runs=1)
    adapter = MagicMock()
    pc = MagicMock()
    pc.name, pc.data_source, pc.start_date, pc.end_date, pc.initial_capital = (
        "TestPortfolio", "demo_etf", "2020-01-01", "2024-01-01", 100000)
    pc.to_json.return_value = "{}"
    adapter.PortfolioConfig.from_dict.return_value = pc
    adapter.RunSpec.return_value.to_json.return_value = "{}"
    mock_import.return_value = adapter
    host = manager._worker_host
    real_start = host.start
    host.start = lambda spec, artifact, mode: real_start(spec, artifact, "dummy")  # a slow run
    try:
        run = run_store.create_run("sess1", _build_session_config(), "demo_etf")
        thread = threading.Thread(target=manager._run_worker_core, args=(run.id, _build_session_config()))
        thread.start()
        assert _wait_for(lambda: run.id in manager._active_processes)
        handle = manager._active_processes[run.id]
        assert hasattr(handle, "_host")  # the long-lived worker, not a fresh subprocess
        manager.cancel_run(run.id)
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert run_store.get(run.id).status == "cancelled"
        assert handle.poll() is not None
        with pytest.raises(ProcessLookupError):
            os.kill(handle.pid, 0)
        assert manager._slots.acquire(blocking=False)
        manager._slots.release()
        (tmp_path / "run_spec.json").write_text("{}")
        nxt = real_start(str(tmp_path / "run_spec.json"), str(tmp_path), "dummy")
        assert nxt is not None and nxt.pid != handle.pid
    finally:
        manager.close()


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def test_run_above_the_limit_waits_for_a_slot_then_runs(run_store):
    """Phase 3: a run above the concurrency limit queues instead of failing."""
    from photondesk.services import run_manager as rm

    manager = RunManager(run_store, max_concurrent_runs=1)
    assert manager._slots.acquire(blocking=False)  # another run holds the only slot
    run = run_store.create_run("sess1", _build_session_config(), "demo_etf")
    events = []
    with patch.object(rm, "_publish_run_event", side_effect=lambda _, e: events.append(e)), \
            patch.object(rm, "_import_adapter", side_effect=RuntimeError("engine reached")):
        thread = threading.Thread(target=manager._run_worker_core, args=(run.id, _build_session_config()))
        thread.start()
        assert _wait_for(lambda: any(e.get("phase") == "queued" for e in events))
        assert run_store.get(run.id).status == "pending"  # waiting, not failed
        manager._slots.release()  # the other run finishes
        thread.join(timeout=5)
    assert not thread.is_alive()
    # It ran: it reached the engine (stubbed to fail here).
    assert run_store.get(run.id).status == "failed"
    assert "engine reached" in run_store.get(run.id).error_message
    assert manager._slots.acquire(blocking=False)  # slot returned
    manager._slots.release()


def test_queued_run_can_be_cancelled_without_taking_a_slot(run_store):
    from photondesk.services import run_manager as rm

    manager = RunManager(run_store, max_concurrent_runs=1)
    assert manager._slots.acquire(blocking=False)
    run = run_store.create_run("sess1", _build_session_config(), "demo_etf")
    events = []
    try:
        with patch.object(rm, "_publish_run_event", side_effect=lambda _, e: events.append(e)):
            thread = threading.Thread(target=manager._run_worker_core, args=(run.id, _build_session_config()))
            thread.start()
            assert _wait_for(lambda: any(e.get("phase") == "queued" for e in events))
            manager.cancel_run(run.id)
            thread.join(timeout=5)
    finally:
        manager._slots.release()
    assert not thread.is_alive()
    assert run_store.get(run.id).status == "cancelled"
    assert events[-1]["type"] == "cancelled"
    assert manager._slots.acquire(blocking=False)  # the held slot is the only one taken
    manager._slots.release()


def test_run_started_during_engine_warmup_says_so(run_store):
    from types import SimpleNamespace
    from photondesk.services import run_manager as rm

    manager = RunManager(run_store, warmup=SimpleNamespace(running=True, needed_for=lambda options: True))
    run = run_store.create_run("sess1", _build_session_config(), "demo_etf")
    events = []
    with patch.object(rm, "_publish_run_event", side_effect=lambda _, e: events.append(e)), \
            patch.object(rm, "_import_adapter", side_effect=RuntimeError("stop")):
        manager._run_worker_core(run.id, _build_session_config())
    messages = [e.get("message", "") for e in events if e.get("type") == "progress"]
    assert any("warm-up still running" in m for m in messages)


def test_rust_core_run_during_warmup_says_nothing_about_a_compile(run_store):
    from types import SimpleNamespace
    from photondesk.services import run_manager as rm

    asked = []
    warmup = SimpleNamespace(running=True, needed_for=lambda options: asked.append(options) or False)
    manager = RunManager(run_store, warmup=warmup)
    config = _build_session_config()
    run = run_store.create_run("sess1", config, "demo_etf")
    events = []
    with patch.object(rm, "_publish_run_event", side_effect=lambda _, e: events.append(e)), \
            patch.object(rm, "_import_adapter", side_effect=RuntimeError("stop")):
        manager._run_worker_core(run.id, config)
    assert asked == [config.get("engine_options")]
    assert not any("compile" in str(e.get("message", "")) for e in events)


# --- Trade strategy-name normalization (P0-4 multi-strategy breakdown) ---
#
# The photontest adapter tags trades with `strategy` (NOT `strategy_name`),
# which is what real multi-strategy runs return. The PhotonDesk frontend reads
# `strategy_name`, so without normalization every real trade collapses to
# "Portfolio" and the Strategies breakdown never renders. These tests use the
# REAL trade shape (only `strategy`, no `strategy_name`).

# Real engine trade shape: `strategy` set, `strategy_name` absent.
MOCK_REAL_MULTI_STRATEGY_TRADES = [
    {
        "symbol": "AAA",
        "strategy": "AlphaCross",
        "side": "long",
        "entry_date": 5,
        "exit_date": 12,
        "entry_price": 100.0,
        "exit_price": 110.0,
        "pnl": 1000.0,
        "pnl_pct": 0.10,
        "bars_held": 7,
    },
    {
        "symbol": "BBB",
        "strategy": "BetaCross",
        "side": "long",
        "entry_date": 8,
        "exit_date": 20,
        "entry_price": 50.0,
        "exit_price": 47.0,
        "pnl": -300.0,
        "pnl_pct": -0.06,
        "bars_held": 12,
    },
]


def test_normalize_trades_populates_strategy_name_from_strategy():
    """Real engine trades carry `strategy`; we must derive `strategy_name`."""
    out = _normalize_trades(MOCK_REAL_MULTI_STRATEGY_TRADES)

    assert [t["strategy_name"] for t in out] == ["AlphaCross", "BetaCross"]
    # Original `strategy` key preserved.
    assert [t["strategy"] for t in out] == ["AlphaCross", "BetaCross"]


def test_normalize_trades_prefers_existing_strategy_name():
    out = _normalize_trades([
        {"symbol": "X", "strategy_name": "Explicit", "strategy": "Other", "pnl": 1.0},
    ])
    assert out[0]["strategy_name"] == "Explicit"


def test_normalize_trades_does_not_mutate_input():
    src = [{"symbol": "X", "strategy": "S", "pnl": 1.0}]
    _normalize_trades(src)
    assert "strategy_name" not in src[0]


def test_normalize_trades_handles_empty_and_none():
    assert _normalize_trades([]) == []
    assert _normalize_trades(None) == []


# --- Per-trade pnl_pct normalization (bug #2: Trades P&L% = NaN%) ---
#
# The real engine emits `shares` + `entry_price` + `pnl`
# but NO `pnl_pct`, so TradesTab.tsx renders
# `(trade.pnl_pct * 100)` => "NaN%". `_normalize_trades` must derive a DECIMAL
# FRACTION pnl_pct (the UI multiplies by 100). Real trades expose `shares`, not
# `quantity`.


def test_normalize_trades_derives_pnl_pct_from_shares_when_absent():
    """pnl / (abs(shares) * entry_price), as a decimal fraction."""
    out = _normalize_trades([
        {"symbol": "SPY", "side": "long", "entry_price": 100.0,
         "exit_price": 110.0, "shares": 50.0, "pnl": 500.0},
    ])
    # 500 / (50 * 100) = 0.1
    assert out[0]["pnl_pct"] == pytest.approx(0.1)


def test_normalize_trades_uses_abs_shares_for_short_pnl_basis():
    """Shares may be negative for shorts; the cost basis uses |shares|."""
    out = _normalize_trades([
        {"symbol": "X", "side": "short", "entry_price": 100.0,
         "exit_price": 90.0, "shares": -50.0, "pnl": 500.0},
    ])
    # 500 / (|−50| * 100) = 0.1
    assert out[0]["pnl_pct"] == pytest.approx(0.1)


def test_normalize_trades_preserves_existing_pnl_pct():
    """A finite engine-supplied pnl_pct is kept as-is (no clobber)."""
    out = _normalize_trades([
        {"symbol": "X", "side": "long", "entry_price": 100.0,
         "exit_price": 110.0, "shares": 50.0, "pnl": 500.0, "pnl_pct": 0.42},
    ])
    assert out[0]["pnl_pct"] == 0.42


def test_normalize_trades_price_return_fallback_when_no_shares():
    """No shares basis => side-aware price return (exit/entry - 1)."""
    long_out = _normalize_trades([
        {"symbol": "X", "side": "long", "entry_price": 100.0, "exit_price": 110.0},
    ])
    assert long_out[0]["pnl_pct"] == pytest.approx(0.10)

    short_out = _normalize_trades([
        {"symbol": "Y", "side": "short", "entry_price": 100.0, "exit_price": 90.0},
    ])
    # short profits when price falls: (90/100 - 1) * -1 = +0.10
    assert short_out[0]["pnl_pct"] == pytest.approx(0.10)


def test_normalize_trades_guards_zero_and_nan_basis():
    """Zero/missing/NaN basis or non-finite result => pnl_pct = 0.0, finite."""
    import math

    out = _normalize_trades([
        {"symbol": "A", "side": "long", "entry_price": 0.0, "shares": 0.0, "pnl": 5.0},
        {"symbol": "B", "side": "long", "pnl": 5.0},
        {"symbol": "C", "side": "long", "entry_price": float("nan"),
         "exit_price": 110.0},
    ])
    for t in out:
        assert "pnl_pct" in t
        assert math.isfinite(t["pnl_pct"])
        assert t["pnl_pct"] == 0.0


def test_normalize_trades_does_not_mutate_input_pnl_pct():
    src = [{"symbol": "X", "side": "long", "entry_price": 100.0,
            "shares": 50.0, "pnl": 500.0}]
    _normalize_trades(src)
    assert "pnl_pct" not in src[0]


def test_normalize_trades_futures_pnl_pct_uses_point_value_basis():
    """Futures pnl already scales by point_value (engine: pnl=(exit-entry)*shares*side*pv);
    the cost basis must scale by the SAME multiplier so pnl_pct is the true per-point
    return, NOT inflated by point_value (P1.13)."""
    out = _normalize_trades([
        {"symbol": "ES", "side": "long", "entry_price": 100.0,
         "exit_price": 102.0, "shares": 2.0, "pnl": 200.0, "point_value": 50.0},
    ])
    # pnl = (102-100)*2*50 = 200; basis = |2| * 100 * 50 = 10000 => 200/10000 = 0.02
    # (the true per-point return = 102/100 - 1). WITHOUT the point_value basis this
    # would be 200/(2*100) = 1.0 (100%), inflated 50x.
    assert out[0]["pnl_pct"] == pytest.approx(0.02)


def test_normalize_trades_futures_pnl_pct_short_uses_point_value_basis():
    """Short futures: shares negative; basis uses |shares| * entry * point_value."""
    out = _normalize_trades([
        {"symbol": "ES", "side": "short", "entry_price": 100.0,
         "exit_price": 98.0, "shares": -2.0, "pnl": 200.0, "point_value": 50.0},
    ])
    # pnl = (98-100)*(-2)*50 = 200; basis = |-2| * 100 * 50 = 10000 => 0.02
    assert out[0]["pnl_pct"] == pytest.approx(0.02)


def test_normalize_trades_pnl_pct_point_value_defaults_to_one():
    """Equities/crypto carry no point_value (or 1.0) => basis unchanged (= |shares|*entry)."""
    out = _normalize_trades([
        {"symbol": "SPY", "side": "long", "entry_price": 100.0,
         "exit_price": 110.0, "shares": 50.0, "pnl": 500.0},
    ])
    # 500 / (50 * 100 * 1.0) = 0.1
    assert out[0]["pnl_pct"] == pytest.approx(0.1)


def test_normalize_trades_pnl_pct_zero_point_value_falls_back_to_one():
    """A degenerate point_value of 0 must NOT zero the basis (avoid div-by-zero);
    treat it as the 1.0 default."""
    import math

    out = _normalize_trades([
        {"symbol": "SPY", "side": "long", "entry_price": 100.0,
         "exit_price": 110.0, "shares": 50.0, "pnl": 500.0, "point_value": 0.0},
    ])
    assert out[0]["pnl_pct"] == pytest.approx(0.1)
    assert math.isfinite(out[0]["pnl_pct"])


# --- Per-trade depth: quantity + R-multiple (L3) ---
#
# The real engine emits per-trade `mae_pnl`/`mfe_pnl` as a signed FRACTION of the
# entry value (worst/best move from the fill to a bar's low/high) + `shares` but NO
# `quantity` (the PhotonDesk contract name) and NO `r_multiple`. `_normalize_trades`
# must surface `quantity` from `shares`, turn the excursions into money
# (fraction * |shares| * entry_price * point_value) and derive
# `r_multiple` = pnl / |MAE $| (realized return per unit of risk taken).


def test_normalize_trades_surfaces_quantity_from_shares():
    """Real trades carry `shares`; the contract field is `quantity`."""
    out = _normalize_trades([
        {"symbol": "SPY", "side": "long", "entry_price": 100.0,
         "exit_price": 110.0, "shares": 50.0, "pnl": 500.0},
    ])
    assert out[0]["quantity"] == pytest.approx(50.0)
    # original `shares` preserved
    assert out[0]["shares"] == pytest.approx(50.0)


def test_normalize_trades_quantity_uses_abs_for_short_shares():
    """Shorts carry negative shares; quantity is the magnitude."""
    out = _normalize_trades([
        {"symbol": "X", "side": "short", "entry_price": 100.0,
         "exit_price": 90.0, "shares": -50.0, "pnl": 500.0},
    ])
    assert out[0]["quantity"] == pytest.approx(50.0)


def test_normalize_trades_prefers_existing_quantity():
    """A finite engine-supplied quantity is kept as-is (no clobber)."""
    out = _normalize_trades([
        {"symbol": "X", "side": "long", "entry_price": 100.0,
         "exit_price": 110.0, "shares": 50.0, "pnl": 500.0, "quantity": 7.0},
    ])
    assert out[0]["quantity"] == pytest.approx(7.0)


def test_normalize_trades_derives_r_multiple_from_mae():
    """r_multiple = pnl / |MAE $|, with the engine's fraction MAE turned into money."""
    out = _normalize_trades([
        {"symbol": "SPY", "side": "long", "entry_price": 100.0,
         "exit_price": 110.0, "shares": 50.0, "pnl": 500.0, "mae_pnl": -0.05,
         "mfe_pnl": 0.12},
    ])
    # MAE $ = -0.05 * 50 * 100 = -250; 500 / 250 = 2.0. (The old pnl / |fraction| read 10,000R.)
    assert out[0]["mae_pnl"] == pytest.approx(-250.0)
    assert out[0]["mfe_pnl"] == pytest.approx(600.0)
    assert out[0]["r_multiple"] == pytest.approx(2.0)


def test_normalize_trades_excursions_scale_by_point_value_and_short_size():
    """Futures: the entry value includes the contract multiplier; short shares use |shares|."""
    out = _normalize_trades([
        {"symbol": "ES", "side": "short", "entry_price": 5000.0, "exit_price": 4950.0,
         "shares": -2.0, "point_value": 50.0, "pnl": 5000.0, "mae_pnl": -0.004,
         "mfe_pnl": 0.012},
    ])
    # entry value 2 * 5000 * 50 = 500,000: MAE $ -2,000, MFE $ 6,000, R 2.5
    assert out[0]["mae_pnl"] == pytest.approx(-2000.0)
    assert out[0]["mfe_pnl"] == pytest.approx(6000.0)
    assert out[0]["r_multiple"] == pytest.approx(2.5)


def test_normalize_trades_r_multiple_negative_for_losers():
    out = _normalize_trades([
        {"symbol": "X", "side": "long", "entry_price": 100.0,
         "exit_price": 95.0, "shares": 50.0, "pnl": -250.0, "mae_pnl": -0.06},
    ])
    # MAE $ -300; -250 / 300 = -0.833...
    assert out[0]["r_multiple"] == pytest.approx(-250.0 / 300.0)


def test_normalize_trades_r_multiple_none_without_mae():
    """No adverse MAE (missing/zero/NaN/no entry value) => r_multiple is None, not a crash/inf."""
    no_mae = _normalize_trades([
        {"symbol": "A", "side": "long", "entry_price": 100.0,
         "shares": 50.0, "pnl": 500.0},
    ])
    assert no_mae[0]["r_multiple"] is None
    assert "mae_pnl" not in no_mae[0]

    zero_mae = _normalize_trades([
        {"symbol": "B", "side": "long", "entry_price": 100.0,
         "shares": 50.0, "pnl": 500.0, "mae_pnl": 0.0},
    ])
    assert zero_mae[0]["r_multiple"] is None

    nan_mae = _normalize_trades([
        {"symbol": "C", "side": "long", "entry_price": 100.0,
         "shares": 50.0, "pnl": 500.0, "mae_pnl": float("nan")},
    ])
    assert nan_mae[0]["r_multiple"] is None
    assert nan_mae[0]["mae_pnl"] is None

    no_size = _normalize_trades([
        {"symbol": "D", "side": "long", "entry_price": 100.0, "pnl": 500.0, "mae_pnl": -0.05},
    ])
    assert no_size[0]["mae_pnl"] is None
    assert no_size[0]["r_multiple"] is None


def test_normalize_trades_prefers_existing_r_multiple():
    out = _normalize_trades([
        {"symbol": "X", "side": "long", "entry_price": 100.0, "shares": 50.0,
         "pnl": 500.0, "mae_pnl": -0.05, "r_multiple": 9.9},
    ])
    assert out[0]["r_multiple"] == pytest.approx(9.9)


def test_normalize_trades_depth_does_not_mutate_input():
    src = [{"symbol": "X", "side": "long", "entry_price": 100.0,
            "shares": 50.0, "pnl": 500.0, "mae_pnl": -0.05}]
    _normalize_trades(src)
    assert "quantity" not in src[0]
    assert "r_multiple" not in src[0]


@patch("photondesk.services.run_manager._import_adapter")
def test_stored_run_trades_carry_strategy_name(mock_import, manager, run_store):
    """End-to-end: a multi-strategy run whose engine trades only have `strategy`
    must surface `strategy_name` on the stored/returned RunOut.trades, grouping
    into the correct N>1 strategies (not collapsing to a single 'Portfolio')."""
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_adapter.PortfolioConfig.from_dict.return_value = MagicMock()
    mock_rm = MagicMock()
    mock_rm.exposure = None
    mock_rm.equity_dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    mock_rm.equity_curves = {
        "Combined": [100000, 100500, 101000],
        "Strategy: AlphaCross [alloc]": [50000, 50500, 51000],
        "Strategy: BetaCross [alloc]": [50000, 50000, 50000],
    }
    mock_rm.drawdowns = {"Combined": [0.0, 0.0, 0.0]}
    mock_rm.trades = MOCK_REAL_MULTI_STRATEGY_TRADES
    mock_rm.portfolio_metrics = MOCK_METRICS
    mock_adapter.run_full_backtest.return_value = mock_rm

    result = manager.execute_run("sess1", _build_session_config())

    assert result.status == "completed"
    assert result.trades is not None
    names = {t.get("strategy_name") for t in result.trades}
    assert names == {"AlphaCross", "BetaCross"}
    assert None not in names

    # Confirm it survives a round-trip through the store (JSON-serialized).
    reloaded = run_store.get(result.id)
    reloaded_names = {t.get("strategy_name") for t in reloaded.trades}
    assert reloaded_names == {"AlphaCross", "BetaCross"}


# Real engine futures trade shape: `point_value` is the contract multiplier and
# the engine's `pnl` is ALREADY scaled by it (pnl = (exit-entry)*shares*side*pv);
# the engine emits `shares` but no `pnl_pct`/`quantity`. This trade has
# point_value != 1, so it is the multiplier-aware case the equity tests can't catch.
MOCK_FUTURES_TRADE = {
    "symbol": "ES",
    "strategy": "ESBreakout",
    "side": "long",
    "entry_date": 5,
    "exit_date": 12,
    "entry_price": 4000.0,
    "exit_price": 4040.0,
    "shares": 3.0,
    "point_value": 50.0,
    # pnl = (4040-4000) * 3 * 50 = 6000  (engine already applied point_value)
    "pnl": 6000.0,
    "bars_held": 7,
}


@patch("photondesk.services.run_manager._import_adapter")
def test_futures_point_value_trade_through_normalize_boundary(
    mock_import, manager, run_store
):
    """End-to-end (P2.11): a futures trade with `point_value != 1` flowing through
    the run_manager normalize/contract boundary and the store round-trip reports a
    self-consistent pnl / pnl_pct / notional.

    Asserts the full financial contract jointly (not just `pnl_pct` in isolation,
    which the `_derive_pnl_pct` unit tests already cover):
      - `pnl` is preserved verbatim (the engine already scaled it by point_value),
      - the notional basis is the multiplier-aware `|shares| * entry_price * point_value`,
      - `pnl_pct` equals `pnl / notional` (the true per-point return), NOT inflated
        `point_value x` (P1.13),
      - `quantity` is surfaced from `|shares|`.
    The accounting identity `pnl_pct == pnl / notional` must hold across the boundary.
    """
    mock_adapter = MagicMock()
    mock_import.return_value = mock_adapter
    mock_adapter.PortfolioConfig.from_dict.return_value = MagicMock()
    mock_rm = MagicMock()
    mock_rm.exposure = None
    mock_rm.equity_dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    mock_rm.equity_curves = {"Combined": [100000, 106000, 106000]}
    mock_rm.drawdowns = {"Combined": [0.0, 0.0, 0.0]}
    mock_rm.trades = [dict(MOCK_FUTURES_TRADE)]
    mock_rm.portfolio_metrics = MOCK_METRICS
    mock_adapter.run_full_backtest.return_value = mock_rm

    result = manager.execute_run("sess1", _build_session_config())

    assert result.status == "completed"
    assert result.trades is not None and len(result.trades) == 1

    # Hand-computed contract for this trade.
    entry, shares, pv, pnl = 4000.0, 3.0, 50.0, 6000.0
    notional = abs(shares) * entry * pv  # = 600_000
    expected_pct = pnl / notional        # = 0.01  (= 4040/4000 - 1, the per-point return)

    for trade in (result.trades[0], run_store.get(result.id).trades[0]):
        # pnl is preserved verbatim (engine already point_value-scaled).
        assert trade["pnl"] == pytest.approx(6000.0)
        # quantity surfaced from |shares|.
        assert trade["quantity"] == pytest.approx(3.0)
        # pnl_pct is the multiplier-aware per-point return, not inflated 50x.
        assert trade["pnl_pct"] == pytest.approx(expected_pct)
        assert trade["pnl_pct"] == pytest.approx(0.01)
        # Accounting identity across the boundary: pct recovers pnl / notional.
        assert trade["pnl"] == pytest.approx(trade["pnl_pct"] * notional)
        # Sanity: WITHOUT the point_value basis this would be 6000/(3*4000)=0.5 (50x).
        assert trade["pnl_pct"] != pytest.approx(pnl / (abs(shares) * entry))
def test_public_run_error_has_stable_code_correlation_and_redaction() -> None:
    from photondesk.services.run_manager import _public_run_error

    code, message = _public_run_error(
        OSError(r"failed C:\Users\alice\private\prices.csv token=supersecret"),
        "run-123",
    )
    assert code == "PHOTONDESK_IO_ERROR"
    assert message.startswith("[PHOTONDESK_IO_ERROR]")
    assert "run_id=run-123" in message
    assert r"C:\Users\alice\private\prices.csv" in message
    assert "supersecret" not in message
    assert "[redacted]" in message
