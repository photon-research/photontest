"""Tests for the canonical app-services RunManager with process isolation."""

import tempfile
import time
from pathlib import Path

import pytest

from photontest.app_services.domain.models import RunSpec, RunStatus
from photontest.app_services.services.result_store import ResultStore
from photontest.app_services.services.run_manager import RunManager
from photontest.app_services.worker.protocol import ProgressEvent, ResultEvent


@pytest.fixture
def temp_manager():
    """Create RunManager with temporary storage."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ResultStore(data_dir=Path(tmpdir))
        manager = RunManager(store)
        try:
            yield manager, store
        finally:
            manager.shutdown()


def _wait_for_terminal_run(manager, store, run_id: str, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    terminal = {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}
    last = None
    while time.monotonic() < deadline:
        last = store.get_run(run_id)
        if (
            last is not None
            and last.status in terminal
            and not manager.is_running(run_id)
        ):
            return last
        time.sleep(0.1)
    return last


class TestRunManager:
    def test_shutdown_reaps_active_worker_before_store_cleanup(self, tmp_path):
        store = ResultStore(data_dir=tmp_path)
        manager = RunManager(store)
        spec = RunSpec("TestPort", "data.csv", "2024-01-01", "2024-12-31")
        record = manager.start_run(spec, mode="dummy")

        manager.shutdown()

        assert not manager.is_running(record.run_id)
        assert manager.get_active_runs() == []
        assert not manager.reader_threads_alive()

    def test_start_dummy_run(self, temp_manager, monkeypatch):
        manager, store = temp_manager
        monkeypatch.setenv("PHOTONTEST_GUI_DUMMY_STEP_SECONDS", "0.02")
        spec = RunSpec("TestPort", "data.csv", "2024-01-01", "2024-12-31")
        events = []

        def on_event(e):
            events.append(e)

        record = manager.start_run(spec, on_event=on_event, mode="dummy")
        assert record.status == RunStatus.RUNNING
        assert manager.is_running(record.run_id)
        final = _wait_for_terminal_run(manager, store, record.run_id, timeout=60.0)
        assert final is not None
        assert final.status == RunStatus.COMPLETED
        assert final.progress_pct == 100.0
        # Check events received
        progress_events = [e for e in events if isinstance(e, ProgressEvent)]
        assert len(progress_events) > 0
        result_events = [e for e in events if isinstance(e, ResultEvent)]
        assert len(result_events) == 1
        assert result_events[0].success is True
        # Check result saved
        result = store.load_result(record.run_id)
        assert result is not None
        assert "CAGR" in result.portfolio_metrics

    def test_cancel_run(self, temp_manager):
        manager, store = temp_manager
        spec = RunSpec("TestPort", "data.csv", "2024-01-01", "2024-12-31")
        record = manager.start_run(spec, mode="dummy")
        time.sleep(0.5)  # Let it start
        assert manager.is_running(record.run_id)
        # Cancel
        cancelled = manager.cancel_run(record.run_id)
        assert cancelled is True
        assert not manager.is_running(record.run_id)
        # Check final status
        final = store.get_run(record.run_id)
        assert final.status == RunStatus.CANCELLED

    def test_pipe_error_does_not_leave_run_stuck_running(self, temp_manager):
        manager, store = temp_manager
        spec = RunSpec("TestPort", "data.csv", "2024-01-01", "2024-12-31")
        record = store.create_run(spec)
        record.status = RunStatus.RUNNING
        from datetime import datetime, timezone

        record.started_at = datetime.now(timezone.utc)
        store.update_run(record)

        class _BadStdout:
            def __iter__(self):
                raise OSError("broken pipe")

        class _DummyProc:
            def __init__(self):
                self.stdout = _BadStdout()
                self.returncode = 1

            def wait(self, timeout=None):
                return self.returncode

        manager._read_output(record.run_id, _DummyProc())
        final = store.get_run(record.run_id)
        assert final.status == RunStatus.FAILED
        assert final.error_message and "pipe error" in final.error_message.lower()

    def test_get_active_runs(self, temp_manager):
        manager, store = temp_manager
        spec1 = RunSpec("P1", "d.csv", "2024-01-01", "2024-12-31")
        spec2 = RunSpec("P2", "d.csv", "2024-01-01", "2024-12-31")
        r1 = manager.start_run(spec1, mode="dummy")
        r2 = manager.start_run(spec2, mode="dummy")
        time.sleep(0.3)
        active = manager.get_active_runs()
        assert r1.run_id in active
        assert r2.run_id in active
        # Cancel both
        manager.cancel_run(r1.run_id)
        manager.cancel_run(r2.run_id)
        time.sleep(0.3)
        assert len(manager.get_active_runs()) == 0

    def test_clone_run_spec(self, temp_manager):
        """Test cloning a run's spec for editing."""
        manager, store = temp_manager
        # Create and complete a run
        spec = RunSpec(
            portfolio_name="OriginalPort",
            data_source="data.csv",
            start_date="2024-01-01",
            end_date="2024-12-31",
            initial_capital=100000,
            engine_options={"option1": "value1"},
            tags=["tag1", "tag2"],
            notes="Original notes",
        )
        record = manager.start_run(spec, mode="dummy")
        # Clone immediately (doesn't need to be completed)
        cloned = manager.clone_run_spec(record.run_id)
        assert cloned is not None
        assert cloned.portfolio_name == spec.portfolio_name
        assert cloned.data_source == spec.data_source
        assert cloned.start_date == spec.start_date
        assert cloned.end_date == spec.end_date
        assert cloned.initial_capital == spec.initial_capital
        assert cloned.engine_options == spec.engine_options
        assert cloned.tags == spec.tags
        assert "Cloned from" in cloned.notes
        # Cleanup
        manager.cancel_run(record.run_id)

    def test_clone_run_spec_not_found(self, temp_manager):
        """Test cloning a non-existent run returns None."""
        manager, store = temp_manager
        result = manager.clone_run_spec("nonexistent-run-id")
        assert result is None


class TestProvenance:
    """Tests for run provenance tracking."""

    def test_rerun_creates_provenance(self, temp_manager):
        """Test that re-running a run creates proper provenance."""
        from photontest.app_services.domain.models import ProvenanceType

        manager, store = temp_manager
        # Create initial run
        spec = RunSpec(
            "TestPort",
            "data.csv",
            "2024-01-01",
            "2024-12-31",
            engine_options={
                "engine": "advanced_fast",
                "allocator_mode": "fast",
                "use_portfolio_config": True,
                "portfolio_config_json": '{"name":"TestPort","strategies":[]}',
            },
        )
        original = manager.start_run(spec, mode="dummy")
        original_id = original.run_id
        # Re-run it
        rerun = manager.rerun_spec(original_id, mode="dummy")
        assert rerun is not None
        assert rerun.provenance is not None
        assert rerun.provenance.type == ProvenanceType.RERUN
        assert rerun.provenance.source_run_id == original_id
        # Should preserve engine_options exactly
        original_loaded = store.get_run(original_id)
        rerun_loaded = store.get_run(rerun.run_id)
        assert original_loaded is not None
        assert rerun_loaded is not None
        assert rerun_loaded.spec.engine_options == original_loaded.spec.engine_options
        # Cleanup
        manager.cancel_run(original.run_id)
        manager.cancel_run(rerun.run_id)

    def test_provenance_persisted(self, temp_manager):
        """Test that provenance is persisted to database."""
        from photontest.app_services.domain.models import ProvenanceType, RunProvenance

        manager, store = temp_manager
        # Create run with provenance
        spec = RunSpec("TestPort", "data.csv", "2024-01-01", "2024-12-31")
        provenance = RunProvenance(
            type=ProvenanceType.CLONED,
            source_run_id="source123",
            notes="Test provenance",
        )
        record = store.create_run(spec, provenance=provenance)
        # Load from db and verify
        loaded = store.get_run(record.run_id)
        assert loaded.provenance is not None
        assert loaded.provenance.type == ProvenanceType.CLONED
        assert loaded.provenance.source_run_id == "source123"
        assert loaded.provenance.notes == "Test provenance"





def test_rerun_and_clone_of_a_0_8_run_drop_the_removed_parallel_backend(temp_manager):
    """0.8.x saved every RunSpec with parallel_backend, now an unknown option."""
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.run_resolution import resolve_run_identity

    manager, store = temp_manager
    options = {"engine": "advanced_fast", "parallel_backend": "threads"}
    saved = store.create_run(RunSpec("Port", "data.csv", "2024-01-01", "2024-12-31",
                                     engine_options=dict(options)))
    config = PortfolioConfig(name="Port", strategies=[StrategyConfig(name="one")])
    cloned = manager.clone_run_spec(saved.run_id)
    assert cloned.engine_options == {"engine": "advanced_fast"}
    resolve_run_identity(cloned, explicit=config)
    rerun = manager.rerun_spec(saved.run_id, mode="dummy")
    try:
        assert store.get_run(rerun.run_id).spec.engine_options == {"engine": "advanced_fast"}
    finally:
        manager.cancel_run(rerun.run_id)
