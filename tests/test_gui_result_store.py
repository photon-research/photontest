"""Tests for photontest_gui ResultStore."""
import json
import pytest
import sqlite3
import tempfile
from pathlib import Path

from photontest.app_services.domain.models import (
    RESULT_MODEL_PERSISTED_PAYLOAD_TYPE,
    RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
    RunSpec,
    RunStatus,
    ResultModel,
)
from photontest.app_services.services.result_store import ResultStore
from photontest.app_services.services.result_store import SCHEMA_VERSION


@pytest.fixture
def temp_store():
    """Create a ResultStore with a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield ResultStore(data_dir=Path(tmpdir))


class TestResultStore:
    def test_create_run(self, temp_store):
        spec = RunSpec("TestPort", "data.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        assert record.run_id is not None
        assert record.status == RunStatus.PENDING
        assert record.artifact_path is not None
        assert Path(record.artifact_path).exists()
        # Check spec file saved
        spec_file = Path(record.artifact_path) / "run_spec.json"
        assert spec_file.exists()

    def test_create_run_deferred_snapshot_does_not_mutate_spec_and_not_persist_marker(self, temp_store):
        """Size safety: create_run should not mutate input spec and should not persist internal markers."""
        spec = RunSpec(
            "TestPort",
            "data.csv",
            "2024-01-01",
            "2024-12-31",
            engine_options={
                "engine": "advanced_fast",
                "portfolio_config_path": "portfolio_config.json",
                "_portfolio_config_deferred": "{\"name\":\"X\"}",
            },
        )
        record = temp_store.create_run(spec)
        # Caller-owned spec not mutated
        assert "_portfolio_config_deferred" in spec.engine_options
        # Spec persisted to disk should not include internal marker
        spec_file = Path(record.artifact_path) / "run_spec.json"
        saved = spec_file.read_text()
        assert "_portfolio_config_deferred" not in saved
        # Deferred snapshot file written
        cfg_path = Path(record.artifact_path) / "portfolio_config.json"
        assert cfg_path.exists()
        assert cfg_path.read_text() == "{\"name\":\"X\"}"
    
    def test_get_run(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        created = temp_store.create_run(spec)
        fetched = temp_store.get_run(created.run_id)
        assert fetched is not None
        assert fetched.run_id == created.run_id
        assert fetched.spec.portfolio_name == "P"
    
    def test_get_run_not_found(self, temp_store):
        assert temp_store.get_run("nonexistent") is None
    
    def test_list_runs(self, temp_store):
        for i in range(5):
            spec = RunSpec(f"Port{i}", "d.csv", "2024-01-01", "2024-12-31")
            temp_store.create_run(spec)
        runs = temp_store.list_runs()
        assert len(runs) == 5
    
    def test_list_runs_by_status(self, temp_store):
        spec1 = RunSpec("P1", "d.csv", "2024-01-01", "2024-12-31")
        spec2 = RunSpec("P2", "d.csv", "2024-01-01", "2024-12-31")
        r1 = temp_store.create_run(spec1)
        r2 = temp_store.create_run(spec2)
        r2.status = RunStatus.COMPLETED
        temp_store.update_run(r2)
        completed = temp_store.list_runs(status=RunStatus.COMPLETED)
        assert len(completed) == 1
        assert completed[0].run_id == r2.run_id
    
    def test_update_run(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        record.status = RunStatus.RUNNING
        record.progress_pct = 50.0
        record.progress_phase = "backtest"
        temp_store.update_run(record)
        fetched = temp_store.get_run(record.run_id)
        assert fetched.status == RunStatus.RUNNING
        assert fetched.progress_pct == 50.0
    
    def test_delete_run(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        artifact_path = Path(record.artifact_path)
        assert artifact_path.exists()
        result = temp_store.delete_run(record.run_id)
        assert result is True
        assert not artifact_path.exists()
        assert temp_store.get_run(record.run_id) is None

    def test_delete_run_blocks_running_by_default(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        record.status = RunStatus.RUNNING
        temp_store.update_run(record)
        artifact_path = Path(record.artifact_path)
        assert artifact_path.exists()
        assert temp_store.delete_run(record.run_id) is False
        assert artifact_path.exists()
        assert temp_store.get_run(record.run_id) is not None
    
    def test_delete_run_not_found(self, temp_store):
        assert temp_store.delete_run("nonexistent") is False
    
    def test_save_and_load_result(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        result = ResultModel(
            run_id=record.run_id,
            portfolio_metrics={"CAGR": 0.15},
            strategy_metrics=[],
            equity_curves={"Combined": [100000, 101000]},
            equity_dates=["2024-01-01", "2024-01-02"],
            drawdowns={"Combined": [0.0, -0.01]},
            trades=[],
        )
        temp_store.save_result(record.run_id, result)
        loaded = temp_store.load_result(record.run_id)
        assert loaded is not None
        assert loaded.portfolio_metrics["CAGR"] == 0.15

        persisted = json.loads((Path(record.artifact_path) / "result.json").read_text())
        assert persisted["payload_type"] == RESULT_MODEL_PERSISTED_PAYLOAD_TYPE
        assert persisted["payload_version"] == RESULT_MODEL_PERSISTED_PAYLOAD_VERSION
        assert persisted["payload"]["run_id"] == record.run_id

    def test_load_result_accepts_legacy_raw_payload(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        legacy_payload = ResultModel(
            run_id=record.run_id,
            portfolio_metrics={"CAGR": 0.2},
            strategy_metrics=[],
            equity_curves={"Combined": [100000, 101000]},
            equity_dates=["2024-01-01", "2024-01-02"],
            drawdowns={"Combined": [0.0, -0.01]},
            trades=[],
        )
        (Path(record.artifact_path) / "result.json").write_text(legacy_payload.to_json())

        loaded = temp_store.load_result(record.run_id)

        assert loaded is not None
        assert loaded.portfolio_metrics["CAGR"] == 0.2

    def test_load_result_rejects_unknown_persisted_payload_version(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        payload = {
            "payload_type": RESULT_MODEL_PERSISTED_PAYLOAD_TYPE,
            "payload_version": 999,
            "payload": {
                "run_id": record.run_id,
                "portfolio_metrics": {"CAGR": 0.25},
                "strategy_metrics": [],
                "equity_curves": {"Combined": [100000, 101000]},
                "equity_dates": ["2024-01-01", "2024-01-02"],
                "drawdowns": {"Combined": [0.0, -0.01]},
                "trades": [],
            },
        }
        (Path(record.artifact_path) / "result.json").write_text(json.dumps(payload))

        loaded = temp_store.load_result(record.run_id)

        assert loaded is None
        with pytest.raises(ValueError, match="Unsupported persisted result payload version"):
            ResultModel.from_persisted_json(json.dumps(payload))

    def test_load_result_returns_none_for_invalid_wrapper(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        (Path(record.artifact_path) / "result.json").write_text(
            json.dumps(
                {
                    "payload_type": RESULT_MODEL_PERSISTED_PAYLOAD_TYPE,
                    "payload_version": RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
                    "payload": "not-a-dict",
                }
            )
        )

        assert temp_store.load_result(record.run_id) is None
    
    def test_load_result_not_found(self, temp_store):
        spec = RunSpec("P", "d.csv", "2024-01-01", "2024-12-31")
        record = temp_store.create_run(spec)
        # No result saved yet
        assert temp_store.load_result(record.run_id) is None
    
    def test_delete_all_runs(self, temp_store):
        for i in range(3):
            spec = RunSpec(f"Port{i}", "d.csv", "2024-01-01", "2024-12-31")
            temp_store.create_run(spec)
        assert len(temp_store.list_runs()) == 3
        deleted = temp_store.delete_all_runs()
        assert deleted == 3
        assert len(temp_store.list_runs()) == 0
    
    def test_delete_all_runs_excludes_running(self, temp_store):
        spec1 = RunSpec("P1", "d.csv", "2024-01-01", "2024-12-31")
        spec2 = RunSpec("P2", "d.csv", "2024-01-01", "2024-12-31")
        r1 = temp_store.create_run(spec1)
        r2 = temp_store.create_run(spec2)
        r1.status = RunStatus.RUNNING
        temp_store.update_run(r1)
        deleted = temp_store.delete_all_runs(exclude_running=True)
        assert deleted == 1
        assert len(temp_store.list_runs()) == 1
        assert temp_store.get_run(r1.run_id) is not None
    
    def test_delete_runs_older_than(self, temp_store):
        from datetime import datetime, timezone, timedelta
        # Create old runs by manipulating created_at via direct SQL
        spec = RunSpec("OldRun", "d.csv", "2024-01-01", "2024-12-31")
        old_record = temp_store.create_run(spec)
        old_date = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        with temp_store._connect() as conn:
            conn.execute("UPDATE runs SET created_at=? WHERE run_id=?", (old_date, old_record.run_id))
            conn.commit()
        spec2 = RunSpec("NewRun", "d.csv", "2024-01-01", "2024-12-31")
        temp_store.create_run(spec2)
        cutoff = datetime.now(timezone.utc) - timedelta(days=5)
        deleted = temp_store.delete_runs_older_than(cutoff)
        assert deleted == 1
        assert len(temp_store.list_runs()) == 1
        assert temp_store.get_run(old_record.run_id) is None


def test_result_store_rejects_future_schema_before_mutation(tmp_path: Path) -> None:
    store = ResultStore(tmp_path)
    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "UPDATE meta SET value=? WHERE key='schema_version'",
            (str(SCHEMA_VERSION + 1),),
        )
        connection.commit()
    before = store.db_path.read_bytes()

    with pytest.raises(RuntimeError, match="requires a newer PhotonTest"):
        ResultStore(tmp_path)

    assert store.db_path.read_bytes() == before


@pytest.mark.parametrize("prior_version", [1, 2])
def test_result_store_migration_is_backed_up_and_idempotent(
    tmp_path: Path, prior_version: int
) -> None:
    store = ResultStore(tmp_path)
    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "UPDATE meta SET value=? WHERE key='schema_version'",
            (str(prior_version),),
        )
        connection.commit()

    assert ResultStore(tmp_path).db_path.is_file()
    backups = list(tmp_path.glob(f"runs.db.v{prior_version}.*.bak"))
    assert len(backups) == 1

    ResultStore(tmp_path)
    assert list(tmp_path.glob("runs.db.v*.bak")) == backups


def test_historical_v1_result_store_shape_migrates_data_and_reopens(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "runs.db"
    with sqlite3.connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE runs (
                run_id TEXT PRIMARY KEY,
                spec_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                duration_secs REAL,
                artifact_path TEXT,
                error_message TEXT,
                progress_pct REAL DEFAULT 0,
                progress_phase TEXT DEFAULT ''
            );
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO meta(key, value) VALUES('schema_version', '1');
            INSERT INTO runs(run_id, spec_json, status, created_at)
            VALUES('legacy-run', '{}', 'completed', '2026-01-01T00:00:00Z');
            """
        )

    ResultStore(tmp_path)
    with sqlite3.connect(db_path) as connection:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(runs)")
        }
        assert "provenance_json" in columns
        assert connection.execute(
            "SELECT status FROM runs WHERE run_id='legacy-run'"
        ).fetchone() == ("completed",)
        assert connection.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone() == (str(SCHEMA_VERSION),)
    backups = list(tmp_path.glob("runs.db.v1.*.bak"))
    assert len(backups) == 1

    ResultStore(tmp_path)
    assert list(tmp_path.glob("runs.db.v*.bak")) == backups


def test_failed_result_store_migration_restores_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ResultStore(tmp_path)
    with sqlite3.connect(store.db_path) as connection:
        connection.execute(
            "UPDATE meta SET value=? WHERE key='schema_version'",
            (str(SCHEMA_VERSION - 1),),
        )
        connection.commit()

    def fail_migration(*_args, **_kwargs) -> None:
        raise RuntimeError("injected result migration failure")

    monkeypatch.setattr(ResultStore, "_migrate_schema", fail_migration)
    with pytest.raises(RuntimeError, match="injected result migration failure"):
        ResultStore(tmp_path)

    with sqlite3.connect(store.db_path) as connection:
        assert int(
            connection.execute(
                "SELECT value FROM meta WHERE key='schema_version'"
            ).fetchone()[0]
        ) == SCHEMA_VERSION - 1
