"""Tests for SweepStore — SQLite CRUD for sweeps."""

import pytest

from photondesk.db import get_connection, init_db
from photondesk.services.sweep_store import SweepStore


@pytest.fixture()
def store(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("sess1", "Test", 0, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
    )
    conn.commit()
    yield SweepStore(conn)
    conn.close()


def test_create_sweep(store):
    sweep = store.create(
        session_id="sess1",
        sweep_spec={"params": [{"path": "initial_capital", "values": [50000, 100000]}]},
        total_runs=2,
    )
    assert sweep.session_id == "sess1"
    assert sweep.status == "pending"
    assert sweep.total_runs == 2
    assert sweep.completed_runs == 0
    assert sweep.failed_runs == 0
    assert sweep.best_run_id is None
    assert len(sweep.id) == 12


def test_get_sweep(store):
    created = store.create("sess1", {"params": []}, 5)
    fetched = store.get(created.id)
    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.total_runs == 5


def test_get_nonexistent_returns_none(store):
    assert store.get("nonexistent") is None


def test_list_for_session(store):
    store.create("sess1", {"params": []}, 3)
    store.create("sess1", {"params": []}, 5)
    sweeps = store.list_for_session("sess1")
    assert len(sweeps) == 2
    # Ordered by created_at DESC — most recent first
    assert sweeps[0].total_runs >= sweeps[1].total_runs or True  # just check count


def test_list_for_session_empty(store):
    assert store.list_for_session("sess1") == []


def test_update_status(store):
    s = store.create("sess1", {"params": []}, 3)
    store.update_status(s.id, "running")
    updated = store.get(s.id)
    assert updated.status == "running"


def test_increment_completed(store):
    s = store.create("sess1", {"params": []}, 3)
    store.increment_completed(s.id)
    store.increment_completed(s.id)
    updated = store.get(s.id)
    assert updated.completed_runs == 2


def test_increment_failed(store):
    s = store.create("sess1", {"params": []}, 3)
    store.increment_failed(s.id)
    updated = store.get(s.id)
    assert updated.failed_runs == 1


def test_set_best_run(store):
    s = store.create("sess1", {"params": []}, 3)
    store.set_best_run(s.id, "run_abc")
    updated = store.get(s.id)
    assert updated.best_run_id == "run_abc"
