"""Tests for AnnotationStore service."""

import pytest
from pathlib import Path

from photondesk.db import init_db, get_connection
from photondesk.models import TradeAnnotationUpdate
from photondesk.services.annotation_store import AnnotationStore


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    # Create a session and run for FK constraints
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, tags, created_at, updated_at) "
        "VALUES ('s1', 'Test', 0, '[]', '2026-01-01', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO runs (id, session_id, run_number, status, created_at) "
        "VALUES ('r1', 's1', 1, 'completed', '2026-01-01')"
    )
    conn.commit()
    yield AnnotationStore(conn)
    conn.close()


class TestAnnotationStore:
    def test_list_empty(self, store):
        result = store.list_for_run("r1")
        assert result == []

    def test_upsert_creates_annotation(self, store):
        data = TradeAnnotationUpdate(content="Great entry", tags=["momentum"])
        ann = store.upsert("r1", 0, data)
        assert ann.run_id == "r1"
        assert ann.trade_index == 0
        assert ann.content == "Great entry"
        assert ann.tags == ["momentum"]
        assert ann.id  # non-empty

    def test_upsert_updates_existing(self, store):
        store.upsert("r1", 0, TradeAnnotationUpdate(content="first"))
        updated = store.upsert("r1", 0, TradeAnnotationUpdate(content="second", tags=["revised"]))
        assert updated.content == "second"
        assert updated.tags == ["revised"]
        # Only one annotation for this trade
        all_anns = store.list_for_run("r1")
        assert len(all_anns) == 1

    def test_get_existing(self, store):
        store.upsert("r1", 0, TradeAnnotationUpdate(content="test"))
        ann = store.get("r1", 0)
        assert ann is not None
        assert ann.content == "test"

    def test_get_nonexistent(self, store):
        assert store.get("r1", 99) is None

    def test_list_multiple(self, store):
        store.upsert("r1", 0, TradeAnnotationUpdate(content="first"))
        store.upsert("r1", 3, TradeAnnotationUpdate(content="fourth"))
        store.upsert("r1", 1, TradeAnnotationUpdate(content="second"))
        result = store.list_for_run("r1")
        assert len(result) == 3

    def test_delete_existing(self, store):
        store.upsert("r1", 0, TradeAnnotationUpdate(content="to delete"))
        assert store.delete("r1", 0) is True
        assert store.get("r1", 0) is None

    def test_delete_nonexistent(self, store):
        assert store.delete("r1", 99) is False

    def test_cascade_on_run_delete(self, store):
        store.upsert("r1", 0, TradeAnnotationUpdate(content="will cascade"))
        store.upsert("r1", 1, TradeAnnotationUpdate(content="also cascade"))
        # Delete the run
        store._conn.execute("DELETE FROM runs WHERE id = 'r1'")
        store._conn.commit()
        assert store.list_for_run("r1") == []
