"""Tests for JournalStore service."""

import pytest
from pathlib import Path

from photondesk.db import init_db, get_connection
from photondesk.models import JournalEntryCreate, JournalEntryUpdate
from photondesk.services.journal_store import JournalStore


@pytest.fixture
def conn(tmp_path):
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
    yield conn
    conn.close()


@pytest.fixture
def store(conn):
    return JournalStore(conn)


class TestJournalStore:
    def test_list_empty(self, store):
        assert store.list("s1") == []

    def test_create_session_level_entry(self, store):
        entry = store.create("s1", JournalEntryCreate(title="Note", content="Body"))
        assert entry.session_id == "s1"
        assert entry.run_id is None
        assert entry.title == "Note"
        assert entry.content == "Body"
        assert entry.entry_type == "note"
        assert entry.id  # non-empty

    def test_create_run_scoped_entry(self, store):
        entry = store.create(
            "s1",
            JournalEntryCreate(title="Run note", content="Body", run_id="r1", entry_type="hypothesis"),
        )
        assert entry.run_id == "r1"
        assert entry.entry_type == "hypothesis"

    def test_list_returns_newest_first(self, store):
        store.create("s1", JournalEntryCreate(title="First", content="1"))
        store.create("s1", JournalEntryCreate(title="Second", content="2"))
        entries = store.list("s1")
        assert len(entries) == 2
        assert entries[0].title == "Second"  # newest first

    def test_list_with_run_id_includes_session_entries(self, store):
        """When filtering by run_id, session-level entries (run_id IS NULL) are also included."""
        store.create("s1", JournalEntryCreate(title="Session note", content="S"))
        store.create("s1", JournalEntryCreate(title="Run note", content="R", run_id="r1"))
        entries = store.list("s1", run_id="r1")
        assert len(entries) == 2

    def test_list_with_run_id_excludes_other_runs(self, conn, store):
        """Entries scoped to a different run are not included."""
        conn.execute(
            "INSERT INTO runs (id, session_id, run_number, status, created_at) "
            "VALUES ('r2', 's1', 2, 'completed', '2026-01-01')"
        )
        conn.commit()
        store.create("s1", JournalEntryCreate(title="Run1", content="R1", run_id="r1"))
        store.create("s1", JournalEntryCreate(title="Run2", content="R2", run_id="r2"))
        store.create("s1", JournalEntryCreate(title="Session", content="S"))
        entries = store.list("s1", run_id="r1")
        titles = [e.title for e in entries]
        assert "Run1" in titles
        assert "Session" in titles
        assert "Run2" not in titles

    def test_get_existing(self, store):
        created = store.create("s1", JournalEntryCreate(title="T", content="C"))
        fetched = store.get(created.id)
        assert fetched is not None
        assert fetched.title == "T"

    def test_get_nonexistent(self, store):
        assert store.get("nonexistent") is None

    def test_update_entry(self, store):
        entry = store.create("s1", JournalEntryCreate(title="Old", content="Old"))
        updated = store.update(entry.id, JournalEntryUpdate(title="New"))
        assert updated is not None
        assert updated.title == "New"
        assert updated.content == "Old"  # unchanged

    def test_update_entry_type(self, store):
        entry = store.create("s1", JournalEntryCreate(title="T", content="C"))
        updated = store.update(entry.id, JournalEntryUpdate(entry_type="conclusion"))
        assert updated is not None
        assert updated.entry_type == "conclusion"

    def test_update_nonexistent(self, store):
        assert store.update("nonexistent", JournalEntryUpdate(title="X")) is None

    def test_delete_entry(self, store):
        entry = store.create("s1", JournalEntryCreate(title="T", content="C"))
        assert store.delete(entry.id) is True
        assert store.get(entry.id) is None

    def test_delete_nonexistent(self, store):
        assert store.delete("nonexistent") is False

    def test_cascade_on_session_delete(self, conn, store):
        store.create("s1", JournalEntryCreate(title="T", content="C"))
        conn.execute("DELETE FROM sessions WHERE id = 's1'")
        conn.commit()
        assert store.list("s1") == []

    def test_run_delete_sets_null(self, conn, store):
        """When a run is deleted, run_id on associated journal entries becomes NULL."""
        entry = store.create("s1", JournalEntryCreate(title="T", content="C", run_id="r1"))
        conn.execute("DELETE FROM runs WHERE id = 'r1'")
        conn.commit()
        fetched = store.get(entry.id)
        assert fetched is not None
        assert fetched.run_id is None
