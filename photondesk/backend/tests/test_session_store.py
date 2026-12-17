# backend/tests/test_session_store.py
"""Test SessionStore CRUD operations."""

import tempfile
import json
import uuid
import sqlite3
import sys
import types
from pathlib import Path

import pytest

import photondesk.db as db_module
from photondesk.db import init_db, get_connection
from photondesk.models import SessionCreate, SessionUpdate
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


@pytest.fixture
def store():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        yield SessionStore(conn)
        conn.close()


def test_create_session_returns_session(store):
    session = store.create(SessionCreate(name="Test"))
    assert session.id is not None
    assert session.name == "Test"
    assert session.run_count == 0


def test_create_session_persists_notes(store):
    session = store.create(SessionCreate(name="Momentum Demo", notes="Click Run to see the demo."))
    assert session.notes == "Click Run to see the demo."
    persisted = store.get(session.id)
    assert persisted is not None
    assert persisted.notes == "Click Run to see the demo."


def test_reopen_synthesizes_and_preserves_tf_data_descriptors(store):
    descriptor = {
        "data_source": "daily.csv",
        "start_date": "2018-01-01",
        "end_date": "2024-01-01",
        "options": {
            "timezone": "America/New_York",
            "calendar": "XNYS",
            "session": "rth",
            "bar_label": "close",
            "adjustment_policy": "split_adjusted",
            "sync": False,
        },
    }
    config = {
        "name": "Managed child history",
        "data_source": "fine.csv",
        "start_date": "2018-01-01",
        "end_date": "2024-01-01",
        "engine_options": {"timeframe": "1h", "tf_data": {"1d": descriptor}},
        "strategies": [
            {"name": "S", "entry_setup": "C > 0", "exit_rule": "False"}
        ],
    }

    created = store.create(SessionCreate(name=config["name"], portfolio_config=config))
    assert created.source_text is None

    reopened = store.get(created.id)

    assert reopened is not None
    assert reopened.source_format == "pts"
    assert reopened.source_sync_status == "synced"
    assert reopened.source_text is not None
    assert "TfData:" in reopened.source_text
    assert reopened.portfolio_config["engine_options"]["tf_data"] == {"1d": descriptor}

    from photontest.pts_parser import parse_pts

    parsed, diagnostics = parse_pts(reopened.source_text)
    assert not diagnostics
    assert parsed["engine_options"]["tf_data"] == {"1d": descriptor}


def test_create_session_unnamed(store):
    session = store.create(SessionCreate())
    assert session.name is None
    assert session.workspace_id == 0


def test_get_session_by_id(store):
    created = store.create(SessionCreate(name="Lookup"))
    fetched = store.get(created.id)
    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.name == "Lookup"


def test_get_nonexistent_returns_none(store):
    assert store.get("nonexistent-id") is None


def test_list_sessions_empty(store):
    sessions = store.list()
    assert sessions == []


def test_list_sessions_returns_summaries(store):
    store.create(SessionCreate(name="A"))
    store.create(SessionCreate(name="B"))
    sessions = store.list()
    assert len(sessions) == 2
    names = {s.name for s in sessions}
    assert names == {"A", "B"}
    assert all(session.run_count == 0 for session in sessions)


def test_list_sessions_ordered_by_updated_at(store):
    s1 = store.create(SessionCreate(name="First"))
    s2 = store.create(SessionCreate(name="Second"))
    # Update s1 so it becomes most recent
    store.update(s1.id, SessionUpdate(name="First Updated"))
    sessions = store.list()
    assert sessions[0].name == "First Updated"
    assert sessions[1].name == "Second"


def test_list_sessions_reads_last_sharpe_from_latest_run(store):
    session = store.create(SessionCreate(name="Sharpe Session"))
    run_store = RunStore(store._conn)
    run_a = run_store.create_run(session.id, {"name": "A"}, "demo_etf")
    run_store.complete_run(run_a.id, {"Sharpe": 1.1}, {"dates": [], "curves": {}}, [], 10)
    run_b = run_store.create_run(session.id, {"name": "B"}, "demo_etf")
    run_store.complete_run(run_b.id, {"Sharpe": 1.6}, {"dates": [], "curves": {}}, [], 10)

    sessions = store.list()
    assert len(sessions) == 1
    assert sessions[0].last_sharpe == pytest.approx(1.6)


def test_list_sessions_filter_by_workspace(store):
    store.create(SessionCreate(name="WS0", workspace_id=0))
    store.create(SessionCreate(name="WS1", workspace_id=1))
    sessions = store.list(workspace_id=1)
    assert len(sessions) == 1
    assert sessions[0].name == "WS1"


def test_update_session_name(store):
    created = store.create(SessionCreate(name="Old"))
    updated = store.update(created.id, SessionUpdate(name="New"))
    assert updated is not None
    assert updated.name == "New"


def test_update_session_config(store):
    created = store.create(SessionCreate())
    updated = store.update(
        created.id,
        SessionUpdate(portfolio_config={"strategies": []}, data_source="flexdata:SPY"),
    )
    assert updated is not None
    assert updated.portfolio_config == {"strategies": []}
    assert updated.data_source == "flexdata:SPY"


def test_create_session_normalizes_source_format_when_text_is_present(store):
    created = store.create(SessionCreate(name="Source only", source_text="Portfolio: Source only\n"))

    session = store.get(created.id)

    assert session is not None
    assert session.source_text == "Portfolio: Source only\n"
    assert session.source_format == "pts"
    assert session.source_sync_status == "synced"


def test_create_session_persists_source_fields(store):
    created = store.create(
        SessionCreate(
            name="DSL Test",
            source_text="Portfolio: P\n\nStrategy: S\n    EntrySetup: 1\n    ExitRule: 0\n",
            source_format="pts",
            source_sync_status="synced",
            source_diagnostics=[],
        )
    )

    session = store.get(created.id)

    assert session is not None
    assert session.source_text.startswith("Portfolio:")
    assert session.source_format == "pts"
    assert session.source_sync_status == "synced"


def test_update_session_preserves_invalid_source_without_touching_portfolio(store):
    session = store.create(
        SessionCreate(
            name="Draft",
            portfolio_config={
                "name": "Draft",
                "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
            },
        )
    )

    updated = store.update(
        session.id,
        SessionUpdate(
            source_text="Portfolio: Broken\nStrategy:",
            source_format="pts",
            source_sync_status="invalid",
            source_diagnostics=[
                {"level": "error", "message": "Strategy section must have a name"}
            ],
        ),
    )

    assert updated is not None
    assert updated.source_sync_status == "invalid"
    assert updated.portfolio_config["name"] == "Draft"


def test_update_session_normalizes_partial_source_state(store):
    session = store.create(SessionCreate(name="Normalize update"))

    updated = store.update(
        session.id,
        SessionUpdate(source_format="pts"),
    )

    assert updated is not None
    assert updated.source_text is None
    assert updated.source_format == "pts"
    assert updated.source_sync_status == "synced"


def _insert_legacy_session(
    store: SessionStore,
    *,
    name: str,
    portfolio_config: dict,
    source_text: str | None = None,
    source_format: str | None = None,
) -> str:
    session_id = uuid.uuid4().hex[:12]
    now = "2026-01-01T00:00:00+00:00"
    store._conn.execute(
        """INSERT INTO sessions
           (id, name, workspace_id, portfolio_config, data_source,
            start_date, end_date, engine_options, tags, notes,
            source_text, source_format, source_sync_status, source_diagnostics,
            created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            session_id,
            name,
            0,
            json.dumps(portfolio_config),
            None,
            None,
            None,
            None,
            json.dumps([]),
            "",
            source_text,
            source_format,
            None,
            json.dumps([]),
            now,
            now,
        ),
    )
    store._conn.commit()
    return session_id


def test_get_session_lazy_backfills_pts_source_for_true_legacy_rows(store, monkeypatch):
    fake_package = types.ModuleType("photontest")
    fake_package.__path__ = []
    fake_writer = types.ModuleType("photontest.pts_writer")
    fake_writer.write_pts = lambda config: "# Generated by PhotonTest\nPortfolio: Legacy\n"
    monkeypatch.setitem(sys.modules, "photontest", fake_package)
    monkeypatch.setitem(sys.modules, "photontest.pts_writer", fake_writer)

    session_id = _insert_legacy_session(
        store,
        name="Legacy",
        portfolio_config={
            "name": "Legacy",
            "data_source": "demo_etf",
            "groups": [{"name": "Core"}],
            "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
        },
    )

    fetched = store.get(session_id)

    assert fetched is not None
    assert fetched.source_format == "pts"
    assert fetched.source_sync_status == "synced"
    assert fetched.source_text is not None
    assert fetched.source_text.startswith("# Generated by PhotonTest")
    assert any(
        diag.get("level") == "warning" and "lossy" in diag.get("message", "").lower()
        for diag in fetched.source_diagnostics
    )


def test_get_session_preserves_diagnostics_when_legacy_backfill_fails(store, monkeypatch):
    monkeypatch.delitem(sys.modules, "photontest.pts_writer", raising=False)
    monkeypatch.delitem(sys.modules, "photontest", raising=False)

    session_id = _insert_legacy_session(
        store,
        name="Broken legacy",
        portfolio_config={
            "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
        },
    )

    fetched = store.get(session_id)

    assert fetched is not None
    assert fetched.source_text is None
    assert fetched.source_format == "pts"
    # No script can be written, but the stored portfolio is not invalid: the
    # note explains why and runs are not blocked.
    assert fetched.source_sync_status == "synced"
    assert fetched.source_diagnostics
    assert any(diag.get("level") == "warning" for diag in fetched.source_diagnostics)


def test_get_session_does_not_backfill_when_source_format_is_json(store):
    session = store.create(
        SessionCreate(
            name="Imported JSON",
            portfolio_config={
                "name": "Imported JSON",
                "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
            },
            source_format="json",
        )
    )

    fetched = store.get(session.id)

    assert fetched is not None
    assert fetched.source_format == "json"
    assert fetched.source_text is None


def test_update_nonexistent_returns_none(store):
    assert store.update("nonexistent", SessionUpdate(name="X")) is None


def test_delete_session(store):
    created = store.create(SessionCreate(name="ToDelete"))
    assert store.delete(created.id) is True
    assert store.get(created.id) is None


def test_delete_nonexistent_returns_false(store):
    assert store.delete("nonexistent") is False


def test_clone_session(store):
    original = store.create(
        SessionCreate(
            name="Original",
            data_source="flexdata:SPY",
            notes="Keep this note",
            portfolio_config={"strategies": [{"name": "long_rsi"}]},
            source_text="Portfolio: Original\n\nStrategy: long_rsi\n    EntrySetup: 1\n    ExitRule: 0\n",
            source_format="pts",
            source_sync_status="synced",
            source_diagnostics=[{"level": "warning", "message": "demo"}],
        )
    )
    clone = store.clone(original.id)
    assert clone is not None
    assert clone.id != original.id
    assert clone.name == "Original (copy)"
    assert clone.data_source == "flexdata:SPY"
    assert clone.notes == "Keep this note"
    assert clone.portfolio_config == {"strategies": [{"name": "long_rsi"}]}
    assert clone.source_text == original.source_text
    assert clone.source_format == "pts"
    assert clone.source_sync_status == "synced"
    assert clone.source_diagnostics == [{"level": "warning", "message": "demo"}]
    assert clone.run_count == 0


def test_clone_session_returns_independent_mutable_payloads(store):
    original = store.create(
        SessionCreate(
            name="Mutable",
            portfolio_config={"strategies": [{"name": "s1"}]},
            engine_options={"engine": "advanced_fast"},
            tags=["one"],
            source_diagnostics=[{"level": "warning", "message": "demo"}],
        )
    )

    clone = store.clone(original.id)

    assert clone is not None
    clone.portfolio_config["strategies"][0]["name"] = "mutated"
    clone.engine_options["engine"] = "protocol"
    clone.tags.append("two")
    clone.source_diagnostics[0]["message"] = "changed"

    assert original.portfolio_config["strategies"][0]["name"] == "s1"
    assert original.engine_options["engine"] == "advanced_fast"
    assert original.tags == ["one"]
    assert original.source_diagnostics[0]["message"] == "demo"


def test_clone_nonexistent_returns_none(store):
    assert store.clone("nonexistent") is None


def test_search_sessions(store):
    store.create(SessionCreate(name="Momentum RSI"))
    store.create(SessionCreate(name="Mean Reversion"))
    store.create(SessionCreate(name="RSI Breakout"))
    results = store.list(search="rsi")
    assert len(results) == 2
    names = {s.name for s in results}
    assert names == {"Momentum RSI", "RSI Breakout"}


def test_init_db_upgrades_existing_sessions_table_with_source_columns(tmp_path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                name TEXT,
                workspace_id INTEGER DEFAULT 0,
                portfolio_config TEXT,
                data_source TEXT,
                start_date TEXT,
                end_date TEXT,
                engine_options TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    init_db(db_path)

    conn = get_connection(db_path)
    try:
        row = conn.execute("PRAGMA table_info(sessions)").fetchall()
        columns = {col["name"] for col in row}
        assert {"source_text", "source_format", "source_sync_status", "source_diagnostics"}.issubset(columns)

        store = SessionStore(conn)
        created = store.create(
            SessionCreate(
                name="Migrated",
                source_text="Portfolio: Migrated\n\nStrategy: S\n    EntrySetup: 1\n    ExitRule: 0\n",
                source_format="pts",
                source_sync_status="synced",
                source_diagnostics=[],
            )
        )
        fetched = store.get(created.id)
        assert fetched is not None
        assert fetched.source_format == "pts"
        assert fetched.source_text.startswith("Portfolio:")
    finally:
        conn.close()


def test_init_db_propagates_non_duplicate_migration_errors(monkeypatch, tmp_path):
    db_path = tmp_path / "broken.db"

    class BrokenConnection:
        def __init__(self):
            self.row_factory = None

        def executescript(self, script):
            return None

        def execute(self, sql, params=None):
            if sql == "ALTER TABLE sessions ADD COLUMN tags TEXT DEFAULT '[]'":
                raise sqlite3.OperationalError("syntax error near \"ALTER\"")
            return self

        def commit(self):
            return None

        def close(self):
            return None

    monkeypatch.setattr(db_module, "get_connection", lambda path: BrokenConnection())

    with pytest.raises(sqlite3.OperationalError, match="syntax error"):
        init_db(db_path)
