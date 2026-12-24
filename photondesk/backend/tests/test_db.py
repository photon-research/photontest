# backend/tests/test_db.py
"""Test database initialization and schema."""

import sqlite3
import tempfile
from pathlib import Path

import pytest

import photondesk.db as db_module
from photondesk.db import CURRENT_SCHEMA_VERSION, init_db, get_connection


def test_init_db_creates_sessions_table():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='sessions'"
        )
        assert cursor.fetchone() is not None
        conn.close()


def test_init_db_wal_mode():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"
        conn.close()


def test_get_connection_returns_connection():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        assert isinstance(conn, sqlite3.Connection)
        conn.close()


def test_get_connection_sets_busy_timeout():
    """N12: every connection gets a 5s busy_timeout so concurrent writes wait."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        try:
            timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
            assert timeout == 5000
        finally:
            conn.close()


def test_sessions_table_schema():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        cursor = conn.execute("PRAGMA table_info(sessions)")
        columns = {row[1] for row in cursor.fetchall()}
        expected = {
            "id", "name", "workspace_id", "portfolio_config",
            "data_source", "start_date", "end_date", "engine_options",
            "tags", "favorite", "notes", "created_at", "updated_at",
            "source_text", "source_format", "source_sync_status", "source_diagnostics",
            "source_origin",
            # v6: the .rts file an RTS session resolves its relative paths from.
            "origin_path",
            # v8: that file as read (encoding, newline, mtime, size, sha256).
            "origin_file",
        }
        assert expected == columns
        conn.close()


def test_sessions_table_has_favorite_column():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        cursor = conn.execute("PRAGMA table_info(sessions)")
        columns = {row[1] for row in cursor.fetchall()}
        assert "favorite" in columns
        conn.close()


def test_performance_indexes_exist():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        indexes = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
        index_names = {row[0] for row in indexes}
        assert "idx_runs_session_id" in index_names
        assert "idx_runs_status" in index_names
        assert "idx_sessions_workspace_updated" in index_names
        conn.close()


def test_runs_table_schema(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        info = conn.execute("PRAGMA table_info(runs)").fetchall()
        columns = {row[1] for row in info}
        expected = {
            "id", "session_id", "run_number", "portfolio_config",
            "data_source", "status", "error_message", "metrics",
            "result_data", "duration_ms", "created_at", "sweep_id", "logs",
            # L4: denormalized indexed metric columns for fast sort/IO.
            "metric_sharpe", "metric_cagr", "metric_max_dd",
            # L14: promote/shortlist a RUN (favorite flag + tags).
            "favorite", "tags",
            # Task 1: a run produced by an optimization is tagged with its id.
            "optimization_id",
            # Resumable optimization journal: per-trial run binding.
            "optimization_trial_id",
            # B1: immutable run identity and lifecycle timestamps.
            "receipt", "started_at", "finished_at",
            # v4: workbench run label and notes.
            "label", "notes",
            # v5: the script each run used.
            "source_text", "source_format", "source_kind",
            # v6: NULL for a backtest, else the RTS operation.
            "kind",
            # v9: the script history version the run ran (exact, or unsaved edit of).
            "script_commit", "script_base_commit",
        }
        assert expected == columns
    finally:
        conn.close()


def test_schema_version_is_explicit_and_idempotent(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
    finally:
        conn.close()


def test_unknown_future_schema_is_rejected(tmp_path):
    db_path = tmp_path / "future.db"
    conn = sqlite3.connect(db_path)
    conn.execute(f"PRAGMA user_version={CURRENT_SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(RuntimeError, match="newer PhotonDesk"):
        init_db(db_path)


def _legacy_database(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """CREATE TABLE sessions (
            id TEXT PRIMARY KEY, name TEXT, workspace_id INTEGER DEFAULT 0,
            portfolio_config TEXT, data_source TEXT, start_date TEXT, end_date TEXT,
            engine_options TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        INSERT INTO sessions (id, name, created_at, updated_at)
        VALUES ('keep', 'Keep me', '2026-01-01', '2026-01-01');"""
    )
    conn.close()


def test_migration_backup_failure_does_not_mutate_database(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy.db"
    _legacy_database(db_path)
    monkeypatch.setattr(
        db_module, "_backup_database",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError("no backup space")),
    )

    with pytest.raises(PermissionError, match="no backup space"):
        init_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT name FROM sessions WHERE id='keep'").fetchone()[0] == "Keep me"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        conn.close()


def test_interrupted_migration_restores_verified_backup(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy.db"
    _legacy_database(db_path)
    monkeypatch.setattr(db_module, "_MIGRATIONS", [*_MIGRATIONS_FOR_TEST(), "INVALID SQL"])

    with pytest.raises(sqlite3.OperationalError):
        init_db(db_path)

    backups = list(tmp_path.glob("legacy.db.v0.*.bak"))
    assert len(backups) == 1
    assert db_path.read_bytes() == backups[0].read_bytes()
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT name FROM sessions WHERE id='keep'").fetchone()[0] == "Keep me"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        conn.close()


def _MIGRATIONS_FOR_TEST():
    return list(db_module._MIGRATIONS)


def test_corrupt_database_is_rejected_without_overwrite(tmp_path):
    db_path = tmp_path / "corrupt.db"
    original = b"not-a-sqlite-database"
    db_path.write_bytes(original)
    with pytest.raises(sqlite3.DatabaseError):
        init_db(db_path)
    assert db_path.read_bytes() == original


def test_runs_denormalized_metric_indexes_exist(tmp_path):
    """L4: indexes on the denormalized metric columns for fast sort."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        indexes = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
        index_names = {row[0] for row in indexes}
        assert "idx_runs_metric_sharpe" in index_names
        assert "idx_runs_metric_cagr" in index_names
        assert "idx_runs_metric_max_dd" in index_names
    finally:
        conn.close()


def test_runs_denormalized_metrics_backfilled_from_existing_json(tmp_path):
    """L4: existing completed runs get their metric columns backfilled.

    Simulates an old DB (pre-L4) where a completed run only has the
    ``metrics`` JSON blob populated. After init_db runs the migration, the
    denormalized columns must be filled from that blob so old runs keep
    sorting/filtering correctly.
    """
    db_path = tmp_path / "test.db"
    # First init creates the schema incl. the new columns; to emulate a legacy
    # row we NULL the denormalized columns after inserting, then re-run init_db
    # to prove the backfill repopulates rows whose columns are NULL.
    init_db(db_path)
    conn = get_connection(db_path)
    now = "2026-01-01T00:00:00Z"
    conn.execute(
        "INSERT INTO sessions (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
        ("s1", "Test", now, now),
    )
    conn.execute(
        "INSERT INTO runs (id, session_id, run_number, status, metrics, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("r1", "s1", 1, "completed",
         '{"Sharpe": 1.42, "CAGR": 0.12, "MaxDD": -0.08}', now),
    )
    # Emulate a legacy row: denormalized columns not yet populated.
    conn.execute(
        "UPDATE runs SET metric_sharpe = NULL, metric_cagr = NULL, "
        "metric_max_dd = NULL WHERE id = 'r1'"
    )
    conn.commit()
    conn.close()

    # Re-run init_db: the backfill migration should populate the NULL columns.
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT metric_sharpe, metric_cagr, metric_max_dd FROM runs WHERE id = 'r1'"
        ).fetchone()
        assert row["metric_sharpe"] == pytest.approx(1.42)
        assert row["metric_cagr"] == pytest.approx(0.12)
        assert row["metric_max_dd"] == pytest.approx(-0.08)
    finally:
        conn.close()


def test_runs_denormalized_backfill_idempotent(tmp_path):
    """L4: re-running init_db is safe and does not clobber existing values."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    init_db(db_path)  # second run must not raise
    conn = get_connection(db_path)
    try:
        info = conn.execute("PRAGMA table_info(runs)").fetchall()
        columns = {row[1] for row in info}
        assert "metric_sharpe" in columns
        assert "metric_cagr" in columns
        assert "metric_max_dd" in columns
    finally:
        conn.close()


def test_sweeps_table_created(tmp_path):
    """Migration creates sweeps table with expected columns."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.execute("PRAGMA table_info(sweeps)")
    columns = {row[1] for row in cursor.fetchall()}
    assert "id" in columns
    assert "session_id" in columns
    assert "sweep_spec" in columns
    assert "status" in columns
    assert "total_runs" in columns
    assert "completed_runs" in columns
    assert "failed_runs" in columns
    assert "best_run_id" in columns
    assert "created_at" in columns
    assert "updated_at" in columns
    conn.close()


def test_runs_sweep_id_column_exists(tmp_path):
    """Migration adds sweep_id column to runs table."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.execute("PRAGMA table_info(runs)")
    columns = {row[1] for row in cursor.fetchall()}
    assert "sweep_id" in columns
    conn.close()


def test_runs_sweep_id_index_exists(tmp_path):
    """Migration creates index on runs.sweep_id."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.execute("PRAGMA index_list(runs)")
    index_names = {row[1] for row in cursor.fetchall()}
    assert "idx_runs_sweep_id" in index_names
    conn.close()


def test_analysis_jobs_table_exists(tmp_path):
    """analysis_jobs table is created during init_db."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        # Table must exist and have the expected columns
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='analysis_jobs'"
        ).fetchone()
        assert row is not None
        schema = row[0].lower()
        for col in ["id", "run_id", "type", "method", "status", "progress",
                     "config", "result_data", "error_message", "duration_ms", "created_at"]:
            assert col in schema, f"Column {col} missing from analysis_jobs"
    finally:
        conn.close()


def test_analysis_jobs_index_exists(tmp_path):
    """Index on run_id is created for analysis_jobs."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_analysis_jobs_run_id'"
        ).fetchone()
        assert row is not None
    finally:
        conn.close()


def test_analysis_jobs_foreign_key_cascade(tmp_path):
    """Deleting a run cascades to its analysis_jobs."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        now = "2026-01-01T00:00:00Z"
        conn.execute(
            "INSERT INTO sessions (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            ("s1", "Test", now, now),
        )
        conn.execute(
            "INSERT INTO runs (id, session_id, run_number, status, created_at) VALUES (?, ?, ?, ?, ?)",
            ("r1", "s1", 1, "completed", now),
        )
        conn.execute(
            "INSERT INTO analysis_jobs (id, run_id, type, status, created_at) VALUES (?, ?, ?, ?, ?)",
            ("j1", "r1", "monte_carlo", "completed", now),
        )
        conn.commit()
        conn.execute("DELETE FROM runs WHERE id = 'r1'")
        conn.commit()
        row = conn.execute("SELECT id FROM analysis_jobs WHERE id = 'j1'").fetchone()
        assert row is None
    finally:
        conn.close()


def test_sessions_has_notes_column(tmp_path):
    """Phase J: sessions table has notes column after migration."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    # Insert a session, verify notes defaults to ''
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, tags, created_at, updated_at) "
        "VALUES ('s1', 'Test', 0, '[]', '2026-01-01', '2026-01-01')"
    )
    conn.commit()
    row = conn.execute("SELECT notes FROM sessions WHERE id = 's1'").fetchone()
    assert row["notes"] == ""
    conn.close()


def test_trade_annotations_table_exists(tmp_path):
    """Phase J: trade_annotations table is created by init_db."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    # Create parent rows for FK constraints
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, tags, created_at, updated_at) "
        "VALUES ('s1', 'Test', 0, '[]', '2026-01-01', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO runs (id, session_id, run_number, status, created_at) "
        "VALUES ('r1', 's1', 1, 'completed', '2026-01-01')"
    )
    # Verify table exists and has expected columns
    conn.execute(
        "INSERT INTO trade_annotations (id, run_id, trade_index, content, tags, created_at, updated_at) "
        "VALUES ('a1', 'r1', 0, 'note', '[]', '2026-01-01', '2026-01-01')"
    )
    conn.commit()
    row = conn.execute("SELECT * FROM trade_annotations WHERE id = 'a1'").fetchone()
    assert row["trade_index"] == 0
    assert row["content"] == "note"
    conn.close()


def test_trade_annotations_unique_constraint(tmp_path):
    """Phase J: (run_id, trade_index) is unique in trade_annotations."""
    import sqlite3 as _sqlite3
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    # Create parent rows for FK constraints
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, tags, created_at, updated_at) "
        "VALUES ('s1', 'Test', 0, '[]', '2026-01-01', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO runs (id, session_id, run_number, status, created_at) "
        "VALUES ('r1', 's1', 1, 'completed', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO trade_annotations (id, run_id, trade_index, content, tags, created_at, updated_at) "
        "VALUES ('a1', 'r1', 0, 'first', '[]', '2026-01-01', '2026-01-01')"
    )
    conn.commit()
    with pytest.raises(_sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO trade_annotations (id, run_id, trade_index, content, tags, created_at, updated_at) "
            "VALUES ('a2', 'r1', 0, 'duplicate', '[]', '2026-01-01', '2026-01-01')"
        )
    conn.close()


def test_journal_entries_table_exists(tmp_path):
    """Phase J: journal_entries table is created by init_db."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    # Create parent session for FK constraint
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, tags, created_at, updated_at) "
        "VALUES ('s1', 'Test', 0, '[]', '2026-01-01', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO journal_entries (id, session_id, title, content, entry_type, created_at, updated_at) "
        "VALUES ('j1', 's1', 'Title', 'Body', 'note', '2026-01-01', '2026-01-01')"
    )
    conn.commit()
    row = conn.execute("SELECT * FROM journal_entries WHERE id = 'j1'").fetchone()
    assert row["entry_type"] == "note"
    assert row["run_id"] is None
    conn.close()


def _v4_database(path: Path) -> None:
    """A database as the v4 build left it, with one run, built from the v4 SQL."""
    v5_start = db_module._MIGRATIONS.index("ALTER TABLE runs ADD COLUMN source_text TEXT")
    conn = sqlite3.connect(path)
    conn.executescript(db_module._SCHEMA_V1)
    for statement in db_module._MIGRATIONS[:v5_start]:
        try:
            conn.execute(statement)
        except sqlite3.OperationalError as exc:
            assert db_module._is_expected_migration_error(exc)
    conn.execute(
        "INSERT INTO sessions (id, name, created_at, updated_at) VALUES ('s1', 'Book', 't', 't')"
    )
    conn.execute(
        """INSERT INTO runs (id, session_id, run_number, status, label, created_at)
           VALUES ('r1', 's1', 1, 'completed', 'kept label', 't')"""
    )
    conn.execute("PRAGMA user_version=4")
    conn.commit()
    conn.close()


def test_v4_database_migrates_forward_to_current(tmp_path):
    db_path = tmp_path / "v4.db"
    _v4_database(db_path)
    columns_before = {row[1] for row in sqlite3.connect(db_path).execute("PRAGMA table_info(runs)")}
    assert "source_text" not in columns_before

    init_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == CURRENT_SCHEMA_VERSION
        columns = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
        assert {"source_text", "source_format", "source_kind", "kind"} <= columns
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "saved_comparisons" in tables
        # Existing rows survive and read as "no kept script".
        row = conn.execute("SELECT label, source_text, source_kind, kind FROM runs WHERE id='r1'").fetchone()
        assert row == ("kept label", None, None, None)
        assert conn.execute("SELECT origin_path FROM sessions WHERE id='s1'").fetchone() == (None,)
    finally:
        conn.close()
    # The real migration was backed up first, under the old version number.
    assert len(list(tmp_path.glob("v4.db.v4.*.bak"))) == 1
    # Running again is a no-op: no second backup.
    init_db(db_path)
    assert len(list(tmp_path.glob("v4.db.v4.*.bak"))) == 1


def test_v5_database_is_refused_by_a_v4_build(tmp_path, monkeypatch):
    """Forward-only: an older build fails closed on a newer database."""
    db_path = tmp_path / "v5.db"
    init_db(db_path)
    monkeypatch.setattr(db_module, "CURRENT_SCHEMA_VERSION", 4)
    with pytest.raises(RuntimeError, match="newer PhotonDesk"):
        init_db(db_path)


def test_the_last_day_of_many_runs_is_read_from_an_index(tmp_path):
    from photondesk.services.run_store import RunStore
    from photondesk.services.session_store import SessionStore
    from photondesk.models import SessionCreate

    path = tmp_path / "desk.db"
    init_db(path)
    conn = get_connection(path)
    conn.execute("DROP INDEX idx_runs_last_day")  # as an earlier PhotonDesk left the file
    runs = RunStore(conn)
    session = SessionStore(conn).create(SessionCreate(name="s"))
    ids = {}
    for day in ("2024-01-31", "2024-06-28", None):
        run = runs.create_run(session.id, None, None, kind="rts_test")
        runs.complete_run(run.id, {}, {}, [], 1, rts={"data_used": {"last_bar": day and f"{day}T00:00:00"}})
        ids[day] = run.id
    broken = runs.create_run(session.id, None, None, kind="rts_test")
    conn.execute("UPDATE runs SET result_data = 'cut off' WHERE id = ?", (broken.id,))
    init_db(path)
    asked = []
    conn.set_trace_callback(asked.append)
    assert runs.script_runs_reaching(session.id, "2024-03-01") == {ids["2024-06-28"]}
    conn.set_trace_callback(None)
    plan = " ".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + asked[-1]))
    assert "idx_runs_last_day" in plan
    conn.execute("UPDATE runs SET result_data = NULL WHERE id = ?", (ids["2024-06-28"],))
    assert runs.script_runs_reaching(session.id, "2024-03-01") == set()
