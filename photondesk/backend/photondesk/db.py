# backend/photondesk/db.py
"""SQLite database setup and connection management."""

import glob
import hashlib
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from photontest.utils.atomic_io import owner_only


CURRENT_SCHEMA_VERSION = 9
MIN_MIGRATABLE_SCHEMA_VERSION = 2

_SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS sessions (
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

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    run_number INTEGER NOT NULL,
    portfolio_config TEXT,
    data_source TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    metrics TEXT,
    result_data TEXT,
    duration_ms INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    tool_calls TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workspace_layouts (
    workspace_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    layout_json TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trade_annotations (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    trade_index INTEGER NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    tags TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(run_id, trade_index)
);

CREATE INDEX IF NOT EXISTS idx_trade_annotations_run_id ON trade_annotations(run_id);

CREATE TABLE IF NOT EXISTS journal_entries (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    run_id TEXT REFERENCES runs(id) ON DELETE SET NULL,
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    entry_type TEXT NOT NULL DEFAULT 'note',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_journal_session_id ON journal_entries(session_id);
CREATE INDEX IF NOT EXISTS idx_journal_run_id ON journal_entries(run_id);
"""

_MIGRATIONS = [
    "ALTER TABLE sessions ADD COLUMN tags TEXT DEFAULT '[]'",
    "ALTER TABLE sessions ADD COLUMN favorite INTEGER DEFAULT 0",
    "ALTER TABLE sessions ADD COLUMN source_text TEXT",
    "ALTER TABLE sessions ADD COLUMN source_format TEXT",
    "ALTER TABLE sessions ADD COLUMN source_sync_status TEXT DEFAULT 'synced'",
    "ALTER TABLE sessions ADD COLUMN source_diagnostics TEXT DEFAULT '[]'",
    "CREATE INDEX IF NOT EXISTS idx_runs_session_id ON runs(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_workspace_updated ON sessions(workspace_id, updated_at DESC)",
    """CREATE TABLE IF NOT EXISTS sweeps (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        sweep_spec TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        total_runs INTEGER NOT NULL,
        completed_runs INTEGER NOT NULL DEFAULT 0,
        failed_runs INTEGER NOT NULL DEFAULT 0,
        best_run_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    "ALTER TABLE runs ADD COLUMN sweep_id TEXT",
    "CREATE INDEX IF NOT EXISTS idx_runs_sweep_id ON runs(sweep_id)",
    """CREATE TABLE IF NOT EXISTS analysis_jobs (
        id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        type TEXT NOT NULL,
        method TEXT,
        status TEXT NOT NULL DEFAULT 'pending',
        progress INTEGER DEFAULT 0,
        config TEXT,
        result_data TEXT,
        error_message TEXT,
        duration_ms INTEGER,
        created_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_analysis_jobs_run_id ON analysis_jobs(run_id)",
    "ALTER TABLE sessions ADD COLUMN notes TEXT DEFAULT ''",
    """CREATE TABLE IF NOT EXISTS library_roots (
        id TEXT PRIMARY KEY,
        label TEXT NOT NULL,
        path TEXT NOT NULL UNIQUE,
        builtin INTEGER DEFAULT 0,
        created_at TEXT NOT NULL
    )""",
    "ALTER TABLE runs ADD COLUMN logs TEXT DEFAULT '[]'",
    "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at)",
    # X1: how the session was authored — 'config' (guided/template/new, opens
    # guided by default) vs 'source' (PTS-imported/source-defined, preserves
    # the source editor). Existing rows default to 'config'.
    "ALTER TABLE sessions ADD COLUMN source_origin TEXT DEFAULT 'config'",
    # L4: denormalized indexed metric columns (sharpe/cagr/maxdd) so Recent-Runs
    # sort hits real REAL columns + B-tree indexes instead of scanning the
    # metrics JSON blob via json_extract. complete_run() keeps these in sync;
    # the backfill below populates pre-existing completed runs.
    "ALTER TABLE runs ADD COLUMN metric_sharpe REAL",
    "ALTER TABLE runs ADD COLUMN metric_cagr REAL",
    "ALTER TABLE runs ADD COLUMN metric_max_dd REAL",
    "CREATE INDEX IF NOT EXISTS idx_runs_metric_sharpe ON runs(metric_sharpe)",
    "CREATE INDEX IF NOT EXISTS idx_runs_metric_cagr ON runs(metric_cagr)",
    "CREATE INDEX IF NOT EXISTS idx_runs_metric_max_dd ON runs(metric_max_dd)",
    # Idempotent backfill: only touch rows whose denormalized columns are still
    # NULL but have a metrics blob. Re-running init_db never clobbers existing
    # (possibly hand-edited) values and is a no-op once everything is populated.
    """UPDATE runs SET
           metric_sharpe = CAST(json_extract(metrics, '$.Sharpe') AS REAL),
           metric_cagr   = CAST(json_extract(metrics, '$.CAGR') AS REAL),
           metric_max_dd = CAST(json_extract(metrics, '$.MaxDD') AS REAL)
       WHERE metrics IS NOT NULL
         AND metric_sharpe IS NULL
         AND metric_cagr IS NULL
         AND metric_max_dd IS NULL""",
    # L14: promote/shortlist a RUN (not just a session). `favorite` powers the
    # Recent-Runs shortlist filter; `tags` is a JSON array of labels. Existing
    # rows default to not-favorited / no-tags and keep working unchanged.
    "ALTER TABLE runs ADD COLUMN favorite INTEGER DEFAULT 0",
    "ALTER TABLE runs ADD COLUMN tags TEXT DEFAULT '[]'",
    "CREATE INDEX IF NOT EXISTS idx_runs_favorite ON runs(favorite)",
    # Optimizations: a many-trial, durable parameter-optimization record (its own
    # table, mirroring sweeps). Per-trial *summaries* (not full ResultModels) are
    # persisted to bound DB growth; `overfit` holds the DSR/PBO/verdict gate.
    """CREATE TABLE IF NOT EXISTS optimizations (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        spec TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        total_trials INTEGER NOT NULL,
        completed_trials INTEGER NOT NULL DEFAULT 0,
        failed_trials INTEGER NOT NULL DEFAULT 0,
        best_run_id TEXT,
        trial_summaries TEXT DEFAULT '[]',
        overfit TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_optimizations_session_id ON optimizations(session_id)",
    "ALTER TABLE runs ADD COLUMN optimization_id TEXT",
    "CREATE INDEX IF NOT EXISTS idx_runs_optimization_id ON runs(optimization_id)",
    "ALTER TABLE runs ADD COLUMN optimization_trial_id INTEGER",
    """CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_optimization_trial
       ON runs(optimization_id, optimization_trial_id)
       WHERE optimization_id IS NOT NULL AND optimization_trial_id IS NOT NULL""",
    # WFO results are many-run and NOT single-run-keyed, so they cannot live in the run-scoped
    # analysis_jobs table (its run_id is NOT NULL REFERENCES runs(id)). A walk-forward optimization
    # is persisted as an `optimizations` row (spec.method='wfo'); its full serialized payload (the
    # per-window winners + WFE + stitched-OOS curve) — too large/structured for the trial_summaries
    # blob to hold cleanly — lands here, keyed 1:1 by optimization_id.
    """CREATE TABLE IF NOT EXISTS optimization_results (
        optimization_id TEXT PRIMARY KEY REFERENCES optimizations(id) ON DELETE CASCADE,
        payload TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    # §4.f: the cross-run EXPERIMENT leaderboard. Content-addressed: `dedupe_key`
    # (== the core experiment_hash of strategy/config/data) is UNIQUE so re-recording
    # the same experiment is idempotent (one row, stable id). Distinct from the honest-N
    # trial_registry (which owns the gate's multiple-testing N); this owns the leaderboard.
    # `param_space_hash` + `objective` (spec §422) let related sweeps group and the
    # leaderboard filter by objective. Auto-recorded on optimize/WFO completion.
    """CREATE TABLE IF NOT EXISTS experiments (
        id TEXT PRIMARY KEY,
        dedupe_key TEXT NOT NULL UNIQUE,
        strategy_hash TEXT NOT NULL,
        config_json TEXT NOT NULL,
        param_space_hash TEXT,
        objective TEXT,
        data_fingerprint TEXT,
        is_metrics_json TEXT,
        oos_metrics_json TEXT,
        dsr REAL,
        pbo REAL,
        n_trials INTEGER,
        provenance_json TEXT,
        created_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_experiments_strategy_hash ON experiments(strategy_hash)",
    "CREATE INDEX IF NOT EXISTS idx_experiments_dsr ON experiments(dsr)",
    # B1: immutable completed-run receipt and explicit lifecycle timestamps.
    "ALTER TABLE runs ADD COLUMN receipt TEXT",
    "ALTER TABLE runs ADD COLUMN started_at TEXT",
    "ALTER TABLE runs ADD COLUMN finished_at TEXT",
    "ALTER TABLE optimizations ADD COLUMN research_provenance TEXT",
    # Experiment identity v2: one history surface across optimize/sweep/WFO/MC.
    # ALTER statements are idempotently ignored when columns already exist.
    "ALTER TABLE experiments ADD COLUMN experiment_type TEXT NOT NULL DEFAULT 'optimize'",
    "ALTER TABLE experiments ADD COLUMN workflow_id TEXT",
    "ALTER TABLE experiments ADD COLUMN trial_runs_json TEXT",
    "ALTER TABLE experiments ADD COLUMN promotion_notes TEXT",
    "ALTER TABLE experiments ADD COLUMN full_metrics_json TEXT",
    # v4: run identity for the comparison workbench.
    "ALTER TABLE runs ADD COLUMN label TEXT",
    "ALTER TABLE runs ADD COLUMN notes TEXT DEFAULT ''",
    # v5: each run keeps the script it ran. `source_kind` is 'session' when the
    # text is the portfolio's own source at run time, 'generated' when it was
    # written from the run's config because the source did not match it.
    "ALTER TABLE runs ADD COLUMN source_text TEXT",
    "ALTER TABLE runs ADD COLUMN source_format TEXT",
    "ALTER TABLE runs ADD COLUMN source_kind TEXT",
    # v5: named comparisons (workbench selection and view), global when
    # session_id is NULL, else saved from that portfolio's Runs tab.
    """CREATE TABLE IF NOT EXISTS saved_comparisons (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
        state TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_saved_comparisons_session_id ON saved_comparisons(session_id)",
    # v6: authored RTS sessions keep the .rts path their relative paths resolve
    # from; a run's kind is NULL for an ordinary backtest, else rts_test,
    # rts_optimize or rts_scan.
    "ALTER TABLE sessions ADD COLUMN origin_path TEXT",
    "ALTER TABLE runs ADD COLUMN kind TEXT",
    # v7: why an optimization or true walk-forward failed.
    "ALTER TABLE optimizations ADD COLUMN error_message TEXT",
    # v8: the .rts file an RTS session read (encoding, newline, mtime, size,
    # sha256), so saving back keeps the encoding and refuses outside edits.
    "ALTER TABLE sessions ADD COLUMN origin_file TEXT",
    # v9: the script history version an RTS run ran. `script_commit` only when
    # the run's text is that version's exact text; `script_base_commit` for a
    # run of an unsaved edit (of that version).
    "ALTER TABLE runs ADD COLUMN script_commit TEXT",
    "ALTER TABLE runs ADD COLUMN script_base_commit TEXT",
    "CREATE INDEX IF NOT EXISTS idx_runs_script_commit ON runs(script_commit)",
]

# The last day a script run's data reach, read from its saved result. SQLite keeps an index of it up to date by itself, so
# a question about many runs does not read their results. No schema version: an earlier PhotonDesk opens the file too.
RUN_LAST_DAY = "CASE WHEN json_valid(result_data) THEN substr(json_extract(result_data, '$.rts.data_used.last_bar'), 1, 10) END"
# The version that made a run, found the same way: a script's in its result, another run's in its receipt. None before 0.10.5.
RUN_VERSION = ("COALESCE(CASE WHEN json_valid(result_data) THEN json_extract(result_data, '$.rts.photontest_version') END, "
               "CASE WHEN json_valid(receipt) THEN json_extract(receipt, '$.software.photontest_version') END)")
SCRIPT_RUN = "kind IN ('rts_test', 'rts_optimize')"

_MAINTENANCE = (
    f"CREATE INDEX IF NOT EXISTS idx_runs_version ON runs(session_id, {RUN_VERSION})",
    f"CREATE INDEX IF NOT EXISTS idx_runs_last_day ON runs(session_id, {RUN_LAST_DAY}) WHERE {SCRIPT_RUN}",
    """UPDATE runs SET
           metric_sharpe = CAST(json_extract(metrics, '$.Sharpe') AS REAL),
           metric_cagr   = CAST(json_extract(metrics, '$.CAGR') AS REAL),
           metric_max_dd = CAST(json_extract(metrics, '$.MaxDD') AS REAL)
       WHERE metrics IS NOT NULL
         AND metric_sharpe IS NULL
         AND metric_cagr IS NULL
         AND metric_max_dd IS NULL""",
)


def _is_expected_migration_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "duplicate column name" in msg or "already exists" in msg


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Get a SQLite connection with row factory and WAL mode.

    Autocommit: each statement is its own transaction, so a failed write is undone at once and never keeps the
    database locked for the other stores. Several writes that belong together start with an explicit BEGIN.
    """
    conn = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    # PRAGMAs must run outside transactions on Python 3.12+
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    # Wait up to 5s for a lock instead of failing immediately on concurrent writes.
    conn.execute("PRAGMA busy_timeout=5000")
    conn.commit()
    return conn


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _backup_database(conn: sqlite3.Connection, db_path: Path, version: int) -> Path:
    """Create and verify a consistent SQLite backup before a real migration."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_path = db_path.with_name(f"{db_path.name}.v{version}.{stamp}.bak")
    backup_conn = sqlite3.connect(str(backup_path))
    try:
        conn.backup(backup_conn)
    finally:
        backup_conn.close()
    if not backup_path.exists() or backup_path.stat().st_size == 0:
        raise RuntimeError(f"PhotonDesk migration backup was not created: {backup_path}")
    # Force a complete read so an unreadable/truncated backup fails before mutation.
    verify = sqlite3.connect(str(backup_path))
    try:
        if verify.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError(f"PhotonDesk migration backup failed integrity check: {backup_path}")
    finally:
        verify.close()
    _sha256(backup_path)
    return backup_path


def _restore_database(db_path: Path, backup_path: Path) -> None:
    """Restore the verified migration backup without retaining partial WAL state."""
    expected = _sha256(backup_path)
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            sidecar.unlink()
    shutil.copy2(backup_path, db_path)
    if _sha256(db_path) != expected:
        raise RuntimeError(f"PhotonDesk migration restore verification failed: {db_path}")


def init_db(db_path: Path) -> None:
    """Initialize or migrate the local database with one-version recovery.

    Unversioned pre-0.8 databases are the one supported legacy version. Every
    real migration is backed up first; unknown future/older versions fail closed.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.touch()
    for file in db_path.parent.glob(f"{glob.escape(db_path.name)}*"):  # SQLite gives its other files the rights of this one
        owner_only(file)
    existed = db_path.exists() and db_path.stat().st_size > 0
    if existed:
        probe = sqlite3.connect(str(db_path))
        try:
            version = int(probe.execute("PRAGMA user_version").fetchone()[0])
        finally:
            probe.close()
        if version > CURRENT_SCHEMA_VERSION:
            raise RuntimeError(
                f"Database schema v{version} requires a newer PhotonDesk "
                f"(this build supports v{CURRENT_SCHEMA_VERSION})"
            )
        if version != 0 and version < MIN_MIGRATABLE_SCHEMA_VERSION:
            raise RuntimeError(
                f"Database schema v{version} is too old to migrate directly; "
                f"restore with the previous PhotonDesk release first"
            )
    else:
        version = CURRENT_SCHEMA_VERSION

    conn = get_connection(db_path)
    backup_path: Path | None = None
    try:
        needs_migration = existed and version < CURRENT_SCHEMA_VERSION
        if needs_migration:
            backup_path = _backup_database(conn, db_path, version)

        # Fresh creation and legacy migration share the same additive SQL. The
        # operations are idempotent; expected duplicate-column errors are ignored.
        conn.executescript(_SCHEMA_V1)
        conn.execute("BEGIN IMMEDIATE")
        if not existed or needs_migration:
            for migration in _MIGRATIONS:
                try:
                    conn.execute(migration)
                except sqlite3.OperationalError as exc:
                    if not _is_expected_migration_error(exc):
                        raise
        for statement in _MAINTENANCE:
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version={CURRENT_SCHEMA_VERSION}")
        conn.commit()
    except Exception:
        try:
            rollback = getattr(conn, "rollback", None)
            if rollback is not None:
                rollback()
        finally:
            conn.close()
        if backup_path is not None:
            _restore_database(db_path, backup_path)
        raise
    finally:
        try:
            conn.close()
        except Exception:
            pass
