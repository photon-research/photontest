"""Persistence layer for runs and artifacts."""
from __future__ import annotations
import sqlite3, json, os, shutil
import logging
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
from typing import Iterator, Optional
from ..domain.models import RunSpec, RunRecord, RunStatus, ResultModel
from ..domain.annotations import Annotation, AnnotationType, ResearchSession
from photontest.utils.atomic_io import owner_only

from .io_utils import atomic_write_text

SCHEMA_VERSION = 4  # Run-creation idempotency
MIN_MIGRATABLE_SCHEMA_VERSION = 1
DEFAULT_DATA_DIR = Path(os.environ.get("PHOTONTEST_GUI_DATA_DIR", Path.home() / ".local" / "share" / "photontest_gui"))


logger = logging.getLogger(__name__)


class IdempotencyConflictError(ValueError):
    """A caller reused an idempotency key for a different normalized run."""


def _probe_result_store_schema(db_path: Path) -> int | None:
    if not db_path.exists() or db_path.stat().st_size == 0:
        return None
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        has_meta = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
        ).fetchone()
        if has_meta is None:
            return MIN_MIGRATABLE_SCHEMA_VERSION
        row = connection.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
        if row is None:
            return MIN_MIGRATABLE_SCHEMA_VERSION
        raw = row[0]
        try:
            version = int(raw)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid result-store schema version {raw!r}") from exc
        if str(version) != str(raw).strip():
            raise RuntimeError(f"Invalid result-store schema version {raw!r}")
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"Result-store schema v{version} requires a newer PhotonTest "
                f"(this build supports v{SCHEMA_VERSION})"
            )
        if version < MIN_MIGRATABLE_SCHEMA_VERSION:
            raise RuntimeError(
                f"Result-store schema v{version} is too old to migrate directly"
            )
        return version
    finally:
        connection.close()


def _backup_result_store(db_path: Path, version: int) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = db_path.with_name(f"{db_path.name}.v{version}.{stamp}.bak")
    source_connection = None
    backup_connection = None
    completed = False
    try:
        source_connection = sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro", uri=True
        )
        backup_connection = sqlite3.connect(destination)
        source_connection.backup(backup_connection)
        backup_connection.commit()
        backup_connection.close()
        backup_connection = None
        source_connection.close()
        source_connection = None
        os.chmod(destination, 0o600)
        completed = True
        return destination
    finally:
        if backup_connection is not None:
            backup_connection.close()
        if source_connection is not None:
            source_connection.close()
        if not completed and destination.exists():
            destination.unlink()


def _restore_result_store(db_path: Path, backup_path: Path) -> None:
    source_connection = sqlite3.connect(
        f"{backup_path.resolve().as_uri()}?mode=ro", uri=True
    )
    destination_connection = sqlite3.connect(db_path)
    try:
        if source_connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError(
                f"Result-store backup failed integrity check: {backup_path}"
            )
        source_connection.backup(destination_connection)
        destination_connection.commit()
        destination_connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        destination_connection.close()
        source_connection.close()


class ResultStore:
    """Sqlite-backed run index + artifact directory management."""
    
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = (
            Path(data_dir)
            if data_dir
            else Path(os.environ.get("PHOTONTEST_GUI_DATA_DIR", DEFAULT_DATA_DIR))
        )
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "runs.db"
        existing_version = _probe_result_store_schema(self.db_path)
        backup_path: Path | None = None
        if existing_version is not None and existing_version < SCHEMA_VERSION:
            backup_path = _backup_result_store(self.db_path, existing_version)
        try:
            self.artifacts_dir = self.data_dir / "artifacts"
            self.artifacts_dir.mkdir(exist_ok=True)
            self.db_path.touch()
            for private in (self.artifacts_dir, *self.data_dir.glob(f"{self.db_path.name}*")):
                owner_only(private)
            self._init_db()
        except Exception:
            if backup_path is not None:
                _restore_result_store(self.db_path, backup_path)
            raise

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a sqlite connection with safety pragmas.
        
        Rationale:
        - GUI uses multiple threads (UI + worker reader) -> avoid transient 'database is locked'
        - Foreign keys need to be enabled per connection for ON DELETE CASCADE
        """
        conn = sqlite3.connect(self.db_path, timeout=5)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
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
                    progress_phase TEXT DEFAULT '',
                    provenance_json TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)
            # Annotations table (schema v2)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS annotations (
                    id TEXT PRIMARY KEY,
                    annotation_type TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    trade_idx INTEGER,
                    start_date TEXT,
                    end_date TEXT,
                    color TEXT,
                    metadata TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_annotations_run_id ON annotations(run_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_annotations_type ON annotations(annotation_type)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS run_idempotency (
                    scope TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (scope, idempotency_key),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                )
            """)
            # Research sessions table (schema v2)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS research_sessions (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    session_data TEXT NOT NULL
                )
            """)
            # Check/set schema version
            cur = conn.execute("SELECT value FROM meta WHERE key='schema_version'")
            row = cur.fetchone()
            if row is None:
                conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
            else:
                # Migrate if needed
                try:
                    old_version = int(row[0])
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"Invalid result-store schema version {row[0]!r}"
                    ) from exc
                if old_version > SCHEMA_VERSION:
                    raise RuntimeError(
                        f"Result-store schema v{old_version} requires a newer PhotonTest "
                        f"(this build supports v{SCHEMA_VERSION})"
                    )
                if old_version < MIN_MIGRATABLE_SCHEMA_VERSION:
                    raise RuntimeError(
                        f"Result-store schema v{old_version} is too old to migrate directly"
                    )
                if old_version < SCHEMA_VERSION:
                    self._migrate_schema(conn, old_version, SCHEMA_VERSION)
                    conn.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(SCHEMA_VERSION),))
            conn.commit()
    
    def _migrate_schema(self, conn, from_version: int, to_version: int):
        """Run schema migrations."""
        if from_version < 3 <= to_version:
            # Add provenance_json column for v3
            try:
                conn.execute("ALTER TABLE runs ADD COLUMN provenance_json TEXT")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
        if from_version < 4 <= to_version:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS run_idempotency (
                    scope TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (scope, idempotency_key),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                )
            """)

    def _prepare_run(self, spec: RunSpec, provenance=None) -> RunRecord:
        """Create the immutable run files, but do not insert the database row."""
        spec_copy = spec.clone(
            engine_options=dict(spec.engine_options) if spec.engine_options else {},
            tags=list(spec.tags) if spec.tags else [],
            notes=spec.notes,
        )
        record = RunRecord.create(spec_copy, provenance=provenance)
        record.artifact_path = str(self.artifacts_dir / record.run_id)
        Path(record.artifact_path).mkdir(exist_ok=True)

        opts = spec_copy.engine_options or {}
        deferred_config = opts.pop("_portfolio_config_deferred", None)
        if deferred_config:
            atomic_write_text(Path(record.artifact_path) / "portfolio_config.json", deferred_config)
        atomic_write_text(Path(record.artifact_path) / "run_spec.json", spec_copy.to_json())
        return record

    @staticmethod
    def _insert_run(conn: sqlite3.Connection, record: RunRecord) -> None:
        row = record.to_row()
        cols = ", ".join(row.keys())
        placeholders = ", ".join("?" * len(row))
        conn.execute(
            f"INSERT INTO runs ({cols}) VALUES ({placeholders})",
            list(row.values()),
        )
    
    def create_run(self, spec: RunSpec, provenance=None) -> RunRecord:
        """Create a new run record (pending status).
        
        Args:
            spec: Run specification
            provenance: Optional RunProvenance tracking how this run was created
            
        Notes:
            Handles deferred portfolio config snapshots: if engine_options contains
            _portfolio_config_deferred, writes it to the artifact file and removes
            the marker before persisting the spec.
        """
        record = self._prepare_run(spec, provenance=provenance)
        with self._connect() as conn:
            self._insert_run(conn, record)
            conn.commit()
        return record

    def create_run_idempotent(
        self,
        spec: RunSpec,
        *,
        scope: str,
        idempotency_key: str,
        payload_sha256: str,
        provenance=None,
    ) -> tuple[RunRecord, bool]:
        """Atomically bind a caller key to one normalized run.

        Returns ``(record, created)``. Existing pending, running, completed, or
        failed records are returned unchanged after a process restart. Reusing
        the key for a different payload is always a conflict.
        """
        prepared = self._prepare_run(spec, provenance=provenance)
        keep_prepared = False
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.row_factory = sqlite3.Row
                existing = conn.execute(
                    "SELECT payload_sha256, run_id FROM run_idempotency "
                    "WHERE scope = ? AND idempotency_key = ?",
                    (scope, idempotency_key),
                ).fetchone()
                if existing is not None:
                    if existing["payload_sha256"] != payload_sha256:
                        raise IdempotencyConflictError(
                            "idempotency_key is already bound to a different normalized run"
                        )
                    run_row = conn.execute(
                        "SELECT * FROM runs WHERE run_id = ?", (existing["run_id"],)
                    ).fetchone()
                    if run_row is None:
                        raise RuntimeError("idempotency record refers to a missing run")
                    return RunRecord.from_row(dict(run_row)), False

                self._insert_run(conn, prepared)
                conn.execute(
                    "INSERT INTO run_idempotency "
                    "(scope, idempotency_key, payload_sha256, run_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        scope,
                        idempotency_key,
                        payload_sha256,
                        prepared.run_id,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                # Do not retain the prepared artifact until both rows are durable.
                # Relying on the connection context's implicit commit would set
                # keep_prepared before a commit failure can be observed.
                conn.commit()
                keep_prepared = True
                return prepared, True
        finally:
            if not keep_prepared and prepared.artifact_path:
                shutil.rmtree(prepared.artifact_path, ignore_errors=True)
    
    def get_run(self, run_id: str) -> Optional[RunRecord]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
            row = cur.fetchone()
            return RunRecord.from_row(dict(row)) if row else None

    def claim_pending_run_for_launch(self, run_id: str) -> tuple[RunRecord, bool]:
        """Atomically move one durable pending run to running for dispatch."""
        started_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.row_factory = sqlite3.Row
            changed = conn.execute(
                "UPDATE runs SET status = ?, started_at = ? "
                "WHERE run_id = ? AND status = ?",
                (RunStatus.RUNNING.value, started_at, run_id, RunStatus.PENDING.value),
            ).rowcount
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            conn.commit()
        if row is None:
            raise RuntimeError(f"run disappeared before launch: {run_id}")
        return RunRecord.from_row(dict(row)), bool(changed)
    
    def list_runs(self, limit: int = 100, status: Optional[RunStatus] = None) -> list[RunRecord]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            query = "SELECT * FROM runs"
            params = []
            if status:
                query += " WHERE status = ?"
                params.append(status.value)
            query += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)
            cur = conn.execute(query, params)
            return [RunRecord.from_row(dict(r)) for r in cur.fetchall()]
    
    def update_run(self, record: RunRecord):
        """Update run record in db."""
        with self._connect() as conn:
            conn.execute("""
                UPDATE runs SET 
                    status=?, started_at=?, finished_at=?, duration_secs=?,
                    error_message=?, progress_pct=?, progress_phase=?
                WHERE run_id=?
            """, (
                record.status.value,
                record.started_at.isoformat() if record.started_at else None,
                record.finished_at.isoformat() if record.finished_at else None,
                record.duration_secs,
                record.error_message,
                record.progress_pct,
                record.progress_phase,
                record.run_id,
            ))
            conn.commit()
    
    def delete_run(self, run_id: str, artifact_path: Optional[str] = None, allow_running: bool = False) -> bool:
        """Delete a run row and best-effort delete its artifact directory.
        
        Notes:
        - DB deletion happens first for consistency.
        - Artifact deletion is best-effort; failures are logged but don't crash the UI.
        - artifact_path can be provided by callers (bulk deletes) to avoid an extra DB read.
        """
        ap = artifact_path
        # Safety: don't allow deleting active runs unless explicitly overridden.
        # This prevents racey "worker still writing artifacts" issues.
        status = None
        if not allow_running:
            with self._connect() as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.execute("SELECT status, artifact_path FROM runs WHERE run_id = ?", (run_id,))
                row = cur.fetchone()
                if not row:
                    return False
                status = row["status"]
                if ap is None:
                    ap = row["artifact_path"]
            if status == RunStatus.RUNNING.value:
                return False
        elif ap is None:
            record = self.get_run(run_id)
            if not record:
                return False
            ap = record.artifact_path
        # Remove from db
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            conn.commit()
            if getattr(cur, "rowcount", 0) <= 0:
                return False
        # Remove artifact directory after DB commit (keeps DB consistent on failure)
        try:
            if ap and Path(ap).exists():
                shutil.rmtree(ap)
        except Exception as e:
            # Orphaned artifacts are tolerable; keep DB correct and warn for cleanup.
            try:
                import logging
                logging.getLogger(__name__).warning("Failed to delete artifacts for run %s at %s: %s", run_id, ap, e)
            except Exception:
                pass
        return True
    
    def delete_runs_older_than(self, cutoff: datetime, exclude_running: bool = True) -> int:
        """Delete all runs created before cutoff date. Returns count deleted."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            query = "SELECT run_id, artifact_path FROM runs WHERE created_at < ?"
            params = [cutoff.isoformat()]
            if exclude_running:
                query += " AND status != 'running'"
            cur = conn.execute(query, params)
            rows = cur.fetchall()
        deleted = 0
        for row in rows:
            ap = row["artifact_path"] if "artifact_path" in row.keys() else None
            if self.delete_run(row["run_id"], artifact_path=ap):
                deleted += 1
        return deleted
    
    def delete_all_runs(self, exclude_running: bool = True) -> int:
        """Delete all runs. Returns count deleted."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            query = "SELECT run_id, artifact_path FROM runs"
            if exclude_running:
                query += " WHERE status != 'running'"
            cur = conn.execute(query)
            rows = cur.fetchall()
        deleted = 0
        for row in rows:
            ap = row["artifact_path"] if "artifact_path" in row.keys() else None
            if self.delete_run(row["run_id"], artifact_path=ap):
                deleted += 1
        return deleted
    
    def save_result(self, run_id: str, result: ResultModel):
        """Save ResultModel to artifact directory."""
        record = self.get_run(run_id)
        if not record or not record.artifact_path:
            raise ValueError(f"Run {run_id} not found or has no artifact path")
        result_path = Path(record.artifact_path) / "result.json"
        atomic_write_text(result_path, result.to_persisted_json())
    
    def load_result(self, run_id: str) -> Optional[ResultModel]:
        """Load ResultModel from artifact directory."""
        record = self.get_run(run_id)
        if not record or not record.artifact_path:
            return None
        result_path = Path(record.artifact_path) / "result.json"
        if not result_path.exists():
            return None
        try:
            return ResultModel.from_persisted_json(result_path.read_text())
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Failed to load persisted result payload for run %s: %s", run_id, exc)
            return None
    
    # ============= Annotation Methods =============
    
    def add_annotation(self, annotation: Annotation) -> Annotation:
        """Add an annotation to the database."""
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO annotations (id, annotation_type, run_id, content, created_at, 
                                         updated_at, trade_idx, start_date, end_date, color, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                annotation.id,
                annotation.annotation_type.value,
                annotation.run_id,
                annotation.content,
                annotation.created_at.isoformat(),
                annotation.updated_at.isoformat(),
                annotation.trade_idx,
                annotation.start_date,
                annotation.end_date,
                annotation.color,
                json.dumps(annotation.metadata) if annotation.metadata else None,
            ))
            conn.commit()
        return annotation
    
    def update_annotation(self, annotation: Annotation) -> None:
        """Update an existing annotation."""
        annotation.updated_at = datetime.now(timezone.utc)
        with self._connect() as conn:
            conn.execute("""
                UPDATE annotations SET content=?, updated_at=?, metadata=?
                WHERE id=?
            """, (
                annotation.content,
                annotation.updated_at.isoformat(),
                json.dumps(annotation.metadata) if annotation.metadata else None,
                annotation.id,
            ))
            conn.commit()
    
    def delete_annotation(self, annotation_id: str) -> bool:
        """Delete an annotation."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM annotations WHERE id=?", (annotation_id,))
            conn.commit()
            return cur.rowcount > 0
    
    def get_annotations(self, run_id: str, annotation_type: Optional[AnnotationType] = None) -> list[Annotation]:
        """Get all annotations for a run, optionally filtered by type."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            query = "SELECT * FROM annotations WHERE run_id=?"
            params = [run_id]
            if annotation_type:
                query += " AND annotation_type=?"
                params.append(annotation_type.value)
            query += " ORDER BY created_at DESC"
            cur = conn.execute(query, params)
            return [self._row_to_annotation(dict(r)) for r in cur.fetchall()]
    
    def get_run_tags(self, run_id: str) -> list[str]:
        """Get all tags for a run."""
        annotations = self.get_annotations(run_id, AnnotationType.TAG)
        return [a.content for a in annotations]
    
    def get_trade_annotations(self, run_id: str, trade_idx: Optional[int] = None) -> list[Annotation]:
        """Get trade annotations, optionally for a specific trade."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            query = "SELECT * FROM annotations WHERE run_id=? AND annotation_type=?"
            params = [run_id, AnnotationType.TRADE_NOTE.value]
            if trade_idx is not None:
                query += " AND trade_idx=?"
                params.append(trade_idx)
            query += " ORDER BY created_at DESC"
            cur = conn.execute(query, params)
            return [self._row_to_annotation(dict(r)) for r in cur.fetchall()]
    
    def search_annotations(self, search_term: str, limit: int = 50) -> list[Annotation]:
        """Search annotations by content."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute("""
                SELECT * FROM annotations 
                WHERE content LIKE ? 
                ORDER BY updated_at DESC LIMIT ?
            """, (f"%{search_term}%", limit))
            return [self._row_to_annotation(dict(r)) for r in cur.fetchall()]
    
    def _row_to_annotation(self, row: dict) -> Annotation:
        """Convert a database row to an Annotation object."""
        return Annotation(
            id=row["id"],
            annotation_type=AnnotationType(row["annotation_type"]),
            run_id=row["run_id"],
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            trade_idx=row.get("trade_idx"),
            start_date=row.get("start_date"),
            end_date=row.get("end_date"),
            color=row.get("color"),
            metadata=json.loads(row["metadata"]) if row.get("metadata") else {},
        )
    
    # ============= Research Session Methods =============
    
    def save_session(self, session: ResearchSession) -> ResearchSession:
        """Save or update a research session."""
        session.updated_at = datetime.now(timezone.utc)
        with self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO research_sessions (id, name, description, created_at, updated_at, session_data)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                session.id,
                session.name,
                session.description,
                session.created_at.isoformat(),
                session.updated_at.isoformat(),
                session.to_json(),
            ))
            conn.commit()
        return session
    
    def get_session(self, session_id: str) -> Optional[ResearchSession]:
        """Get a research session by ID."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute("SELECT session_data FROM research_sessions WHERE id=?", (session_id,))
            row = cur.fetchone()
            return ResearchSession.from_json(row["session_data"]) if row else None
    
    def list_sessions(self, limit: int = 20) -> list[ResearchSession]:
        """List all research sessions."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                "SELECT session_data FROM research_sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,)
            )
            return [ResearchSession.from_json(r["session_data"]) for r in cur.fetchall()]
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a research session."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM research_sessions WHERE id=?", (session_id,))
            conn.commit()
            return cur.rowcount > 0
