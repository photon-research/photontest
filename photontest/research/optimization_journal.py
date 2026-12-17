"""One SQLite journal for deterministic native and PhotonDesk optimization resume."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .optimization_identity import OptimizationRunIdentity
from .optimizer import OptimizationPlan, OptimizationWorkItem, Trial
from .provenance import identity


OPTIMIZATION_JOURNAL_SCHEMA_VERSION = 1
_RUN_STATUSES = frozenset(
    {"pending", "running", "interrupted", "failed", "completed", "cancelled"}
)
_TERMINAL_TRIAL_STATUSES = frozenset({"ok", "empty", "error"})
_STATUS_TRANSITIONS = {
    "pending": frozenset({"cancelled", "failed"}),
    "running": frozenset({"interrupted", "failed", "completed", "cancelled"}),
    "interrupted": frozenset({"failed", "cancelled"}),
    "failed": frozenset({"cancelled"}),
    "completed": frozenset(),
    "cancelled": frozenset(),
}


class OptimizationJournalError(ValueError):
    pass


class OptimizationJournalMismatch(OptimizationJournalError):
    def __init__(self, fields: Sequence[str]) -> None:
        self.fields = tuple(fields)
        super().__init__(f"Optimization journal mismatch: {', '.join(self.fields)}")


class OptimizationJournalCorruption(OptimizationJournalError):
    pass


class OptimizationJournalStateError(OptimizationJournalError):
    pass


@dataclass(frozen=True, slots=True)
class OptimizationJournalRun:
    optimization_id: str
    status: str
    identity_digest: str
    plan_digest: str
    finalization_version: int | None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    scalar = getattr(value, "item", None)
    if callable(scalar):
        return _json_safe(scalar())
    raise OptimizationJournalCorruption(
        f"unsupported receipt value type {type(value).__name__}"
    )


def _json_text(value: Any) -> str:
    return json.dumps(
        _json_safe(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _json_document(raw: str, label: str) -> Any:
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise OptimizationJournalCorruption(f"invalid {label} JSON") from exc


class OptimizationJournal:
    """Atomic optimization plan and terminal-cell journal over one SQLite connection."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        *,
        lock: threading.RLock | threading.Lock | None = None,
        owns_connection: bool = False,
        batch_size: int = 8,
        flush_interval_seconds: float = 5.0,
    ) -> None:
        self.connection = connection
        self._lock = lock or threading.RLock()
        self._owns_connection = bool(owns_connection)
        self._batch_size = max(1, int(batch_size))
        self._flush_interval_seconds = max(0.0, float(flush_interval_seconds))
        self._pending: dict[tuple[str, int], tuple[str, str, str, str]] = {}
        self._last_flush = time.monotonic()
        self._initialize_schema()

    @classmethod
    def open_path(
        cls,
        path: str | Path,
        *,
        batch_size: int = 8,
        flush_interval_seconds: float = 5.0,
    ) -> "OptimizationJournal":
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(target, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return cls(
            connection,
            owns_connection=True,
            batch_size=batch_size,
            flush_interval_seconds=flush_interval_seconds,
        )

    def close(self) -> None:
        self.flush()
        if self._owns_connection:
            self.connection.close()
            self._owns_connection = False

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            try:
                self.connection.execute("BEGIN IMMEDIATE")
                yield
            except Exception:
                self.connection.rollback()
                raise
            else:
                self.connection.commit()

    def _initialize_schema(self) -> None:
        with self._lock:
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS optimization_journal_runs (
                    optimization_id TEXT PRIMARY KEY,
                    schema_version INTEGER NOT NULL,
                    identity_digest TEXT NOT NULL,
                    identity_json TEXT NOT NULL,
                    plan_digest TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    capture_returns INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    finalization_version INTEGER
                )"""
            )
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS optimization_journal_trials (
                    optimization_id TEXT NOT NULL,
                    trial_id INTEGER NOT NULL,
                    cell_digest TEXT NOT NULL,
                    receipt_digest TEXT NOT NULL,
                    receipt_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (optimization_id, trial_id),
                    FOREIGN KEY (optimization_id)
                        REFERENCES optimization_journal_runs(optimization_id)
                        ON DELETE CASCADE
                )"""
            )
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS optimization_journal_wfo_runs (
                    wfo_id TEXT PRIMARY KEY,
                    schema_version INTEGER NOT NULL,
                    identity_digest TEXT NOT NULL,
                    identity_json TEXT NOT NULL,
                    plan_digest TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    finalization_version INTEGER
                )"""
            )
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS optimization_journal_wfo_windows (
                    wfo_id TEXT NOT NULL,
                    window_index INTEGER NOT NULL,
                    receipt_digest TEXT NOT NULL,
                    receipt_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (wfo_id, window_index),
                    FOREIGN KEY (wfo_id)
                        REFERENCES optimization_journal_wfo_runs(wfo_id)
                        ON DELETE CASCADE
                )"""
            )
            self.connection.commit()

    def create_or_open_wfo(
        self,
        wfo_id: str,
        identity_document: Mapping[str, Any],
        window_plan: Sequence[Mapping[str, Any]],
    ) -> None:
        """Create or identity-check one ordered completed-window WFO journal."""
        run_id = str(wfo_id).strip()
        if not run_id:
            raise OptimizationJournalError("wfo_id must be non-empty")
        identity_doc = _json_safe(dict(identity_document))
        plan_doc = {"windows": _json_safe(list(window_plan))}
        identity_json = _json_text(identity_doc)
        plan_json = _json_text(plan_doc)
        now = _now_iso()
        with self._transaction():
            row = self.connection.execute(
                "SELECT * FROM optimization_journal_wfo_runs WHERE wfo_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                self.connection.execute(
                    """INSERT INTO optimization_journal_wfo_runs
                       (wfo_id, schema_version, identity_digest, identity_json, plan_digest,
                        plan_json, status, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)""",
                    (
                        run_id, OPTIMIZATION_JOURNAL_SCHEMA_VERSION, identity(identity_doc),
                        identity_json, identity(plan_doc), plan_json, now, now,
                    ),
                )
                return
            stored_identity = _json_document(row["identity_json"], "WFO identity")
            stored_plan = _json_document(row["plan_json"], "WFO plan")
            fields = []
            if int(row["schema_version"]) != OPTIMIZATION_JOURNAL_SCHEMA_VERSION:
                fields.append("schema_version")
            if stored_identity != identity_doc:
                fields.append("identity")
            if stored_plan != plan_doc:
                fields.append("window_plan")
            if fields:
                raise OptimizationJournalMismatch(tuple(fields))
            if row["identity_digest"] != identity(stored_identity):
                raise OptimizationJournalCorruption("WFO identity digest mismatch")
            if row["plan_digest"] != identity(stored_plan):
                raise OptimizationJournalCorruption("WFO plan digest mismatch")

    def _wfo_status(self, wfo_id: str) -> str:
        with self._lock:
            row = self.connection.execute(
                "SELECT status FROM optimization_journal_wfo_runs WHERE wfo_id = ?", (wfo_id,)
            ).fetchone()
        if row is None:
            raise OptimizationJournalStateError("WFO journal does not exist")
        return str(row["status"])

    def start_wfo(self, wfo_id: str, *, resume: bool = False) -> None:
        current = self._wfo_status(wfo_id)
        if resume and current == "completed" and not self.missing_wfo_windows(wfo_id):
            # The outer result store may have failed after journal finalization. Re-projecting
            # from all terminal receipts is safe and must not reopen or duplicate the journal.
            return
        allowed = {"interrupted", "failed"} if resume else {"pending"}
        if current not in allowed:
            raise OptimizationJournalStateError(
                f"cannot {'resume' if resume else 'start'} WFO in {current!r} state"
            )
        with self._transaction():
            self.connection.execute(
                "UPDATE optimization_journal_wfo_runs SET status = 'running', updated_at = ? "
                "WHERE wfo_id = ?",
                (_now_iso(), wfo_id),
            )

    def set_wfo_status(self, wfo_id: str, status: str) -> None:
        normalized = str(status).strip().lower()
        if normalized not in _RUN_STATUSES:
            raise OptimizationJournalStateError(f"unknown WFO status {status!r}")
        current = self._wfo_status(wfo_id)
        if normalized == current:
            return
        if normalized not in _STATUS_TRANSITIONS[current]:
            raise OptimizationJournalStateError(
                f"cannot change WFO status from {current!r} to {normalized!r}"
            )
        if normalized == "completed" and self.missing_wfo_windows(wfo_id):
            raise OptimizationJournalStateError("cannot complete WFO while windows are missing")
        with self._transaction():
            self.connection.execute(
                "UPDATE optimization_journal_wfo_runs SET status = ?, updated_at = ? "
                "WHERE wfo_id = ?",
                (normalized, _now_iso(), wfo_id),
            )

    def _wfo_plan(self, wfo_id: str) -> list[dict[str, Any]]:
        with self._lock:
            row = self.connection.execute(
                "SELECT plan_json FROM optimization_journal_wfo_runs WHERE wfo_id = ?", (wfo_id,)
            ).fetchone()
        if row is None:
            raise OptimizationJournalStateError("WFO journal does not exist")
        document = _json_document(row["plan_json"], "WFO plan")
        windows = document.get("windows") if isinstance(document, dict) else None
        if not isinstance(windows, list):
            raise OptimizationJournalCorruption("WFO window plan is invalid")
        return windows

    def record_wfo_window(self, wfo_id: str, receipt: Mapping[str, Any]) -> bool:
        safe = _json_safe(dict(receipt))
        index = safe.get("window_index")
        if not isinstance(index, int) or index < 1:
            raise OptimizationJournalCorruption("WFO receipt window_index is invalid")
        plan = self._wfo_plan(wfo_id)
        if index > len(plan) or plan[index - 1].get("window_index") != index:
            raise OptimizationJournalCorruption(f"WFO window {index} is absent from the plan")
        required = {
            "window_index", "status", "is_date_range", "oos_date_range", "n_is_trials",
            "training_sample", "oos_sample",
        }
        if not required.issubset(safe) or safe.get("status") not in {
            "ok", "no_is_winner", "empty_oos", "oos_alignment"
        }:
            raise OptimizationJournalCorruption(f"WFO window {index} receipt is incomplete")
        if not safe.get("training_sample") or not safe.get("oos_sample"):
            raise OptimizationJournalCorruption(
                f"WFO window {index} sample evidence is incomplete"
            )
        if safe["status"] == "ok":
            ok_required = {
                "best_config", "is_objective", "oos_equity", "oos_dates", "oos_return",
                "is_metrics", "oos_metrics", "wfe", "oos_opening_equity",
            }
            if (
                not ok_required.issubset(safe)
                or not safe.get("oos_equity")
                or safe.get("oos_opening_equity") is None
            ):
                raise OptimizationJournalCorruption(f"WFO window {index} OOS evidence is incomplete")
            if len(safe["oos_equity"]) != len(safe.get("oos_dates") or []):
                raise OptimizationJournalCorruption(f"WFO window {index} OOS evidence is misaligned")
        receipt_json = _json_text(safe)
        receipt_digest = identity(safe)
        with self._transaction():
            rows = self.connection.execute(
                "SELECT window_index FROM optimization_journal_wfo_windows "
                "WHERE wfo_id = ? ORDER BY window_index", (wfo_id,)
            ).fetchall()
            existing_indices = [int(row["window_index"]) for row in rows]
            existing = self.connection.execute(
                "SELECT receipt_digest, receipt_json FROM optimization_journal_wfo_windows "
                "WHERE wfo_id = ? AND window_index = ?", (wfo_id, index)
            ).fetchone()
            if existing is not None:
                if existing["receipt_digest"] == receipt_digest and existing["receipt_json"] == receipt_json:
                    return False
                raise OptimizationJournalCorruption(f"conflicting WFO window {index} receipt")
            if index != len(existing_indices) + 1 or existing_indices != list(range(1, index)):
                raise OptimizationJournalCorruption("WFO receipts must form a contiguous prefix")
            self.connection.execute(
                """INSERT INTO optimization_journal_wfo_windows
                   (wfo_id, window_index, receipt_digest, receipt_json, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (wfo_id, index, receipt_digest, receipt_json, _now_iso()),
            )
        return True

    def load_wfo_windows(self, wfo_id: str) -> list[dict[str, Any]]:
        plan = self._wfo_plan(wfo_id)
        with self._lock:
            rows = self.connection.execute(
                "SELECT window_index, receipt_digest, receipt_json "
                "FROM optimization_journal_wfo_windows WHERE wfo_id = ? ORDER BY window_index",
                (wfo_id,),
            ).fetchall()
        receipts = []
        for expected, row in enumerate(rows, start=1):
            if int(row["window_index"]) != expected:
                raise OptimizationJournalCorruption("WFO receipts contain a prefix hole")
            receipt = _json_document(row["receipt_json"], "WFO window receipt")
            if not isinstance(receipt, dict) or identity(receipt) != row["receipt_digest"]:
                raise OptimizationJournalCorruption("WFO window receipt digest mismatch")
            if receipt.get("window_index") != expected or plan[expected - 1].get("window_index") != expected:
                raise OptimizationJournalCorruption("WFO window receipt conflicts with the plan")
            receipts.append(receipt)
        return receipts

    def missing_wfo_windows(self, wfo_id: str) -> tuple[int, ...]:
        completed = len(self.load_wfo_windows(wfo_id))
        return tuple(range(completed + 1, len(self._wfo_plan(wfo_id)) + 1))

    def finalize_wfo(self, wfo_id: str, *, version: int = 1) -> bool:
        if self.missing_wfo_windows(wfo_id):
            raise OptimizationJournalStateError("cannot finalize WFO while windows are missing")
        with self._transaction():
            row = self.connection.execute(
                "SELECT finalization_version FROM optimization_journal_wfo_runs WHERE wfo_id = ?",
                (wfo_id,),
            ).fetchone()
            if row is None:
                raise OptimizationJournalStateError("WFO journal does not exist")
            existing = row["finalization_version"]
            if existing is not None:
                if int(existing) == int(version):
                    return False
                raise OptimizationJournalStateError("WFO finalization version conflicts")
            self.connection.execute(
                "UPDATE optimization_journal_wfo_runs SET finalization_version = ?, updated_at = ? "
                "WHERE wfo_id = ?", (int(version), _now_iso(), wfo_id),
            )
        return True

    def create_or_open(
        self,
        optimization_id: str,
        run_identity: OptimizationRunIdentity,
        plan: OptimizationPlan,
    ) -> OptimizationJournalRun:
        run_id = str(optimization_id).strip()
        if not run_id:
            raise OptimizationJournalError("optimization_id must be non-empty")
        identity_document = run_identity.document
        plan_document = plan.document
        identity_json = _json_text(identity_document)
        plan_json = _json_text(plan_document)
        now = _now_iso()
        with self._transaction():
            row = self.connection.execute(
                "SELECT * FROM optimization_journal_runs WHERE optimization_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                self.connection.execute(
                    """INSERT INTO optimization_journal_runs
                       (optimization_id, schema_version, identity_digest, identity_json,
                        plan_digest, plan_json, status, capture_returns, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
                    (
                        run_id,
                        OPTIMIZATION_JOURNAL_SCHEMA_VERSION,
                        run_identity.digest,
                        identity_json,
                        plan.digest,
                        plan_json,
                        int(run_identity.capture_returns),
                        now,
                        now,
                    ),
                )
            else:
                self._validate_existing(row, identity_document, plan_document)
        return self.get_run(run_id)

    def _validate_existing(
        self,
        row: sqlite3.Row,
        identity_document: Mapping[str, Any],
        plan_document: Mapping[str, Any],
    ) -> None:
        if int(row["schema_version"]) != OPTIMIZATION_JOURNAL_SCHEMA_VERSION:
            raise OptimizationJournalMismatch(("schema_version",))
        stored_identity = _json_document(row["identity_json"], "identity")
        stored_plan = _json_document(row["plan_json"], "plan")
        identity_fields = tuple(
            key
            for key in sorted(set(stored_identity) | set(identity_document))
            if stored_identity.get(key) != _json_safe(identity_document).get(key)
        )
        fields = identity_fields + (("plan",) if stored_plan != _json_safe(plan_document) else ())
        if fields:
            raise OptimizationJournalMismatch(fields)
        if row["identity_digest"] != identity(identity_document):
            raise OptimizationJournalCorruption("identity digest does not match identity JSON")
        if row["plan_digest"] != identity(plan_document):
            raise OptimizationJournalCorruption("plan digest does not match plan JSON")

    def get_run(self, optimization_id: str) -> OptimizationJournalRun:
        with self._lock:
            row = self.connection.execute(
                "SELECT * FROM optimization_journal_runs WHERE optimization_id = ?",
                (optimization_id,),
            ).fetchone()
        if row is None:
            raise OptimizationJournalStateError(
                f"Optimization journal {optimization_id!r} does not exist"
            )
        return OptimizationJournalRun(
            optimization_id=str(row["optimization_id"]),
            status=str(row["status"]),
            identity_digest=str(row["identity_digest"]),
            plan_digest=str(row["plan_digest"]),
            finalization_version=(
                int(row["finalization_version"])
                if row["finalization_version"] is not None
                else None
            ),
        )

    def status(self, optimization_id: str) -> str:
        return self.get_run(optimization_id).status

    def start(self, optimization_id: str, *, resume: bool = False) -> None:
        with self._transaction():
            row = self.connection.execute(
                "SELECT status FROM optimization_journal_runs WHERE optimization_id = ?",
                (optimization_id,),
            ).fetchone()
            if row is None:
                raise OptimizationJournalStateError("optimization journal does not exist")
            current = str(row["status"])
            allowed = {"interrupted", "failed"} if resume else {"pending"}
            if current not in allowed:
                raise OptimizationJournalStateError(
                    f"cannot {'resume' if resume else 'start'} optimization in {current!r} state"
                )
            self.connection.execute(
                "UPDATE optimization_journal_runs SET status = 'running', updated_at = ? "
                "WHERE optimization_id = ?",
                (_now_iso(), optimization_id),
            )

    def set_status(self, optimization_id: str, status: str) -> None:
        self.flush()
        normalized = str(status).strip().lower()
        if normalized not in _RUN_STATUSES:
            raise OptimizationJournalStateError(f"unknown optimization status {status!r}")
        if normalized == "completed" and self.missing_work_items(optimization_id):
            raise OptimizationJournalStateError(
                "cannot complete optimization while planned trials are missing"
            )
        current = self.status(optimization_id)
        if normalized != current and normalized not in _STATUS_TRANSITIONS[current]:
            raise OptimizationJournalStateError(
                f"cannot change optimization status from {current!r} to {normalized!r}"
            )
        if normalized == current:
            return
        with self._transaction():
            cursor = self.connection.execute(
                "UPDATE optimization_journal_runs SET status = ?, updated_at = ? "
                "WHERE optimization_id = ?",
                (normalized, _now_iso(), optimization_id),
            )
            if cursor.rowcount != 1:
                raise OptimizationJournalStateError("optimization journal does not exist")

    def recover_interrupted(self) -> int:
        self.flush()
        with self._transaction():
            cursor = self.connection.execute(
                "UPDATE optimization_journal_runs SET status = 'interrupted', updated_at = ? "
                "WHERE status = 'running'",
                (_now_iso(),),
            )
            recovered = int(cursor.rowcount)
            wfo_cursor = self.connection.execute(
                "UPDATE optimization_journal_wfo_runs SET status = 'interrupted', updated_at = ? "
                "WHERE status = 'running'",
                (_now_iso(),),
            )
            return recovered + int(wfo_cursor.rowcount)

    def recover_wfo_interrupted(self, wfo_id: str) -> bool:
        """Recover one stale running WFO without mutating unrelated journal rows."""
        self.flush()
        with self._transaction():
            cursor = self.connection.execute(
                "UPDATE optimization_journal_wfo_runs "
                "SET status = 'interrupted', updated_at = ? "
                "WHERE wfo_id = ? AND status = 'running'",
                (_now_iso(), wfo_id),
            )
            return cursor.rowcount == 1

    def _run_documents(self, optimization_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            row = self.connection.execute(
                "SELECT identity_json, plan_json FROM optimization_journal_runs "
                "WHERE optimization_id = ?",
                (optimization_id,),
            ).fetchone()
        if row is None:
            raise OptimizationJournalStateError("optimization journal does not exist")
        identity_document = _json_document(row["identity_json"], "identity")
        plan_document = _json_document(row["plan_json"], "plan")
        if not isinstance(identity_document, dict) or not isinstance(plan_document, dict):
            raise OptimizationJournalCorruption("journal identity or plan is not an object")
        return identity_document, plan_document

    def _planned_item(self, optimization_id: str, trial_id: int) -> tuple[dict[str, Any], dict[str, Any]]:
        identity_document, plan_document = self._run_documents(optimization_id)
        work_items = plan_document.get("work_items")
        if not isinstance(work_items, list):
            raise OptimizationJournalCorruption("journal plan work_items is invalid")
        for item in work_items:
            if isinstance(item, dict) and item.get("trial_id") == trial_id:
                return identity_document, item
        raise OptimizationJournalCorruption(
            f"trial {trial_id} is absent from the frozen plan"
        )

    def record_trial(self, optimization_id: str, trial: Trial) -> bool:
        trial_id = int(trial.trial_id)
        if trial.status not in _TERMINAL_TRIAL_STATUSES:
            raise OptimizationJournalCorruption(
                f"trial {trial_id} has non-terminal status {trial.status!r}"
            )
        identity_document, planned = self._planned_item(optimization_id, trial_id)
        config = _json_safe(dict(trial.config or {}))
        if config != planned.get("config"):
            raise OptimizationJournalCorruption(
                f"trial {trial_id} config conflicts with the frozen plan"
            )
        if (
            bool(identity_document.get("capture_returns"))
            and trial.status == "ok"
            and trial.returns is None
        ):
            raise OptimizationJournalCorruption(
                f"trial {trial_id} is missing required captured returns"
            )
        receipt = {
            "trial_id": trial_id,
            "config": config,
            "objective": trial.objective,
            "metrics": trial.metrics,
            "status": trial.status,
            "error": trial.error,
            "returns": trial.returns,
            "final_equity": trial.final_equity,
            "trades": trial.trades,
            "candidate_id": trial.candidate_id,
            "executed_run_identity": trial.executed_run_identity,
            "sample_descriptor": trial.sample_descriptor,
            "runtime_seconds": trial.runtime_seconds,
        }
        receipt = _json_safe(receipt)
        receipt_json = _json_text(receipt)
        receipt_digest = identity(receipt)
        cell_digest = identity(
            {
                "run_identity": identity(identity_document),
                "trial_id": trial_id,
                "config": config,
            }
        )
        key = (optimization_id, trial_id)
        pending_value = (cell_digest, receipt_digest, receipt_json, _now_iso())
        with self._lock:
            queued = self._pending.get(key)
            if queued is not None:
                if queued[:3] == pending_value[:3]:
                    return False
                raise OptimizationJournalCorruption(
                    f"conflicting terminal receipt for trial {trial_id}"
                )
            row = self.connection.execute(
                "SELECT receipt_digest, receipt_json FROM optimization_journal_trials "
                "WHERE optimization_id = ? AND trial_id = ?",
                (optimization_id, trial_id),
            ).fetchone()
            if row is not None:
                if row["receipt_digest"] == receipt_digest and row["receipt_json"] == receipt_json:
                    return False
                raise OptimizationJournalCorruption(
                    f"conflicting terminal receipt for trial {trial_id}"
                )
            self._pending[key] = pending_value
            elapsed = time.monotonic() - self._last_flush
            if (
                len(self._pending) >= self._batch_size
                or elapsed >= self._flush_interval_seconds
            ):
                self._flush_locked()
        return True

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._pending:
            self._last_flush = time.monotonic()
            return
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            for (optimization_id, trial_id), value in self._pending.items():
                cell_digest, receipt_digest, receipt_json, created_at = value
                row = self.connection.execute(
                    "SELECT receipt_digest, receipt_json FROM optimization_journal_trials "
                    "WHERE optimization_id = ? AND trial_id = ?",
                    (optimization_id, trial_id),
                ).fetchone()
                if row is not None:
                    if (
                        row["receipt_digest"] == receipt_digest
                        and row["receipt_json"] == receipt_json
                    ):
                        continue
                    raise OptimizationJournalCorruption(
                        f"conflicting terminal receipt for trial {trial_id}"
                    )
                self.connection.execute(
                    """INSERT INTO optimization_journal_trials
                       (optimization_id, trial_id, cell_digest, receipt_digest,
                        receipt_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        optimization_id,
                        trial_id,
                        cell_digest,
                        receipt_digest,
                        receipt_json,
                        created_at,
                    ),
                )
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        else:
            self._pending.clear()
            self._last_flush = time.monotonic()

    def load_trials(self, optimization_id: str) -> list[Trial]:
        self.flush()
        identity_document, plan_document = self._run_documents(optimization_id)
        planned = {
            int(item["trial_id"]): item
            for item in plan_document.get("work_items", [])
            if isinstance(item, dict) and "trial_id" in item
        }
        with self._lock:
            rows = self.connection.execute(
                "SELECT trial_id, cell_digest, receipt_digest, receipt_json "
                "FROM optimization_journal_trials WHERE optimization_id = ? "
                "ORDER BY trial_id",
                (optimization_id,),
            ).fetchall()
        trials: list[Trial] = []
        for row in rows:
            receipt = _json_document(row["receipt_json"], "trial receipt")
            if not isinstance(receipt, dict) or identity(receipt) != row["receipt_digest"]:
                raise OptimizationJournalCorruption("trial receipt digest mismatch")
            ordinal = int(row["trial_id"])
            if receipt.get("trial_id") != ordinal:
                raise OptimizationJournalCorruption("trial receipt ordinal mismatch")
            if ordinal not in planned or receipt.get("config") != planned[ordinal].get("config"):
                raise OptimizationJournalCorruption(
                    f"trial {ordinal} receipt conflicts with frozen plan"
                )
            status = receipt.get("status")
            if status not in _TERMINAL_TRIAL_STATUSES:
                raise OptimizationJournalCorruption(
                    f"trial {ordinal} receipt has unknown terminal status"
                )
            expected_cell_digest = identity(
                {
                    "run_identity": identity(identity_document),
                    "trial_id": ordinal,
                    "config": receipt.get("config"),
                }
            )
            if row["cell_digest"] != expected_cell_digest:
                raise OptimizationJournalCorruption("trial cell identity mismatch")
            if not isinstance(receipt.get("metrics"), dict):
                raise OptimizationJournalCorruption("trial metrics evidence is invalid")
            if (
                bool(identity_document.get("capture_returns"))
                and status == "ok"
                and receipt.get("returns") is None
            ):
                raise OptimizationJournalCorruption(
                    f"trial {ordinal} is missing required captured returns"
                )
            trials.append(
                Trial(
                    trial_id=ordinal,
                    config=dict(receipt.get("config") or {}),
                    objective=receipt.get("objective"),
                    metrics=dict(receipt.get("metrics") or {}),
                    status=str(status),
                    error=receipt.get("error"),
                    returns=receipt.get("returns"),
                    final_equity=receipt.get("final_equity"),
                    trades=receipt.get("trades"),
                    candidate_id=receipt.get("candidate_id"),
                    executed_run_identity=receipt.get("executed_run_identity"),
                    sample_descriptor=receipt.get("sample_descriptor"),
                    runtime_seconds=receipt.get("runtime_seconds"),
                )
            )
        return trials

    def missing_work_items(self, optimization_id: str) -> tuple[OptimizationWorkItem, ...]:
        _, plan_document = self._run_documents(optimization_id)
        completed = {trial.trial_id for trial in self.load_trials(optimization_id)}
        return tuple(
            OptimizationWorkItem(int(item["trial_id"]), dict(item["config"]))
            for item in plan_document.get("work_items", [])
            if int(item["trial_id"]) not in completed
        )

    def finalize(self, optimization_id: str, *, version: int) -> bool:
        self.flush()
        requested = int(version)
        if requested < 1:
            raise OptimizationJournalStateError("finalization version must be >= 1")
        if self.missing_work_items(optimization_id):
            raise OptimizationJournalStateError(
                "cannot finalize optimization while planned trials are missing"
            )
        status = self.status(optimization_id)
        if status not in {"running", "failed", "completed"}:
            raise OptimizationJournalStateError(
                f"cannot finalize optimization in {status!r} state"
            )
        with self._transaction():
            row = self.connection.execute(
                "SELECT finalization_version FROM optimization_journal_runs "
                "WHERE optimization_id = ?",
                (optimization_id,),
            ).fetchone()
            if row is None:
                raise OptimizationJournalStateError("optimization journal does not exist")
            existing = row["finalization_version"]
            if existing is not None:
                if int(existing) == requested:
                    return False
                raise OptimizationJournalStateError(
                    f"optimization was finalized with version {existing}, not {requested}"
                )
            self.connection.execute(
                "UPDATE optimization_journal_runs SET finalization_version = ?, updated_at = ? "
                "WHERE optimization_id = ?",
                (requested, _now_iso(), optimization_id),
            )
        return True


__all__ = [
    "OPTIMIZATION_JOURNAL_SCHEMA_VERSION",
    "OptimizationJournal",
    "OptimizationJournalCorruption",
    "OptimizationJournalError",
    "OptimizationJournalMismatch",
    "OptimizationJournalRun",
    "OptimizationJournalStateError",
]
