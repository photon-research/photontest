"""SQLite-backed optimization persistence.

Mirrors `SweepStore`: a thin store over the durable `optimizations` table. Per-trial
*summaries* (not full ResultModels) are persisted to bound DB growth; `overfit`
holds the optimizer's DSR/PBO/verdict robustness gate.
"""

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class OptimizationOut:
    """Shaped view of an `optimizations` row.

    Local dataclass until the Pydantic `OptimizationOut` model lands (Task 2);
    field set matches that model so callers/routes can swap without changes.
    """

    id: str
    session_id: str
    spec: dict[str, Any]
    status: str
    total_trials: int
    completed_trials: int
    failed_trials: int
    best_run_id: str | None
    trial_summaries: list[dict[str, Any]] = field(default_factory=list)
    overfit: dict[str, Any] | None = None
    # Walk-forward optimization payload (per-window winners + paired IS/OOS metrics + WFE + stitched
    # OOS curve), surfaced on the detail view so the OptimizeTab renders the WFO panel. Lives 1:1 in
    # the side ``optimization_results`` table; None for plain (non-WFO) optimizations.
    wfo: dict[str, Any] | None = None
    research_provenance: dict[str, Any] | None = None
    error_message: str | None = None
    created_at: str = ""
    updated_at: str = ""


class OptimizationStore:
    """SQLite-backed optimization store over a single shared connection.

    The connection is opened with ``check_same_thread=False`` so it can be used from both the
    background ``OptimizationService.execute`` task and the synchronous ``DELETE`` cancel route
    (which share ONE connection in ``main.py``). SQLite allows cross-thread access in that mode but
    does NOT serialize the implicit-transaction state, so two threads issuing ``execute``+``commit``
    can interleave and trip "cannot commit - no transaction is active" / "cannot start a transaction
    within a transaction" / cursor ``InterfaceError``. A per-store lock serializes every
    statement+commit (and reads, which share the same cursor/connection state), making each store
    operation atomic with respect to all others on the connection.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()
        self._journal = None

    def optimization_journal(self):
        """Return the shared core journal over PhotonDesk's managed connection/lock."""
        if self._journal is None:
            from photontest.research.optimization_journal import OptimizationJournal
            self._journal = OptimizationJournal(self._conn, lock=self._lock)
        return self._journal

    def recover_interrupted_optimizations(self) -> int:
        """Mark process-owned running jobs interrupted after backend restart."""
        now = _now_iso()
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE optimizations SET status = 'interrupted', updated_at = ? "
                "WHERE status = 'running'",
                (now,),
            )
            count = int(cursor.rowcount)
            table = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'optimization_journal_runs'"
            ).fetchone()
            if table is not None:
                self._conn.execute(
                    "UPDATE optimization_journal_runs SET status = 'interrupted', "
                    "updated_at = ? WHERE status = 'running'",
                    (now,),
                )
            self._conn.commit()
        return count

    def create(
        self, session_id: str, spec: dict, total_trials: int,
        research_provenance: dict | None = None,
    ) -> OptimizationOut:
        opt_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """INSERT INTO optimizations
                   (id, session_id, spec, status, total_trials, completed_trials,
                    failed_trials, best_run_id, trial_summaries, overfit,
                    created_at, updated_at, research_provenance)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (opt_id, session_id, json.dumps(spec), "pending", total_trials,
                 0, 0, None, json.dumps([]), None, now, now,
                 json.dumps(research_provenance) if research_provenance else None),
            )
            self._conn.commit()
        return OptimizationOut(
            id=opt_id,
            session_id=session_id,
            spec=spec,
            status="pending",
            total_trials=total_trials,
            completed_trials=0,
            failed_trials=0,
            best_run_id=None,
            trial_summaries=[],
            overfit=None,
            research_provenance=research_provenance,
            created_at=now,
            updated_at=now,
        )

    def get(self, opt_id: str) -> OptimizationOut | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM optimizations WHERE id = ?", (opt_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_out(row)

    def list_for_session(self, session_id: str) -> list[OptimizationOut]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM optimizations WHERE session_id = ? ORDER BY created_at DESC",
                (session_id,),
            ).fetchall()
        return [self._row_to_out(row) for row in rows]

    def update_status(self, opt_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET status = ?, updated_at = ? WHERE id = ?",
                (status, _now_iso(), opt_id),
            )
            self._conn.commit()

    def start_running_cas(self, opt_id: str) -> str:
        """Compare-and-set the ENTRY transition to ``running`` WITHOUT clobbering a ``cancelled`` row.

        A cancel delivered in the ``pending`` window (DELETE route flips ``cancelled`` before the
        background ``execute`` runs) must survive: this sets ``status='running'`` only when the row is
        not already ``cancelled`` (atomic under the store lock), then returns the EFFECTIVE status —
        ``'cancelled'`` if the cancel won (caller short-circuits to the cancelled-terminal path), else
        ``'running'``."""
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET status = 'running', updated_at = ? "
                "WHERE id = ? AND status NOT IN ('cancelled', 'interrupted')",
                (_now_iso(), opt_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT status FROM optimizations WHERE id = ?", (opt_id,),
            ).fetchone()
        return row["status"] if row else "running"

    def set_terminal_status_cas(
        self, opt_id: str, status: str, error_message: str | None = None,
    ) -> str:
        """Compare-and-set the terminal status WITHOUT clobbering a ``cancelled`` row.

        A cooperative cancel sets ``status='cancelled'`` from the DELETE route while the background
        ``execute`` is still finishing; that finish must NOT overwrite the cancel with ``completed``.
        This sets ``status`` only when the current row is not already ``cancelled`` (atomic under the
        store lock), then returns the EFFECTIVE status (the cancel if it won, else the new status)."""
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET status = ?, error_message = ?, updated_at = ? "
                "WHERE id = ? AND status NOT IN ('cancelled', 'interrupted')",
                (status, error_message, _now_iso(), opt_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT status FROM optimizations WHERE id = ?", (opt_id,),
            ).fetchone()
        return row["status"] if row else status

    def increment_completed(self, opt_id: str) -> int:
        """Atomically bump completed_trials and return the new running count (so callers can emit a
        live progress event without a second read)."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE optimizations SET completed_trials = completed_trials + 1, "
                "updated_at = ? WHERE id = ? "
                "RETURNING completed_trials",
                (_now_iso(), opt_id),
            )
            row = cur.fetchone()
            self._conn.commit()
        return int(row["completed_trials"]) if row is not None else 0

    def increment_failed(self, opt_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET failed_trials = failed_trials + 1, "
                "updated_at = ? WHERE id = ?",
                (_now_iso(), opt_id),
            )
            self._conn.commit()

    def set_trial_counts(self, opt_id: str, *, completed: int, failed: int) -> None:
        """Set absolute terminal counts so resumed/finalized runs remain idempotent."""
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET completed_trials = ?, failed_trials = ?, "
                "updated_at = ? WHERE id = ?",
                (int(completed), int(failed), _now_iso(), opt_id),
            )
            self._conn.commit()

    def set_best_run(self, opt_id: str, run_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET best_run_id = ?, updated_at = ? WHERE id = ?",
                (run_id, _now_iso(), opt_id),
            )
            self._conn.commit()

    def set_trial_summaries(self, opt_id: str, summaries: list[dict]) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET trial_summaries = ?, updated_at = ? WHERE id = ?",
                (json.dumps(summaries), _now_iso(), opt_id),
            )
            self._conn.commit()

    def set_overfit(self, opt_id: str, overfit: dict) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET overfit = ?, updated_at = ? WHERE id = ?",
                (json.dumps(overfit), _now_iso(), opt_id),
            )
            self._conn.commit()

    def set_research_provenance(self, opt_id: str, provenance: dict) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE optimizations SET research_provenance = ?, updated_at = ? WHERE id = ?",
                (json.dumps(provenance), _now_iso(), opt_id),
            )
            self._conn.commit()

    def set_result(self, opt_id: str, payload: dict) -> None:
        """Persist a large/structured result payload (e.g. a walk-forward optimization's per-window
        winners + WFE + stitched-OOS curve) in the side `optimization_results` table, keyed 1:1 by
        optimization_id. Upserts so a re-run replaces the prior payload."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO optimization_results (optimization_id, payload, created_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(optimization_id) DO UPDATE SET payload = excluded.payload, "
                "created_at = excluded.created_at",
                (opt_id, json.dumps(payload), _now_iso()),
            )
            self._conn.commit()

    def get_result(self, opt_id: str) -> dict | None:
        """Return the persisted result payload for an optimization, or None when absent."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM optimization_results WHERE optimization_id = ?", (opt_id,),
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def _row_to_out(self, row: sqlite3.Row) -> OptimizationOut:
        overfit = row["overfit"]
        return OptimizationOut(
            id=row["id"],
            session_id=row["session_id"],
            spec=json.loads(row["spec"]),
            status=row["status"],
            total_trials=row["total_trials"],
            completed_trials=row["completed_trials"],
            failed_trials=row["failed_trials"],
            best_run_id=row["best_run_id"],
            trial_summaries=json.loads(row["trial_summaries"] or "[]"),
            overfit=json.loads(overfit) if overfit else None,
            error_message=row["error_message"],
            # Carry the WFO payload onto the shaped view so the detail endpoint exposes the per-window
            # IS/OOS surface (not write-only via the side table). None for plain optimizations.
            wfo=self.get_result(row["id"]),
            research_provenance=(
                json.loads(row["research_provenance"])
                if row["research_provenance"] else None
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
