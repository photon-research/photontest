"""SQLite-backed sweep persistence."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from photondesk.models import SweepOut, SweepSummary


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SweepStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def create(
        self, session_id: str, sweep_spec: dict, total_runs: int
    ) -> SweepOut:
        sweep_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        self._conn.execute(
            """INSERT INTO sweeps
               (id, session_id, sweep_spec, status, total_runs,
                completed_runs, failed_runs, best_run_id, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sweep_id, session_id, json.dumps(sweep_spec), "pending",
             total_runs, 0, 0, None, now, now),
        )
        self._conn.commit()
        return SweepOut(
            id=sweep_id,
            session_id=session_id,
            sweep_spec=sweep_spec,
            status="pending",
            total_runs=total_runs,
            completed_runs=0,
            failed_runs=0,
            best_run_id=None,
            created_at=now,
            updated_at=now,
        )

    def get(self, sweep_id: str) -> SweepOut | None:
        row = self._conn.execute(
            "SELECT * FROM sweeps WHERE id = ?", (sweep_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_sweep_out(row)

    def list_for_session(self, session_id: str) -> list[SweepSummary]:
        rows = self._conn.execute(
            # kind without parsing the (possibly large) stored analysis
            "SELECT *, json_extract(sweep_spec, '$.kind') AS kind FROM sweeps WHERE session_id = ? "
            "AND COALESCE(kind, '') NOT IN ('robust', 'signal') ORDER BY created_at DESC",  # a run's reports are no sweeps
            (session_id,),
        ).fetchall()
        return [self._row_to_summary(row) for row in rows]

    def latest_report(self, run_id: str, kind: str) -> SweepOut | None:
        """The last robustness or signal report (``services.script_reports``) of a run."""
        row = self._conn.execute(
            "SELECT * FROM sweeps WHERE json_extract(sweep_spec, '$.kind') = ? AND json_extract(sweep_spec, '$.run_id') = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1", (kind, run_id)).fetchone()
        return self._row_to_sweep_out(row) if row else None

    def save_spec(self, sweep_id: str, spec: dict) -> None:
        self._conn.execute("UPDATE sweeps SET sweep_spec = ?, updated_at = ? WHERE id = ?", (json.dumps(spec), _now_iso(), sweep_id))
        self._conn.commit()

    def recover_interrupted_sweeps(self) -> int:
        """Mark sweeps owned by a previous process as interrupted."""
        now = _now_iso()
        cursor = self._conn.execute(
            "UPDATE sweeps SET status = 'interrupted', updated_at = ? WHERE status = 'running'",
            (now,),
        )
        self._conn.commit()
        return int(cursor.rowcount)

    def update_status(self, sweep_id: str, status: str) -> None:
        now = _now_iso()
        self._conn.execute(
            "UPDATE sweeps SET status = ?, updated_at = ? WHERE id = ?",
            (status, now, sweep_id),
        )
        self._conn.commit()

    def start_running_cas(self, sweep_id: str) -> str:
        """Compare-and-set the ENTRY transition to ``running`` WITHOUT clobbering a ``cancelled`` row.

        A cancel delivered in the ``pending`` window (DELETE route flips ``cancelled`` before the
        background ``execute_sweep`` runs) must survive: this sets ``status='running'`` only when the
        row is not already ``cancelled`` (single conditional UPDATE), then returns the EFFECTIVE status
        — ``'cancelled'`` if the cancel won (caller short-circuits), else ``'running'`` (R1.4)."""
        now = _now_iso()
        self._conn.execute(
            "UPDATE sweeps SET status = 'running', updated_at = ? "
            "WHERE id = ? AND status != 'cancelled'",
            (now, sweep_id),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT status FROM sweeps WHERE id = ?", (sweep_id,),
        ).fetchone()
        return row["status"] if row else "running"

    def increment_completed(self, sweep_id: str) -> None:
        now = _now_iso()
        self._conn.execute(
            "UPDATE sweeps SET completed_runs = completed_runs + 1, updated_at = ? WHERE id = ?",
            (now, sweep_id),
        )
        self._conn.commit()

    def increment_failed(self, sweep_id: str) -> None:
        now = _now_iso()
        self._conn.execute(
            "UPDATE sweeps SET failed_runs = failed_runs + 1, updated_at = ? WHERE id = ?",
            (now, sweep_id),
        )
        self._conn.commit()

    def set_best_run(self, sweep_id: str, run_id: str) -> None:
        now = _now_iso()
        self._conn.execute(
            "UPDATE sweeps SET best_run_id = ?, updated_at = ? WHERE id = ?",
            (run_id, now, sweep_id),
        )
        self._conn.commit()

    def _row_to_sweep_out(self, row: sqlite3.Row) -> SweepOut:
        return SweepOut(
            id=row["id"],
            session_id=row["session_id"],
            sweep_spec=json.loads(row["sweep_spec"]),
            status=row["status"],
            total_runs=row["total_runs"],
            completed_runs=row["completed_runs"],
            failed_runs=row["failed_runs"],
            best_run_id=row["best_run_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_summary(self, row: sqlite3.Row) -> SweepSummary:
        return SweepSummary(
            id=row["id"],
            session_id=row["session_id"],
            status=row["status"],
            total_runs=row["total_runs"],
            completed_runs=row["completed_runs"],
            failed_runs=row["failed_runs"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            kind=row["kind"] if "kind" in row.keys() else None,
        )
