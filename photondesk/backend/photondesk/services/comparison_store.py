"""SQLite-backed named comparisons (a workbench selection and its view)."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from photondesk.models import SavedComparisonOut

MAX_STATE_BYTES = 64 * 1024


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def encode_state(state: dict) -> str:
    """JSON text of a comparison state; it must list its runs and stay small."""
    runs = state.get("runs")
    if not isinstance(runs, list):
        raise ValueError("state.runs must be a list")
    text = json.dumps(state)
    if len(text) > MAX_STATE_BYTES:
        raise ValueError(f"state is larger than {MAX_STATE_BYTES} bytes")
    return text


class ComparisonStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()

    def list(self, session_id: str | None = None) -> list[SavedComparisonOut]:
        sql = "SELECT * FROM saved_comparisons"
        params: tuple = ()
        if session_id is not None:
            sql += " WHERE session_id = ?"
            params = (session_id,)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY updated_at DESC", params).fetchall()
        return [self._row_to_out(row) for row in rows]

    def get(self, comparison_id: str) -> SavedComparisonOut | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM saved_comparisons WHERE id = ?", (comparison_id,)
            ).fetchone()
        return self._row_to_out(row) if row is not None else None

    def create(self, name: str, state: dict, session_id: str | None) -> SavedComparisonOut:
        comparison_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """INSERT INTO saved_comparisons (id, name, session_id, state, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (comparison_id, name.strip(), session_id, encode_state(state), now, now),
            )
            self._conn.commit()
        return self.get(comparison_id)  # type: ignore[return-value]

    def update(
        self, comparison_id: str, *, name: str | None = None, state: dict | None = None
    ) -> SavedComparisonOut | None:
        assignments = ["updated_at = ?"]
        params: list = [_now_iso()]
        if name is not None:
            assignments.append("name = ?")
            params.append(name.strip())
        if state is not None:
            assignments.append("state = ?")
            params.append(encode_state(state))
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE saved_comparisons SET {', '.join(assignments)} WHERE id = ?",
                (*params, comparison_id),
            )
            self._conn.commit()
        return self.get(comparison_id) if cur.rowcount else None

    def delete(self, comparison_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM saved_comparisons WHERE id = ?", (comparison_id,))
            self._conn.commit()
        return cur.rowcount > 0

    @staticmethod
    def _row_to_out(row: sqlite3.Row) -> SavedComparisonOut:
        return SavedComparisonOut(
            id=row["id"],
            name=row["name"],
            session_id=row["session_id"],
            state=json.loads(row["state"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
