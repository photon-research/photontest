"""SQLite-backed journal entry persistence."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone

from photondesk.models import JournalEntryCreate, JournalEntryOut, JournalEntryUpdate


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JournalStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def list(
        self, session_id: str, run_id: str | None = None
    ) -> list[JournalEntryOut]:
        if run_id:
            rows = self._conn.execute(
                """SELECT * FROM journal_entries
                   WHERE session_id = ? AND (run_id = ? OR run_id IS NULL)
                   ORDER BY created_at DESC""",
                (session_id, run_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """SELECT * FROM journal_entries
                   WHERE session_id = ?
                   ORDER BY created_at DESC""",
                (session_id,),
            ).fetchall()
        return [self._row_to_out(row) for row in rows]

    def get(self, entry_id: str) -> JournalEntryOut | None:
        row = self._conn.execute(
            "SELECT * FROM journal_entries WHERE id = ?", (entry_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_out(row)

    def create(
        self, session_id: str, data: JournalEntryCreate
    ) -> JournalEntryOut:
        entry_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        self._conn.execute(
            """INSERT INTO journal_entries
               (id, session_id, run_id, title, content, entry_type, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry_id,
                session_id,
                data.run_id,
                data.title,
                data.content,
                data.entry_type,
                now,
                now,
            ),
        )
        self._conn.commit()
        return self.get(entry_id)  # type: ignore[return-value]

    def update(
        self, entry_id: str, data: JournalEntryUpdate
    ) -> JournalEntryOut | None:
        existing = self.get(entry_id)
        if existing is None:
            return None
        updates = []
        params = []
        for field in ("title", "content", "entry_type"):
            val = getattr(data, field)
            if val is not None:
                updates.append(f"{field} = ?")
                params.append(val)
        if not updates:
            return existing
        updates.append("updated_at = ?")
        params.append(_now_iso())
        params.append(entry_id)
        self._conn.execute(
            f"UPDATE journal_entries SET {', '.join(updates)} WHERE id = ?",
            params,
        )
        self._conn.commit()
        return self.get(entry_id)

    def delete(self, entry_id: str) -> bool:
        cursor = self._conn.execute(
            "DELETE FROM journal_entries WHERE id = ?", (entry_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def _row_to_out(self, row: sqlite3.Row) -> JournalEntryOut:
        return JournalEntryOut(
            id=row["id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            title=row["title"],
            content=row["content"],
            entry_type=row["entry_type"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
