# backend/photondesk/services/agent_message_store.py
"""SQLite-backed agent message persistence."""

import sqlite3
import uuid
from datetime import datetime, timezone


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentMessageStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def create(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> dict:
        msg_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        self._conn.execute(
            """INSERT INTO agent_messages
               (id, session_id, role, content, tool_calls, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (msg_id, session_id, role, content, None, now),
        )
        self._conn.commit()
        return {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "created_at": now,
        }

    def list_messages(self, session_id: str, *, limit: int | None = None) -> list[dict]:
        if limit is None:
            rows = self._conn.execute(
                "SELECT * FROM agent_messages WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM ("
                "SELECT * FROM agent_messages WHERE session_id = ? "
                "ORDER BY created_at DESC LIMIT ?"
                ") ORDER BY created_at ASC",
                (session_id, max(0, limit)),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def clear(self, session_id: str) -> None:
        self._conn.execute(
            "DELETE FROM agent_messages WHERE session_id = ?", (session_id,)
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "role": row["role"],
            "content": row["content"],
            "created_at": row["created_at"],
        }
