"""SQLite-backed trade annotation persistence."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from photondesk.models import TradeAnnotationOut, TradeAnnotationUpdate


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AnnotationStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def list_for_run(self, run_id: str) -> list[TradeAnnotationOut]:
        rows = self._conn.execute(
            "SELECT * FROM trade_annotations WHERE run_id = ? ORDER BY trade_index ASC",
            (run_id,),
        ).fetchall()
        return [self._row_to_out(row) for row in rows]

    def get(self, run_id: str, trade_index: int) -> TradeAnnotationOut | None:
        row = self._conn.execute(
            "SELECT * FROM trade_annotations WHERE run_id = ? AND trade_index = ?",
            (run_id, trade_index),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_out(row)

    def upsert(
        self, run_id: str, trade_index: int, data: TradeAnnotationUpdate
    ) -> TradeAnnotationOut:
        now = _now_iso()
        existing = self.get(run_id, trade_index)
        if existing:
            self._conn.execute(
                """UPDATE trade_annotations
                   SET content = ?, tags = ?, updated_at = ?
                   WHERE run_id = ? AND trade_index = ?""",
                (data.content, json.dumps(data.tags), now, run_id, trade_index),
            )
            self._conn.commit()
            return self.get(run_id, trade_index)  # type: ignore[return-value]
        else:
            ann_id = uuid.uuid4().hex[:12]
            self._conn.execute(
                """INSERT INTO trade_annotations
                   (id, run_id, trade_index, content, tags, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (ann_id, run_id, trade_index, data.content, json.dumps(data.tags), now, now),
            )
            self._conn.commit()
            return self.get(run_id, trade_index)  # type: ignore[return-value]

    def delete(self, run_id: str, trade_index: int) -> bool:
        cursor = self._conn.execute(
            "DELETE FROM trade_annotations WHERE run_id = ? AND trade_index = ?",
            (run_id, trade_index),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def _row_to_out(self, row: sqlite3.Row) -> TradeAnnotationOut:
        tags = json.loads(row["tags"]) if row["tags"] else []
        return TradeAnnotationOut(
            id=row["id"],
            run_id=row["run_id"],
            trade_index=row["trade_index"],
            content=row["content"],
            tags=tags,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
