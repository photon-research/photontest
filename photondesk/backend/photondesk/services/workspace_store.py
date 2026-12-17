"""SQLite-backed workspace layout persistence."""

import json
import sqlite3
from datetime import datetime, timezone


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_DEFAULTS = [
    {"workspace_id": i, "name": f"Workspace {i + 1}", "layout_json": None}
    for i in range(4)
]


class WorkspaceStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def get_all(self) -> list[dict]:
        """Return all 4 workspace rows, filling in defaults for missing rows."""
        rows = self._conn.execute(
            "SELECT workspace_id, name, layout_json, updated_at "
            "FROM workspace_layouts ORDER BY workspace_id"
        ).fetchall()
        by_id = {row["workspace_id"]: row for row in rows}
        result = []
        for i in range(4):
            if i in by_id:
                row = by_id[i]
                result.append({
                    "workspace_id": i,
                    "name": row["name"],
                    "layout_json": json.loads(row["layout_json"]) if row["layout_json"] else None,
                    "updated_at": row["updated_at"],
                })
            else:
                result.append({
                    "workspace_id": i,
                    "name": f"Workspace {i + 1}",
                    "layout_json": None,
                    "updated_at": None,
                })
        return result

    def save(self, workspace_id: int, name: str, layout_json: dict | None) -> None:
        """Upsert a workspace row."""
        if workspace_id not in range(4):
            raise ValueError(f"workspace_id must be 0-3, got {workspace_id}")
        now = _now_iso()
        self._conn.execute(
            """INSERT INTO workspace_layouts (workspace_id, name, layout_json, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(workspace_id) DO UPDATE SET
                   name = excluded.name,
                   layout_json = excluded.layout_json,
                   updated_at = excluded.updated_at""",
            (
                workspace_id,
                name,
                json.dumps(layout_json) if layout_json is not None else None,
                now,
            ),
        )
        self._conn.commit()
