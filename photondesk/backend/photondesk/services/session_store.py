# backend/photondesk/services/session_store.py
"""SQLite-backed session persistence."""

from __future__ import annotations

import copy
import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from photondesk.models import (
    SessionCreate,
    SessionOut,
    SessionSummary,
    SessionUpdate,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(val) -> str | None:
    return json.dumps(val) if val is not None else None


def _json_loads(val: str | None):
    return json.loads(val) if val is not None else None


def _json_loads_list(val: str | None) -> list[dict]:
    raw = _json_loads(val)
    return raw if isinstance(raw, list) else []


def _normalize_source_fields(
    source_text: str | None,
    source_format: str | None,
    source_sync_status: str | None,
    source_diagnostics: list[dict] | None,
) -> tuple[str | None, str | None, str | None, list[dict]]:
    if source_text is not None and source_format is None:
        source_format = "pts"
    if source_sync_status is None and (source_text is not None or source_format is not None):
        source_sync_status = "synced"
    return source_text, source_format, source_sync_status, list(source_diagnostics or [])


def _lossy_source_diagnostics(config: dict | None) -> list[dict]:
    if not isinstance(config, dict):
        return []
    if not (config.get("groups") or config.get("reporting_groups") or config.get("live_hints")):
        return []
    return [
        {
            "level": "warning",
            "path": "",
            "message": "PTS export is lossy for groups, reporting_groups, and live_hints (not fully represented below).",
            "source": "backfill",
        }
    ]


def _synthesized_source_state(config: dict | None) -> tuple[str | None, str | None, str, list[dict]]:
    if not isinstance(config, dict):
        return None, None, "synced", []
    try:
        from photontest.pts_writer import write_pts
    except Exception as exc:
        return None, "pts", "invalid", [
            {
                "level": "error",
                "path": "",
                "message": f"failed to synthesize PTS source: {exc}",
                "source": "backfill",
            }
        ]
    try:
        source_text = write_pts(config)
    except Exception as exc:
        # The stored portfolio is valid; only its script view is missing. Runs
        # use the stored portfolio as is, so the script must not block them.
        return None, "pts", "synced", [
            {
                "level": "warning",
                "path": "",
                "message": (
                    f"No PTS script for this portfolio ({exc}). Runs use the stored "
                    "portfolio as is, with all its settings; edit it in Guided or JSON."
                ),
                "source": "backfill",
            }
        ]
    diagnostics = _lossy_source_diagnostics(config)
    return source_text, "pts", "synced", diagnostics


class SessionStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()

    def create(self, data: SessionCreate) -> SessionOut:
        with self._lock:
            session_id = uuid.uuid4().hex[:12]
            now = _now_iso()
            portfolio_config = copy.deepcopy(data.portfolio_config)
            engine_options = copy.deepcopy(data.engine_options)
            tags = list(data.tags)
            source_text, source_format, source_sync_status, source_diagnostics = _normalize_source_fields(
                data.source_text,
                data.source_format,
                data.source_sync_status,
                data.source_diagnostics,
            )
            source_diagnostics_json = _json_dumps(source_diagnostics)
            # X1: a session authored from PTS/JSON source text is "source-defined"
            # (preserve the source editor); otherwise it is "config"-defined
            # (guided by default). An explicit override always wins.
            source_origin = data.source_origin or ("source" if data.source_text is not None else "config")
            self._conn.execute(
                """INSERT INTO sessions
                   (id, name, workspace_id, portfolio_config, data_source,
                    start_date, end_date, engine_options, tags, notes,
                    source_text, source_format, source_sync_status, source_diagnostics,
                    source_origin, origin_path, origin_file, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    data.name,
                    data.workspace_id,
                    _json_dumps(portfolio_config),
                    data.data_source,
                    data.start_date,
                    data.end_date,
                    _json_dumps(engine_options),
                    json.dumps(tags),
                    data.notes or "",
                    source_text,
                    source_format,
                    source_sync_status,
                    source_diagnostics_json,
                    source_origin,
                    data.origin_path,
                    _json_dumps(data.origin_file),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return SessionOut(
                id=session_id,
                name=data.name,
                workspace_id=data.workspace_id,
                portfolio_config=portfolio_config,
                data_source=data.data_source,
                start_date=data.start_date,
                end_date=data.end_date,
                engine_options=engine_options,
                tags=tags,
                notes=data.notes or "",
                source_text=source_text,
                source_format=source_format,
                source_sync_status=source_sync_status or "synced",
                source_diagnostics=copy.deepcopy(source_diagnostics),
                source_origin=source_origin,
                origin_path=data.origin_path,
                origin_file=copy.deepcopy(data.origin_file),
                created_at=now,
                updated_at=now,
                run_count=0,
            )

    def get(self, session_id: str) -> SessionOut | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_session_out(row)

    def find_by_origin_path(self, origin_path: str) -> SessionOut | None:
        """The newest RTS session opened from this script file, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE origin_path = ? AND source_format = 'rts' "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (origin_path,),
            ).fetchone()
            return self._row_to_session_out(row) if row else None

    def list(
        self,
        workspace_id: int | None = None,
        search: str | None = None,
        tag: str | None = None,
    ) -> list[SessionSummary]:
        with self._lock:
            query = "SELECT * FROM sessions"
            params: list = []
            conditions = []
            if workspace_id is not None:
                conditions.append("workspace_id = ?")
                params.append(workspace_id)
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            query += " ORDER BY favorite DESC, updated_at DESC"
            rows = self._conn.execute(query, params).fetchall()
            summaries = [self._row_to_summary(row) for row in rows]
            if search:
                pattern = re.compile(r"\b" + re.escape(search) + r"\b", re.IGNORECASE)
                summaries = [s for s in summaries if s.name and pattern.search(s.name)]
            if tag:
                summaries = [s for s in summaries if tag in s.tags]
            return summaries

    def update(self, session_id: str, data: SessionUpdate) -> SessionOut | None:
        with self._lock:
            existing = self.get(session_id)
            if existing is None:
                return None
            updates = []
            params = []
            source_fields = (
                "source_text",
                "source_format",
                "source_sync_status",
                "source_diagnostics",
            )
            source_payload = {
                field: getattr(data, field)
                for field in source_fields
            }
            source_update_requested = any(val is not None for val in source_payload.values())
            normalized_source: tuple[str | None, str | None, str | None, list[dict]] | None = None
            if source_update_requested:
                normalized_source = _normalize_source_fields(
                    source_payload["source_text"] if source_payload["source_text"] is not None else existing.source_text,
                    source_payload["source_format"] if source_payload["source_format"] is not None else existing.source_format,
                    source_payload["source_sync_status"] if source_payload["source_sync_status"] is not None else existing.source_sync_status,
                    source_payload["source_diagnostics"] if source_payload["source_diagnostics"] is not None else existing.source_diagnostics,
                )
            for field in (
                "name", "workspace_id", "portfolio_config",
                "data_source", "start_date", "end_date", "engine_options", "tags", "favorite", "notes",
                "source_text", "source_format", "source_sync_status", "source_diagnostics",
            ):
                val = getattr(data, field)
                if field in source_fields and source_update_requested:
                    mapping = {
                        "source_text": 0,
                        "source_format": 1,
                        "source_sync_status": 2,
                        "source_diagnostics": 3,
                    }
                    val = normalized_source[mapping[field]] if normalized_source is not None else val
                elif field in source_fields:
                    continue
                # A date or setting given as None was taken out: the run must not go on using the stored one.
                taken_out = field in ("data_source", "start_date", "end_date", "engine_options") and field in data.model_fields_set
                if val is not None or taken_out:
                    if field in ("portfolio_config", "engine_options"):
                        val = _json_dumps(val)
                    elif field == "tags":
                        val = json.dumps(val)
                    elif field == "source_diagnostics":
                        val = _json_dumps(val or [])
                    elif field == "favorite":
                        val = 1 if val else 0
                    updates.append(f"{field} = ?")
                    params.append(val)
            if not updates:
                return existing
            updates.append("updated_at = ?")
            params.append(_now_iso())
            params.append(session_id)
            self._conn.execute(
                f"UPDATE sessions SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            self._conn.commit()
            return self.get(session_id)

    def set_origin_file(self, session_id: str, source_text: str, origin_file: dict) -> SessionOut | None:
        """Record the authored file as just saved or reloaded, with its text."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE sessions SET source_text = ?, origin_file = ?, updated_at = ? WHERE id = ?",
                (source_text, _json_dumps(origin_file), _now_iso(), session_id),
            )
            self._conn.commit()
            return self.get(session_id) if cursor.rowcount else None

    def delete(self, session_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM sessions WHERE id = ?", (session_id,)
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def bulk_delete(self, ids: list[str]) -> int:
        with self._lock:
            if not ids:
                return 0
            placeholders = ",".join("?" for _ in ids)
            cursor = self._conn.execute(
                f"DELETE FROM sessions WHERE id IN ({placeholders})", ids
            )
            self._conn.commit()
            return cursor.rowcount

    def clone(self, session_id: str, origin_path: str | None = None, origin_file: dict | None = None) -> SessionOut | None:
        """``origin_path``, ``origin_file``: the copy's own script file. It never gets the original's: saved, it would go over it."""
        with self._lock:
            existing = self.get(session_id)
            if existing is None:
                return None
            clone_name = f"{existing.name} (copy)" if existing.name else "Untitled (copy)"
            return self.create(
                SessionCreate(
                    name=clone_name,
                    workspace_id=existing.workspace_id,
                    portfolio_config=copy.deepcopy(existing.portfolio_config),
                    data_source=existing.data_source,
                    start_date=existing.start_date,
                    end_date=existing.end_date,
                    engine_options=copy.deepcopy(existing.engine_options),
                    tags=list(existing.tags),
                    notes=existing.notes,
                    source_text=existing.source_text,
                    source_format=existing.source_format,
                    source_sync_status=existing.source_sync_status,
                    source_diagnostics=copy.deepcopy(existing.source_diagnostics),
                    source_origin=existing.source_origin,
                    origin_path=origin_path,
                    origin_file=origin_file,
                )
            )

    def _row_to_session_out(self, row: sqlite3.Row) -> SessionOut:
        # runs table doesn't exist yet — handle gracefully
        count = 0
        try:
            count_row = self._conn.execute(
                "SELECT COUNT(*) FROM runs WHERE session_id = ?", (row["id"],)
            ).fetchone()
            if count_row and count_row[0] is not None:
                count = int(count_row[0])
        except sqlite3.OperationalError:
            count = 0
        tags = json.loads(row["tags"]) if row["tags"] else []
        portfolio_config = _json_loads(row["portfolio_config"])
        source_text = row["source_text"]
        source_format = row["source_format"]
        source_sync_status = row["source_sync_status"] or "synced"
        source_diagnostics = _json_loads_list(row["source_diagnostics"])
        if source_text is None and source_format is None and portfolio_config is not None:
            source_text, source_format, source_sync_status, synthesized_diagnostics = _synthesized_source_state(
                portfolio_config
            )
            source_diagnostics = synthesized_diagnostics
        source_text, source_format, source_sync_status, source_diagnostics = _normalize_source_fields(
            source_text,
            source_format,
            source_sync_status,
            source_diagnostics,
        )
        return SessionOut(
            id=row["id"],
            name=row["name"],
            workspace_id=row["workspace_id"],
            portfolio_config=portfolio_config,
            data_source=row["data_source"],
            start_date=row["start_date"],
            end_date=row["end_date"],
            engine_options=_json_loads(row["engine_options"]),
            tags=tags,
            favorite=bool(row["favorite"]) if row["favorite"] else False,
            notes=row["notes"] or "",
            source_text=source_text,
            source_format=source_format,
            source_sync_status=source_sync_status,
            source_diagnostics=source_diagnostics,
            source_origin=(row["source_origin"] if "source_origin" in row.keys() else None) or "config",
            origin_path=row["origin_path"],
            origin_file=_json_loads(row["origin_file"]) if "origin_file" in row.keys() else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            run_count=count,
        )

    def _row_to_summary(self, row: sqlite3.Row) -> SessionSummary:
        count = 0
        last_sharpe = None
        try:
            count_row = self._conn.execute(
                "SELECT COUNT(*) FROM runs WHERE session_id = ?", (row["id"],)
            ).fetchone()
            if count_row and count_row[0] is not None:
                count = int(count_row[0])
            sharpe_row = self._conn.execute(
                """SELECT COALESCE(
                       json_extract(metrics, '$.Sharpe'),
                       json_extract(metrics, '$.sharpe')
                   ) as sharpe
                   FROM runs WHERE session_id = ? ORDER BY run_number DESC LIMIT 1""",
                (row["id"],),
            ).fetchone()
            if sharpe_row and sharpe_row[0] is not None:
                last_sharpe = float(sharpe_row[0])
        except sqlite3.OperationalError:
            pass
        tags = json.loads(row["tags"]) if row["tags"] else []
        return SessionSummary(
            id=row["id"],
            name=row["name"],
            workspace_id=row["workspace_id"],
            run_count=count,
            last_sharpe=last_sharpe,
            tags=tags,
            favorite=bool(row["favorite"]) if row["favorite"] else False,
            notes=row["notes"] or "",
            origin_path=row["origin_path"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
