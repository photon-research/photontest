"""Script history of an RTS session's file: versions, compare, restore, tags and notes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from photondesk.services import script_history

router = APIRouter(prefix="/api/script-history", tags=["script-history"])


class RestoreRequest(BaseModel):
    commit: str


class VersionMeta(BaseModel):
    tags: list[str] = []
    note: str = ""


def _stores():
    from photondesk.main import _run_store, _session_store

    if _run_store is None or _session_store is None:
        raise RuntimeError("Stores not initialized")
    return _run_store, _session_store


def _script(session_id: str):
    session = _stores()[1].get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.source_format != "rts" or not session.origin_path:
        raise HTTPException(status_code=400, detail="Only a script opened from an .rts file has a history")
    return session, Path(session.origin_path)


def _versions(path: Path) -> list[dict]:
    try:
        return script_history.versions(path)
    except script_history.HistoryError as exc:
        raise HTTPException(status_code=503, detail=f"Script history is unavailable: {exc}") from exc


def _one(rows: list[dict], commit: str) -> dict:
    row = next((r for r in rows if r["commit"] == commit), None)
    if row is None:
        raise HTTPException(status_code=404, detail=f"{commit[:8]} is not a version of this script")
    return row


def _public(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "blob"}


@router.get("/{session_id}")
def list_versions(session_id: str):
    """Every version, newest first, each with its latest Test and latest unsaved-edit Test."""
    _, path = _script(session_id)
    # Looking is also a re-check: an outside edit since the last version becomes one.
    script_history.record_quietly(path, "outside edit")
    rows = _versions(path)
    commits = [r["commit"] for r in rows]
    run_store = _stores()[0]
    exact = run_store.latest_script_runs(commits, edited=False)
    edited = run_store.latest_script_runs(commits, edited=True)
    return {
        "path": str(path),
        "versions": [
            {**_public(r), "run": exact.get(r["commit"]), "edited_run": edited.get(r["commit"])}
            for r in rows
        ],
    }


@router.get("/{session_id}/versions/{commit}")
def get_version(session_id: str, commit: str):
    _, path = _script(session_id)
    row = _one(_versions(path), commit)
    return {**_public(row), "text": script_history.version_text(path, commit)}


def _run_cards(run_id: str | None) -> dict | None:
    if run_id is None:
        return None
    run = _stores()[0].get(run_id)
    if run is None:
        return None
    rts = run.rts or {}
    return {"id": run.id, "session_id": run.session_id, "run_number": run.run_number,
            "metrics": run.metrics, "metric_states": rts.get("metric_states"),
            "funding": rts.get("funding"), "finished_at": run.finished_at}


@router.get("/{session_id}/compare")
def compare_versions(session_id: str, a: str, b: str):
    """Version a → b: line diff, changed script numbers and both versions' latest Tests."""
    from photondesk.services.run_source import diff_lines

    _, path = _script(session_id)
    rows = _versions(path)
    row_a, row_b = _one(rows, a), _one(rows, b)
    text_a, text_b = script_history.version_text(path, a), script_history.version_text(path, b)
    lines, added, removed = diff_lines(text_a, text_b)
    try:
        numbers, numbers_error = script_history.changed_numbers(path, text_a, text_b)["changed"], None
    except Exception as exc:  # noqa: BLE001 - a version that does not parse still diffs by line
        numbers, numbers_error = None, f"Numbers could not be read: {exc}"
    runs = _stores()[0].latest_script_runs([a, b], edited=False)
    return {
        "a": _public(row_a), "b": _public(row_b),
        "lines": lines, "added": added, "removed": removed,
        "numbers": numbers, "numbers_error": numbers_error,
        "run_a": _run_cards((runs.get(a) or {}).get("id")),
        "run_b": _run_cards((runs.get(b) or {}).get("id")),
    }


@router.post("/{session_id}/restore")
def restore_version(session_id: str, data: RestoreRequest):
    """Write an old version's text to the file as a new version (history is never rewritten)."""
    from photondesk.services.library_service import RtsNeedsUtf8, save_rts_file

    session, path = _script(session_id)
    row = _one(_versions(path), data.commit)
    text = script_history.version_text(path, data.commit)
    # Whatever is on disk now is kept as a version before it is replaced.
    script_history.record_quietly(path, "outside edit")
    try:
        save_rts_file(path, text, session.origin_file, force=True)
    except RtsNeedsUtf8:
        save_rts_file(path, text, session.origin_file, force=True, to_utf8=True)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not write {path}: {exc.strerror or exc}") from exc
    try:
        commit = script_history.record_file(path, "desk", roots=script_history._desk_roots(),
                                            detail=f"Restored version {row['number']}")
    except script_history.HistoryError as exc:
        raise HTTPException(status_code=503, detail=f"The file was restored but not recorded: {exc}") from exc
    restored = _one(_versions(path), commit)
    return _public(restored)


@router.put("/{session_id}/versions/{commit}/meta")
def set_version_meta(session_id: str, commit: str, data: VersionMeta):
    """Tags and a note on one version."""
    _, path = _script(session_id)
    _one(_versions(path), commit)
    script_history.set_meta(path, commit, tags=data.tags, note=data.note)
    return _public(_one(_versions(path), commit))
