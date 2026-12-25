# backend/photondesk/routes/sessions.py
"""Session CRUD API routes."""

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from photondesk.models import SessionCreate, SessionOut, SessionSourceUpdate, SessionSummary, SessionUpdate

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


def _get_store():
    """Get SessionStore from app state. Set by main.py lifespan."""
    from photondesk.main import _session_store
    return _session_store


@router.get("", response_model=list[SessionSummary])
def list_sessions(workspace_id: int | None = None, search: str | None = None, tag: str | None = None):
    return _get_store().list(workspace_id=workspace_id, search=search, tag=tag)


@router.post("", response_model=SessionOut, status_code=201)
def create_session(data: SessionCreate):
    return _get_store().create(data)


class BulkDeleteRequest(BaseModel):
    ids: list[str]


@router.post("/bulk-delete")
def bulk_delete_sessions(data: BulkDeleteRequest):
    deleted = _get_store().bulk_delete(data.ids)
    return {"deleted": deleted}


def _removed_engine_options(session: SessionOut) -> list[dict]:
    """B17: options removed in 0.10 that the run would drop (result-equivalent) or reject."""
    from photontest.app_services.services.engine_options_schema import drop_removed_engine_options
    from photontest.engine.options import REMOVED_OPTIONS

    # Same precedence as the run path: session.engine_options replaces the config's block.
    options = session.engine_options
    if options is None:
        options = (session.portfolio_config or {}).get("engine_options") or {}
    removed = []
    for key, value in options.items():
        if key not in REMOVED_OPTIONS:
            continue
        _, errors = drop_removed_engine_options({key: value})
        removed.append({
            "key": key,
            "value": value,
            "result_equivalent": not errors,
            "message": errors[0] if errors else "",
        })
    return removed


@router.get("/{session_id}", response_model=SessionOut)
def get_session(session_id: str):
    session = _get_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    session.removed_engine_options = _removed_engine_options(session)
    return session


_SOURCE_FIELDS = ("source_text", "source_format", "source_sync_status", "source_diagnostics")


@router.put("/{session_id}", response_model=SessionOut)
def update_session(session_id: str, data: SessionUpdate):
    store = _get_store()
    session = store.update(session_id, data)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    # A guided (config) edit must not leave the stored script behind. The text is
    # kept when it still parses to the new config (an unchanged save, e.g. the
    # flush before a run, keeps comments and layout); otherwise it is rewritten
    # from the config, as the run snapshot would be.
    if (
        data.portfolio_config is not None
        and all(getattr(data, field) is None for field in _SOURCE_FIELDS)
        and session.source_text
        and session.source_sync_status == "synced"
    ):
        from photondesk.services.run_source import snapshot_source
        from photondesk.services.session_store import _synthesized_source_state

        effective = _build_effective_portfolio_config(session)
        if effective and snapshot_source(session, effective)["source_kind"] == "generated":
            text, fmt, status, diagnostics = _synthesized_source_state(effective)
            if text is not None:
                session = store.update(session_id, SessionUpdate(
                    source_text=text,
                    source_format=fmt,
                    source_sync_status=status,
                    source_diagnostics=diagnostics,
                ))
    return session


@router.delete("/{session_id}", status_code=204)
def delete_session(session_id: str):
    if not _get_store().delete(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return Response(status_code=204)


@router.post("/{session_id}/clone", response_model=SessionOut, status_code=201)
def clone_session(session_id: str):
    from pathlib import Path

    from photondesk.services.library_service import copy_rts_file

    session = _get_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.source_format != "rts" or not session.origin_path:
        return _get_store().clone(session_id)
    path = Path(session.origin_path)
    try:
        copy, stamp = copy_rts_file(path, session.source_text or "", session.origin_file)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not write a copy of {path}: {exc.strerror or exc}") from exc
    return _get_store().clone(session_id, str(copy), stamp)


def _parse_and_validate_pts(source_text: str) -> tuple[dict | None, list[dict], bool]:
    """Parse .pts source and validate. Returns (validated_config, diagnostics, has_error)."""
    try:
        from photontest.pts_parser import PtsParseError, parse_pts
        from photontest.config_schema import ConfigNote, has_errors, validate_portfolio_dict
    except ImportError:
        return None, [{"level": "error", "path": "", "message": "photontest not available", "source": "import"}], True
    try:
        parsed, notes = parse_pts(source_text)
    except PtsParseError as exc:
        return None, [{"level": "error", "path": "", "message": str(exc), "source": "pts_parser"}], True
    validated, val_notes = validate_portfolio_dict(parsed, source="pts")
    all_notes = [*notes, *val_notes]
    diagnostics = [
        n.model_dump() if hasattr(n, "model_dump") else (n.__dict__ if isinstance(n, ConfigNote) else n)
        for n in all_notes
    ]
    return validated, diagnostics, has_errors(all_notes)


def _parse_and_validate_json(source_text: str) -> tuple[dict | None, list[dict], bool]:
    """Parse JSON source and validate. Returns (validated_config, diagnostics, has_error)."""
    import json as _json
    try:
        parsed = _json.loads(source_text)
    except _json.JSONDecodeError as exc:
        return None, [{"level": "error", "path": "", "message": str(exc), "source": "json_parser"}], True
    if not isinstance(parsed, dict):
        return None, [{"level": "error", "path": "", "message": "Expected a JSON object", "source": "json_parser"}], True
    try:
        from photontest.config_schema import ConfigNote, has_errors, validate_portfolio_dict
        validated, val_notes = validate_portfolio_dict(parsed, source="json")
        diagnostics = [
            n.model_dump() if hasattr(n, "model_dump") else (n.__dict__ if isinstance(n, ConfigNote) else n)
            for n in val_notes
        ]
        return validated, diagnostics, has_errors(val_notes)
    except ImportError:
        return parsed, [], False


@router.put("/{session_id}/source", response_model=SessionOut)
def update_session_source(session_id: str, data: SessionSourceUpdate):
    session = _get_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if data.source_format == "rts":
        # Authored RTS is kept as written; run_rts reads it when a run starts.
        return _get_store().update(session_id, SessionUpdate(
            source_text=data.source_text,
            source_format="rts",
            source_sync_status="synced",
            source_diagnostics=[],
        ))
    if data.source_format == "pts":
        validated, diagnostics, errored = _parse_and_validate_pts(data.source_text)
    else:
        validated, diagnostics, errored = _parse_and_validate_json(data.source_text)
    if errored or validated is None:
        return _get_store().update(session_id, SessionUpdate(
            source_text=data.source_text,
            source_format=data.source_format,
            source_sync_status="invalid",
            source_diagnostics=diagnostics,
        ))
    return _get_store().update(session_id, SessionUpdate(
        name=validated.get("name"),
        portfolio_config=validated,
        data_source=validated.get("data_source"),
        start_date=validated.get("start_date"),
        end_date=validated.get("end_date"),
        engine_options=validated.get("engine_options"),
        source_text=data.source_text,
        source_format=data.source_format,
        source_sync_status="synced",
        source_diagnostics=diagnostics,
    ))


@router.post("/{session_id}/regenerate-source", response_model=SessionOut)
def regenerate_session_source(session_id: str):
    """Regenerate PTS source text from the session's current portfolio_config."""
    store = _get_store()
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    from photondesk.services.session_store import _synthesized_source_state
    source_text, source_format, sync_status, diagnostics = _synthesized_source_state(
        session.portfolio_config
    )
    return store.update(session_id, SessionUpdate(
        source_text=source_text or "",
        source_format=source_format or "pts",
        source_sync_status=sync_status,
        source_diagnostics=diagnostics,
    ))


def _validate_with_photontest(portfolio_config: dict) -> dict:
    """Call photontest validator if available. Returns {"valid", "errors", "warnings"}."""
    from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
    from photontest.app_services.domain.portfolio_config import PortfolioConfig

    config = PortfolioConfig.from_dict(portfolio_config)
    engine = (config.engine_options or {}).get("engine")
    return validate_portfolio_config(config, engine=engine or "photon")


def _build_effective_portfolio_config(session: SessionOut) -> dict | None:
    if session.portfolio_config is None:
        return None

    portfolio_config = dict(session.portfolio_config)
    if session.data_source is not None:
        portfolio_config["data_source"] = session.data_source
    if session.start_date is not None:
        portfolio_config["start_date"] = session.start_date
    if session.end_date is not None:
        portfolio_config["end_date"] = session.end_date
    if session.engine_options is not None:
        portfolio_config["engine_options"] = session.engine_options
    return portfolio_config


@router.post("/{session_id}/validate")
def validate_session(session_id: str):
    """Validate session portfolio config before running."""
    session = _get_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    if session.source_sync_status == "invalid" and session.source_text is not None:
        return {"valid": False, "errors": [{"message": "Source editor contains invalid DSL/JSON — fix or revert before running"}], "warnings": []}
    pc = _build_effective_portfolio_config(session)
    if not pc or not pc.get("strategies"):
        return {"valid": False, "errors": [{"message": "No strategies defined"}], "warnings": []}

    try:
        result = _validate_with_photontest(pc)
        warnings = result["warnings"]
        from photontest.app_services.adapters.photontest_adapter import (
            drop_known_column_notes,
            peek_data_columns,
        )

        columns = peek_data_columns(pc.get("data_source"))
        if columns is not None:
            warnings = drop_known_column_notes(warnings, columns)
        return {
            "valid": result["valid"],
            "errors": [{"message": e} for e in result["errors"]],
            "warnings": [{"message": w} for w in warnings],
        }
    except ImportError:
        return {"valid": True, "errors": [], "warnings": []}
    except Exception as e:
        return {"valid": False, "errors": [{"message": str(e)}], "warnings": []}


# --- Authored .rts file on disk --------------------------------------------


class SessionFileSave(BaseModel):
    source_text: str
    # The file (sha256) this editor last loaded, saved or reloaded. Another
    # window's save in between is a change on disk for this one.
    base_sha: str | None = None
    # Keep mine: write even though the file changed on disk.
    force: bool = False
    # The text has characters Windows-1252 cannot store: write the file as UTF-8.
    convert_to_utf8: bool = False


class SessionFileText(BaseModel):
    source_text: str


def _authored_file(session_id: str):
    from pathlib import Path

    session = _get_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.source_format != "rts" or not session.origin_path:
        raise HTTPException(status_code=400, detail="This script has no file on disk")
    return session, Path(session.origin_path)


@router.post("/{session_id}/file/save")
def save_session_file(session_id: str, data: SessionFileSave):
    """Write the script back to its .rts file.

    Returns ``{status: "saved", session}``, ``{status: "changed_on_disk",
    disk_text}`` (the file changed since it was read; nothing written) or
    ``{status: "needs_utf8", chars}`` (Windows-1252 cannot store those).
    """
    from photondesk.services import script_history
    from photondesk.services.library_service import RtsFileChanged, RtsNeedsUtf8, save_rts_file

    session, path = _authored_file(session_id)
    text = data.source_text.replace("\r\n", "\n")
    # The file as it is before this save (an outside edit Keep mine overwrites,
    # or the original of a script opened before history) is kept as a version.
    script_history.record_quietly(path, "outside edit")
    try:
        stamp = save_rts_file(path, text, session.origin_file, base_sha=data.base_sha,
                              force=data.force, to_utf8=data.convert_to_utf8)
    except RtsFileChanged as exc:
        return {"status": "changed_on_disk", "disk_text": exc.disk_text}
    except RtsNeedsUtf8 as exc:
        return {"status": "needs_utf8", "chars": exc.chars, "encoding": (session.origin_file or {}).get("encoding")}
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not write {path}: {exc.strerror or exc}") from exc
    script_history.record_quietly(path, "desk")
    return {"status": "saved", "session": _get_store().set_origin_file(session_id, text, stamp)}


@router.get("/{session_id}/file")
def get_session_file(session_id: str, base_sha: str | None = None):
    """Is the .rts file still the one this editor read (``base_sha``)? With its current text.

    A session with no record of the file (opened before v8, or made by an
    agent) counts as unchanged while the file's text equals the session's.
    """
    from photondesk.services.library_service import read_rts_file, rts_file_state

    session, path = _authored_file(session_id)
    if not path.exists():
        return {"state": "missing", "disk_text": None, "sha256": None, "encoding": None, "path": str(path)}
    disk_text, disk = read_rts_file(path)
    if base_sha or (session.origin_file or {}).get("sha256"):
        state = rts_file_state(path, session.origin_file, base_sha)
    else:
        state = "same" if disk_text == (session.source_text or "").replace("\r\n", "\n") else "changed"
    if state == "changed":
        from photondesk.services import script_history

        script_history.record_quietly(path, "outside edit")
    return {
        "state": state,
        "disk_text": disk_text,
        "sha256": disk["sha256"],
        "encoding": disk["encoding"],
        "path": str(path),
    }


@router.post("/{session_id}/file/reload", response_model=SessionOut)
def reload_session_file(session_id: str):
    """Load theirs: replace the script with the file on disk."""
    from photondesk.services.library_service import read_rts_file

    _, path = _authored_file(session_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{path} is no longer on disk")
    text, stamp = read_rts_file(path)
    return _get_store().set_origin_file(session_id, text, stamp)


@router.post("/{session_id}/file/compare")
def compare_session_file(session_id: str, data: SessionFileText):
    """Line diff from the editor text (mine) to the file on disk (theirs)."""
    from photondesk.services.library_service import read_rts_file
    from photondesk.services.run_source import diff_lines

    _, path = _authored_file(session_id)
    disk_text = read_rts_file(path)[0] if path.exists() else ""
    lines, added, removed = diff_lines(data.source_text.replace("\r\n", "\n"), disk_text)
    return {"lines": lines, "added": added, "removed": removed}
