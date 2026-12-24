"""RealTest migration helper and artifact read endpoints."""

import json
import os
from pathlib import Path
import re
import tempfile
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field


router = APIRouter(prefix="/api/realtest", tags=["realtest"])


def _artifact_roots() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[4]
    roots = [
        repo_root / "docs" / "dev",
        repo_root / "reconciliation_outputs",
        repo_root / "tests" / "fixtures",
        repo_root / "photondesk" / "backend" / "tests" / "fixtures",
    ]
    configured = os.environ.get("PHOTONDESK_ARTIFACT_DIRS", "")
    roots.extend(Path(value) for value in configured.split(os.pathsep) if value)
    return [root.resolve() for root in roots]


def _resolve_artifact_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(__file__).resolve().parents[4] / candidate
    resolved = candidate.resolve()
    if not any(
        resolved == root or root in resolved.parents for root in _artifact_roots()
    ):
        raise HTTPException(
            status_code=403,
            detail="Artifact path is outside configured PhotonDesk artifact roots",
        )
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Artifact file not found")
    return resolved


def _read_json_artifact(path: str, *, kind: str) -> dict:
    artifact_path = _resolve_artifact_path(path)
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid {kind} JSON artifact") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail=f"{kind} artifact must be a JSON object")
    return payload

class RealTestAuditRequest(BaseModel):
    script_text: str = Field(min_length=1)
    source_name: str = "inline.rts"


@router.post("/audit")
def audit_realtest_script(body: RealTestAuditRequest) -> dict:
    """Audit pasted RealTest source without executing or persisting it."""
    from photontest.rt_audit import audit_rts_file

    source_name = Path(body.source_name or "inline.rts").name or "inline.rts"
    with tempfile.TemporaryDirectory(prefix="photondesk-rt-audit-") as tmp:
        script_path = Path(tmp) / source_name
        script_path.write_text(body.script_text, encoding="utf-8")
        audit = audit_rts_file(script_path)
        report = audit.to_dict()
    report["source_path"] = source_name
    report["reconciliation_status"] = {
        "status": "not_run",
        "schema_version": "photontest.reconciliation.r0-r6.v2",
        "reason": "Native/reference RealTest outputs and executable identity are required for R0-R6 comparison.",
        "levels": {f"R{i}": "unavailable" for i in range(7)},
    }
    return report


class RealTestCheckRequest(BaseModel):
    source_text: str
    # The script's .rts file: Include and relative data paths resolve from it.
    path: str | None = None


# Importer notes carry their config path ("_portfolio.settings.EndDate: ...");
# the line and column already say where, so the editor shows the message only.
_NOTE_PATH = re.compile(r"^_portfolio[\w.\[\]]*:\s*")


def _quoted_location(source_text: str, message: str) -> tuple[int, int, int]:
    """Line, column and end column of the formula an exception message quotes, else line 1."""
    for quoted in message.splitlines()[1:]:
        snippet = quoted.strip()
        if len(snippet) < 3 or set(snippet) <= {"^", " "}:
            continue
        for number, line in enumerate(source_text.splitlines(), start=1):
            at = line.find(snippet)
            if at >= 0:
                return number, at + 1, at + 1 + len(snippet)
    return 1, 1, 1


@router.post("/check")
def check_realtest_script(body: RealTestCheckRequest) -> dict:
    """``photontest -check`` on editor text: errors and warnings with line and column."""
    from photontest.rts_check import check_rts
    from photondesk.routes.runs import _get_session_store, script_bindings

    if body.path:
        path = Path(body.path).expanduser()
        if not path.is_absolute() or path.suffix.lower() != ".rts":
            raise HTTPException(status_code=422, detail="path must be an absolute .rts file path")
    else:
        path = Path(tempfile.gettempdir()) / "photondesk-check" / "script.rts"  # never written
    path = path.resolve()
    try:
        session = _get_session_store().find_by_origin_path(body.path) if body.path else None
        files = script_bindings(session, body.source_text) if session else None
        found = [d.to_dict() for d in check_rts(path, source_text=body.source_text, file_bindings=files)
                 if d.severity != "info"]
        found.sort(key=lambda item: item["severity"] != "error")  # warnings never hide an error
    except Exception as exc:  # the checker must never break the editor
        line, col, end_col = _quoted_location(body.source_text, str(exc))
        found = [{
            "file": str(path), "line": line, "col": col, "end_line": line, "end_col": end_col,
            "severity": "error", "code": "check.failed",
            "message": str(exc).splitlines()[0] if str(exc) else type(exc).__name__,
        }]
    for item in found:
        item["message"] = _NOTE_PATH.sub("", item["message"])
        item["in_script"] = item["file"] == str(path)
    return {
        "diagnostics": found,
        "errors": sum(1 for d in found if d["severity"] == "error"),
        "warnings": sum(1 for d in found if d["severity"] == "warning"),
    }


@router.get("/language")
def get_rts_language() -> dict:
    """Sections, items, functions and bar fields for the RTS editor, from the language guide."""
    from photondesk.services.rts_reference import rts_reference

    return rts_reference()


@router.get("/capabilities")
def get_realtest_workflow_capabilities() -> dict:
    from photontest.realtest_workflow_inventory import workflow_inventory

    return workflow_inventory()


@router.get("/reconciliation-artifact")
def get_reconciliation_artifact(path: str = Query(..., min_length=1)) -> dict:
    """Read one already-produced RealTest reconciliation artifact."""
    payload = _read_json_artifact(path, kind="reconciliation")
    from photontest.realtest_artifacts import ArtifactValidationError, validate_reconciliation

    try:
        validate_reconciliation(payload)
    except ArtifactValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return payload


@router.get("/ratchet-artifact")
def get_ratchet_artifact(path: str = Query(..., min_length=1)) -> dict:
    """Read one already-produced reconciliation ratchet receipt."""
    payload = _read_json_artifact(path, kind="ratchet")
    if not str(payload.get("schema", "")).startswith("recon_ratchet_baseline/"):
        raise HTTPException(status_code=422, detail="Unsupported reconciliation ratchet schema")
    for key in ("counts", "economics", "inputs", "window"):
        if key not in payload:
            raise HTTPException(status_code=422, detail=f"Ratchet artifact missing {key}")
    return payload
