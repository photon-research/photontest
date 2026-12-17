"""Journal entry API routes."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from photondesk.models import JournalEntryCreate, JournalEntryOut, JournalEntryUpdate

router = APIRouter(prefix="/api/sessions", tags=["journal"])

VALID_ENTRY_TYPES = {"note", "hypothesis", "observation", "conclusion"}


def _get_journal_store():
    from photondesk.main import _journal_store
    if _journal_store is None:
        raise RuntimeError("Journal store not initialized")
    return _journal_store


def _get_session_store():
    from photondesk.main import _session_store
    if _session_store is None:
        raise RuntimeError("Session store not initialized")
    return _session_store


def _validate_session(session_id: str):
    session = _get_session_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


class JournalCreateRequest(BaseModel):
    """Route-level model with entry_type validation."""
    run_id: str | None = None
    title: str
    content: str
    entry_type: Literal["note", "hypothesis", "observation", "conclusion"] = "note"


@router.get("/{session_id}/journal", response_model=list[JournalEntryOut])
def list_journal_entries(session_id: str, run_id: str | None = None):
    _validate_session(session_id)
    return _get_journal_store().list(session_id, run_id=run_id)


@router.post("/{session_id}/journal", response_model=JournalEntryOut, status_code=201)
def create_journal_entry(session_id: str, data: JournalCreateRequest):
    _validate_session(session_id)
    create_data = JournalEntryCreate(
        run_id=data.run_id,
        title=data.title,
        content=data.content,
        entry_type=data.entry_type,
    )
    return _get_journal_store().create(session_id, create_data)


@router.put("/{session_id}/journal/{entry_id}", response_model=JournalEntryOut)
def update_journal_entry(session_id: str, entry_id: str, data: JournalEntryUpdate):
    _validate_session(session_id)
    # Verify entry belongs to this session
    existing = _get_journal_store().get(entry_id)
    if existing is None or existing.session_id != session_id:
        raise HTTPException(status_code=404, detail="Journal entry not found")
    updated = _get_journal_store().update(entry_id, data)
    if updated is None:
        raise HTTPException(status_code=404, detail="Journal entry not found")
    return updated


@router.delete("/{session_id}/journal/{entry_id}", status_code=204)
def delete_journal_entry(session_id: str, entry_id: str):
    _validate_session(session_id)
    existing = _get_journal_store().get(entry_id)
    if existing is None or existing.session_id != session_id:
        raise HTTPException(status_code=404, detail="Journal entry not found")
    if not _get_journal_store().delete(entry_id):
        raise HTTPException(status_code=404, detail="Journal entry not found")
    return Response(status_code=204)
