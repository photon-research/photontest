"""Agents see and steer the open Desk windows (plan 5.2).

The browser reports what is on screen (gui_state); an agent asks the open
windows to show a script line, run or tab (open), or to draw a run's charts and
upload them as a PNG (view_run). Requests reach the windows over the existing
/ws/events channel; every route sits under /api/ behind the launch capability.
Nothing here is persisted except the last PNG per run.
"""
import asyncio
import base64
import binascii
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from photondesk.models import SessionCreate
from photondesk.routes.runs import _get_run_store, _get_session_store
from photondesk.services import run_manager

router = APIRouter(prefix='/api/agent', tags=['agent-gui'])

SELECTION_MAX_BYTES = 2048
PNG_MAX_BYTES = 10 * 1024 * 1024
_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
_TAB = r'^[a-z][a-z_-]{0,31}$'

_gui_state: dict | None = None
_snapshots: dict[str, asyncio.Future] = {}


def _broadcast(event: dict) -> int:
    """Send one event to every open Desk window on /ws/events; return how many listen."""
    with run_manager._pubsub_lock:
        listeners = list(run_manager._run_subscribers.get(run_manager.RUN_ANNOUNCE_CHANNEL, ()))
    for queue, loop in listeners:
        try:
            loop.call_soon_threadsafe(run_manager._enqueue_drop_oldest, queue, event)
        except RuntimeError:
            pass
    return len(listeners)


def _windows() -> int:
    with run_manager._pubsub_lock:
        return len(run_manager._run_subscribers.get(run_manager.RUN_ANNOUNCE_CHANNEL, ()))


class GuiState(BaseModel):
    """What one window shows. Only the selection carries script text, at most 2 KB."""
    model_config = ConfigDict(extra='forbid')
    session_id: str | None = Field(None, max_length=64)
    path: str | None = Field(None, max_length=4096)
    line: int | None = Field(None, ge=1)
    col: int | None = Field(None, ge=1)
    selection: str | None = None
    run_id: str | None = Field(None, max_length=64)
    tab: str | None = Field(None, max_length=32)
    period: str | None = Field(None, max_length=64)

    @field_validator('selection')
    @classmethod
    def small_selection(cls, value):
        if value is not None and len(value.encode('utf-8')) > SELECTION_MAX_BYTES:
            raise ValueError(f'selection is limited to {SELECTION_MAX_BYTES} bytes')
        return value


@router.post('/gui_state')
def report_gui_state(state: GuiState):
    global _gui_state
    _gui_state = {**state.model_dump(), 'updated_at': datetime.now(timezone.utc).isoformat()}
    return {'ok': True}


@router.get('/gui_state')
def read_gui_state():
    return {'state': _gui_state, 'windows': _windows()}


class OpenRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    path: str | None = None
    line: int | None = Field(None, ge=1)
    col: int | None = Field(None, ge=1)
    run_id: str | None = Field(None, max_length=64)
    tab: str | None = Field(None, pattern=_TAB)

    @model_validator(mode='after')
    def needs_target(self):
        if not self.path and not self.run_id:
            raise ValueError('Provide path or run_id')
        if self.path and Path(self.path).suffix.lower() != '.rts':
            raise ValueError('Script path must end in .rts')
        if self.line is None and self.col is not None:
            raise ValueError('col needs line')
        return self


@router.post('/open')
def open_in_desk(body: OpenRequest):
    """Ask the open windows to show a script (at a line), a run, or a run's tab."""
    run = None
    if body.run_id:
        run = _get_run_store().get(body.run_id)
        if run is None:
            raise HTTPException(status_code=404, detail='Run not found')
    sessions = _get_session_store()
    if body.path:
        from photontest.rts_import import _read_rts_text
        path = Path(body.path).expanduser().resolve()
        # One script, one portfolio, as for agent runs (routes/rts_agent.py).
        session = sessions.find_by_origin_path(str(path))
        if session is None:
            try:
                text = _read_rts_text(path)[0]
            except OSError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            session = sessions.create(SessionCreate(
                name=path.stem, source_format='rts', source_text=text, source_origin='source',
                origin_path=str(path), tags=['agent'],
            ))
        if run is not None and run.session_id != session.id:
            raise HTTPException(status_code=400, detail='That run belongs to another script')
    else:
        session = sessions.get(run.session_id)
        if session is None:
            raise HTTPException(status_code=404, detail='Session not found')
    event = {
        'type': 'agent_open', 'session_id': session.id, 'name': session.name,
        'workspace_id': session.workspace_id, 'run_id': body.run_id,
        'line': body.line, 'col': body.col, 'tab': body.tab,
    }
    return {**event, 'windows': _broadcast(event)}


class ViewRunRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    run_id: str = Field(max_length=64)
    timeout_s: float = Field(30, gt=0, le=120)


@router.post('/view_run')
async def view_run(body: ViewRunRequest):
    """An open window draws the run's charts and uploads a PNG; return where it was saved."""
    from photondesk.config import DATA_DIR

    run = _get_run_store().get(body.run_id)
    if run is None:
        raise HTTPException(status_code=404, detail='Run not found')
    if run.status != 'completed':
        raise HTTPException(status_code=409, detail=f'Run is {run.status}; only a completed run has charts')
    request_id = uuid4().hex[:12]
    answer = asyncio.get_running_loop().create_future()
    _snapshots[request_id] = answer
    try:
        event = {'type': 'agent_snapshot_request', 'request_id': request_id,
                 'run_id': run.id, 'session_id': run.session_id}
        if _broadcast(event) == 0:
            raise HTTPException(status_code=409, detail='No Desk window is open: open Desk in a browser and try again')
        try:
            png = await asyncio.wait_for(answer, timeout=body.timeout_s)
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail=f'No Desk window sent the charts within {body.timeout_s:g} s') from exc
    finally:
        _snapshots.pop(request_id, None)
    folder = DATA_DIR / 'agent_snapshots'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'{run.id}.png'  # one file per run: the latest picture
    target.write_bytes(png)
    return {'run_id': run.id, 'session_id': run.session_id, 'png_path': str(target), 'bytes': len(png)}


class SnapshotUpload(BaseModel):
    model_config = ConfigDict(extra='forbid')
    png_base64: str = Field(max_length=PNG_MAX_BYTES * 4 // 3 + 4)


@router.post('/snapshots/{request_id}')
def upload_snapshot(request_id: str, body: SnapshotUpload):
    answer = _snapshots.get(request_id)
    if answer is None or answer.done():
        raise HTTPException(status_code=404, detail='No open snapshot request (already answered or timed out)')
    try:
        png = base64.b64decode(body.png_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail='png_base64 is not base64') from exc
    if not png.startswith(_PNG_SIGNATURE):
        raise HTTPException(status_code=400, detail='Not a PNG image')
    answer.get_loop().call_soon_threadsafe(lambda: answer.done() or answer.set_result(png))
    return {'ok': True}


@router.get('/connect')
def connect_info():
    """What the Connect dialog shows: how to start the local MCP server from this install."""
    from photondesk.routes.library import _get_service

    roots = [r['path'] for r in _get_service().list_roots() if not r['builtin'] and r['accessible']]
    return {'command': [sys.executable, '-m', 'photontest_mcp'], 'data_roots': roots}
