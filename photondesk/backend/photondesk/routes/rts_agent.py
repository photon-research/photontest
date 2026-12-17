"""External agents submit through the same managed RTS run path as Desk."""
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, model_validator

from photondesk.models import RunOut, SessionCreate
from photondesk.routes.runs import _get_run_manager, _get_run_store, _get_session_store

router = APIRouter(prefix='/api/rts', tags=['rts'])


class AgentRtsRun(BaseModel):
    path: str | None = None
    source_text: str | None = None
    mode: Literal['test', 'scan', 'optimize'] = 'test'
    data: str | dict | None = None
    engine_options: dict | None = None
    origin: Literal['agent'] = 'agent'
    bindings: dict[str, str] = {}
    output_dir: str | None = None
    include_pnl_attribution: bool | None = None
    include_refused_entries: bool | None = None

    @model_validator(mode='after')
    def needs_source(self):
        if not self.path and self.source_text is None:
            raise ValueError('Provide path or source_text')
        if self.path and Path(self.path).suffix.lower() != '.rts':
            raise ValueError('Script path must end in .rts')
        return self


@router.post('/run', response_model=RunOut, status_code=201)
async def submit_agent_rts(body: AgentRtsRun):
    from photondesk.config import DATA_DIR
    from photondesk.services.script_history import run_fields
    from photontest.rts_import import _read_rts_text

    path = Path(body.path).expanduser().resolve() if body.path else DATA_DIR / 'agent.rts'
    if not body.path:
        # The agent's script can be saved from Desk later (Keep mine): its folder must exist.
        DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        text = body.source_text if body.source_text is not None else _read_rts_text(path)[0]
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # One script, one portfolio: an agent iterating on a file fills the run
    # history of the session already opened from it (the run keeps its own text).
    sessions = _get_session_store()
    session = sessions.find_by_origin_path(str(path)) or sessions.create(SessionCreate(
        name=path.stem if body.path else 'Agent RTS', source_format='rts',
        source_text=text, source_origin='source', origin_path=str(path), tags=['agent'],
    ))
    return await _get_run_manager().submit_run(
        session.id, None,
        source={'source_text': text, 'source_format': 'rts', 'source_kind': 'agent', **run_fields(path, text)},
        rts={'kind': 'rts_' + body.mode, 'origin_path': str(path), 'source_text': text,
             'data': body.data, 'bindings': body.bindings, 'output_dir': body.output_dir,
             **({'engine_options': body.engine_options} if body.engine_options is not None else {}),
             **{
                 name: value for name, value in (
                     ('include_pnl_attribution', body.include_pnl_attribution),
                     ('include_refused_entries', body.include_refused_entries),
                 ) if value is not None
             }},
    )


@router.get('/runs/{run_id}', response_model=RunOut)
def get_agent_rts_run(run_id: str):
    # The shared store is authoritative; existing session/run routes also work.
    run = _get_run_store().get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail='Run not found')
    return run
