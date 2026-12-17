"""Script sweeps and alone jobs for existing RTS sessions; see rts_variants API."""
import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter()


class ScriptJob(BaseModel):
    model_config = ConfigDict(extra='forbid')
    workers: int = Field(default=1, ge=1, le=4, strict=True)
    data: str | dict | None = None
    engine_options: dict | None = None
    origin: Literal['gui', 'agent'] = 'gui'


class ScriptSweepCreate(ScriptJob):
    numbers: list[str] | None = None
    mode: Literal['list', 'pct', 'random'] = 'list'
    values: dict[str, list[float]] | list[float] | None = None
    pct: float = Field(default=10, ge=0, allow_inf_nan=False)
    n: int = Field(default=5, ge=1, le=10000, strict=True)
    seed: int = 0


class AloneCreate(ScriptJob):
    portfolio_run_id: str | None = None


def _session(session_id):
    from photondesk.routes.sweeps import _get_session_store
    session = _get_session_store().get(session_id)
    if session is None:
        raise HTTPException(404, 'Session not found')
    if session.source_format != 'rts' or not session.source_text:
        raise HTTPException(400, 'An RTS session with source_text is required')
    from photondesk.config import DATA_DIR
    return session, session.origin_path or str(DATA_DIR / 'session.rts')


def _service():
    from photondesk.routes.sweeps import _get_sweep_store
    from photondesk.routes.runs import _get_run_store, _get_run_manager
    from photondesk.services.script_sweeps import ScriptSweepService
    return ScriptSweepService(_get_sweep_store(), _get_run_store(), _get_run_manager())


@router.get('/{session_id}/script-numbers')
def numbers(session_id: str):
    from photontest.rts_variants import list_numbers
    session, path = _session(session_id)
    try:
        return {'numbers': list_numbers(path, source_text=session.source_text)}
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


async def _start(session_id, body, kind):
    from photontest.rts_variants import prepare_sweep, prepare_alone
    from photondesk.routes.sweeps import _get_task_supervisor, _get_sweep_service
    from photondesk.routes.runs import _get_run_store
    session, path = _session(session_id)
    supervisor = _get_task_supervisor()
    supervisor.ensure_accepting()
    options = body.model_dump(exclude={'origin', 'portfolio_run_id'})
    try:
        prepare = prepare_sweep if kind == 'script' else prepare_alone
        plan = prepare(path, source_text=session.source_text, **options)
        if kind == 'alone' and body.portfolio_run_id:
            store = _get_run_store()
            full = store.get(body.portfolio_run_id)
            if full is None or full.session_id != session_id:
                raise HTTPException(404, 'Portfolio run not found in this session')
            saved_source = store.get_source(full.id)
            import json
            stored = store._conn.execute('SELECT result_data FROM runs WHERE id = ?', (full.id,)).fetchone()
            payload = json.loads(stored['result_data'] or '{}')
            saved_rts = payload.get('rts') or {}
            source_hash = saved_rts.get('resolved_source_sha256')
            saved_engine_options = saved_rts.get('engine_options') or {}
            engine_options_match = saved_engine_options == (body.engine_options or {})
            # Legacy Include runs have no historical file identity: rerun them.
            same_source = (source_hash == plan['resolved_source_sha256'] if source_hash else
                           len(plan['files']) == 1 and saved_source['source_text'] == session.source_text)
            refused = payload.get('refused_entries')
            if refused is None:
                refused = saved_rts.get('refused_entries')
            if (full.status == 'completed' and same_source and engine_options_match
                    and refused is not None and saved_rts.get('data_used')):
                from photontest.rts_variants import reusable_data_used
                used = await asyncio.to_thread(reusable_data_used, path,
                    source_text=plan['jobs'][0]['execution_text'], data=body.data,
                    engine_options=body.engine_options)
                if used is not None and used == saved_rts['data_used']:
                    # Saved Desk trades can use bar indices; Alone compares entry dates.
                    from numbers import Real
                    calendar = (full.equity_series or {}).get('bar_dates') or (full.equity_series or {}).get('dates') or []
                    trades = []
                    for raw in full.trades or []:
                        trade = dict(raw)
                        for key in ('entry_date', 'exit_date'):
                            value = trade.get(key)
                            if isinstance(value, Real) and int(value) == value and 0 <= int(value) < len(calendar):
                                trade[key] = calendar[int(value)]
                        trades.append(trade)
                    plan['portfolio'] = {'status': 'completed', 'trades': trades}
                    plan['refused_entries'] = refused
                    plan['jobs'] = [job for job in plan['jobs'] if job['unit']['kind'] != 'portfolio']
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    service = _service()
    sweep = service.create(session_id, plan, body.model_dump())
    supervisor.create_task(service.execute(sweep.id, session_id, plan, body.origin),
        name=f'script-sweep:{sweep.id}', request_cancel=lambda: _get_sweep_service().cancel_sweep(sweep.id))
    return sweep


@router.post('/{session_id}/script-sweeps', status_code=201)
async def sweep(session_id: str, body: ScriptSweepCreate):
    return await _start(session_id, body, 'script')


@router.post('/{session_id}/alone-runs', status_code=201)
async def alone(session_id: str, body: AloneCreate):
    return await _start(session_id, body, 'alone')


@router.get('/{session_id}/script-sweeps/{sweep_id}')
async def detail(session_id: str, sweep_id: str):
    # Script-job writes belong to this event loop; read the same connection here.
    result = _service().detail(session_id, sweep_id)
    if result is None:
        raise HTTPException(404, 'Script sweep not found')
    return result
