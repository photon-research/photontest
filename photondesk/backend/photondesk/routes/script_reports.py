"""The robustness report, the signal report and the days set aside, for script sessions.

REPORTS belong to one saved run (``rts_test``): its own text, data, bindings and engine options, never the text being edited.
``kind`` is ``robust`` or ``signal``; all paths start with /api/sessions/{session_id}/runs/{run_id}/reports/{kind}.
  POST   {} or, for robust, {benchmark, vary: [name], copies, workers}; for signal, {item, bars: [1, 5, 20]}. Starts the report
         and returns the job. The same request again returns the job there is; {"again": true} makes a new one. 409 while a
         report with another request is running. The run may still be running: the report waits for it.
  GET    the run's last job of this kind (404: none yet). Poll it: ``report.answers`` grows while ``status`` is pending or running.
  DELETE cancels it; the answers ready so far stay.
A job: {id, kind, run_id, status: pending | running | completed | failed | cancelled | interrupted, request, message (the time
left, in words), report, differs: [sentences to show above the report: the text was edited since, or it stops at days set aside],
error, created_at}. ``report.answers`` is a list of {id, title, how, table: [heads, rows], notes, look_closer, numbers}: draw
title, how, table, notes and "look closer: ..." as they are. ``report`` also has book, tries, tries_note (how the count works: for a tooltip), holdout_note (robust) or item,
formula, outcome, holdout_note (signal). Robust ids: settings, costs, day (a script that names
EndOfMonth or EndOfWeek), best_trades, timing, resamples, market, money.
DAYS SET ASIDE: GET /api/sessions/{session_id}/holdout -> {start, viewed, opened: [..], note}; PUT {start: "2025-01-02"} sets the
date for good (409 with the reason when it cannot), PUT {start, new_project: true} for a new script under an old name. Open them
once: POST /api/sessions/{session_id}/run {kind: "rts_test", open_holdout: "why", reopen}. Every run has rts.tries.text (the count
and its sentence) and rts.holdout; the run list and GET run have shows_days_set_aside ("already viewed").
"""
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter()
Kind = Literal['robust', 'signal']


class ReportStart(BaseModel):
    model_config = ConfigDict(extra='forbid')
    benchmark: str | None = None
    vary: list[str] | None = None
    copies: int | None = Field(default=None, ge=1, le=1000, strict=True)
    workers: int | None = Field(default=None, ge=1, le=4, strict=True)
    item: str | None = None
    bars: list[int] | None = None
    again: bool = False


class HoldoutSet(BaseModel):
    model_config = ConfigDict(extra='forbid')
    start: str | None = None
    new_project: bool = False


def _service():
    from photondesk.routes.runs import _get_run_store
    from photondesk.routes.sweeps import _get_sweep_store
    from photondesk.services.script_reports import ScriptReportService
    return ScriptReportService(_get_sweep_store(), _get_run_store())


def _run(session_id, run_id):
    from photondesk.routes.runs import _get_run_store, _script_source
    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(404, 'Run not found')
    source = _script_source(session_id, run_id)
    if run.kind != 'rts_test' or not source['origin_path'] or source['source_text'] is None:
        raise HTTPException(400, 'A report needs the Test of a script')
    return run, source


def _job(session_id, run_id, kind, source):
    from photondesk.routes.runs import _get_session_store
    job = _service().latest(run_id, kind)
    if job and _get_session_store().get(session_id).source_text != source['source_text']:
        job['differs'] = ["The script was edited after this run. The report is about the run's own text.", *job['differs']]
    return job


@router.post('/{session_id}/runs/{run_id}/reports/{kind}', status_code=201)
async def start_report(session_id: str, run_id: str, kind: Kind, body: ReportStart | None = None):
    from photondesk.routes.sweeps import _get_sweep_service, _get_task_supervisor
    run, source = _run(session_id, run_id)
    request = (body or ReportStart()).model_dump(exclude_none=True, exclude={'again'})
    foreign = {'robust': {'item', 'bars'}, 'signal': {'benchmark', 'vary', 'copies', 'workers'}}[kind] & set(request)
    if foreign:
        raise HTTPException(400, f'The {kind} report has no {", ".join(sorted(foreign))}')
    last = _job(session_id, run_id, kind, source)
    if last and last['status'] in {'pending', 'running'}:
        if last['request'] == request:
            return last
        raise HTTPException(409, 'A report with other settings is running for this run. Cancel it first.')
    if last and last['status'] == 'completed' and last['request'] == request and not (body and body.again):
        return last
    supervisor = _get_task_supervisor()
    supervisor.ensure_accepting()
    service = _service()
    job_id = service.create(run, kind, request)
    supervisor.create_task(service.execute(job_id, run_id, kind, request, source), name=f'script-report:{job_id}',
                           request_cancel=lambda: _get_sweep_service().cancel_sweep(job_id))
    return _job(session_id, run_id, kind, source)


@router.get('/{session_id}/runs/{run_id}/reports/{kind}')
async def get_report(session_id: str, run_id: str, kind: Kind):
    job = _job(session_id, run_id, kind, _run(session_id, run_id)[1])
    if job is None:
        raise HTTPException(404, 'No report yet')
    return job


@router.delete('/{session_id}/runs/{run_id}/reports/{kind}')
async def cancel_report(session_id: str, run_id: str, kind: Kind):
    from photondesk.routes.sweeps import _get_sweep_service
    job = await get_report(session_id, run_id, kind)
    if job['status'] not in {'pending', 'running'}:
        raise HTTPException(409, f"The report is {job['status']}")
    _get_sweep_service().cancel_sweep(job['id'])
    return await get_report(session_id, run_id, kind)


def session_holdout(session_id, **change):
    """The days a session's script has set aside (``research.holdout``), after setting them when asked to."""
    from photondesk.routes.script_sweeps import _session
    from photontest.realtest_execution import _rts_trial_start
    from photontest.research.holdout import project_holdout
    from photontest.rts_check import script_default_data
    from photontest.rts_variants import _snapshot
    session, path = _session(session_id)
    path, parsed, index, _ = _snapshot(path, session.source_text)
    keys = _rts_trial_start(index, parsed, path, False, data=script_default_data(parsed))['keys']
    found = project_holdout(keys, **change)
    return {key: found[key] for key in ('start', 'viewed', 'opened', 'note')}


@router.get('/{session_id}/holdout')
async def get_holdout(session_id: str):
    try:
        return session_holdout(session_id)
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.put('/{session_id}/holdout')
async def set_holdout(session_id: str, body: HoldoutSet):
    from photontest.research.trial_registry import default_registry_path
    if not body.start and not body.new_project:
        raise HTTPException(400, 'Give the first day to set aside')
    if default_registry_path() is None:
        raise HTTPException(409, 'The local count file is switched off (PHOTONTEST_TRIAL_REGISTRY_PATH=off), so no date can be kept')
    try:
        found = session_holdout(session_id, start=body.start, new_project=body.new_project)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc
    if found['note']:
        raise HTTPException(409, found['note'])
    return found
