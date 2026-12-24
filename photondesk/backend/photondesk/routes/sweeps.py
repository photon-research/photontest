"""Sweep API endpoints."""

from fastapi import APIRouter, HTTPException

from photondesk.models import SweepCreate, SweepOut, SweepSummary, SweepDetail, SweepSpec
from photondesk.routes.runs import _build_effective_portfolio_config

router = APIRouter(prefix="/api/sessions", tags=["sweeps"])


def _get_session_store():
    from photondesk.main import _session_store
    if _session_store is None:
        raise RuntimeError("Session store not initialized")
    return _session_store


def _get_sweep_service():
    from photondesk.main import _sweep_service
    if _sweep_service is None:
        raise RuntimeError("Sweep service not initialized")
    return _sweep_service


def _get_sweep_store():
    from photondesk.main import _sweep_store
    if _sweep_store is None:
        raise RuntimeError("Sweep store not initialized")
    return _sweep_store


def _get_task_supervisor():
    from photondesk.main import _task_supervisor
    if _task_supervisor is None:
        raise RuntimeError("Task supervisor not initialized")
    return _task_supervisor


@router.post("/{session_id}/sweeps", response_model=SweepOut, status_code=201)
async def create_sweep(session_id: str, body: SweepCreate):
    """Create and start a parameter sweep."""
    session = _get_session_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if not session.portfolio_config:
        raise HTTPException(status_code=400, detail="Session has no portfolio config")
    portfolio_config = _build_effective_portfolio_config(session)

    supervisor = _get_task_supervisor()
    supervisor.ensure_accepting()
    service = _get_sweep_service()
    try:
        sweep = service.create_sweep(session_id, portfolio_config, body.sweep_spec)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Dispatch execution as a background task
    supervisor.create_task(
        service.execute_sweep(sweep.id, session_id, portfolio_config, body.sweep_spec),
        name=f"sweep:{sweep.id}",
        request_cancel=lambda: service.cancel_sweep(sweep.id),
    )

    return sweep


@router.get("/{session_id}/sweeps", response_model=list[SweepSummary])
def list_sweeps(session_id: str):
    """List all sweeps for a session."""
    return _get_sweep_store().list_for_session(session_id)


@router.get("/{session_id}/sweeps/{sweep_id}", response_model=SweepDetail)
def get_sweep_detail(session_id: str, sweep_id: str):
    """Get sweep status and run results."""
    detail = _get_sweep_service().get_sweep_detail(sweep_id, session_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Sweep not found")
    return detail


@router.delete("/{session_id}/sweeps/{sweep_id}", response_model=SweepOut)
def cancel_sweep(session_id: str, sweep_id: str):
    """Cancel a running sweep."""
    try:
        return _get_sweep_service().cancel_sweep(sweep_id)
    except ValueError as e:
        msg = str(e)
        if "not found" in msg.lower():
            raise HTTPException(status_code=404, detail=msg)
        raise HTTPException(status_code=409, detail=msg)


# Use the same registered router, stores and websocket stream for RTS jobs.
from photondesk.routes.script_sweeps import router as script_sweeps_router
router.include_router(script_sweeps_router)
from photondesk.routes.script_reports import router as script_reports_router
router.include_router(script_reports_router)
