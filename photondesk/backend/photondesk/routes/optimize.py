"""Optimizer API endpoints (§4.a/§4.b).

Thin routes over ``OptimizationService`` + ``OptimizationStore``, mirroring ``routes/sweeps.py``:
create + dispatch a background optimization, list/detail, and cancel. WS progress is served by
``ws.ws_optimize_progress`` (``/ws/optimize/{id}``).
"""

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from photondesk.models import (
    OptimizeCreate, OptimizeSpec, OptimizationOut, WalkForwardOptimizeRequest,
)

router = APIRouter(prefix="/api/sessions", tags=["optimize"])
logger = logging.getLogger(__name__)

_TERMINAL_OPT_STATUSES = ("completed", "failed", "cancelled", "interrupted")


def _get_session_store():
    from photondesk.main import _session_store
    if _session_store is None:
        raise RuntimeError("Session store not initialized")
    return _session_store


def _get_optimization_service():
    from photondesk.main import _optimization_service
    if _optimization_service is None:
        raise RuntimeError("Optimization service not initialized")
    return _optimization_service


def _get_optimization_store():
    from photondesk.main import _optimization_store
    if _optimization_store is None:
        raise RuntimeError("Optimization store not initialized")
    return _optimization_store


def _get_walk_forward_service():
    from photondesk.main import _walk_forward_service
    if _walk_forward_service is None:
        raise RuntimeError("Walk-forward service not initialized")
    return _walk_forward_service


def _get_task_supervisor():
    from photondesk.main import _task_supervisor
    if _task_supervisor is None:
        raise RuntimeError("Task supervisor not initialized")
    return _task_supervisor


def _param_space_from_params(params) -> dict:
    """Expand WFO request params (literal values OR a range) into the core ``{path: [values]}`` space,
    reusing the shared sweep-range expander so the WFO surface matches the optimizer's semantics."""
    from photondesk.services.optimizer_service import _param_values

    space: dict[str, list] = {}
    for p in params:
        vals = _param_values(p)
        if not vals:
            raise ValueError(f"param {p.path!r} must specify a non-empty 'values' or a 'range'")
        space[p.path] = vals
    return space


async def _execute_walk_forward_optimization(
    opt_id: str,
    portfolio_config: dict,
    body: WalkForwardOptimizeRequest,
    *,
    resume: bool = False,
) -> None:
    """Execute one new or resumed WFO through the shared persisted lifecycle."""
    store = _get_optimization_store()
    svc = _get_walk_forward_service()
    if store.start_running_cas(opt_id) in {"cancelled", "interrupted"}:
        return

    param_space = _param_space_from_params(body.params)

    def _should_cancel() -> bool:
        current = store.get(opt_id)
        return current is not None and current.status in {"cancelled", "interrupted"}

    def _on_window_complete(_window) -> None:
        store.increment_completed(opt_id)

    try:
        result = await asyncio.to_thread(
            svc.run_walk_forward_optimize_sync,
            portfolio_config,
            param_space,
            objective=body.objective,
            direction=body.direction,
            method=body.method,
            n_windows=body.n_windows,
            anchored=body.anchored,
            in_sample_bars=body.in_sample_bars,
            oos_bars=body.oos_bars,
            step_bars=body.step_bars,
            warmup_bars=body.warmup_bars,
            n_iter=body.n_iter,
            seed=body.seed,
            capture_candidate_oos=body.capture_candidate_oos,
            error_policy=body.error_policy,
            should_cancel=_should_cancel,
            on_window_complete=_on_window_complete,
            wfo_id=opt_id,
            resume=resume,
        )
        current = store.get(opt_id)
        if (
            current is None
            or current.status in {"cancelled", "interrupted"}
            or bool(result.get("cancelled", False))
        ):
            if current is None or current.status == "cancelled":
                store.set_terminal_status_cas(opt_id, "cancelled")
            return
        from photontest.research.provenance import build_research_provenance
        provenance = build_research_provenance(
            kind="walk_forward_optimization",
            source={"portfolio_config": portfolio_config},
            controls={
                "method": body.method, "seed": body.seed,
                "objective": body.objective, "direction": body.direction,
                "search_space": param_space,
                "constraints": {"n_iter": body.n_iter, "error_policy": body.error_policy},
                "windows": {
                    "n_windows": body.n_windows, "anchored": body.anchored,
                    "warmup_bars": body.warmup_bars,
                    "in_sample_bars": body.in_sample_bars, "oos_bars": body.oos_bars,
                    "step_bars": body.step_bars,
                },
                "cost_model_identity": portfolio_config.get("engine_options", {}),
            },
            candidates=result.get("param_history"),
            selected=result.get("param_history"),
            result=result,
        )
        store.set_result(opt_id, result)
        store.set_research_provenance(opt_id, provenance)
        current = store.get(opt_id)
        completed = int(getattr(current, "completed_trials", 0) or 0)
        for _ in range(max(0, len(result.get("windows", [])) - completed)):
            store.increment_completed(opt_id)
        store.set_terminal_status_cas(opt_id, "completed")
    except Exception as exc:
        logger.exception("walk-forward optimization %s failed", opt_id)
        store.set_terminal_status_cas(opt_id, "failed", str(exc))


@router.post("/{session_id}/optimizations", response_model=OptimizationOut, status_code=201)
async def create_optimization(session_id: str, body: OptimizeCreate):
    """Create and start a parameter optimization (background task drives the research core)."""
    session = _get_session_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if not session.portfolio_config:
        raise HTTPException(status_code=400, detail="Session has no portfolio config")

    supervisor = _get_task_supervisor()
    supervisor.ensure_accepting()
    service = _get_optimization_service()
    try:
        opt = service.create(session_id, session.portfolio_config, body.spec)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Dispatch execution as a background task (mirrors create_sweep).
    supervisor.create_task(
        service.execute(opt.id, session_id, session.portfolio_config, body.spec),
        name=f"optimization:{opt.id}",
        request_cancel=lambda: _get_optimization_store().update_status(
            opt.id, "interrupted"
        ),
    )

    return opt


@router.post(
    "/{session_id}/optimizations/walk-forward",
    response_model=OptimizationOut,
    status_code=201,
)
async def create_walk_forward_optimization(session_id: str, body: WalkForwardOptimizeRequest):
    """Run a TRUE re-optimizing walk-forward (§4.b): re-optimize the in-sample window, freeze the
    winner, apply OOS — per window — via the research core. Persists the result as an
    ``optimizations`` row (``spec.method='wfo'``) whose full payload (per-window winners + paired
    IS/OOS metrics + WFE + stitched-OOS curve) lands in ``optimization_results``, and returns it."""
    session = _get_session_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if not session.portfolio_config:
        raise HTTPException(status_code=400, detail="Session has no portfolio config")

    supervisor = _get_task_supervisor()
    supervisor.ensure_accepting()
    store = _get_optimization_store()
    try:
        param_space = _param_space_from_params(body.params)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Persist first and return immediately. A genuine WFO can take minutes; holding the HTTP request
    # open made the frontend look frozen and bypassed the existing task/cancellation lifecycle.
    spec = {
        **body.model_dump(),
        "method": "wfo",
        "search_method": body.method,
    }
    opt = store.create(session_id, spec, total_trials=body.n_windows)
    portfolio_config = dict(session.portfolio_config)

    supervisor.create_task(
        _execute_walk_forward_optimization(opt.id, portfolio_config, body),
        name=f"walk-forward-optimization:{opt.id}",
        request_cancel=lambda: store.update_status(opt.id, "interrupted"),
    )
    return opt


@router.get("/{session_id}/optimizations", response_model=list[OptimizationOut])
def list_optimizations(session_id: str):
    """List all optimizations for a session."""
    return _get_optimization_store().list_for_session(session_id)


@router.post(
    "/{session_id}/optimizations/{opt_id}/resume",
    response_model=OptimizationOut,
    status_code=202,
)
async def resume_optimization(session_id: str, opt_id: str):
    """Explicitly resume an interrupted/failed deterministic optimization."""
    store = _get_optimization_store()
    opt = store.get(opt_id)
    if opt is None or opt.session_id != session_id:
        raise HTTPException(status_code=404, detail="Optimization not found")
    if opt.status not in {"interrupted", "failed"}:
        raise HTTPException(
            status_code=409,
            detail=f"Optimization in {opt.status!r} state cannot be resumed",
        )
    if opt.spec.get("method") == "wfo":
        raw_spec = dict(opt.spec)
        raw_spec["method"] = raw_spec.pop("search_method", None)
        try:
            wfo_spec = WalkForwardOptimizeRequest.model_validate(raw_spec)
        except ValueError as exc:
            raise HTTPException(
                status_code=409, detail=f"Stored walk-forward optimization is not resumable: {exc}"
            )
        if wfo_spec.method not in {"grid", "random"} or wfo_spec.capture_candidate_oos:
            raise HTTPException(
                status_code=409,
                detail=("WFO resume supports only grid or seeded random search without "
                        "candidate-OOS capture"),
            )
        session = _get_session_store().get(session_id)
        if session is None or not session.portfolio_config:
            raise HTTPException(status_code=409, detail="Session portfolio config is unavailable")
        supervisor = _get_task_supervisor()
        supervisor.ensure_accepting()
        store.update_status(opt_id, "pending")
        supervisor.create_task(
            _execute_walk_forward_optimization(
                opt_id, dict(session.portfolio_config), wfo_spec, resume=True
            ),
            name=f"walk-forward-optimization-resume:{opt_id}",
            request_cancel=lambda: store.update_status(opt_id, "interrupted"),
        )
        return store.get(opt_id)
    try:
        spec = OptimizeSpec.model_validate(opt.spec)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=f"Stored optimization is not resumable: {exc}")
    if spec.method not in {"grid", "random"}:
        raise HTTPException(
            status_code=409,
            detail="Resume supports only deterministic grid or seeded random optimization",
        )
    session = _get_session_store().get(session_id)
    if session is None or not session.portfolio_config:
        raise HTTPException(status_code=409, detail="Session portfolio config is unavailable")
    supervisor = _get_task_supervisor()
    supervisor.ensure_accepting()
    store.update_status(opt_id, "pending")
    supervisor.create_task(
        _get_optimization_service().execute(
            opt_id,
            session_id,
            session.portfolio_config,
            spec,
            resume=True,
        ),
        name=f"optimization-resume:{opt_id}",
        request_cancel=lambda: store.update_status(opt_id, "interrupted"),
    )
    return store.get(opt_id)


@router.get("/{session_id}/optimizations/{opt_id}", response_model=OptimizationOut)
def get_optimization_detail(session_id: str, opt_id: str):
    """Get optimization status, trial summaries, best run, and overfit verdict."""
    opt = _get_optimization_store().get(opt_id)
    if opt is None or opt.session_id != session_id:
        raise HTTPException(status_code=404, detail="Optimization not found")
    return opt


@router.delete("/{session_id}/optimizations/{opt_id}", response_model=OptimizationOut)
async def cancel_optimization(session_id: str, opt_id: str):
    """Cancel a pending/running optimization (409 if already terminal, 404 if missing)."""
    store = _get_optimization_store()
    opt = store.get(opt_id)
    if opt is None or opt.session_id != session_id:
        raise HTTPException(status_code=404, detail="Optimization not found")
    if opt.status in _TERMINAL_OPT_STATUSES:
        raise HTTPException(
            status_code=409, detail=f"Optimization already {opt.status}"
        )
    store.update_status(opt_id, "cancelled")
    return store.get(opt_id)
