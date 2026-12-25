"""Analysis API endpoints — Monte Carlo and Walk-Forward."""

from __future__ import annotations

import asyncio
import uuid

from fastapi import APIRouter, HTTPException

from photondesk.models import MonteCarloRequest, WalkForwardRequest
from photontest.app_services.services.analytics import account_trades

router = APIRouter(prefix="/api/sessions", tags=["analysis"])

# Matrix-style simulations retain one sample per observation and simulation. This
# cap bounds the largest in-memory fan to a predictable product-level budget.
MAX_MONTE_CARLO_SAMPLE_POINTS = 5_000_000
MAX_MONTE_CARLO_SEED = 2**63 - 1


def _get_run_store():
    from photondesk.main import _run_store
    if _run_store is None:
        raise RuntimeError("Run store not initialized")
    return _run_store


def _get_mc_service():
    from photondesk.main import _monte_carlo_service
    if _monte_carlo_service is None:
        raise RuntimeError("Monte Carlo service not initialized")
    return _monte_carlo_service


def _get_wf_service():
    from photondesk.main import _walk_forward_service
    if _walk_forward_service is None:
        raise RuntimeError("Walk-forward service not initialized")
    return _walk_forward_service


def _get_task_supervisor():
    from photondesk.main import _task_supervisor
    if _task_supervisor is None:
        raise RuntimeError("Task supervisor not initialized")
    return _task_supervisor


def _get_validated_run(session_id: str, run_id: str):
    """Fetch run, verify it belongs to session and is completed."""
    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(404, "Run not found")
    return run


def _require_completed(run):
    if run.status != "completed":
        raise HTTPException(400, "Run must be completed before analysis")


def _portfolio_curve(run) -> list:
    curves = (run.equity_series or {}).get("curves", {})
    return curves.get("Portfolio", curves.get("Combined", []))


def _validate_monte_carlo_request(run, body: MonteCarloRequest) -> int:
    if not 0 <= body.seed <= MAX_MONTE_CARLO_SEED:
        raise HTTPException(400, f"seed must be between 0 and {MAX_MONTE_CARLO_SEED}")

    if body.method != "block_bootstrap" and body.block_size is not None:
        raise HTTPException(400, "block_size is only valid for block_bootstrap")

    observations = (
        len(account_trades(run.trades or []))
        if body.method == "trade_shuffle"
        else max(len(_portfolio_curve(run)) - 1, 0)
    )
    if body.method == "block_bootstrap" and body.block_size is not None:
        if not 1 <= body.block_size <= observations:
            raise HTTPException(400, f"block_size must be between 1 and {observations}")

    n_simulations = body.n_simulations
    sample_points = observations * n_simulations
    if (
        body.method == "trade_shuffle"
        and n_simulations == 1000
        and sample_points > MAX_MONTE_CARLO_SAMPLE_POINTS
    ):
        n_simulations = max(1, MAX_MONTE_CARLO_SAMPLE_POINTS // observations)
        sample_points = observations * n_simulations
    if sample_points > MAX_MONTE_CARLO_SAMPLE_POINTS:
        unit = "trades" if body.method == "trade_shuffle" else "bars"
        most = MAX_MONTE_CARLO_SAMPLE_POINTS // observations
        advice = (
            f"Set N to {most:,} or fewer."
            if most >= 1
            else "This run has too many bars for this method; use Trade Shuffle."
        )
        raise HTTPException(
            400,
            f"Too many simulations for this run: {n_simulations:,} simulations x "
            f"{observations:,} {unit} is over the Monte Carlo resource budget of "
            f"{MAX_MONTE_CARLO_SAMPLE_POINTS:,} points. {advice}",
        )
    return n_simulations


# --- Monte Carlo ---

@router.post("/{session_id}/runs/{run_id}/monte-carlo", status_code=202)
async def start_monte_carlo(session_id: str, run_id: str, body: MonteCarloRequest):
    supervisor = _get_task_supervisor()
    supervisor.ensure_accepting()
    run = _get_validated_run(session_id, run_id)
    _require_completed(run)

    if body.n_simulations < 1 or body.n_simulations > 10_000:
        raise HTTPException(400, "n_simulations must be between 1 and 10000")

    n_simulations = _validate_monte_carlo_request(run, body)

    if body.method == "trade_shuffle":
        if not account_trades(run.trades or []):
            raise HTTPException(400, "Run has no trades for trade shuffle")
    elif body.method == "returns_bootstrap":
        if not run.equity_series or not run.equity_series.get("curves"):
            raise HTTPException(400, "Run has no equity series for returns bootstrap")
    elif body.method == "block_bootstrap":
        if not run.equity_series or not run.equity_series.get("curves"):
            raise HTTPException(400, "Run has no equity series for block bootstrap")
    mc = _get_mc_service()

    # Cache key: block_size participates so different block lengths are distinct jobs.
    config = {"n_simulations": n_simulations, "seed": body.seed, "block_size": body.block_size}
    from photontest.research.provenance import build_research_provenance
    config["research_provenance"] = build_research_provenance(
        kind="monte_carlo",
        source=run.receipt or {"run_id": run_id, "portfolio_config": run.portfolio_config},
        controls={
            "method": body.method, "seed": body.seed,
            "n_simulations": n_simulations, "block_size": body.block_size,
            "cost_model_identity": (run.receipt or {}).get("financial_model"),
        },
    )
    cached = mc.find_cached(run_id, "monte_carlo", body.method, config)
    if cached:
        job = mc.get_job(cached)
        return _format_mc_response(job)

    job_id = uuid.uuid4().hex[:12]
    mc.create_job(job_id, run_id, "monte_carlo", body.method, config)

    initial_capital = 100_000
    if run.portfolio_config and "initial_capital" in run.portfolio_config:
        initial_capital = run.portfolio_config["initial_capital"]

    if body.method == "trade_shuffle":
        supervisor.create_task(
            asyncio.to_thread(
                mc.start_trade_shuffle,
                job_id, account_trades(run.trades), initial_capital,
                n_simulations, run.metrics or {},
                body.seed,
            ), name=f"analysis:{job_id}", request_cancel=lambda: mc.cancel_job(job_id)
        )
    elif body.method == "returns_bootstrap":
        supervisor.create_task(
            asyncio.to_thread(
                mc.start_returns_bootstrap,
                job_id, run.equity_series, initial_capital,
                n_simulations, run.metrics or {},
                seed=body.seed, strategies=(run.portfolio_config or {}).get("strategies"),
            ), name=f"analysis:{job_id}", request_cancel=lambda: mc.cancel_job(job_id)
        )
    elif body.method == "block_bootstrap":
        supervisor.create_task(
            asyncio.to_thread(
                mc.start_block_bootstrap,
                job_id, run.equity_series, initial_capital,
                n_simulations, run.metrics or {},
                body.block_size, body.seed, (run.portfolio_config or {}).get("strategies"),
            ), name=f"analysis:{job_id}", request_cancel=lambda: mc.cancel_job(job_id)
        )
    return {
        "job_id": job_id,
        "status": "running",
        "method": body.method,
        "n_simulations": n_simulations,
    }


@router.get("/{session_id}/runs/{run_id}/monte-carlo/{job_id}")
def get_monte_carlo(session_id: str, run_id: str, job_id: str):
    _get_validated_run(session_id, run_id)
    mc = _get_mc_service()
    job = mc.get_job(job_id)
    if job is None or job.get("run_id") != run_id:
        raise HTTPException(404, "Analysis job not found")
    return _format_mc_response(job)


def _format_mc_response(job: dict) -> dict:
    """Format a raw DB row into the MC result shape."""
    import json
    result_data = json.loads(job["result_data"]) if job.get("result_data") else {}
    config = json.loads(job["config"]) if job.get("config") else {}
    resp = {
        "job_id": job["id"],
        "run_id": job.get("run_id"),
        "status": job["status"],
        "method": job.get("method"),
        "n_simulations": config.get("n_simulations", 0),
        "duration_ms": job.get("duration_ms"),
        "progress": job.get("progress", 0),
        **result_data,
    }
    if job.get("error_message"):
        resp["error_message"] = job["error_message"]
    return resp


# --- Analysis Jobs listing ---

@router.get("/{session_id}/runs/{run_id}/analysis-jobs")
def list_analysis_jobs(session_id: str, run_id: str):
    _get_validated_run(session_id, run_id)
    return _get_mc_service().list_jobs(run_id)


@router.delete("/{session_id}/runs/{run_id}/analysis-jobs/{job_id}")
def cancel_analysis_job(session_id: str, run_id: str, job_id: str):
    _get_validated_run(session_id, run_id)
    service = _get_mc_service()
    job = service.get_job(job_id)
    if job is None or job.get("run_id") != run_id:
        raise HTTPException(404, "Analysis job not found")
    if not service.cancel_job(job_id):
        raise HTTPException(409, f"Cannot cancel analysis job with status '{job.get('status')}'")
    return {"job_id": job_id, "status": "cancelled"}


# --- Walk-Forward ---

@router.post("/{session_id}/runs/{run_id}/walk-forward", status_code=202)
async def start_walk_forward(session_id: str, run_id: str, body: WalkForwardRequest):
    supervisor = _get_task_supervisor()
    supervisor.ensure_accepting()
    run = _get_validated_run(session_id, run_id)
    _require_completed(run)

    if body.in_sample_bars < 20:
        raise HTTPException(400, "in_sample_bars must be at least 20")
    if body.oos_bars < 5:
        raise HTTPException(400, "oos_bars must be at least 5")
    if not run.portfolio_config:
        raise HTTPException(400, "Run has no portfolio_config for walk-forward")

    step_bars = body.step_bars or body.oos_bars

    # Validate windows before creating job
    dates = []
    if run.equity_series and "dates" in run.equity_series:
        dates = run.equity_series["dates"]

    if len(dates) < body.in_sample_bars + body.oos_bars:
        raise HTTPException(400, f"Data too short ({len(dates)} bars) for IS={body.in_sample_bars} + OOS={body.oos_bars}")

    from photondesk.services.walk_forward import compute_windows
    try:
        windows = compute_windows(dates, body.in_sample_bars, body.oos_bars, step_bars)
    except ValueError as e:
        raise HTTPException(400, str(e))

    if not windows:
        raise HTTPException(400, "Not enough data for any walk-forward window")

    wf = _get_wf_service()
    from photontest.research.provenance import build_research_provenance
    config = {
        "in_sample_bars": body.in_sample_bars,
        "oos_bars": body.oos_bars,
        "step_bars": step_bars,
        "window_rules": 2,  # 2: first day and full look-back count (0.11.1); an older saved answer is not reused
        "research_provenance": build_research_provenance(
            kind="rolling_oos_test",
            source=run.receipt or {"run_id": run_id, "portfolio_config": run.portfolio_config},
            controls={
                "method": "fixed_config_rolling_oos", "seed": 0,
                "windows": {
                    "in_sample_bars": body.in_sample_bars,
                    "oos_bars": body.oos_bars, "step_bars": step_bars,
                },
                "cost_model_identity": (run.receipt or {}).get("financial_model"),
            },
        ),
    }

    # Check cache
    cached = wf.find_cached(run_id, config)
    if cached:
        job = wf.get_job(cached)
        return _format_wf_response(job)

    job_id = uuid.uuid4().hex[:12]
    wf.create_job(job_id, run_id, config)

    supervisor.create_task(
        asyncio.to_thread(
            wf.run_walk_forward,
            job_id, run_id, run.portfolio_config,
            run.equity_series, run.metrics or {},
            body.in_sample_bars, body.oos_bars, step_bars,
        ), name=f"walk-forward:{job_id}", request_cancel=lambda: wf.cancel_job(job_id)
    )

    return {"job_id": job_id, "status": "running", "n_windows": len(windows), **config}


@router.get("/{session_id}/runs/{run_id}/walk-forward/{job_id}")
def get_walk_forward(session_id: str, run_id: str, job_id: str):
    _get_validated_run(session_id, run_id)
    wf = _get_wf_service()
    job = wf.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found")
    return _format_wf_response(job)


def _format_wf_response(job: dict) -> dict:
    import json
    result_data = json.loads(job["result_data"]) if job.get("result_data") else {}
    config = json.loads(job["config"]) if job.get("config") else {}
    resp = {
        "job_id": job["id"],
        "run_id": job.get("run_id"),
        "status": job["status"],
        "duration_ms": job.get("duration_ms"),
        "progress": job.get("progress", 0),
        **config,
        **result_data,
    }
    if job.get("error_message"):
        resp["error_message"] = job["error_message"]
    return resp
