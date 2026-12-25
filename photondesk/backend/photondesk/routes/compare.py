"""Comparison workbench endpoints: metric registry, period stats, run labels."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from photontest.result_helpers import strategy_answer
from photondesk.models import RunLabelUpdate, StatsRequest
from photondesk.services.metric_registry import metric_registry
from photondesk.services.run_benchmark import SYMBOL_PATTERN, run_benchmark
from photondesk.services.run_stats import (
    StatsInputError,
    compute_window_metrics,
    exposure_series,
    period_returns,
    resolve_windows,
)
from photondesk.services.strategy_stats import (
    strategies_saved,
    strategy_exposure,
    strategy_openings,
    strategy_window,
)

router = APIRouter(prefix="/api", tags=["compare"])

_DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


def _get_run_store():
    from photondesk.main import _run_store
    if _run_store is None:
        raise RuntimeError("Run store not initialized")
    return _run_store


def _completed_run(store, run_id: str):
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    if run.status != "completed":
        raise HTTPException(status_code=409, detail=f"Run {run_id} is not completed")
    return run


def _config_changes(baseline_config: dict | None, config: dict | None) -> list[dict]:
    from photondesk.routes.run_diff import config_diff

    return [
        {"key": item["key"], "from": item.get("run_a"), "to": item.get("run_b")}
        for item in config_diff(baseline_config, config)
    ]


def _script_changes(baseline: dict, run: dict) -> list[dict]:
    """How many lines of the script differ: what is left to say when no setting does."""
    from photondesk.services.run_source import diff_lines

    if not baseline["source_text"] or not run["source_text"]:
        return []
    _, added, removed = diff_lines(baseline["source_text"], run["source_text"])
    lines = max(added, removed)
    return [{"key": "script", "from": None, "to": f"{lines} line{' differs' if lines == 1 else 's differ'}"}] if lines else []


@router.get("/metrics/registry")
def get_metric_registry():
    """Ordered metric list with labels, groups, units and polarity."""
    return metric_registry()


@router.post("/stats")
def post_stats(body: StatsRequest):
    """Engine metrics per run for the full run, IS, OOS, a custom window or each year."""
    store = _get_run_store()
    runs = [_completed_run(store, run_id) for run_id in body.run_ids]
    baseline = None
    if body.baseline_run_id:
        baseline = next((r for r in runs if r.id == body.baseline_run_id), None) or store.get(body.baseline_run_id)
        if baseline is None:
            raise HTTPException(status_code=404, detail=f"Run {body.baseline_run_id} not found")
    if body.scope == "strategies":
        return _strategy_stats(store, runs, body)
    rows = []
    try:
        for run in runs:
            dates = (run.equity_series or {}).get("dates") or []
            windows = resolve_windows(
                body.period, dates, split_date=body.split_date, start=body.start, end=body.end,
            )
            changed = (
                _config_changes(baseline.portfolio_config, run.portfolio_config)
                or _script_changes(store.get_source(baseline.id), store.get_source(run.id))
                if baseline is not None and baseline.id != run.id
                else []
            )
            for label, start, end in windows:
                window = compute_window_metrics(run, start, end)
                rows.append({
                    "run_id": run.id,
                    "session_id": run.session_id,
                    "period": label,
                    "changed": changed,
                    **window,
                })
    except StatsInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"period": body.period, "split_date": body.split_date, "rows": rows}


def _strategy_stats(store, runs, body: StatsRequest) -> dict:
    """Rows per run, window and strategy, each run led by its portfolio row."""
    rows = []
    saved: dict[str, bool] = {}
    try:
        for run in runs:
            data = store.get_strategy_data(run.id)
            saved[run.id] = strategies_saved(data)
            dates = (run.equity_series or {}).get("dates") or []
            windows = resolve_windows(
                body.period, dates, split_date=body.split_date, start=body.start, end=body.end,
            )
            for label, start, end in windows:
                window = strategy_window(run, data, start, end)
                common = {
                    "run_id": run.id,
                    "session_id": run.session_id,
                    "period": label,
                    "start": window["start"],
                    "end": window["end"],
                    "bars": window["bars"],
                    "changed": [],
                }
                portfolio = window["portfolio"]
                rows.append({
                    **common,
                    "strategy": None,
                    "is_portfolio": True,
                    "metrics": portfolio["metrics"],
                    "metric_states": portfolio["metric_states"],
                    "source": "window",
                    "contribution": 100.0 if window["strategies"] else None,
                    "corr_to_book": 1.0 if window["strategies"] else None,
                })
                for item in window["strategies"]:
                    rows.append({**common, "is_portfolio": False, **item})
    except StatsInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "period": body.period,
        "split_date": body.split_date,
        "scope": "strategies",
        "strategies_saved": saved,
        "rows": rows,
    }


@router.get("/runs/{run_id}/periods")
def get_run_periods(run_id: str, freq: str = Query("Y", pattern="^(M|Q|Y)$")):
    """Non-cumulative monthly, quarterly or yearly returns (percent) per curve."""
    store = _get_run_store()
    run = _completed_run(store, run_id)
    try:
        payload = period_returns(run, freq, strategy_openings(run, store.get_strategy_data(run_id)))
    except StatsInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"run_id": run_id, **payload}


@router.get("/runs/{run_id}/benchmark")
def get_run_benchmark(
    run_id: str,
    symbol: str = Query(pattern=SYMBOL_PATTERN),
    start: str | None = Query(None, pattern=_DATE_PATTERN),
    end: str | None = Query(None, pattern=_DATE_PATTERN),
    own_data: bool = False,
):
    """One symbol bought and held next to a run, from local prices only (``own_data``: no other store than the run's own data).

    ``equity`` comes with the whole run (no dates). A symbol or period without prices answers
    ``unavailable`` with the reason in ``diagnostic``."""
    run = _completed_run(_get_run_store(), run_id)
    try:
        return run_benchmark(run, symbol, start, end, own_data)
    except StatsInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/runs/{run_id}/exposure")
def get_run_exposure(run_id: str):
    """Gross exposure per bar in percent of equity (mean equals AvgExposure)."""
    run = _completed_run(_get_run_store(), run_id)
    try:
        payload = exposure_series(run)
    except StatsInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"run_id": run_id, **payload}


@router.get("/runs/{run_id}/strategy-exposure")
def get_strategy_exposure(run_id: str):
    """Gross exposure per bar per strategy, in percent of the money the strategy sizes from."""
    store = _get_run_store()
    run = _completed_run(store, run_id)
    try:
        payload = strategy_exposure(run, store.get_strategy_data(run_id))
    except StatsInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"run_id": run_id, **payload}


@router.get("/runs/{run_id}/strategy-metrics")
def get_strategy_metrics(run_id: str):
    """The metrics of each strategy saved with a run (target trackers included), or [] when none were saved."""
    store = _get_run_store()
    run = _completed_run(store, run_id)
    return {"run_id": run_id, **strategy_answer(store.get_strategy_data(run_id).get("strategy_metrics"),
                                                (run.equity_series or {}).get("strategy_percent"))}


@router.get("/runs/{run_id}/pnl-attribution")
def get_pnl_attribution(run_id: str):
    """The engine's P&L breakdown saved with a run (long/short, strategy, StatsGroup,
    account residual and cumulated contributions), or null when the run did not
    record it; ``refused_entries`` counts the refused entries it recorded (null: off)."""
    store = _get_run_store()
    _completed_run(store, run_id)
    data = store.get_strategy_data(run_id)
    refused = data.get("refused_entries")
    return {
        "run_id": run_id,
        "pnl_attribution": data.get("pnl_attribution"),
        "refused_entries": len(refused) if isinstance(refused, list) else None,
    }


@router.get("/runs/{run_id}/refused-entries")
def get_refused_entries(
    run_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
):
    """One page of the entries the run's limits refused, in the order they happened.
    ``total`` is null when the run did not record them."""
    store = _get_run_store()
    _completed_run(store, run_id)
    refused = store.get_strategy_data(run_id).get("refused_entries")
    page = refused[offset:offset + limit] if isinstance(refused, list) else []
    return {
        "run_id": run_id,
        "total": len(refused) if isinstance(refused, list) else None,
        "offset": offset,
        "rows": page,
    }


@router.patch("/runs/{run_id}")
def patch_run_label(run_id: str, body: RunLabelUpdate):
    """Set a run's short label and/or notes; omitted fields stay unchanged."""
    store = _get_run_store()
    if not store.set_run_label(run_id, label=body.label, notes=body.notes):
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    run = store.get(run_id)
    return {"id": run_id, "label": run.label, "notes": run.notes}
