"""Run history: each run's script, script diffs, restore, and named comparisons."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response

from photondesk.models import (
    RunSourceDiffOut,
    RunSourceOut,
    SavedComparisonIn,
    SavedComparisonOut,
    SavedComparisonUpdate,
    SessionOut,
    SessionUpdate,
)
from photondesk.services.run_source import diff_sources, run_source

router = APIRouter(prefix="/api", tags=["run-history"])


def _stores():
    from photondesk.main import _comparison_store, _run_store, _session_store

    if _run_store is None or _session_store is None or _comparison_store is None:
        raise RuntimeError("Stores not initialized")
    return _run_store, _session_store, _comparison_store


def _source(run_id: str) -> dict:
    stored = _stores()[0].get_source(run_id)
    if stored is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return run_source(stored)


@router.get("/runs/{run_id}/source", response_model=RunSourceOut)
def get_run_source(run_id: str):
    """The script and resolved config the run used."""
    return _source(run_id)


@router.get("/runs/{run_a}/source-diff/{run_b}", response_model=RunSourceDiffOut)
def get_run_source_diff(run_a: str, run_b: str):
    """Script line diff and normalized config changes from run a to run b."""
    return diff_sources(_source(run_a), _source(run_b))


@router.post("/runs/{run_id}/restore", response_model=SessionOut)
def restore_run_version(run_id: str):
    """Make the run's script and config the portfolio's current version."""
    source = _source(run_id)
    config = source["portfolio_config"]
    session_store = _stores()[1]
    if source["source_format"] == "rts":
        # An authored RTS run has no config: its script is the whole version.
        restored = session_store.update(source["session_id"], SessionUpdate(
            source_text=source["source_text"] or "", source_format="rts",
            source_sync_status="synced", source_diagnostics=[],
        ))
        if restored is None:
            raise HTTPException(status_code=404, detail="Portfolio not found")
        return restored
    if not isinstance(config, dict):
        raise HTTPException(status_code=409, detail="This run has no saved config to restore")
    session = session_store.get(source["session_id"])
    if session is None:
        raise HTTPException(status_code=404, detail="Portfolio not found")
    # The portfolio keeps its current name; everything the run used comes back.
    if session.name:
        config = {**config, "name": session.name}
    update = SessionUpdate(
        portfolio_config=config,
        data_source=config.get("data_source"),
        start_date=config.get("start_date"),
        end_date=config.get("end_date"),
        engine_options=config.get("engine_options") or {},
    )
    if source["source_text"] is not None:
        update.source_text = source["source_text"]
        update.source_format = source["source_format"]
        update.source_sync_status = "synced"
        update.source_diagnostics = []
    restored = session_store.update(source["session_id"], update)
    if restored is None:
        raise HTTPException(status_code=404, detail="Portfolio not found")
    return restored


@router.get("/comparisons", response_model=list[SavedComparisonOut])
def list_comparisons(session_id: str | None = None):
    return _stores()[2].list(session_id)


@router.post("/comparisons", response_model=SavedComparisonOut, status_code=201)
def create_comparison(body: SavedComparisonIn):
    _, session_store, store = _stores()
    if body.session_id is not None and session_store.get(body.session_id) is None:
        raise HTTPException(status_code=404, detail="Portfolio not found")
    try:
        return store.create(body.name, body.state, body.session_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.put("/comparisons/{comparison_id}", response_model=SavedComparisonOut)
def update_comparison(comparison_id: str, body: SavedComparisonUpdate):
    try:
        updated = _stores()[2].update(comparison_id, name=body.name, state=body.state)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Comparison not found")
    return updated


@router.delete("/comparisons/{comparison_id}", status_code=204)
def delete_comparison(comparison_id: str):
    if not _stores()[2].delete(comparison_id):
        raise HTTPException(status_code=404, detail="Comparison not found")
    return Response(status_code=204)
