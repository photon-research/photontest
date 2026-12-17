"""Cross-run experiment API endpoints (§4.f, §7).

Thin routes over the SQLite-backed ``ExperimentStore`` + the core ``experiment_registry``: a ranked
leaderboard (each row §5.1 IS/OOS-grouped metrics + DSR/PBO) and a pairwise config/metric diff. The
research core (``leaderboard`` / ``diff_experiments``) is imported lazily so the lean backend venv
without photontest still loads this module (the routes 503 if the store is absent).
"""

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


def _get_experiment_store():
    from photondesk.main import _experiment_store
    if _experiment_store is None:
        raise HTTPException(status_code=503, detail="Experiment store not initialized")
    return _experiment_store


def _import_core():
    from photontest.research.experiment_registry import leaderboard, diff_experiments
    return leaderboard, diff_experiments


@router.get("")
def get_leaderboard(
    sort_by: str = Query("dsr"), experiment_type: str | None = Query(None)
) -> list[dict]:
    """Ranked cross-run leaderboard: §5.1 IS/OOS metric pairs plus DSR/PBO, sorted by ``sort_by``."""
    store = _get_experiment_store()
    leaderboard, _diff = _import_core()
    rows = leaderboard(store, sort_by=sort_by)
    if experiment_type is not None:
        rows = [row for row in rows if row.get("experiment_type", "optimize") == experiment_type]
    return rows


@router.put("/{experiment_id}/promotion-notes")
def update_promotion_notes(experiment_id: str, body: dict) -> dict:
    notes = body.get("notes")
    if not isinstance(notes, str):
        raise HTTPException(status_code=422, detail="notes must be a string")
    try:
        _get_experiment_store().set_promotion_notes(experiment_id, notes)
    except KeyError:
        raise HTTPException(status_code=404, detail="experiment not found")
    return {"experiment_id": experiment_id, "promotion_notes": notes}


@router.get("/diff")
def get_experiment_diff(a: str = Query(...), b: str = Query(...)) -> dict:
    """Pairwise config + IS/OOS metric diff of two recorded experiments (404 if either id missing)."""
    store = _get_experiment_store()
    _leaderboard, diff_experiments = _import_core()
    try:
        return diff_experiments(store, a, b)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
