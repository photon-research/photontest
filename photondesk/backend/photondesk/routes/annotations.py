"""Trade annotation API routes."""

from fastapi import APIRouter, HTTPException, Response

from photondesk.models import TradeAnnotationOut, TradeAnnotationUpdate

router = APIRouter(prefix="/api/sessions", tags=["annotations"])


def _get_annotation_store():
    from photondesk.main import _annotation_store
    if _annotation_store is None:
        raise RuntimeError("Annotation store not initialized")
    return _annotation_store


def _get_run_store():
    from photondesk.main import _run_store
    if _run_store is None:
        raise RuntimeError("Run store not initialized")
    return _run_store


def _validate_run_ownership(session_id: str, run_id: str):
    """Verify the run exists and belongs to the session."""
    run = _get_run_store().get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.get(
    "/{session_id}/runs/{run_id}/annotations",
    response_model=list[TradeAnnotationOut],
)
def list_annotations(session_id: str, run_id: str):
    _validate_run_ownership(session_id, run_id)
    return _get_annotation_store().list_for_run(run_id)


@router.put(
    "/{session_id}/runs/{run_id}/annotations/{trade_index}",
    response_model=TradeAnnotationOut,
)
def upsert_annotation(session_id: str, run_id: str, trade_index: int, data: TradeAnnotationUpdate):
    _validate_run_ownership(session_id, run_id)
    return _get_annotation_store().upsert(run_id, trade_index, data)


@router.delete(
    "/{session_id}/runs/{run_id}/annotations/{trade_index}",
    status_code=204,
)
def delete_annotation(session_id: str, run_id: str, trade_index: int):
    _validate_run_ownership(session_id, run_id)
    if not _get_annotation_store().delete(run_id, trade_index):
        raise HTTPException(status_code=404, detail="Annotation not found")
    return Response(status_code=204)
