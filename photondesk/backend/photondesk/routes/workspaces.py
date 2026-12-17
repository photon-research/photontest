"""Workspace layout persistence API."""

from fastapi import APIRouter, HTTPException

from photondesk.models import WorkspaceLayout

router = APIRouter(prefix="/api/workspaces", tags=["workspaces"])


def _get_store():
    from photondesk.main import _workspace_store
    return _workspace_store


@router.get("", response_model=list[WorkspaceLayout])
def get_workspaces():
    return _get_store().get_all()


@router.put("", response_model=list[WorkspaceLayout])
def save_workspaces(workspaces: list[WorkspaceLayout]):
    if len(workspaces) != 4:
        raise HTTPException(status_code=422, detail="Must provide exactly 4 workspace entries")
    for ws in workspaces:
        if ws.workspace_id not in range(4):
            raise HTTPException(status_code=422, detail=f"Invalid workspace_id: {ws.workspace_id}")
    store = _get_store()
    for ws in workspaces:
        store.save(workspace_id=ws.workspace_id, name=ws.name, layout_json=ws.layout_json)
    return store.get_all()
