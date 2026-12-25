"""Library browser API routes."""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from photondesk.models import LibraryRootCreate, LibraryRootOut, LibraryEntry, LibraryLoadResult

router = APIRouter(prefix="/api/library", tags=["library"])

_service = None

def set_service(svc):
    global _service
    _service = svc

def _get_service():
    if _service is not None:
        return _service
    from photondesk.main import _library_service
    if _library_service is None:
        raise RuntimeError("Library service not initialized")
    return _library_service

@router.get("/roots", response_model=list[LibraryRootOut])
def list_roots():
    return _get_service().list_roots()

@router.post("/roots", response_model=LibraryRootOut, status_code=201)
def add_root(data: LibraryRootCreate):
    try:
        return _get_service().add_root(data.path, data.label)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

@router.delete("/roots/{root_id}")
def remove_root(root_id: str):
    try:
        _get_service().remove_root(root_id)
        return {"ok": True}
    except ValueError as exc:
        if "built-in" in str(exc).lower():
            raise HTTPException(status_code=403, detail=str(exc))
        raise HTTPException(status_code=404, detail=str(exc))

@router.get("/browse/{root_id}", response_model=LibraryEntry)
def browse_root(root_id: str):
    try:
        return _get_service().browse(root_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

@router.get("/load", response_model=LibraryLoadResult)
def load_file(root_id: str | None = Query(None), path: str = Query(...)):
    try:
        loaded = _get_service().load(root_id, path)
        if loaded.get("source_format") == "rts":
            # An .rts file changed since its last recorded version was edited outside Desk.
            from photondesk.services import script_history

            script_history.record_quietly(loaded["origin_path"], "outside edit")
        return loaded
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


class LibraryScriptCreate(BaseModel):
    root_id: str
    path: str
    source_text: str


@router.post("/scripts", response_model=LibraryLoadResult, status_code=201)
def create_script(data: LibraryScriptCreate):
    """Write a new .rts file in a library folder and return it as loaded."""
    try:
        return _get_service().create_script(data.root_id, data.path, data.source_text)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/default-root")
def default_root():
    """The default scripts folder ({path, root}); root is null until it is first used."""
    return _get_service().default_root()


@router.post("/default-root")
def create_default_root():
    """Create the default scripts folder (if needed) and add it as a library root."""
    try:
        return _get_service().default_root(create=True)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/starter", response_model=LibraryLoadResult)
def starter_script():
    """The first-run script (and its small synthetic dataset) in the default scripts folder."""
    try:
        return _get_service().starter_script()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/session")
def session_for_file(path: str = Query(..., min_length=1)):
    """The RTS session already opened from this script file, or null (one script, one session)."""
    from photondesk.main import _session_store

    if _session_store is None:
        raise RuntimeError("Session store not initialized")
    session = _session_store.find_by_origin_path(path)
    if session is None:
        return None
    return {"id": session.id, "name": session.name, "workspace_id": session.workspace_id}
