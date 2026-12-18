"""Share a run by link (``photontest share``): see what goes out, upload, list and delete the links made here."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api", tags=["share"])


class ShareOptions(BaseModel):
    with_script: bool = False
    hide_symbols: bool = False
    public: bool = False
    title: str | None = None
    theme: str = "paper"


class ShareUpload(ShareOptions):
    # The digest of the preview the person saw: a different page is refused.
    digest: str


def _payload(session_id: str, run_id: str, options: ShareOptions) -> dict:
    from photondesk.routes.runs import _SYNTHETIC_SOURCES, _get_run_store
    from photontest import share

    store = _get_run_store()
    run = store.get(run_id)
    if run is None or run.session_id != session_id:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status != "completed":
        raise HTTPException(status_code=400, detail="Only a finished run can be shared")
    if run.data_source in _SYNTHETIC_SOURCES:
        raise HTTPException(status_code=400, detail="This run uses made-up demo prices; its numbers say nothing about "
                                                    "markets, so it cannot be shared")
    source = store.get_source(run_id) or {}
    if options.with_script and source.get("source_format") != "rts":
        raise HTTPException(status_code=400, detail="Only an .rts script can be shared for others to run")
    data = run.model_dump()
    data["strategy_metrics"] = store.get_strategy_data(run_id).get("strategy_metrics")
    data["source_text"] = source.get("source_text")
    name = (run.portfolio_config or {}).get("name") or run.label or f"Run {run.run_number}"
    try:
        found = share.from_run(data, title=str(name), script_name=f"{name}.rts")
        return share.build_payload(found, with_script=options.with_script, hide_symbols=options.hide_symbols,
                                   public=options.public, title=options.title or None, theme=options.theme)
    except share.ShareError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/sessions/{session_id}/runs/{run_id}/share/preview")
def preview_share(session_id: str, run_id: str, options: ShareOptions) -> dict:
    """What the page would show; nothing leaves the computer."""
    from photontest import share

    import base64

    payload = _payload(session_id, run_id, options)
    card = share.make_card(payload)
    return {"preview": share.preview_text(payload), "digest": share.digest(payload), "payload": payload,
            "card": f"data:image/png;base64,{base64.b64encode(card).decode('ascii')}" if card else None}


@router.post("/sessions/{session_id}/runs/{run_id}/share")
def upload_share(session_id: str, run_id: str, body: ShareUpload) -> dict:
    from photontest import share

    payload = _payload(session_id, run_id, body)
    if share.digest(payload) != body.digest:
        raise HTTPException(status_code=409, detail="The page changed since the preview; look at it again")
    try:
        made = share.upload(payload, share.make_card(payload))
    except share.ShareError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return {"id": made["id"], "url": made["url"], "public": payload["public"],
            "markdown": share.badge_markdown(made["url"])}


@router.get("/shares")
def list_shares() -> list[dict]:
    """The links this computer made (the private tokens stay on disk)."""
    from photontest import share

    return [{key: entry.get(key, "") for key in ("id", "url", "title")} for entry in share.saved_shares()]


@router.delete("/shares/{share_id}", status_code=204)
def delete_share(share_id: str) -> None:
    from photontest import share

    try:
        share.delete(share_id)
    except share.ShareError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
