"""Read-only embedded copilot API endpoints."""

import asyncio

from fastapi import APIRouter, HTTPException, Response

from photondesk.models import AgentChatRequest, AgentChatResponse, AgentMessageOut
from photondesk.services.agent_service import MAX_DISPLAY_MESSAGES

router = APIRouter(prefix="/api/sessions", tags=["agent"])


def _main():
    import photondesk.main as main
    return main


def _session_or_404(session_id: str):
    store = _main()._session_store
    if store is None or store.get(session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")


def _ready_agent_or_503():
    main = _main()
    if main._embedded_agent_capability["status"] != "ready" or main._agent_service is None:
        raise HTTPException(status_code=503, detail="Embedded copilot is unavailable")
    return main._agent_service


@router.get("/agent/capability")
def agent_capability() -> dict:
    """Return non-secret readiness for the optional embedded copilot."""
    return _main()._embedded_agent_capability


@router.post("/{session_id}/agent/chat", response_model=AgentChatResponse)
async def agent_chat(session_id: str, body: AgentChatRequest):
    _session_or_404(session_id)
    agent = _ready_agent_or_503()
    if not agent.try_acquire_turn():
        raise HTTPException(status_code=409, detail="An embedded copilot turn is already in progress")
    message = await asyncio.to_thread(agent.run_turn_with_held_lock, session_id, body.message)
    return AgentChatResponse(message=AgentMessageOut(**message))


@router.get("/{session_id}/agent/history", response_model=list[AgentMessageOut])
def agent_history(session_id: str):
    _session_or_404(session_id)
    agent = _ready_agent_or_503()
    return [
        AgentMessageOut(**item)
        for item in agent.message_store.list_messages(
            session_id,
            limit=MAX_DISPLAY_MESSAGES,
        )
    ]


@router.delete("/{session_id}/agent/history", status_code=204)
def clear_agent_history(session_id: str):
    _session_or_404(session_id)
    main = _main()
    agent = main._agent_service
    if agent is not None:
        if not agent.try_acquire_turn():
            raise HTTPException(status_code=409, detail="An embedded copilot turn is already in progress")
        try:
            agent.message_store.clear(session_id)
        finally:
            agent.release_turn()
    else:
        # History remains erasable even when the optional copilot is disabled.
        main.clear_embedded_agent_history(session_id)
    return Response(status_code=204)
