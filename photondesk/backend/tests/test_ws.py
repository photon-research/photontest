"""Tests for WebSocket run progress streaming."""

import asyncio
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from photondesk.main import app
import photondesk.routes.ws as ws_routes
from photondesk.routes.ws import _send_json_or_disconnect


def test_ws_run_progress_ping_pong():
    """WebSocket client can ping and get pong."""
    with TestClient(app) as client:
        with client.websocket_connect("/ws/runs/test-run-123") as ws:
            ws.send_json({"type": "ping"})
            data = ws.receive_json()
            assert data["type"] == "pong"


@pytest.mark.asyncio
async def test_ws_subscribe_unsubscribe():
    """subscribe/unsubscribe work correctly."""
    from photondesk.services.run_manager import subscribe_run, unsubscribe_run, _run_subscribers
    q = subscribe_run("test-id")
    assert "test-id" in _run_subscribers
    unsubscribe_run("test-id", q)
    assert "test-id" not in _run_subscribers


@pytest.mark.asyncio
async def test_ws_publish_reaches_subscriber():
    """Published events reach subscribers via call_soon_threadsafe."""
    import asyncio
    from photondesk.services.run_manager import subscribe_run, unsubscribe_run, _publish_run_event
    q = subscribe_run("test-pub")
    _publish_run_event("test-pub", {"type": "progress", "percent": 50})
    await asyncio.sleep(0)  # let call_soon_threadsafe callback execute
    event = q.get_nowait()
    assert event["type"] == "progress"
    assert event["percent"] == 50
    unsubscribe_run("test-pub", q)


def test_ws_run_progress_relays_cancelled_event():
    """A published 'cancelled' event is relayed to the WS client."""
    from photondesk.services.run_manager import _publish_run_event

    with TestClient(app) as client:
        with client.websocket_connect("/ws/runs/cancel-run-1") as ws:
            _publish_run_event("cancel-run-1", {"type": "cancelled", "run_id": "cancel-run-1"})
            data = ws.receive_json()
            assert data["type"] == "cancelled"
            assert data["run_id"] == "cancel-run-1"


def test_ws_run_progress_replays_buffered_events_to_late_subscriber():
    """A WS connecting AFTER early events were published still receives them.

    L5 per-run replay buffer: events published before anyone subscribed (the
    common started/WS-connect race) are buffered and replayed on connect, so the
    client isn't stuck at 0% until the next live event.
    """
    from photondesk.services.run_manager import (
        _publish_run_event,
        clear_replay,
        _run_replay,
    )

    run_id = "replay-late-1"
    _run_replay.pop(run_id, None)
    # Published BEFORE any WS connects.
    _publish_run_event(run_id, {"type": "started", "run_id": run_id})
    _publish_run_event(run_id, {"type": "progress", "run_id": run_id, "percent": 25})

    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
                first = ws.receive_json()
                second = ws.receive_json()
                assert first["type"] == "started"
                assert second["type"] == "progress"
                assert second["percent"] == 25
    finally:
        clear_replay(run_id)


def test_ws_run_progress_replays_then_terminates_on_buffered_terminal():
    """If a terminal event is already buffered, the late WS replays up to it and closes."""
    from photondesk.services.run_manager import (
        _publish_run_event,
        clear_replay,
        _run_replay,
    )

    run_id = "replay-late-terminal"
    _run_replay.pop(run_id, None)
    _publish_run_event(run_id, {"type": "started", "run_id": run_id})
    _publish_run_event(run_id, {"type": "progress", "run_id": run_id, "percent": 90})
    _publish_run_event(run_id, {"type": "cancelled", "run_id": run_id})

    try:
        with TestClient(app) as client:
            with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
                types = [ws.receive_json()["type"] for _ in range(3)]
                assert types == ["started", "progress", "cancelled"]
    finally:
        clear_replay(run_id)


@pytest.mark.asyncio
async def test_ws_run_progress_emits_persisted_orphaned_terminal_and_returns(
    monkeypatch,
):
    """A restart-orphaned run emits one terminal payload without entering live wait."""

    class PersistedStore:
        def get(self, run_id):
            assert run_id == "orphaned-run"
            return SimpleNamespace(
                status="orphaned",
                error_message="Interrupted by application restart",
            )

    class UnusedQueue:
        get_calls = 0

        async def get(self):
            self.get_calls += 1
            raise WebSocketDisconnect()

    class RecordingSocket:
        def __init__(self):
            self.accepted = False
            self.sent = []

        async def accept(self):
            self.accepted = True

        async def send_json(self, payload):
            self.sent.append(payload)

        async def receive_json(self):
            await asyncio.Future()

    queue = UnusedQueue()
    socket = RecordingSocket()
    monkeypatch.setattr(ws_routes, "_get_run_store", lambda: PersistedStore())
    monkeypatch.setattr(ws_routes, "subscribe_run", lambda _run_id: queue)
    monkeypatch.setattr(ws_routes, "unsubscribe_run", lambda _run_id, _queue: None)
    monkeypatch.setattr(ws_routes, "get_replay_events", lambda _run_id: [])

    await ws_routes.ws_run_progress(socket, "orphaned-run")

    assert socket.accepted is True
    assert socket.sent == [
        {
            "type": "orphaned",
            "run_id": "orphaned-run",
            "error": "Interrupted by application restart",
        }
    ]
    assert queue.get_calls == 0


@pytest.mark.asyncio
async def test_send_json_or_disconnect_returns_false_on_closed_socket():
    class ClosedSocket:
        async def send_json(self, payload):
            raise RuntimeError("Unexpected ASGI message 'websocket.send', after sending 'websocket.close'")

    assert await _send_json_or_disconnect(ClosedSocket(), {"type": "keepalive"}) is False
