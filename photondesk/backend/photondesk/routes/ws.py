"""WebSocket endpoints for real-time streaming."""
import asyncio
from contextlib import suppress

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from photondesk.services.run_manager import (
    RUN_ANNOUNCE_CHANNEL,
    subscribe_run,
    unsubscribe_run,
    get_replay_events,
)
from photondesk.services.sweep_service import subscribe_sweep, unsubscribe_sweep
from photondesk.services.optimizer_service import (
    subscribe_optimization,
    unsubscribe_optimization,
)

_TERMINAL_RUN_EVENTS = ("completed", "failed", "cancelled", "orphaned")

router = APIRouter(tags=["websocket"])


def _get_run_store():
    from photondesk.main import _run_store
    return _run_store


def _get_sweep_store():
    from photondesk.main import _sweep_store
    return _sweep_store


def _get_optimization_store():
    from photondesk.main import _optimization_store
    return _optimization_store


def _terminal_run_payload(run_id: str, run) -> dict:
    payload = {"type": run.status, "run_id": run_id}
    if run.status == "failed":
        payload["error"] = run.error_message or "Run failed"
    elif run.status == "orphaned":
        payload["error"] = run.error_message or "Interrupted by application restart"
    return payload


async def _send_json_or_disconnect(websocket: WebSocket, payload: dict) -> bool:
    try:
        await websocket.send_json(payload)
        return True
    except WebSocketDisconnect:
        return False
    except RuntimeError as exc:
        if "Unexpected ASGI message 'websocket.send'" in str(exc):
            return False
        raise


@router.websocket("/ws/runs/{run_id}")
async def ws_run_progress(websocket: WebSocket, run_id: str):
    """Stream run progress events over WebSocket."""
    await websocket.accept()
    # Subscribe to the live queue BEFORE snapshotting the replay buffer so no
    # event published during connect is lost. Events that appear in BOTH (the
    # snapshot and the live queue) are deduped by object identity below, since
    # _publish_run_event appends the same dict to both.
    queue = subscribe_run(run_id)
    client_task: asyncio.Task | None = None
    try:
        # Guard against race: run may have completed before WS connected
        run_store = _get_run_store()
        if run_store:
            run = run_store.get(run_id)
            if run and run.status in _TERMINAL_RUN_EVENTS:
                await _send_json_or_disconnect(
                    websocket, _terminal_run_payload(run_id, run)
                )
                return

        # Replay events published before this WS connected (the started/early-
        # progress race) so the client isn't stuck at 0% until the next live
        # event. If a terminal event is already buffered, replay up to it + stop.
        replayed = get_replay_events(run_id)
        replayed_ids = {id(e) for e in replayed}
        for event in replayed:
            if not await _send_json_or_disconnect(websocket, event):
                return
            if event.get("type") in _TERMINAL_RUN_EVENTS:
                return

        async def read_client():
            try:
                while True:
                    data = await websocket.receive_json()
                    if data.get("type") == "ping":
                        if not await _send_json_or_disconnect(websocket, {"type": "pong"}):
                            break
            except WebSocketDisconnect:
                pass

        client_task = asyncio.create_task(read_client())

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                if id(event) in replayed_ids:
                    # Already delivered via the replay buffer (same object).
                    replayed_ids.discard(id(event))
                    continue
                if not await _send_json_or_disconnect(websocket, event):
                    break
                if event.get("type") in _TERMINAL_RUN_EVENTS:
                    break
            except asyncio.TimeoutError:
                # Check if run finished while we were waiting (belt-and-suspenders)
                if run_store:
                    run = run_store.get(run_id)
                    if run and run.status in _TERMINAL_RUN_EVENTS:
                        await _send_json_or_disconnect(
                            websocket, _terminal_run_payload(run_id, run)
                        )
                        break
                if not await _send_json_or_disconnect(websocket, {"type": "keepalive"}):
                    break

    except WebSocketDisconnect:
        pass
    finally:
        if client_task is not None:
            client_task.cancel()
            with suppress(asyncio.CancelledError):
                await client_task
        unsubscribe_run(run_id, queue)


@router.websocket("/ws/events")
async def ws_run_announcements(websocket: WebSocket):
    """Every run created or finished (run_created / run_finished), for open Desk windows."""
    queue = subscribe_run(RUN_ANNOUNCE_CHANNEL)  # before accept: nothing is missed once connected
    await websocket.accept()
    client_task: asyncio.Task | None = None
    try:
        async def read_client():
            try:
                while True:
                    data = await websocket.receive_json()
                    if data.get("type") == "ping":
                        if not await _send_json_or_disconnect(websocket, {"type": "pong"}):
                            break
            except WebSocketDisconnect:
                pass

        client_task = asyncio.create_task(read_client())
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
            except asyncio.TimeoutError:
                event = {"type": "keepalive"}
            if not await _send_json_or_disconnect(websocket, event):
                break
    except WebSocketDisconnect:
        pass
    finally:
        if client_task is not None:
            client_task.cancel()
            with suppress(asyncio.CancelledError):
                await client_task
        unsubscribe_run(RUN_ANNOUNCE_CHANNEL, queue)


@router.websocket("/ws/sweeps/{sweep_id}")
async def ws_sweep_progress(websocket: WebSocket, sweep_id: str):
    """Stream sweep progress events over WebSocket."""
    await websocket.accept()
    queue = subscribe_sweep(sweep_id)
    client_task: asyncio.Task | None = None
    try:
        sweep_store = _get_sweep_store()
        sweep = sweep_store.get(sweep_id) if sweep_store is not None else None
        if sweep is not None and sweep.status in {
            "completed", "partial", "failed", "cancelled", "interrupted",
        }:
            event_type = "sweep_cancelled" if sweep.status == "cancelled" else "sweep_completed"
            await _send_json_or_disconnect(websocket, {
                "type": event_type, "sweep_id": sweep_id, "status": sweep.status,
                "best_run_id": sweep.best_run_id,
            })
            return

        async def read_client():
            try:
                while True:
                    data = await websocket.receive_json()
                    if data.get("type") == "ping":
                        if not await _send_json_or_disconnect(websocket, {"type": "pong"}):
                            break
            except WebSocketDisconnect:
                pass

        client_task = asyncio.create_task(read_client())

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                if not await _send_json_or_disconnect(websocket, event):
                    break
                if event.get("type") in ("sweep_completed", "sweep_cancelled"):
                    break
            except asyncio.TimeoutError:
                if not await _send_json_or_disconnect(websocket, {"type": "keepalive"}):
                    break

    except WebSocketDisconnect:
        pass
    finally:
        if client_task is not None:
            client_task.cancel()
            with suppress(asyncio.CancelledError):
                await client_task
        unsubscribe_sweep(sweep_id, queue)


@router.websocket("/ws/optimize/{optimization_id}")
async def ws_optimize_progress(websocket: WebSocket, optimization_id: str):
    """Stream optimization progress events over WebSocket."""
    await websocket.accept()
    queue = subscribe_optimization(optimization_id)
    client_task: asyncio.Task | None = None
    try:
        optimization_store = _get_optimization_store()
        optimization = (
            optimization_store.get(optimization_id)
            if optimization_store is not None else None
        )
        if optimization is not None and optimization.status in {
            "completed", "failed", "cancelled", "interrupted",
        }:
            status = optimization.status
            event_type = {
                "completed": "optimization_completed",
                "failed": "optimization_failed",
                "cancelled": "optimization_cancelled",
                # The frontend recognizes optimization_failed as terminal; keep
                # interruption visibly non-successful while the stored row stays resumable.
                "interrupted": "optimization_failed",
            }[status]
            event = {"type": event_type, "optimization_id": optimization_id, "status": status}
            if status == "completed":
                event["best_run_id"] = optimization.best_run_id
            elif status in {"failed", "interrupted"}:
                event["error"] = optimization.error_message or (
                    "Optimization interrupted by application shutdown."
                    if status == "interrupted" else "Optimization failed"
                )
            await _send_json_or_disconnect(websocket, event)
            return

        async def read_client():
            try:
                while True:
                    data = await websocket.receive_json()
                    if data.get("type") == "ping":
                        if not await _send_json_or_disconnect(websocket, {"type": "pong"}):
                            break
            except WebSocketDisconnect:
                pass

        client_task = asyncio.create_task(read_client())

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                if not await _send_json_or_disconnect(websocket, event):
                    break
                if event.get("type") in (
                    "optimization_completed", "optimization_cancelled", "optimization_failed",
                ):
                    break
            except asyncio.TimeoutError:
                if not await _send_json_or_disconnect(websocket, {"type": "keepalive"}):
                    break

    except WebSocketDisconnect:
        pass
    finally:
        if client_task is not None:
            client_task.cancel()
            with suppress(asyncio.CancelledError):
                await client_task
        unsubscribe_optimization(optimization_id, queue)
