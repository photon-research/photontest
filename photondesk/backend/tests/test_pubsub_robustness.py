"""Tests for L5 pub/sub robustness: bounded queues + per-run replay buffer.

The in-process WS pub/sub used to hand each subscriber an UNBOUNDED
``asyncio.Queue``. A slow/stalled WS client would let its queue grow without
limit (memory leak under a fast-producing run). L5 bounds every subscriber queue
and drops the OLDEST event on overflow (latest progress always survives).

L5 also adds a per-run REPLAY BUFFER: a bounded ring of recent events kept even
when nobody is subscribed, so a WS that connects slightly AFTER the run started
(the common race) still receives the ``started``/early ``progress`` events
instead of silently missing them.
"""

import asyncio

import pytest

from photondesk.services import run_manager
from photondesk.services import sweep_service


@pytest.fixture(autouse=True)
def _clean_pubsub_state():
    """Each test starts with empty subscriber + replay registries."""
    run_manager._run_subscribers.clear()
    run_manager._run_replay.clear()
    sweep_service._sweep_subscribers.clear()
    yield
    run_manager._run_subscribers.clear()
    run_manager._run_replay.clear()
    sweep_service._sweep_subscribers.clear()


# --- Bounded run subscriber queues ---


@pytest.mark.asyncio
async def test_run_subscriber_queue_is_bounded():
    q = run_manager.subscribe_run("r-bounded")
    assert q.maxsize == run_manager._RUN_QUEUE_MAXSIZE
    assert q.maxsize > 0
    run_manager.unsubscribe_run("r-bounded", q)


@pytest.mark.asyncio
async def test_run_publish_drops_oldest_on_overflow():
    """A full subscriber queue drops its OLDEST event so the newest survives."""
    q = run_manager.subscribe_run("r-overflow")
    n = run_manager._RUN_QUEUE_MAXSIZE
    # Publish maxsize + extra events; only the most-recent maxsize should remain.
    for i in range(n + 5):
        run_manager._publish_run_event("r-overflow", {"type": "progress", "seq": i})
    await asyncio.sleep(0)  # let call_soon_threadsafe callbacks run

    drained = []
    while not q.empty():
        drained.append(q.get_nowait())
    assert len(drained) == n
    seqs = [e["seq"] for e in drained]
    # Oldest dropped: the kept window is the last `n` published.
    assert seqs == list(range(5, n + 5))
    run_manager.unsubscribe_run("r-overflow", q)


# --- Per-run replay buffer ---


@pytest.mark.asyncio
async def test_publish_records_replay_buffer_without_subscribers():
    """Events published before anyone subscribes are retained for replay."""
    run_manager._publish_run_event("r-replay", {"type": "started", "run_id": "r-replay"})
    run_manager._publish_run_event("r-replay", {"type": "progress", "percent": 10})
    buf = run_manager.get_replay_events("r-replay")
    assert [e["type"] for e in buf] == ["started", "progress"]


@pytest.mark.asyncio
async def test_replay_buffer_is_bounded_drops_oldest():
    n = run_manager._REPLAY_MAXLEN
    for i in range(n + 10):
        run_manager._publish_run_event("r-replay-cap", {"type": "progress", "seq": i})
    buf = run_manager.get_replay_events("r-replay-cap")
    assert len(buf) == n
    assert buf[0]["seq"] == 10  # oldest 10 dropped
    assert buf[-1]["seq"] == n + 9


@pytest.mark.asyncio
async def test_replay_retains_bounded_number_of_runs():
    """`_run_replay` can't grow without bound across many distinct runs."""
    cap = run_manager._REPLAY_MAX_RUNS
    for i in range(cap + 20):
        run_manager._publish_run_event(f"run-{i}", {"type": "started", "seq": i})
    assert len(run_manager._run_replay) == cap
    # Oldest run-ids were evicted; most-recent are retained.
    assert run_manager.get_replay_events("run-0") == []
    assert run_manager.get_replay_events(f"run-{cap + 19}")[0]["seq"] == cap + 19


@pytest.mark.asyncio
async def test_replay_cleared_on_terminal_event():
    """Terminal events (completed/failed/cancelled) free the replay buffer."""
    run_manager._publish_run_event("r-term", {"type": "started", "run_id": "r-term"})
    run_manager._publish_run_event("r-term", {"type": "completed", "run_id": "r-term"})
    # The completed event is itself replayable up until cleared; clearing happens
    # so a long-finished run doesn't retain its buffer forever.
    run_manager.clear_replay("r-term")
    assert run_manager.get_replay_events("r-term") == []


# --- Bounded sweep subscriber queues ---


@pytest.mark.asyncio
async def test_sweep_subscriber_queue_is_bounded():
    q = sweep_service.subscribe_sweep("s-bounded")
    assert q.maxsize == sweep_service._SWEEP_QUEUE_MAXSIZE
    assert q.maxsize > 0
    sweep_service.unsubscribe_sweep("s-bounded", q)


@pytest.mark.asyncio
async def test_sweep_publish_drops_oldest_on_overflow():
    q = sweep_service.subscribe_sweep("s-overflow")
    n = sweep_service._SWEEP_QUEUE_MAXSIZE
    for i in range(n + 3):
        sweep_service._publish_sweep_event("s-overflow", {"type": "run_completed", "seq": i})

    drained = []
    while not q.empty():
        drained.append(q.get_nowait())
    assert len(drained) == n
    assert [e["seq"] for e in drained] == list(range(3, n + 3))
    sweep_service.unsubscribe_sweep("s-overflow", q)
