from __future__ import annotations

import asyncio
from pathlib import Path
import threading

import pytest

from photondesk.services.task_supervisor import (
    TaskAdmissionClosedError,
    TaskSupervisor,
)

BACKEND = Path(__file__).resolve().parents[1] / "photondesk"


@pytest.mark.asyncio
async def test_shutdown_requests_cancel_and_waits_before_store_close() -> None:
    supervisor = TaskSupervisor()
    started = threading.Event()
    release = threading.Event()
    cancel_requested = threading.Event()
    worker_finished = threading.Event()
    store = {"closed": False}

    def native_worker() -> None:
        started.set()
        release.wait(timeout=5)
        assert store["closed"] is False
        worker_finished.set()

    supervisor.create_task(
        asyncio.to_thread(native_worker),
        name="test-native-worker",
        request_cancel=cancel_requested.set,
    )
    await asyncio.to_thread(started.wait, 2)

    shutdown = asyncio.create_task(supervisor.shutdown())
    await asyncio.to_thread(cancel_requested.wait, 2)
    assert shutdown.done() is False

    release.set()
    await shutdown
    store["closed"] = True

    assert worker_finished.is_set()
    assert supervisor.active_count == 0
    assert supervisor.accepting is False


@pytest.mark.asyncio
async def test_shutdown_closes_admission_without_leaking_coroutine() -> None:
    supervisor = TaskSupervisor()
    await supervisor.shutdown()

    async def no_op() -> None:
        return None

    with pytest.raises(TaskAdmissionClosedError, match="shutting down"):
        supervisor.create_task(no_op(), name="rejected")


def test_all_detached_job_families_route_through_application_supervisor() -> None:
    sources = {
        relative: (BACKEND / relative).read_text(encoding="utf-8")
        for relative in (
            "services/run_manager.py",
            "routes/sweeps.py",
            "routes/optimize.py",
            "routes/analysis.py",
        )
    }
    assert "self._task_supervisor.create_task" in sources["services/run_manager.py"]
    for relative in ("routes/sweeps.py", "routes/optimize.py", "routes/analysis.py"):
        assert "supervisor.create_task" in sources[relative]
        assert "get_event_loop().create_task" not in sources[relative]
    assert "request_cancel=lambda: wf.cancel_job(job_id)" in sources["routes/analysis.py"]

    main = (BACKEND / "main.py").read_text(encoding="utf-8")
    assert main.index("await _task_supervisor.shutdown()") < main.index(
        "session_conn.close()"
    )
