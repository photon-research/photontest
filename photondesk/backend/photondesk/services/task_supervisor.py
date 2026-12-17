"""Application-owned lifecycle for PhotonDesk background work."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
import logging
from typing import Any


logger = logging.getLogger(__name__)


class TaskAdmissionClosedError(RuntimeError):
    """Raised when work is submitted after application shutdown begins."""


class TaskSupervisor:
    def __init__(self) -> None:
        self._accepting = True
        self._tasks: dict[asyncio.Task[Any], Callable[[], object] | None] = {}

    @property
    def accepting(self) -> bool:
        return self._accepting

    @property
    def active_count(self) -> int:
        return len(self._tasks)

    def start(self) -> None:
        if self._tasks:
            raise RuntimeError("cannot restart TaskSupervisor with active work")
        self._accepting = True

    def ensure_accepting(self) -> None:
        if not self._accepting:
            raise TaskAdmissionClosedError("PhotonDesk is shutting down")

    def create_task(
        self,
        coroutine: Coroutine[Any, Any, Any],
        *,
        name: str,
        request_cancel: Callable[[], object] | None = None,
    ) -> asyncio.Task[Any]:
        try:
            self.ensure_accepting()
        except TaskAdmissionClosedError:
            coroutine.close()
            raise
        task = asyncio.create_task(coroutine, name=name)
        self._tasks[task] = request_cancel
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.pop(task, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "PhotonDesk background task %s failed",
                task.get_name(),
                exc_info=(type(error), error, error.__traceback__),
            )

    async def shutdown(self) -> None:
        """Stop admission, request cooperative cancellation, and drain all work."""
        self._accepting = False
        snapshot = list(self._tasks.items())
        for task, request_cancel in snapshot:
            if task.done() or request_cancel is None:
                continue
            try:
                request_cancel()
            except Exception:
                logger.exception(
                    "Cancellation request failed for PhotonDesk task %s",
                    task.get_name(),
                )
        while self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
