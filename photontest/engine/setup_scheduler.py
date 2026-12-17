"""Setup on many cores: one bounded thread pool for independent preparation tasks.

Indicator builds, strategy-clock expressions and their broadcasts are independent
tasks. Each task returns (or writes) only its own output, and ``run`` hands the
results back in task order, so outputs never depend on scheduling. With one worker
the tasks run in order in the calling thread: the serial path is the same code.

Memory: every task carries an estimate of its footprint (outputs plus temporaries,
from shapes and dtypes). A task starts only while the running tasks' estimates plus
its own stay within the budget; a task larger than the budget runs alone. The
budget is a share (``setup_memory_fraction``) of the memory available when a batch
of tasks starts, so it shrinks as the run's own matrices fill memory.

Settings (engine options): ``parallel_indicators`` (default True; False means one
worker), ``max_workers`` (default: up to four physical cores; one inside a pooled
research worker process, which already runs backtests in parallel) and
``setup_memory_fraction`` (default 0.5). A task that itself calls ``run`` runs its
tasks serially in its own thread.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Iterable, Iterator, Mapping

import numpy as np

DEFAULT_SETUP_MEMORY_FRACTION = 0.5
# Set by photontest_bootstrap.initialize_research_worker in pooled worker processes.
POOLED_WORKER_ENV = "PHOTONTEST_POOLED_RESEARCH_WORKER"


@dataclass(frozen=True)
class SetupTask:
    """One independent unit of setup work and its estimated footprint in bytes."""

    run: Callable[[], Any]
    nbytes: int = 0


class SetupScheduler:
    """A bounded thread pool admitting tasks in order within a memory budget."""

    def __init__(
        self, workers: int = 1, memory_budget: int | None = None, memory_fraction: float | None = None,
    ) -> None:
        """``memory_budget`` fixes the budget in bytes; ``memory_fraction`` sets it per
        batch to that share of the memory then available (no limit when unknown)."""
        self.workers = max(1, int(workers))
        self.memory_budget = None if memory_budget is None else max(0, int(memory_budget))
        self.memory_fraction = memory_fraction
        self._pool: ThreadPoolExecutor | None = None
        self._state = threading.Condition()
        self._running = 0
        self._in_use = 0
        self.peak_in_use = 0  # largest admitted estimate sum, for tests and reports

    def run(self, tasks: Iterable[SetupTask]) -> list[Any]:
        """Run the tasks and return their results in task order.

        Serial with one worker or inside another task. Otherwise the first failing
        task in task order raises, after the tasks already started have finished.
        """
        pending = list(tasks)
        if self.workers == 1 or len(pending) <= 1 or _INSIDE_TASK.active:
            results = []
            for index, task in enumerate(pending):
                pending[index] = None  # release the task's inputs once it has run
                results.append(task.run())
            return results
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="photontest-setup")
        budget = self.memory_budget
        if self.memory_fraction is not None:
            available = available_memory()
            budget = None if available is None else int(self.memory_fraction * available)
        # Worker threads handle floating-point errors as the calling thread does.
        errstate = np.geterr()
        errcall = np.geterrcall()
        futures = []
        failed = threading.Event()
        for index, task in enumerate(pending):
            pending[index] = None
            need = max(0, int(task.nbytes))
            with self._state:
                while self._running and (
                    self._running >= self.workers
                    or (budget is not None and self._in_use + need > budget)
                ):
                    self._state.wait()
                if failed.is_set():
                    break
                self._running += 1
                self._in_use += need
                self.peak_in_use = max(self.peak_in_use, self._in_use)
            futures.append(self._pool.submit(self._call, task.run, need, failed, errstate, errcall))
            del task
        # Every started task finishes; the first failure in task order is raised.
        errors = [future.exception() for future in futures]
        error = next((exc for exc in errors if exc is not None), None)
        if error is not None:
            raise error
        return [future.result() for future in futures]

    def _call(
        self, run: Callable[[], Any], need: int, failed: threading.Event, errstate: dict[str, str],
        errcall: Any,
    ) -> Any:
        _INSIDE_TASK.active = True
        done = False
        try:
            with np.errstate(**errstate, call=errcall):
                result = run()
            done = True
            return result
        finally:
            if not done:
                failed.set()
            _INSIDE_TASK.active = False
            with self._state:
                self._running -= 1
                self._in_use -= need
                self._state.notify_all()

    def column_blocks(self, columns: int) -> list[slice]:
        """Split ``columns`` (or rows) into contiguous blocks, one when serial. Four blocks
        per worker let faster cores take more of them (this laptop mixes core types)."""
        count = 1 if self.workers == 1 or _INSIDE_TASK.active else max(1, min(4 * self.workers, int(columns)))
        edges = np.linspace(0, int(columns), count + 1).astype(int)
        return [slice(int(edges[i]), int(edges[i + 1])) for i in range(count)]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


class _InsideTask(threading.local):
    active = False


_INSIDE_TASK = _InsideTask()
_SERIAL = SetupScheduler(1)
_CURRENT: ContextVar[SetupScheduler | None] = ContextVar("photontest_setup_scheduler", default=None)


def current_scheduler() -> SetupScheduler:
    """The scheduler of the active setup, or a serial one outside a run."""
    return _CURRENT.get() or _SERIAL


def run_tasks(tasks: Iterable[SetupTask]) -> list[Any]:
    return current_scheduler().run(tasks)


@contextmanager
def use_scheduler(scheduler: SetupScheduler) -> Iterator[SetupScheduler]:
    """Make ``scheduler`` the active one for this context and close it afterwards."""
    token = _CURRENT.set(scheduler)
    try:
        yield scheduler
    finally:
        _CURRENT.reset(token)
        scheduler.close()


def matrix_bytes(shape: tuple[int, ...], dtype: Any = np.float64, count: float = 1) -> int:
    """Estimated bytes of ``count`` arrays of ``shape`` and ``dtype``."""
    return int(count * int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize)


def take_rows(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``values[rows]`` for a 1-D row index, copied in row blocks (setup tasks)."""
    rows = np.asarray(rows)
    scheduler = current_scheduler()
    blocks = scheduler.column_blocks(len(rows))
    if len(blocks) == 1:
        return values[rows]
    out = np.empty((len(rows), *values.shape[1:]), dtype=values.dtype)

    def copy(block: slice) -> None:
        out[block] = values[rows[block]]

    scheduler.run([SetupTask(partial(copy, block), nbytes=2 * out[block].nbytes) for block in blocks])
    return out


def physical_cores() -> int:
    """Physical cores available to this process (logical CPUs when unknown)."""
    try:
        logical = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        logical = os.cpu_count() or 1
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
    except ImportError:  # psutil is optional
        physical = None
    if not physical:
        try:
            cores = set()
            base = "/sys/devices/system/cpu"
            for name in os.listdir(base):
                path = os.path.join(base, name, "topology", "core_cpus_list")
                if name.startswith("cpu") and name[3:].isdigit() and os.path.exists(path):
                    with open(path, encoding="ascii") as handle:
                        cores.add(handle.read().strip())
            physical = len(cores) or None
        except OSError:
            physical = None
    return max(1, min(logical, physical or logical))


def available_memory() -> int | None:
    """Memory available to new allocations now, in bytes (None when unknown)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except ImportError:  # psutil is optional
        return None


def setup_options(options: Mapping[str, Any] | None) -> tuple[bool, int | None, float]:
    """Validated ``(parallel_indicators, max_workers, setup_memory_fraction)``."""
    opts = options or {}
    parallel = opts.get("parallel_indicators", True)
    if not isinstance(parallel, (bool, np.bool_)):
        raise ValueError("options['parallel_indicators'] must be a bool")
    max_workers = opts.get("max_workers")
    if max_workers is not None and (
        isinstance(max_workers, (bool, np.bool_))
        or not isinstance(max_workers, (int, np.integer))
        or max_workers < 1
    ):
        raise ValueError("options['max_workers'] must be None or an integer >= 1")
    fraction = opts.get("setup_memory_fraction", DEFAULT_SETUP_MEMORY_FRACTION)
    if (
        isinstance(fraction, (bool, np.bool_))
        or not isinstance(fraction, (int, float, np.integer, np.floating))
        or not 0 < float(fraction) <= 1
    ):
        raise ValueError("options['setup_memory_fraction'] must be a number in (0, 1]")
    return bool(parallel), None if max_workers is None else int(max_workers), float(fraction)


def setup_scheduler(options: Mapping[str, Any] | None) -> SetupScheduler:
    """Build the scheduler the engine options ask for (defaults in the module docstring)."""
    parallel, max_workers, fraction = setup_options(options)
    if not parallel:
        workers = 1
    elif max_workers is not None:
        workers = max_workers
    elif os.environ.get(POOLED_WORKER_ENV):
        workers = 1
    else:
        workers = min(physical_cores(), 4)
    return SetupScheduler(workers, memory_fraction=None if workers == 1 else fraction)


__all__ = [
    "DEFAULT_SETUP_MEMORY_FRACTION",
    "SetupScheduler",
    "SetupTask",
    "available_memory",
    "current_scheduler",
    "matrix_bytes",
    "physical_cores",
    "run_tasks",
    "setup_options",
    "setup_scheduler",
    "take_rows",
    "use_scheduler",
]
