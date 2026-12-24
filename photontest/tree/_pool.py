# SPDX-License-Identifier: MIT
"""Parallel leaves of a weights fold (run and portfolio option ``fold_workers``; ``photontest.tree._book._fold``).

Before the walk the parent forks the workers and submits every leaf in walk order. Its serial walk takes each leaf's
frame where it would have computed it and runs the combiners, overlays, holds, script parts and event overlays
itself, so a parallel fold gives the serial fold's numbers. A worker computes leaves only, on the bars the parent
loaded before the fork (shared copy-on-write; nothing is sent to it but the leaf's number). A leaf that raises in a
worker is computed again by the parent, which then raises (or holds) as the serial fold does. The first dead worker
or stalled leaf (``STALL_SECONDS``) stops the pool, and the fold finishes serially with one warning; the process's
later folds then run serially at once (``BROKEN``). Workers are
forked only on Linux with the fork start method; elsewhere the fold is serial (one log line).

Fork safety: a worker runs with default signal handling, is killed when the thread that forked it dies
(``PR_SET_PDEATHSIG``), is the first process the kernel kills when memory runs out, never returns into the parent's
code (``os._exit``), and is killed when the fold ends, when the pool stops, and at a live step's bound (``stop``).
"""
from __future__ import annotations

import gc
import logging
import multiprocessing
import os
import select
import signal
import struct
import sys
import threading
import time
import warnings
from typing import Any, Callable, Hashable, Sequence

import numpy as np

_LOGGER = logging.getLogger(__name__)
#: A submitted leaf still running after this many seconds stalls the pool: it stops and the fold goes on serially.
STALL_SECONDS = 120.0
#: Leaves per worker submitted beyond the one the parent takes next (bounds the finished frames the parent holds). Enough
#: that a worker goes on while the parent waits for a slow leaf early in the walk or runs its own combiners and overlays.
AHEAD = 8
_TASK = struct.Struct("<q")  # the leaf's number
_RESULT = struct.Struct("<qqqq")  # the leaf's number, status (0 C order, 2 Fortran order, 1 raised), rows, columns
_POOLS: dict[int, "LeafPool"] = {}  # the running pools, by the thread that forked them
_POOLS_LOCK = threading.Lock()
_NOTED = False
#: Why a pool of this process stopped (a dead worker or a stalled leaf): from then on every fold of the process is
#: serial at once, so a leaf that hangs in a worker costs its stall time once, not in every fold.
BROKEN: str | None = None
_SAID_BROKEN = False


def can_fork() -> bool:
    """Linux with the fork start method (the default there before Python 3.14)."""
    method = multiprocessing.get_start_method(allow_none=True) or multiprocessing.get_all_start_methods()[0]
    return sys.platform.startswith("linux") and method == "fork"


def start(jobs: Sequence[tuple[Hashable, Callable[[], np.ndarray]]], workers: int) -> LeafPool | None:
    """A pool computing ``jobs`` ((key, leaf) in walk order; a leaf returns its frame's values), or None for a serial
    fold: one worker or fewer than two leaves, or no fork here (one log line per process)."""
    global _NOTED, _SAID_BROKEN
    workers = min(int(workers), len(jobs))
    if workers < 2:
        return None
    if BROKEN is not None:
        if not _SAID_BROKEN:
            _SAID_BROKEN = True
            _LOGGER.warning("weights_fold_serial: folds in this process run serially from now on (%s)", BROKEN)
        return None
    if not can_fork():
        if not _NOTED:
            _NOTED = True
            _LOGGER.info("fold_workers: the weights fold runs serially here (parallel leaves need Linux with the "
                         "fork start method)")
        return None
    return LeafPool(jobs, workers)


def stop(thread: int | None) -> None:
    """A live step's bound passed: kill the pool the thread ``thread`` forked; its fold takes no more leaves (each
    raises) and ends soon. Nothing when that thread runs no pool."""
    with _POOLS_LOCK:
        pool = _POOLS.get(thread) if thread is not None else None
    if pool is not None:
        pool.stop()


def _read_exact(fd: int, size: int) -> bytearray | None:
    """``size`` bytes from ``fd``, or None at its end."""
    buffer = bytearray(size)
    view, got = memoryview(buffer), 0
    while got < size:
        count = os.readv(fd, [view[got:]])
        if count == 0:
            return None
        got += count
    return buffer


def _write_all(fd: int, data: Any) -> None:
    view = memoryview(data).cast("B")
    while len(view):
        view = view[os.write(fd, view):]


def _death_signal(parent: int) -> Callable[[], None] | None:
    """Arms SIGKILL in the worker for when the thread that forked it dies (Linux ``PR_SET_PDEATHSIG``)."""
    try:
        import ctypes

        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None

    def arm() -> None:
        if prctl(1, signal.SIGKILL) != 0 or os.getppid() != parent:
            os._exit(1)

    return arm


def _work(jobs: Sequence[Callable[[], np.ndarray]], task: int, result: int, others: Sequence[int],
          arm: Callable[[], None] | None) -> None:
    """A worker's life: leaves by number until the task pipe ends, then ``os._exit`` (never returns)."""
    code = 0
    try:
        for fd in others:
            try:
                os.close(fd)
            except OSError:
                pass
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, signal.SIG_DFL)
        try:  # out of memory, the kernel kills a worker first (the fold then finishes serially), never the parent
            with open("/proc/self/oom_score_adj", "w") as handle:
                handle.write("1000")
        except OSError:
            pass
        if arm is not None:
            arm()
        while True:
            raw = _read_exact(task, _TASK.size)
            if raw is None:
                break
            (number,) = _TASK.unpack(raw)
            try:
                values = np.asarray(jobs[number](), dtype=np.float64)
                fortran = bool(values.flags.f_contiguous and not values.flags.c_contiguous)
                # sent in its own memory order, so the parent's frame has the serial frame's layout
                body = np.ascontiguousarray(values.T if fortran else values)
                head = _RESULT.pack(number, 2 if fortran else 0, *values.shape)
            except BaseException:
                body, head = b"", _RESULT.pack(number, 1, 0, 0)
            _write_all(result, head)
            _write_all(result, body)
    except BaseException:
        code = 1
    finally:
        os._exit(code)


class LeafPool:
    """Forked workers computing a fold's leaves (see the module); ``take`` in walk order, ``close`` at fold end."""

    def __init__(self, jobs: Sequence[tuple[Hashable, Callable[[], np.ndarray]]], workers: int) -> None:
        self._keys = {key: number for number, (key, _job) in enumerate(jobs)}
        self._count = len(jobs)
        self._ahead = workers * (AHEAD + 1)
        self._limit = self._ahead  # leaves below this number may be submitted
        self._next = 0  # the next leaf to submit
        self._done: dict[int, tuple[int, int, int, bytearray | None]] = {}
        self._running: dict[int, tuple[int, float]] = {}  # leaf -> (worker's result pipe, submitted at)
        self._idle: list[int] = []  # the result pipes of the workers without a leaf
        self._tasks: dict[int, int] = {}  # result pipe -> the worker's task pipe
        self._pids: dict[int, int] = {}  # result pipe -> pid
        self._cond = threading.Condition()
        self._stopped = False  # stopped at a live step's bound: take raises
        self._closed = False
        self.broken: str | None = None  # why the pool stopped (the fold went on serially)
        parent, held = os.getpid(), []
        arm = _death_signal(parent)
        callables = [job for _key, job in jobs]
        gc.freeze()  # the parent's objects stay out of the workers' collections (their pages stay shared)
        try:
            for _ in range(workers):
                task_read, task_write = os.pipe()
                result_read, result_write = os.pipe()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)  # fork with other threads alive
                        pid = os.fork()
                except OSError:
                    for fd in (task_read, task_write, result_read, result_write):
                        os.close(fd)
                    raise
                if pid == 0:
                    _work(callables, task_read, result_write, [*held, task_write, result_read], arm)
                os.close(task_read)
                os.close(result_write)
                held += [task_write, result_read]
                self._tasks[result_read], self._pids[result_read] = task_write, pid
                self._idle.append(result_read)
        except OSError as exc:  # no memory or process slot: the workers that started serve the fold
            if not self._pids:
                with self._cond:
                    self._fail(f"no fold worker could start: {exc}")
        finally:
            gc.unfreeze()
        self._owner = threading.get_ident()
        with _POOLS_LOCK:
            _POOLS[self._owner] = self
        self._reader = threading.Thread(target=self._read, name="weights-fold-pool", daemon=True)
        self._reader.start()
        with self._cond:
            self._submit()

    def _submit(self) -> None:
        """Give idle workers the next leaves (the lock is held)."""
        while self._idle and self._next < min(self._count, self._limit) and self.broken is None:
            fd = self._idle.pop()
            try:
                os.write(self._tasks[fd], _TASK.pack(self._next))
            except OSError as exc:
                self._fail(f"a fold worker died ({exc})")
                return
            self._running[self._next] = (fd, time.monotonic())
            self._next += 1

    def _fail(self, why: str) -> None:
        """Stop the pool: the fold goes on serially (one warning; the lock is held), and so do the process's later
        folds (``BROKEN``)."""
        global BROKEN
        if self.broken is None:
            self.broken = why
            BROKEN = BROKEN or why
            _LOGGER.warning("weights_fold_serial: %s; the fold finishes serially", why)
        self._kill()
        self._cond.notify_all()

    def _kill(self) -> None:
        for pid in self._pids.values():
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def _read(self) -> None:
        """The reader thread: each finished leaf into ``_done``, its worker's next leaf, a dead worker noticed."""
        open_ = set(self._pids)
        while open_ and not self._closed:
            try:
                ready, _, _ = select.select(list(open_), [], [], 0.5)
            except (OSError, ValueError):
                return
            for fd in ready:
                head = _read_exact(fd, _RESULT.size)
                number, status, rows, columns = _RESULT.unpack(head) if head is not None else (-1, 1, 0, 0)
                body = _read_exact(fd, rows * columns * 8) if head is not None and status != 1 else None
                with self._cond:
                    if head is None or (status != 1 and body is None):
                        open_.discard(fd)
                        if not (self._closed or self._stopped):
                            self._fail("a fold worker died")
                        continue
                    self._done[number] = (status, rows, columns, body)
                    self._running.pop(number, None)
                    self._idle.append(fd)
                    self._submit()
                    self._cond.notify_all()

    def take(self, key: Hashable) -> np.ndarray | None:
        """The values of the leaf ``key`` from its worker, or None: the parent computes it (it raised there, it was
        not submitted, or the pool stopped). Raises once the pool was stopped at a live step's bound."""
        number = self._keys.get(key)
        with self._cond:
            if self._stopped:
                raise RuntimeError("the weights fold stopped at its live step's bound")
            if number is None or self.broken is not None:
                return None
            for passed in [item for item in self._done if item < number]:
                del self._done[passed]  # a leaf the walk skipped (its node failed first)
            self._limit = max(self._limit, number + self._ahead)
            self._submit()
            while number not in self._done:
                if self._stopped:
                    raise RuntimeError("the weights fold stopped at its live step's bound")
                if self.broken is not None:
                    return None
                now = time.monotonic()
                if any(now - started > STALL_SECONDS for _fd, started in self._running.values()):
                    self._fail(f"a leaf ran longer than {STALL_SECONDS:g} s in a fold worker")
                    return None
                self._cond.wait(0.1)
            status, rows, columns, body = self._done.pop(number)
        if status == 1:
            return None
        values = np.frombuffer(body, dtype=np.float64)
        return values.reshape(columns, rows).T if status == 2 else values.reshape(rows, columns)

    def stop(self) -> None:
        """Kill the workers; the fold takes no more leaves (``take`` raises)."""
        with self._cond:
            self._stopped = True
            self._kill()
            self._cond.notify_all()

    def close(self) -> None:
        """The fold ended: kill and reap the workers, end the reader thread."""
        with self._cond:
            self._closed = True
            self._kill()
            self._cond.notify_all()
        for pid in self._pids.values():
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
        self._reader.join(5.0)
        for result, task in self._tasks.items():
            for fd in (result, task):
                try:
                    os.close(fd)
                except OSError:
                    pass
        with _POOLS_LOCK:
            if _POOLS.get(self._owner) is self:
                del _POOLS[self._owner]
