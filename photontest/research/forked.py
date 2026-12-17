"""Run independent jobs on data loaded once, in forked worker processes (Linux).

A research batch loads one data set (gigabytes) and runs many variants on it. Forking after the load lets every
worker read the same pages instead of loading its own copy; a page is copied only when a process writes to it.
Each worker keeps its own Rust-core reuse cache across the jobs it runs, and gets an equal share of the cores
for its Rust threads.

The Rust core's thread pool must not exist when the process forks (a forked child gets only the forking thread,
and a pool that thinks its threads exist would wait for them forever), so ``map_forked`` refuses to fork after a
Rust-core run in this process. Run the parent's backtests after the pool, or in a worker.

A worker that dies without a reply (a crash in native code, a segfault, an out-of-memory kill) fails the run with
the job named; ``multiprocessing.Pool`` would replace the worker, lose the job and wait for it forever.
"""
from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

J = TypeVar("J")
R = TypeVar("R")

_WORK: Callable[[Any], Any] | None = None


def _share_cores(threads: int, processes: int) -> None:
    # Each worker's Rust thread pool starts on its first run and reads this; W workers then use the cores once.
    import os
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    # Share the default 4 GB Rust reuse cache across forked workers unless the user explicitly pinned it.
    if processes > 1 and "PHOTON_RUST_CACHE_GB" not in os.environ:
        os.environ["PHOTON_RUST_CACHE_GB"] = f"{4.0 / processes:.3g}"


def _call(job: Any) -> Any:
    assert _WORK is not None
    return _WORK(job)


def map_forked(work: Callable[[J], R], jobs: Sequence[J], workers: int) -> list[R]:
    """``[work(job) for job in jobs]``, in up to ``workers`` forked processes; results keep the jobs' order.

    ``work`` may be a closure over the loaded data (the children inherit it); jobs and results cross processes
    pickled, so keep them small (for example, write outputs to files and return a summary). One worker, or one
    job, runs in this process.
    """
    jobs = list(jobs)
    if workers <= 1 or len(jobs) <= 1:
        return [work(job) for job in jobs]
    from photontest.engine.rust import spec

    if spec.core_called():
        raise RuntimeError("map_forked must run before any Rust-core backtest in this process "
                           "(the core's thread pool cannot be forked)")
    global _WORK
    _WORK = work
    try:
        import gc
        import os
        processes = min(workers, len(jobs))
        threads = max(1, len(os.sched_getaffinity(0)) // processes)
        # Freeze live parent objects before fork() so GC traversal in workers does not dirty CoW pages.
        gc.collect()
        gc.freeze()
        with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("fork"),
                                 initializer=_share_cores, initargs=(threads, processes)) as pool:
            futures = [pool.submit(_call, job) for job in jobs]
            results = []
            for k, future in enumerate(futures):
                try:
                    results.append(future.result())
                except BrokenProcessPool as exc:
                    raise RuntimeError(
                        f"map_forked: job {k} ({jobs[k]!r:.200}) or a job running beside it stopped because a worker "
                        "process died without a reply (a crash in native code, a segfault or an out-of-memory kill); "
                        "run that job alone in this process to see its error") from exc
            return results
    finally:
        _WORK = None
