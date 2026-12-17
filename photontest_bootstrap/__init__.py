"""Minimal spawn-safe worker bootstrap.

This module deliberately has no photontest import. Process-pool children import the
initializer from here before importing the research package or any numeric library.
"""
from __future__ import annotations

import os

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def pin_numeric_environment() -> None:
    """Pin numeric library controls before importing NumPy/BLAS in a child."""
    for var in _THREAD_ENV_VARS:
        os.environ[var] = "1"
    os.environ["PYTHONHASHSEED"] = "0"


# Read by photontest.engine.setup_scheduler: a pooled worker already runs backtests in
# parallel, so each run's setup defaults to one worker (an explicit max_workers wins).
POOLED_WORKER_ENV = "PHOTONTEST_POOLED_RESEARCH_WORKER"


def _share_rust_threads(workers: int) -> None:
    """Split the CPUs across the pool: the Rust core's thread pool reads this on its first run.
    A lower RAYON_NUM_THREADS the user already set stays in force."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # not available on Windows or macOS
        cpus = os.cpu_count() or 1
    threads = max(1, cpus // max(1, int(workers)))
    current = os.environ.get("RAYON_NUM_THREADS", "")
    if current.isdigit() and int(current) > 0:
        threads = min(threads, int(current))
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    # Divide the Rust reuse cache budget across pool workers unless the user pinned it explicitly.
    if int(workers) > 1 and "PHOTON_RUST_CACHE_GB" not in os.environ:
        os.environ["PHOTON_RUST_CACHE_GB"] = f"{4.0 / max(1, int(workers)):.3g}"


def initialize_research_worker(workers: int | None = None) -> None:
    """Spawn-safe initializer for independent research jobs; ``workers`` is the pool size."""
    pin_numeric_environment()
    os.environ[POOLED_WORKER_ENV] = "1"
    if workers is not None:
        _share_rust_threads(workers)
    try:
        import numba
        numba.set_num_threads(1)
    except Exception:
        pass


def initialize_optimizer_worker(cache_bytes: bytes | None, workers: int | None = None) -> None:
    """Pin first, then unpickle the optimizer cache after numeric imports are safe."""
    initialize_research_worker(workers)
    # Pickle decoding of a plain SharedDataCache payload does not import photontest or BLAS. The
    # unpickle therefore stays after the child has applied the numeric-thread policy.
    import pickle
    cache = pickle.loads(cache_bytes) if cache_bytes is not None else None
    from photontest.research import optimizer
    optimizer._CACHE = cache
