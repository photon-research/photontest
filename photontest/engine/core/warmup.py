"""``photontest warmup``: compile the bar core once, after install or deploy.

The first core run of a new install compiles the kernel into the numba cache (minutes,
several hundred MB); later processes load it in seconds. This runs a few small seeded
corpus portfolios through the public ``run_backtest`` path with the core on, so that
compile happens here instead of in the first real run. Every core-eligible corpus case
packs to the same numba types (daily and intraday bars, shared and separate cash, every
feature flag), so the kernel has one specialization; the cases differ to also compile
the helpers real runs reach outside the kernel.

The cache is numba's own: ``NUMBA_CACHE_DIR`` when set, otherwise numba's default
location. Numba silently writes elsewhere when ``NUMBA_CACHE_DIR`` is not writable, so
warmup checks the location, then runs the cases again in a new process, and once more if
that one still compiled something; the last must compile nothing. Numba also keys its cache on the CPU features LLVM reports,
and the cores of a hybrid CPU can differ (an Intel Core Ultra's low-power cores lack
``wbnoinvd``): a process that starts on the other kind of core would compile everything
again, so warmup compiles and checks once per distinct feature set. A repeat call on a
warm cache only loads it.
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import subprocess
import sys
import time
import warnings
from threading import Lock
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.core import corpus


def _indicator_case(options: dict[str, Any]) -> tuple[Any, ...]:
    """Hourly bars with an hourly and a daily-clock strategy reading the numba-backed
    indicators real scripts use (Wilder ADX/ATR/RSI, CCI, EMA, PercentRank, Highest/Lowest).
    Some helpers get other numba types (read-only or strided arrays) when setup runs on one
    worker, as on a one-CPU process, so the case runs both ways."""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2024-01-02", periods=60)
    index = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in days for hour in range(10, 17)])
    frame = corpus._frame(rng, index, 6, gaps=False, nan_fields=False)
    frame.attrs.update(timeframe="1h", bar_label="end")
    hourly = AdvancedStrategy(
        name="hourly", side="long", entry_setup="ADX(10) > 15 and RSI(3) < 40 and CCI(14) < 50",
        setup_score="PercentRank(C, 20)", exit_rule="BarsHeld >= 5 or C > EMA(C, 10)",
        exit_stop="Lowest(L, 8) - ATR(14)", max_positions=3, qty_type="percent", quantity=0.2)
    daily = AdvancedStrategy(
        name="daily", side="short", decision_timeframe="1d",
        entry_setup="C < Lowest(L, 5)[1] and ATR(3) > 0", exit_rule="BarsHeld >= 3 or C > Highest(H, 5)",
        max_positions=2, qty_type="percent", quantity=0.1)
    return [hourly, daily], frame, dict(options), 100_000.0


# (label, case builder, bar_core): small portfolios, about a second each once compiled.
# The last three run the Python bar loop, which a program the core refuses falls back to;
# its allocators are called from Python with other numba types than in the kernel.
CASES: tuple[tuple[str, Callable[[], tuple[Any, ...]], str], ...] = (
    ("daily bars", lambda: corpus.subset_a_case(0), "auto"),
    ("hourly bars", lambda: corpus.subset_a_case(3), "auto"),
    ("30-minute bars, per-symbol sessions", lambda: corpus.hetero_session_case(0), "auto"),
    ("separate strategy cash", lambda: corpus.shared_cash_case(0), "auto"),
    ("target weights", lambda: corpus.target_case(0), "auto"),
    ("account ledger", lambda: corpus.ledger_case(0), "auto"),
    ("indicators, hourly with a daily clock", lambda: _indicator_case({}), "auto"),
    ("indicators, one setup worker", lambda: _indicator_case({"max_workers": 1}), "auto"),
    ("data value file input", lambda: corpus.data_input_close_case(0), "auto"),
    ("Python bar loop, RealTest Turns", lambda: corpus.subset_a_case(0), "off"),
    ("Python bar loop, sequential selection", lambda: _selector("sequential"), "off"),
    ("Python bar loop, global selection", lambda: _selector("global"), "off"),
)

_LOAD_LOCK = Lock()
_LIVE_CORE_LOADED = False


def load_live_core() -> None:
    """Load native code before activating a restored compiled-core session.

    A Python checkpoint cannot contain process-local machine code. Use the
    existing small warm-up portfolios rather than rerunning saved history.
    """
    global _LIVE_CORE_LOADED
    with _LOAD_LOCK:
        if _LIVE_CORE_LOADED:
            return
        for label, build, bar_core in CASES:
            if bar_core != "auto":
                continue
            path = _run_case(build, bar_core)
            if path != "core":
                logging.getLogger(__name__).warning(
                    "live core warm-up: %s fell back to %s", label, path or "loop")
        _LIVE_CORE_LOADED = True


def is_prepared() -> bool:
    """Whether numba's cache holds this version's bar kernel for this computer's CPU. True also when numba cannot say."""
    try:
        from photontest.engine.core.kernel import run_bars

        magic = run_bars.targetctx.codegen().magic_tuple()
        return any(key[1] == magic for key in run_bars._cache._cache_file._load_index())
    except (ImportError, AttributeError, TypeError, ValueError, LookupError, OSError, EOFError, pickle.UnpicklingError):
        # numba's own internals or a damaged cache file: without them nothing is promised
        logging.getLogger(__name__).debug("cannot read numba's cache index", exc_info=True)
        return True


def _selector(mode: str) -> tuple[Any, ...]:
    strategies, frame, options, capital = corpus.subset_a_case(0)
    options = {key: value for key, value in options.items() if key != "rt_selection_mode"}  # Turns needs realtest
    return strategies, frame, dict(options, selector_mode=mode), capital


def _compile_stats() -> tuple[list[str], list[str]]:
    """(compiled, loaded from the cache) in this process: every cached numba function of
    every loaded module, by qualified name."""
    from numba.core.dispatcher import Dispatcher

    found: dict[str, Any] = {}
    for module in list(sys.modules.values()):
        for value in list(getattr(module, "__dict__", {}).values()):
            if isinstance(value, Dispatcher) and value.stats.cache_path is not None:
                found[f"{value.py_func.__module__}.{value.__name__}"] = value.stats
    compiled = sorted(name for name, stats in found.items() if sum(stats.cache_misses.values()))
    loaded = sorted(name for name, stats in found.items()
                    if name not in compiled and sum(stats.cache_hits.values()))
    return compiled, loaded


def _run_case(build: Callable[[], tuple[Any, ...]], bar_core: str = "auto") -> str | None:
    """Run one case; return its core path ("core", the loop's reason, or None with the core
    off)."""
    import photontest.engine.run as run_module
    from photontest.engine.session import StepSession

    strategies, frame, options, capital = build()
    # Observe through the session's context, without a process-global monkeypatch
    # that could capture another deployment's concurrent simulation.
    session = StepSession(lambda end: run_module.run_backtest(
        strategies, frame, capital, dict(options, bar_core=bar_core)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return session.advance().core_path


def _run_cases(out: Callable[[str], None]) -> int:
    status = 0
    for label, build, bar_core in CASES:
        started = time.perf_counter()
        path = _run_case(build, bar_core)
        out(f"  {label:<38} {time.perf_counter() - started:7.1f} s  {path or 'loop'}")
        if path != ("core" if bar_core == "auto" else None):
            out(f"warmup failed: {label!r} did not run "
                f"{'in the core' if bar_core == 'auto' else 'on the loop'}")
            status = 1
    return status


def warmup(out: Callable[[str], None] = print) -> int:
    """Compile (or load) the core, print what compiled, the time and the cache location,
    and check that a new process loads it all. Returns 0, or 1 on any failure."""
    from numba import config

    from photontest.engine.core.kernel import run_bars

    kernel_cache = run_bars.stats.cache_path  # numba picks the location when it imports
    where = f"NUMBA_CACHE_DIR={config.CACHE_DIR}" if config.CACHE_DIR else "numba's default location"
    out(f"numba cache: {where}; the kernel's files go to {kernel_cache}")
    if config.CACHE_DIR and not Path(kernel_cache).resolve().is_relative_to(
            Path(config.CACHE_DIR).resolve()):
        out(f"cache failure: NUMBA_CACHE_DIR={config.CACHE_DIR} is not usable (not writable?); "
            f"numba would use {kernel_cache} instead")
        return 1
    started = time.perf_counter()
    status = _run_cases(out)
    compiled, loaded = _compile_stats()
    out(f"compiled {len(compiled)} numba functions, loaded {len(loaded)} from the cache, "
        f"in {time.perf_counter() - started:.1f} s")
    for module, count in sorted(Counter(name.rsplit(".", 1)[0] for name in compiled).items()):
        out(f"  {module}: {count} compiled")
    if status:
        return status
    groups = _cpu_feature_groups()
    if len(groups) > 1:
        out(f"this CPU's cores report {len(groups)} different feature sets (first CPUs "
            f"{', '.join(str(cpu) for cpu in groups.values())}); numba keys its cache on them, "
            "so warmup compiles and checks once per set")
    # A new process can still compile: on the other kind of core, or for a prep-side helper
    # whose array types depend on how setup ran. What it compiles is added to the cache, so
    # a second new process must then compile nothing.
    for cpu in (list(groups.values()) if len(groups) > 1 else [None]):
        on = "" if cpu is None else f" on CPU {cpu}"
        for _ in range(2):
            started = time.perf_counter()
            child = _check_in_new_process(cpu)
            if not child.returncode:
                out(f"checked: a new process{on} loads everything from the cache")
                break
            first = (child.stdout or child.stderr or "failed").strip().splitlines()[0]
            out(f"a new process{on}: {first} ({time.perf_counter() - started:.1f} s)")
        else:
            out(f"cache failure: a new process{on} still had to compile, so later runs would too:")
            for line in (child.stdout + child.stderr).strip().splitlines()[-12:]:
                out(f"  {line}")
            return 1
    return 0


def _cpu_feature_groups() -> dict[tuple[str, str], int]:
    """The first CPU of each distinct (CPU name, features) LLVM reports, which numba keys its
    cache on; empty when numba's CPU is fixed by configuration or affinity is unavailable."""
    from llvmlite import binding as ll
    from numba import config
    from numba.core.codegen import get_host_cpu_features

    if config.CPU_NAME or config.CPU_FEATURES or not hasattr(os, "sched_setaffinity"):
        return {}
    cpus = os.sched_getaffinity(0)
    groups: dict[tuple[str, str], int] = {}
    try:
        for cpu in sorted(cpus):
            os.sched_setaffinity(0, {cpu})
            groups.setdefault((ll.get_host_cpu_name(), get_host_cpu_features()), cpu)
    finally:
        os.sched_setaffinity(0, cpus)
    return groups


def _check_in_new_process(cpu: int | None) -> subprocess.CompletedProcess:
    """``warmup --check`` in a new process that starts pinned to ``cpu`` when given; it
    unpins itself once numba has read that core's features, so it compiles on every core."""
    command = [sys.executable, "-m", "photontest.engine.core.warmup", "--check"]
    if cpu is not None:
        command += ["--affinity", ",".join(str(c) for c in sorted(os.sched_getaffinity(0)))]
    return subprocess.run(
        command, capture_output=True, text=True,
        preexec_fn=None if cpu is None else (lambda: os.sched_setaffinity(0, {cpu})))


def check(out: Callable[[str], None] = print) -> int:
    """Run the cases and fail (1) if anything had to compile: the cache is cold or unusable."""
    status = _run_cases(lambda line: None)
    compiled, loaded = _compile_stats()
    out(f"compiled {len(compiled)} numba functions, loaded {len(loaded)} from the cache")
    for name in compiled[:20]:
        out(f"  compiled {name}")
    return 1 if compiled else status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="photontest warmup",
        description="Compile the backtest core into the numba cache once, after install or "
                    "deploy, so later runs start in seconds. Respects NUMBA_CACHE_DIR.",
    )
    parser.add_argument("--check", action="store_true",
                        help="only check: fail if anything still has to compile")
    parser.add_argument("--affinity", help=argparse.SUPPRESS)  # the CPUs to unpin to
    parsed = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if parsed.affinity:
        from numba.core.registry import cpu_target

        cpu_target.target_context.codegen()  # the cache key now holds this core's features
        os.sched_setaffinity(0, {int(cpu) for cpu in parsed.affinity.split(",")})
    say = lambda line: print(line, flush=True)  # noqa: E731
    if parsed.check:
        return check(say)
    say("photontest warmup: compiling the backtest core (minutes on an empty cache)")
    return warmup(say)


if __name__ == "__main__":
    sys.exit(main())
