"""Compiled bar core (plan sections 4 and 12; C2).

A Numba kernel that runs whole bars of the RealTest-style loop, reading the same
compiled program the Python loop reads (``run_simulation``'s setup locals) and
keeping every carried value in flat arrays, so it can stop and resume at any bar
boundary. ``bridge.run_core`` runs a whole simulation in it when the program is
inside the core's features (``program.build_program`` refuses anything else);
``harness`` checks it bit for bit against the loop.
"""

from photontest.engine.numba_cache import drop_stale_cache


# Every module whose code or frozen constants are compiled into the kernel, relative to
# photontest/engine/core (tests/test_review_p1_5_core.py checks the kernel's imports).
_CORE_SOURCES = (
    "kernel.py", "target_plan.py", "exprs.py", "layout.py", "numerics.py", "structs.py",
    "../allocator.py", "../exits.py", "../target_execution.py", "../driver_fill_math.py",
    "../codes.py", "../types.py", "../driver_accounting.py", "../record_layout.py", "../../realtest_trade_aliases.py", "../../step_rounding.py",
    "../../expr_eval.py", "../../realtest_math.py", "../../realtest_indicators.py",
    "../../expr_constants.py", "../../own_bars.py",
)


def _drop_stale_kernel_cache() -> None:
    """The kernel's cache files are dropped whenever one of ``_CORE_SOURCES`` changed
    since they were written (``numba_cache``)."""
    drop_stale_cache(__file__, _CORE_SOURCES, "*.nb[ic]", "core_sources.stamp")


_drop_stale_kernel_cache()
