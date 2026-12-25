"""Drop Numba cache files compiled from sources that changed since (KER-00).

Numba keys each cached function on its own source file only, but a function that calls
helpers or reads frozen constants from other modules compiles those into its own cache. A
change to one of them alone (a branch switch, an edit, a package upgrade) would reload stale
machine code, so a module's cache files are dropped whenever any of its sources changed
since they were written. Covers numba's default location (``__pycache__`` next to the
sources) and ``NUMBA_CACHE_DIR``; a read-only install without ``NUMBA_CACHE_DIR`` is left
alone.
"""

import hashlib
import os
from pathlib import Path

# Engine modules with cached Numba functions -> every source compiled into them, relative to
# photontest/engine (tests/test_review_qty_step_rounding.py checks their imports). The
# compiled core has its own stamp (engine/core/__init__.py); the cached functions of compiler.py
# and strategy_clock.py call nothing outside their own file.
ENGINE_CACHES = {
    "allocator.py": ("allocator.py", "target_execution.py", "types.py", "codes.py",
                     "../step_rounding.py"),
    "exits.py": ("exits.py", "codes.py", "driver_fill_math.py", "../expr_eval.py", "../realtest_math.py",
                 "../realtest_indicators.py", "../expr_constants.py", "../own_bars.py"),
    "static_percent_sizing.py": ("static_percent_sizing.py", "target_execution.py",
                                 "../step_rounding.py"),
    "driver_accounting.py": ("driver_accounting.py", "allocator.py", "target_execution.py", "types.py",
                             "codes.py", "../step_rounding.py"),
}


def drop_stale_cache(module_file: str, sources, pattern: str, marker_name: str) -> None:
    """Delete the cache files matching ``pattern`` next to ``module_file`` unless the
    stamp in ``marker_name`` matches ``sources`` (paths relative to its directory)."""
    from numba import config

    source_dir = os.path.dirname(os.path.abspath(module_file))
    paths = [(Path(source_dir) / name).resolve() for name in sources]
    try:
        stamp = hashlib.sha256("".join(
            f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size};" for p in paths).encode()).hexdigest()
        cache = Path(source_dir, "__pycache__")
        if config.CACHE_DIR:  # numba's subdirectory for this source directory
            cache = Path(config.CACHE_DIR, f"{os.path.basename(source_dir)}_"
                                            f"{hashlib.sha1(source_dir.encode()).hexdigest()}")
        marker = cache / marker_name
        if marker.is_file() and marker.read_text() == stamp:
            return
        for path in cache.glob(pattern):
            path.unlink(missing_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        marker.write_text(stamp)
    except OSError:
        return


def drop_stale_engine_caches() -> None:
    for module, sources in ENGINE_CACHES.items():
        stem = module[:-3]
        drop_stale_cache(__file__, sources, f"{stem}.*.nb[ic]", f"{stem}.sources.stamp")
