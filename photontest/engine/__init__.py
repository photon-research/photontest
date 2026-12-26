"""Photon engine package.

Invariants / gotchas:
- The public API is `run_backtest(...)`.
- `run_backtest_advanced_fast` (the stable top-level dispatcher) routes every run here.
- This package is intentionally small and deterministic during bootstrap; do not
  introduce nondeterministic RNG or I/O in import-time code. The one exception is
  ``drop_stale_engine_caches``: it deletes compiled Numba code whose sources changed.
"""

from .numba_cache import drop_stale_engine_caches, one_file_per_entry

one_file_per_entry()
drop_stale_engine_caches()

from .options import validate_photon_options  # noqa: E402
from .run import run_backtest  # noqa: E402

__all__ = ["run_backtest", "validate_photon_options"]

