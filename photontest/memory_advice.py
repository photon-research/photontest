"""Scoped NumPy memory advice for backtest runs."""

from __future__ import annotations

from contextlib import contextmanager
import os
import threading
from typing import Iterator

try:
    from numpy._core.multiarray import _set_madvise_hugepage
except ImportError:  # pragma: no cover - NumPy build without the switch
    _set_madvise_hugepage = None

_lock = threading.Lock()
_depth = 0
_previous = True


@contextmanager
def ordinary_page_advice() -> Iterator[None]:
    """Allocate large arrays without NumPy's transparent-huge-page advice.

    NumPy advises ``MADV_HUGEPAGE`` for arrays of 4 MiB or more. With THP
    ``defrag=madvise`` on a fragmented host, page faults stall in direct
    compaction that mostly fails; preparation and compilation then spend most
    of their time in the kernel. Values are unaffected. An explicit
    ``NUMPY_MADVISE_HUGEPAGE`` environment choice is left in force. Nested and
    overlapping runs restore the prior setting when the last one exits.
    """
    global _depth, _previous
    if _set_madvise_hugepage is None or "NUMPY_MADVISE_HUGEPAGE" in os.environ:
        yield
        return
    with _lock:
        if _depth == 0:
            _previous = bool(_set_madvise_hugepage(False))
        _depth += 1
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0:
                _set_madvise_hugepage(_previous)


__all__ = ["ordinary_page_advice"]
