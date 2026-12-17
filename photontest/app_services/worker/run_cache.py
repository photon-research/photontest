"""What a long-lived run worker keeps between runs; off (a plain call) in every other process.

Loaded source frames are kept by file identity (path, size, mtime) plus the read
options, least recently used first out once they exceed the cache budget. A hit
returns a deep copy, so a run can change its frame without touching the cache.
After a run whose process memory exceeds the worker limit, the worker exits and
the host starts a fresh one.
"""
from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

_enabled = False
_lock = threading.Lock()
_frames: OrderedDict[tuple, tuple[Any, int]] = OrderedDict()
_frames_bytes = 0


def _physical_memory() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return 16 * 2**30


def max_rss_bytes() -> int:
    """The worker's memory limit: PHOTONTEST_WORKER_MAX_RSS_GB, else half the machine."""
    raw = os.environ.get("PHOTONTEST_WORKER_MAX_RSS_GB", "").strip()
    return int(float(raw) * 2**30) if raw else _physical_memory() // 2


def enable() -> None:
    global _enabled
    _enabled = True


def _rss_bytes() -> int:
    try:
        with open("/proc/self/statm") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return 0  # no portable reading: only the cache budget bounds memory


def over_memory_limit() -> bool:
    return _rss_bytes() > max_rss_bytes()


def frame(kind: str, path: str | Path, options: Any, load: Callable[[], Any]):
    """``load()``, or a deep copy of the frame an earlier identical read returned."""
    if not _enabled:
        return load()
    global _frames_bytes
    stat = os.stat(path)
    key = (kind, str(path), stat.st_size, stat.st_mtime_ns, json.dumps(options, sort_keys=True, default=str))
    with _lock:
        hit = _frames.get(key)
        if hit is not None:
            _frames.move_to_end(key)
            return hit[0].copy(deep=True)
    loaded = load()
    size = int(loaded.memory_usage(index=True, deep=True).sum())
    budget = max_rss_bytes() // 4
    with _lock:
        if size <= budget and key not in _frames:
            _frames[key] = (loaded.copy(deep=True), size)
            _frames_bytes += size
        while _frames_bytes > budget:
            _, (_, evicted) = _frames.popitem(last=False)
            _frames_bytes -= evicted
    return loaded
