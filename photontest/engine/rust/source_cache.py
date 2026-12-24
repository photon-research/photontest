"""Reuse of source preparation across Rust-core runs on the same data, within one process.

Research batches run many variants of one script on one loaded frame. Engine-boundary validation, the columnar
layout and DataValueFile alignment depend only on the frame's contents (and, for a DVF, on its file and tags), so a
run reuses them when its frame has the same content fingerprint as an earlier run's. The fingerprint (every index code and level and every column's
values) is taken on every run, so a frame changed in place gets a new key, and a copy of the same frame (the RTS
layer passes a shallow copy per run) finds the earlier entries. Only the two newest fingerprints are held; cached
arrays are read-only. The entries stay until a run on other data replaces them or ``clear()`` frees them (with
the Rust core's reused columns).
"""
from __future__ import annotations

import hashlib
import os
import threading
import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd

_LOCK = threading.Lock()
_ENTRIES: dict[str, dict] = {}  # fingerprint -> {item key: (value, warnings)}, the two newest fingerprints
_LIMIT = 2  # a run whose session step builds a new frame uses two
# Location registry for replayed warnings: the "default" action shows each one once, as at its own location.
_WARNED: dict = {}


def _bytes(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array).reshape(-1).view(np.uint8)


def fingerprint(frame: Any) -> str | None:
    """A content key for a (date, symbol) DataFrame, or None (no reuse) for anything else."""
    try:
        import photon_rust_core
        digest = photon_rust_core.fingerprint
    except (ImportError, AttributeError):
        return None
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.MultiIndex):
        return None
    index = frame.index
    text = [repr(list(index.names)), repr([str(c) for c in frame.columns]), repr([str(t) for t in frame.dtypes])]
    buffers = []
    for level, codes in zip(index.levels, index.codes):
        text.append(str(level.dtype))
        buffers.append(_bytes(pd.util.hash_pandas_object(pd.Index(level), index=False).to_numpy()))
        buffers.append(_bytes(np.asarray(codes)))
    for k in range(frame.shape[1]):
        values = frame.iloc[:, k]
        if isinstance(values.dtype, np.dtype) and values.dtype.kind in "biufcmM":
            buffers.append(_bytes(values.to_numpy()))
        else:
            buffers.append(_bytes(pd.util.hash_pandas_object(values, index=False).to_numpy()))
    key = hashlib.blake2b("\0".join(text).encode(), digest_size=16).hexdigest()
    return f"{key}:{digest(buffers):016x}"


def _cache_enabled() -> bool:
    raw = os.environ.get("PHOTON_RUST_CACHE_GB")
    if raw is None or not raw.strip():
        return True
    try:
        return float(raw) > 0.0
    except ValueError:
        return True


def reuse(frame: Any, key: str | None, item: Any, build: Callable[[], Any]) -> Any:
    """``build()``'s value for ``item`` of the frame content ``key`` (``fingerprint(frame)``), made once."""
    if key is None or not _cache_enabled():
        return build()
    with _LOCK:
        cached = _ENTRIES.get(key, {}).get(item)
    if cached is None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = build()
        cached = (value, [(w.message, w.category, w.filename, w.lineno) for w in caught])
        with _LOCK:
            if key not in _ENTRIES:
                while len(_ENTRIES) >= _LIMIT:
                    del _ENTRIES[next(iter(_ENTRIES))]
                _ENTRIES[key] = {}
            _ENTRIES[key][item] = cached
    for message, category, filename, lineno in cached[1]:
        warnings.warn_explicit(message, category, filename, lineno, registry=_WARNED)
    return cached[0]


def frozen(value: Any) -> Any:
    """Make cached arrays read-only, so a caller can never change what a later run reuses."""
    if isinstance(value, np.ndarray):
        value.flags.writeable = False
    elif isinstance(value, dict):
        for item in value.values():
            frozen(item)
    return value


def level_unique(index: pd.MultiIndex, level: int | str) -> pd.Index:
    """``index.get_level_values(level).unique()`` (first-seen order) from the integer codes, without building the
    level's full per-row values; a missing label (code -1) takes the pandas path."""
    k = index._get_level_number(level)
    codes = np.asarray(index.codes[k])
    if len(codes) and codes.min() < 0:
        return index.get_level_values(k).unique()
    labels = index.levels[k]
    seen = pd.unique(codes[:8 * len(labels)])  # a panel's first rows usually hold every symbol
    return labels[seen if len(seen) == len(labels) else pd.unique(codes)]


def clear() -> None:
    """Free everything kept between runs: this module's entries and the Rust core's reused columns."""
    with _LOCK:
        _ENTRIES.clear()
    from photontest.data_value_files import clear_cache as clear_dvf_cache
    clear_dvf_cache()
    try:
        import photon_rust_core
        photon_rust_core.clear_reuse()
    except (ImportError, AttributeError):
        pass
