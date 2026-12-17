"""Canonical digest of simulation state, for parity and rewind checks.

Arrays are hashed as dtype, shape and raw bytes, and floats as bit patterns, so
NaN, ±inf and -0.0 stay distinguishable. Dicts keep insertion order. Lists are
hashed item by item every time: trade records change after they are appended
(an open trade is completed later), so no per-list cache is safe.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import enum
import hashlib
import struct
from typing import Any

import numpy as np

__all__ = ["StateDigester", "state_digest"]


class StateDigester:
    """Digest arbitrary state; reuse one instance to digest after every bar."""

    def __init__(self) -> None:
        self.rows: list[tuple[int, str]] = []

    def __call__(self, bar: int, *parts: Any) -> None:
        self.rows.append((int(bar), self.digest(*parts)))

    def digest(self, *parts: Any) -> str:
        h = hashlib.blake2b(digest_size=16)
        for part in parts:
            self._feed(h, part)
        return h.hexdigest()

    def _feed(self, h, value: Any) -> None:
        if value is None:
            h.update(b"N")
        elif isinstance(value, (bool, np.bool_)):
            h.update(b"T" if value else b"F")
        elif isinstance(value, (float, np.floating)):
            h.update(b"f" + np.asarray(value).dtype.str.encode() + np.asarray(value).tobytes())
        elif isinstance(value, (int, np.integer)):
            h.update(b"i" + str(int(value)).encode() + b";")
        elif isinstance(value, str):
            data = value.encode("utf-8")
            h.update(b"s" + struct.pack("<Q", len(data)) + data)
        elif isinstance(value, bytes):
            h.update(b"b" + struct.pack("<Q", len(value)) + value)
        elif isinstance(value, np.ndarray):
            self._feed_array(h, value)
        elif isinstance(value, (list, tuple)):
            h.update((b"L" if isinstance(value, list) else b"U") + struct.pack("<Q", len(value)))
            for item in value:
                self._feed(h, item)
        elif isinstance(value, dict):
            h.update(b"D" + struct.pack("<Q", len(value)))
            for key, item in value.items():
                self._feed(h, key)
                self._feed(h, item)
        elif isinstance(value, (set, frozenset)):
            items = sorted(self.digest(item) for item in value)
            h.update(b"S" + "".join(items).encode())
        elif isinstance(value, enum.Enum):
            self._feed(h, (type(value).__name__, value.name))
        elif isinstance(value, (_dt.datetime, _dt.date, np.datetime64)):
            self._feed(h, ("time", str(value)))
        elif dataclasses.is_dataclass(value):
            h.update(b"C" + type(value).__qualname__.encode() + b";")
            for f in dataclasses.fields(value):
                item = getattr(value, f.name)
                if item is None and f.metadata.get("digest_omit_none"):
                    continue  # a field added later digests as its absence while unset
                self._feed(h, f.name)
                self._feed(h, item)
        elif hasattr(value, "__dict__") or hasattr(value, "__slots__"):
            h.update(b"O" + type(value).__qualname__.encode() + b";")
            names = list(getattr(value, "__dict__", {}))
            names += [s for s in getattr(type(value), "__slots__", ()) if s not in names]
            for name in names:
                if hasattr(value, name):
                    self._feed(h, name)
                    self._feed(h, getattr(value, name))
        else:
            h.update(b"R" + repr(value).encode())

    def _feed_array(self, h, value: np.ndarray) -> None:
        h.update(b"A" + value.dtype.str.encode() + repr(value.shape).encode())
        if value.dtype.hasobject:
            for item in value.ravel(order="C"):
                self._feed(h, item)
        else:
            h.update(np.ascontiguousarray(value).tobytes())


def state_digest(*parts: Any) -> str:
    """One-off digest."""
    return StateDigester().digest(*parts)
