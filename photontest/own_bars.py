"""Own-bar lookbacks: a lag or window counts the bars a symbol really has on its clock.

A row whose close is not finite is not a bar of that symbol: lookbacks skip it and it produces no
value. A real bar with an empty value still counts and makes the lag or window that reaches it
empty. Only a symbol with a hole between its first and last bar gets an index here; a gap-free
symbol, a late listing and an early ending keep the plain row arithmetic of the caller.
"""
from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from numba import njit


# A live feed miss (step_inputs ``stale_symbols``) is a real bar with an unknown value, not a missing day. Its close
# is this NaN: every reader sees a missing value, and the own-bar index still counts the row. The payload survives a
# float32 round trip.
STALE_CLOSE_BITS = 0x7FFADEA000000000
STALE_CLOSE = np.array([STALE_CLOSE_BITS], dtype=np.uint64).view(np.float64)[0]
_STALE_CLOSE_BITS32 = np.array([STALE_CLOSE]).astype(np.float32).view(np.uint32)[0]


def stale_closes(close: Any) -> np.ndarray:
    """The cells of a close matrix marked as a live feed miss."""
    values = np.asarray(close)
    if values.dtype == np.float64:
        return values.view(np.uint64) == STALE_CLOSE_BITS
    if values.dtype == np.float32:
        return values.view(np.uint32) == _STALE_CLOSE_BITS32
    return np.zeros(values.shape, dtype=bool)


def bar_rows(close: Any) -> np.ndarray:
    """Where a symbol has a bar: a finite close, or a live feed miss."""
    return np.isfinite(close) | stale_closes(close)


@dataclass(frozen=True, slots=True, eq=False)
class OwnColumn:
    """One gappy symbol: ``pos[row]`` is the row's place among its own bars (-1: no bar there) and
    ``rows[place]`` the row of that bar (-1 past the last one)."""

    pos: np.ndarray
    rows: np.ndarray

    def lag_row(self, bar: int, count: int) -> int:
        """The row ``count`` own bars before ``bar``, or -1."""
        place = int(self.pos[bar]) if 0 <= bar < self.pos.shape[0] else -1
        if place < 0 or count > place:
            return -1
        return int(self.rows[place - count])

    def as_rows(self) -> "OwnRows":
        """The one-column index of this symbol (a one-symbol panel)."""
        count = int(self.pos.max()) + 1
        return OwnRows(np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int32), self.pos[:, None],
                       self.rows[:, None], np.array([count], dtype=np.int32))

    def window_rows(self, bar: int, period: int) -> np.ndarray:
        """The rows of the last ``period`` own bars through ``bar`` (fewer at the start; none on a
        row without a bar)."""
        place = int(self.pos[bar]) if 0 <= bar < self.pos.shape[0] else -1
        if place < 0:
            return self.rows[:0]
        return self.rows[max(0, place + 1 - period):place + 1]


@dataclass(frozen=True, slots=True, eq=False)
class OwnRows:
    """The own-bar index of a panel's gappy symbols on one clock."""

    columns: np.ndarray  # the gappy columns
    slot: np.ndarray  # column -> place in ``columns``, -1 for every other column
    pos: np.ndarray  # (rows, gappy columns): place among the column's own bars, -1 without a bar
    rows: np.ndarray  # (rows, gappy columns): the row at a place, -1 past the column's last bar
    counts: np.ndarray  # own bars per gappy column

    def column(self, j: int) -> OwnColumn | None:
        slot = int(self.slot[j])
        return None if slot < 0 else OwnColumn(self.pos[:, slot], self.rows[:, slot])

    def own(self, slot: int) -> np.ndarray:
        """The rows of a gappy column's bars."""
        return self.rows[:int(self.counts[slot]), slot]

    def before(self, j: int, row: int) -> int:
        """The row of column ``j``'s last bar before ``row``, which need not be a bar itself (-1: none). A live feed
        miss is one, with an unknown value."""
        slot = int(self.slot[j])
        if slot < 0:
            return row - 1
        rows = self.own(slot)
        place = int(np.searchsorted(rows, row))
        return int(rows[place - 1]) if place else -1

    def lag_rows(self, bar: int, count: int) -> np.ndarray:
        """Per gappy column, the row ``count`` own bars before ``bar`` (-1: none)."""
        place = self.pos[bar]
        back = place - int(count)
        out = np.full(place.shape, -1, dtype=np.int64)
        usable = np.flatnonzero((place >= 0) & (back >= 0))
        out[usable] = self.rows[back[usable], usable]
        return out


def own_rows(close: np.ndarray, known: np.ndarray | None = None) -> OwnRows | None:
    """The index of the columns with a hole between their first and last bar or a live feed miss, or None
    when no column has one. ``known`` marks further rows that are real bars with an unknown close."""
    values = np.asarray(close)
    if values.ndim != 2 or values.size == 0:
        return None
    unknown = stale_closes(values) if known is None else stale_closes(values) | np.asarray(known, dtype=bool)
    present = np.isfinite(values) | unknown
    rows_total = present.shape[0]
    counts = present.sum(axis=0)
    first = present.argmax(axis=0)
    last = rows_total - 1 - present[::-1].argmax(axis=0)
    # a live feed miss takes the index too: its empty value must empty every window that holds it
    holes = ((counts > 0) & (last - first + 1 != counts)) | unknown.any(axis=0)
    if not holes.any():
        return None
    columns = np.flatnonzero(holes)
    slot = np.full(values.shape[1], -1, dtype=np.int32)
    slot[columns] = np.arange(columns.size, dtype=np.int32)
    gappy = present[:, columns]
    pos = np.where(gappy, np.cumsum(gappy, axis=0, dtype=np.int32) - 1, -1).astype(np.int32)
    table = np.full(gappy.shape, -1, dtype=np.int32)
    own_counts = counts[columns].astype(np.int32)
    for place in range(columns.size):
        table[:own_counts[place], place] = np.flatnonzero(gappy[:, place])
    return OwnRows(columns, slot, pos, table, own_counts)


_INDEXES: dict[int, tuple[weakref.ref, OwnRows | None]] = {}
_INDEXES_LOCK = threading.Lock()  # setup-pool threads share the cache


def own_rows_of(close: Any) -> OwnRows | None:
    """``own_rows`` of a close matrix, built once per array: every evaluator of a run shares it."""
    if not isinstance(close, np.ndarray) or close.ndim != 2 or close.dtype.kind != "f":
        return None
    key = id(close)
    with _INDEXES_LOCK:
        hit = _INDEXES.get(key)
    if hit is not None and hit[0]() is close:
        return hit[1]
    index = own_rows(close)
    with _INDEXES_LOCK:
        hit = _INDEXES.get(key)
        if hit is not None and hit[0]() is close:
            return hit[1]  # another thread built it first
        if len(_INDEXES) >= 32:
            for stale in [k for k, (ref, _) in _INDEXES.items() if ref() is None]:
                _INDEXES.pop(stale, None)
            if len(_INDEXES) >= 32:
                _INDEXES.clear()
        _INDEXES[key] = (weakref.ref(close), index)
    return index


def own_lag(out: np.ndarray, values: np.ndarray, own: OwnRows, count: int) -> np.ndarray:
    """Overwrite the gappy columns of a row-shifted ``out`` with a lag of ``count`` own bars."""
    for slot, j in enumerate(own.columns):
        rows = own.own(slot)
        out[:, j] = np.nan
        if count < rows.size:
            out[rows[count:], j] = values[rows[:rows.size - count], j]
    return out


def own_lag_counts(out: np.ndarray, values: np.ndarray, own: OwnRows, counts: np.ndarray) -> np.ndarray:
    """``own_lag`` with a count per cell (whole numbers; a non-finite count reads missing)."""
    for slot, j in enumerate(own.columns):
        place = own.pos[:, slot]
        real = np.flatnonzero(place >= 0)
        count = counts[real, j]
        known = np.isfinite(count)
        back = place[real] - np.where(known, count, 0).astype(np.int64)
        usable = known & (back >= 0)
        current = counts[:, j] == 0  # a count of 0 is the row itself, also on a row without a bar
        out[:, j] = np.where(current, values[:, j], np.nan)
        out[real[usable], j] = values[own.rows[back[usable], slot], j]
    return out


def on_own_rows(kernel: Callable[[np.ndarray], np.ndarray], values: np.ndarray, own: OwnRows | None,
                window: int | None = None) -> np.ndarray:
    """``kernel(values)`` with each gappy column run on its own bars and written back to them.

    With ``window`` an empty value on a real bar empties every window of that many own bars holding
    it, whatever the kernel's missing-value handling (available-bar windows skip missing values).
    """
    out = kernel(values)
    if own is None:
        return out
    if not np.asarray(out).flags.writeable:  # pandas 3 copy-on-write: ``to_numpy()`` gives a read-only view
        out = np.array(out)
    source = np.asarray(values)
    for slot, j in enumerate(own.columns):
        rows = own.own(slot)
        series = source[rows, j]
        result = np.asarray(kernel(series[:, None]))[:, 0]
        if window is not None and np.isnan(series).any():
            missing = np.cumsum(np.isnan(series), dtype=np.int64)
            before = np.concatenate((np.zeros(min(window, missing.size), dtype=np.int64),
                                     missing[:max(0, missing.size - window)]))
            result = np.where(missing - before > 0, np.nan, result)
        out[:, j] = np.nan
        out[rows, j] = result
    return out


def own_row_maps(own: OwnRows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The index as the compiled evaluators read it, appended after the matrix row maps of a run:
    the slot per column followed by the number of gappy columns, then the positions and the rows
    (each ``(row, slot)`` table flattened by row)."""
    tables = (np.append(own.slot, own.columns.size).astype(np.int64),
              own.pos.ravel().astype(np.int64), own.rows.ravel().astype(np.int64))
    for table in tables:
        table.flags.writeable = False
    return tables


@njit(cache=True)
def own_place(row_maps, matrices: int, j: int, bar: int) -> int:
    """A gappy symbol's place among its own bars at ``bar`` (-1: no bar there); -2 for any other symbol."""
    if len(row_maps) <= matrices:
        return -2
    slots = row_maps[matrices]
    slot = slots[j]
    if slot < 0:
        return -2
    return int(row_maps[matrices + 1][bar * slots[slots.size - 1] + slot])


@njit(cache=True)
def own_place_row(row_maps, matrices: int, j: int, place: int) -> int:
    """The row of a gappy symbol's bar at ``place``."""
    slots = row_maps[matrices]
    return int(row_maps[matrices + 2][place * slots[slots.size - 1] + slots[j]])


@njit(cache=True)
def own_lag_row(row_maps, matrices: int, j: int, bar: int, count: int) -> int:
    """``bar - count`` for a gap-free symbol; the row ``count`` own bars back for a gappy one (-1: none)."""
    place = own_place(row_maps, matrices, j, bar)
    if place == -2 or count <= 0:
        return bar - count
    if place < 0 or count > place:
        return -1
    return own_place_row(row_maps, matrices, j, place - count)


__all__ = ["STALE_CLOSE", "OwnColumn", "OwnRows", "bar_rows", "on_own_rows", "own_lag", "own_lag_counts", "own_lag_row", "own_place",
           "own_place_row", "own_row_maps", "own_rows", "own_rows_of", "stale_closes"]
