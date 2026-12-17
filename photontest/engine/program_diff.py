"""Earliest simulation-visible row that differs between two compiled programs.

The simulation reads only the compiled program (plan section 4.3), so comparing
an old and a new program says from which bar a stored simulation state is no
longer valid. Each field the simulation reads has one of three kinds:

1. bar-indexed: compared bar by bar through one 64-bit digest per bar row;
   compacted containers are compared through their bar-to-row maps and
   clock-plan period arrays through the bar-to-period map;
2. row-valued but not bar-indexed (``rt_source_settlement_rows``): the
   smallest old or new row among the changed entries;
3. everything else: any change counts as row 0 (a full run).

Only digests and the small kind-2 arrays are kept, so an old program can be
freed before the new one is built.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from photontest.engine.state_digest import state_digest
from photontest.engine.strategy_clock import ClockRows, StrategyClockPlan
from photontest.engine.types import (
    CoarseExecutionBindings,
    CompiledPortfolio,
    CompiledStrategy,
    PackedSignalRows,
    ScheduledRows,
    ScoreRows,
)

__all__ = ["ProgramDigest", "digest_program", "first_changed_row", "row_hashes"]

_ABSENT = np.uint64(0x9E3779B97F4A7C15)
_CHUNK_BYTES = 64 << 20

# CompiledPortfolio fields by kind. Fields not listed here are kind 3.
_PORTFOLIO_BAR_AXIS0 = ("bar_dates", "session_ids", "execution_bar_starts", "execution_bar_ends")
_PORTFOLIO_BAR_AXIS1 = ("setup_skip_packed", "limit_extra_packed", "category_values_packed")
_PORTFOLIO_IGNORED = (
    "matrix_metadata",  # read only by result building; the driver writes into it
    "strategy_objs",  # Python hooks make a portfolio ineligible for resumes
)
_ROW_VALUED = {"rt_source_settlement_rows": "global_end"}

# CompiledStrategy fields that are bar-indexed on axis 0 (arrays or
# ScheduledRows). Fields read through the packed portfolio arrays are ignored.
_STRATEGY_BAR_FIELDS = (
    "qty_round_matrix", "price_round_matrix", "quantity_matrix",
    "entry_setup_static_gate", "setup_skip_matrix", "entry_limit", "entry_stop",
    "limit_extra", "exit_limit_matrix", "exit_stop_matrix", "exit_rule_matrix",
    "entry_score_matrix", "decision_mask", "daily_setup_matrix",
    "execution_source_rows", "entry_source_rows", "next_open_source_rows",
    "next_close_source_rows", "period_close_start_rows", "owner_period_index", "order_expiry_rows",
    "day_session_index", "day_order_expiry_rows", "category_values",
    "setup_score_bar_to_row",
)
_STRATEGY_IGNORED = ("entry_signals", "setup_scores")

_PLAN_BAR_FIELDS = (
    "higher_timeframe_row_index", "available_period_index", "period_start_base_row",
    "period_end_base_row", "decision_mask", "next_execution_row",
)
_PLAN_PERIOD_FIELDS = (
    "period_identity", "period_complete", "scheduled_period_starts", "scheduled_period_ends",
)
# Whole-plan summaries of the per-row completion fields, for reports. The simulation never reads
# them, and appending a bar that opens a new period flips them, which would force row 0.
_PLAN_IGNORED = ("leading_incomplete", "trailing_incomplete", "diagnostics")

_MULTIPLIERS: dict[int, np.ndarray] = {}


def _multipliers(width: int) -> np.ndarray:
    cached = _MULTIPLIERS.get(width)
    if cached is None:
        rng = np.random.default_rng(0x5EED5)
        cached = rng.integers(1, 2**63, size=width, dtype=np.uint64) | np.uint64(1)
        _MULTIPLIERS[width] = cached
    return cached


def _mix(h: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        h = h ^ (h >> np.uint64(31))
        h = h * np.uint64(0xBF58476D1CE4E5B9)
        h = h ^ (h >> np.uint64(29))
        h = h * np.uint64(0x94D049BB133111EB)
        return h ^ (h >> np.uint64(32))


def _combine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return _mix(a * np.uint64(0x100000001B3) + b)


def row_hashes(values: Any, axis: int = 0) -> np.ndarray:
    """One uint64 per index along ``axis`` over that slice's dtype and raw bytes."""
    arr = np.asarray(values)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if axis != 0:
        if axis != 1:
            raise ValueError("row_hashes supports bar axes 0 and 1")
        out = np.zeros(arr.shape[1], dtype=np.uint64)
        for plane in arr:
            out = _combine(out, row_hashes(plane, 0))
        return out
    rows = arr.shape[0]
    salt = np.uint64(int(state_digest(arr.dtype.str, arr.shape[1:])[:12], 16))
    if rows == 0:
        return np.zeros(0, dtype=np.uint64)
    if arr.dtype.kind == "M":
        arr = arr.astype("datetime64[ns]").view(np.int64)
    if arr.dtype.hasobject or arr.dtype.kind in "US":
        return np.array(
            [int(state_digest(row)[:16], 16) for row in arr], dtype=np.uint64
        ) ^ salt
    if all(stride == 0 for stride in arr.strides):
        # A broadcast constant: every row is the same, and copying it whole
        # could allocate a full (S, D, N) array.
        return np.full(rows, row_hashes(np.array(arr[:1]))[0], dtype=np.uint64)
    row_bytes = int(np.prod(arr.shape[1:], dtype=np.int64)) * arr.itemsize
    if row_bytes == 0:
        return np.full(rows, _mix(np.array([salt]))[0], dtype=np.uint64)
    width = (row_bytes + 7) // 8
    mult = _multipliers(width)
    out = np.empty(rows, dtype=np.uint64)
    step = max(1, _CHUNK_BYTES // row_bytes)
    for start in range(0, rows, step):
        block = np.ascontiguousarray(arr[start : start + step])
        raw = block.reshape(block.shape[0], -1).view(np.uint8)
        if row_bytes % 8:
            padded = np.zeros((raw.shape[0], width * 8), dtype=np.uint8)
            padded[:, :row_bytes] = raw
            raw = padded
        lanes = raw.view(np.uint64)
        with np.errstate(over="ignore"):
            out[start : start + step] = (lanes * mult).sum(axis=1, dtype=np.uint64)
    return _mix(out ^ salt)


def _mapped_rows(stored_hashes: np.ndarray, bar_to_row: np.ndarray, missing: np.uint64) -> np.ndarray:
    b2r = np.asarray(bar_to_row, dtype=np.int64)
    out = np.full(b2r.shape[0], missing, dtype=np.uint64)
    present = b2r >= 0
    out[present] = stored_hashes[b2r[present]]
    return out


def _period_rows(values: Any, higher_timeframe_row_index: np.ndarray, hash_rows=row_hashes) -> np.ndarray:
    if isinstance(values, pd.DatetimeIndex):
        values = values.as_unit("ns").asi8
    elif isinstance(values, tuple):
        values = np.array([int(state_digest(v)[:16], 16) for v in values], dtype=np.uint64)
    return _mapped_rows(hash_rows(np.asarray(values)), higher_timeframe_row_index, _ABSENT)


@dataclass
class ProgramDigest:
    n_bars: int
    rows: dict[str, np.ndarray] = field(default_factory=dict)
    row_values: dict[str, tuple[np.ndarray, str]] = field(default_factory=dict)
    whole: dict[str, str] = field(default_factory=dict)


def _add_whole(digest: ProgramDigest, path: str, value: Any) -> None:
    digest.whole[path] = state_digest(value)


def _add_plan(digest: ProgramDigest, path: str, plan: Any, hash_rows=row_hashes) -> None:
    if plan is None:
        _add_whole(digest, path, None)
        return
    if not isinstance(plan, StrategyClockPlan):
        _add_whole(digest, path, plan)
        return
    htf = np.asarray(plan.higher_timeframe_row_index)
    for f in dataclasses.fields(plan):
        if f.name in _PLAN_IGNORED:
            continue
        value = getattr(plan, f.name)
        sub = f"{path}.{f.name}"
        if f.name in _PLAN_BAR_FIELDS:
            digest.rows[sub] = hash_rows(value)
        elif f.name in _PLAN_PERIOD_FIELDS and value is not None:
            digest.rows[sub] = _period_rows(value, htf, hash_rows)
        else:
            _add_whole(digest, sub, value)


def _add_bar_value(digest: ProgramDigest, path: str, value: Any, hash_rows=row_hashes) -> None:
    if value is None:
        _add_whole(digest, path, None)
    elif isinstance(value, ScheduledRows):
        missing = hash_rows(np.asarray(value.missing_row)[None, :])[0]
        digest.rows[path] = _mapped_rows(hash_rows(value.rows), value.bar_to_row, missing)
    elif isinstance(value, ClockRows):
        digest.rows[path] = _mapped_rows(hash_rows(value.values), value.bar_to_row, _ABSENT)
    else:
        digest.rows[path] = hash_rows(value)


# Entry source rows are one row per bar for every symbol, or per symbol (2-D) where a symbol
# fills elsewhere (missing bars, heterogeneous clocks); more bars can turn one form into the other
_PER_SYMBOL_ROW_FIELDS = ("execution_source_rows", "entry_source_rows")


def _add_strategy(
    digest: ProgramDigest, path: str, strategy: CompiledStrategy, n_symbols: int = -1, hash_rows=row_hashes
) -> None:
    for f in dataclasses.fields(strategy):
        if f.name in _STRATEGY_IGNORED:
            continue
        sub = f"{path}.{f.name}"
        value = getattr(strategy, f.name)
        if (
            f.name in _PER_SYMBOL_ROW_FIELDS
            and isinstance(value, np.ndarray)
            and value.ndim == 1
            and n_symbols > 0
        ):
            # digest the common rows as their per-symbol form, so a change of form compares
            # row by row (each distinct row value hashed once)
            values, inverse = np.unique(value, return_inverse=True)
            digest.rows[sub] = hash_rows(
                np.broadcast_to(values[:, None], (len(values), n_symbols))
            )[inverse.reshape(-1)]
        elif f.name in _STRATEGY_BAR_FIELDS:
            _add_bar_value(digest, sub, value, hash_rows)
        else:
            _add_whole(digest, sub, value)


def digest_program(program: CompiledPortfolio, extras: dict[str, Any] | None = None) -> ProgramDigest:
    """Digest every field the simulation reads.

    ``extras`` holds whole-history values derived outside the compiler, each a
    bar-indexed array (axis 0) or a kind-3 value, keyed by name.
    """
    bar_dates = getattr(program, "bar_dates", None)
    n_bars = len(bar_dates) if bar_dates is not None else 0
    symbols = getattr(program, "symbols", None)
    n_symbols = len(symbols) if symbols is not None else -1

    # Compiled strategies/clocks share many exact array objects. Hash each
    # object once during this read-only comparison, then discard the memo.
    # Keep its source alive so temporary objects cannot recycle an id.
    memo = {}
    def hash_rows(values, axis=0):
        key = id(values), axis
        entry = memo.get(key)
        if entry is None:
            entry = values, row_hashes(values, axis)
            memo[key] = entry
        return entry[1]

    def bar_indexed(value: Any) -> bool:
        # A 1-D array as long as the symbol list cannot be told apart from a
        # bar-indexed one; it is compared whole, which is always safe.
        return (
            isinstance(value, np.ndarray)
            and value.ndim >= 1
            and value.shape[0] == n_bars
            and not (value.ndim == 1 and n_bars == n_symbols)
        )
    digest = ProgramDigest(n_bars=n_bars)
    for f in dataclasses.fields(program):
        name = f.name
        value = getattr(program, name)
        if name in _PORTFOLIO_IGNORED:
            continue
        if name == "matrices":
            for key, matrix in (value or {}).items():
                path = f"matrices[{key}]"
                if isinstance(matrix, ClockRows):
                    _add_bar_value(digest, path, matrix, hash_rows)
                elif bar_indexed(matrix):
                    digest.rows[path] = hash_rows(matrix)
                else:
                    _add_whole(digest, path, matrix)
        elif name == "strategies":
            _add_whole(digest, "strategies.count", len(value))
            for si, strategy in enumerate(value):
                _add_strategy(digest, f"strategies[{si}]", strategy, n_symbols, hash_rows)
        elif name == "entry_signals_packed" and isinstance(value, PackedSignalRows):
            digest.rows[name] = hash_rows(value.bits, axis=1)
            _add_whole(digest, f"{name}.n_symbols", value.n_symbols)
        elif name == "setup_scores_packed" and isinstance(value, ScoreRows):
            combined = np.zeros(value.bar_to_row.shape[1], dtype=np.uint64)
            for si, rows in enumerate(value.rows):
                combined = _combine(
                    combined, _mapped_rows(hash_rows(rows), value.bar_to_row[si], _ABSENT)
                )
            digest.rows[name] = combined
        elif name in _PORTFOLIO_BAR_AXIS0 and value is not None:
            values = value.as_unit("ns").asi8 if isinstance(value, pd.DatetimeIndex) else np.asarray(value)
            digest.rows[name] = hash_rows(values)
        elif name in _PORTFOLIO_BAR_AXIS1 and isinstance(value, np.ndarray) and value.ndim == 3:
            digest.rows[name] = hash_rows(value, axis=1)
        elif name in _ROW_VALUED:
            digest.row_values[name] = (
                None if value is None else np.array(value, copy=True),
                _ROW_VALUED[name],
            )
        elif name == "strategy_clock_plans":
            _add_whole(digest, f"{name}.count", None if value is None else len(value))
            for si, plan in enumerate(value or ()):
                _add_plan(digest, f"{name}[{si}]", plan, hash_rows)
        elif name == "test_clock_plan":
            _add_plan(digest, name, value, hash_rows)
        elif name == "coarse_execution_bindings" and isinstance(value, CoarseExecutionBindings):
            for sub in dataclasses.fields(value):
                item = getattr(value, sub.name)
                path = f"{name}.{sub.name}"
                if bar_indexed(item):
                    digest.rows[path] = hash_rows(item)
                else:
                    _add_whole(digest, path, item)
        else:
            _add_whole(digest, name, value)
    for key, value in (extras or {}).items():
        path = f"extras[{key}]"
        if bar_indexed(value):
            digest.rows[path] = hash_rows(value)
        else:
            _add_whole(digest, path, value)
    return digest


def first_changed_row(old: ProgramDigest, new: ProgramDigest) -> tuple[int, str | None]:
    """Earliest bar whose simulation inputs differ, and the field that sets it.

    Returns ``(old.n_bars, None)`` when only rows after the old data changed.
    """
    best, where = old.n_bars, None

    def consider(row: int, path: str) -> None:
        nonlocal best, where
        if row < best:
            best, where = int(row), path

    for path in sorted(set(old.whole) | set(new.whole)):
        if old.whole.get(path) != new.whole.get(path):
            consider(0, path)
    for path in sorted(set(old.rows) | set(new.rows)):
        a, b = old.rows.get(path), new.rows.get(path)
        if a is None or b is None:
            consider(0, path)
            continue
        common = min(len(a), len(b), old.n_bars)
        differs = np.flatnonzero(a[:common] != b[:common])
        if len(differs):
            consider(int(differs[0]), path)
        elif len(a) > old.n_bars or len(b) < old.n_bars:
            consider(0, path)
    for path in sorted(set(old.row_values) | set(new.row_values)):
        (a, rule_a), (b, rule_b) = old.row_values.get(path, (None, "")), new.row_values.get(path, (None, ""))
        if a is None and b is None:
            continue
        if a is None or b is None or a.shape != b.shape or rule_a != rule_b:
            consider(0, path)
            continue
        changed = a != b
        if not bool(np.any(changed)):
            continue
        rows = np.concatenate([a[changed], b[changed]]).astype(np.int64)
        if rule_a == "global_end":
            rows = np.where(rows < 0, old.n_bars - 1, rows)
        consider(int(rows.min()), path)
    return best, where
