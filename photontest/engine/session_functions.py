"""Pure session-relative array functions used by the P7 expression surface.

The caller supplies one ordered source row vector, explicit session IDs,
explicit elapsed session minutes, and one or more symbol columns.  These
helpers do not infer calendars, insert missing bars, or keep state between
calls.
"""

from __future__ import annotations

from typing import Any

import numpy as np


_AGGREGATIONS = {
    "avg": "avg",
    "average": "avg",
    "mean": "avg",
    "sum": "sum",
    "min": "min",
    "max": "max",
    "med": "med",
    "median": "med",
}


def _session_group_bounds(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if ids.ndim != 1:
        raise ValueError("session_ids must be one-dimensional")
    if len(ids) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1].astype(np.int64)
    ends = np.r_[starts[1:], len(ids)].astype(np.int64)
    seen: set[Any] = set()
    for start in starts:
        value = ids[int(start)]
        try:
            if value in seen:
                raise ValueError("session_ids must be ordered in contiguous sessions")
            seen.add(value)
        except TypeError as exc:
            raise ValueError("session_ids must contain scalar values") from exc
    return starts, ends


def _prepare_grid(
    ids: Any,
    elapsed: Any,
    row_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    row_ids = np.asarray(ids)
    row_elapsed = np.asarray(elapsed)
    if row_ids.ndim != 1 or row_elapsed.ndim != 1:
        raise ValueError("session_ids and elapsed_minutes must be one-dimensional")
    if len(row_ids) != row_count or len(row_elapsed) != row_count:
        raise ValueError("session_ids and elapsed_minutes must be the same length as values")
    try:
        if not np.all(np.isfinite(row_elapsed)):
            raise ValueError("elapsed_minutes must be finite")
    except TypeError as exc:
        raise ValueError("elapsed_minutes must be numeric") from exc
    if not np.all(row_elapsed == np.floor(row_elapsed)):
        raise ValueError("elapsed_minutes must contain whole minutes")
    row_elapsed = row_elapsed.astype(np.int64, copy=False)
    starts, ends = _session_group_bounds(row_ids)
    for start, end in zip(starts, ends, strict=True):
        start_i, end_i = int(start), int(end)
        group_elapsed = row_elapsed[start_i:end_i]
        if len(group_elapsed) > 1 and np.any(group_elapsed[1:] < group_elapsed[:-1]):
            raise ValueError("elapsed_minutes must be non-decreasing within each session")
        for row in range(start_i, end_i):
            minute = int(row_elapsed[row])
            if row > start_i and minute == int(row_elapsed[row - 1]):
                raise ValueError("elapsed_minutes must identify one row per session minute")
    return row_ids, row_elapsed, starts, ends


def _as_value_matrix(values: Any, *, name: str) -> tuple[np.ndarray, bool]:
    matrix = np.asarray(values, dtype=float)
    one_dimensional = matrix.ndim == 1
    if one_dimensional:
        matrix = matrix[:, None]
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a one- or two-dimensional numeric array")
    return matrix, one_dimensional


def _validate_lookback(lookback: Any) -> int:
    if isinstance(lookback, bool):
        raise ValueError("lookback must be an integer >= 1")
    try:
        value = int(lookback)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("lookback must be an integer >= 1") from exc
    if value != lookback or value < 1:
        raise ValueError("lookback must be an integer >= 1")
    return value


def same_bar(
    values: Any,
    session_ids: Any,
    elapsed_minutes: Any,
    lookback: int,
    aggregation: str,
) -> np.ndarray:
    """Aggregate exact elapsed-minute samples from the prior sessions.

    All ``lookback`` immediately prior observed sessions must contain the
    requested elapsed minute, and every symbol must have a finite value there.
    A missing session-minute or symbol value produces ``NaN`` for that symbol;
    older sessions are not substituted.  ``aggregation`` accepts ``avg``,
    ``sum``, ``min``, ``max`` and ``med`` (plus readable aliases).  The return
    shape matches ``values``.
    """
    matrix, one_dimensional = _as_value_matrix(values, name="values")
    n_rows, n_symbols = matrix.shape
    n = _validate_lookback(lookback)
    if not isinstance(aggregation, str) or aggregation.strip().lower() not in _AGGREGATIONS:
        raise ValueError("aggregation must be one of avg, sum, min, max, or med")
    operation = _AGGREGATIONS[aggregation.strip().lower()]
    _row_ids, row_elapsed, starts, ends = _prepare_grid(
        session_ids, elapsed_minutes, n_rows
    )
    result = np.full((n_rows, n_symbols), np.nan, dtype=float)
    for group, (start, end) in enumerate(zip(starts, ends, strict=True)):
        for row in range(int(start), int(end)):
            if group < n:
                continue
            minute = int(row_elapsed[row])
            historical_rows: list[int] = []
            for prior in range(group - n, group):
                prior_start = int(starts[prior])
                prior_end = int(ends[prior])
                prior_elapsed = row_elapsed[prior_start:prior_end]
                position = int(np.searchsorted(prior_elapsed, minute))
                if position >= len(prior_elapsed) or int(prior_elapsed[position]) != minute:
                    break
                historical_rows.append(prior_start + position)
            if len(historical_rows) != n:
                continue
            samples = matrix[np.asarray(historical_rows, dtype=np.int64)]
            finite = np.isfinite(samples).all(axis=0)
            if not np.any(finite):
                continue
            if operation == "avg":
                aggregate = np.mean(samples[:, finite], axis=0)
            elif operation == "sum":
                aggregate = np.sum(samples[:, finite], axis=0)
            elif operation == "min":
                aggregate = np.min(samples[:, finite], axis=0)
            elif operation == "max":
                aggregate = np.max(samples[:, finite], axis=0)
            else:
                aggregate = np.median(samples[:, finite], axis=0)
            result[row, finite] = aggregate
    return result[:, 0] if one_dimensional else result


def relative_volume(
    volume: Any,
    session_ids: Any,
    elapsed_minutes: Any,
    lookback: int,
) -> np.ndarray:
    """Compare cumulative current volume with prior-session cumulative volume.

    Current cumulative volume is divided by the mean cumulative volume from
    the immediately prior ``lookback`` sessions at or before the current
    elapsed minute.  Missing interior observations carry the last cumulative
    value.  A known prior session contributes zero before its first observed
    bar.  This also carries a completed shortened historical session beyond
    its final observed minute, matching the verified native fixture.  A missing
    prior session (insufficient lookback) or zero denominator yields ``NaN``;
    no rows are fabricated.  The return shape matches ``volume``.
    """
    matrix, one_dimensional = _as_value_matrix(volume, name="volume")
    n_rows, n_symbols = matrix.shape
    n = _validate_lookback(lookback)
    _row_ids, row_elapsed, starts, ends = _prepare_grid(
        session_ids, elapsed_minutes, n_rows
    )
    group_cumulative = np.full((n_rows, n_symbols), np.nan, dtype=float)
    for start, end in zip(starts, ends, strict=True):
        cumulative = np.full(n_symbols, np.nan, dtype=float)
        for row in range(int(start), int(end)):
            finite = np.isfinite(matrix[row])
            if np.any(finite):
                cumulative[finite] = np.nan_to_num(cumulative[finite], nan=0.0)
                cumulative[finite] += matrix[row, finite]
            group_cumulative[row] = cumulative

    result = np.full((n_rows, n_symbols), np.nan, dtype=float)
    for group, (start, end) in enumerate(zip(starts, ends, strict=True)):
        for row in range(int(start), int(end)):
            if group < n:
                continue
            minute = int(row_elapsed[row])
            historical: list[np.ndarray] = []
            for prior in range(group - n, group):
                prior_start = int(starts[prior])
                prior_end = int(ends[prior])
                prior_elapsed = row_elapsed[prior_start:prior_end]
                position = int(np.searchsorted(prior_elapsed, minute, side="right") - 1)
                if position < 0:
                    # A known prior session with a late first print has
                    # cumulative volume zero before that first observation.
                    historical.append(np.zeros(n_symbols, dtype=float))
                else:
                    historical.append(group_cumulative[prior_start + position])
            if len(historical) != n:
                continue
            samples = np.asarray(historical, dtype=float)
            denominator = np.mean(samples, axis=0)
            current = group_cumulative[row]
            valid = np.isfinite(current) & np.isfinite(denominator) & (denominator != 0.0)
            result[row, valid] = current[valid] / denominator[valid]
    return result[:, 0] if one_dimensional else result


__all__ = ["relative_volume", "same_bar"]
