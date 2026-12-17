"""The compiled clock broadcast writes the same bytes as the former NumPy block loop."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from photontest.engine.strategy_clock import broadcast_completed_period_values, build_strategy_clock_plan


def _reference(period_values, plan, period_end_valid, *, output=None, columns=None):
    # The pre-2026-11-13 NumPy implementation, kept verbatim as the oracle.
    values = np.asarray(period_values, dtype=np.float64)
    valid = np.asarray(period_end_valid, dtype=np.bool_)
    rows = len(plan.available_period_index)
    symbols = values.shape[1]
    out = np.full((rows, symbols), np.nan, dtype=np.float64) if output is None else output
    selected = (
        slice(None)
        if columns is None or (len(columns) == symbols and np.array_equal(columns, np.arange(symbols)))
        else columns
    )
    scheduled = plan.scheduled_period_ends is not None
    source_periods = np.asarray(plan.higher_timeframe_row_index, dtype=np.int32)
    periods = np.asarray(plan.available_period_index, dtype=np.int64)
    if values.shape[0] == 0:
        out[:, selected] = np.nan
        rows = 0
    identity = (
        values.shape[0] == rows
        and np.array_equal(periods, np.arange(rows))
        and (not scheduled or bool(np.all(source_periods >= 0)))
    )
    block = 4096
    for start in range(0, rows, block):
        stop = min(rows, start + block)
        if identity:
            out[start:stop, selected] = np.where(valid[start:stop, selected], values[start:stop, selected], np.nan)
            continue
        period = periods[start:stop]
        usable = period >= 0
        if scheduled:
            usable &= source_periods[start:stop] >= 0
        period = np.where(usable, period, 0)
        keep = valid[period][:, selected] & usable[:, None]
        out[start:stop, selected] = np.where(keep, values[period][:, selected], np.nan)
    return out


def _cases():
    rng = np.random.default_rng(20261113)
    dates = pd.bdate_range("2024-01-01", periods=9000)
    for bar_size in ("daily", "weekly", "monthly"):
        base = build_strategy_clock_plan(dates[: int(rng.integers(5, 9000))], bar_size)
        yield base
        rows = len(base.available_period_index)
        periods = np.asarray(base.available_period_index).copy()
        periods[rng.random(rows) < 0.1] = -1
        source = rng.integers(-1, 3, rows).astype(np.int32)
        yield dataclasses.replace(base, available_period_index=periods)
        yield dataclasses.replace(
            base, available_period_index=periods, higher_timeframe_row_index=source,
            scheduled_period_ends=pd.DatetimeIndex(dates[:1]),
        )
        identity = np.arange(rows, dtype=np.int64)
        yield dataclasses.replace(base, available_period_index=identity)


@pytest.mark.parametrize("out_dtype", [np.float64, np.float32])
def test_broadcast_matches_the_numpy_oracle_byte_for_byte(out_dtype):
    rng = np.random.default_rng(7)
    for plan in _cases():
        rows = len(plan.available_period_index)
        periods = int(np.max(plan.available_period_index, initial=-1)) + 1
        for symbols in (1, 5):
            values = rng.normal(size=(max(periods, 1), symbols))
            values[rng.random(values.shape) < 0.1] = np.nan
            values[rng.random(values.shape) < 0.05] = -0.0
            values[rng.random(values.shape) < 0.02] = np.inf
            valid = rng.random(values.shape) < 0.8
            for columns in (None, np.arange(symbols), np.array([symbols - 1]), np.array([0, symbols - 1])[: symbols]):
                fill = rng.normal(size=(rows, symbols)).astype(out_dtype)
                got, want = fill.copy(), fill.copy()
                broadcast_completed_period_values(values, plan, valid, output=got, columns=columns)
                _reference(values, plan, valid, output=want, columns=columns)
                assert got.tobytes() == want.tobytes()
            fresh = broadcast_completed_period_values(values, plan, valid)
            assert fresh.tobytes() == _reference(values, plan, valid).tobytes()
            assert not fresh.flags.writeable


def test_empty_period_values_fill_nan():
    plan = build_strategy_clock_plan(pd.bdate_range("2024-01-01", periods=20), "weekly")
    out = broadcast_completed_period_values(np.empty((0, 3)), plan, np.empty((0, 3), dtype=bool))
    assert np.isnan(out).all()
