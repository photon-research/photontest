from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.engine.library import resolve_library
from photontest.engine.strategy_clock import (
    ClockRows,
    broadcast_completed_period_values,
    build_interval_clock_plan,
    build_strategy_clock_plan,
)


def _expected(groups, shape):
    result = np.full(shape, np.nan)
    for plan, columns, values, valid in groups:
        broadcast_completed_period_values(
            values, plan, valid, output=result, columns=columns,
        )
    return result


def _assert_exact_rows(groups, shape):
    compact = ClockRows.from_groups(groups, shape)
    expected = _expected(groups, shape)
    np.testing.assert_array_equal(compact.dense(), expected)
    np.testing.assert_array_equal(np.asarray(compact), expected)
    np.testing.assert_array_equal(compact[:, 0], expected[:, 0])
    np.testing.assert_array_equal(compact[:3], expected[:3])
    assert np.asarray(compact, dtype=np.float32).dtype == np.float32
    assert compact.shape == shape
    assert compact.dtype == np.dtype("float64")
    assert compact.nbytes == compact.values.nbytes + compact.bar_to_row.nbytes
    chunks = list(compact.iter_dense_chunks(chunk_rows=3))
    np.testing.assert_array_equal(np.concatenate(chunks), expected)
    assert all(chunk.flags.c_contiguous for chunk in chunks)
    assert b"".join(chunk.tobytes() for chunk in chunks) == expected.tobytes()
    for bar in range(shape[0]):
        np.testing.assert_array_equal(compact.row(bar), expected[bar])
        np.testing.assert_array_equal(compact[bar], expected[bar])
        for column in range(shape[1]):
            actual = compact.scalar(bar, column)
            wanted = expected[bar, column]
            assert actual == wanted or (np.isnan(actual) and np.isnan(wanted))
            selected = compact[bar, column]
            assert selected == wanted or (np.isnan(selected) and np.isnan(wanted))
    assert not compact.values.flags.writeable
    assert not compact.bar_to_row.flags.writeable
    assert not compact.row(0).flags.writeable
    return compact


def test_weekly_leading_and_trailing_incomplete_rows():
    dates = pd.bdate_range("2024-01-03", "2024-01-17")
    plan = build_strategy_clock_plan(dates, "weekly")
    assert plan.leading_incomplete and plan.trailing_incomplete
    values = np.arange(len(plan.period_identity) * 2, dtype=np.float64).reshape(-1, 2)
    valid = np.ones_like(values, dtype=bool)
    valid[1, 1] = False
    groups = ((plan, np.arange(2), values, valid),)

    compact = _assert_exact_rows(groups, (len(dates), 2))

    assert np.isnan(compact.row(0)).all()
    assert np.isnan(compact.scalar(0, 0))
    assert len(compact.values) < len(dates)


def test_scheduled_missing_source_row_resets_then_restores_available_period():
    starts = pd.to_datetime([
        "2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 11:00",
        "2024-01-02 12:00", "2024-01-02 12:30", "2024-01-02 13:00",
        "2024-01-02 14:00",
    ])
    ends = pd.to_datetime([
        "2024-01-02 10:00", "2024-01-02 11:00", "2024-01-02 12:00",
        "2024-01-02 12:30", "2024-01-02 13:00", "2024-01-02 14:00",
        "2024-01-02 15:00",
    ])
    plan = build_interval_clock_plan(
        starts, ends,
        pd.to_datetime(["2024-01-02 09:00", "2024-01-02 11:00", "2024-01-02 14:00"]),
        pd.to_datetime(["2024-01-02 11:00", "2024-01-02 14:00", "2024-01-02 15:00"]),
        "1h", 1_000.0,
        scheduled_period_windows=[
            [("2024-01-02 09:00", "2024-01-02 11:00")],
            [("2024-01-02 11:00", "2024-01-02 12:00"),
             ("2024-01-02 12:30", "2024-01-02 14:00")],
            [("2024-01-02 14:00", "2024-01-02 15:00")],
        ],
    )
    values = np.array([[11.0, 12.0], [21.0, 22.0], [31.0, 32.0]])
    valid = np.array([[True, True], [True, False], [False, True]])
    groups = ((plan, np.arange(2), values, valid),)

    compact = _assert_exact_rows(groups, (len(starts), 2))

    assert compact.scalar(2, 0) == 11.0
    assert np.isnan(compact.row(3)).all()
    assert compact.scalar(4, 0) == 11.0
    assert compact.scalar(4, 1) == 12.0
    assert np.isnan(compact.scalar(5, 1))
    assert np.isnan(compact.scalar(6, 0))
    assert compact.scalar(6, 1) == 32.0


def test_heterogeneous_symbol_clocks_use_union_event_rows():
    starts = pd.to_datetime([
        "2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 11:00",
        "2024-01-03 09:00", "2024-01-03 10:00", "2024-01-03 11:00",
    ])
    ends = starts + pd.Timedelta(hours=1)
    hourly = build_interval_clock_plan(
        starts, ends, starts, ends, "1h", 1_000.0,
    )
    daily = build_interval_clock_plan(
        starts, ends,
        pd.to_datetime(["2024-01-02 09:00", "2024-01-03 09:00"]),
        pd.to_datetime(["2024-01-02 12:00", "2024-01-03 12:00"]),
        "1d", 252.0,
    )
    hourly_values = np.arange(18.0).reshape(6, 3) + 100
    daily_values = np.arange(6.0).reshape(2, 3) + 200
    hourly_valid = np.ones((6, 3), dtype=bool)
    hourly_valid[3, 2] = False
    daily_valid = np.ones((2, 3), dtype=bool)
    daily_valid[0, 1] = False
    groups = (
        (daily, np.array([0, 1]), daily_values, daily_valid),
        (hourly, np.array([2]), hourly_values, hourly_valid),
    )

    compact = _assert_exact_rows(groups, (len(starts), 3))

    assert compact.scalar(2, 0) == 200.0
    assert np.isnan(compact.scalar(2, 1))
    assert compact.scalar(4, 2) == hourly_values[4, 2]


def test_daily_like_values_have_materially_less_physical_storage():
    bars = 400
    symbols = 32
    starts = pd.date_range("2024-01-01", periods=bars, freq="h")
    ends = starts + pd.Timedelta(hours=1)
    period_starts = starts[::4]
    period_ends = ends[3::4]
    plan = build_interval_clock_plan(
        starts, ends, period_starts, period_ends, "1d", 252.0,
    )
    values = np.arange(100 * symbols, dtype=np.float64).reshape(100, symbols)
    valid = np.ones_like(values, dtype=bool)
    compact = ClockRows.from_groups(
        ((plan, np.arange(symbols), values, valid),), (bars, symbols),
    )

    np.testing.assert_array_equal(
        compact.dense(), broadcast_completed_period_values(values, plan, valid),
    )
    assert len(compact.values) == 101
    assert compact.nbytes < compact.dense().nbytes / 2


def test_library_reads_compact_inputs_with_dense_expression_semantics():
    compact = ClockRows(
        np.array([[1.0, 2.0], [3.0, np.nan]]),
        np.array([0, 0, 1, 1], dtype=np.int32),
    )
    source = {"C": np.ones((4, 2)), "Clock": compact}
    expressions = {"Lifted": "Clock + 1", "Lagged": "Clock[1] + Lifted"}
    expected = resolve_library(
        expressions, {**source, "Clock": compact.dense()}, dtype=np.float64,
    )
    actual = resolve_library(expressions, source, dtype=np.float64)
    for name in expressions:
        np.testing.assert_array_equal(actual[name], expected[name])
