from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.engine.strategy_clock import (
    aggregate_daily_cache,
    broadcast_completed_period_values,
    build_interval_clock_plan,
    period_end_validity,
)
from photontest.shared_cache import SharedDataCache


def _hours(*values: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(values)))


def _plan(
    source_starts: pd.DatetimeIndex,
    source_ends: pd.DatetimeIndex,
    period_starts: pd.DatetimeIndex,
    period_ends: pd.DatetimeIndex,
    *,
    windows=None,
):
    return build_interval_clock_plan(
        source_starts,
        source_ends,
        period_starts,
        period_ends,
        bar_size="1h",
        periods_per_year=1_000.0,
        scheduled_period_windows=windows,
    )


def _cache(rows: list[tuple[pd.Timestamp, str, float, float, float, float, float]]):
    frame = pd.DataFrame(
        rows,
        columns=["date", "symbol", "O", "H", "L", "C", "V"],
    ).set_index(["date", "symbol"])
    return SharedDataCache.from_df(frame, dtype="float64")


def test_scheduled_aggregation_retains_empty_period_and_symbol_coverage():
    source_starts = _hours("2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 13:00")
    source_ends = _hours("2024-01-02 10:00", "2024-01-02 11:00", "2024-01-02 14:00")
    plan = _plan(
        source_starts,
        source_ends,
        _hours("2024-01-02 09:00", "2024-01-02 11:00", "2024-01-02 13:00"),
        _hours("2024-01-02 11:00", "2024-01-02 13:00", "2024-01-02 14:00"),
    )
    cache = _cache([
        (source_starts[0], "AAA", 10.0, 11.0, 9.0, 10.5, 100.0),
        (source_starts[0], "BBB", 20.0, 21.0, 19.0, 20.5, 200.0),
        (source_starts[1], "AAA", 11.0, 12.0, 10.0, 11.5, 110.0),
        (source_starts[2], "AAA", 30.0, 31.0, 29.0, 30.5, 300.0),
        (source_starts[2], "BBB", 40.0, 41.0, 39.0, 40.5, 400.0),
    ])

    aggregated = aggregate_daily_cache(cache, plan, ["AAA", "BBB"])
    validity = period_end_validity(cache, plan)

    assert aggregated.index.get_level_values("date").unique().tolist() == [
        pd.Timestamp("2024-01-02 11:00"),
        pd.Timestamp("2024-01-02 13:00"),
        pd.Timestamp("2024-01-02 14:00"),
    ]
    assert aggregated.index.tolist() == [
        (pd.Timestamp("2024-01-02 11:00"), "AAA"),
        (pd.Timestamp("2024-01-02 11:00"), "BBB"),
        (pd.Timestamp("2024-01-02 13:00"), "AAA"),
        (pd.Timestamp("2024-01-02 13:00"), "BBB"),
        (pd.Timestamp("2024-01-02 14:00"), "AAA"),
        (pd.Timestamp("2024-01-02 14:00"), "BBB"),
    ]
    assert aggregated.loc[(pd.Timestamp("2024-01-02 11:00"), "AAA"), "O"] == 10.0
    assert aggregated.loc[(pd.Timestamp("2024-01-02 11:00"), "AAA"), "H"] == 12.0
    assert aggregated.loc[(pd.Timestamp("2024-01-02 11:00"), "AAA"), "C"] == 11.5
    assert aggregated.loc[(pd.Timestamp("2024-01-02 11:00"), "AAA"), "V"] == 210.0
    assert aggregated.loc[(pd.Timestamp("2024-01-02 11:00"), "BBB")].isna().all()
    assert aggregated.loc[(pd.Timestamp("2024-01-02 13:00"), slice(None))].isna().all().all()
    assert aggregated.loc[(pd.Timestamp("2024-01-02 14:00"), "BBB"), "C"] == 40.5
    np.testing.assert_array_equal(
        validity,
        np.asarray([[True, False], [False, False], [True, True]]),
    )


def test_scheduled_aggregation_ignores_rows_inside_declared_closure():
    source_starts = _hours(
        "2024-01-02 09:00", "2024-01-02 10:00",
        "2024-01-02 11:00", "2024-01-02 12:00",
    )
    source_ends = _hours(
        "2024-01-02 10:00", "2024-01-02 11:00",
        "2024-01-02 12:00", "2024-01-02 13:00",
    )
    plan = _plan(
        source_starts,
        source_ends,
        _hours("2024-01-02 09:00"),
        _hours("2024-01-02 13:00"),
        windows=[[
            ("2024-01-02 09:00", "2024-01-02 11:00"),
            ("2024-01-02 12:00", "2024-01-02 13:00"),
        ]],
    )
    cache = _cache([
        (source_starts[0], "AAA", 10.0, 11.0, 9.0, 10.5, 100.0),
        (source_starts[1], "AAA", 11.0, 12.0, 10.0, 11.5, 110.0),
        (source_starts[2], "AAA", 999.0, 1_000.0, 998.0, 999.5, 9_999.0),
        (source_starts[3], "AAA", 12.0, 13.0, 11.0, 12.5, 120.0),
    ])

    aggregated = aggregate_daily_cache(cache, plan, ["AAA"])

    result = aggregated.iloc[0]
    assert result["O"] == 10.0
    assert result["H"] == 13.0
    assert result["L"] == 9.0
    assert result["C"] == 12.5
    assert result["V"] == 330.0


def test_incomplete_global_period_is_nan_even_when_source_values_are_finite():
    source_starts = _hours("2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 12:00")
    source_ends = _hours("2024-01-02 10:00", "2024-01-02 11:00", "2024-01-02 13:00")
    plan = _plan(
        source_starts,
        source_ends,
        _hours("2024-01-02 09:00"),
        _hours("2024-01-02 13:00"),
    )
    cache = _cache([
        (source_starts[0], "AAA", 10.0, 11.0, 9.0, 10.5, 100.0),
        (source_starts[1], "AAA", 11.0, 12.0, 10.0, 11.5, 110.0),
        (source_starts[2], "AAA", 12.0, 13.0, 11.0, 12.5, 120.0),
    ])

    aggregated = aggregate_daily_cache(cache, plan, ["AAA"])

    assert aggregated.shape == (1, 5)
    assert aggregated.isna().all().all()
    assert not period_end_validity(cache, plan)[0, 0]


def test_broadcast_uses_missing_period_validity_without_stale_aggregate():
    source_starts = _hours(
        "2024-01-02 09:00", "2024-01-02 10:00",
        "2024-01-02 12:00", "2024-01-02 13:00",
    )
    source_ends = _hours(
        "2024-01-02 10:00", "2024-01-02 11:00",
        "2024-01-02 12:30", "2024-01-02 14:00",
    )
    plan = _plan(
        source_starts,
        source_ends,
        _hours("2024-01-02 09:00", "2024-01-02 11:00", "2024-01-02 13:00"),
        _hours("2024-01-02 11:00", "2024-01-02 13:00", "2024-01-02 14:00"),
        windows=[
            [("2024-01-02 09:00", "2024-01-02 11:00")],
            [
                ("2024-01-02 11:00", "2024-01-02 12:00"),
                ("2024-01-02 12:30", "2024-01-02 13:00"),
            ],
            [("2024-01-02 13:00", "2024-01-02 14:00")],
        ],
    )
    period_values = np.asarray([[101.0], [202.0], [303.0]])
    period_valid = np.asarray([[True], [False], [True]])

    broadcast = broadcast_completed_period_values(period_values, plan, period_valid)

    assert not np.isfinite(broadcast[0, 0])
    assert broadcast[1, 0] == 101.0
    assert not np.isfinite(broadcast[2, 0])
    assert broadcast[3, 0] == 303.0


def _period_aggregates_reference(cache, plan):
    """``_scheduled_period_aggregates`` before one-bar periods were taken in one step."""
    from photontest.engine.strategy_clock import CALENDAR_BAR_SIZES

    period_count = len(plan.scheduled_period_ends)
    period_index = np.asarray(plan.higher_timeframe_row_index, dtype=np.int32)
    matrices = {name: np.asarray(getattr(cache, name), dtype=np.float64) for name in "OHLCV"}
    symbols = matrices["C"].shape[1]
    aggregates = {name: np.full((period_count, symbols), np.nan) for name in "OHLCV"}
    valid = np.zeros((period_count, symbols), dtype=np.bool_)
    assigned_rows = np.flatnonzero(period_index >= 0)
    assigned_periods = period_index[assigned_rows]
    numbers = np.arange(period_count, dtype=np.int32)
    starts = np.searchsorted(assigned_periods, numbers, side="left")
    ends = np.searchsorted(assigned_periods, numbers, side="right")
    complete = np.asarray(plan.period_complete, dtype=np.bool_)
    calendar = plan.bar_size in CALENDAR_BAR_SIZES
    for period, (start, end) in enumerate(zip(starts, ends)):
        if start == end or not complete[period]:
            continue
        rows = assigned_rows[start:end]
        present = np.ones((len(rows), symbols), dtype=np.bool_)
        for name in "OHLCV":
            present &= np.isfinite(matrices[name][rows])
        has_bar = present.any(axis=0) if calendar else present.all(axis=0)
        if not has_bar.any():
            continue
        valid[period] = has_bar
        if present[:, has_bar].all():
            aggregates["O"][period, has_bar] = matrices["O"][rows[0], has_bar]
            aggregates["H"][period, has_bar] = np.max(matrices["H"][rows][:, has_bar], axis=0)
            aggregates["L"][period, has_bar] = np.min(matrices["L"][rows][:, has_bar], axis=0)
            aggregates["C"][period, has_bar] = matrices["C"][rows[-1], has_bar]
            aggregates["V"][period, has_bar] = np.sum(matrices["V"][rows][:, has_bar], axis=0)
            continue
        columns = np.flatnonzero(has_bar)
        block = present[:, columns]
        first = np.argmax(block, axis=0)
        last = len(rows) - 1 - np.argmax(block[::-1], axis=0)
        aggregates["O"][period, columns] = matrices["O"][rows[first], columns]
        aggregates["H"][period, columns] = np.max(np.where(block, matrices["H"][rows][:, columns], -np.inf), axis=0)
        aggregates["L"][period, columns] = np.min(np.where(block, matrices["L"][rows][:, columns], np.inf), axis=0)
        aggregates["C"][period, columns] = matrices["C"][rows[last], columns]
        aggregates["V"][period, columns] = np.sum(np.where(block, matrices["V"][rows][:, columns], 0.0), axis=0)
    return aggregates, valid


def test_one_bar_periods_aggregate_like_the_period_loop():
    from photontest.engine.strategy_clock import _scheduled_period_aggregates

    rng = np.random.default_rng(11)
    hours = pd.date_range("2024-01-02 00:00", periods=40, freq="h")
    keep = np.sort(rng.choice(40, 30, replace=False))
    source_starts = hours[keep]
    source_ends = source_starts + pd.Timedelta(hours=1)
    # One-bar periods, three-bar periods, an empty period and an incomplete last one.
    edges = sorted({*range(0, 41, 1)[:20], 20, 23, 26, 29, 33, 40})
    period_starts = pd.DatetimeIndex([hours[0] + pd.Timedelta(hours=h) for h in edges[:-1]])
    period_ends = pd.DatetimeIndex([hours[0] + pd.Timedelta(hours=h) for h in edges[1:]])
    plan = _plan(source_starts, source_ends, period_starts, period_ends)
    rows = []
    for start in source_starts:
        for symbol in ("AAA", "BBB", "CCC"):
            if rng.random() < 0.15:
                continue
            o, h, l, c = rng.normal(10, 1, 4)
            values = [o, max(o, h, c), min(o, l, c), c, rng.choice([0.0, -0.0, 5.0, float(rng.integers(1, 99))])]
            if rng.random() < 0.1:
                values[rng.integers(0, 5)] = np.nan
            rows.append((start, symbol, *values))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    cache = SharedDataCache.from_df(frame, dtype="float64", validation_mode="off")
    got, got_valid = _scheduled_period_aggregates(cache, plan)
    want, want_valid = _period_aggregates_reference(cache, plan)
    assert np.array_equal(got_valid, want_valid)
    for name in "OHLCV":
        assert np.array_equal(got[name].view(np.uint64), want[name].view(np.uint64)), name
