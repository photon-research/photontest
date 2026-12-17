from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from photontest.engine.strategy_clock import (
    build_interval_clock_plan,
    completed_periods_asof,
)


def _hours(*values: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(values)))


def _plan(
    source_starts: pd.DatetimeIndex,
    source_ends: pd.DatetimeIndex,
    period_starts: pd.DatetimeIndex,
    period_ends: pd.DatetimeIndex,
):
    return build_interval_clock_plan(
        source_starts,
        source_ends,
        period_starts,
        period_ends,
        bar_size="1h",
        periods_per_year=1_000.0,
    )


def test_minute_to_hour_intervals_map_and_publish_only_at_close():
    source_starts = _hours("2024-01-02 09:00", "2024-01-02 09:30",
                           "2024-01-02 10:00", "2024-01-02 10:30")
    source_ends = _hours("2024-01-02 09:30", "2024-01-02 10:00",
                         "2024-01-02 10:30", "2024-01-02 11:00")
    periods = _hours("2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 11:00")

    plan = _plan(source_starts, source_ends, periods[:-1], periods[1:])

    assert plan.higher_timeframe_row_index.tolist() == [0, 0, 1, 1]
    assert plan.period_start_base_row.tolist() == [0, 0, 2, 2]
    assert plan.period_end_base_row.tolist() == [1, 1, 3, 3]
    assert plan.period_complete.tolist() == [True, True]
    assert plan.decision_mask.tolist() == [False, True, False, True]
    assert plan.next_execution_row.tolist() == [-1, 2, -1, -1]
    assert plan.available_period_index.tolist() == [-1, 0, 0, 1]
    assert completed_periods_asof(plan, pd.Timestamp("2024-01-02 09:30")) == -1
    close_visible = completed_periods_asof(plan, pd.Timestamp("2024-01-02 10:00"))
    following_open_visible = completed_periods_asof(
        plan, pd.Timestamp("2024-01-02 10:00")
    )
    assert close_visible == following_open_visible == 0
    batch = completed_periods_asof(
        plan,
        pd.DatetimeIndex(
            ["2024-01-02 09:30", "2024-01-02 10:00",
             "2024-01-02 10:30", "2024-01-02 11:00"]
        ),
    )
    assert batch.tolist() == [-1, 0, 0, 1]


@pytest.mark.parametrize(
    "missing",
    ["first", "middle", "last"],
)
def test_missing_source_interval_keeps_scheduled_period_incomplete(missing):
    all_starts = _hours("2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 11:00")
    all_ends = _hours("2024-01-02 10:00", "2024-01-02 11:00", "2024-01-02 12:00")
    keep = {"first": [1, 2], "middle": [0, 2], "last": [0, 1]}[missing]

    plan = _plan(
        all_starts[keep], all_ends[keep],
        _hours("2024-01-02 09:00"), _hours("2024-01-02 12:00"),
    )

    assert plan.higher_timeframe_row_index.tolist() == [0] * len(keep)
    assert plan.period_complete.tolist() == [False]
    assert not np.asarray(plan.decision_mask).any()


def test_scheduled_short_final_period_is_complete_when_covered():
    source_starts = _hours("2024-01-02 09:00", "2024-01-02 10:00")
    source_ends = _hours("2024-01-02 10:00", "2024-01-02 10:30")
    period_starts = _hours("2024-01-02 09:00", "2024-01-02 10:00")
    period_ends = _hours("2024-01-02 10:00", "2024-01-02 10:30")

    plan = _plan(source_starts, source_ends, period_starts, period_ends)

    assert plan.period_complete.tolist() == [True, True]
    assert plan.decision_mask.tolist() == [True, True]


def test_gap_between_scheduled_periods_does_not_create_a_source_row():
    source_starts = _hours("2024-01-02 09:00", "2024-01-02 11:00")
    source_ends = _hours("2024-01-02 10:00", "2024-01-02 12:00")
    plan = _plan(
        source_starts,
        source_ends,
        _hours("2024-01-02 09:00", "2024-01-02 11:00"),
        _hours("2024-01-02 10:00", "2024-01-02 12:00"),
    )

    assert plan.higher_timeframe_row_index.tolist() == [0, 1]
    assert plan.next_execution_row.tolist() == [1, -1]


def test_source_intervals_wholly_outside_scheduled_windows_remain_unassigned():
    plan = _plan(
        _hours("2024-01-02 08:00", "2024-01-02 12:00"),
        _hours("2024-01-02 09:00", "2024-01-02 13:00"),
        _hours("2024-01-02 09:00", "2024-01-02 11:00"),
        _hours("2024-01-02 10:00", "2024-01-02 12:00"),
    )

    assert plan.higher_timeframe_row_index.tolist() == [-1, -1]
    assert plan.period_complete.tolist() == [False, False]


def test_interval_crossing_period_boundary_is_rejected():
    with pytest.raises(ValueError, match="straddles.*period boundary"):
        _plan(
            _hours("2024-01-02 09:30"),
            _hours("2024-01-02 10:30"),
            _hours("2024-01-02 09:00", "2024-01-02 10:00"),
            _hours("2024-01-02 10:00", "2024-01-02 11:00"),
        )


@pytest.mark.parametrize(
    "source_starts, source_ends, period_starts, period_ends",
    [
        (_hours("2024-01-02 10:00", "2024-01-02 09:00"),
         _hours("2024-01-02 11:00", "2024-01-02 10:00"),
         _hours("2024-01-02 09:00"), _hours("2024-01-02 11:00")),
        (_hours("2024-01-02 09:00", "2024-01-02 09:30"),
         _hours("2024-01-02 10:00", "2024-01-02 10:30"),
         _hours("2024-01-02 09:00"), _hours("2024-01-02 11:00")),
    ],
)
def test_intervals_must_be_monotonic_nonoverlapping_and_positive(
    source_starts, source_ends, period_starts, period_ends
):
    with pytest.raises(ValueError):
        _plan(source_starts, source_ends, period_starts, period_ends)


def test_timezone_aware_dst_intervals_use_real_instants():
    timezone = "Europe/Prague"
    source_starts = pd.DatetimeIndex(
        ["2024-03-30 23:00Z", "2024-03-31 00:00Z"]
    ).tz_convert(timezone)
    source_ends = pd.DatetimeIndex(
        ["2024-03-31 00:00Z", "2024-03-31 01:00Z"]
    ).tz_convert(timezone)
    period_starts = pd.DatetimeIndex(["2024-03-30 23:00Z"]).tz_convert(timezone)
    period_ends = pd.DatetimeIndex(["2024-03-31 01:00Z"]).tz_convert(timezone)

    plan = _plan(source_starts, source_ends, period_starts, period_ends)

    assert plan.period_complete.tolist() == [True]
    assert plan.decision_mask.tolist() == [False, True]
    assert plan.scheduled_period_starts.tz is not None


def test_microsecond_input_is_normalized_before_integer_mapping():
    source_starts = pd.DatetimeIndex(
        ["2024-01-02 09:00", "2024-01-02 09:30"]
    ).as_unit("us")
    source_ends = pd.DatetimeIndex(
        ["2024-01-02 09:30", "2024-01-02 10:00"]
    ).as_unit("us")
    period_starts = pd.DatetimeIndex(["2024-01-02 09:00"]).as_unit("us")
    period_ends = pd.DatetimeIndex(["2024-01-02 10:00"]).as_unit("us")

    plan = _plan(source_starts, source_ends, period_starts, period_ends)

    assert plan.period_complete.tolist() == [True]
    assert plan.scheduled_period_starts.unit == "ns"


def test_next_open_missing_is_not_replaced_by_later_print():
    plan = _plan(
        _hours("2024-01-02 09:00", "2024-01-02 10:30"),
        _hours("2024-01-02 10:00", "2024-01-02 11:00"),
        _hours("2024-01-02 09:00", "2024-01-02 10:00"),
        _hours("2024-01-02 10:00", "2024-01-02 11:00"),
    )

    assert plan.higher_timeframe_row_index.tolist() == [0, 1]
    assert plan.period_complete.tolist() == [True, False]
    assert plan.next_execution_row.tolist() == [-1, -1]


@pytest.mark.parametrize(
    ("source_starts", "source_ends", "period_starts", "period_ends"),
    [
        (_hours("2024-01-02 09:00"), _hours("2024-01-02 10:00"),
         pd.DatetimeIndex([datetime(2024, 1, 2, 9)]),
         pd.DatetimeIndex([datetime(2024, 1, 2, 10, tzinfo=pd.Timestamp("2024-01-01", tz="UTC").tz)])),
    ],
)
def test_source_and_scheduled_timestamp_awareness_must_match(
    source_starts, source_ends, period_starts, period_ends
):
    with pytest.raises(ValueError, match="timestamp awareness"):
        _plan(source_starts, source_ends, period_starts, period_ends)


def test_declared_split_windows_complete_daily_period_and_skip_closed_rows():
    source_starts = _hours(
        "2024-01-02 09:00", "2024-01-02 10:00",
        "2024-01-02 11:00", "2024-01-02 12:00",
    )
    source_ends = _hours(
        "2024-01-02 10:00", "2024-01-02 11:00",
        "2024-01-02 12:00", "2024-01-02 13:00",
    )
    period_starts = _hours("2024-01-02 09:00")
    period_ends = _hours("2024-01-02 13:00")
    windows = [[
        ("2024-01-02 09:00", "2024-01-02 11:00"),
        ("2024-01-02 12:00", "2024-01-02 13:00"),
    ]]

    plan = build_interval_clock_plan(
        source_starts,
        source_ends,
        period_starts,
        period_ends,
        bar_size="1d",
        periods_per_year=252,
        scheduled_period_windows=windows,
    )

    assert plan.higher_timeframe_row_index.tolist() == [0, 0, -1, 0]
    assert plan.period_complete.tolist() == [True]
    assert plan.decision_mask.tolist() == [False, False, False, True]
    assert plan.period_start_base_row.tolist() == [0, 0, -1, 0]
    assert plan.period_end_base_row.tolist() == [3, 3, -1, 3]
    assert plan.available_period_index.tolist() == [-1, -1, -1, 0]
    assert completed_periods_asof(plan, "2024-01-02 13:00") == 0


def test_same_observed_gap_without_declared_windows_is_incomplete():
    source_starts = _hours(
        "2024-01-02 09:00", "2024-01-02 10:00", "2024-01-02 12:00",
    )
    source_ends = _hours(
        "2024-01-02 10:00", "2024-01-02 11:00", "2024-01-02 13:00",
    )

    plan = _plan(
        source_starts,
        source_ends,
        _hours("2024-01-02 09:00"),
        _hours("2024-01-02 13:00"),
    )

    assert plan.higher_timeframe_row_index.tolist() == [0, 0, 0]
    assert plan.period_complete.tolist() == [False]
    assert not np.asarray(plan.decision_mask).any()


def test_source_interval_crossing_declared_break_is_rejected():
    with pytest.raises(ValueError, match="straddles.*(?:window|period) boundary"):
        build_interval_clock_plan(
            _hours("2024-01-02 10:30"),
            _hours("2024-01-02 11:30"),
            _hours("2024-01-02 09:00"),
            _hours("2024-01-02 13:00"),
            bar_size="1d",
            periods_per_year=252,
            scheduled_period_windows=[[
                ("2024-01-02 09:00", "2024-01-02 10:00"),
                ("2024-01-02 11:00", "2024-01-02 13:00"),
            ]],
        )


def test_source_interval_fully_inside_declared_break_is_unassigned():
    plan = build_interval_clock_plan(
        _hours("2024-01-02 10:00"),
        _hours("2024-01-02 11:00"),
        _hours("2024-01-02 09:00"),
        _hours("2024-01-02 13:00"),
        bar_size="1d",
        periods_per_year=252,
        scheduled_period_windows=[[
            ("2024-01-02 09:00", "2024-01-02 10:00"),
            ("2024-01-02 11:00", "2024-01-02 13:00"),
        ]],
    )

    assert plan.higher_timeframe_row_index.tolist() == [-1]
    assert plan.period_start_base_row.tolist() == [-1]
    assert plan.period_end_base_row.tolist() == [-1]
    assert plan.period_complete.tolist() == [False]


def test_missing_coverage_in_one_declared_window_keeps_period_incomplete():
    plan = build_interval_clock_plan(
        _hours("2024-01-02 09:00", "2024-01-02 11:30"),
        _hours("2024-01-02 10:00", "2024-01-02 12:30"),
        _hours("2024-01-02 09:00"),
        _hours("2024-01-02 13:00"),
        bar_size="1d",
        periods_per_year=252,
        scheduled_period_windows=[[
            ("2024-01-02 09:00", "2024-01-02 10:00"),
            ("2024-01-02 11:00", "2024-01-02 13:00"),
        ]],
    )

    assert plan.higher_timeframe_row_index.tolist() == [0, 0]
    assert plan.period_complete.tolist() == [False]
    assert not np.asarray(plan.decision_mask).any()


@pytest.mark.parametrize(
    "period_starts, period_ends, windows",
    [
        (
            _hours("2024-01-02 09:00"),
            _hours("2024-01-02 13:00"),
            [[
                ("2024-01-02 10:00", "2024-01-02 11:00"),
                ("2024-01-02 11:00", "2024-01-02 13:00"),
            ]],
        ),
        (
            _hours("2024-01-02 09:00"),
            _hours("2024-01-02 13:00"),
            [[
                ("2024-01-02 09:00", "2024-01-02 11:00"),
                ("2024-01-02 12:00", "2024-01-02 12:30"),
            ]],
        ),
    ],
)
def test_declared_windows_must_span_each_outer_period(
    period_starts, period_ends, windows
):
    with pytest.raises(ValueError, match="span.*outer period"):
        build_interval_clock_plan(
            _hours("2024-01-02 09:00"),
            _hours("2024-01-02 10:00"),
            period_starts,
            period_ends,
            bar_size="1d",
            periods_per_year=252,
            scheduled_period_windows=windows,
        )


def test_empty_declared_period_window_list_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        build_interval_clock_plan(
            _hours("2024-01-02 09:00"),
            _hours("2024-01-02 10:00"),
            _hours("2024-01-02 09:00"),
            _hours("2024-01-02 10:00"),
            bar_size="1d",
            periods_per_year=252,
            scheduled_period_windows=[[]],
        )


def test_observed_coverage_cannot_complete_an_unproven_session_end():
    starts = _hours("2025-01-06 09:00", "2025-01-07 09:00")
    ends = starts + pd.Timedelta(hours=1)
    plan = build_interval_clock_plan(
        starts, ends, starts, ends, "1d", 252,
        completion_proven=np.array([True, False]),
    )
    assert plan.period_complete.tolist() == [True, False]
    assert plan.decision_mask.tolist() == [True, False]
    assert plan.available_period_index.tolist() == [0, 0]
    assert completed_periods_asof(plan, ends[-1]) == 0


def test_completion_proof_does_not_override_missing_source_coverage():
    starts = _hours("2025-01-06 09:00")
    ends = starts + pd.Timedelta(minutes=30)
    plan = build_interval_clock_plan(
        starts, ends, starts, starts + pd.Timedelta(hours=1), "1h", 1000,
        completion_proven=np.array([True]),
    )
    assert plan.period_complete.tolist() == [False]
    assert plan.decision_mask.tolist() == [False]
