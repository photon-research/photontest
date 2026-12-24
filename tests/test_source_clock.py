from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from photontest.engine.source_clock import (
    ScheduledClockContext,
    SourceClockMetadata,
    build_scheduled_clock_plan,
    build_scheduled_bar_context,
    build_scheduled_source_intervals,
    resolve_source_clock_metadata,
    resolve_scheduled_clocks,
)


def _strategy(*, decision_timeframe=None, bar_size=None):
    return SimpleNamespace(
        decision_timeframe=decision_timeframe,
        bar_size=bar_size,
    )


def _frame(*, attrs=None):
    dates = pd.date_range("2024-01-02 09:30", periods=4, freq="1min", tz="America/New_York")
    frame = pd.DataFrame(
        {"O": [1.0] * 4, "H": [1.0] * 4, "L": [1.0] * 4, "C": [1.0] * 4},
        index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]),
    )
    frame.attrs.update(attrs or {})
    return frame


def _windows(*ranges):
    return pd.DataFrame(
        ranges,
        columns=["session_id", "start", "end"],
    ).astype({
        "session_id": "int32",
        "start": "datetime64[ns, UTC]",
        "end": "datetime64[ns, UTC]",
    })


def _utc_frame(dates, *, timeframe="1m", bar_label="start"):
    dates = pd.DatetimeIndex(dates)
    frame = pd.DataFrame(
        {"O": [1.0] * len(dates), "H": [1.0] * len(dates), "L": [1.0] * len(dates), "C": [1.0] * len(dates)},
        index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]),
    )
    frame.attrs.update({"timeframe": timeframe, "bar_label": bar_label})
    return frame


def test_explicit_metadata_resolves_source_and_test_independently():
    frame = _frame(
        attrs={
            "timeframe": "m1",
            "bar_label": "close",
            "session_policy": {
                "kind": "equity_rth",
                "timezone": "America/New_York",
                "boundary": "09:30",
            },
        }
    )

    result = resolve_source_clock_metadata(
        frame,
        options={"timeframe": "1h"},
        strategies=[_strategy(decision_timeframe="1d")],
    )

    assert isinstance(result, SourceClockMetadata)
    assert result.source_timeframe == "1m"
    assert result.test_timeframe == "1h"
    assert result.bar_label == "end"
    assert result.timezone == "America/New_York"
    assert result.session == "equity_rth"
    assert result.session_boundary_time == "09:30"
    assert "source_timeframe:attrs.timeframe" in result.provenance


def test_attrs_and_cache_metadata_are_checked_against_managed_source_declaration():
    frame = SimpleNamespace(
        attrs={"timeframe": "m1", "bar_label": "start"},
        build_metadata={"timeframe": "1m"},
        all_dates=pd.date_range(
            "2024-01-02 09:30", periods=4, freq="1min", tz="America/New_York"
        ),
    )

    result = resolve_source_clock_metadata(
        frame,
        options={"flexdata_timeframe": "m1", "timeframe": "1h"},
        strategies=[_strategy(decision_timeframe="1d")],
    )

    assert result is not None
    assert result.source_timeframe == "1m"
    assert result.bar_label == "start"
    assert "source_timeframe:attrs.timeframe" in result.provenance


def test_cache_only_source_metadata_is_used_when_attrs_are_absent():
    cache = SimpleNamespace(
        attrs={},
        build_metadata={"timeframe": "1m", "bar_label": "end"},
        all_dates=pd.date_range(
            "2024-01-02 09:30", periods=4, freq="1min", tz="America/New_York"
        ),
    )
    result = resolve_source_clock_metadata(
        cache,
        options={"timeframe": "1h"},
        strategies=[_strategy(decision_timeframe="1d")],
    )
    assert result is not None
    assert result.source_timeframe == "1m"
    assert "source_timeframe:cache.build_metadata.timeframe" in result.provenance


def test_explicit_options_override_attrs_and_session_policy():
    frame = _frame(
        attrs={
            "timeframe": "1m",
            "bar_label": "start",
            "timezone": "America/New_York",
            "calendar": "XNYS",
            "session": "rth",
            "session_policy": {
                "kind": "equity_rth",
                "timezone": "America/New_York",
                "boundary": "09:30",
            },
        }
    )
    result = resolve_source_clock_metadata(
        frame,
        options={
            "timeframe": "1h",
            "bar_label": "end",
            "timezone": "UTC",
            "calendar": "XNAS",
            "session": "globex",
            "session_boundary_time": "10:15",
        },
        strategies=[_strategy(decision_timeframe="1d")],
    )
    assert result is not None
    assert result.bar_label == "end"
    assert result.timezone == "UTC"
    assert result.calendar == "XNAS"
    assert result.session == "globex"
    assert result.session_boundary_time == "10:15"


def test_managed_flexdata_timeframe_is_source_fallback():
    frame = _frame(attrs={"bar_label": "start"})
    result = resolve_source_clock_metadata(
        frame,
        options={"flexdata_timeframe": "m1", "timeframe": "1h"},
        strategies=[_strategy(decision_timeframe="1d")],
    )
    assert result is not None
    assert result.source_timeframe == "1m"
    assert "source_timeframe:options.flexdata_timeframe" in result.provenance


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("start", "start"), ("open", "start"), ("end", "end"), ("close", "end")],
)
def test_bar_label_aliases_are_normalized(raw, expected):
    frame = _frame(attrs={"timeframe": "1m", "bar_label": "close"})
    result = resolve_source_clock_metadata(
        frame,
        options={"timeframe": "1h", "bar_label": raw},
        strategies=[_strategy(decision_timeframe="1d")],
    )
    assert result is not None
    assert result.bar_label == expected


def test_legacy_without_explicit_decision_timeframe_ignores_garbage_metadata():
    frame = _frame(attrs={"timeframe": "not-a-timeframe", "bar_label": "invalid"})
    assert resolve_source_clock_metadata(
        frame,
        options={"timeframe": "also-invalid", "flexdata_timeframe": "bad"},
        strategies=[_strategy()],
    ) is None


def test_conflicting_source_timeframes_fail_after_canonicalization():
    frame = SimpleNamespace(
        attrs={"timeframe": "1m", "bar_label": "start"},
        build_metadata={"timeframe": "1h"},
        all_dates=pd.date_range(
            "2024-01-02 09:30", periods=4, freq="1min", tz="America/New_York"
        ),
    )
    with pytest.raises(ValueError, match="conflicting source timeframe"):
        resolve_source_clock_metadata(
            frame,
            options={"timeframe": "1h"},
            strategies=[_strategy(decision_timeframe="1d")],
        )


def test_conflicting_flexdata_source_timeframe_fails():
    frame = _frame(attrs={"timeframe": "1m", "bar_label": "start"})
    with pytest.raises(ValueError, match="conflicting source timeframe"):
        resolve_source_clock_metadata(
            frame,
            options={
                "flexdata_timeframe": "1h",
                "timeframe": "1h",
            },
            strategies=[_strategy(decision_timeframe="1d")],
        )


def test_explicit_path_requires_source_timeframe_and_bar_label():
    frame = _frame()
    with pytest.raises(ValueError, match="declared source timeframe"):
        resolve_source_clock_metadata(
            frame,
            options={"timeframe": "1h"},
            strategies=[_strategy(decision_timeframe="1d")],
        )

    frame.attrs["timeframe"] = "1m"
    with pytest.raises(ValueError, match="what a bar's time means"):
        resolve_source_clock_metadata(
            frame,
            options={"timeframe": "1h"},
            strategies=[_strategy(decision_timeframe="1d")],
        )


def test_naive_index_is_allowed_for_native_metadata_slice():
    frame = _frame(attrs={"timeframe": "1m", "bar_label": "end"})
    naive_dates = frame.index.get_level_values("date").tz_localize(None)
    frame.index = pd.MultiIndex.from_product(
        [naive_dates, ["AAA"]], names=["date", "symbol"]
    )
    result = resolve_source_clock_metadata(
        frame,
        options={"timeframe": "1h"},
        strategies=[_strategy(decision_timeframe="1d")],
    )
    assert result is not None
    assert result.timezone is None


def test_source_derives_test_and_strategy_independently():
    frame = _frame(attrs={"timeframe": "5m", "bar_label": "start"})
    result = resolve_source_clock_metadata(
        frame,
        options={"timeframe": "20m"},
        strategies=[_strategy(decision_timeframe="1h")],
    )
    assert result is not None
    assert (result.source_timeframe, result.test_timeframe) == ("5m", "20m")


def test_invalid_boundary_is_rejected():
    frame = _frame(
        attrs={"timeframe": "1m", "bar_label": "start", "session_boundary_time": "25:00"}
    )
    with pytest.raises(ValueError, match="invalid session boundary"):
        resolve_source_clock_metadata(
            frame,
            options={"timeframe": "1h"},
            strategies=[_strategy(decision_timeframe="1d")],
        )


def test_invalid_bar_label_is_rejected():
    frame = _frame(attrs={"timeframe": "1m", "bar_label": "middle"})
    with pytest.raises(ValueError, match="source bar_label"):
        resolve_source_clock_metadata(
            frame,
            options={"timeframe": "1h"},
            strategies=[_strategy(decision_timeframe="1d")],
        )


def test_scheduled_intervals_clip_regular_nyse_final_hour():
    windows = _windows(
        (20250102, "2025-01-02 14:30Z", "2025-01-02 21:00Z"),
    )
    supplied = pd.date_range(
        "2025-01-02 14:30Z", "2025-01-02 21:00Z", freq="1h", inclusive="left"
    )
    starts, ends = build_scheduled_source_intervals(
        supplied,
        source_timeframe="1h",
        bar_label="start",
        trading_windows=windows,
    )
    assert starts[-1] == pd.Timestamp("2025-01-02 20:30Z")
    assert ends[-1] == pd.Timestamp("2025-01-02 21:00Z")
    assert len(starts) == 7


def test_scheduled_intervals_clip_half_day_final_bar():
    windows = _windows(
        (20251128, "2025-11-28 14:30Z", "2025-11-28 18:00Z"),
    )
    supplied = pd.date_range(
        "2025-11-28 14:30Z", "2025-11-28 18:00Z", freq="1h", inclusive="left"
    )
    starts, ends = build_scheduled_source_intervals(
        supplied,
        source_timeframe="1h",
        bar_label="open",
        trading_windows=windows,
    )
    assert starts[-1] == pd.Timestamp("2025-11-28 17:30Z")
    assert ends[-1] == pd.Timestamp("2025-11-28 18:00Z")
    assert len(starts) == 4


def test_missing_opening_bar_stays_missing_but_known_anchor_is_retained():
    windows = _windows(
        (20250102, "2025-01-02 14:30Z", "2025-01-02 21:00Z"),
    )
    supplied = pd.date_range(
        "2025-01-02 15:30Z", "2025-01-02 20:30Z", freq="1h", inclusive="left"
    )
    starts, ends = build_scheduled_source_intervals(
        supplied,
        source_timeframe="1h",
        bar_label="start",
        trading_windows=windows,
    )
    assert starts[0] == pd.Timestamp("2025-01-02 15:30Z")
    assert ends[0] == pd.Timestamp("2025-01-02 16:30Z")
    assert len(starts) == 5


def test_start_and_end_labels_map_to_identical_intervals():
    windows = _windows(
        (20250102, "2025-01-02 14:30Z", "2025-01-02 17:00Z"),
    )
    start_labels = pd.date_range(
        "2025-01-02 14:30Z", "2025-01-02 17:00Z", freq="1h", inclusive="left"
    )
    expected_starts = start_labels
    expected_ends = pd.DatetimeIndex(
        ["2025-01-02 15:30Z", "2025-01-02 16:30Z", "2025-01-02 17:00Z"]
    )
    starts_from_start, ends_from_start = build_scheduled_source_intervals(
        expected_starts,
        source_timeframe="1h",
        bar_label="start",
        trading_windows=windows,
    )
    starts_from_end, ends_from_end = build_scheduled_source_intervals(
        expected_ends,
        source_timeframe="1h",
        bar_label="close",
        trading_windows=windows,
    )
    assert starts_from_start.equals(starts_from_end)
    assert ends_from_start.equals(ends_from_end)


def test_lunch_break_does_not_bridge_xhkg_windows():
    windows = _windows(
        (20250106, "2025-01-06 01:30Z", "2025-01-06 04:00Z"),
        (20250106, "2025-01-06 05:00Z", "2025-01-06 08:00Z"),
    )
    supplied = pd.DatetimeIndex(
        [
            "2025-01-06 01:30Z",
            "2025-01-06 02:30Z",
            "2025-01-06 03:30Z",
            "2025-01-06 05:00Z",
            "2025-01-06 06:00Z",
            "2025-01-06 07:00Z",
        ]
    )
    starts, ends = build_scheduled_source_intervals(
        supplied,
        source_timeframe="1h",
        bar_label="start",
        trading_windows=windows,
    )
    assert pd.Timestamp("2025-01-06 04:00Z") not in starts
    assert ends[2] == pd.Timestamp("2025-01-06 04:00Z")
    assert starts[3] == pd.Timestamp("2025-01-06 05:00Z")


def test_off_grid_source_label_is_rejected():
    windows = _windows(
        (20250102, "2025-01-02 14:30Z", "2025-01-02 18:00Z"),
    )
    with pytest.raises(ValueError, match="off-grid"):
        build_scheduled_source_intervals(
            pd.DatetimeIndex(["2025-01-02 14:45Z"]),
            source_timeframe="1h",
            bar_label="start",
            trading_windows=windows,
        )


def test_duplicate_and_nonmonotonic_source_labels_are_rejected():
    windows = _windows(
        (20250102, "2025-01-02 14:30Z", "2025-01-02 18:00Z"),
    )
    with pytest.raises(ValueError, match="unique"):
        build_scheduled_source_intervals(
            pd.DatetimeIndex(["2025-01-02 14:30Z", "2025-01-02 14:30Z"]),
            source_timeframe="1h",
            bar_label="start",
            trading_windows=windows,
        )
    with pytest.raises(ValueError, match="monotonically"):
        build_scheduled_source_intervals(
            pd.DatetimeIndex(["2025-01-02 15:30Z", "2025-01-02 14:30Z"]),
            source_timeframe="1h",
            bar_label="start",
            trading_windows=windows,
        )


def test_overlapping_trading_windows_are_rejected():
    windows = _windows(
        (20250102, "2025-01-02 14:30Z", "2025-01-02 16:00Z"),
        (20250102, "2025-01-02 15:30Z", "2025-01-02 18:00Z"),
    )
    with pytest.raises(ValueError, match="overlap"):
        build_scheduled_source_intervals(
            pd.DatetimeIndex(["2025-01-02 14:30Z"]),
            source_timeframe="1h",
            bar_label="start",
            trading_windows=windows,
        )


def test_naive_source_labels_require_timezone_with_aware_windows():
    windows = _windows(
        (20250102, "2025-01-02 14:30Z", "2025-01-02 16:30Z"),
    )
    with pytest.raises(ValueError, match="require timezone"):
        build_scheduled_source_intervals(
            pd.DatetimeIndex(["2025-01-02 09:30"]),
            source_timeframe="1h",
            bar_label="start",
            trading_windows=windows,
        )


def test_naive_new_york_labels_are_localized_once_and_return_utc():
    windows = _windows(
        (20250310, "2025-03-10 13:30Z", "2025-03-10 15:30Z"),
    )
    starts, ends = build_scheduled_source_intervals(
        pd.DatetimeIndex(["2025-03-10 09:30", "2025-03-10 10:30"]),
        source_timeframe="1h",
        bar_label="start",
        trading_windows=windows,
        timezone="America/New_York",
    )
    assert str(starts.tz) == "UTC"
    assert starts[0] == pd.Timestamp("2025-03-10 13:30Z")
    assert ends[-1] == pd.Timestamp("2025-03-10 15:30Z")


@pytest.mark.parametrize("raw", ["2025-11-02 01:30", "2025-03-09 02:30"])
def test_ambiguous_or_nonexistent_dst_labels_are_rejected(raw):
    windows = _windows(
        (20250102, "2025-01-02 00:00Z", "2025-01-02 08:00Z"),
    )
    with pytest.raises(ValueError, match="localize"):
        build_scheduled_source_intervals(
            pd.DatetimeIndex([raw]),
            source_timeframe="1h",
            bar_label="start",
            trading_windows=windows,
            timezone="America/New_York",
        )


@pytest.mark.parametrize(
    ("source_timeframe", "expected_count"),
    [("1m", 3), ("m1", 3), ("8h", 2)],
)
def test_intraday_duration_aliases_are_supported(source_timeframe, expected_count):
    end = "2025-01-02 00:03Z" if source_timeframe in {"1m", "m1"} else "2025-01-02 10:00Z"
    labels = (
        pd.date_range("2025-01-02 00:00Z", end, freq="1min", inclusive="left")
        if source_timeframe in {"1m", "m1"}
        else pd.date_range("2025-01-02 00:00Z", end, freq="8h", inclusive="left")
    )
    windows = _windows((20250102, "2025-01-02 00:00Z", end))
    starts, _ = build_scheduled_source_intervals(
        labels,
        source_timeframe=source_timeframe,
        bar_label="start",
        trading_windows=windows,
    )
    assert len(starts) == expected_count


def test_calendar_source_timeframe_is_rejected_for_interval_construction():
    windows = _windows(
        (20250102, "2025-01-02 14:30Z", "2025-01-02 21:00Z"),
    )
    with pytest.raises(ValueError, match="intraday source_timeframe"):
        build_scheduled_source_intervals(
            pd.DatetimeIndex(["2025-01-02 14:30Z"]),
            source_timeframe="1d",
            bar_label="start",
            trading_windows=windows,
        )


def test_scheduled_source_intervals_compare_instants_across_datetime_units():
    windows = _windows((20250102, "2025-01-02 14:30Z", "2025-01-02 21:00Z"))
    windows["start"] = windows["start"].dt.as_unit("us")
    labels = pd.DatetimeIndex(["2025-01-02 15:30Z", "2025-01-02 21:00Z"]).as_unit("us")
    starts, ends = build_scheduled_source_intervals(
        labels, source_timeframe="1h", bar_label="end", trading_windows=windows
    )
    assert starts.tolist() == [pd.Timestamp("2025-01-02 14:30Z"), pd.Timestamp("2025-01-02 20:30Z")]
    assert ends.tolist() == labels.tolist()


def test_scheduled_clock_plans_build_intraday_targets_independently():
    windows = _windows((20250102, "2025-01-02 00:00Z", "2025-01-02 01:05Z"))
    source_starts = pd.date_range(
        "2025-01-02 00:00Z", "2025-01-02 01:05Z", freq="1min", inclusive="left"
    )
    source_ends = source_starts + pd.Timedelta(minutes=1)

    test_plan = build_scheduled_clock_plan(
        source_starts,
        source_ends,
        trading_windows=windows,
        timeframe="20m",
        periods_per_year=1_000.0,
    )
    strategy_plan = build_scheduled_clock_plan(
        source_starts,
        source_ends,
        trading_windows=windows,
        timeframe="30m",
        periods_per_year=1_000.0,
    )

    assert test_plan.scheduled_period_starts.tolist() == [
        pd.Timestamp("2025-01-02 00:00Z"),
        pd.Timestamp("2025-01-02 00:20Z"),
        pd.Timestamp("2025-01-02 00:40Z"),
        pd.Timestamp("2025-01-02 01:00Z"),
    ]
    assert strategy_plan.scheduled_period_starts.tolist() == [
        pd.Timestamp("2025-01-02 00:00Z"),
        pd.Timestamp("2025-01-02 00:30Z"),
        pd.Timestamp("2025-01-02 01:00Z"),
    ]
    assert test_plan.period_complete.tolist() == [True, True, True, True]
    assert strategy_plan.period_complete.tolist() == [True, True, True]


def test_scheduled_daily_clock_owns_all_session_windows_without_bridging_break():
    windows = _windows(
        (20250102, "2025-01-02 00:00Z", "2025-01-02 02:00Z"),
        (20250102, "2025-01-02 03:00Z", "2025-01-02 04:00Z"),
        (20250103, "2025-01-03 00:00Z", "2025-01-03 02:00Z"),
    )
    source_starts = pd.DatetimeIndex(
        [
            "2025-01-02 00:00Z",
            "2025-01-02 01:00Z",
            "2025-01-02 03:00Z",
            "2025-01-03 00:00Z",
            "2025-01-03 01:00Z",
        ]
    )
    source_ends = pd.DatetimeIndex(
        [
            "2025-01-02 01:00Z",
            "2025-01-02 02:00Z",
            "2025-01-02 04:00Z",
            "2025-01-03 01:00Z",
            "2025-01-03 02:00Z",
        ]
    )
    plan = build_scheduled_clock_plan(
        source_starts,
        source_ends,
        trading_windows=windows,
        timeframe="1d",
        periods_per_year=252,
    )

    assert plan.period_complete.tolist() == [True, True]
    assert plan.scheduled_period_starts.tolist() == [
        pd.Timestamp("2025-01-02 00:00Z"),
        pd.Timestamp("2025-01-03 00:00Z"),
    ]
    assert plan.scheduled_period_ends.tolist() == [
        pd.Timestamp("2025-01-02 04:00Z"),
        pd.Timestamp("2025-01-03 02:00Z"),
    ]
    assert plan.decision_mask.tolist() == [False, False, True, False, True]


def test_scheduled_daily_clock_marks_missing_opening_period_incomplete_only():
    windows = _windows(
        (20250102, "2025-01-02 00:00Z", "2025-01-02 02:00Z"),
        (20250103, "2025-01-03 00:00Z", "2025-01-03 02:00Z"),
    )
    source_starts = pd.DatetimeIndex(
        ["2025-01-02 01:00Z", "2025-01-03 00:00Z", "2025-01-03 01:00Z"]
    )
    source_ends = pd.DatetimeIndex(
        ["2025-01-02 02:00Z", "2025-01-03 01:00Z", "2025-01-03 02:00Z"]
    )
    plan = build_scheduled_clock_plan(
        source_starts,
        source_ends,
        trading_windows=windows,
        timeframe="daily",
        periods_per_year=252,
    )

    assert plan.period_complete.tolist() == [False, True]
    assert plan.leading_incomplete is True
    assert plan.trailing_incomplete is False
    assert plan.decision_mask.tolist() == [False, False, True]


def test_scheduled_intraday_clock_keeps_split_windows_separate():
    windows = _windows(
        (20250102, "2025-01-02 00:00Z", "2025-01-02 02:00Z"),
        (20250102, "2025-01-02 03:00Z", "2025-01-02 05:00Z"),
    )
    source_starts = pd.DatetimeIndex(
        [
            "2025-01-02 00:00Z",
            "2025-01-02 01:00Z",
            "2025-01-02 03:00Z",
            "2025-01-02 04:00Z",
        ]
    )
    source_ends = source_starts + pd.Timedelta(hours=1)
    plan = build_scheduled_clock_plan(
        source_starts,
        source_ends,
        trading_windows=windows,
        timeframe="1h",
        periods_per_year=1_000.0,
    )

    assert plan.scheduled_period_starts.tolist() == [
        pd.Timestamp("2025-01-02 00:00Z"),
        pd.Timestamp("2025-01-02 01:00Z"),
        pd.Timestamp("2025-01-02 03:00Z"),
        pd.Timestamp("2025-01-02 04:00Z"),
    ]
    assert plan.period_complete.tolist() == [True, True, True, True]


def test_resolve_scheduled_clocks_builds_minimal_calendar_context():
    source_dates = pd.date_range(
        "2025-01-02 14:30Z", "2025-01-02 14:34Z", freq="1min", inclusive="left"
    )
    context = resolve_scheduled_clocks(
        _utc_frame(source_dates),
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
        },
        strategies=[_strategy(decision_timeframe="1d")],
    )

    assert isinstance(context, ScheduledClockContext)
    assert context.calendar_timezone == "America/New_York"
    assert context.metadata.calendar == "XNYS"
    assert context.source_starts.tolist() == source_dates.tolist()
    assert context.test_plan.bar_size == "1h"
    assert context.strategy_plans[0].bar_size == "1d"
    assert 20250102 in context.trading_windows["session_id"].tolist()


def test_resolve_scheduled_clocks_assigns_overnight_source_to_calendar_session():
    source_dates = pd.date_range(
        "2025-01-05 23:00Z", "2025-01-05 23:02Z", freq="1min", inclusive="left"
    )
    context = resolve_scheduled_clocks(
        _utc_frame(source_dates),
        options={
            "timeframe": "1h",
            "calendar": "CME_Equity",
            "timezone": "UTC",
        },
        strategies=[_strategy(decision_timeframe="1d")],
    )

    assert context.source_starts.tolist() == source_dates.tolist()
    assert 20250106 in context.trading_windows["session_id"].tolist()
    assert context.strategy_plans[0].scheduled_period_ends.tolist() == [
        pd.Timestamp("2025-01-06 22:00Z")
    ]


def test_resolve_scheduled_clocks_reuses_identical_strategy_target_plans():
    source_dates = pd.date_range(
        "2025-01-02 14:30Z", "2025-01-02 14:34Z", freq="1min", inclusive="left"
    )
    context = resolve_scheduled_clocks(
        _utc_frame(source_dates),
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
        },
        strategies=[
            _strategy(decision_timeframe="1d"),
            _strategy(decision_timeframe="daily"),
        ],
    )

    assert context.strategy_plans[0] is context.strategy_plans[1]
    assert [plan.bar_size for plan in context.strategy_plans] == ["1d", "1d"]


def test_resolve_scheduled_clocks_weekly_plan_needs_missing_monday():
    source_dates = []
    for day in ("2025-01-14", "2025-01-15", "2025-01-16", "2025-01-17"):
        source_dates.extend(
            pd.date_range(day + " 14:30Z", day + " 21:00Z", freq="1h", inclusive="left")
        )
    context = resolve_scheduled_clocks(
        _utc_frame(pd.DatetimeIndex(source_dates), timeframe="1h"),
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
        },
        strategies=[_strategy(decision_timeframe="1w")],
    )

    weekly = context.strategy_plans[0]
    assert weekly.bar_size == "1w"
    assert weekly.period_complete.tolist() == [False]
    assert weekly.leading_incomplete is True
    assert weekly.trailing_incomplete is True


def test_resolve_scheduled_clocks_partial_month_cannot_complete():
    source_dates = pd.date_range(
        "2025-02-18 14:30Z", "2025-02-18 21:00Z", freq="1h", inclusive="left"
    )
    context = resolve_scheduled_clocks(
        _utc_frame(source_dates, timeframe="1h"),
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
        },
        strategies=[_strategy(decision_timeframe="1mo")],
    )

    monthly = context.strategy_plans[0]
    assert monthly.bar_size == "1mo"
    assert monthly.period_complete.tolist() == [False]
    assert len(context.trading_windows["session_id"].unique()) > 1


def test_resolve_scheduled_clocks_uses_first_observed_when_calendar_is_missing():
    frame = _utc_frame(
        pd.date_range(
            "2025-01-02 14:30Z", "2025-01-02 14:34Z", freq="1min", inclusive="left"
        )
    )
    context = resolve_scheduled_clocks(
        frame,
        options={"timeframe": "1h", "timezone": "UTC"},
        strategies=[_strategy(decision_timeframe="1d")],
    )
    assert context.metadata.calendar is None
    assert "clock_schedule:first_observed" in context.metadata.provenance


def test_resolve_scheduled_clocks_legacy_path_returns_none_before_calendar_lookup():
    frame = _utc_frame(
        pd.date_range(
            "2025-01-02 14:30Z", "2025-01-02 14:34Z", freq="1min", inclusive="left"
        )
    )
    frame.attrs.update({"timeframe": "invalid", "bar_label": "invalid"})
    assert resolve_scheduled_clocks(
        frame,
        options={"timeframe": "invalid", "calendar": "unknown"},
        strategies=[_strategy()],
    ) is None


def test_overnight_calendar_counters_do_not_reset_at_local_midnight():
    windows = _windows(
        (20250106, "2025-01-05 23:00Z", "2025-01-06 22:00Z"),
        (20250107, "2025-01-06 23:00Z", "2025-01-07 22:00Z"),
    )
    ends = pd.date_range("2025-01-06 00:00Z", "2025-01-06 22:00Z", freq="1h")
    vectors = build_scheduled_bar_context(
        ends, trading_windows=windows, calendar_timezone="America/Chicago"
    )
    assert vectors["SessionId"].tolist() == [20250106] * 23
    assert vectors["SessionBarNum"].tolist() == list(range(1, 24))
    assert vectors["BarsLeft"].tolist() == list(range(22, -1, -1))
    assert vectors["EndOfDay"].sum() == 1
    assert vectors["EndOfDay"][-1] == 1
    assert vectors["EndOfWeek"].sum() == 0
    assert vectors["BarTime"][0] == 1800
    assert vectors["BarTime"][-1] == 1600


def test_hourly_test_annualization_override_does_not_leak_to_four_hour_strategy():
    frame = _utc_frame(pd.date_range("2025-11-28 14:30Z", periods=2, freq="min"))
    context = resolve_scheduled_clocks(
        frame, options={"timeframe": "1h", "calendar": "NYSE", "bars_per_session": 7},
        strategies=[_strategy(decision_timeframe="4h")],
    )
    assert context.test_plan.bars_per_year == 252 * 7
    assert context.strategy_plans[0].bars_per_year == 252 * 2


def test_equivalence_does_not_lower_coarse_test_grid_to_daily_fallback():
    from photontest.engine.source_clock import normalize_existing_clock_path
    strategies = [_strategy(decision_timeframe="1w")]
    normalized = normalize_existing_clock_path(strategies, _frame(), options={"timeframe": "1w"})
    assert normalized[0] is strategies[0]
    assert normalized[0].decision_timeframe == "1w"


def test_declared_daily_source_maps_utc_date_labels_without_local_date_shift():
    frame = _utc_frame(
        pd.DatetimeIndex(["2025-01-06 00:00Z"]),
        timeframe="1d",
        bar_label="end",
    )
    context = resolve_scheduled_clocks(
        frame,
        options={
            "timeframe": "1d",
            "calendar": "XNYS",
            "timezone": "America/New_York",
        },
        strategies=[_strategy(decision_timeframe="1d")],
    )

    assert context.metadata.source_timeframe == "1d"
    assert "clock_schedule:calendar_daily_source" in context.metadata.provenance
    assert context.source_starts.tolist() == [pd.Timestamp("2025-01-06 14:30Z")]
    assert context.source_ends.tolist() == [pd.Timestamp("2025-01-06 21:00Z")]
    assert context.test_plan.period_complete.tolist() == [True]


def test_declared_daily_source_uses_date_label_convention_without_bar_label():
    frame = _utc_frame(
        pd.DatetimeIndex(["2025-01-06 00:00Z"]),
        timeframe="1d",
        bar_label="end",
    )
    frame.attrs.pop("bar_label")
    context = resolve_scheduled_clocks(
        frame,
        options={"timeframe": "1d", "calendar": "XNYS", "timezone": "UTC"},
        strategies=[_strategy(decision_timeframe="1d")],
    )

    assert context.metadata.bar_label == "date"
    assert "bar_label:daily_date_label" in context.metadata.provenance
    assert context.test_plan.period_complete.tolist() == [True]


def test_declared_daily_source_still_rejects_invalid_explicit_bar_label():
    frame = _utc_frame(
        pd.DatetimeIndex(["2025-01-06 00:00Z"]),
        timeframe="1d",
        bar_label="middle",
    )
    with pytest.raises(ValueError, match="source bar_label"):
        resolve_source_clock_metadata(
            frame,
            options={"timeframe": "1d", "calendar": "XNYS", "timezone": "UTC"},
            strategies=[_strategy(decision_timeframe="1d")],
        )


def test_declared_daily_source_weekly_plan_marks_missing_monday_and_final_partial():
    # 2025-01-09 was a declared XNYS closure.  The first week is complete
    # with its four sessions; the second week is missing Monday and Friday.
    labels = pd.DatetimeIndex(
        [
            "2025-01-06 00:00Z",
            "2025-01-07 00:00Z",
            "2025-01-08 00:00Z",
            "2025-01-10 00:00Z",
            "2025-01-14 00:00Z",
            "2025-01-15 00:00Z",
            "2025-01-16 00:00Z",
        ]
    )
    context = resolve_scheduled_clocks(
        _utc_frame(labels, timeframe="1d", bar_label="end"),
        options={"timeframe": "1w", "calendar": "XNYS", "timezone": "UTC"},
        strategies=[_strategy(decision_timeframe="1w")],
    )

    weekly = context.strategy_plans[0]
    assert weekly.period_complete.tolist() == [True, False]
    assert weekly.leading_incomplete is False
    assert weekly.trailing_incomplete is True


def test_declared_daily_source_middle_week_gap_does_not_poison_later_complete_week():
    labels = pd.DatetimeIndex(
        [
            # Complete first week (four sessions because 2025-01-09 was closed).
            "2025-01-06 00:00Z",
            "2025-01-07 00:00Z",
            "2025-01-08 00:00Z",
            "2025-01-10 00:00Z",
            # Missing the Wednesday session in the middle week.
            "2025-01-13 00:00Z",
            "2025-01-14 00:00Z",
            "2025-01-16 00:00Z",
            "2025-01-17 00:00Z",
            # Complete later week (2025-01-20 was the scheduled holiday).
            "2025-01-21 00:00Z",
            "2025-01-22 00:00Z",
            "2025-01-23 00:00Z",
            "2025-01-24 00:00Z",
        ]
    )
    context = resolve_scheduled_clocks(
        _utc_frame(labels, timeframe="1d", bar_label="end"),
        options={"timeframe": "1w", "calendar": "XNYS", "timezone": "UTC"},
        strategies=[_strategy(decision_timeframe="1w")],
    )

    weekly = context.strategy_plans[0]
    assert weekly.period_complete.tolist() == [True, False, True]
    assert weekly.trailing_incomplete is False


def test_declared_daily_source_monthly_plan_marks_partial_final_month():
    from photontest.bar_context import resolve_calendar_trading_windows

    january = resolve_calendar_trading_windows("XNYS", "2025-01-01", "2025-01-31")
    labels = pd.DatetimeIndex(
        [
            *[
                pd.Timestamp(str(session), tz="UTC")
                for session in january["session_id"].drop_duplicates()
            ],
            pd.Timestamp("2025-02-03 00:00Z"),
        ]
    )
    context = resolve_scheduled_clocks(
        _utc_frame(labels, timeframe="1d", bar_label="end"),
        options={"timeframe": "1mo", "calendar": "XNYS", "timezone": "UTC"},
        strategies=[_strategy(decision_timeframe="1mo")],
    )

    monthly = context.strategy_plans[0]
    assert monthly.period_complete.tolist() == [True, False]
    assert monthly.trailing_incomplete is True


def test_declared_daily_source_covers_calendar_lunch_as_one_full_session():
    frame = _utc_frame(
        pd.DatetimeIndex(["2025-01-02 00:00Z"]),
        timeframe="1d",
        bar_label="end",
    )
    context = resolve_scheduled_clocks(
        frame,
        options={"timeframe": "1d", "calendar": "XHKG", "timezone": "UTC"},
        strategies=[_strategy(decision_timeframe="1d")],
    )

    session_windows = context.trading_windows[
        context.trading_windows["session_id"] == 20250102
    ]
    assert len(session_windows) == 2
    assert context.source_starts.tolist() == [pd.Timestamp("2025-01-02 01:30Z")]
    assert context.source_ends.tolist() == [pd.Timestamp("2025-01-02 08:00Z")]
    assert context.test_plan.period_complete.tolist() == [True]


def test_daily_source_rejects_intraday_target_before_interval_construction():
    frame = _utc_frame(
        pd.DatetimeIndex(["2025-01-02 00:00Z"]),
        timeframe="1d",
        bar_label="end",
    )
    with pytest.raises(ValueError, match="calendar source.*intraday test_timeframe"):
        resolve_scheduled_clocks(
            frame,
            options={"timeframe": "1h", "calendar": "XNYS", "timezone": "UTC"},
            strategies=[_strategy(decision_timeframe="1h")],
        )


@pytest.mark.parametrize("expression", ["SessionMin > 60", "SessionBar == 2", "Hour == 10", "Minute == 30", "BarDateTime > 202501060900"])
def test_bare_intraday_identifiers_require_clock_preparation(expression):
    from photontest.engine.source_clock import has_expression_clock_bindings
    strategy = SimpleNamespace(entry_setup=expression)
    assert has_expression_clock_bindings([strategy], {})


def test_identifier_substring_does_not_create_clock_binding():
    from photontest.engine.source_clock import has_expression_clock_bindings
    assert not has_expression_clock_bindings([SimpleNamespace(entry_setup="HourlyTrend > 0")], {})


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("Extern(@B, Shares = 0)", False),
        ("Extern(@B, Shares == 0)", False),
        ("Extern(~Daily, C)", True),
    ],
)
def test_extern_clock_binding_scan_normalizes_legacy_equality(
    expression: str, expected: bool
):
    from photontest.engine.source_clock import has_expression_clock_bindings

    strategy = SimpleNamespace(entry_setup=expression)
    assert has_expression_clock_bindings([strategy], {}) is expected


def test_explicit_supplied_history_rejects_a_conflicting_declared_adjustment_basis():
    fine = _frame(attrs={'timeframe': '1m', 'bar_label': 'start', 'adjustment_policy': 'Capital'})
    daily = pd.DataFrame()
    daily.attrs['adjustment_policy'] = 'TotalReturn'
    with pytest.raises(ValueError, match='adjustment basis.*conflicts'):
        resolve_source_clock_metadata(fine, options={'timeframe': '1h', 'tf_data': {'1d': daily}},
                                      strategies=[_strategy(decision_timeframe='1d')])
    daily.attrs['adjustment_policy'] = 'Capital'
    assert resolve_source_clock_metadata(fine, options={'timeframe': '1h', 'tf_data': {'1d': daily}},
                                         strategies=[_strategy(decision_timeframe='1d')]) is not None
