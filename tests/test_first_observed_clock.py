from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.engine.source_clock import resolve_scheduled_clocks


def _strategy(timeframe: str) -> SimpleNamespace:
    return SimpleNamespace(bar_size=None, decision_timeframe=timeframe)


def _frame(labels, *, timeframe: str, bar_label: str = "start") -> pd.DataFrame:
    labels = pd.DatetimeIndex(labels)
    frame = pd.DataFrame(
        {name: np.ones(len(labels), dtype=float) for name in ("O", "H", "L", "C", "V")},
        index=pd.MultiIndex.from_product([labels, ["AAA"]], names=["date", "symbol"]),
    )
    frame.attrs.update(timeframe=timeframe, bar_label=bar_label)
    return frame


def _resolve(frame: pd.DataFrame, *, test_timeframe: str = "1h", strategy_timeframe: str = "1h",
             bars_per_session: int | None = None):
    options = {"timeframe": test_timeframe}
    if bars_per_session is not None:
        options["bars_per_session"] = bars_per_session
    return resolve_scheduled_clocks(
        frame,
        options=options,
        strategies=[_strategy(strategy_timeframe)],
    )


def test_first_observed_start_and_end_labels_resolve_same_intervals():
    starts = pd.date_range("2025-01-02 09:30Z", periods=3, freq="1min")
    start_context = _resolve(_frame(starts, timeframe="1m", bar_label="start"))
    end_context = _resolve(
        _frame(starts + pd.Timedelta(minutes=1), timeframe="1m", bar_label="end")
    )

    assert start_context.source_starts.equals(end_context.source_starts)
    assert start_context.source_ends.equals(end_context.source_ends)
    assert "clock_schedule:first_observed" in start_context.metadata.provenance


def test_first_observed_intraday_clock_anchors_at_late_first_bar():
    labels = pd.date_range("2025-01-02 10:05Z", periods=5, freq="1min")
    context = _resolve(_frame(labels, timeframe="1m"))

    assert context.test_plan.scheduled_period_starts.tolist() == [
        pd.Timestamp("2025-01-02 10:05Z")
    ]
    assert context.test_plan.scheduled_period_ends.tolist() == [
        pd.Timestamp("2025-01-02 11:05Z")
    ]
    assert context.test_plan.period_complete.tolist() == [False]


def test_first_observed_intraday_full_width_final_period_can_complete_but_partial_cannot():
    full = _resolve(
        _frame(
            pd.date_range("2025-01-02 09:30Z", periods=60, freq="1min"),
            timeframe="1m",
        )
    )
    partial = _resolve(
        _frame(
            pd.date_range("2025-01-02 09:30Z", periods=30, freq="1min"),
            timeframe="1m",
        )
    )

    assert full.test_plan.period_complete.tolist() == [True]
    assert partial.test_plan.period_complete.tolist() == [False]
    assert full.test_plan.scheduled_period_ends[0] == pd.Timestamp("2025-01-02 10:30Z")
    assert partial.test_plan.scheduled_period_ends[0] == pd.Timestamp("2025-01-02 10:30Z")


def test_first_observed_daily_completion_is_published_when_observable_without_a_declaration():
    """Q6: a later session is future data, not proof back at the earlier session's last bar.
    Two-bar sessions meet no declaration (the equity default is 7 hourly bars, no bar reaches
    midnight): a day's completion is published on the next session's first bar."""
    first_two = pd.DatetimeIndex([
        pd.Timestamp("2025-01-02 09:00Z"), pd.Timestamp("2025-01-02 10:00Z"),
        pd.Timestamp("2025-01-03 09:00Z"), pd.Timestamp("2025-01-03 10:00Z"),
    ])
    appended_labels = first_two.append(pd.DatetimeIndex([
        pd.Timestamp("2025-01-06 09:00Z"), pd.Timestamp("2025-01-06 10:00Z"),
    ]))

    def plan(labels, **kwargs):
        return _resolve(_frame(labels, timeframe="1h"), test_timeframe="1h",
                        strategy_timeframe="1d", **kwargs).strategy_plans[0]

    short, longer = plan(first_two), plan(appended_labels)
    assert short.period_complete.tolist() == [True, False]
    assert longer.period_complete.tolist() == [True, True, False]
    assert np.flatnonzero(short.decision_mask).tolist() == [2]
    assert np.flatnonzero(longer.decision_mask).tolist() == [2, 4]
    assert longer.available_period_index.tolist() == [-1, -1, 0, 0, 1, 1]
    # The NextOpen row follows the decision bar; the decision row owns the next period.
    assert longer.next_execution_row.tolist()[2] == 3
    assert "completion_published_next_period" in longer.diagnostics
    # Appending a session leaves every earlier row unchanged.
    for name in ("decision_mask", "available_period_index", "next_execution_row"):
        np.testing.assert_array_equal(getattr(short, name)[:3], getattr(longer, name)[:3], err_msg=name)
    # A session missing its tail publishes at the same row, never back at its last bar.
    gap = plan(first_two.delete(1))
    assert np.flatnonzero(gap.decision_mask).tolist() == [1]


def test_first_observed_daily_completion_with_a_declared_session():
    """A declared session completes at its own last bar; a session missing its declared tail
    is known complete only when the next session starts (1e: each session on its own)."""
    first_two = pd.DatetimeIndex([
        pd.Timestamp("2025-01-02 09:00Z"), pd.Timestamp("2025-01-02 10:00Z"),
        pd.Timestamp("2025-01-03 09:00Z"), pd.Timestamp("2025-01-03 10:00Z"),
    ])

    def plan(labels):
        return _resolve(_frame(labels, timeframe="1h"), test_timeframe="1h",
                        strategy_timeframe="1d", bars_per_session=2).strategy_plans[0]

    full = plan(first_two)
    assert full.period_complete.tolist() == [True, True]
    assert np.flatnonzero(full.decision_mask).tolist() == [1, 3]
    assert "completion_published_next_period" not in full.diagnostics
    tail = plan(first_two.delete(1))
    assert tail.period_complete.tolist() == [True, True]
    assert np.flatnonzero(tail.decision_mask).tolist() == [1, 2]
    # The session boundary is a declaration too: a 24-bar UTC day reaches midnight.
    day = pd.date_range("2025-01-02 00:00Z", periods=48, freq="h")
    utc = _resolve(_frame(day, timeframe="1h"), strategy_timeframe="1d").strategy_plans[0]
    assert utc.period_complete.tolist() == [True, True]
    assert np.flatnonzero(utc.decision_mask).tolist() == [23, 47]


def test_first_observed_gap_is_incomplete_and_not_a_declared_break():
    labels = pd.DatetimeIndex([
        pd.Timestamp("2025-01-02 09:30Z"), pd.Timestamp("2025-01-02 09:32Z"),
        pd.Timestamp("2025-01-03 09:30Z"), pd.Timestamp("2025-01-03 09:31Z"),
    ])
    context = _resolve(
        _frame(labels, timeframe="1m"),
        test_timeframe="1h",
        strategy_timeframe="1d",
    )

    assert context.strategy_plans[0].period_complete.tolist() == [False, False]
    # Two declared one-minute bars per session: 1/3 is complete, the gapped 1/2 is not.
    declared = _resolve(_frame(labels, timeframe="1m"), test_timeframe="1m", strategy_timeframe="1d",
                        bars_per_session=2)
    assert declared.strategy_plans[0].period_complete.tolist() == [False, True]


def test_first_observed_naive_timezone_is_localized_but_unzoned_stays_naive():
    labels = pd.date_range("2025-01-02 09:30", periods=2, freq="1min")
    localized = resolve_scheduled_clocks(
        _frame(labels, timeframe="1m"),
        options={"timeframe": "1h", "timezone": "America/New_York"},
        strategies=[_strategy("1h")],
    )
    unzoned = _resolve(_frame(labels, timeframe="1m"))

    assert str(localized.calendar_timezone) == "America/New_York"
    assert str(localized.source_starts.tz) == "America/New_York"
    assert unzoned.calendar_timezone is None
    assert unzoned.source_starts.tz is None


def test_first_observed_weekly_leading_middle_and_trailing_period_proof():
    labels = pd.DatetimeIndex([
        pd.Timestamp("2025-01-07 09:00Z"),
        pd.Timestamp("2025-01-08 09:00Z"),
        pd.Timestamp("2025-01-13 09:00Z"),
        pd.Timestamp("2025-01-14 09:00Z"),
        pd.Timestamp("2025-01-20 09:00Z"),
    ])
    context = _resolve(
        _frame(labels, timeframe="1h"),
        strategy_timeframe="1w",
    )

    plan = context.strategy_plans[0]
    assert plan.period_complete.tolist() == [False, True, False]
    assert plan.bars_per_year == pytest.approx(52.0)
    # The middle week ends on Tuesday 1/14: known only when the 1/20 week starts (Q6),
    # also with a declared one-bar session (Tuesday is not the week's scheduled last day).
    assert np.flatnonzero(plan.decision_mask).tolist() == [4]
    declared = _resolve(_frame(labels, timeframe="1h"), strategy_timeframe="1w", bars_per_session=1)
    assert np.flatnonzero(declared.strategy_plans[0].decision_mask).tolist() == [4]


def test_first_observed_weekly_declared_week_ends_on_its_scheduled_last_session():
    """A declared week whose Friday session is complete ends there; a week missing its Friday
    publishes when the next week starts, not back at Thursday's last bar (Q6)."""
    labels = pd.DatetimeIndex([pd.Timestamp(f"2025-01-{day:02d} 09:00Z")
                               for day in (6, 7, 8, 9, 10, 13, 14, 15, 16, 20, 21)])

    def decisions(frame_labels):
        plan = _resolve(_frame(frame_labels, timeframe="1h"), strategy_timeframe="1w",
                        bars_per_session=1).strategy_plans[0]
        return [str(frame_labels[row].date()) for row in np.flatnonzero(plan.decision_mask)]

    assert decisions(labels) == ["2025-01-10", "2025-01-20"]
    # Truncating after Thursday 1/16 moves no earlier decision.
    assert decisions(labels[:9]) == ["2025-01-10"]
    # A one-bar Friday week right after supersedes the late week: one decision per row.
    single = labels[:9].append(pd.DatetimeIndex(["2025-01-24 09:00Z", "2025-01-27 09:00Z"]))
    assert decisions(single) == ["2025-01-10", "2025-01-24"]


def test_first_observed_month_boundary_uses_observed_sessions_without_padding():
    labels = pd.DatetimeIndex([
        pd.Timestamp("2025-01-30 09:00Z"),
        pd.Timestamp("2025-01-31 09:00Z"),
        pd.Timestamp("2025-02-03 09:00Z"),
        pd.Timestamp("2025-02-04 09:00Z"),
        pd.Timestamp("2025-03-03 09:00Z"),
    ])
    context = _resolve(
        _frame(labels, timeframe="1h"),
        strategy_timeframe="1mo",
    )

    plan = context.strategy_plans[0]
    assert plan.period_complete.tolist() == [False, True, False]
    assert plan.bars_per_year == pytest.approx(12.0)
    assert plan.scheduled_period_ends[0] == pd.Timestamp("2025-01-31 10:00Z")
    assert plan.scheduled_period_ends[1] == pd.Timestamp("2025-02-04 10:00Z")


def test_first_observed_weekly_gap_inside_session_is_incomplete():
    labels = pd.DatetimeIndex([
        pd.Timestamp("2025-01-13 09:00Z"),
        pd.Timestamp("2025-01-13 11:00Z"),
        pd.Timestamp("2025-01-20 09:00Z"),
    ])
    context = _resolve(
        _frame(labels, timeframe="1h"),
        strategy_timeframe="1w",
    )

    assert context.strategy_plans[0].period_complete.tolist() == [False, False]


def test_first_observed_preparation_is_stable_when_more_source_bars_arrive():
    from photontest import AdvancedStrategy
    from photontest.engine.expression_preparation import prepare_expressions
    from photontest.shared_cache import SharedDataCache
    strategy = AdvancedStrategy(name="hour", side="long", decision_timeframe="1h",
                                entry_setup="C > C[1]", exit_rule="False",
                                setup_score="BarNum + BarTime")
    labels = pd.date_range("2025-01-02 10:05", periods=180, freq="min")
    prepared = []
    contexts = []
    for count in (120, 180):
        frame = _frame(labels[:count], timeframe="1m")
        context = _resolve(frame)
        contexts.append(context)
        prepared.append(prepare_expressions(
            [strategy], {}, SharedDataCache.from_df(frame, dtype="float64"),
            options={"timeframe": "1h"}, clock_context=context,
        ))
    assert contexts[0].test_plan.bars_per_year == contexts[1].test_plan.bars_per_year == 252 * 7
    for name, values in prepared[0].generated_matrices.items():
        np.testing.assert_array_equal(values, prepared[1].generated_matrices[name][:120])
    values = prepared[0].generated_matrices[prepared[0].strategies[0].setup_score][:, 0]
    assert values[59] == 1106
    assert values[119] == 1207


def test_first_observed_does_not_guess_session_forecasts_from_future_rows():
    from photontest import AdvancedStrategy
    from photontest.engine.expression_preparation import prepare_expressions
    from photontest.shared_cache import SharedDataCache
    frame = _frame(pd.date_range("2025-01-02 10:05", periods=120, freq="min"), timeframe="1m")
    strategy = AdvancedStrategy(name="forecast", side="long", decision_timeframe="1h",
                                entry_setup="BarsLeft == 0", exit_rule="False")
    with pytest.raises(ValueError, match="requires declared calendar boundaries"):
        prepare_expressions([strategy], {}, SharedDataCache.from_df(frame),
                            options={"timeframe": "1h"}, clock_context=_resolve(frame))


def test_first_observed_session_owns_midnight_end_but_not_later_end():
    # A bar ending at midnight closes the old session; one spanning midnight
    # and ending later belongs wholly to the new session (no invented split).
    exact = _resolve(_frame(pd.to_datetime(["2025-01-06 23:40", "2025-01-07 00:00"]),
                            timeframe="20m"), test_timeframe="20m", strategy_timeframe="1d")
    assert exact.trading_windows.session_id.tolist() == [20250106, 20250107]
    crossing = _resolve(_frame(pd.to_datetime(["2025-01-06 23:50", "2025-01-07 00:10"]),
                               timeframe="20m"), test_timeframe="20m", strategy_timeframe="1d")
    assert crossing.trading_windows.session_id.tolist() == [20250107]


def test_weekly_calendar_fields_belong_to_the_closing_observed_session():
    from photontest import AdvancedStrategy
    from photontest.engine.expression_preparation import prepare_expressions
    from photontest.shared_cache import SharedDataCache
    frame = _frame(pd.to_datetime(["2025-01-06 09:00", "2025-01-10 09:00", "2025-01-13 09:00"]),
                   timeframe="1h")
    # One declared bar per session: Friday 1/10 ends the week at its own bar (Q6).
    context = _resolve(frame, strategy_timeframe="1w", bars_per_session=1)
    strategy = AdvancedStrategy(name="weekly", side="long", decision_timeframe="1w",
                                entry_setup="False", exit_rule="False", setup_score="SessionId")
    prepared = prepare_expressions([strategy], {}, SharedDataCache.from_df(frame),
                                   options={"timeframe": "1h", "bars_per_session": 1}, clock_context=context)
    assert prepared.generated_matrices[prepared.strategies[0].setup_score][1, 0] == 20250110
