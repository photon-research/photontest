"""Calendar facts used by scheduled backtest clocks, without live state."""

import pandas as pd
import pytest

pytest.importorskip("pandas_market_calendars")

from photontest.bar_context import resolve_calendar_trading_windows
from photontest.engine.source_clock import build_scheduled_source_intervals
from photontest.engine.strategy_clock import build_interval_clock_plan


def test_declared_calendar_omits_holiday_and_retains_early_close():
    windows = resolve_calendar_trading_windows("XNYS", "2025-11-27", "2025-11-28")
    assert windows["session_id"].tolist() == [20251128]
    assert windows["start"].tolist() == [pd.Timestamp("2025-11-28 14:30Z")]
    assert windows["end"].tolist() == [pd.Timestamp("2025-11-28 18:00Z")]


def test_calendar_open_stays_local_across_dst():
    windows = resolve_calendar_trading_windows("XNYS", "2025-03-07", "2025-03-10")
    assert windows["start"].dt.hour.tolist() == [14, 13]
    assert windows["start"].dt.tz_convert("America/New_York").dt.strftime("%H:%M").tolist() == ["09:30", "09:30"]


def test_lunch_break_produces_two_windows_for_one_daily_session():
    windows = resolve_calendar_trading_windows("XHKG", "2025-01-06", "2025-01-06")
    assert windows["session_id"].tolist() == [20250106, 20250106]
    assert windows["start"].tolist() == [pd.Timestamp("2025-01-06 01:30Z"), pd.Timestamp("2025-01-06 05:00Z")]
    assert windows["end"].tolist() == [pd.Timestamp("2025-01-06 04:00Z"), pd.Timestamp("2025-01-06 08:00Z")]


def test_closed_range_returns_typed_empty_windows():
    windows = resolve_calendar_trading_windows("XNYS", "2025-11-27", "2025-11-27")
    assert windows.empty
    assert str(windows["start"].dtype) == "datetime64[ns, UTC]"


def test_unknown_calendar_does_not_fall_back_to_us_equities():
    with pytest.raises(ValueError, match="calendar"):
        resolve_calendar_trading_windows("not_a_calendar", "2025-01-06", "2025-01-06")


def test_overnight_windows_keep_calendar_trading_date():
    windows = resolve_calendar_trading_windows("CME_Equity", "2025-01-06", "2025-01-06")
    assert windows["session_id"].tolist() == [20250106, 20250106]
    assert windows["start"].iloc[0] == pd.Timestamp("2025-01-05 23:00Z")


def test_scheduled_interruption_is_removed_from_trading_window(monkeypatch):
    import pandas_market_calendars as mcal
    from types import SimpleNamespace

    schedule = pd.DataFrame({
        "market_open": [pd.Timestamp("2025-01-06 09:00Z")],
        "market_close": [pd.Timestamp("2025-01-06 12:00Z")],
        "interruption_start_1": [pd.Timestamp("2025-01-06 10:00Z")],
        "interruption_end_1": [pd.Timestamp("2025-01-06 10:15Z")],
    }, index=pd.DatetimeIndex(["2025-01-06"]))
    monkeypatch.setattr(mcal, "get_calendar", lambda name: SimpleNamespace(
        schedule=lambda **kwargs: schedule
    ))
    windows = resolve_calendar_trading_windows("synthetic", "2025-01-06", "2025-01-06")
    assert windows["start"].tolist() == [pd.Timestamp("2025-01-06 09:00Z"), pd.Timestamp("2025-01-06 10:15Z")]
    assert windows["end"].tolist() == [pd.Timestamp("2025-01-06 10:00Z"), pd.Timestamp("2025-01-06 12:00Z")]


@pytest.mark.parametrize("missing_open", [False, True])
def test_calendar_source_intervals_feed_daily_completeness(missing_open):
    windows = resolve_calendar_trading_windows("XNYS", "2025-11-28", "2025-11-28")
    labels = pd.DatetimeIndex([
        "2025-11-28 15:30Z", "2025-11-28 16:30Z",
        "2025-11-28 17:30Z", "2025-11-28 18:00Z",
    ])
    if missing_open:
        labels = labels[1:]
    starts, ends = build_scheduled_source_intervals(
        labels, source_timeframe="1h", bar_label="end", trading_windows=windows
    )
    plan = build_interval_clock_plan(
        starts, ends, windows["start"], windows["end"], "1d", 252
    )
    assert plan.period_complete.tolist() == [not missing_open]
    assert bool(plan.decision_mask[-1]) is not missing_open
    assert ends[-1] - starts[-1] == pd.Timedelta(minutes=30)


def test_calendar_lunch_windows_feed_one_complete_daily_bar():
    windows = resolve_calendar_trading_windows("XHKG", "2025-01-06", "2025-01-06")
    labels = pd.DatetimeIndex([
        "2025-01-06 02:30Z", "2025-01-06 03:30Z", "2025-01-06 04:00Z",
        "2025-01-06 06:00Z", "2025-01-06 07:00Z", "2025-01-06 08:00Z",
    ])
    starts, ends = build_scheduled_source_intervals(
        labels, source_timeframe="1h", bar_label="end", trading_windows=windows
    )
    plan = build_interval_clock_plan(
        starts, ends, [windows["start"].iloc[0]], [windows["end"].iloc[-1]],
        "1d", 252,
        scheduled_period_windows=[list(zip(windows["start"], windows["end"]))],
    )
    assert plan.period_complete.tolist() == [True]
    assert plan.decision_mask.tolist() == [False, False, False, False, False, True]


def test_the_same_question_is_answered_once_and_each_answer_is_its_own_copy(monkeypatch):
    """A live minute event asks for the same windows about ten times, at 130 ms each."""
    import pandas_market_calendars as mcal

    asked, real = [], mcal.get_calendar
    monkeypatch.setattr(mcal, "get_calendar", lambda name: asked.append(name) or real(name))
    span = ("2031-11-26", "2031-11-28")  # a holiday and a half day, asked by no other test
    first = resolve_calendar_trading_windows("XNYS", *span)
    expected = first.copy()
    first.loc[:, "session_id"] = 0  # a caller's change stays its own
    pd.testing.assert_frame_equal(resolve_calendar_trading_windows("XNYS", *span), expected)
    assert asked == ["XNYS"]
    assert expected["session_id"].tolist() == [20311126, 20311128]
    assert (expected["end"] - expected["start"]).tolist() == [pd.Timedelta(hours=6.5), pd.Timedelta(hours=3.5)]
    # another span and another calendar are other questions
    assert resolve_calendar_trading_windows("XNYS", "2031-11-28", "2031-12-01")["session_id"].tolist() == [
        20311128, 20311201]
    assert set(resolve_calendar_trading_windows("XHKG", *span)["session_id"]) == {20311126, 20311127, 20311128}
    assert asked == ["XNYS", "XNYS", "XHKG"]


def test_one_instant_with_two_civil_dates_is_two_questions():
    utc = pd.Timestamp("2031-12-02 02:00", tz="UTC")  # still 1 December in New York
    same = utc.tz_convert("America/New_York")
    assert utc == same
    windows = [resolve_calendar_trading_windows("XNYS", day, day)["session_id"].tolist() for day in (utc, same)]
    assert windows == [[20311202], [20311201]]
