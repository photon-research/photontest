"""Q6: calendar values and coarse-clock completion use only earlier bars and a declared schedule.

Each control changes only data after a decision (a later missing bar or truncated data) and
checks that the earlier decision does not move, on the Python loop (bar_core='off') and the
Numba core (bar_core='auto', asserting core_path == 'core').
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.bar_context import build_bar_context_vectors
from photontest.engine.run import run_backtest

HOURS = (10, 11, 12)
OPTIONS = {"working_orders_mode": "creation_time", "allocator_mode": "realtest",
           "selector_mode": "realtest", "rt_source_lifecycle": True, "liquidate_on_end": True,
           "qty_round_step": 1.0}


def _hourly(drop=(), days=(6, 7, 8, 9)) -> pd.DataFrame:
    rows = []
    for day in days:
        for hour in HOURS:
            if (day, hour) in drop:
                continue
            price = 100.0 + day + hour / 100
            rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} {hour}:00"), "symbol": "AAA",
                         "O": price, "H": price + 1, "L": price - 1, "C": price + 0.5, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _daily(dates) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    price = 100.0 + np.arange(len(dates))
    frame = pd.DataFrame({"O": price, "H": price + 1, "L": price - 1, "C": price + 0.5, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="1d")
    return frame


def _entries(strategy, frame, options, bar_core, monkeypatch):
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    result = run_backtest([strategy], frame, options={**OPTIONS, **options}, initial_capital=100_000.0)
    monkeypatch.setattr(run_module, "run_simulation", real)
    assert paths == (["core"] if bar_core == "auto" else [None])
    result = [result] if isinstance(result, dict) else result
    entries = []
    for item in result:
        if item["strategy_name"] == "PORTFOLIO":
            continue
        for trade in item["trades"]:
            when = trade.get("entry_timestamp")
            if when is None:
                when = item["bar_dates"][int(trade["entry_date"])]
            entries.append((pd.Timestamp(when), round(float(trade["entry_price"]), 4)))
    return entries


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_intraday_end_of_day_does_not_see_a_later_missing_bar(bar_core, monkeypatch):
    """Dropping the 1/7 12:00 bar used to make 11:00 the day's EndOfDay (a ThisClose entry
    moved to 11:00). With a declared three-bar session, 11:00 is not the session's end."""
    strategy = AdvancedStrategy(name="eod", side="long", entry_setup="EndOfDay and BarDate == 20250107",
                                entry_time="this_close", exit_rule="False", qty_type="shares",
                                quantity=10, max_positions=1)
    options = {"timeframe": "1h", "bars_per_session": 3}
    full = _entries(strategy, _hourly(), options, bar_core, monkeypatch)
    gap = _entries(strategy, _hourly(drop={(7, 12)}), options, bar_core, monkeypatch)
    cutoff = pd.Timestamp("2025-01-07 11:00")
    assert [t for t in gap if t[0] <= cutoff] == [t for t in full if t[0] <= cutoff]
    assert full == [(pd.Timestamp("2025-01-07 12:00"), 107.62)]
    assert gap == []


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_first_observed_daily_decision_does_not_see_a_later_missing_bar(bar_core, monkeypatch):
    """A Daily clock on hourly bars without a calendar: the 1/7 day completes at its third
    declared bar, not at 11:00 because the 1/8 session exists."""
    strategy = AdvancedStrategy(name="daily", side="long", decision_timeframe="1d",
                                entry_setup="BarDate == 20250107", entry_time="this_close",
                                exit_rule="False", qty_type="shares", quantity=10, max_positions=1)
    options = {"timeframe": "1h", "bars_per_session": 3}
    full = _entries(strategy, _hourly(), options, bar_core, monkeypatch)
    gap = _entries(strategy, _hourly(drop={(7, 12)}), options, bar_core, monkeypatch)
    cutoff = pd.Timestamp("2025-01-07 11:00")
    assert [t for t in gap if t[0] <= cutoff] == [t for t in full if t[0] <= cutoff]
    assert full == [(pd.Timestamp("2025-01-07 12:00"), 107.62)]
    # 1e: the day missing its declared tail is known complete when the 1/8 session starts.
    assert gap == [(pd.Timestamp("2025-01-08 10:00"), 108.6)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_first_observed_declaration_is_judged_per_session(bar_core, monkeypatch):
    """1e: whether a session meets the declared session end is decided by that session alone.
    Two-bar sessions on 1/6 and 1/7 meet no declaration (the equity default is 7 hourly bars), so
    1/6 decides on the 1/7 first bar. A complete seven-bar 1/8 appended later used to switch the
    whole file to "declared", dropping that earlier decision (look-ahead through the file's tail)."""
    def frame(days):
        rows = []
        for day, hours in days:
            for hour in hours:
                price = 100.0 + day + hour / 100
                rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} {hour}:00"), "symbol": "AAA",
                             "O": price, "H": price + 1, "L": price - 1, "C": price + 0.5, "V": 1e6})
        result = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
        result.attrs.update(timeframe="1h", bar_label="end")
        return result

    strategy = AdvancedStrategy(name="daily", side="long", decision_timeframe="1d",
                                entry_setup="BarDate == 20250106", entry_time="this_close",
                                exit_rule="False", qty_type="shares", quantity=10, max_positions=1)
    short = [(6, (10, 11)), (7, (10, 11))]
    expected = [(pd.Timestamp("2025-01-07 10:00"), 107.6)]
    assert _entries(strategy, frame(short), {"timeframe": "1h"}, bar_core, monkeypatch) == expected
    longer = frame(short + [(8, range(10, 17))])
    assert _entries(strategy, longer, {"timeframe": "1h"}, bar_core, monkeypatch) == expected


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("entry_time", ["this_close", "next_open"])
def test_named_session_daily_decision_does_not_see_a_later_missing_bar(entry_time, bar_core, monkeypatch):
    """1e: a named Session declares the day's end (12:00 here). The 1/7 day missing its 12:00 bar is
    known complete when the 1/8 session starts, not at 11:00 because the 1/8 session exists:
    truncating the data after 1/7 11:00 must not move a decision at or before 11:00."""
    strategy = AdvancedStrategy(name="daily", side="long", decision_timeframe="1d", session="s",
                                entry_setup="BarDate == 20250107", entry_time=entry_time,
                                exit_rule="False", qty_type="shares", quantity=10, max_positions=1)
    options = {"timeframe": "1h", "sessions": {"s": "9:00 - 12:00"}}

    def entries(frame):  # naive data under a named session reads its wall clock as UTC
        return [(stamp.tz_localize(None), price)
                for stamp, price in _entries(strategy, frame, options, bar_core, monkeypatch)]

    gap = entries(_hourly(drop={(7, 12)}))
    cut = entries(_hourly(drop={(7, 12)}, days=(6, 7)))
    cutoff = pd.Timestamp("2025-01-07 11:00")
    assert [t for t in gap if t[0] <= cutoff] == [t for t in cut if t[0] <= cutoff] == []
    # The 1/8 first bar decides: ThisClose fills at its close, NextOpen at the next bar's open.
    assert gap == {"this_close": [(pd.Timestamp("2025-01-08 10:00"), 108.6)],
                   "next_open": [(pd.Timestamp("2025-01-08 10:00"), 108.11)]}[entry_time]
    full = entries(_hourly())
    assert full == {"this_close": [(pd.Timestamp("2025-01-07 12:00"), 107.62)],
                    "next_open": [(pd.Timestamp("2025-01-08 09:00"), 108.1)]}[entry_time]


# Undeclared three-bar sessions (the equity default is 7 hourly bars; no bar reaches midnight):
# the 1/7 decision happens on the 1/8 first bar. An open fill is stamped with its bar's start.
UNDECLARED_DAILY = {
    "this_close": [(pd.Timestamp("2025-01-08 10:00"), 108.6)],
    "next_open": [(pd.Timestamp("2025-01-08 10:00"), 108.11)],
    "next_close": [(pd.Timestamp("2025-01-09 10:00"), 109.6)],
}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("entry_time", sorted(UNDECLARED_DAILY))
def test_undeclared_daily_clock_publishes_completion_on_the_next_session(entry_time, bar_core, monkeypatch):
    """No declared session end: a later session is not proof back at the earlier last bar. The
    completion is published when observable (one bar later than RealTest); dropping the 1/7 tail
    or truncating the data after any session moves no earlier entry."""
    strategy = AdvancedStrategy(name="daily", side="long", decision_timeframe="1d",
                                entry_setup="BarDate == 20250107", entry_time=entry_time,
                                exit_rule="False", qty_type="shares", quantity=10, max_positions=1)
    options = {"timeframe": "1h"}
    full = _entries(strategy, _hourly(), options, bar_core, monkeypatch)
    assert full == UNDECLARED_DAILY[entry_time]
    assert _entries(strategy, _hourly(drop={(7, 12)}), options, bar_core, monkeypatch) == full
    for last_day in (7, 8):
        cut = _entries(strategy, _hourly(days=range(6, last_day + 1)), options, bar_core, monkeypatch)
        before = pd.Timestamp(f"2025-01-{last_day + 1:02d} 09:00")
        assert cut == [t for t in full if t[0] < before], last_day


def test_undeclared_coarse_clock_records_one_info_warning():
    strategies = [AdvancedStrategy(name=name, side="long", decision_timeframe="1d", entry_setup="False",
                                   exit_rule="False", qty_type="shares", quantity=10) for name in "AB"]
    result = run_backtest(strategies, _hourly(), options={**OPTIONS, "timeframe": "1h"},
                          initial_capital=100_000.0)
    handlers = [item["handler"] for item in result[0]["build_warning_details"]]
    assert handlers.count("session_completion_next_session") == 1
    declared = run_backtest(strategies, _hourly(), options={**OPTIONS, "timeframe": "1h", "bars_per_session": 3},
                            initial_capital=100_000.0)
    assert "session_completion_next_session" not in [
        item["handler"] for item in declared[0].get("build_warning_details", [])]


def _weekly_hourly(days=(6, 7, 8, 9, 10, 13, 14, 15, 16, 20, 21)) -> pd.DataFrame:
    """Three-bar sessions; Friday 1/17 is missing (a holiday)."""
    return _hourly(days=days)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("bars_per_session", [None, 3])
def test_weekly_clock_without_its_friday_does_not_end_at_thursday(bars_per_session, bar_core, monkeypatch):
    """The 1/13 week has no Friday: whether or not the session is declared, the week is known to
    have ended only when the 1/20 week starts, not at Thursday's last bar because 1/20 exists.
    A declared week with its Friday ends at Friday's last bar."""
    options = {"timeframe": "1h", **({"bars_per_session": bars_per_session} if bars_per_session else {})}

    def strategy(date):
        return AdvancedStrategy(name="weekly", side="long", decision_timeframe="1w",
                                entry_setup=f"BarDate == {date}", entry_time="this_close",
                                exit_rule="False", qty_type="shares", quantity=10, max_positions=1)

    full = _entries(strategy(20250116), _weekly_hourly(), options, bar_core, monkeypatch)
    assert full == [(pd.Timestamp("2025-01-20 10:00"), 120.6)]
    cut = _entries(strategy(20250116), _weekly_hourly(days=(6, 7, 8, 9, 10, 13, 14, 15, 16)), options,
                   bar_core, monkeypatch)
    assert cut == []
    friday = _entries(strategy(20250110), _weekly_hourly(), options, bar_core, monkeypatch)
    assert friday == ([(pd.Timestamp("2025-01-10 12:00"), 110.62)] if bars_per_session
                      else [(pd.Timestamp("2025-01-13 10:00"), 113.6)])


GOOD_FRIDAY = pd.Timestamp("2024-03-29")


def _holiday_hourly(start, end, until=None) -> pd.DataFrame:
    """Three-bar sessions on weekdays from start to end without Good Friday 2024; price = day of year."""
    rows = []
    for day in pd.bdate_range(start, end).drop(GOOD_FRIDAY):
        for hour in HOURS:
            stamp = day + pd.Timedelta(hours=hour)
            if until is not None and stamp > pd.Timestamp(until):
                continue
            price = 100.0 + day.day_of_year + hour / 100
            rows.append({"date": stamp, "symbol": "AAA", "O": price, "H": price + 1, "L": price - 1,
                         "C": price + 0.5, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


# A week (month) whose Friday is Good Friday publishes on the next week's (month's) first bar, 4/1 10:00; the
# next week (April) then decides at its own last close. Entries (stamp, price) with entry and exit setups always
# true (a NextOpen fill is stamped with its bar's start).
HOLIDAY_PERIODS = {
    "1w": ("2024-03-18", "2024-04-12", {
        "this_close": [("2024-03-22 12:00", 182.62), ("2024-04-05 12:00", 196.62)],
        "next_open": [("2024-03-25 09:00", 185.1), ("2024-04-01 10:00", 192.11), ("2024-04-08 09:00", 199.1)],
        "next_close": [("2024-04-01 10:00", 192.6)],
    }),
    "1mo": ("2024-02-26", "2024-05-10", {
        "this_close": [("2024-04-01 10:00", 192.6)],
        "next_open": [("2024-04-01 10:00", 192.11), ("2024-05-01 09:00", 222.1)],
        "next_close": [("2024-04-30 12:00", 221.62)],
    }),
}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("entry_time", ["this_close", "next_open", "next_close"])
@pytest.mark.parametrize("clock", sorted(HOLIDAY_PERIODS))
def test_declared_period_ending_on_a_holiday_publishes_on_the_next_period(clock, entry_time, bar_core,
                                                                          monkeypatch):
    """Declared sessions: the Good Friday week (and March, which ends on it) is known to have ended only on
    the next period's first bar; that publication and the next period's own close decision are two decisions
    of two periods, so every entry timing runs. Truncating after any day moves no earlier entry."""
    start, end, expected = HOLIDAY_PERIODS[clock]
    strategy = AdvancedStrategy(name="p", side="long", decision_timeframe=clock, entry_setup="1",
                                entry_time=entry_time, exit_rule="1", exit_time="this_close",
                                qty_type="shares", quantity=10, max_positions=1, allow_pyramid=False)
    options = {"timeframe": "1h", "bars_per_session": 3}
    full = _entries(strategy, _holiday_hourly(start, end), options, bar_core, monkeypatch)
    assert full == [(pd.Timestamp(stamp), price) for stamp, price in expected[entry_time]]
    for cut in ("2024-03-28 12:00", "2024-04-01 10:00", "2024-04-05 12:00", "2024-04-30 12:00"):
        if pd.Timestamp(cut) >= pd.Timestamp(end):
            continue
        truncated = _entries(strategy, _holiday_hourly(start, end, until=cut), options, bar_core, monkeypatch)
        visible = pd.Timestamp(cut) - pd.Timedelta(hours=1)  # an open fill on the cut bar is stamped an hour earlier
        assert [t for t in truncated if t[0] < visible] == [t for t in full if t[0] < visible], cut


def _two_symbols(drop_bbb=(), until=None) -> pd.DataFrame:
    frame = _hourly().reset_index()
    other = frame.assign(symbol="BBB")
    keep = [(stamp.day, stamp.hour) not in drop_bbb for stamp in other["date"]]
    frame = pd.concat([frame, other.loc[keep]])
    if until is not None:
        frame = frame.loc[frame["date"] <= pd.Timestamp(until)]
    frame = frame.set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("entry_time", ["next_open", "next_close"])
def test_undeclared_daily_missing_bar_fills_never_precede_publication(entry_time, bar_core, monkeypatch):
    """BBB lacks the bar after the 1/8 publication and the 1/9 first bar: its NextOpen fills at its
    next bar, its NextClose at its first bar from the next publication on, and truncating the
    data after 1/8 moves no earlier fill."""
    strategies = [AdvancedStrategy(name=f"d{symbol}", symbols=[symbol], side="long", decision_timeframe="1d",
                                   entry_setup="BarDate == 20250107", entry_time=entry_time,
                                   exit_rule="False", qty_type="shares", quantity=10, max_positions=1)
                  for symbol in ("AAA", "BBB")]
    options = {"timeframe": "1h"}
    drop = {(8, 11), (9, 10)}
    fills = {}
    for strategy in strategies:
        full = _entries(strategy, _two_symbols(drop), options, bar_core, monkeypatch)
        cut = _entries(strategy, _two_symbols(drop, until="2025-01-08 12:00"), options, bar_core, monkeypatch)
        assert cut == [t for t in full if t[0] < pd.Timestamp("2025-01-08 12:00")]
        fills[strategy.name] = full
    if entry_time == "next_open":
        assert fills == {"dAAA": [(pd.Timestamp("2025-01-08 10:00"), 108.11)],
                         "dBBB": [(pd.Timestamp("2025-01-08 11:00"), 108.12)]}
    else:
        assert fills == {"dAAA": [(pd.Timestamp("2025-01-09 10:00"), 109.6)],
                         "dBBB": [(pd.Timestamp("2025-01-09 11:00"), 109.61)]}


def test_rust_core_follows_the_q6_completion_rule():
    """P7-V: the Rust core follows the Q6 rule (clock.rs completes a declared day at its own last
    bar; undeclared sessions run the Python plan published on the next session's first bar):
    undeclared sessions, a declared day missing its tail, a final declared day and a final day
    missing its tail all run on Rust and match the Python engines.

    W5 #6 (KNOWN_BUGS Daily-Intraday-1): on a declared day deciding on its own last row the ThisClose
    `BarsHeld >= 1` reads the closes held before that row (case 3), so [PY] runs it as `BarsHeld >= 2`
    (`python_close_rule_plus_one`) and the exit's Bars on the day's last row is one lower on Rust (case 1);
    the Rust exits are checked by hand. The undeclared run decides late, on the next day's first row, and
    stays strict as it is."""
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    from tests.rust_core_reference import daily_last_row_bars_held, python_close_rule_plus_one

    strategy = AdvancedStrategy(name="daily", side="long", decision_timeframe="1d",
                                entry_setup="BarDate == 20250107", entry_time="this_close",
                                exit_rule="BarsHeld >= 1", exit_time="this_close", qty_type="shares",
                                quantity=10, max_positions=1)
    base = {"timeframe": "1h", "liquidate_on_end": True, "bar_core": "off"}
    declared = {**base, "bars_per_session": 3}
    # Rust's trade: (entry, exit, exit price, Bars, exit kind). Entries fill at the decision row's close: the 1/7 day
    # missing its tail decides on the 1/8 first row. The exit needs a close held before the reading row, so it is the
    # 1/9 last row; on the final 1/9 missing its tail no day decides and the closing liquidation sells its last bar.
    runs = [(base, _hourly(), None),
            (declared, _hourly(drop={(7, 12)}), ("2025-01-08 10:00", "2025-01-09 12:00", 109.62, 1, "market")),
            (declared, _hourly(), ("2025-01-07 12:00", "2025-01-09 12:00", 109.62, 1, "market")),
            (declared, _hourly(drop={(9, 12)}), ("2025-01-07 12:00", "2025-01-09 11:00", 109.61, 1, "eod"))]
    for options, frame, rust_trade in runs:
        python_strategies = [strategy] if rust_trade is None else python_close_rule_plus_one([strategy])
        reference = run_backtest(python_strategies, frame, 100_000.0, {**options, "core": "python"})
        candidate = run_backtest([strategy], frame, 100_000.0, {**options, "core": "rust"})
        assert candidate["core_path"] == "rust", candidate.get("core_fallback")
        if rust_trade is not None:
            [trade] = candidate["trades"]
            assert (pd.Timestamp(trade["entry_timestamp"]), pd.Timestamp(trade["exit_timestamp"]),
                    round(float(trade["exit_price"]), 2), trade["bars_held"], trade["exit_kind"]) == (
                pd.Timestamp(rust_trade[0]), pd.Timestamp(rust_trade[1]), *rust_trade[2:])
        report = compare_results(reference, candidate, kind="case",
                                 expected=daily_last_row_bars_held(reference, candidate, frame, options))
        assert report.passed, report.text()
        assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])


XNYS_JAN = pd.bdate_range("2025-01-02", "2025-02-07").drop(pd.DatetimeIndex(["2025-01-09", "2025-01-20"]))


def test_declared_calendar_month_end_ignores_a_missing_month_end_bar():
    gap = XNYS_JAN.drop(pd.Timestamp("2025-01-31"))
    full_ctx = build_bar_context_vectors(XNYS_JAN, timeframe="1d", calendar="XNYS")
    gap_ctx = build_bar_context_vectors(gap, timeframe="1d", calendar="XNYS")
    jan30 = int(XNYS_JAN.get_loc(pd.Timestamp("2025-01-30")))
    assert full_ctx["EndOfMonth"][jan30] == 0.0
    assert gap_ctx["EndOfMonth"][jan30] == 0.0
    assert full_ctx["EndOfMonth"][jan30 + 1] == 1.0


def test_declared_calendar_knows_the_last_bar_week_end():
    # 1/17 is a Friday before the 1/20 holiday; 1/16 is not a week end.
    upto_fri = XNYS_JAN[XNYS_JAN <= "2025-01-17"]
    upto_thu = XNYS_JAN[XNYS_JAN <= "2025-01-16"]
    assert build_bar_context_vectors(upto_fri, timeframe="1d", calendar="XNYS")["EndOfWeek"][-1] == 1.0
    assert build_bar_context_vectors(upto_thu, timeframe="1d", calendar="XNYS")["EndOfWeek"][-1] == 0.0


@pytest.mark.parametrize("calendar", [None, "XNYS"])
def test_truncated_data_does_not_end_a_period_at_the_last_bar(calendar):
    upto = XNYS_JAN[XNYS_JAN <= "2025-01-15"]
    full = build_bar_context_vectors(XNYS_JAN, timeframe="1d", calendar=calendar)
    cut = build_bar_context_vectors(upto, timeframe="1d", calendar=calendar)
    for name in ("EndOfWeek", "EndOfMonth", "EndOfQuarter", "EndOfYear", "EndOfDay", "BarsLeft", "DateBars"):
        np.testing.assert_array_equal(cut[name], full[name][:len(upto)], err_msg=name)


def test_without_a_calendar_the_last_bar_ends_periods_by_the_weekday_schedule():
    ctx = build_bar_context_vectors(pd.DatetimeIndex(["2025-01-30", "2025-01-31"]), timeframe="1d")
    # 1/31 is the month's last weekday and a Friday: Mon-Fri schedule ends both periods.
    assert ctx["EndOfMonth"].tolist() == [0.0, 1.0]
    assert ctx["EndOfWeek"].tolist() == [0.0, 1.0]


PERIOD_FIELDS = ("EndOfDay", "EndOfWeek", "EndOfMonth", "EndOfQuarter", "EndOfYear", "BarsLeft", "DateBars")


@pytest.mark.parametrize("calendar", [None, "XNYS"])
def test_daily_flags_never_depend_on_a_later_row(calendar):
    """Append/truncate control: removing any later row leaves every earlier flag unchanged."""
    dates = pd.bdate_range("2024-12-20", "2025-04-08")
    full = build_bar_context_vectors(dates, timeframe="1d", calendar=calendar)
    for drop in range(1, len(dates)):
        cut = build_bar_context_vectors(dates.delete(drop), timeframe="1d", calendar=calendar)
        for name in PERIOD_FIELDS:
            np.testing.assert_array_equal(cut[name][:drop], full[name][:drop], err_msg=f"{name} drop={drop}")


def test_without_a_calendar_a_missing_friday_or_month_end_moves_no_flag():
    dates = pd.bdate_range("2025-01-02", "2025-02-07")
    no_friday = build_bar_context_vectors(dates.drop(pd.Timestamp("2025-01-10")), timeframe="1d")
    no_month_end = build_bar_context_vectors(dates.drop(pd.Timestamp("2025-01-31")), timeframe="1d")
    thursday = int(dates.get_loc(pd.Timestamp("2025-01-09")))
    jan30 = int(dates.get_loc(pd.Timestamp("2025-01-30")))
    assert no_friday["EndOfWeek"][thursday] == 0.0
    assert no_month_end["EndOfMonth"][jan30] == 0.0


def test_weekday_holidays_need_a_calendar():
    # 2024-03-29 is Good Friday (XNYS closed) and the quarter's last weekday.
    dates = pd.bdate_range("2024-03-25", "2024-04-05").drop(pd.Timestamp("2024-03-29"))
    thursday = int(dates.get_loc(pd.Timestamp("2024-03-28")))
    plain = build_bar_context_vectors(dates, timeframe="1d")
    xnys = build_bar_context_vectors(dates, timeframe="1d", calendar="XNYS")
    for name in ("EndOfWeek", "EndOfMonth", "EndOfQuarter"):
        assert plain[name][thursday] == 0.0 and xnys[name][thursday] == 1.0, name


def test_crypto_schedule_runs_every_day():
    dates = pd.date_range("2025-01-01", "2025-02-02")
    ctx = build_bar_context_vectors(dates, timeframe="1d", market="crypto")
    assert [d.day_name() for d in dates[ctx["EndOfWeek"] == 1.0]] == ["Sunday"] * 5
    assert list(dates[ctx["EndOfMonth"] == 1.0]) == [pd.Timestamp("2025-01-31")]


XNYS_HOURS = pd.date_range("2025-01-06 09:30", periods=7, freq="60min")  # Monday, start labels


@pytest.mark.parametrize("missing", [(), (0,), (3,), (0, 3), (1, 2, 4, 5)])
def test_declared_calendar_places_intraday_bars_by_timestamp(missing):
    """A missing opening or middle bar does not hide the scheduled closing bar."""
    keep = [i for i in range(7) if i not in missing]
    ctx = build_bar_context_vectors(XNYS_HOURS[keep], timeframe="1h", calendar="XNYS", bar_label="start")
    assert ctx["DateBars"].tolist() == [7] * len(keep)
    assert ctx["BarsLeft"].tolist() == [6 - i for i in keep]
    assert ctx["EndOfDay"].tolist() == [float(i == 6) for i in keep]


def test_declared_calendar_end_labels_and_the_shortened_last_bar():
    # End labels: 10:30 ... 15:30, then the half-hour bar ending at the 16:00 close.
    ends = (XNYS_HOURS[:-1] + pd.Timedelta(hours=1)).append(pd.DatetimeIndex(["2025-01-06 16:00"]))
    for keep in (range(7), [1, 3, 6]):
        ctx = build_bar_context_vectors(ends[list(keep)], timeframe="1h", calendar="XNYS", bar_label="end")
        assert ctx["BarsLeft"].tolist() == [6 - i for i in keep]
        assert ctx["EndOfDay"].tolist() == [float(i == 6) for i in keep]


def test_declared_calendar_early_close_and_after_close_print():
    # 2024-07-03 closes at 13:00; a 13:00 print after the close is not a scheduled bar.
    bars = pd.date_range("2024-07-03 09:30", "2024-07-03 13:00", freq="5min")
    ctx = build_bar_context_vectors(bars, timeframe="5m", calendar="XNYS", bar_label="start")
    assert ctx["DateBars"][0] == 42
    assert ctx["EndOfDay"].tolist() == [0.0] * 41 + [1.0, 0.0]


def test_declared_intraday_calendar_without_bar_label_is_unplaceable():
    from photontest.bar_context import refuse_unplaceable_calendar_reads

    ctx = build_bar_context_vectors(XNYS_HOURS, timeframe="1h", calendar="XNYS")
    assert np.isnan(ctx["EndOfDay"]).all()
    with pytest.raises(ValueError, match="bar_label"):
        refuse_unplaceable_calendar_reads(ctx, {"EndOfDay"})


def test_declared_intraday_calendar_flags_never_depend_on_a_later_row():
    days = pd.bdate_range("2025-01-27", "2025-02-04")
    stamps = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 60 * h) for d in days for h in range(7)])
    full = build_bar_context_vectors(stamps, timeframe="1h", calendar="XNYS", bar_label="start")
    for drop in range(1, len(stamps)):
        cut = build_bar_context_vectors(stamps.delete(drop), timeframe="1h", calendar="XNYS", bar_label="start")
        for name in PERIOD_FIELDS:
            np.testing.assert_array_equal(cut[name][:drop], full[name][:drop], err_msg=f"{name} drop={drop}")
    # Friday 1/31 15:30 ends the day, week and month.
    last = int(stamps.get_loc(pd.Timestamp("2025-01-31 15:30")))
    assert [full[n][last] for n in ("EndOfDay", "EndOfWeek", "EndOfMonth")] == [1.0, 1.0, 1.0]


def _xnys_hourly(drop=()) -> pd.DataFrame:
    rows = []
    for day in (6, 7, 8):
        for hour in range(7):
            if (day, hour) in drop:
                continue
            price = 100.0 + day + hour / 100
            rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} 09:30") + pd.Timedelta(hours=hour),
                         "symbol": "AAA", "O": price, "H": price + 1, "L": price - 1, "C": price + 0.5, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_declared_calendar_end_of_day_survives_a_missing_middle_bar(bar_core, monkeypatch):
    """The 1/7 12:30 bar is missing; the scheduled 15:30 closing bar still ends the day."""
    strategy = AdvancedStrategy(name="eod", side="long", entry_setup="EndOfDay and BarDate == 20250107",
                                entry_time="this_close", exit_rule="False", qty_type="shares",
                                quantity=10, max_positions=1)
    options = {"timeframe": "1h", "calendar": "XNYS"}
    full = _entries(strategy, _xnys_hourly(), options, bar_core, monkeypatch)
    gap = _entries(strategy, _xnys_hourly(drop={(7, 3)}), options, bar_core, monkeypatch)
    assert full == gap == [(pd.Timestamp("2025-01-07 15:30"), 107.56)]


def test_intraday_session_fields_use_the_declared_session_not_later_bars():
    dates = pd.DatetimeIndex([f"2025-01-{d:02d} {h}:00" for d in (6, 7, 8) for h in HOURS])
    keep = dates != pd.Timestamp("2025-01-07 12:00")
    full = build_bar_context_vectors(dates, timeframe="1h", bars_per_session=3)
    gap = build_bar_context_vectors(dates[keep], timeframe="1h", bars_per_session=3)
    for name in ("EndOfDay", "BarsLeft", "DateBars", "EndOfWeek", "EndOfMonth"):
        np.testing.assert_array_equal(gap[name][:4], full[name][:4], err_msg=name)
        # the bar after the gap is the next session's first bar, unaffected too
        np.testing.assert_array_equal(gap[name][5:], full[name][6:], err_msg=name)


@pytest.mark.parametrize("entry", ["EndOfWeek", "EndOfMonth", "EndOfQuarter"])
def test_rust_core_uses_the_same_weekday_schedule(entry):
    """The Rust glue builds calendar leaves with the same builder: same entries, holidays included."""
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results

    dates = pd.bdate_range("2024-03-01", "2024-06-28").drop(pd.DatetimeIndex(["2024-03-29", "2024-04-12"]))
    strategy = AdvancedStrategy(name="p", side="long", entry_setup=entry, entry_time="this_close",
                                exit_rule="BarsHeld >= 1", exit_time="this_close", qty_type="shares",
                                quantity=10, max_positions=1)
    candidate = run_backtest([strategy], _daily(dates), 100_000.0, {**OPTIONS, "core": "rust"})
    reference = run_backtest([strategy], _daily(dates), 100_000.0, {**OPTIONS, "core": "python"})
    items = candidate if isinstance(candidate, list) else [candidate]
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in items)
    assert compare_results(reference, candidate, kind="case").passed


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_entry_budget_belongs_to_the_decided_period(bar_core, monkeypatch):
    """1e item 3: the 1/7 day misses its declared 12:00 tail, so it decides on the 1/8 first bar (10:00);
    1/8 decides at its own 12:00 bar. With one new entry per strategy period, the 1/7 decision's fill
    must not use up the 1/8 decision's budget (both rows lie in the 1/8 period)."""
    rows = []
    for day in (6, 7, 8, 9):
        for hour in HOURS:
            if (day, hour) == (7, 12):
                continue
            for symbol, base in (("A", 100.0), ("B", 200.0)):
                price = base + day + hour / 100
                rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} {hour}:00"), "symbol": symbol,
                             "O": price, "H": price + 1, "L": price - 1, "C": price + 0.5, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    strategy = AdvancedStrategy(name="daily", side="long", decision_timeframe="1d", entry_time="this_close",
                                entry_setup="(BarDate == 20250107 and C < 150) or (BarDate == 20250108 and C > 150)",
                                exit_rule="False", qty_type="shares", quantity=10, max_positions=5)
    options = {"timeframe": "1h", "bars_per_session": 3, "max_new_entries_per_strategy": 1}
    assert _entries(strategy, frame, options, bar_core, monkeypatch) == [
        (pd.Timestamp("2025-01-08 10:00"), 108.6), (pd.Timestamp("2025-01-08 12:00"), 208.62)]



def _budget_frame():
    rows = []
    for day in (6, 7, 8, 9):
        for hour in HOURS:
            if (day, hour) == (7, 12):
                continue
            for symbol, base in (("X", 50.0), ("A", 100.0), ("B", 200.0)):
                price = base + day + hour / 100
                rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} {hour}:00"), "symbol": symbol,
                             "O": price, "H": price + 1, "L": price - 1, "C": price + 0.5, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


# 1e item 3 with a StatsGroup MaxEntries (Max(0, 2 - PosCount), frozen at the period's first fill): X (held from
# 1/6) exits at 1/8 11:00 on the late 1/7 decision, whose A fill at 1/8 10:00 belongs to the 1/7 period. So the
# 1/8 period's allowance is 2 - 1 and B enters; one shared period would have frozen 2 - 1 at 10:00 and A used it.
_BUDGET_STRATEGY = dict(name="daily", side="long", decision_timeframe="1d", entry_time="this_close",
                        entry_setup="(BarDate == 20250106 and C < 60) or (BarDate == 20250107 and C > 60 and C < 150)"
                                    " or (BarDate == 20250108 and C > 150)",
                        exit_rule="BarDate == 20250107 and C < 60", qty_type="shares", quantity=10, max_positions=5)
_BUDGET_OPTIONS = {"timeframe": "1h", "bars_per_session": 3,
                   "stats_groups": {"g": {"strategies": ["daily"], "max_entries": "Max(0, 2 - PosCount)"}}}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_group_entry_budget_belongs_to_the_decided_period(bar_core, monkeypatch):
    assert _entries(AdvancedStrategy(**_BUDGET_STRATEGY), _budget_frame(), _BUDGET_OPTIONS, bar_core, monkeypatch) == [
        (pd.Timestamp("2025-01-06 12:00"), 56.62), (pd.Timestamp("2025-01-08 10:00"), 108.6),
        (pd.Timestamp("2025-01-08 12:00"), 208.62)]


def test_rust_group_entry_budget_belongs_to_the_decided_period():
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    from tests.rust_core_reference import daily_last_row_bars_held

    options = {**OPTIONS, **_BUDGET_OPTIONS}
    reference = run_backtest([AdvancedStrategy(**_BUDGET_STRATEGY)], _budget_frame(), 100_000.0, dict(options))
    candidate = run_backtest([AdvancedStrategy(**_BUDGET_STRATEGY)], _budget_frame(), 100_000.0,
                             {**options, "core": "rust"})
    items = candidate if isinstance(candidate, list) else [candidate]
    assert all(row.get("core_path") == "rust" for row in items), items[0].get("core_fallback")
    # W5 #6 case 1 (KNOWN_BUGS Daily-Intraday-1): A and B, liquidated on the 1/9 last row, read one Bars less on Rust.
    report = compare_results(reference, candidate, kind="case",
                             expected=daily_last_row_bars_held(reference, candidate, _budget_frame(), options))
    assert report.passed, report.text()
    references = reference if isinstance(reference, list) else [reference]
    for left, right in zip(references, items):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])
    trades = [t for row in references for t in row.get("trades", [])]
    assert sorted(t["symbol"] for t in trades) == ["A", "B", "X"]
