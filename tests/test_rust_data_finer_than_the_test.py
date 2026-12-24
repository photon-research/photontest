"""Bars finer than the test (1-minute bars under an hourly test): a strategy decides on whole test bars and whole days, on
both engines. The answers are worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy, run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")

ENGINES = pytest.mark.parametrize("engine", [{"core": "rust_only"}, {"core": "python", "bar_core": "off"}], ids=["rust", "python"])


def _minutes(hours, first=9, days=("2025-01-06", "2025-01-07", "2025-01-08")):
    """60 one-minute bars for each (open, close) of ``hours``, the price going straight from one to the other."""
    per_day, rows = len(hours) // len(days), []
    for number, (open_, close) in enumerate(hours):
        start = pd.Timestamp(days[number // per_day]) + pd.Timedelta(hours=first + number % per_day)
        path = np.linspace(open_, close, 61)
        for minute in range(60):
            low, high = sorted(path[minute:minute + 2])
            rows.append((start + pd.Timedelta(minutes=minute + 1), "AAA", path[minute], high, low, path[minute + 1], 1000.0))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1m", bar_label="end")
    return frame


#: Three hours a day: the hours close at 100 101 103, 104 105 106, 107 108 109 and the days at 103, 106, 109.
DAYS = _minutes([(100, 100), (101, 101), (102, 103), (104, 104), (105, 105), (106, 106), (107, 107), (108, 108), (109, 109)])


def _trades(frame, clock, setup, leave, engine, **options):
    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe=clock, entry_setup=setup, entry_time="next_open", exit_rule=leave,
                                exit_time="next_open", qty_type="shares", quantity=1, max_positions=1)
    found = run_backtest(strategy, frame, 100_000.0, {"timeframe": "1h", "liquidate_on_end": True, "time_index_guard": "off", **options, **engine})
    return [(trade["entry_price"], trade["exit_price"]) for trade in found["trades"]]


@ENGINES
def test_an_hourly_strategy_decides_once_an_hour_and_not_every_minute(engine):
    # 101 at the second hour's end buys at the next minute, 102; 104 at the next morning's first hour sells at 105.
    assert _trades(DAYS, "1h", "C == 101", "C == 104", engine, bars_per_session=3) == [(102.0, 105.0)]


@ENGINES
def test_a_daily_strategy_decides_at_the_end_of_a_day_that_holds_its_declared_hours(engine):
    # The second day closes at 106, above 103: bought at the third day's first price, 107, closed with the data at 109.
    assert _trades(DAYS, "1d", "C == 106", "False", engine, bars_per_session=3) == [(107.0, 109.0)]


@ENGINES
def test_a_daily_strategy_decides_at_midnight_on_bars_around_the_clock(engine):
    # Each day stands at one price: 100, 101, 102. The second close is above the first: bought at 102.
    clock = _minutes([(price, price) for price in (100, 101, 102) for _ in range(24)], first=0)
    assert _trades(clock, "1d", "C > C[1]", "False", engine, market="crypto") == [(102.0, 102.0)]


# --- the whole family: the fast engine agrees with the plain one on data finer than the test, or says that it cannot ---------------

DAILY = "this script tests daily bars on 1-minute data, which the fast engine cannot do yet"


@pytest.mark.parametrize("core", ["rust", "python"])
def test_a_daily_test_on_minute_bars_decides_once_a_day(core):
    # The first day closes at 103, above 100.5: bought at the second day's first price, 104. That day closes at 106, above 103.5:
    # sold at the third day's first price, 107, and bought there again, closed with the data at 109.
    engine = {"core": core, "bar_core": "off"}
    assert _trades(DAYS, "1d", "C > 100.5", "C > 103.5", engine, timeframe="1d") == [(104.0, 107.0), (107.0, 109.0)]


@pytest.mark.parametrize("clock, setup, more", [
    ("1d", "C > C[1]", {}),
    (None, "C > DC", {"data_definitions": {"DC": {"expression": "C[1]", "bar_size": "1d"}}}),
    (None, "C > Extern(~Daily, C[1])", {}),
])
def test_the_fast_engine_says_that_it_cannot_run_a_daily_test_on_minute_bars(clock, setup, more):
    with pytest.raises(RustFallbackRefused, match=DAILY):
        _trades(DAYS, clock, setup, "False", {"core": "rust_only"}, timeframe="1d", **more)


@pytest.mark.parametrize("session", [None, "day"])
def test_a_daily_test_in_a_named_session_stays_on_the_fast_engine_unless_its_data_item_has_no_session(session):
    strategy = AdvancedStrategy(name="S", side="long", session="day", entry_setup="C > DC", entry_time="next_open", exit_rule="False",
                                exit_time="next_open", qty_type="shares", quantity=1, max_positions=1)
    options = {"timeframe": "1d", "sessions": {"day": "09:00 - 12:00"}, "liquidate_on_end": True, "time_index_guard": "off",
               "data_definitions": {"DC": {"expression": "C[1]", "bar_size": "1d", **({"session": session} if session else {})}}}
    if session is None:
        with pytest.raises(RustFallbackRefused, match=DAILY):
            run_backtest(strategy, DAYS, 100_000.0, {**options, "core": "rust_only"})
    else:  # the second day closes above the first: bought at the third day's first price
        found = run_backtest(strategy, DAYS, 100_000.0, {**options, "core": "rust_only"})
        assert [(trade["entry_price"], trade["exit_price"]) for trade in found["trades"]] == [(107.0, 109.0)]


#: A price path in 1-minute bars, in stock hours and around the clock.
def _walk(first, hours, days):
    closes = 100 + np.cumsum(np.random.default_rng(3).normal(0, 0.4, hours * days))
    starts = pd.bdate_range("2025-01-06", periods=days)
    return _minutes([(close - 0.2, close) for close in closes], first=first, days=[str(day.date()) for day in starts])


FRAMES = {"stock hours": (_walk(9, 6, 5), {}), "around the clock": (_walk(0, 24, 4), {"market": "crypto"})}


@pytest.mark.parametrize("hours", list(FRAMES))
@pytest.mark.parametrize("test, clocks", [("5m", (None, "5m", "1h", "1d")), ("30m", (None, "30m", "1h", "1d")), ("1h", (None, "1h", "4h", "1d")),
                                          ("1d", (None, "1d"))])
def test_both_engines_agree_on_minute_bars_or_the_fast_one_refuses(hours, test, clocks):
    frame, more = FRAMES[hours]
    for clock in clocks:
        plain = _trades(frame, clock, "C > C[1]", "C < C[1]", {"core": "python", "bar_core": "off"}, timeframe=test, **more)
        try:
            fast = _trades(frame, clock, "C > C[1]", "C < C[1]", {"core": "rust_only"}, timeframe=test, **more)
        except RustFallbackRefused as refused:
            assert test == "1d" and DAILY in str(refused), clock
        else:
            assert fast == plain and plain, clock


@pytest.mark.parametrize("test", ["15m", "4h"])
def test_the_fast_engine_names_the_true_reason_for_test_sizes_that_it_cannot_build(test):
    with pytest.raises(RustFallbackRefused, match=f"tests {test[:-1]}-(minute|hour) bars on 1-minute data, which the fast engine cannot do yet"):
        _trades(DAYS, test, "C > C[1]", "False", {"core": "rust_only"}, timeframe=test)


US_ENDS = ("10:30", "11:30", "12:30", "13:30", "14:30", "15:30", "16:00")  # the last hour of a US stock day is half an hour


def _us_hours(second_day=US_ENDS):
    """Three US stock days in hourly bars, each day at one price: 103, 106, 109. A bar opens one below its close."""
    rows = []
    for day, close, ends in (("2025-01-06", 103.0, US_ENDS), ("2025-01-07", 106.0, second_day), ("2025-01-08", 109.0, US_ENDS)):
        for stamp in ends:
            rows.append((pd.Timestamp(f"{day} {stamp}"), "AAA", close - 1, close, close - 1, close, 1000.0))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


#: The second day's bars, and the first trade of an hourly, a 4-hour and a daily strategy. A close of 103 buys at the next bar's open,
#: one of 106 sells: 102 and 105 are the first two days' opens, 108 the third's, 109 the end of the data. A 4-hour period or a day that
#: is not whole (3.5 hours, one hour, a bar missing in the middle) does not decide.
US_DAYS = {
    "seven bars": (US_ENDS, (102.0, 105.0), (102.0, 105.0), (105.0, 108.0)),
    "one missing before the last": (US_ENDS[:5] + US_ENDS[6:], (102.0, 105.0), (102.0, 105.0), (105.0, 109.0)),
    "half day": (("10:30", "11:30", "12:30", "13:00"), (102.0, 105.0), (102.0, 109.0), (105.0, 108.0)),
    "one early bar": (("10:30",), (102.0, 108.0), (102.0, 109.0), (105.0, 108.0)),
    "only the last bar": (("16:00",), (102.0, 108.0), (102.0, 109.0), (105.0, 108.0)),
}


@pytest.mark.parametrize("core", ["rust", "python"])
@pytest.mark.parametrize("test, clock", [("1h", "1h"), ("1h", "4h"), ("1h", "1d"), ("4h", "4h"), ("4h", "1d"), ("1d", "1d")])
@pytest.mark.parametrize("day", list(US_DAYS))
def test_us_hourly_bars_stamped_at_their_end_run(core, test, clock, day):
    ends, *trades = US_DAYS[day]
    found = _trades(_us_hours(second_day=ends), clock, "C == 103", "C == 106", {"core": core, "bar_core": "off"}, timeframe=test)
    assert found[0] == trades[["1h", "4h", "1d"].index(clock)]


@pytest.mark.parametrize("core", ["rust_only", "python"])
@pytest.mark.parametrize("test", ["1h", "1d"])
def test_only_the_last_bar_of_a_day_may_be_shorter(core, test):
    with pytest.raises(ValueError, match="the bars that end at 11:30 and 12:00 on 2025-01-07 are closer together than 1h") as stopped:
        _trades(_us_hours(second_day=("10:30", "11:30", "12:00", "13:00", "14:00")), "1d", "C == 103", "C == 106",
                {"core": core, "bar_core": "off"}, timeframe=test)
    assert "Python engine runs it" not in str(stopped.value)  # no promise of a run that stops


def test_a_short_last_bar_starts_a_whole_number_of_bars_after_the_one_before_it():
    from photontest.engine.source_clock import _first_observed_source_intervals

    def starts(*ends):
        found = _first_observed_source_intervals(pd.DatetimeIndex(ends), source_timeframe="1h", bar_label="end", timezone=None)
        return [str(start)[5:16] for start in found[0]]

    assert starts("2025-01-06 14:30", "2025-01-06 15:30", "2025-01-06 16:00") == ["01-06 13:30", "01-06 14:30", "01-06 15:30"]
    assert starts("2025-01-06 14:30", "2025-01-06 16:00") == ["01-06 13:30", "01-06 15:30"]  # 15:30 is missing: no hour and a half
    # A bar that ends at midnight is the last one of the day before.
    assert starts("2025-01-06 22:30", "2025-01-06 23:30", "2025-01-07 00:00", "2025-01-07 01:00") == [
        "01-06 21:30", "01-06 22:30", "01-06 23:30", "01-07 00:00"]
