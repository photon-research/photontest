"""P7-V: D17/Q6 (Daily/Weekly/Monthly and Data clocks on intraday bars) on the Rust core, strictly against Python.

A day completes at its own last bar only when it reaches the session boundary or holds the declared bars per session
(clock.rs DayPlan). Without any declared session end, a period publishes on the next period's first bar, and a week
or month whose last session is not the weekday schedule's last day publishes on the next period's first bar: the core
runs [PY]'s own plans there (sessions.prepare), as for a named Session.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_reference import daily_last_row_bars_held

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

OPTIONS = {"working_orders_mode": "creation_time", "allocator_mode": "realtest", "selector_mode": "realtest",
           "rt_source_lifecycle": True, "liquidate_on_end": True, "qty_round_step": 1.0, "timeframe": "1h",
           "time_index_guard": "off"}
JANUARY_WEEKDAYS = [d for d in range(6, 32) if pd.Timestamp(2025, 1, d).day_of_week < 5]


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options):
    options = {**OPTIONS, **options}
    reference = run_backtest(build(), frame, 100_000., dict(options))
    candidate = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
    assert all(row["core_path"] == "rust" for row in _rows(candidate)), _rows(candidate)[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    for left, right in zip(_rows(reference), _rows(candidate)):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])
    return _rows(reference)


def _frame(days, hours=(10, 11, 12), drop=(), symbols=("AAA", "BBB"), seed=3):
    """Hourly bars (bar_label end) on 2025 day numbers counted from Jan 1; `drop` holds (day, hour) or
    (symbol, day, hour)."""
    rng = np.random.default_rng(seed)
    rows = []
    for symbol in symbols:
        price = 100.
        for day in days:
            for hour in hours:
                price *= float(np.exp(rng.normal(0, .01)))
                if (day, hour) in drop or (symbol, day, hour) in drop:
                    continue
                rows.append({"date": pd.Timestamp(2025, 1, 1) + pd.Timedelta(days=day - 1, hours=hour),
                             "symbol": symbol, "O": price * .999, "H": price * 1.01, "L": price * .99, "C": price,
                             "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _strategy(clock=None, entry_time="next_open", setup="C > O", exit_rule="BarsHeld >= 1", **extra):
    return lambda: [AdvancedStrategy(name="X", side="long", decision_timeframe=clock, entry_setup=setup,
                                     entry_time=entry_time, exit_rule=exit_rule, qty_type="shares", quantity=10,
                                     max_positions=2, **extra)]


def _handlers(rows):
    return [item["handler"] for item in rows[0].get("build_warning_details", [])]


def _entries(rows):
    return sorted(str(trade.get("entry_timestamp")) for row in rows for trade in row["trades"])


# 1-2: declared days complete at their own last bar; a day missing its declared tail decides on the next
# session's first bar (1e: each session on its own).

@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("drop", [(), ((7, 12),), (("BBB", 8, 12),)], ids=["full", "tail", "symbol_tail"])
def test_declared_days(entry_time, drop):
    _strict(_strategy("1d", entry_time), _frame(range(6, 11), drop=set(drop)), {"bars_per_session": 3})
    rows = _strict(_strategy("1d", entry_time, setup="BarDate == 20250107", exit_rule="False"),
                   _frame(range(6, 11), drop=set(drop)), {"bars_per_session": 3})
    tail = drop == ((7, 12),)
    assert ("session_completion_next_session" in _handlers(rows)) == tail
    # A 1/7 decision fills at 1/7 12:00 (ThisClose) or the 1/8 open (stamped with the bar's 09:00 start).
    decided_jan7 = {"next_open": "2025-01-08 09:00:00", "this_close": "2025-01-07 12:00:00"}[entry_time]
    # The 1/7 day missing its 12:00 tail decides on the 1/8 first bar: ThisClose fills at its 10:00 close,
    # NextOpen at the next bar's open (stamped 10:00).
    assert (decided_jan7 in _entries(rows)) == (not tail)
    assert ("2025-01-08 10:00:00" in _entries(rows)) == tail


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_a_final_declared_day_completes_at_its_last_bar(entry_time):
    # Holding its three declared bars, the final 1/10 day decides at 12:00 (ThisClose fills there).
    rows = _strict(_strategy("1d", entry_time, setup="BarDate == 20250110", exit_rule="False"),
                   _frame(range(6, 11)), {"bars_per_session": 3})
    assert _entries(rows) == (["2025-01-10 12:00:00", "2025-01-10 12:00:00"] if entry_time == "this_close" else [])


def test_declared_daily_data_clock_publishes_a_day_missing_its_tail_late():
    _strict(_strategy(None, setup="C > dd", exit_rule="BarsHeld >= 2"), _frame(range(6, 11), drop={(7, 12)}),
            {"bars_per_session": 3, "data_definitions": {"dd": {"expression": "C", "bar_size": "1d"}}})
    # Closes 50 on 1/6, 200 on 1/7 (missing its 12:00 tail), 100 from 1/8: the 1/7 Daily bar is published on the
    # 1/8 first bar (1e), so the 1/8 bars read its 200 close and never enter (before: no 1/7 bar, read 50).
    frame = _frame(range(6, 11), drop={(7, 12)}, symbols=("AAA",))
    day = frame.index.get_level_values("date").day
    close = np.where(day == 6, 50., np.where(day == 7, 200., 100.))
    frame = frame.assign(O=close, H=close + 1, L=close - 1, C=close)
    rows = _strict(_strategy(None, "this_close", setup="C > dd and BarDate >= 20250108", exit_rule="False"), frame,
                   {"bars_per_session": 3, "data_definitions": {"dd": {"expression": "C", "bar_size": "1d"}}})
    assert _entries(rows) == []


@pytest.mark.parametrize("shape", ["undeclared", "declared", "named"])
def test_a_late_day_counts_in_bars_held_on_its_publishing_row(shape):
    # The 1/6 NextOpen long fills on 1/7 at 100. 1/7 decides on 1/8's first bar (undeclared days publish there; a
    # declared or named day missing its 12:00 tail too, 1e), where the exit stop `FillPrice * (0.9 + 0.001 *
    # BarsHeld)` fills (low 80). The position held the 1/7 close before that row, so BarsHeld reads 1: the stop is
    # at 90.1 and the trade's Bars is 1, on both cores. The 1/3/5 rule first counted only the decisions before the
    # reading row, left out the 1/7 one published on it, read 0 and filled at 90 (W5 #6).
    options = {"undeclared": {}, "declared": {"bars_per_session": 3},
               "named": {"sessions": {"s": "09:00 - 12:00"}}}[shape]
    rows = [{"date": pd.Timestamp(2025, 1, day, hour), "symbol": "AAA", "O": 100., "H": 101.,
             "L": 80. if (day, hour) == (8, 10) else 99., "C": 100., "V": 1e6}
            for day in range(6, 10) for hour in (10, 11, 12) if shape == "undeclared" or (day, hour) != (7, 12)]
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    build = lambda: [AdvancedStrategy(name="X", side="long", decision_timeframe="1d", entry_setup="BarDate == 20250106",
                                      entry_time="next_open", exit_rule="False",
                                      exit_stop="FillPrice * (0.9 + 0.001 * BarsHeld)", qty_type="shares", quantity=10,
                                      session="s" if shape == "named" else None)]
    rows = _strict(build, frame, options)
    [trade] = rows[0]["trades"]
    assert (str(trade["exit_timestamp"])[:19], trade["exit_kind"], trade["bars_held"]) == (
        "2025-01-08 10:00:00", "stop", 1)
    assert trade["exit_price"] == pytest.approx(90.1)


# 3: no declared session end: each period publishes on the next period's first bar, with one info line.

@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("drop", [(), (("BBB", 8, 11), ("BBB", 9, 10))], ids=["full", "missing_bars"])
def test_undeclared_days_publish_on_the_next_session(entry_time, drop):
    rows = _strict(_strategy("1d", entry_time), _frame(range(6, 11), drop=set(drop)), {})
    assert _handlers(rows).count("session_completion_next_session") == 1
    # Decisions happen on a session's first bar (10:00), never at a session's last bar.
    if entry_time == "this_close":
        assert all(t.endswith("10:00:00") for t in _entries(rows)) and _entries(rows)


def test_undeclared_daily_data_clock_publishes_on_the_next_session():
    rows = _strict(_strategy(None, setup="C > dd", exit_rule="BarsHeld >= 2"), _frame(range(6, 11)),
                   {"data_definitions": {"dd": {"expression": "C", "bar_size": "1d"}}})
    assert _handlers(rows).count("session_completion_next_session") == 1


@pytest.mark.parametrize("clock", [None, "1d"])
def test_undeclared_timeframe_extern_daily_publishes_on_the_next_session(clock):
    # A Daily timeframe Extern read alone (test clock) names no Daily clock in the info line, as [PY].
    rows = _strict(_strategy(clock, setup="C > Extern(~Daily, C) * 0.995", exit_rule="BarsHeld >= 2"),
                   _frame([d for d in JANUARY_WEEKDAYS if d != 17], drop={("BBB", 8, 11)}), {})
    assert _handlers(rows).count("session_completion_next_session") == (1 if clock else 0)


# 4: a week or month also needs its last session to be the weekday schedule's last day.

@pytest.mark.parametrize("bars_per_session", [None, 3])
def test_weekly_week_ending_thursday(bars_per_session):
    # Friday 1/17 is a holiday: the 1/13 week is known to have ended only on the 1/20 first bar. The 1/20 week is
    # the data's last (incomplete), so no period decides twice.
    frame = _frame([6, 7, 8, 9, 10, 13, 14, 15, 16, 20, 21])
    options = {"bars_per_session": bars_per_session} if bars_per_session else {}
    _strict(_strategy("1w", "this_close", exit_rule="False"), frame, options)
    rows = _strict(_strategy("1w", "this_close", setup="BarDate == 20250116", exit_rule="False"), frame, options)
    assert _entries(rows) == ["2025-01-20 10:00:00"] * 2
    rows = _strict(_strategy("1w", "this_close", setup="BarDate == 20250110", exit_rule="False"), frame, options)
    assert _entries(rows) == ["2025-01-10 12:00:00" if bars_per_session else "2025-01-13 10:00:00"] * 2


def test_undeclared_weekly_with_a_thursday_week_and_next_open_entries():
    _strict(_strategy("1w"), _frame([d for d in JANUARY_WEEKDAYS if d != 17]), {})


@pytest.mark.parametrize("missing_sunday", [False, True])
def test_crypto_week_ends_on_sunday(missing_sunday):
    days = [d for d in range(6, 30) if not (missing_sunday and d == 19)]
    _strict(_strategy("1w", "this_close", exit_rule="BarsHeld >= 3"), _frame(days, hours=range(24)), {"market": "crypto"})


def test_monthly_declared():
    days = [d for d in range(1, 120) if (pd.Timestamp(2025, 1, 1) + pd.Timedelta(days=d - 1)).day_of_week < 5]
    _strict(_strategy("1mo"), _frame(days), {"bars_per_session": 3})


@pytest.mark.parametrize("entry_time", ["this_close", "next_open"])
@pytest.mark.parametrize("missing", [(), (("BBB", 20, 10), ("BBB", 21, 11))], ids=["full", "missing_bars"])
def test_a_late_week_publishing_into_a_deciding_week(missing, entry_time):
    # Declared: the Friday-less 1/13 week publishes on the 1/20 first bar, which the 1/20 week owns and which also
    # decides at its own Friday close: two decisions of two weeks (ae1dfc188).
    _strict(_strategy("1w", entry_time), _frame([d for d in JANUARY_WEEKDAYS if d != 17], drop=set(missing)),
            {"bars_per_session": 3})


GOOD_FRIDAY = pd.Timestamp("2024-03-29")
# test_calendar_causality.HOLIDAY_PERIODS: a week (month) ending on Good Friday 2024 publishes on the 4/1 first bar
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


def _holiday_hourly(start, end, until=None):
    rows = []
    for day in pd.bdate_range(start, end).drop(GOOD_FRIDAY):
        for hour in (10, 11, 12):
            stamp = day + pd.Timedelta(hours=hour)
            if until is not None and stamp > pd.Timestamp(until):
                continue
            price = 100.0 + day.day_of_year + hour / 100
            rows.append({"date": stamp, "symbol": "AAA", "O": price, "H": price + 1, "L": price - 1,
                         "C": price + 0.5, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


@pytest.mark.parametrize("entry_time", ["this_close", "next_open", "next_close"])
@pytest.mark.parametrize("clock", sorted(HOLIDAY_PERIODS))
def test_declared_period_ending_on_a_holiday_publishes_on_the_next_period(clock, entry_time):
    """Good Friday controls, strict on Rust (NextClose on a coarse clock stays on the Python engines)."""
    start, end, expected = HOLIDAY_PERIODS[clock]
    build = lambda: [AdvancedStrategy(name="p", side="long", decision_timeframe=clock, entry_setup="1",
                                      entry_time=entry_time, exit_rule="1", exit_time="this_close",
                                      qty_type="shares", quantity=10, max_positions=1, allow_pyramid=False)]
    options = {**OPTIONS, "bars_per_session": 3}
    for cut in (None, "2024-03-28 12:00", "2024-04-01 10:00", "2024-04-05 12:00", "2024-04-30 12:00"):
        if cut is not None and pd.Timestamp(cut) >= pd.Timestamp(end):
            continue
        frame = _holiday_hourly(start, end, until=cut)
        if entry_time == "next_close":
            candidate = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
            assert candidate["core_path"] == "python"
            assert "NextClose entries require the RealTest selector" in candidate["core_fallback"]["reason"]
            continue
        rows = _strict(build, frame, options)
        if cut is None:
            assert [(t, round(float(trade["entry_price"]), 4)) for t, trade in
                    zip(_entries(rows), sorted(rows[0]["trades"], key=lambda x: str(x["entry_timestamp"])))] == [
                (str(pd.Timestamp(stamp)), price) for stamp, price in expected[entry_time]]


# 5: a Data clock with a Weekly BarSize on a first-observed declared run.

@pytest.mark.parametrize("bars_per_session", [None, 3])
def test_weekly_data_clock(bars_per_session):
    _strict(_strategy(None, setup="C > wk", exit_rule="BarsHeld >= 2"),
            _frame([d for d in JANUARY_WEEKDAYS if d != 17]),
            {**({"bars_per_session": bars_per_session} if bars_per_session else {}),
             "data_definitions": {"wk": {"expression": "C", "bar_size": "1w"}}})


# A declared calendar's sessions are [PY]'s calendar windows (the core runs its plan).

@pytest.mark.parametrize("drop_final", [False, True])
def test_daily_clock_on_a_declared_calendar(drop_final):
    days = pd.bdate_range("2024-03-04", periods=8)
    stamps = [d + pd.Timedelta(hours=9.5 + k) for d in days for k in range(7)]
    stamps.remove(days[2] + pd.Timedelta(hours=15.5))
    rng = np.random.default_rng(5)
    frames = []
    for symbol in ("A", "B"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, .01, len(stamps))))
        frames.append(pd.DataFrame(dict(O=close * .999, H=close * 1.01, L=close * .99, C=close, V=1e6),
                                   index=pd.MultiIndex.from_product([pd.DatetimeIndex(stamps), [symbol]],
                                                                    names=["date", "symbol"])))
    frame = pd.concat(frames).sort_index()
    frame.index = frame.index.set_levels(frame.index.levels[0].tz_localize("America/New_York"), level=0)
    frame.attrs.update(timeframe="1h", bar_label="start")
    if drop_final:
        frame = frame.iloc[:-2]
    _strict(_strategy("1d"), frame, {"calendar": "XNYS", "bar_label": "start"})


# Found by the P7-V sweep.

@pytest.mark.parametrize("bars_per_session", [None, 3])
def test_a_price_order_holds_its_slot_without_the_symbol_bar_on_its_execution_row(bars_per_session):
    # BBB scores first but lacks its bars from the execution row of the 1/8 decision on (1/9 11:00 when published
    # on the 1/9 first bar, 1/9 10:00 when declared). Rust (KNOWN_BUGS Daily-Intraday-1 case 4, Codex P1): BBB's
    # limit rests from that row and holds the slot for the day whatever its later bars, so it expires unfilled and
    # AAA is refused (max_positions); no later bar decides at the execution row who trades
    # (test_daily_first_bar_slot.py). [PY] places no order for BBB there and AAA takes the slot.
    drop = {("BBB", 9, 11), ("BBB", 9, 12)} | ({("BBB", 9, 10)} if bars_per_session else set())
    frame = _frame(range(6, 13), drop=drop, seed=4)
    frame.loc[frame.index.get_level_values("symbol") == "BBB", ["O", "H", "L", "C"]] *= 2
    build = lambda: [AdvancedStrategy(name="X", side="long", decision_timeframe="1d", entry_setup="BarDate == 20250108",
                                      entry_limit="C * 1.01", setup_score="C", exit_rule="False", qty_type="shares",
                                      quantity=10, max_positions=1)]
    options = {**OPTIONS, "include_refused_entries": True,
               **({"bars_per_session": bars_per_session} if bars_per_session else {})}
    python = _rows(run_backtest(build(), frame, 100_000., {**options, "core": "python"}))
    assert [trade["symbol"] for trade in python[0]["trades"]] == ["AAA"]
    rust = _rows(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
    assert rust[0]["core_path"] == "rust", rust[0].get("core_fallback")
    assert rust[0]["trades"] == []
    execution = "2025-01-09 10:00:00" if bars_per_session else "2025-01-09 11:00:00"
    assert [(row["date"], row["symbol"], row["cap_name"]) for row in rust[-1]["refused_entries"]] == [
        (execution, "AAA", "max_positions")]


@pytest.mark.parametrize("size", ["1d", "1w"])
@pytest.mark.parametrize("bars_per_session", [None, 3])
def test_bars_held_on_a_data_clock_run_counts_grid_rows(size, bars_per_session):
    # A test-clock strategy on a run with a Data clock counts every grid row as held, also where its symbol has
    # no bar ([PY] bars_held_asof).
    frame = _frame([d for d in JANUARY_WEEKDAYS if d != 17],
                   drop={("BBB", d, h) for d in (8, 14, 21) for h in (11,)} | {("AAA", 15, 10)}, seed=6)
    _strict(_strategy(None, "this_close", setup="C > dk * 0.99", exit_rule="BarsHeld >= 2", exit_time="this_close"),
            frame, {**({"bars_per_session": bars_per_session} if bars_per_session else {}),
                    "data_definitions": {"dk": {"expression": "MA(C, 3)", "bar_size": size}}})


@pytest.mark.parametrize("missing_hours", [(10, 11, 12), (11, 12)], ids=["day", "tail"])
@pytest.mark.parametrize("exit_rule", ["False", "BarsHeld >= 1"])
@pytest.mark.parametrize("allow_missing_bar", [None, True, False])
@pytest.mark.parametrize("shape", ["undeclared", "declared", "named"])
def test_a_daily_market_order_carries_past_a_missing_day(shape, allow_missing_bar, exit_rule, missing_hours):
    # BBB lacks all of 1/9 (or its 1/9 tail). Unless AllowMissingBar is False, the 1/8 NextOpen order carries to BBB's next bar (not
    # past the next decision row when published on the next session's first bar); with AllowMissingBar True a day
    # decides on any bar of the symbol that day (1e item 6). The named-Session clock runs the same native plan. A
    # carried fill on a row that publishes the day before (undeclared, BBB's only 1/9 bar on 1/9's first row) did
    # not hold 1/9 and starts at BarsHeld 0 ([PY] _entry_bars_held): `BarsHeld >= 1` exits after 1/10, not one hour
    # after the fill. The Rust core seeds it the same way (P8-D item 2).
    options = {"undeclared": {}, "declared": {"bars_per_session": 3},
               "named": {"sessions": {"s": "09:00 - 12:00"}}}[shape]
    session = {"session": "s"} if shape == "named" else {}
    if shape == "undeclared" and missing_hours == (11, 12) and exit_rule != "False" and allow_missing_bar is not False:
        build = _strategy("1d", setup="BarDate == 20250108", exit_rule=exit_rule, allow_missing_bar=allow_missing_bar)
        frame = _frame(range(6, 14), drop={("BBB", 9, hour) for hour in missing_hours})
        reference = _rows(run_backtest(build(), frame, 100_000., {**OPTIONS, **options}))
        assert [(t["symbol"], str(t["entry_timestamp"]), str(t["exit_timestamp"])) for t in reference[0]["trades"]] == [
            ("AAA", "2025-01-09 10:00:00", "2025-01-10 10:00:00"), ("BBB", "2025-01-10 09:00:00", "2025-01-11 10:00:00")]
    build = _strategy("1d", setup="BarDate == 20250108", exit_rule=exit_rule, allow_missing_bar=allow_missing_bar,
                      **session)
    frame = _frame(range(6, 14), drop={("BBB", 9, hour) for hour in missing_hours})
    if shape != "undeclared" and missing_hours == (11, 12) and exit_rule != "False":
        # Rust-only, native agrees (KNOWN_BUGS Daily-Intraday-1 case 2, RUST_CORE_SEMANTICS "a day counts for a
        # symbol when it has a close in it"): BBB held 1/9's only close (10:00), so 1/9 counts and the late 1/9
        # decision on 1/10's first row reads BarsHeld 1: BBB exits on 1/10's first open like AAA. Python counts no
        # day without a close on the decision row and exits a day later. AAA's full days stay equal to Python.
        reference = _rows(run_backtest(build(), frame, 100_000., {**OPTIONS, **options, "core": "python"}))
        candidate = _rows(run_backtest(build(), frame, 100_000., {**OPTIONS, **options, "core": "rust"}))
        assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
        trades = lambda rows, symbol: [(str(t["entry_timestamp"])[:16], str(t["exit_timestamp"])[:16], t["bars_held"],
                                        t["entry_price"], t["exit_price"], t["shares"])
                                       for t in rows[0]["trades"] if t["symbol"] == symbol]
        assert trades(candidate, "AAA") == trades(reference, "AAA")
        bbb = frame.xs("BBB", level="symbol")
        [(entry, exit_, bars, entry_price, exit_price, shares)] = trades(candidate, "BBB")
        assert (entry, exit_, bars, shares) == ("2025-01-09 09:00", "2025-01-10 09:00", 1, 10.)
        # the 1/9 10:00 and 1/10 10:00 opens (bars labelled at their end), float32 like the bar data
        assert (entry_price, exit_price) == pytest.approx(
            (bbb.loc["2025-01-09 10:00", "O"], bbb.loc["2025-01-10 10:00", "O"]), rel=1e-6)
        return
    _strict(build, frame, options)


@pytest.mark.parametrize("allow_missing_bar", [None, True, False])
@pytest.mark.parametrize("shape", ["declared", "named"])
def test_a_daily_price_order_rests_to_a_later_first_bar_on_every_clock(shape, allow_missing_bar):
    # KNOWN_BUGS Daily-Intraday-1 case 4 (Codex P2 on the named clock): BBB has no 1/9 10:00 bar (it starts at 09:00)
    # and its 1/8 limit touches on the 11:00 bar. The order rests from 1/9's first row and fills there, at its
    # limit, whatever AllowMissingBar says, on the declared and the named-Session clock alike (the named branch
    # dropped it). [PY] fills it only with AllowMissingBar True; that cell stays a strict compare.
    options = {"declared": {"bars_per_session": 3}, "named": {"sessions": {"s": "09:00 - 12:00"}}}[shape]
    session = {"session": "s"} if shape == "named" else {}
    frame = _frame(range(6, 14), drop={("BBB", 9, 10)})
    close = frame.loc[(pd.Timestamp("2025-01-08 12:00"), "BBB"), "C"]
    frame.loc[(pd.Timestamp("2025-01-09 11:00"), "BBB"), "L"] = close * .98
    build = lambda: [AdvancedStrategy(name="X", side="long", decision_timeframe="1d", entry_setup="BarDate == 20250108",
                                      entry_limit="C * 0.99", exit_rule="BarsHeld >= 1", qty_type="shares", quantity=10,
                                      max_positions=2, symbols=["BBB"], allow_missing_bar=allow_missing_bar, **session)]
    if allow_missing_bar:
        _strict(build, frame, options)
    rows = _rows(run_backtest(build(), frame, 100_000., {**OPTIONS, **options, "core": "rust"}))
    assert rows[0]["core_path"] == "rust", rows[0].get("core_fallback")
    [trade] = rows[0]["trades"]
    assert str(trade["entry_timestamp"])[:16] == "2025-01-09 10:00"  # the 11:00 bar, labelled at its end
    assert trade["entry_price"] == pytest.approx(close * .99, rel=1e-6)


@pytest.mark.parametrize("members", ["*", "ALL", ["*"], ["A", "B"]])
def test_late_daily_group_entry_budget_runs_for_every_membership_spelling(members):
    """8a finding 6 + 1e item 3: a StatsGroup MaxEntries over Daily strategies whose 1/7 day misses its declared tail
    (a late decision on the 1/8 first bar) runs on Rust for every membership spelling (`*` like ALL), equal to
    Python; the owning member is the first in strategy order."""
    build = lambda: [AdvancedStrategy(name=name, side="long", decision_timeframe="1d", entry_setup=setup,
                                      entry_time="this_close", exit_rule="False", qty_type="shares", quantity=10,
                                      max_positions=1, symbols=[symbol])
                     for name, symbol, setup in (("A", "AAA", "BarDate == 20250107"),
                                                 ("B", "BBB", "BarDate == 20250108"))]
    options = {**OPTIONS, "bars_per_session": 3,
               "stats_groups": {"g": {"strategies": members, "max_entries": "Max(0, 1 - PosCount)"}}}
    _strict(build, _frame(range(6, 11), drop={(7, 12)}), options)


@pytest.mark.parametrize("exit_hour,waived", [(10, False), (12, True)])
def test_case1_helper_waives_only_an_exit_on_the_day_s_decision_row(exit_hour, waived):
    # Codex fix check P2 on #6: AAA's only 1/7 bar is 10:00, BBB trades to 12:00, so the shared Daily clock decides
    # 1/7 at 12:00. An AAA exit at 10:00 (its last row of the day) comes before that decision: neither core holds
    # the 1/7 close there, so a Rust Bars one lower is a real undercount and stays strict. On the decision row
    # itself (a 12:00 exit of BBB) case 1 holds and the helper names the trade.
    from tests.rust_core_reference import daily_last_row_bars_held

    stamps = [pd.Timestamp(2025, 1, day, hour) for day in (6, 7) for hour in (10, 11, 12)]
    index = pd.MultiIndex.from_tuples([(t, s) for t in stamps for s in ("AAA", "BBB")
                                       if not (s == "AAA" and t.day == 7 and t.hour > 10)], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1e6}, index=index)
    symbol = "AAA" if exit_hour == 10 else "BBB"
    exit_row = 3 + (exit_hour - 10)

    def result(bars):
        return [{"strategy_name": "X", "bar_dates": stamps, "session_labels": [20250106] * 3 + [20250107] * 3,
                 "temporal_contract": {"is_intraday": True, "strategy_clocks": {"X": {"bar_size": "1d"}}},
                 "trades": [{"symbol": symbol, "entry_date": 0, "exit_date": exit_row, "bars_held": bars}]}]

    expected = daily_last_row_bars_held(result(2), result(1), frame)
    assert len(expected) == int(waived)


@pytest.mark.parametrize("core", ["python", "rust"])
@pytest.mark.parametrize("shape", ["observed", "named"])
def test_an_explicit_next_open_daily_price_order_is_refused_by_name(shape, core):
    # Codex fix check P2 on #6: a NextOpen limit judged only at the open cannot meet a missing first bar on a Daily
    # clock over intraday bars, because the compiler refuses that shape on every scheduled clock (an Intraday price
    # entry or a market entry only), on both cores, before any order exists.
    options = {"observed": {}, "named": {"sessions": {"s": "09:00 - 12:00"}}}[shape]
    session = {"session": "s"} if shape == "named" else {}
    build = lambda: [AdvancedStrategy(name="X", side="long", decision_timeframe="1d", entry_setup="BarDate == 20250108",
                                      entry_time="next_open", entry_limit="C * 0.99", exit_rule="BarsHeld >= 1",
                                      qty_type="shares", quantity=10, **session)]
    frame = _frame(range(6, 14), drop={("BBB", 9, 10)})
    with pytest.raises(ValueError, match="fixed-share/percent Intraday price entries"):
        run_backtest(build(), frame, 100_000., {**OPTIONS, **options, "core": core})
