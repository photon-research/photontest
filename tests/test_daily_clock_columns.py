"""A data column on a Daily strategy clock is read at the symbol's last real bar of the day: the bar its daily close
comes from. It is missing only when the symbol has no real bar that day, or the column is missing on that bar."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

_DAYS = pd.bdate_range("2024-01-02", periods=8)
_HOURS = pd.to_timedelta(np.arange(10, 17), unit="h")
_DATES = pd.DatetimeIndex([day + hour for day in _DAYS for hour in _HOURS])
_SYMBOLS = ("AAA", "BBB", "CCC")


def _frame(seed=3, flags=None):
    rng = np.random.default_rng(seed)
    parts = []
    for symbol in _SYMBOLS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(_DATES))))
        open_ = close * np.exp(rng.normal(0, 0.003, len(_DATES)))
        index = pd.MultiIndex.from_product([_DATES, [symbol]], names=["date", "symbol"])
        parts.append(pd.DataFrame(dict(
            O=open_, H=np.maximum(open_, close) * 1.002, L=np.minimum(open_, close) * 0.998, C=close,
            V=rng.integers(100, 1000, len(_DATES)).astype(float),
            flag=(rng.uniform(size=len(_DATES)) < 0.5).astype(float) if flags is None else 0.0,
        ), index=index))
    frame = pd.concat(parts).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _hours(day):
    return _DATES[_DATES.normalize() == _DAYS[day]]


def _trades(core, frame, entry_setup="flag > 0", options=None, exit_rule="BarsHeld >= 1"):
    strategy = AdvancedStrategy(name="DailyColumn", side="long", entry_setup=entry_setup, exit_rule=exit_rule,
                                decision_timeframe="1d", qty_type="shares", quantity=1, max_positions=5)
    result = run_backtest(strategy, frame, options={"timeframe": "1h", **(options or {}), "core": core})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return [(t["symbol"], t["entry_date"], t["exit_date"], round(t["entry_price"], 9), round(t["exit_price"], 9),
             t["shares"]) for t in result["trades"]]


def _entry_days(trades):
    return {(symbol, int(entry) // len(_HOURS)) for symbol, entry, *_ in trades}


# --- the Python rule ---------------------------------------------------------------------------------------------

def test_column_is_read_at_the_symbols_last_real_bar():
    # BBB has no bar at day 3's last grid time. Its day-3 close comes from 15:00, so its flag does too.
    frame = _frame(flags=0)
    frame.loc[(_hours(3)[-2], "BBB"), "flag"] = 1.0
    frame = frame.drop([(_hours(3)[-1], "BBB")])
    assert _entry_days(_trades("python", frame)) == {("BBB", 4)}


def test_column_missing_on_the_last_real_bar_is_missing():
    # No fallback to an earlier bar of the day.
    frame = _frame(flags=0)
    frame.loc[(_hours(2)[:-1], "CCC"), "flag"] = 1.0
    frame.loc[(_hours(2)[-1], "CCC"), "flag"] = np.nan
    assert _trades("python", frame) == []


def test_mid_day_value_is_not_read():
    frame = _frame(flags=0)
    frame.loc[(_hours(2)[3], "AAA"), "flag"] = 1.0
    frame.loc[(_hours(5)[-1], "AAA"), "flag"] = 1.0
    assert _entry_days(_trades("python", frame)) == {("AAA", 6)}


def test_symbol_without_a_bar_that_day_has_no_value():
    # AAA misses day 3; a flag on a row of day 3 that is not a real bar (no prices) is not read.
    frame = _frame(flags=0)
    frame = frame.drop([(hour, "AAA") for hour in _hours(3)[:-1]])
    frame.loc[(_hours(3)[-1], "AAA"), ["O", "H", "L", "C", "V"]] = np.nan
    frame.loc[(_hours(3)[-1], "AAA"), "flag"] = 1.0
    assert _trades("python", frame) == []


def test_a_later_bar_does_not_change_the_days_value():
    # Causal: the value for day 2 decides the next day's entry; changing day 3's bars changes no day-2 decision.
    frame = _frame(flags=0)
    frame.loc[(_hours(2)[-1], "AAA"), "flag"] = 1.0
    before = _entry_days(_trades("python", frame))
    frame.loc[(_hours(3)[:], "AAA"), "flag"] = 0.0
    frame.loc[(_hours(3)[0], "AAA"), ["O", "H", "L", "C"]] *= 1.01
    assert before == {("AAA", 3)} and _entry_days(_trades("python", frame)) == before


# --- the Rust core trades as Python, trade by trade --------------------------------------------------------------

def _gappy(kind):
    frame = _frame()
    if kind == "last_grid_bar":  # BBB misses the day's last grid bar on three days
        frame = frame.drop([(_hours(day)[-1], "BBB") for day in (1, 3, 5)])
    elif kind == "whole_day":  # AAA has no bar on day 3, and a row without prices on day 5's last hour
        frame = frame.drop([(hour, "AAA") for hour in _hours(3)])
        frame.loc[(_hours(5)[-1], "AAA"), ["O", "H", "L", "C", "V"]] = np.nan
    elif kind == "nan_on_last_bar":  # CCC's flag is missing on its last bar of three days
        frame.loc[[(_hours(day)[-1], "CCC") for day in (1, 2, 4)], "flag"] = np.nan
    return frame


# KNOWN_BUGS Daily-Intraday-1 case 2: on a day a symbol misses its last hours, Python counts no day in BarsHeld and
# exits a day late; Rust counts the day (the symbol has a close in it), the rule on merit. On such panels Python's
# reference exits at the first Daily decision after the entry, which is what Rust's BarsHeld >= 1 decides there.
CASE2_PYTHON_EXIT = {"BarsHeld >= 1": "1"}


def _same(frame, entry_setup="flag > 0", options=None, case2=False):
    pytest.importorskip("photon_rust_core")
    python = _trades("python", frame, entry_setup, options, "1" if case2 else "BarsHeld >= 1")
    assert python, "the case must trade"
    assert _trades("rust_only", frame, entry_setup, options) == python
    return python


@pytest.mark.parametrize("kind", ["full", "last_grid_bar", "whole_day", "nan_on_last_bar"])
def test_rust_matches_python(kind):
    _same(_gappy(kind), case2=kind == "last_grid_bar")


@pytest.mark.parametrize("kind", ["full", "last_grid_bar", "whole_day"])
def test_rust_matches_python_through_a_library_formula(kind):
    _same(_gappy(kind), "ok & C > 0", {"library": {"ok": "flag > 0.5"}}, case2=kind == "last_grid_bar")


def test_rust_matches_python_on_a_column_named_extra():
    frame = _gappy("last_grid_bar").rename(columns={"flag": "extra"})
    _same(frame, "extra > 0", case2=True)


def test_rust_matches_python_for_a_daily_value_read_in_arithmetic():
    _same(_gappy("last_grid_bar"), "flag * C > 50", case2=True)


@pytest.mark.parametrize("fields", [
    dict(entry_setup="MA(flag, 2) > 0.6"),
    dict(entry_setup="flag[1] > 0 & flag > 0"),
    dict(entry_setup="flag > -1", exit_rule="flag < 0.5 | BarsHeld >= 3"),
    dict(entry_setup="flag > -1", setup_score="flag + C / 1000", max_positions=1),
    dict(entry_setup="Extern(AAA, flag) > 0"),
], ids=["ma", "lagged", "exit_rule", "setup_score", "extern"])
@pytest.mark.parametrize("kind", ["last_grid_bar", "whole_day"])
def test_rust_matches_python_in_other_forms(fields, kind):
    pytest.importorskip("photon_rust_core")
    frame = _gappy(kind)
    rows = {}
    for core in ("python", "rust_only"):
        spec = {**dict(name="DailyColumn", side="long", exit_rule="BarsHeld >= 1", decision_timeframe="1d",
                       qty_type="shares", quantity=1, max_positions=5), **fields}
        if core == "python" and kind == "last_grid_bar":
            spec["exit_rule"] = CASE2_PYTHON_EXIT.get(spec["exit_rule"], spec["exit_rule"])
        strategy = AdvancedStrategy(**{k: v for k, v in spec.items() if v is not None})
        result = run_backtest(strategy, frame, options={"timeframe": "1h", "core": core})
        assert core == "python" or result["core_path"] == "rust"
        rows[core] = [(t["symbol"], t["entry_date"], t["exit_date"], round(t["entry_price"], 9))
                      for t in result["trades"]]
    assert rows["python"] and rows["rust_only"] == rows["python"]


def _fine_frame(dates, timeframe, seed=1):
    rng = np.random.default_rng(seed)
    parts = []
    for symbol in ("AAA", "BBB"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        index = pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])
        parts.append(pd.DataFrame(dict(O=close, H=close * 1.002, L=close * 0.998, C=close, V=500.0,
                                       flag=(rng.uniform(size=len(dates)) < 0.5).astype(float)), index=index))
    frame = pd.concat(parts).sort_index()
    frame.attrs.update(timeframe=timeframe, bar_label="end")
    return frame


def _clock_trades(core, frame, clock, timeframe):
    strategy = AdvancedStrategy(name="ClockColumn", side="long", entry_setup="flag > -1", exit_rule="BarsHeld >= 1",
                                decision_timeframe=clock, qty_type="shares", quantity=1, max_positions=5)
    result = run_backtest(strategy, frame, options={"timeframe": timeframe, "core": core})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return [(t["symbol"], t["entry_date"], t["exit_date"], round(t["entry_price"], 9)) for t in result["trades"]]


def test_native_daily_clock_reads_the_last_real_bar():
    # 5-minute bars: the Daily clock runs on Python's own day plan (a native clock in the core). AAA misses
    # 01-02's last bar; its flag at 15:55 is that day's value, so it enters on 01-03 (the day is published on
    # 01-03's first bar) as BBB does.
    pytest.importorskip("photon_rust_core")
    days = pd.bdate_range("2024-01-02", periods=5)
    dates = pd.DatetimeIndex([day + pd.Timedelta(hours=10, minutes=5 * k) for day in days for k in range(1, 73)])
    frame = _fine_frame(dates, "5m").drop([(dates[71], "AAA")])
    python = _clock_trades("python", frame, "1d", "5m")
    assert ("AAA", 73) in {row[:2] for row in python}
    assert _clock_trades("rust_only", frame, "1d", "5m") == python


def test_weekly_clock_reads_the_last_real_bar():
    # A week whose last day BBB misses takes the column from BBB's last real bar, as its weekly close.
    pytest.importorskip("photon_rust_core")
    days = pd.bdate_range("2024-01-01", periods=20)
    dates = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in days for hour in range(10, 17)])
    frame = _fine_frame(dates, "1h")
    friday = dates[dates.normalize() == days[4]]
    frame = frame.drop([(hour, "BBB") for hour in friday])
    python = _clock_trades("python", frame, "1w", "1h")
    assert python
    assert _clock_trades("rust_only", frame, "1w", "1h") == python


# A Weekly/Monthly clock on daily bars refused a data column on Rust ("input:flag on 1w") until 653a98ef7 (543 row
# 37): the clock now runs [PY]'s own legacy plan (strategy_clock.build_strategy_clock_plan) as a native clock, and the
# column is read at the symbol's last real bar of the period. Parity test of the plans:
# tests/test_rust_core_legacy_clocks.py::test_legacy_weekly_monthly_clocks_rust_equals_python; the column read is
# checked here, Rust equal to the Python engine (compare_results exact: trades and equity).
_CLOCK_DAYS = pd.bdate_range("2024-01-02", periods=130)


def _clock_both(frame, clock, entry_setup="flag > 0"):
    from photontest.engine.rust.compare import compare_results

    pytest.importorskip("photon_rust_core")
    runs = {}
    for core in ("python", "rust_only"):
        strategy = AdvancedStrategy(name="ClockColumn", side="long", entry_setup=entry_setup,
                                    exit_rule="BarsHeld >= 1", decision_timeframe=clock, qty_type="shares",
                                    quantity=1, max_positions=5)
        runs[core] = run_backtest(strategy, frame, options={"timeframe": "1d", "core": core})
    assert runs["rust_only"]["core_path"] == "rust"
    report = compare_results(runs["python"], runs["rust_only"], kind="case", exact=True)
    assert report.passed, report.text()
    return sorted((t["symbol"], t["entry_date"]) for t in runs["python"]["trades"])


def _period_ends(clock):
    rows = pd.Series(range(len(_CLOCK_DAYS)))
    return rows.groupby(_CLOCK_DAYS.to_period("W" if clock == "1w" else "M")).max().to_numpy()


@pytest.mark.parametrize("clock", ["1w", "1mo"])
def test_weekly_and_monthly_clock_on_daily_bars_read_the_column_as_python(clock):
    trades = _clock_both(_fine_frame(_CLOCK_DAYS, "1d"), clock)
    assert len(trades) >= 4


@pytest.mark.parametrize("clock", ["1w", "1mo"])
def test_weekly_and_monthly_clock_on_daily_bars_decide_at_the_period_end(clock):
    """No look-ahead: the decision at a period's last day reads only bars up to that day. A flag set from the day
    after period p's end through period p+1's end enters at the open after p+1's end, not after p's end; a flag on
    the last day of period p alone moves the decision (enters after p's end); the earlier days of p do not."""
    ends = _period_ends(clock)
    p = 2
    flat = _fine_frame(_CLOCK_DAYS, "1d")
    flat["flag"] = 0.0

    def entries(rows):
        frame = flat.copy()
        frame.loc[[(_CLOCK_DAYS[row], "AAA") for row in rows], "flag"] = 1.0
        return _clock_both(frame, clock)

    assert entries(range(ends[p] + 1, ends[p + 1] + 1)) == [("AAA", ends[p + 1] + 1)]
    assert entries([ends[p]]) == [("AAA", ends[p] + 1)]
    assert entries(range(ends[p - 1] + 1, ends[p])) == []


# --- round 2 -----------------------------------------------------------------------------------------------------

def _rows(dates, timeframe, bar_label, seed=5, flags=None):
    rng = np.random.default_rng(seed)
    parts = []
    for symbol in ("AAA", "BBB"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        index = pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])
        flag = (rng.uniform(size=len(dates)) < 0.5).astype(float) if flags is None else flags(dates)
        parts.append(pd.DataFrame(dict(O=close, H=close * 1.002, L=close * 0.998, C=close, V=500.0, flag=flag),
                                  index=index))
    frame = pd.concat(parts).sort_index()
    frame.attrs.update(timeframe=timeframe, bar_label=bar_label)
    return frame


def _both(frame, options, case2=False, **fields):
    pytest.importorskip("photon_rust_core")
    spec = {**dict(name="Round2", side="long", entry_setup="flag > 0", exit_rule="BarsHeld >= 1",
                   decision_timeframe="1d", qty_type="shares", quantity=1, max_positions=5), **fields}
    out = {}
    for core in ("python", "rust_only"):
        exit_rule = spec["exit_rule"]
        if case2 and core == "python":
            exit_rule = CASE2_PYTHON_EXIT.get(exit_rule, exit_rule)
        strategy = AdvancedStrategy(**{k: v for k, v in {**spec, "exit_rule": exit_rule}.items() if v is not None})
        result = run_backtest(strategy, frame, options={**options, "core": core})
        assert core == "python" or result["core_path"] == "rust"
        out[core] = [(t["symbol"], t["entry_date"], t["exit_date"], round(t["entry_price"], 9))
                     for t in result["trades"]]
    return out["python"], out["rust_only"]


def _midnight_frame(flags=None):
    # Start-labelled UTC hours at 23:30 and 00:30: the 23:30 bar ends at 00:30, so each day is its 23:30 bar of the
    # evening before and its 00:30 bar (two bars, the declared session), decided at 01:30. The core's plain Daily clock.
    days = pd.date_range("2024-01-02", periods=8, freq="D")
    dates = pd.DatetimeIndex(sorted(t for day in days for t in (day - pd.Timedelta(minutes=30),
                                                                 day + pd.Timedelta(minutes=30))))
    return _rows(dates, "1h", "start", flags=flags)


@pytest.mark.parametrize("setup", ["flag > 0", "C > C[1]", "flag > 0 & C > O"])
def test_a_bar_crossing_midnight_belongs_to_the_day_it_ends_in(setup):
    # The day's column and close come from the same bar as in Python; the 23:30 bar never feeds the day it starts in.
    python, rust = _both(_midnight_frame(), {"timeframe": "1h", "bar_label": "start", "bars_per_session": 2},
                         entry_setup=setup)
    assert python and rust == python


def test_a_flag_on_the_bar_crossing_midnight_is_not_read_early():
    # Only the 23:30 bars carry the flag. A day's value is its 00:30 bar's (its last real bar), so nothing enters; the
    # 23:30 bar of the same calendar date belongs to the next day, decided after it.
    frame = _midnight_frame(flags=lambda dates: (dates.hour == 23).astype(float))
    python, rust = _both(frame, {"timeframe": "1h", "bar_label": "start", "bars_per_session": 2})
    assert python == [] and rust == []


def test_a_calendar_value_on_a_native_daily_clock_keeps_its_read():
    # A short end-labelled day on 24 declared bars runs Python's own Daily plan (a native clock in the core). AAA
    # misses one 12:00 bar that BBB has; a calendar value is not a data column and keeps its plain read (Python
    # masks it where AAA has no bar on the sampled row), so AAA does not read 11:00 for that day.
    days = pd.bdate_range("2024-01-02", periods=8)
    dates = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in days for h in (10, 11, 12)])
    frame = _rows(dates, "1h", "end").drop([(dates[8], "AAA")])
    python, rust = _both(frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 24},
                         entry_setup="Extern(~Hourly, BarTime) == 1100 | C > C[1]")
    assert python and rust == python


def test_a_data_column_in_daily_setup_refuses_on_rust():
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.dispatch import RustFallbackRefused

    frame = _gappy("full")
    strategy = AdvancedStrategy(name="Gate", side="long", entry_setup="C > 0", daily_setup="flag > 0",
                                exit_rule="BarsHeld >= 3", qty_type="shares", quantity=1, max_positions=5)
    with pytest.raises(RustFallbackRefused, match="a data column in DailySetup"):
        run_backtest(strategy, frame, options={"timeframe": "1h", "core": "rust_only"})


def test_local_days_that_split_bars_unlike_utc_days_match():
    # Los Angeles 14:00-19:00 is 22:00-03:00 UTC: both cores group the source's own (local) days, Python's Daily plan.
    days = pd.bdate_range("2024-01-02", periods=6)
    dates = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in days for h in range(15, 20)],
                             tz="America/Los_Angeles")
    frame = _rows(dates, "1h", "end")
    python, rust = _both(frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 5})
    assert python and rust == python


def test_local_days_that_complete_unlike_utc_days_match():
    # New York 23:00 and 00:00 (end labels): each session completes at local midnight, on both cores.
    days = pd.bdate_range("2024-01-02", periods=6)
    dates = pd.DatetimeIndex([t for day in days for t in (day + pd.Timedelta(hours=23), day + pd.Timedelta(days=1))],
                             tz="America/New_York")
    frame = _rows(dates, "1h", "end", flags=lambda dates: np.ones(len(dates)))
    python, rust = _both(frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 24})
    assert python and rust == python


@pytest.mark.parametrize("bars_per_session", [7, None])
def test_new_york_session_column_read_matches(bars_per_session):
    # 10:00-16:00 New York: a non-UTC source reads Python's local Daily plan, declared bars or not.
    days = pd.bdate_range("2024-01-02", periods=6)
    dates = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in days for h in range(10, 17)],
                             tz="America/New_York")
    frame = _rows(dates, "1h", "end").drop([(dates[13], "BBB"), (dates[20], "BBB")])  # BBB misses two days' last bar
    options = {"timeframe": "1h", "bar_label": "end", **({"bars_per_session": bars_per_session} if bars_per_session
                                                          else {})}
    python, rust = _both(frame, options, case2=True)
    assert python and rust == python


def test_new_york_prices_on_the_plain_daily_clock_still_run():
    # The refusal is for data columns only: the same New York run reading prices runs and matches.
    days = pd.bdate_range("2024-01-02", periods=6)
    dates = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in days for h in range(10, 17)],
                             tz="America/New_York")
    python, rust = _both(_rows(dates, "1h", "end"), {"timeframe": "1h", "bar_label": "end"}, entry_setup="C > C[1]")
    assert python and rust == python


# --- round 3: the core's Daily days in every Daily input Python prepares ---------------------------------------

def _evening_frame():
    # Start-labelled UTC 23:30 bars only, one bar per session: each bar belongs to the day it ends in (the next date)
    days = pd.date_range("2024-01-02", periods=10, freq="D")
    return _rows(days + pd.Timedelta(hours=23, minutes=30), "1h", "start")


@pytest.mark.parametrize("make,bars", [(_midnight_frame, 2), (_evening_frame, 1)], ids=["two_bars", "one_bar"])
@pytest.mark.parametrize("setup", ["DayOfWeek == 3 & C > 0", "BarDate % 2 == 0 & C > 0"])
def test_daily_calendar_values_name_the_day_a_bar_ends_in(make, bars, setup):
    python, rust = _both(make(), {"timeframe": "1h", "bar_label": "start", "bars_per_session": bars},
                         entry_setup=setup)
    assert python and rust == python


@pytest.mark.parametrize("make,bars", [(_midnight_frame, 2), (_evening_frame, 1)], ids=["two_bars", "one_bar"])
def test_a_daily_data_value_file_names_the_day_a_bar_ends_in(tmp_path, make, bars):
    path = tmp_path / "daily.csv"
    days = pd.date_range("2024-01-02", periods=11, freq="D")
    path.write_text("Date,Symbol,Score\n" + "".join(f"{day.date()},{symbol},{(k * 7 + j) % 3}\n"
                                                    for k, day in enumerate(days) for j, symbol in enumerate("AB")
                                                    for symbol in [symbol * 3]))
    options = {"timeframe": "1h", "bar_label": "start", "bars_per_session": bars,
               "data_definitions": {"Score": {"expression": "#DataValueFile", "bar_size": "1d",
                                              "value_file": str(path)}}}
    python, rust = _both(make(), options, entry_setup="Score > 1")
    assert python and rust == python

