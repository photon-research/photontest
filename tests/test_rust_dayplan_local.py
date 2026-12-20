"""Rust Daily days follow Python's local session Daily plan.

Two splits found on 11-25, refused on aecdccdf6, now equal on both cores:

- a plain Daily, Weekly or Monthly clock (a Daily strategy, or a formula such as Extern(~Daily, C)) on a source whose
  local session days differ from UTC days: the session is the local day, as in Python;
- DailySetup with a short session day, or no declared bar count: the short day publishes at the next session's first
  bar and opens that session's gate, as in Python's Daily plan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_daily_clock_columns import _rows


def _strategy(**fields):
    spec = dict(name="R", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1", qty_type="shares",
                quantity=1, max_positions=5)
    return AdvancedStrategy(**{**spec, **fields})


def _trades(frame, options, core, **fields):
    result = run_backtest(_strategy(**fields), frame, options={**options, "core": core})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return [(t["symbol"], t["entry_date"], t["exit_date"], round(t["entry_price"], 6)) for t in result["trades"]]


def _matches(frame, options, **fields):
    pytest.importorskip("photon_rust_core")
    python = _trades(frame, options, "python", **fields)
    assert python
    assert _trades(frame, options, "rust_only", **fields) == python


def _hourly(hours_by_day, tz=None, timeframe="1h"):
    stamps = [d + pd.Timedelta(hours=h) for d, hours in hours_by_day.items() for h in hours]
    return _rows(pd.DatetimeIndex(stamps, tz=tz), timeframe, "end")


def test_plain_daily_on_los_angeles_session_matches():
    # LA bars ending 15:00-19:00 local end 23:00-03:00 UTC: a UTC day would split each session in two.
    days = pd.bdate_range("2024-01-02", periods=6)
    frame = _hourly({d: range(15, 20) for d in days}, tz="America/Los_Angeles")
    _matches(frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 5},
             entry_setup="C > C[1]", decision_timeframe="1d")


def test_plain_daily_on_los_angeles_morning_still_runs():
    # Sessions that stay inside one UTC day: the same days either way.
    days = pd.bdate_range("2024-01-02", periods=6)
    frame = _hourly({d: range(8, 13) for d in days}, tz="America/Los_Angeles")
    _matches(frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 5},
             entry_setup="C > C[1]", decision_timeframe="1d")


def test_daily_extern_from_hourly_strategy_on_los_angeles_session_matches():
    # round-the-clock LA bars: each local day spans two UTC days
    days = pd.date_range("2024-01-02", periods=5)
    frame = _hourly({d: range(1, 25) for d in days}, tz="America/Los_Angeles")
    _matches(frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 24},
             entry_setup="Extern(~Daily, C) > Extern(~Daily, C[1])")


def test_daily_extern_from_hourly_strategy_on_los_angeles_morning_still_runs():
    days = pd.bdate_range("2024-01-02", periods=6)
    frame = _hourly({d: range(8, 13) for d in days}, tz="America/Los_Angeles")
    _matches(frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 5},
             entry_setup="Extern(~Daily, C) > Extern(~Daily, C[1])")


@pytest.mark.parametrize("cut", ["tail", "head"])
@pytest.mark.parametrize("declared", [7, None])
def test_daily_setup_short_session_matches(cut, declared):
    days = pd.bdate_range("2024-01-02", periods=6)
    hours = {d: list(range(10, 17)) for d in days}
    hours[days[2]] = [10, 11, 12, 13] if cut == "tail" else [13, 14, 15, 16]
    frame = _hourly(hours)
    options = {"timeframe": "1h", "bar_label": "end", **({"bars_per_session": declared} if declared else {})}
    # Python opens the gate on the day after the short day; Rust does too.
    python = _trades(frame, options, "python", daily_setup="C > 0")
    dates = frame.index.get_level_values(0).unique().sort_values()
    traded = {dates[t[1]].date() for t in python if t[0] == "AAA"}
    assert days[3].date() in traded
    _matches(frame, options, daily_setup="C > 0")


@pytest.mark.parametrize("options", [{"calendar": "XNYS"}, {"bars_per_session": 13}])
def test_daily_setup_half_day_matches(options):
    # 2024-07-03 closes at 17:00 UTC (7 of 13 half-hour bars).
    days = [d for d in pd.bdate_range("2024-07-01", "2024-07-10") if d != pd.Timestamp("2024-07-04")]
    stamps = []
    for d in days:
        end, t = d + pd.Timedelta(hours=17 if d == pd.Timestamp("2024-07-03") else 20), d + pd.Timedelta(hours=14)
        while t <= end:
            stamps.append(t)
            t += pd.Timedelta(minutes=30)
    frame = _rows(pd.DatetimeIndex(stamps, tz="UTC"), "30m", "end")
    _matches(frame, {"timeframe": "30m", "bar_label": "end", **options}, daily_setup="C > 0")


def test_daily_setup_full_declared_sessions_still_run():
    # Every session has its declared 7 bars; one symbol missing bars on a day does not shorten the grid day.
    days = pd.bdate_range("2024-01-02", periods=6)
    frame = _hourly({d: range(10, 17) for d in days})
    frame = frame.drop([(days[2] + pd.Timedelta(hours=h), "AAA") for h in (14, 15, 16)])
    _matches(frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 7}, daily_setup="C > 0")


H1 = {"timeframe": "1h", "bar_label": "end"}
DAILY = dict(entry_setup="C > C[1]", decision_timeframe="1d")
EXTERN = dict(entry_setup="Extern(~Daily, C) > Extern(~Daily, C[1])")


@pytest.mark.parametrize("start", ["2024-03-05", "2024-10-29"])
@pytest.mark.parametrize("fields", [DAILY, EXTERN, dict(daily_setup="C > O")], ids=["daily", "extern", "setup"])
def test_los_angeles_sessions_across_a_clock_change_match(start, fields):
    days = pd.bdate_range(start, periods=8)
    _matches(_hourly({d: range(15, 20) for d in days}, tz="America/Los_Angeles"), {**H1, "bars_per_session": 5},
             **fields)


@pytest.mark.parametrize("start", ["2024-03-07", "2024-10-31"])
@pytest.mark.parametrize("fields", [DAILY, EXTERN], ids=["daily", "extern"])
@pytest.mark.parametrize("declared", [24, None])
def test_new_york_round_the_clock_across_a_clock_change_matches(start, fields, declared):
    stamps = pd.date_range(pd.Timestamp(start, tz="America/New_York") + pd.Timedelta(hours=1), periods=6 * 24, freq="1h")
    _matches(_rows(stamps, "1h", "end"), {**H1, **({"bars_per_session": declared} if declared else {})}, **fields)


@pytest.mark.parametrize("fields", [DAILY, dict(daily_setup="C > O")], ids=["daily", "setup"])
def test_new_york_equity_sessions_match(fields):
    # 09:30-16:00 local: the local dates are the UTC dates, the run still reads Python's local Daily plan
    days = pd.bdate_range("2024-03-04", periods=10)
    stamps = [d + pd.Timedelta(minutes=600 + 30 * k) for d in days for k in range(13)]
    _matches(_rows(pd.DatetimeIndex(stamps, tz="America/New_York"), "30m", "end"),
             {"timeframe": "30m", "bar_label": "end", "bars_per_session": 13}, **fields)


def test_weekly_strategy_on_los_angeles_sessions_matches():
    days = pd.bdate_range("2024-01-01", periods=25)
    _matches(_hourly({d: range(15, 20) for d in days}, tz="America/Los_Angeles"), {**H1, "bars_per_session": 5},
             entry_setup="C > C[1]", decision_timeframe="1w")


def test_daily_data_item_on_los_angeles_sessions_matches():
    days = pd.bdate_range("2024-01-01", periods=25)
    _matches(_hourly({d: range(15, 20) for d in days}, tz="America/Los_Angeles"),
             {**H1, "bars_per_session": 5, "data_definitions": {"dc": {"expression": "C > C[1]", "bar_size": "1d"}}},
             entry_setup="dc")


@pytest.mark.parametrize("fields", [DAILY, EXTERN, dict(daily_setup="C > O")], ids=["daily", "extern", "setup"])
def test_tokyo_sessions_ending_at_local_midnight_match(fields):
    # 10:00-24:00 local is 01:00-15:00 UTC: the dates agree, but only the local day ends at the session's last bar
    days = pd.bdate_range("2024-01-02", periods=8)
    _matches(_hourly({d: range(11, 25) for d in days}, tz="Asia/Tokyo"), H1, **fields)


@pytest.mark.parametrize("tz, hours, first", [(None, range(10, 17), [14, 15, 16]),
                                              ("America/Los_Angeles", range(15, 20), [18, 19])])
@pytest.mark.parametrize("fields", [DAILY, EXTERN, dict(daily_setup="C > O")], ids=["daily", "extern", "setup"])
def test_short_first_day_matches(tz, hours, first, fields):
    days = pd.bdate_range("2024-01-02", periods=6)
    by_day = {d: list(hours) for d in days}
    by_day[days[0]] = first
    _matches(_hourly(by_day, tz=tz), {**H1, "bars_per_session": len(hours)}, **fields)


@pytest.mark.parametrize("fields", [DAILY, EXTERN, dict(daily_setup="C > O")], ids=["daily", "extern", "setup"])
@pytest.mark.parametrize("boundary", [None, "17:00"])
def test_utc_round_the_clock_matches(fields, boundary):
    days = pd.date_range("2024-01-02", periods=6)
    _matches(_hourly({d: range(1, 25) for d in days}),
             {**H1, "bars_per_session": 24, **({"session_boundary_time": boundary} if boundary else {})}, **fields)


@pytest.mark.parametrize("tz, hours", [("America/Los_Angeles", range(15, 20)), (None, range(10, 17))])
def test_day_order_beside_a_daily_strategy_expires_with_the_local_session(tz, hours):
    # the hourly Day limit order is scheduled (a Daily strategy beside it): it lives until its session ends
    days = pd.bdate_range("2024-01-02", periods=10)
    frame = _hourly({d: hours for d in days}, tz=tz)
    options = {**H1, "bars_per_session": len(hours)}

    def run(core):
        rows = run_backtest([_strategy(name="H", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                                       entry_limit="L * 0.999", entry_order_tif="day"),
                             _strategy(name="D", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                                       decision_timeframe="1d")], frame, options={**options, "core": core})
        assert core == "python" or all(row["core_path"] == "rust" for row in rows)
        return sorted((row["strategy_name"], t["symbol"], t["entry_date"], t["exit_date"], round(t["entry_price"], 6))
                      for row in rows if row.get("strategy_name") != "PORTFOLIO" for t in row["trades"])

    pytest.importorskip("photon_rust_core")
    python = run("python")
    assert "H" in {t[0] for t in python}
    assert run("rust_only") == python


# --- Codex review of the branch (11-25): each case split or lost support before its fix ---------------------------

def _flat(stamps, symbols=("AAA", "BBB"), label="start"):
    index = pd.MultiIndex.from_product([pd.DatetimeIndex(stamps), list(symbols)], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 500.0}, index=index)
    frame.attrs.update(timeframe="1h", bar_label=label)
    return frame


def _book(build, frame, options):
    pytest.importorskip("photon_rust_core")
    out = {}
    for core in ("python", "rust_only"):
        rows = run_backtest(build(), frame, options={**options, "core": core})
        rows = rows if isinstance(rows, list) else [rows]
        assert core == "python" or all(row["core_path"] == "rust" for row in rows)
        out[core] = sorted((row["strategy_name"], t["symbol"], t["entry_date"], round(t["entry_price"], 6))
                           for row in rows if row.get("strategy_name") != "PORTFOLIO" for t in row["trades"])
    return out["python"], out["rust_only"]


def test_literal_daily_setup_on_boundary_sessions_waits_for_the_first_session():
    # The hourly clock is native under the 17:00 boundary; DailySetup "1" is a constant, yet the gate still opens
    # only after the first boundary session completes. Only 23:00 on day 1 closes above 150: no entry on either core.
    frame = _flat(pd.date_range("2024-01-02 17:00", periods=24 * 4, freq="h"), symbols=("AAA",))
    frame.loc[(pd.Timestamp("2024-01-02 23:00"), "AAA"), ["C", "H"]] = [151.0, 152.0]
    python, rust = _book(lambda: [_strategy(decision_timeframe="1h", daily_setup="1", entry_setup="C > 150",
                                            entry_time="next_open")], frame,
                         {"timeframe": "1h", "bar_label": "start", "session_boundary_time": "17:00",
                          "bars_per_session": 24})
    assert rust == python == []
    frame.loc[(pd.Timestamp("2024-01-03 23:00"), "AAA"), ["C", "H"]] = [151.0, 152.0]
    python, rust = _book(lambda: [_strategy(decision_timeframe="1h", daily_setup="1", entry_setup="C > 150",
                                            entry_time="next_open")], frame,
                         {"timeframe": "1h", "bar_label": "start", "session_boundary_time": "17:00",
                          "bars_per_session": 24})
    assert python and rust == python


def test_group_max_entries_resets_with_the_local_session():
    # LA 14:00-18:00 is 22:00-02:00 UTC. On day 2 BBB has only 16:00-18:00, so its next-open order fills at 16:00,
    # UTC midnight: the group's one entry for the local day is already used by AAA at 14:00.
    days = pd.date_range("2024-01-02", periods=4)
    frame = _flat(pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(14, 19)],
                                   tz="America/Los_Angeles"))
    frame = frame.drop([(pd.Timestamp(days[1] + pd.Timedelta(hours=h), tz="America/Los_Angeles"), "BBB")
                        for h in (14, 15)])
    python, rust = _book(lambda: [_strategy(name="S", decision_timeframe="1d", entry_setup="BarDate == 20240102",
                                            entry_time="next_open", exit_rule="BarsHeld >= 2")], frame,
                         {"timeframe": "1h", "bar_label": "start", "bars_per_session": 5, "selector_mode": "realtest",
                          "stats_groups": {"G": {"strategies": ["S"], "max_entries": 1}}})
    assert [t[1] for t in python] == ["AAA"]
    assert rust == python


@pytest.mark.parametrize("timeframe", ["1H", "1h"])
def test_scheduled_day_order_rests_its_session_with_an_uppercase_timeframe(timeframe):
    days = pd.date_range("2024-01-02", periods=4)
    frame = _flat([d + pd.Timedelta(hours=h) for d in days for h in (10, 11, 12)], label="end")
    frame.loc[(pd.Timestamp("2024-01-02 11:00"), slice(None)), "L"] = 99.0
    frame.loc[(pd.Timestamp("2024-01-02 12:00"), slice(None)), "L"] = 94.0
    python, rust = _book(lambda: [_strategy(name="D", decision_timeframe="1d", entry_setup="False"),
                                  _strategy(name="H", entry_setup="BarNum == 1", entry_time="intraday",
                                            entry_limit="95", entry_order_tif="day")], frame,
                         {"timeframe": timeframe, "bar_label": "end", "bars_per_session": 3})
    assert [(t[0], t[2]) for t in python] == [("H", 2), ("H", 2)]
    assert rust == python


@pytest.mark.parametrize("tags", ["#DataValueFile", "#DataValueFile #DVFFill"])
def test_daily_value_file_on_new_york_morning_sessions_matches(tmp_path, tags):
    # 08:00-12:00 New York: the Daily clock is Python's own plan; the file aligns one value per local session
    days = pd.bdate_range("2024-01-02", periods=6)
    frame = _flat(pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(8, 13)],
                                   tz="America/New_York"), label="end")
    path = tmp_path / "score.csv"
    path.write_text("Date,Symbol,Score\n" + "".join(f"{d.date()},{s},{v}\n" for d, s, v in
                    [(days[1], "AAA", 2), (days[2], "BBB", 3), (days[3], "AAA", 0), (days[4], "AAA", 5)]))
    python, rust = _book(lambda: [_strategy(decision_timeframe="1d", entry_setup="Score > 1")], frame,
                         {"timeframe": "1h", "bar_label": "end", "bars_per_session": 5,
                          "data_definitions": {"Score": {"expression": tags, "bar_size": "1d", "value_file": str(path)}}})
    assert python and rust == python


# --- Codex fix check (11-25) -------------------------------------------------------------------------------------

def test_daily_value_file_on_tokyo_sessions_uses_the_local_session_date(tmp_path):
    # 02:00-06:00 Tokyo end-labelled: each session starts on the previous UTC date; the record of 01-02 is that
    # session's, decided there and entered on 01-03
    days = pd.date_range("2024-01-02", periods=4)
    frame = _flat(pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(2, 7)], tz="Asia/Tokyo"),
                  label="end")
    path = tmp_path / "score.csv"
    path.write_text("Date,Symbol,Score\n2024-01-02,AAA,2\n")
    python, rust = _book(lambda: [_strategy(decision_timeframe="1d", entry_setup="Score > 1", entry_time="next_open")],
                         frame, {"timeframe": "1h", "bar_label": "end", "bars_per_session": 5,
                                 "data_definitions": {"Score": {"expression": "#DataValueFile", "bar_size": "1d",
                                                                "value_file": str(path)}}})
    assert [t[:2] for t in python] == [("R", "AAA")] and python[0][2] == 5
    assert rust == python


@pytest.mark.parametrize("tags", ["#DataValueFile #DVFFill", "#DataValueFile"])
def test_daily_value_file_skips_an_incomplete_calendar_session(tmp_path, tags):
    # XNYS 30-minute bars; 01-03 misses its 16:00 bar for every symbol, so that session is incomplete and its record
    # neither decides nor fills forward
    days = pd.bdate_range("2024-01-02", "2024-01-10")
    stamps = [t for d in days for t in pd.date_range(d + pd.Timedelta(hours=10), d + pd.Timedelta(hours=16),
                                                     freq="30min") if t != pd.Timestamp("2024-01-03 16:00")]
    frame = _flat(pd.DatetimeIndex(stamps, tz="America/New_York"), label="end")
    frame.attrs["timeframe"] = "30m"
    path = tmp_path / "score.csv"
    path.write_text("Date,Symbol,Score\n2024-01-03,AAA,2\n2024-01-08,BBB,3\n")
    python, rust = _book(lambda: [_strategy(decision_timeframe="1d", entry_setup="Score > 1", entry_time="next_open")],
                         frame, {"timeframe": "30m", "bar_label": "end", "calendar": "XNYS",
                                 "data_definitions": {"Score": {"expression": tags, "bar_size": "1d",
                                                                "value_file": str(path)}}})
    assert python and {t[1] for t in python} == {"BBB"}
    assert rust == python


@pytest.mark.parametrize("boundary", ["17:00", None])
def test_scheduled_day_order_on_a_native_hourly_clock_rests_its_session(boundary):
    # the 17:00 boundary gives the hourly sleeve a native clock: its Day limit still lives until the session ends
    days = pd.date_range("2024-01-02", periods=4)
    frame = _flat([d + pd.Timedelta(hours=h) for d in days for h in (10, 11, 12)], label="end")
    frame.loc[(pd.Timestamp("2024-01-02 11:00"), slice(None)), "L"] = 99.0
    frame.loc[(pd.Timestamp("2024-01-02 12:00"), slice(None)), "L"] = 94.0
    python, rust = _book(lambda: [_strategy(name="D", decision_timeframe="1d", entry_setup="False"),
                                  _strategy(name="H", entry_setup="BarNum == 1", entry_time="intraday",
                                            entry_limit="95", entry_order_tif="day")], frame,
                         {"timeframe": "1H", "bar_label": "end", "bars_per_session": 3,
                          **({"session_boundary_time": boundary} if boundary else {})})
    assert [(t[0], t[2]) for t in python] == [("H", 2), ("H", 2)]
    assert rust == python


# --- Row 57 (a, b): statistics dates and a declared timezone on local calendar dates ------------------------------
# [PY] dates its RealTest statistics, EntryDate/RTBarDate and T.DateIn/T.DateOut by the bar's local calendar date
# (driver.py rt_calendar_dates: the labels normalized in the source's zone); the core buckets UTC days unless spec.py
# sends the local dates. Hourly bars from UTC midnight converted to New York (or Tokyo): each local day starts at
# 05:00 (or 15:00) UTC, so a UTC day and a local day split the bars differently.

ROW57 = {"timeframe": "1h", "selector_mode": "realtest", "allocator_mode": "realtest", "rt_selection_mode": "turns",
         "shared_cash": True, "use_combined_equity": True, "realtest_cost_semantics": True, "fee_model": "commission",
         "liquidate_on_end": True, "allow_negative_free_cash": True, "qty_round_step": 0.0,
         "rt_source_lifecycle": True, "time_index_guard": "off"}


def _seeded(bars=120, symbols=("S0", "S1"), seed=6):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=bars, freq="h")
    parts = []
    for symbol in symbols:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, bars)))
        o = c * np.exp(rng.normal(0, 0.003, bars))
        parts.append(pd.DataFrame({"date": idx, "symbol": symbol, "O": o, "H": np.maximum(o, c) * 1.002,
                                   "L": np.minimum(o, c) * 0.998, "C": c, "V": 500.0}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _zone(frame, tz, convert=True):
    """convert: the same instants shown in ``tz`` (local dates move); else the wall times localized to ``tz``."""
    out = frame.copy()
    dates = out.index.get_level_values("date")
    dates = dates.tz_localize("UTC").tz_convert(tz) if convert else dates.tz_localize(tz)
    out.index = pd.MultiIndex.from_arrays([dates, out.index.get_level_values("symbol")], names=["date", "symbol"])
    out.attrs = dict(frame.attrs)
    return out


def _local(**fields):
    spec = dict(name="Local", side="long", entry_setup="BarNum % 2 == 1", entry_time="this_close",
                exit_rule="BarsHeld >= 1", exit_time="this_close", qty_type="shares", quantity=1)
    return AdvancedStrategy(**{**spec, **fields})


def _exact(strategy, frame, options):
    """The Python loop and Rust (rust_only: no fallback) bar-exact; returns the loop's result."""
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results

    reference = run_backtest(strategy, frame, 10_000., {**ROW57, **options, "core": "python", "bar_core": "off"})
    candidate = run_backtest(strategy, frame, 10_000., {**ROW57, **options, "core": "rust_only"})
    assert candidate["core_path"] == "rust"
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return reference


@pytest.mark.parametrize("tz", ["America/New_York", "Asia/Tokyo"])
@pytest.mark.parametrize("quantity", ["1 + RTWinAmt / 100", "1 + 100 * RTNetPct[1]", "1 + RTNumber"],
                         ids=["winamt", "netpct", "number"])
def test_statistics_on_local_calendar_dates_match(tz, quantity):
    reference = _exact(_local(quantity_expr=quantity), _zone(_seeded(), tz), {})
    assert len(reference["trades"]) >= 50


def test_position_dates_on_local_calendar_dates_match():
    # RTBarDate > EntryDate exits at the first bar of the next local date: 00:00 New York is row 5 (05:00 UTC)
    reference = _exact(_local(exit_rule="RTBarDate > EntryDate", entry_time="next_open", exit_time="next_open"),
                       _zone(_seeded(), "America/New_York"), {})
    first = min((t for t in reference["trades"] if t["symbol"] == "S0"), key=lambda t: t["entry_date"])
    assert (first["entry_date"], first["exit_date"]) == (1, 6)


@pytest.mark.parametrize("tz", ["America/New_York", "Europe/London"])
@pytest.mark.parametrize("fields", [dict(quantity_expr="1 + RTNumber"),
                                    dict(entry_setup="C > C[1]", decision_timeframe="1d", entry_time="next_open",
                                         exit_time="next_open", quantity_expr="1 + RTWinAmt / 100")],
                         ids=["statistics", "daily"])
def test_declared_timezone_on_a_naive_index_matches(tz, fields):
    # [PY] reads a naive index's times as wall times in the declared zone (the same run as the localized index)
    naive = _seeded()
    reference = _exact(_local(**fields), naive, {"timezone": tz})
    localized = run_backtest(_local(**fields), _zone(naive, tz, convert=False), 10_000.,
                             {**ROW57, "core": "python", "bar_core": "off"})
    def key(result):
        return [(t["symbol"], t["entry_date"], t["exit_date"], round(t["shares"], 9), round(t["entry_price"], 9))
                for t in result["trades"]]
    assert key(reference) and key(reference) == key(localized)


def test_declared_timezone_other_than_an_aware_index_stays_refused():
    # [PY] dates its statistics in the index's zone and its sessions in the declared one: not proven, Rust refuses
    from photontest.engine.rust.dispatch import RustFallbackRefused

    pytest.importorskip("photon_rust_core")
    with pytest.raises(RustFallbackRefused, match="explicit timezone must match"):
        run_backtest(_local(quantity_expr="1 + RTNumber"), _zone(_seeded(), "UTC"), 10_000.,
                     {**ROW57, "timezone": "America/New_York", "core": "rust_only"})
