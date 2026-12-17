"""TradingDayOfMonth / TradingDaysLeftInMonth and #pctrank / #rtpctrank (#PercentRank) on the Rust core.

The month counters are calendar facts built in Python (bar_context, source_clock) and shipped to the core as
columns; TradingDaysLeftInMonth follows the schedule EndOfMonth uses, so EndOfMonth == (TradingDaysLeftInMonth == 0)
wherever EndOfMonth is known. The percent ranks run on both panel paths (base clock and named clocks), strictly
against Python.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.bar_context import build_bar_context_vectors, resolve_calendar_trading_windows
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.evalcheck import check_expressions
from photontest.engine.source_clock import build_scheduled_bar_context
from tests.rust_core_reference import daily_last_row_bars_held, python_close_rule_plus_one
from tests.test_rust_core_evalcheck import panel

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

OPTIONS = dict(allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options, python=None):
    reference = run_backtest(python() if python else build(), frame, 100_000., {**options, "core": "python"})
    candidate = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
    assert all(row.get("core_path", "python") == "python" for row in _rows(reference))
    assert all(row["core_path"] == "rust" for row in _rows(candidate)), _rows(candidate)[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)
    report = compare_results(reference, candidate, kind="case", expected=case1, exact=True)
    assert report.passed, report.text()
    return _rows(reference)


def _trades(rows):
    return [t for row in rows if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]


def _frame(stamps, symbols=("AAA", "BBB"), timeframe="1d", bar_label=None):
    rng = np.random.default_rng(11)
    index = pd.MultiIndex.from_product([pd.DatetimeIndex(stamps), list(symbols)], names=["date", "symbol"])
    close = 100. + np.cumsum(rng.normal(0, .4, len(index)))
    frame = pd.DataFrame({"O": close + rng.normal(0, .2, len(index)), "C": close, "V": 1e5}, index=index)
    frame["H"] = frame[["O", "C"]].max(axis=1) + .2
    frame["L"] = frame[["O", "C"]].min(axis=1) - .2
    frame.attrs.update(timeframe=timeframe)
    if bar_label:
        frame.attrs.update(bar_label=bar_label)
    return frame


def _by_day(vectors, dates):
    return {str(d.date()): (int(vectors["TradingDayOfMonth"][i]), float(vectors["TradingDaysLeftInMonth"][i]),
                            float(vectors["EndOfMonth"][i])) for i, d in enumerate(pd.DatetimeIndex(dates))}


# ---------------------------------------------------------------- hand-checked month counters

def test_business_day_month_counts_the_weekday_schedule():
    # February 2024 has 21 weekdays; the missing 2/19 bar (a US holiday) is still a scheduled weekday.
    dates = pd.bdate_range("2024-01-30", "2024-03-04")
    dates = dates[dates != pd.Timestamp("2024-02-19")]
    days = _by_day(build_bar_context_vectors(dates), dates)
    assert days["2024-01-31"] == (2, 0., 1.)
    assert days["2024-02-01"] == (1, 20., 0.)
    assert days["2024-02-16"] == (12, 9., 0.)   # 19-23 and 26-29
    assert days["2024-02-28"] == (19, 1., 0.)   # TradingDayOfMonth counts observed sessions: 2/19 is absent
    assert days["2024-02-29"] == (20, 0., 1.)
    assert days["2024-03-01"] == (1, 20., 0.)


def test_declared_calendar_counts_its_sessions_and_holidays():
    # XNYS May 2024: Memorial Day 5/27 is not a session.
    dates = pd.bdate_range("2024-05-20", "2024-06-04")
    dates = dates[dates != pd.Timestamp("2024-05-27")]
    days = _by_day(build_bar_context_vectors(dates, calendar="XNYS"), dates)
    # TradingDayOfMonth counts the sessions observed since the data starts (5/20).
    assert days["2024-05-23"] == (4, 5., 0.)    # 24, 28, 29, 30, 31
    assert days["2024-05-24"] == (5, 4., 0.)
    assert days["2024-05-31"] == (9, 0., 1.)
    assert days["2024-06-03"] == (1, 18., 0.)    # Juneteenth (6/19) is not a session
    plain = _by_day(build_bar_context_vectors(dates), dates)
    assert plain["2024-05-23"][1] == 6.          # the weekday schedule counts 5/27


@pytest.mark.parametrize("calendar", [None, "XNYS"])
@pytest.mark.parametrize("market", ["equity", "crypto"])
def test_end_of_month_is_zero_days_left(calendar, market):
    dates = pd.date_range("2023-11-20", "2024-04-10", freq="D")
    if market == "equity":
        dates = dates[dates.day_of_week < 5]
    v = build_bar_context_vectors(dates, calendar=calendar, market=market)
    left = np.asarray(v["TradingDaysLeftInMonth"])
    assert np.isfinite(left).all()
    np.testing.assert_array_equal(np.asarray(v["EndOfMonth"]) == 1, left == 0)
    if market == "crypto" and calendar is None:
        assert left[list(dates).index(pd.Timestamp("2024-02-10"))] == 19.


def test_intraday_bars_share_their_session_value():
    days = [d for d in pd.bdate_range("2024-05-28", "2024-06-04")]
    stamps = pd.DatetimeIndex([d + pd.Timedelta(hours=9.5 + k) for d in days for k in range(7)])
    v = build_bar_context_vectors(stamps, timeframe="1h", calendar="XNYS", bar_label="start")
    left = np.asarray(v["TradingDaysLeftInMonth"])
    daily = build_bar_context_vectors(pd.DatetimeIndex(days), calendar="XNYS")
    np.testing.assert_array_equal(left, np.repeat(daily["TradingDaysLeftInMonth"], 7))
    np.testing.assert_array_equal(np.asarray(v["TradingDayOfMonth"]), np.repeat(daily["TradingDayOfMonth"], 7))
    eom = np.asarray(v["EndOfMonth"]) == 1
    assert eom.sum() == 1 and left[eom] == 0 and stamps[eom][0] == pd.Timestamp("2024-05-31 15:30")


def test_scheduled_clock_context_counts_the_schedule():
    windows = resolve_calendar_trading_windows("XNYS", "2024-05-28", "2024-06-03")
    ends = pd.DatetimeIndex(windows["end"])
    v = build_scheduled_bar_context(ends, trading_windows=windows, calendar_timezone="America/New_York")
    left = np.asarray(v["TradingDaysLeftInMonth"], dtype=np.float64)
    # 5/28 .. 5/31 then 6/3: the schedule ends in June, so June's count is unknown (NaN) and EndOfMonth stays 0.
    np.testing.assert_array_equal(left[:4], [3., 2., 1., 0.])
    assert np.isnan(left[4])
    np.testing.assert_array_equal(np.asarray(v["EndOfMonth"]), [0., 0., 0., 1., 0.])
    np.testing.assert_array_equal(np.asarray(v["TradingDayOfMonth"]), [1, 2, 3, 4, 1])  # from the schedule's start


# ---------------------------------------------------------------- both cores

@pytest.mark.parametrize("calendar", [None, "XNYS"])
def test_month_counter_values_reach_the_order(calendar):
    # Each day's order size carries both counters, so the strict compare checks every value the core read.
    dates = pd.bdate_range("2024-01-25", "2024-03-08")
    dates = dates[dates != pd.Timestamp("2024-02-19")]
    frame = _frame(dates, symbols=("AAA",))
    build = lambda: [AdvancedStrategy(name="Q", side="long", entry_setup="True", exit_rule="BarsHeld >= 1",
                                      qty_type="shares", max_positions=1,
                                      quantity_expr="1 + TradingDaysLeftInMonth + 30 * TradingDayOfMonth")]
    rows = _strict(build, frame, {**OPTIONS, **({"calendar": calendar} if calendar else {})})
    v = build_bar_context_vectors(dates, calendar=calendar)
    expected = 1 + np.asarray(v["TradingDaysLeftInMonth"]) + 30 * np.asarray(v["TradingDayOfMonth"])
    shares = {int(t["entry_date"]) - 1: t["shares"] for t in _trades(rows)}
    assert shares and all(value == expected[row] for row, value in shares.items())
    assert shares[list(dates).index(pd.Timestamp("2024-02-16"))] == 1 + (8 if calendar else 9) + 360


@pytest.mark.parametrize("calendar", [None, "XNYS"])
def test_month_counters_on_daily_bars(calendar):
    dates = pd.bdate_range("2024-01-02", "2024-06-28")
    dates = dates[~dates.isin(pd.to_datetime(["2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27"]))]
    frame = _frame(dates)
    build = lambda: [AdvancedStrategy(name="M", side="long",
                                      entry_setup="TradingDaysLeftInMonth == 3 and C / C[TradingDayOfMonth] - 1 > -1",
                                      exit_rule="TradingDaysLeftInMonth == 0 or BarsHeld >= 9",
                                      qty_type="percent", quantity=.4, max_positions=2,
                                      setup_score="TradingDayOfMonth + C / C[TradingDayOfMonth]")]
    rows = _strict(build, frame, {**OPTIONS, **({"calendar": calendar} if calendar else {})})
    assert len(_trades(rows)) >= 8


@pytest.mark.parametrize("label", ["start", "end"])
def test_month_counters_on_declared_hourly_bars(label):
    days = [d for d in pd.bdate_range("2024-05-20", "2024-06-07") if str(d.date()) != "2024-05-27"]
    stamps = [d + pd.Timedelta(hours=9.5 + k + (1 if label == "end" else 0)) for d in days for k in range(7)]
    stamps = pd.DatetimeIndex([min(s, s.normalize() + pd.Timedelta(hours=16)) for s in stamps])
    frame = _frame(stamps, timeframe="1h", bar_label=label)
    build = lambda: [AdvancedStrategy(name="H", side="long",
                                      entry_setup="TradingDaysLeftInMonth == 2 and SessionBarNum == 2",
                                      exit_rule="TradingDaysLeftInMonth == 0 and EndOfDay == 1",
                                      exit_time="this_close", qty_type="percent", quantity=.4, max_positions=2)]
    options = {**OPTIONS, "timeframe": "1h", "calendar": "XNYS", "bar_label": label, "time_index_guard": "off"}
    rows = _strict(build, frame, options)
    exits = {str(pd.Timestamp(rows[0]["bar_dates"][int(t["exit_date"])]).date()) for t in _trades(rows)}
    assert exits == {"2024-05-31"}


def test_month_counters_on_a_declared_daily_clock():
    days = pd.bdate_range("2024-05-20", "2024-06-07")
    days = days[days != pd.Timestamp("2024-05-27")]
    stamps = pd.DatetimeIndex([d + pd.Timedelta(hours=9.5 + k) for d in days for k in range(7)])
    frame = _frame(stamps, symbols=("A", "B"), timeframe="1h", bar_label="start")
    frame.index = frame.index.set_levels(frame.index.levels[0].tz_localize("America/New_York"), level=0)
    build = lambda: [AdvancedStrategy(name="X", side="long", decision_timeframe="1d",
                                      entry_setup="TradingDaysLeftInMonth == 3 or TradingDayOfMonth == 2",
                                      exit_rule="BarsHeld >= 1", qty_type="shares", quantity=10, max_positions=2)]
    options = {**OPTIONS, "timeframe": "1h", "calendar": "XNYS", "bar_label": "start", "time_index_guard": "off",
               "working_orders_mode": "creation_time", "rt_source_lifecycle": True, "qty_round_step": 1.0}
    rows = _strict(build, frame, options)
    entries = sorted({str(pd.Timestamp(t["entry_timestamp"]).date()) for t in _trades(rows)})
    assert entries == ["2024-05-29", "2024-06-05"]   # decided 5/28 (3 left: 29, 30, 31) and 6/4 (day 2 of June)


def test_days_left_without_declared_boundaries_is_refused_on_both_cores():
    from tests.test_rust_core_bar_time import _frame as hourly
    options = dict(timeframe="1h", bar_label="start", bar_core="off", time_index_guard="off")
    for core_name in ("python", "rust"):
        strategy = AdvancedStrategy(name="T", side="long", entry_setup="TradingDaysLeftInMonth == 1 and Hour >= 0",
                                    exit_rule="False")
        with pytest.raises(ValueError, match="requires declared calendar boundaries"):
            run_backtest([strategy], hourly("start", "1h", None), 10_000.0, {**options, "core": core_name})


# ---------------------------------------------------------------- #pctrank / #rtpctrank

PCT_TEXTS = ["#rtpctrank(C)", "#pctrank(C)", "#rtpctrank(1)", "#pctrank(1)",
             "#rtpctrank(If(C > 40, 1, 2))", "#pctrank(If(C > 40, 1, 2))",
             "#rtpctrank(If(C > 33, C, NaN))", "#pctrank(If(C > 33, V, NaN))", "MA(#rtpctrank(C), 3)",
             "#pctrank(C) + #rank(C)"]


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
@pytest.mark.parametrize("mode", ["default", "realtest"])
def test_percent_ranks_static_parity(timeframe, mode):
    # LATE starts nine bars late: those rows have a single member (100 on both formulas).
    frame = panel(timeframe, rows=120)
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    reports = check_expressions(PCT_TEXTS, frame, options={"data_validation_mode": "off", "time_index_guard": "off",
                                                            "rt_rank_mode": mode},
                                base_timeframe=timeframe, exact=True)
    assert all(r.passed for r in reports.values()), {k: v for k, v in reports.items() if not v.passed}


def _three_symbol_daily():
    dates = pd.bdate_range("2024-03-01", periods=40)
    rows = []
    for k, date in enumerate(dates):
        base = 100. + k
        # BBB ties AAA every third day; CCC is missing on some days (a single or two-member row).
        for symbol, close in (("AAA", base), ("BBB", base if k % 3 == 0 else base + (-1) ** k * 2),
                              ("CCC", np.nan if k % 5 == 0 else base - 1.5 * (-1) ** k)):
            rows.append({"date": date, "symbol": symbol, "O": close, "H": close + 1, "L": close - 1, "C": close,
                         "V": 1e5})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d")
    return frame


@pytest.mark.parametrize("func", ["rtpctrank", "pctrank"])
def test_percent_ranks_on_the_base_clock(func):
    build = lambda: [AdvancedStrategy(name="P", side="long", entry_setup=f"#{func}(C) >= 50", exit_rule="BarsHeld >= 2",
                                      qty_type="shares", quantity_expr=f"1 + #{func}(C)", max_positions=3,
                                      setup_score=f"#{func}(If(C > 101, C, NaN))")]
    rows = _strict(build, _three_symbol_daily(), OPTIONS)
    assert len({t["shares"] for t in _trades(rows)}) >= 2


@pytest.mark.parametrize("func,expected", [("rtpctrank", {"A": 51., "B": 101., "C": 1.}),
                                           ("pctrank", {"A": 51., "B": 101., "C": 51.})])
def test_percent_ranks_on_a_named_clock(func, expected):
    ends = pd.DatetimeIndex([f"2025-01-{day:02d} {hour:02d}:{minute:02d}Z"
                             for day in (6, 7, 8, 9) for hour, minute in
                             ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))])
    # C ties A on every bar: #pctrank averages the tie, #rtpctrank breaks it by symbol name.
    values = [v for day in (1, 2, 3, 4) for i in range(1, 7) for v in (100 * day + i, 200 * day + i, 100 * day + i)]
    frame = pd.DataFrame({key: values for key in "OHLCV"}, dtype=float,
                         index=pd.MultiIndex.from_product([ends, ["A", "B", "C"]], names=["date", "symbol"]))
    frame.attrs.update(timeframe="30m", bar_label="end")
    strategy = AdvancedStrategy(name="mixed", side="long", decision_timeframe="1d", session="mixed",
                                entry_setup="True", exit_rule="BarsHeld >= 1", entry_time="this_close",
                                exit_time="this_close", qty_type="shares", quantity_expr=f"1 + #{func}(C)",
                                max_positions=3)
    options = {"timeframe": "30m", "sessions": {"mixed": "08:00 - 11:00"}, "liquidate_on_end": True,
               "allocator_mode": "realtest", "selector_mode": "realtest"}
    rows = _strict(lambda: [strategy], frame, options, python=lambda: python_close_rule_plus_one([strategy]))
    shares = {t["symbol"]: t["shares"] for t in _trades(rows)}
    assert shares == expected


@pytest.mark.parametrize("name", ["TradingDaysLeftInMonth", "TradingDayOfMonth"])
def test_a_data_column_of_a_month_counter_name_keeps_its_values(name):
    # A script may already carry its own column under one of these names (they used to need one): the column keeps
    # its meaning on both cores, as for any computed value Python never replaces a data column with.
    dates = pd.bdate_range("2024-01-25", "2024-03-08")
    frame = _frame(dates, symbols=("AAA",))
    frame[name] = 50.0
    build = lambda: [AdvancedStrategy(name="Q", side="long", entry_setup="True", exit_rule="BarsHeld >= 1",
                                      qty_type="shares", max_positions=1, quantity_expr=f"1 + {name}")]
    rows = _strict(build, frame, OPTIONS)
    assert {t["shares"] for t in _trades(rows)} == {51.0}


@pytest.mark.parametrize("last_day", [9, 34])
def test_named_session_days_left_do_not_depend_on_later_bars(last_day):
    # The named Session's schedule reaches the next month whatever the data's length: Jan 6 has 25 days left
    # (an every-day Session), whether the bars end on Jan 9 or on Feb 3.
    days = [day for day in range(6, last_day + 1) if (pd.Timestamp(2025, 1, 1) + pd.Timedelta(days=day - 1)).day_of_week < 5]
    ends = pd.DatetimeIndex([pd.Timestamp(2025, 1, 1) + pd.Timedelta(days=day - 1, hours=hour, minutes=minute)
                             for day in days for hour, minute in ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))])
    ends = ends.tz_localize("UTC")
    frame = _frame(ends, symbols=("A", "B"), timeframe="30m", bar_label="end")
    strategy = AdvancedStrategy(name="s", side="long", session="s", entry_setup="BarDate == 20250106",
                                exit_rule="BarsHeld >= 1", qty_type="shares",
                                quantity_expr="1 + TradingDaysLeftInMonth", max_positions=2)
    options = {"timeframe": "30m", "sessions": {"s": "08:00 - 11:00"}, "liquidate_on_end": True,
               "allocator_mode": "realtest", "selector_mode": "realtest"}
    rows = _strict(lambda: [strategy], frame, options)
    assert {t["shares"] for t in _trades(rows)} == {26.0}


def test_a_data_column_named_days_left_is_not_a_refused_forecast():
    # Uncalendared intraday bars with a Daily clock refuse the session forecast, but a data column of that name
    # is the column, on both cores.
    from tests.test_rust_core_d17 import OPTIONS as D17, _frame as hourly
    frame = hourly(range(6, 11))
    frame["TradingDaysLeftInMonth"] = 7.0
    build = lambda: [AdvancedStrategy(name="X", side="long", decision_timeframe="1d",
                                      entry_setup="TradingDaysLeftInMonth == 7", exit_rule="BarsHeld >= 1",
                                      qty_type="shares", quantity=10, max_positions=2)]
    rows = _strict(build, frame, D17)
    assert _trades(rows)


@pytest.mark.parametrize("func", ["rtpctrank", "pctrank"])
def test_an_explicit_percent_rank_filter_falls_back_to_python(func):
    # With an explicit filter Python ranks a symbol on rows before it lists when the value and the filter are
    # finite there (a constant); the core ranks a symbol on its own rows only, so it refuses the filter form.
    dates = pd.bdate_range("2024-03-01", periods=12)
    frame = _frame(dates, symbols=("A", "Z"))
    frame = frame.drop(index=[(date, "A") for date in dates[:5]])
    strategy = lambda: [AdvancedStrategy(name="P", side="long", entry_setup="True", exit_rule="BarsHeld >= 1",
                                         qty_type="shares", quantity_expr=f"1 + #{func}(1, True)", max_positions=2)]
    reference = run_backtest(strategy(), frame, 100_000., {**OPTIONS, "core": "python"})
    candidate = run_backtest(strategy(), frame, 100_000., {**OPTIONS, "core": "rust"})
    assert candidate["core_path"] == "python", candidate.get("core_fallback")
    assert "filter" in candidate["core_fallback"]["reason"], candidate["core_fallback"]
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    first = min((t for t in reference["trades"] if t["symbol"] == "Z"), key=lambda t: t["entry_date"])
    assert first["shares"] == {"pctrank": 76., "rtpctrank": 1.}[func]   # A counts before it lists (Python)
