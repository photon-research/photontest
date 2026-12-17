"""P7-L: settled Python rules on the Rust core (declared calendars and 5-minute bars, D5 fill-bar quantity timing,
strict-window execution warm-up, Q3 PriceRound prior step, RSI precision window), strictly against Python."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.engine_corpus import CORPUS, result_items

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

DAILY = dict(allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)


def _strict(build, frame, options, capital=100_000.):
    reference = result_items(run_backtest(build(), frame, capital, dict(options)))
    candidate = result_items(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    return reference, candidate


def _trades(rows):
    return [t for row in rows if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]


def _fallback_reason(build, frame, options, capital=100_000.):
    rows = result_items(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert rows[0]["core_path"] == "python"
    return rows[0]["core_fallback"]["reason"]


# ---------------------------------------------------------------- declared calendars, 5-minute bars

def _intraday(stamps, symbols=("AAA", "BBB"), bar_label="start", timeframe="1h", drop=()):
    rng = np.random.default_rng(7)
    index = pd.MultiIndex.from_product([stamps, list(symbols)], names=["date", "symbol"])
    close = 100. + np.cumsum(rng.normal(0, .3, len(index)))
    frame = pd.DataFrame({"O": close + rng.normal(0, .1, len(index)), "C": close, "V": 1e5}, index=index)
    frame["H"] = frame[["O", "C"]].max(axis=1) + .2
    frame["L"] = frame[["O", "C"]].min(axis=1) - .2
    frame = frame.drop(index=[k for k in drop if k in frame.index])
    frame.attrs.update(timeframe=timeframe, bar_label=bar_label)
    return frame


def _xnys_hours(days, label):
    """XNYS hourly bars, stamped at their start or end (the last bar of a session is shortened to its close)."""
    stamps = []
    for day in days:
        close = pd.Timestamp(f"{day} 13:00" if str(day) == "2024-07-03" else f"{day} 16:00")
        start = pd.Timestamp(f"{day} 09:30")
        while start < close:
            stamps.append(start if label == "start" else min(start + pd.Timedelta(hours=1), close))
            start += pd.Timedelta(hours=1)
    return pd.DatetimeIndex(stamps)


def _session_stamps(days, minutes, start="09:30", step=60):
    return pd.DatetimeIndex([pd.Timestamp(f"{day} {start}") + pd.Timedelta(minutes=k * step)
                             for day in days for k in range(minutes // step)])


@pytest.mark.parametrize("label", ["start", "end"])
@pytest.mark.parametrize("setup,exit_rule", [
    ("SessionBarNum == 2 and C > O", "EndOfDay == 1"),
    ("BarsLeft == 3", "BarsHeld >= 2 or EndOfWeek == 1"),
    ("DateBars == 7 and SessionBarNum == 1", "EndOfMonth == 1 or BarsHeld >= 5"),
])
def test_declared_xnys_calendar_on_hourly_bars(label, setup, exit_rule):
    # 2024-07-03 is an early close (13:00) and 2024-07-04 a holiday.
    days = [d.date() for d in pd.bdate_range("2024-06-24", "2024-07-09") if str(d.date()) != "2024-07-04"]
    stamps = _xnys_hours(days, label)
    frame = _intraday(stamps, bar_label=label)
    build = lambda: [AdvancedStrategy(name="Cal", side="long", entry_setup=setup, exit_rule=exit_rule,
                                      exit_time="this_close", qty_type="percent", quantity=.4, max_positions=2)]
    options = {**DAILY, "timeframe": "1h", "calendar": "XNYS", "bar_label": label, "time_index_guard": "off"}
    reference, _ = _strict(build, frame, options)
    assert _trades(reference)


@pytest.mark.parametrize("calendar", [None, "XNYS"])
def test_declared_calendar_on_daily_bars(calendar):
    dates = pd.bdate_range("2024-01-02", "2024-06-28")
    dates = dates[~dates.isin(pd.to_datetime(["2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-03-15"]))]
    frame = _intraday(dates, timeframe="1d", bar_label="start")
    frame.attrs.pop("bar_label")
    build = lambda: [AdvancedStrategy(name="Cal", side="long", entry_setup="EndOfWeek == 1 and C > O",
                                      exit_rule="EndOfMonth == 1 or BarsHeld >= 7", qty_type="percent", quantity=.4,
                                      max_positions=2)]
    options = {**DAILY, **({"calendar": calendar} if calendar else {})}
    reference, _ = _strict(build, frame, options)
    assert _trades(reference)


def test_five_minute_bars_with_a_declared_early_close():
    days = [d.date() for d in pd.bdate_range("2024-07-01", "2024-07-09") if str(d.date()) != "2024-07-04"]
    stamps = _session_stamps(days, 390, step=5)
    stamps = stamps[(stamps.date != pd.Timestamp("2024-07-03").date()) | (stamps.strftime("%H:%M") < "13:00")]
    frame = _intraday(stamps, timeframe="5m")
    build = lambda: [AdvancedStrategy(name="M5", side="long", entry_setup="SessionBarNum == 7 and C > O",
                                      exit_rule="EndOfDay == 1", exit_time="this_close", setup_score="C - O",
                                      qty_type="shares", quantity=10, max_positions=1)]
    options = {**DAILY, "timeframe": "5m", "bars_per_session": 78, "calendar": "XNYS", "bar_label": "start",
               "time_index_guard": "off"}
    reference, _ = _strict(build, frame, options)
    exits = [pd.Timestamp(row["bar_dates"][int(t["exit_date"])]) for row in reference
             if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]
    assert pd.Timestamp("2024-07-03 12:55") in exits


# ---------------------------------------------------------------- D5 fill_bar quantity timing

def _fill_bar_frame(missing=False):
    opens = np.array([100., 100., 101., 99., 102., 98., 103., 97., 101., 99.])
    closes = np.array([100., 101., 99., 102., 98., 103., 97., 100., 98., 101.])
    dates = pd.bdate_range("2025-01-06", periods=len(opens))
    frame = pd.DataFrame({"O": opens, "H": np.maximum(opens, closes) + 1., "L": np.minimum(opens, closes) - 1.,
                          "C": closes, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    if missing:
        frame = frame.drop(index=[(dates[4], "AAA")])
    return frame


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("entry_time", ["next_open", "this_close", None])
@pytest.mark.parametrize("quantity_expr", ["if(O > C[1], 10, 20)", "O / 10", "10 + O - O[1]"])
def test_d5_fill_bar_quantity_runs_on_rust(quantity_expr, entry_time, missing):
    build = lambda: [AdvancedStrategy("S", "long", "True", "BarsHeld >= 1", qty_type="shares",
                                      quantity_expr=quantity_expr, entry_time=entry_time, exit_time="next_open",
                                      max_positions=1)]
    frame = _fill_bar_frame(missing)
    if entry_time == "this_close" and quantity_expr != "O / 10":
        pytest.skip("covered by the next_open cases")
    fill, _ = _strict(build, frame, {"entry_quantity_expr_timing": "fill_bar", "liquidate_on_end": True})
    setup, _ = _strict(build, frame, {"liquidate_on_end": True})
    assert _trades(fill)
    if entry_time == "next_open" and quantity_expr == "if(O > C[1], 10, 20)":
        assert [t["shares"] for t in _trades(fill)] != [t["shares"] for t in _trades(setup)]


def test_d5_fill_bar_without_a_quantity_formula_and_percent_sizing():
    build = lambda: [AdvancedStrategy("P", "long", "C > O", "BarsHeld >= 1", qty_type="percent", quantity=.5,
                                      max_positions=1),
                     AdvancedStrategy("Q", "long", "True", "BarsHeld >= 2", qty_type="percent",
                                      quantity_expr="if(O > C[1], .2, .3)", max_positions=1)]
    _strict(build, _fill_bar_frame(), {"entry_quantity_expr_timing": "fill_bar", "liquidate_on_end": True})


@pytest.mark.parametrize("quantity_expr", ["if(C > O, 10, 20)", "H - L", "MA(C, 2)"])
def test_d5_fill_bar_quantity_reading_the_fill_bars_later_data_is_refused_on_rust_as_on_python(quantity_expr):
    strategies = [AdvancedStrategy("S", "long", "True", "BarsHeld >= 1", qty_type="shares",
                                   quantity_expr=quantity_expr, entry_time="next_open", max_positions=1)]
    with pytest.raises(ValueError, match="entry_quantity_expr_timing='fill_bar'.*look-ahead"):
        run_backtest(strategies, _fill_bar_frame(), 100_000.,
                     {"entry_quantity_expr_timing": "fill_bar", "liquidate_on_end": True, "core": "rust"})


def test_d5_fill_bar_resting_price_orders_keep_the_python_engine():
    build = lambda: [AdvancedStrategy("S", "long", "True", "BarsHeld >= 1", qty_type="shares",
                                      quantity_expr="if(O > C[1], 10, 20)", entry_limit="C * 1.01",
                                      max_positions=1)]
    reason = _fallback_reason(build, _fill_bar_frame(), {**DAILY, "entry_quantity_expr_timing": "fill_bar"})
    assert "fill_bar" in reason


# ---------------------------------------------------------------- strict-window execution warm-up

@pytest.mark.parametrize("case", [c for c in CORPUS if c.name in {
    "daily_turns_group_caps", "daily_lifecycle_fill_time", "calendar_holding_dates", "entry_setup_offset_daily",
    "entry_setup_offset_hourly", "realtest_statistics_own", "hourly_carry_missing_symbol_end"}], ids=lambda c: c.name)
def test_strict_window_execution_warmup_start_row(case):
    def build():
        return case.build()[0]

    _, frame, options = case.build()
    _strict(build, frame, {**options, "use_available_bars": False}, case.initial_capital)


@pytest.mark.parametrize("library,setup", [
    ({}, "C > O"),                                           # no indicator: no warm-up
    ({}, "C > MA(C, 12) and RSI(5) < 70"),                   # strategy windows
    ({"Trend": "MA(C, 25)"}, "C > Trend"),                   # a Library window only
    ({"Fast": "EMA(C, 4)"}, "Fast > Highest(H, 9)[1] - 3"),
])
def test_strict_window_execution_warmup_from_strategy_and_library_requests(library, setup):
    dates = pd.bdate_range("2024-01-02", periods=80)
    frame = _intraday(dates, timeframe="1d")
    frame.attrs.pop("bar_label")
    build = lambda: [AdvancedStrategy(name="W", side="long", entry_setup=setup, exit_rule="BarsHeld >= 3",
                                      qty_type="percent", quantity=.3, max_positions=2)]
    options = {**DAILY, "use_available_bars": False, "library": library}
    reference, _ = _strict(build, frame, options)
    assert _trades(reference)


# ---------------------------------------------------------------- Q3 PriceRound prior step

def _price_round_frame(later_close, missing=False):
    dates = pd.bdate_range("2025-01-06", periods=8)
    closes = [100., 100., later_close, 100.5, 100.5, 99., 101., 100.]
    opens = [100., 100., 100.37, 100.5, 100.5, 100.23, 100.61, 100.]
    frame = pd.DataFrame({"O": opens, "H": 102., "L": 98., "C": closes, "V": 1e4},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    if missing:
        frame = frame.drop(index=[(dates[5], "AAA")])
    return frame


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("later_close", [101., 99.])
@pytest.mark.parametrize("price_round", ["if(C > O, 1, .01)", "if(MA(C, 2) > O, 1, .01)", "if(C > O, 0.25, step)"])
def test_q3_price_round_reading_the_bars_own_close_uses_the_prior_observed_step(price_round, later_close, missing):
    frame = _price_round_frame(later_close, missing)
    frame["step"] = [.01, np.nan, .05, .01, .01, .01, .1, .01][:len(frame)]
    build = lambda: [AdvancedStrategy("A", "long", "BarNum == 2 or BarNum == 5", "BarsHeld >= 2", qty_type="shares",
                                      quantity_expr="10", entry_time="next_open", price_round=price_round)]
    reference, _ = _strict(build, frame, {"allocator_mode": "realtest", "liquidate_on_end": True}, 10_000.)
    assert _trades(reference)


# ---------------------------------------------------------------- RSI precision window

@pytest.mark.parametrize("call", ["rt_inline_rsi(C,1,C,0,100)", "rt_inline_rsif(C,1,C,0,50)",
                                  "rt_inline_rsi(C,2,C,0,100)", "rt_inline_rsi(C,3,C,0,100)"])
def test_rsi_precision_window_keeps_one_change_weight(call):
    dates = pd.bdate_range("2024-01-02", periods=60)
    frame = _intraday(dates, timeframe="1d")
    frame.attrs.pop("bar_label")
    build = lambda: [AdvancedStrategy(name="R", side="long", entry_setup=f"{call} > 60",
                                      exit_rule=f"{call} < 40", qty_type="percent", quantity=.3, max_positions=2)]
    reference, _ = _strict(build, frame, DAILY)
    assert _trades(reference)


# ---------------------------------------------------------------- Slippage formula reads (fill bar, FillPrice)

def _slippage_frame():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-02", periods=80)
    frames = []
    for symbol in ("AAA", "BBB", "CCC"):
        close = 100 + np.cumsum(rng.normal(0, 1, len(dates)))
        open_ = close + rng.normal(0, .5, len(dates))
        frames.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) + .7, "L": np.minimum(open_, close) - .7,
                                    "C": close, "V": 1e6},
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


@pytest.mark.parametrize("realtest_costs", [False, True])
@pytest.mark.parametrize("timing", ["open", "close", "price_orders"])
@pytest.mark.parametrize("slippage", ["0.001 * fill_price", "if(IsExit, 0.003 * fill_price, 0.01)",
                                      "0.001 * O + 0.001 * C[1]", "0.001 * (H[1] - L[1]) + 0.0005 * fill_price"])
def test_slippage_formula_reading_the_open_and_completed_bars(slippage, timing, realtest_costs):
    # [PY] M1b: FillPrice is the current fill's raw price on entries and exits; O and completed bars are known.
    timing_fields = {"open": dict(entry_time="next_open", exit_time="next_open"),
                     "close": dict(entry_time="this_close", exit_time="this_close"),
                     "price_orders": dict(entry_limit="C * 0.995", exit_stop="FillPrice * 0.97", exit_time="next_open")}
    build = lambda: [AdvancedStrategy(name="S", side="long", entry_setup="C > MA(C, 5)", exit_rule="BarsHeld >= 3",
                                      qty_type="percent", quantity=.3, max_positions=2, slippage=slippage,
                                      **timing_fields[timing])]
    reference, _ = _strict(build, _slippage_frame(), {**DAILY, "realtest_cost_semantics": realtest_costs})
    assert _trades(reference)


@pytest.mark.parametrize("timing", ["open", "price_orders"])
@pytest.mark.parametrize("slippage", ["0.002 * C", "0.001 * (H - L)", "0.000001 * V", "0.1 * ATR(2)"])
def test_slippage_formula_reading_the_fill_bars_later_data_is_refused_on_rust_as_on_python(slippage, timing):
    # [PY] M1a: an open or intrabar fill may not read its bar's H/L/C/V; the fallback raises Python's error.
    fields = (dict(entry_time="next_open", exit_time="next_open") if timing == "open"
              else dict(entry_time="this_close", exit_time="this_close", exit_stop="FillPrice * 0.5"))
    strategies = [AdvancedStrategy(name="S", side="long", entry_setup="C > MA(C, 5)", exit_rule="BarsHeld >= 3",
                                   qty_type="percent", quantity=.3, max_positions=2, slippage=slippage, **fields)]
    with pytest.raises(ValueError, match=r"[Ss]lippage.*look-ahead"):
        run_backtest(strategies, _slippage_frame(), 100_000., {**DAILY, "core": "rust"})


def test_close_only_slippage_reading_the_fill_bars_close_runs_on_rust():
    # [PY] M1a: every fill at a close knows that close; Rust runs it too since batch B (C7)
    build = lambda: [AdvancedStrategy(name="S", side="long", entry_setup="C > MA(C, 5)", exit_rule="BarsHeld >= 3",
                                      qty_type="percent", quantity=.3, max_positions=2, slippage="0.002 * C",
                                      entry_time="this_close", exit_time="this_close")]
    reference, _ = _strict(build, _slippage_frame(), DAILY)
    assert _trades(reference)


@pytest.mark.parametrize("realtest_costs", [False, True])
def test_slippage_formula_small_case_reads_the_open_and_this_fills_price(realtest_costs):
    dates = pd.bdate_range("2024-01-02", periods=8)
    close = np.arange(100., 108.)
    frame = pd.DataFrame({"O": close - .5, "H": close + 1, "L": close - 1, "C": close, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    prices = {}
    for slippage in ("0.001 * O", "0.001 * C[1]", "0.001 * fill_price"):
        build = lambda: [AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 2",
                                          qty_type="shares", quantity=10, slippage=slippage, entry_time="next_open",
                                          exit_time="next_open")]
        _, candidate = _strict(build, frame, {"realtest_cost_semantics": realtest_costs})
        trade = _trades(candidate)[0]
        prices[slippage] = (trade["entry_price"], trade["exit_price"])
    # entry at row 2's open 101.5 (row 1 closed at 101), exit at row 4's open 103.5 (row 3 closed at 103)
    assert prices["0.001 * O"] == pytest.approx((101.5 + .1015, 103.5 - .1035))
    assert prices["0.001 * C[1]"] == pytest.approx((101.5 + .101, 103.5 - .103))
    assert prices["0.001 * fill_price"] == pytest.approx((101.5 + .1015, 103.5 - .1035))


# ---------------------------------------------------------------- no bar on a row: no setup on that row

def _gappy_frame(drop):
    dates = pd.bdate_range("2024-01-01", periods=15)
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"])
    close = 100 + np.arange(len(index)) * .1
    frame = pd.DataFrame({"O": close - .05, "H": close + 1, "L": close - 1, "C": close, "V": 1e6}, index=index)
    return frame.drop(index=[(dates[k], symbol) for k, symbol in drop])


@pytest.mark.parametrize("entry_time", ["next_open", None, "this_close"])
@pytest.mark.parametrize("setup,quantity", [
    ("DayOfWeek == 5", {}), ("DayOfWeek == 5 or C > 1e9", {}), ("DayOfWeek == 5 and C[1] > 0", {}),
    ("DayOfWeek == 5 and MA(C, 3) > 0", {}), ("DayOfWeek == 5 and isnan(C)", {}), ("BarNum >= 0 and DayOfWeek == 5", {}),
    ("DayOfWeek == 5", {"qty_type": "shares", "quantity_expr": "if(isnan(C), 7, 9)"}),
])
def test_no_setup_on_a_missing_interior_bar(setup, quantity, entry_time):
    # 2024-01-05 (a Friday) has no AAA bar: [PY] M2 takes no setup there, so nothing fills at Monday's open.
    build = lambda: [AdvancedStrategy(name="S", side="long", entry_setup=setup, exit_rule="BarsHeld >= 1",
                                      max_positions=2, entry_time=entry_time, exit_time="this_close",
                                      setup_score="-C[1]", **({"qty_type": "percent", "quantity": .3} | quantity))]
    reference, _ = _strict(build, _gappy_frame([(4, "AAA")]), DAILY)
    assert not any(t["symbol"] == "AAA" and int(t["entry_date"]) == 5 and entry_time != "this_close"
                   for t in _trades(reference))


def test_no_setup_on_a_missing_bar_with_a_price_order():
    build = lambda: [AdvancedStrategy(name="S", side="long", entry_setup="DayOfWeek == 5", exit_rule="BarsHeld >= 1",
                                      entry_limit="C[1] * 1.01", qty_type="percent", quantity=.3, max_positions=2)]
    _strict(build, _gappy_frame([(4, "AAA")]), DAILY)


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("setup", ["DayOfWeek == 5", "BarNum >= 0", "DayOfWeek == 5 or C > 1e9",
                                   "DayOfWeek == 5 and isnan(C)", "NoNan(C, 5) > 1", "1 or C > 0", "bar_num >= 2",
                                   "DayOfWeek == 5 and C[1] > 0", "ADX(5) > 0 or ADX(5) <= 0", "C > O"])
def test_no_setup_before_a_late_listing(setup, entry_time):
    # BBB lists on row 5: [PY] M2 takes no setup on its rows 0-4, and the Rust core holds no row there.
    frame = _gappy_frame([(k, "BBB") for k in range(5)])
    build = lambda: [AdvancedStrategy(name="S", side="long", entry_setup=setup, exit_rule="BarsHeld >= 1",
                                      qty_type="percent", quantity=.3, max_positions=2, entry_time=entry_time,
                                      exit_time="this_close")]
    reference, _ = _strict(build, frame, DAILY)
    assert not any(t["symbol"] == "BBB" and int(t["entry_date"]) == 5 and entry_time == "next_open"
                   for t in _trades(reference))
