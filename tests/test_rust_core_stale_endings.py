"""1d on the Rust core, strictly against Python: a held position whose symbol has had no bar for 5 sessions closes at
its carried last close with exit kind ``data_ended`` (close slippage and commission as at end of data; working entry
orders stay). Daily: the 5th row without a bar. Intraday: the first row of the 6th calendar session, unless the symbol
has a bar there. A Daily-only (coarse) symbol is not counted."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import ExpectedDifference, compare_results
from tests.rust_core_reference import daily_last_row_bars_held

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

DAILY = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
             qty_round_step=0)
HOURLY = dict(DAILY, timeframe="1h", bar_label="end", time_index_guard="off")


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options, capital=10_000., rust_only=()):
    reference = run_backtest(build(), frame, capital, dict(options))
    candidate = run_backtest(build(), frame, capital, {**options, "core": "rust"})
    assert all(row["core_path"] == "rust" for row in _rows(candidate)), _rows(candidate)[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=[*case1, *rust_only])
    assert report.passed, report.text()
    for left, right in zip(_rows(reference), _rows(candidate)):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])
    return _rows(reference)[0], _rows(candidate)[0]


def _frame(rows, missing, dates=None, price=None):
    """END and CTRL; END has no bar on the ``missing`` rows (absent from the frame). CTRL trades every row."""
    dates = pd.bdate_range("2024-01-02", periods=rows) if dates is None else pd.DatetimeIndex(dates)
    out = []
    for k, symbol in enumerate(("END", "CTRL")):
        for i, date in enumerate(dates):
            if symbol == "END" and i in missing:
                continue
            c = (price(i) if price is not None and symbol == "END" else 100. + i) + 100 * k
            out.append((date, symbol, c, c + 1., c - 1., c, 1000.))
    frame = pd.DataFrame(out, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    if dates.freq is None and len(dates) > 1 and (dates[1] - dates[0]) < pd.Timedelta(days=1):
        frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _held(side="long", **extra):
    fields = dict(name="H", side=side, entry_setup="BarNum == 1", exit_rule="False", qty_type="shares",
                  quantity=10., symbols=["END"])
    fields.update(extra)
    return lambda: [AdvancedStrategy(**fields)]


def _exits(row):
    return [(t["symbol"], t["entry_date"], t["exit_date"], t["exit_kind"], round(t["exit_price"], 6))
            for t in row["trades"]]


@pytest.mark.parametrize("lifecycle", [False, True])
@pytest.mark.parametrize("side", ["long", "short"])
def test_an_ending_closes_on_the_fifth_row_without_a_bar(side, lifecycle):
    # END's data stops after row 3: rows 4-8 are its 5 sessions without a bar, so it closes on row 8 at 103
    _, candidate = _strict(_held(side), _frame(14, range(4, 14)), dict(DAILY, rt_source_lifecycle=lifecycle))
    assert _exits(candidate) == [("END", 1, 8, "data_ended", 103.)]


@pytest.mark.parametrize("lifecycle", [False, True])
@pytest.mark.parametrize("side", ["long", "short"])
def test_a_five_row_gap_closes_and_a_four_row_gap_does_not(side, lifecycle):
    options = dict(DAILY, rt_source_lifecycle=lifecycle)
    _, five = _strict(_held(side), _frame(14, range(4, 9)), options)
    assert _exits(five) == [("END", 1, 8, "data_ended", 103.)]
    _, four = _strict(_held(side), _frame(14, range(4, 8)), options)
    assert _exits(four) == [("END", 1, 13, "eod", 113.)]


def test_the_freed_slot_takes_the_next_entry():
    # MaxPositions 1: CTRL (C >= 205 from row 5) waits for the held END's slot, freed by the data_ended close on row 8
    build = lambda: [AdvancedStrategy(name="H", side="long", entry_setup="C == 100 or C >= 205", entry_time="this_close",
                                      exit_rule="False", qty_type="shares", quantity=1., symbols=["END", "CTRL"],
                                      max_positions=1)]
    _, candidate = _strict(build, _frame(14, range(4, 14)), DAILY)
    assert _exits(candidate) == [("END", 0, 8, "data_ended", 103.), ("CTRL", 9, 13, "eod", 213.)]


@pytest.mark.parametrize("costs", [dict(close_slip_bps=100.), dict(fee_model="commission", commission_fixed=2.),
                                   dict(close_slip_bps=7., slippage_bps=3., fee_model="commission",
                                        commission_rate=3., commission_fixed=1.),
                                   dict(fee_model="commission", entry_fee_rate=2., exit_fee_rate=2.)])
@pytest.mark.parametrize("side", ["long", "short"])
def test_the_close_takes_end_of_data_costs(costs, side):
    reference, candidate = _strict(_held(side), _frame(14, range(4, 14)), dict(DAILY, **costs))
    assert [(t["exit_date"], t["exit_kind"]) for t in candidate["trades"]] == [(8, "data_ended")]
    if costs == dict(close_slip_bps=100.):
        assert candidate["trades"][0]["exit_price"] == pytest.approx(103. * (0.99 if side == "long" else 1.01))


@pytest.mark.parametrize("fields", [dict(slippage="0.0005 * fill_price"), dict(price_round="0.25"),
                                    dict(slippage="0.01 * (H[1] - L[1])")])
def test_the_close_reads_its_formulas_on_the_carried_row(fields):
    _strict(_held(**fields), _frame(14, range(4, 14)), dict(DAILY, slippage_bps=4.))


@pytest.mark.parametrize("rows, expected", [(8, [("END", 1, 7, "eod", 103.)]), (9, [("END", 1, 8, "data_ended", 103.)]),
                                            (10, [("END", 1, 8, "data_ended", 103.)])])
def test_the_test_ending_inside_the_gap(rows, expected):
    # 4 rows without a bar at the end: the end-of-test close; the 5th row is the last: data_ended before it
    _, candidate = _strict(_held(), _frame(rows, range(4, rows)), DAILY)
    assert _exits(candidate) == expected


def test_without_test_end_liquidation():
    _, candidate = _strict(_held(), _frame(14, range(4, 14)), dict(DAILY, liquidate_on_end=False))
    assert _exits(candidate) == [("END", 1, 8, "data_ended", 103.)]


def test_a_working_entry_order_is_left_untouched():
    # W's limit entry (C - 50 = 51 from row 2, resting 20 days) is working over END's gap (rows 4-9); H's position
    # closes on row 8 (data_ended) and W's order still fills when END trades again at 40 on row 10
    price = lambda i: 40. if i >= 10 else 100. + i
    build = lambda: [AdvancedStrategy(name="W", side="long", entry_setup="BarNum == 2", entry_limit="C - 50",
                                      exit_rule="False", qty_type="shares", quantity=10., symbols=["END"]),
                     _held(name="H")()[0]]
    frame, options = _frame(14, range(4, 10), price=price), dict(DAILY, entry_order_days=20)
    _strict(build, frame, options)
    rows = _rows(run_backtest(build(), frame, 10_000., {**options, "core": "rust"}))
    assert [[(t["entry_date"], t["exit_date"], t["exit_kind"]) for t in row["trades"]] for row in rows[:2]] == [
        [(10, 13, "eod")], [(1, 8, "data_ended")]]


def test_resting_exits_cannot_fill_before_the_close():
    _, candidate = _strict(_held(exit_stop="fill_price * 0.5", exit_limit="fill_price * 2"),
                           _frame(14, range(4, 14)), DAILY)
    assert _exits(candidate) == [("END", 1, 8, "data_ended", 103.)]


def _hourly_dates(rows):
    # two hourly bars a day: each day is one calendar session
    return [pd.Timestamp("2024-01-02 10:00") + pd.Timedelta(days=k // 2, hours=k % 2) for k in range(rows)]


@pytest.mark.parametrize("side", ["long", "short"])
def test_intraday_closes_on_the_sixth_session_first_row(side):
    # END trades on days 0-1 (rows 0-3) and has no bar on days 2-6: the close is on day 7's first row (14)
    _, candidate = _strict(_held(side), _frame(20, range(4, 20), dates=_hourly_dates(20)), HOURLY)
    assert _exits(candidate) == [("END", 1, 14, "data_ended", 103.)]


def test_intraday_a_bar_on_the_sixth_session_first_row_keeps_it():
    _, candidate = _strict(_held(), _frame(20, range(4, 14), dates=_hourly_dates(20)), HOURLY)
    assert _exits(candidate) == [("END", 1, 19, "eod", 119.)]


def test_intraday_a_bar_later_in_the_sixth_session_does_not():
    # day 7's first row (14) has no bar, its second (15) does: the close on row 14 stands
    _, candidate = _strict(_held(), _frame(20, range(4, 15), dates=_hourly_dates(20)), HOURLY)
    assert _exits(candidate)[0] == ("END", 1, 14, "data_ended", 103.)


def test_a_daily_only_symbol_is_not_counted():
    # ES is a Daily-only (coarse) symbol whose Daily bars stop after day 1 of 9; it is not counted, so it is held
    # to the test's end (as Python)
    days = pd.date_range("2025-01-06", periods=9, tz="UTC")
    dates = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in days for h in range(8, 16)])
    fine = pd.DataFrame({**{key: 100. for key in "OHLC"}, "V": 1e6},
                        index=pd.MultiIndex.from_product([dates, ["FINE"]], names=["date", "symbol"]))
    fine.attrs.update(timeframe="1h", bar_label="start")
    daily = pd.DataFrame({**{key: [100., 102.] for key in "OHLC"}, "V": 1e6},
                         index=pd.MultiIndex.from_product([days[:2], ["ES"]], names=["date", "symbol"]))
    daily.attrs.update(timeframe="1d", bar_label="start", session="day")
    build = lambda: [AdvancedStrategy(name="D", side="long", session="day", decision_timeframe="1d", symbols=["ES"],
                                      entry_setup="BarNum == 1", entry_time="this_close", exit_rule="False",
                                      qty_type="shares", quantity=1., max_positions=1)]
    options = dict(selector_mode="realtest", allocator_mode="realtest", use_prev_bar_for_entries=False,
                   liquidate_on_end=True, bar_core="off", timeframe="1h", sessions={"day": "08:00 - 16:00"},
                   tf_data={"1d": daily}, time_index_guard="off")
    # KNOWN_BUGS Daily-Intraday-1 case 5 (Rust-only): the 1/6 close long holds one close (1/7, ES's last Daily bar)
    # when liquidated at the end; [PY] counts the seven later days without an ES bar too
    rust_only = [ExpectedDifference(candidate_values={"bars_held": 1}, strategy="D", symbol="ES",
                                    entry_timestamp=days[0] + pd.Timedelta(hours=16))]
    reference, candidate = _strict(build, fine, options, rust_only=rust_only)
    assert reference["trades"] and all(t["exit_kind"] != "data_ended" for t in candidate["trades"])
