"""W4.4/W4.5 batch B: rows lifted from Appendix C run on Rust equal to Python (explicit cores on both sides)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests import engine_cases as corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")


def _rows(result):
    return result if isinstance(result, list) else [result]


def _parity(strategies, frame, capital=100_000.0, *, options=None):
    opts = {"timeframe": "1d", "selector_mode": "realtest", "fee_model": "commission", "liquidate_on_end": True,
            **(options or {})}
    reference = run_backtest(strategies, frame, capital, {**opts, "core": "python"})
    candidate = run_backtest(strategies, frame, capital, {**opts, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    assert all(row.get("core_path") != "rust" for row in _rows(reference))
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return reference, candidate


def _corpus_parity(family, seed):
    strategies, frame, options, capital = getattr(corpus, family)(seed)[:4]
    candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust_only"})
    strategies, frame, options, capital = getattr(corpus, family)(seed)[:4]
    reference = run_backtest(strategies, frame, capital, {**options, "core": "python"})
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    assert all(row.get("core_path") != "rust" for row in _rows(reference))
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


def _frame(n=80, symbols=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    dates = pd.bdate_range("2024-01-02", periods=n)
    for j, sym in enumerate(symbols):
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, n))) * (1 + j)
        open_ = close * (1 + rng.normal(0, 0.003, n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
        parts.append(pd.DataFrame({"date": dates, "symbol": sym, "O": open_, "H": high, "L": low, "C": close,
                                   "V": 1e6}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


# ---- C55: closed-trade values (T.*, TradeStat) -------------------------------------------------------------------

@pytest.mark.parametrize("skip, rule", [
    ("TradeStatSum(T.Profit, 3) < -50", "BarsHeld >= 3"),
    ("TradeStatAvg(T.NetPct, 2) < -0.005 or T.Side * T.Profit < -40", "BarsHeld >= 2 or T.Bars > BarsHeld + 3"),
    ("TradeStatMin(T.QtyOut * (T.PriceOut - T.PriceIn) * T.Side, 2) < -30", "C > T.PriceIn * 1.03 or BarsHeld >= 4"),
    ("TradeStatSum(T.Profit > 0, 3) >= 2 or TradeStatStdDev(t_net_pct * 100, 4) > 2",
     "TradeStatMax(T.Profit, 2) > 60 or BarsHeld >= 5"),
    ("T.Profit < 0 and TradeStatSum(T.QtyIn, 2) > 25", "T.CommIn + T.CommOut > 100 or BarsHeld >= 3"),
])
def test_c55_trade_values(skip, rule):
    """SetupSkip and ThisClose exit fields (decided where they are evaluated) read the closed trades."""
    skip = f"({skip}) and C < C[4]"  # a skip on the history alone would block for good once it holds
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_skip=skip, exit_rule=rule,
                         exit_time="this_close", qty_type="shares", quantity=20, max_positions=2,
                         setup_score="C / C[3]", commission="0.01 * Shares")
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[2]", setup_skip=skip, exit_rule="BarsHeld >= 2",
                         exit_stop="FillPrice * (1.03 + 0.01 * (T.Profit < 0))", exit_stop_time="this_close",
                         qty_type="shares", quantity=15, max_positions=2)
    reference, _ = _parity([a, b], _frame())
    assert sum(len(row["trades"]) for row in _rows(reference)) > 20


def _c55_bars(rows):
    dates = pd.bdate_range("2024-01-02", periods=len(rows))
    frame = pd.DataFrame([{"date": d, "symbol": "A", "O": o, "H": h, "L": l, "C": c, "V": 1e6}
                          for d, (o, h, l, c) in zip(dates, rows)]).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


def test_c55_partial_exit_pieces_take_their_own_quantity():
    """RealTest's partial-exit trades carry the piece's QtyIn (native partial5 fixture: 10 bought, two pieces of 5),
    so TradeStatSum(T.QtyIn) over the two pieces is 10, not 20 (review finding 6). After them the skip blocks
    a second entry only when the sum is 10."""
    rows = [(100, 100, 100, 100)] * 9
    entry = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1 or BarNum == 6", exit_rule="BarsHeld >= 1",
                             exit_qty="If(ExitNum == 0, 0.5, 1)", exit_time="this_close", qty_type="shares", quantity=10, max_positions=1,
                             setup_skip="TradeStatSum(T.QtyIn) == 10")
    candidate = run_backtest(entry, _c55_bars(rows), 100_000.0, {"timeframe": "1d", "core": "rust_only",
                                                                 "selector_mode": "realtest", "liquidate_on_end": False})
    trades = _rows(candidate)[0]["trades"]
    assert [t["shares"] for t in trades][:2] == [5.0, 5.0]
    assert len({t["entry_date"] for t in trades}) == 1  # the second setup is skipped: the pieces total 10


def test_c55_keeps_named_refusals():
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                         qty_type="shares", quantity=10, quantity_expr="10 + TradeStatSum(T.Profit > 0)",
                         max_positions=2)
    with pytest.raises(RustFallbackRefused, match="closed-trade values"):
        run_backtest(a, _frame(), 100_000.0, {"timeframe": "1d", "core": "rust_only"})
    b = AdvancedStrategy(name="b", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2 or T.Fraction > 0.2",
                         exit_time="this_close", qty_type="shares", quantity=10, max_positions=2)
    with pytest.raises(RustFallbackRefused, match="t.fraction"):
        run_backtest(b, _frame(), 100_000.0, {"timeframe": "1d", "core": "rust_only"})
    # T.DateIn/T.DateOut (YYYYMMDD on every core since row 44) run: tests/test_trade_dates_row44.py


@pytest.mark.parametrize("fields", [
    {"exit_rule": "TradeStatSum(T.Profit) < 0", "exit_time": "next_close"},  # review finding 1
    {"exit_rule": "BarsHeld >= 3 or T.Profit < 0"},  # NextOpen: decided at the previous close
    {"exit_rule": "BarsHeld >= 3", "exit_stop": "FillPrice * (0.97 - 0.01 * (T.Profit < 0))"},  # intraday level
    {"exit_rule": "BarsHeld >= 3", "exit_limit": "FillPrice * (1.02 + TradeStatAvg(T.NetPct))",
     "exit_limit_time": "next_close"},
])
def test_c55_exits_decided_before_their_bar_are_refused(fields):
    """An exit decided at an earlier close but evaluated later would read trades closed after its decision (a stop
    filled today changing a NextClose rule decided yesterday): those forms stay on Python."""
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", qty_type="shares", quantity=10,
                         max_positions=2, **fields)
    with pytest.raises(RustFallbackRefused, match="decided before the bar"):
        run_backtest(a, _frame(), 100_000.0, {"timeframe": "1d", "core": "rust_only"})


def _hourly(days=20, symbols=("A", "B"), seed=1):
    rng = np.random.default_rng(seed)
    parts = []
    dates = pd.date_range("2024-01-01", periods=days * 24, freq="h")
    for j, sym in enumerate(symbols):
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, len(dates)))) * (0.9 + 0.2 * j)
        open_ = close * (1 + rng.normal(0, 0.001, len(dates)))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, len(dates))))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, len(dates))))
        parts.append(pd.DataFrame({"date": dates, "symbol": sym, "O": open_, "H": high, "L": low, "C": close,
                                   "V": 1e6}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"
    return frame


def test_c55_trade_values_on_a_strategy_clock():
    clocked = AdvancedStrategy(name="k", side="long", entry_setup="C > C[1]", decision_timeframe="4h",
                               setup_skip="TradeStatAvg(T.Profit, 2) < -5 and C < C[2]",
                               exit_rule="BarsHeld >= 2 or T.Profit < -10", exit_time="this_close", qty_type="shares",
                               quantity=10, max_positions=2)
    plain = AdvancedStrategy(name="p", side="short", entry_setup="C < C[3]", exit_rule="BarsHeld >= 3",
                             setup_skip="TradeStatSum(T.Side * T.Profit, 3) < -20 and C > C[5]", qty_type="shares",
                             quantity=8, max_positions=2)
    reference, _ = _parity([clocked, plain], _hourly(), options={"timeframe": "1h", "bar_label": "end"})
    assert sum(len(row["trades"]) for row in _rows(reference)) > 20


# ---- C17: close- and open-qualified ExitStop/ExitLimit beside an EntryScore ---------------------------------------

def test_c17_qualified_levels_beside_entry_score():
    """Batch A refused this form (corpus DIFFs, cause not found); after fe079a4b2 (a ThisClose cell dropped by a NaN
    EntryScore keeps its slot) the probe cases are EQUAL."""
    scored = [AdvancedStrategy(name="s", side="long", entry_setup="C <= Lowest(C, 5)", exit_rule="BarsHeld >= 3",
                               exit_limit="Highest(H, 12)", exit_limit_time=when, exit_stop="FillPrice * 0.97",
                               exit_stop_time=when, entry_time="this_close",
                               entry_score="If(C > C[1], nan, C - O)", qty_type="shares", quantity=25,
                               max_positions=2) for when in ("this_close",)]
    scored.append(AdvancedStrategy(name="t", side="short", entry_setup="C >= Highest(C, 4)", exit_rule="BarsHeld >= 2",
                                   exit_stop="FillPrice * 1.02", exit_stop_time="next_open", entry_score="O - C",
                                   qty_type="shares", quantity=10, max_positions=2))
    _parity(scored, _frame())


@pytest.mark.parametrize("family", ["subset_a_case", "mode_case", "capital_case", "excursion_case", "group_caps_case"])
def test_c17_corpus(family):
    _corpus_parity(family, 2)


# ---- C12: the reduce option -------------------------------------------------------------------------------------

@pytest.mark.parametrize("reduce", [True, [True, False], [False, True, True], 2.0])
def test_c12_reduce_option(reduce):
    """The option replaces each strategy's Reduce (values resized to the strategies; a Reduce formula is dropped)."""
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=30, max_positions=3, setup_score="C / C[2]", reduce="Equity * 0")
    b = AdvancedStrategy(name="b", side="long", entry_setup="C > C[2]", exit_rule="BarsHeld >= 2", qty_type="shares",
                         quantity=25, max_positions=3, setup_score="C[1] / C")
    reference, _ = _parity([a, b], _frame(), options={"max_invested": 12_000.0, "reduce": reduce})
    trades = [t for row in _rows(reference) for t in row["trades"]]
    assert any(t["shares"] not in (25.0, 30.0) for t in trades) and len(trades) > 20  # some entries were reduced


# ---- C12: full_rt_compatibility -----------------------------------------------------------------------------------

def test_c12_full_rt_compatibility_guards():
    """The flag switches the RealTest bundle and the allocator's SetupSkip NetExp guards (stripped from the formula)."""
    frame = _frame(n=90, symbols=("A", "B", "C", "D"))
    dates = frame.index.get_level_values(0)
    caps = pd.Series(np.where(np.arange(90) % 7 < 3, 0.05, 0.6), index=dates.unique())
    frame["maxlongnetexposure"] = caps.reindex(dates).to_numpy()
    frame["maxshortnetexposure"] = 0.4
    long_ = AdvancedStrategy(name="l", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                             setup_skip="NetExp > maxlongnetexposure", qty_type="percent", quantity=0.04,
                             max_positions=4, setup_score="C / C[2]")
    short = AdvancedStrategy(name="s", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                             setup_skip="NetExp < -maxshortnetexposure", qty_type="percent", quantity=0.04,
                             max_positions=4, setup_score="C[2] / C")
    reference, _ = _parity([long_, short], frame, options={"full_rt_compatibility": True})
    assert sum(len(row["trades"]) for row in _rows(reference)) > 20


# ---- C24: a static QtyRound formula with Daily-clock resting price orders -------------------------------------------

@pytest.mark.parametrize("qty_round", ["If(C > C[3], 5, 2)", "If(H - L > C * 0.004, 10, 4)"])
@pytest.mark.parametrize("entry, days", [({"entry_limit": "C * 0.997"}, 1), ({"entry_stop": "H * 1.001"}, 3)])
def test_c24_static_qty_round_with_daily_resting_orders(qty_round, entry, days):
    d = AdvancedStrategy(name="d", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 5", qty_type="shares",
                         quantity=37, qty_round=qty_round, max_positions=2, decision_timeframe="1d", **entry)
    e = AdvancedStrategy(name="e", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 7", qty_type="shares",
                         quantity=23, qty_round=qty_round, max_positions=2, decision_timeframe="1d",
                         entry_limit="C * 1.002")
    reference, _ = _parity([d, e], _hourly(days=60, symbols=("A", "B", "C")),
                           options={"timeframe": "1h", "bar_label": "end", "entry_order_days": days})
    assert sum(len(row["trades"]) for row in _rows(reference)) > 40


# ---- C17: qualified levels in a clock context on the test clock ------------------------------------------------------

@pytest.mark.parametrize("levels", [
    {"exit_limit": "Highest(H, 6)", "exit_limit_time": "this_close", "exit_stop": "Lowest(L, 4)",
     "exit_stop_time": "this_close"},
    {"exit_stop": "FillPrice * (0.995 - 0.001 * BarsHeld)", "exit_stop_time": "this_close",
     "exit_limit": "FillPrice * 1.02"},
    {"exit_limit": "Highest(H, 6)", "exit_limit_time": "next_close", "exit_stop": "Lowest(L, 4)",
     "exit_stop_time": "next_open"},
])
@pytest.mark.parametrize("base", ["1h", "1d"])
def test_c17_qualified_levels_in_a_clock_context(levels, base):
    """decision_timeframe equal to the bars (a clock context without a coarser clock) runs every timing; coarser
    strategy clocks keep the refusal (hand cases differ)."""
    k = AdvancedStrategy(name="k", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 4", qty_type="shares",
                         quantity=10, max_positions=3, decision_timeframe=base, **levels)
    s = AdvancedStrategy(name="s", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 5", qty_type="shares",
                         quantity=10, max_positions=3, decision_timeframe=base, exit_stop="FillPrice * 1.004",
                         exit_stop_time="this_close")
    if base == "1h":
        _parity([k, s], _hourly(days=40), options={"timeframe": "1h", "bar_label": "end"})
    else:
        _parity([k, s], _frame(n=300))
    coarse = AdvancedStrategy(name="c", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 4",
                              qty_type="shares", quantity=10, max_positions=3, decision_timeframe="4h", **levels)
    with pytest.raises(RustFallbackRefused, match="on a strategy clock"):
        run_backtest(coarse, _hourly(days=5), 100_000.0, {"timeframe": "1h", "bar_label": "end", "core": "rust_only"})


# ---- C26: an intraday ExitStop reading NetExp in a clock context on the test clock ----------------------------------

@pytest.mark.parametrize("family", ["subset_a_case", "excursion_case", "guard_case", "trade_context_case",
                                    "mixed_clock_case"])
def test_c26_netexp_level_in_a_clock_context_corpus(family):
    _corpus_parity(family, 5)


def test_c26_netexp_level_in_a_clock_context():
    k = AdvancedStrategy(name="k", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 6", qty_type="percent",
                         quantity=0.1, max_positions=3, decision_timeframe="1h",
                         exit_stop="FillPrice * (0.996 - 0.01 * NetExp)", exit_stop_time="intraday")
    s = AdvancedStrategy(name="s", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 4", qty_type="percent",
                         quantity=0.1, max_positions=3, decision_timeframe="1d")
    _parity([k, s], _hourly(days=40), options={"timeframe": "1h", "bar_label": "end"})


# ---- C23: MaxPerTurn 0 or less ------------------------------------------------------------------------------------

@pytest.mark.parametrize("options", [{}, {"rt_selection_mode": "turns"}, {"selector_mode": "sequential"}])
@pytest.mark.parametrize("zero", [0, -1])
def test_c23_max_per_turn_zero_admits_no_entry(options, zero):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=10, max_positions=3, max_per_turn=zero, setup_score="C / C[2]")
    b = AdvancedStrategy(name="b", side="long", entry_setup="C > C[2]", exit_rule="BarsHeld >= 2", qty_type="shares",
                         quantity=10, max_positions=3, max_per_turn=2, setup_score="C[1] / C")
    reference, _ = _parity([a, b], _frame(), options=options)
    rows = _rows(reference)
    assert not rows[0]["trades"] and len(rows[1]["trades"]) > 10


# ---- C16: QtyPrice: FillPrice with AllowMissingBar ------------------------------------------------------------------

@pytest.mark.parametrize("qty", [{"qty_type": "percent", "quantity": 0.2}, {"qty_type": "money", "quantity": 4000}])
@pytest.mark.parametrize("entry", [{}, {"entry_limit": "C * 0.995"}, {"entry_stop": "H * 1.002"}])
def test_c16_fill_price_with_allow_missing_bar(qty, entry):
    frame = _frame(n=120, symbols=("A", "B", "C"))
    rng = np.random.default_rng(5)
    frame = frame.drop([(d, s) for d, s in frame.index if s != "A" and rng.random() < 0.12])
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", max_positions=3,
                         qty_price="fill_price", allow_missing_bar=True, setup_score="C / C[2]", **qty, **entry)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2", max_positions=2,
                         qty_type="percent", quantity=0.1, allow_missing_bar=True)
    # The switch now works without a written entry time too (tests/test_user_frame.py), and Rust has no fill-priced size for an entry
    # that waited: the run goes to Python, with this reason.
    options = {"timeframe": "1d", "selector_mode": "realtest", "fee_model": "commission", "liquidate_on_end": True}
    with pytest.raises(RustFallbackRefused, match="FillPrice with AllowMissingBar"):
        run_backtest([a, b], frame, 100_000.0, {**options, "core": "rust_only"})
    rows = _rows(run_backtest([a, b], frame, 100_000.0, {**options, "core": "rust"}))
    assert rows[0]["core_path"] != "rust" and len(rows[0]["trades"]) > 20


# ---- C34: StdDev with a window longer than the run -------------------------------------------------------------

@pytest.mark.parametrize("window", [40, 41, 60])
def test_c34_stddev_window_longer_than_the_run(window):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule=f"BarsHeld >= 3 or not IsNaN(Vol{window})",
                         setup_score=f"C / C[2] + NoNan(StdDev(C, {window}), 0)", qty_type="shares", quantity=10,
                         quantity_expr=f"10 + 0 * NoNan(StdDev(C, {window}), 0)", max_positions=2)
    reference, _ = _parity([a], _frame(n=40), options={"library": {f"Vol{window}": f"StdDev(C, {window})"}})
    assert len(_rows(reference)[0]["trades"]) > 10


# ---- C32: StartDate/EndDate tokens ------------------------------------------------------------------------------

@pytest.mark.parametrize("window", [{}, {"start_date": "2024-02-01", "end_date": "2024-04-15"}])
def test_c32_start_and_end_date_tokens(window):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1] and BarDate >= __rts_startdate + 7",
                         exit_rule="BarsHeld >= 3 or BarDate >= __rts_enddate - 5", qty_type="shares", quantity=10,
                         max_positions=2, setup_score="C / C[2] + DayRef", setup_skip="BarDate == __rts_startdate + 14")
    reference, _ = _parity([a], _frame(n=120), options={"library": {"DayRef": "0 * __rts_enddate"}, **window})
    assert len(_rows(reference)[0]["trades"]) > 10


# ---- C42: calendar leaves on a Weekly clock over daily bars ---------------------------------------------------------

@pytest.mark.parametrize("setup", ["C > C[1] and DayOfWeek == 5", "C > C[1] and DateMonth != 3 and Day > 3",
                                   "C > C[1] and BarDate > 20240300 and DateYear == 2024"])
@pytest.mark.parametrize("family", ["missing_clock_case"])
def test_c42_weekly_calendar_leaves(setup, family):
    frame = _frame(n=160)
    holidays = [d for d in frame.index.get_level_values(0).unique() if d.weekday() == 4 and d.day % 3 == 0]
    frame = frame.drop(holidays, level=0)
    week = AdvancedStrategy(name="w", side="long", entry_setup=setup, exit_rule="BarsHeld >= 1 or DateMonth == 5",
                            qty_type="shares", quantity=10, max_positions=3, bar_size="weekly")
    day = AdvancedStrategy(name="d", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2",
                           qty_type="shares", quantity=5, max_positions=2)
    reference, _ = _parity([week, day], frame)
    assert len(_rows(reference)[0]["trades"]) > 3
    for seed in (0, 1, 4, 5):
        _corpus_parity(family, seed)


# ---- C12: Reduce with QtyRound --------------------------------------------------------------------------------------

@pytest.mark.parametrize("qty_round", [10, "If(C > C[2], 7, 3)"])
@pytest.mark.parametrize("options", [{"max_invested": 9_000.0}, {"max_long_net_exposure": 0.08, "exposure_mode": "weight"},
                                     {"max_invested": 9_000.0, "qty_lot_size": 4.0}])
def test_c12_reduce_with_qty_round(qty_round, options):
    """A QtyRound declaration moves Reduce's rounding after the allocation pass ([PY] realtest_reduce_qty_round_steps)."""
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=33, max_positions=3, setup_score="C / C[2]", reduce=True, qty_round=qty_round)
    b = AdvancedStrategy(name="b", side="long", entry_setup="C > C[2]", exit_rule="BarsHeld >= 2", qty_type="shares",
                         quantity=21, max_positions=3, setup_score="C[1] / C", reduce=True)
    reference, _ = _parity([a, b], _frame(), options=options)
    trades = [t for row in _rows(reference) for t in row["trades"]]
    assert len(trades) > 20 and any(t["shares"] not in (33.0, 21.0, 30.0, 20.0, 32.0) for t in trades)


@pytest.mark.parametrize("seed", [1, 2, 5])
def test_c12_reduce_with_qty_round_corpus(seed):
    _corpus_parity("reduce_case", seed)


# ---- C7: a Slippage formula reading the fill bar's H/L/C/V when every fill is at a close ----------------------------

@pytest.mark.parametrize("slippage", ["0.0005 * (H - L)", "0.01 + 0.000001 * V", "(C - O) * 0.01"])
@pytest.mark.parametrize("times", [
    {"entry_time": "this_close", "exit_time": "this_close"},
    {"entry_time": "next_close", "exit_time": "this_close"},
    {"entry_time": "this_close", "exit_time": "next_close", "exit_stop": "FillPrice * 0.98", "exit_stop_time": "this_close"},
])
def test_c7_close_only_slippage_reads_the_fill_bar(slippage, times):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=20, max_positions=2, slippage=slippage, **times)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2", qty_type="shares",
                         quantity=10, max_positions=2)
    reference, _ = _parity([a, b], _frame(n=100))
    assert len(_rows(reference)[0]["trades"]) > 20


def test_c7_close_only_slippage_on_an_intraday_clock():
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=20, max_positions=2, slippage="0.0005 * (H - L) + 0.0000001 * V",
                         entry_time="this_close", exit_time="this_close", decision_timeframe="4h")
    _parity([a], _hourly(days=30), options={"timeframe": "1h", "bar_label": "end"})


# ---- C9: a Day entry order with AllowMissingBar -------------------------------------------------------------------

@pytest.mark.parametrize("base", ["1h", "1d"])
@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("entry", [{"entry_limit": "C * 0.996"}, {"entry_stop": "H * 1.001"}])
def test_c9_day_entry_with_allow_missing_bar(base, selector, entry):
    rng = np.random.default_rng(3)
    frame = _hourly(days=20, symbols=("A", "B", "C")) if base == "1h" else _frame(n=120)
    frame = frame.drop([(d, s) for d, s in frame.index if s != "A" and rng.random() < 0.15])
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 4", qty_type="shares",
                         quantity=10, max_positions=3, entry_order_tif="day", allow_missing_bar=True, **entry)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=5, max_positions=2, entry_limit="C * 1.003", entry_order_tif="day",
                         allow_missing_bar=True, decision_timeframe="4h" if base == "1h" else None)
    options = {"timeframe": "1h", "bar_label": "end"} if base == "1h" else {}
    reference, _ = _parity([a, b], frame, options={**options, "selector_mode": selector, "entry_order_days": 3})
    assert len(_rows(reference)[0]["trades"]) > 20
    daily = AdvancedStrategy(name="d", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2", qty_type="shares",
                             quantity=10, entry_order_tif="day", allow_missing_bar=True, entry_limit="C * 0.997",
                             decision_timeframe="1d")
    if base == "1h":
        with pytest.raises(RustFallbackRefused, match="Day entry orders with AllowMissingBar on a Daily"):
            run_backtest(daily, frame, 100_000.0, {**options, "core": "rust_only"})


# ---- C12: the global directional order-price step (PRS-1) ------------------------------------------------------------

@pytest.mark.parametrize("steps", [{"price_round_step_ge1": 0.25, "price_round_step_lt1": 0.01},
                                   {"price_round_step": 0.1}, {"price_round_step_ge1": 0.03}])
@pytest.mark.parametrize("price_round", [None, 0.05])
@pytest.mark.parametrize("scale", [1.0, 0.004])
def test_c12_order_price_step(steps, price_round, scale):
    frame = _frame(n=100)
    frame[["O", "H", "L", "C"]] *= scale
    long_ = AdvancedStrategy(name="l", side="long", entry_setup="C > C[1]", entry_limit="C * 0.996",
                             exit_rule="BarsHeld >= 5", exit_stop="FillPrice * 0.985", exit_limit="FillPrice * 1.012",
                             qty_type="percent", quantity=0.1, max_positions=3, price_round=price_round)
    short = AdvancedStrategy(name="s", side="short", entry_setup="C < C[1]", entry_stop="L * 0.999",
                             exit_rule="BarsHeld >= 4", exit_stop="FillPrice * 1.015", qty_type="percent",
                             quantity=0.1, max_positions=3)
    both = AdvancedStrategy(name="b", side="long", entry_setup="C > C[2]", entry_stop="H * 1.001",
                            entry_limit="H * 1.006", exit_rule="BarsHeld >= 3", qty_type="percent", quantity=0.1,
                            max_positions=2)
    reference, _ = _parity([long_, short, both], frame, options=steps)
    assert sum(len(row["trades"]) for row in _rows(reference)) > 15


@pytest.mark.parametrize("seed", [1, 2, 5])
def test_c12_order_price_step_corpus(seed):
    _corpus_parity("price_step_case", seed)


# ---- C17: entry_order_days=0 (no working orders) -----------------------------------------------------------------

@pytest.mark.parametrize("base, clock", [("1d", None), ("1h", None), ("1h", "4h")])
@pytest.mark.parametrize("selector", ["realtest", "sequential"])
@pytest.mark.parametrize("entry", [{"entry_limit": "C * 0.995"}, {"entry_stop": "H * 1.002"},
                                   {"entry_limit": "C * 0.997", "entry_order_tif": "day"}])
def test_c17_entry_order_days_zero(base, clock, selector, entry):
    frame = _frame(n=120) if base == "1d" else _hourly(days=15)
    options = {} if base == "1d" else {"timeframe": "1h", "bar_label": "end"}
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=10, max_positions=3, decision_timeframe=clock, **entry)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2", qty_type="shares",
                         quantity=5, max_positions=2, entry_limit="C * 1.004")
    reference, _ = _parity([a, b], frame, options={**options, "selector_mode": selector, "entry_order_days": 0})
    assert len(_rows(reference)[0]["trades"]) > 10


# ---- C12: entry_order_calendar_days ------------------------------------------------------------------------------

@pytest.mark.parametrize("days, calendar", [(1, 2), (5, 2), (0, 1), (3, 1)])
@pytest.mark.parametrize("base", ["1d", "1h"])
def test_c12_entry_order_calendar_days(days, calendar, base):
    frame = _frame(n=120) if base == "1d" else _hourly(days=15)
    options = {} if base == "1d" else {"timeframe": "1h", "bar_label": "end"}
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="shares",
                         quantity=10, max_positions=3, entry_limit="C * 0.993")
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2", qty_type="shares",
                         quantity=5, max_positions=2, entry_stop="L * 0.995")
    reference, _ = _parity([a, b], frame, options={**options, "entry_order_days": days,
                                                   "entry_order_calendar_days": calendar})
    assert len(_rows(reference)[0]["trades"]) > 5


# ---- C12: setupskip_uses_prev_close_equity --------------------------------------------------------------------------

@pytest.mark.parametrize("selection", ["default", "turns"])
@pytest.mark.parametrize("skip", ["NetExp > 0.15", "NetExp < -0.1 or NetExp > 0.2"])
def test_c12_setupskip_uses_prev_close_equity(selection, skip):
    """Without exit_before_alloc (refused) the SetupSkip divisor is the previous close's equity either way ([PY]
    driver.py setupskip_eq_mtm); SetupSkip Equity reads stay refused."""
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 4", qty_type="percent",
                         quantity=0.08, max_positions=4, setup_skip=skip, setup_score="C / C[2]")
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 3", qty_type="percent",
                         quantity=0.06, max_positions=3, setup_skip=skip)
    reference, _ = _parity([a, b], _frame(n=120, symbols=("A", "B", "C", "D", "E")),
                           options={"rt_selection_mode": selection, "setupskip_uses_prev_close_equity": True})
    assert sum(len(row["trades"]) for row in _rows(reference)) > 30


# ---- C12: working_order_priority='creation' ------------------------------------------------------------------------

@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_c12_working_order_priority_creation(selector):
    """Working and new orders of one fill class fill in creation order; a working order is always older than the
    bar's new orders, so this is the default order here (the cash runs short so the order would decide)."""
    resting = AdvancedStrategy(name="r", side="long", entry_setup="C < C[1]", entry_limit="C * 1.002",
                               exit_rule="BarsHeld >= 3", qty_type="percent", quantity=0.45, max_positions=3)
    market = AdvancedStrategy(name="m", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                              qty_type="percent", quantity=0.45, max_positions=3, setup_score="C / C[2]")
    reference, _ = _parity([resting, market], _frame(n=120, symbols=("A", "B", "C", "D")),
                           options={"selector_mode": selector, "working_order_priority": "creation",
                                    "entry_order_days": 3, "allow_negative_free_cash": False})
    assert sum(len(row["trades"]) for row in _rows(reference)) > 30


# ---- C61: QtyPrice: OrderPrice with capital sizing ----------------------------------------------------------------

@pytest.mark.parametrize("capital", [{"capital_factor": 2.0}, {"fixed_sizing_capital": 20_000.0},
                                     {"capital_factor": 2.0, "max_long_net_exposure": 0.6, "exposure_mode": "weight"},
                                     {"capital_factor": 3.0, "max_invested": 150_000.0}])
@pytest.mark.parametrize("entry", [{}, {"entry_limit": "C * 0.995"}])
@pytest.mark.parametrize("qty", [("percent", 0.2), ("money", 15_000)])
def test_c61_order_price_with_capital_sizing(capital, entry, qty):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type=qty[0],
                         quantity=qty[1], max_positions=3, qty_price="order_price", setup_score="C / C[2]", **entry)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2", qty_type="percent",
                         quantity=0.1, max_positions=2)
    reference, _ = _parity([a, b], _frame(n=120, symbols=("A", "B", "C", "D")), options=capital)
    assert len(_rows(reference)[0]["trades"]) > 30


def test_c61_corpus():
    _corpus_parity("capital_case", 1)


# ---- C30: a Slippage formula reading Equity under capital sizing ----------------------------------------------------

@pytest.mark.parametrize("capital", [{"capital_factor": 2.0}, {"capital_factor": 0.5}, {"fixed_sizing_capital": 20_000.0}])
def test_c30_slippage_equity_with_capital_sizing(capital):
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3", qty_type="percent",
                         quantity=0.2, max_positions=3, slippage="0.01 + Equity * 0.0000005", setup_score="C / C[2]")
    reference, _ = _parity([a], _frame(n=120, symbols=("A", "B", "C", "D")), options=capital)
    assert len(_rows(reference)[0]["trades"]) > 30
    _corpus_parity("capital_case", 5)


# ---- batch B review fixes -------------------------------------------------------------------------------------------

def test_review3_stop_limit_anchor_rounds_its_limit_leg_as_a_limit():
    """Stop 91, limit 101, price_round_step 10: both legs execute at 100; the entry fills at the 100 open and the
    attached ExitLimit = FillPrice + 10 sells at 110 on the same bar (the limit leg rounded as a stop gave 120)."""
    frame = _c55_bars([(95, 96, 94, 95), (100, 115, 98, 112), (112, 113, 111, 112)])
    st = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1", entry_stop="91", entry_limit="101",
                          exit_limit="FillPrice + 10", exit_rule="False", qty_type="shares", quantity=10,
                          max_positions=1)
    result = run_backtest(st, frame, 100_000.0, {"timeframe": "1d", "selector_mode": "realtest", "core": "rust_only",
                                                 "price_round_step": 10, "liquidate_on_end": True})
    trades = _rows(result)[0]["trades"]
    assert [(t["entry_price"], t["exit_price"], t["exit_kind"]) for t in trades] == [(100.0, 110.0, "limit")]


def test_review4_fill_priced_carry_after_a_missing_bar_stays_refused():
    """With explicit EntryTime the AllowMissingBar carry runs; the core sized such a fill from the missing bar's
    close and dropped it ([PY] buys 100 at 89 from Tuesday's 100 close), so this form stays on Python."""
    frame = _c55_bars([(100, 100, 100, 100)] * 5)
    st = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1", entry_limit="90", exit_rule="False",
                          qty_type="shares", quantity=1, quantity_expr="C", qty_price="fill_price",
                          allow_missing_bar=True, entry_time="intraday", max_positions=1)
    with pytest.raises(RustFallbackRefused, match="FillPrice with AllowMissingBar"):
        run_backtest(st, frame, 100_000.0, {"timeframe": "1d", "selector_mode": "realtest", "core": "rust_only"})


def test_review7_start_date_uses_the_frames_rows():
    """A frame sliced to Jan 3-5 that keeps the Jan 2 level label: StartDate is Jan 3, so BarDate == StartDate signals
    on Jan 3 and buys at the Jan 4 open (102)."""
    frame = _c55_bars([(100 + k, 101 + k, 99 + k, 100 + k) for k in range(4)])
    sliced = frame.loc[pd.Timestamp("2024-01-03"):]
    assert pd.Timestamp("2024-01-02") in sliced.index.levels[0]
    st = AdvancedStrategy(name="a", side="long", entry_setup="BarDate == __rts_startdate", exit_rule="False",
                          qty_type="shares", quantity=1, max_positions=1)
    result = run_backtest(st, sliced, 100_000.0, {"timeframe": "1d", "core": "rust_only", "liquidate_on_end": True})
    trades = _rows(result)[0]["trades"]
    assert [(t["entry_date"], t["entry_price"]) for t in trades] == [(1, 102.0)]  # row 1 of the sliced frame: Jan 4


def test_review8_weekly_calendar_on_a_local_time_index_is_refused():
    frame = _c55_bars([(100, 101, 99, 100)] * 30)
    frame.index = frame.index.set_levels(frame.index.levels[0].tz_localize("Asia/Tokyo"), level=0)
    st = AdvancedStrategy(name="w", side="long", entry_setup="BarDate == 20240119", exit_rule="BarsHeld >= 1",
                          qty_type="shares", quantity=1, max_positions=1, bar_size="weekly")
    # row 37 runs a Weekly clock of a Daily test on [PY]'s legacy plan: its calendar path refuses the local index
    # (rust/sessions.py calendar_columns, integration fix 60fc3237d), no longer the core's own 1w calendar
    with pytest.raises(RustFallbackRefused, match="Weekly/Monthly clock of a Daily test with a Asia/Tokyo source index"):
        run_backtest(st, frame, 100_000.0, {"timeframe": "1d", "core": "rust_only"})


def test_review4_fill_priced_carry_turned_on_by_a_clocked_sibling_is_refused():
    """A 1h Day limit with QtyPrice: FillPrice, AllowMissingBar and no EntryTime: a 4h sibling makes the run
    clock-managed and turns this strategy's carry on after the per-strategy guard; the final state is refused."""
    frame = _hourly(days=5)
    a = AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", entry_limit="C * 0.995", exit_rule="BarsHeld >= 2",
                         qty_type="shares", quantity=1, quantity_expr="C", qty_price="fill_price",
                         allow_missing_bar=True, entry_order_tif="day", max_positions=1)
    b = AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", exit_rule="BarsHeld >= 2", qty_type="shares",
                         quantity=5, max_positions=1, decision_timeframe="4h")
    with pytest.raises(RustFallbackRefused, match="FillPrice with AllowMissingBar"):
        run_backtest([a, b], frame, 100_000.0, {"timeframe": "1h", "bar_label": "end", "selector_mode": "realtest",
                                                "core": "rust_only"})


def test_review6_qty_in_across_a_split_is_in_entry_units():
    """Buy 10, a 2:1 split, sell half (10 post-split shares) then the rest: each piece was 5 shares at entry, so
    TradeStatSum(T.QtyIn) is 10 and the skip blocks the second setup (pre-split units would give 20 and let it in)."""
    prices = [(100, 100, 100, 100)] * 2 + [(50, 50, 50, 50)] * 12
    frame = _c55_bars(prices)
    frame["split_ratio"] = [1.0, 1.0, 2.0] + [1.0] * 11
    st = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1 or BarNum == 7", exit_rule="BarsHeld >= 3",
                          exit_qty="If(ExitNum == 0, 0.5, 1)", exit_time="this_close", qty_type="shares", quantity=10,
                          max_positions=1, setup_skip="TradeStatSum(T.QtyIn) == 10")
    result = run_backtest(st, frame, 100_000.0, {"timeframe": "1d", "core": "rust_only", "selector_mode": "realtest",
                                                 "liquidate_on_end": False,
                                                 "corporate_action_policy": "raw_with_separate_actions",
                                                 "adjustment_policy": "raw"})
    trades = _rows(result)[0]["trades"]
    assert [t["shares"] for t in trades] == [10.0, 10.0]  # two pieces of the 20 post-split shares
    assert len({t["entry_date"] for t in trades}) == 1


@pytest.mark.parametrize("second_open, entries", [(90, 1), (110, 2)])
def test_entry_skip_reads_the_trade_that_closed_at_the_same_open(second_open, entries):
    """Bought at 100 on day 2 and sold at the open of day 4, where the next buy waits: a loss (90) stops that buy, a gain (110) does not."""
    p = second_open
    strategy = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1 or BarNum == 3", entry_skip="T.Profit < 0",
                                exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10, max_positions=1)
    frame = _c55_bars([(100, 100, 100, 100)] * 3 + [(p, p, p, p)] * 5)
    options = {"timeframe": "1d", "selector_mode": "realtest", "liquidate_on_end": False}
    for core in ("rust_only", "python"):
        trades = _rows(run_backtest(strategy, frame, 100_000.0, {**options, "core": core}))[0]["trades"]
        assert [t["entry_price"] for t in trades] == [100, p][:entries], core
        assert trades[0]["exit_price"] == p
