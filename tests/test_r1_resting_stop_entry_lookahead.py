"""R1: a held position's resting stop or limit (and its ExitQty) is set before the bar trades.
Its formula reads the bar's opening Cash, PosCount and PendingCount, never an intrabar entry
that fills later in the same bar. Exits attached to that new entry are still evaluated after it.
Controls change only B's bar-2 low (whether B's buy limit fills) and assert A's stop decision on
bar 2 does not move."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(strategies, *, bar_core: str, low_b: float, **opts):
    # A (AAA) is held from bar 0 at 100; B (BBB) gets a buy limit at 99 on bar 2 that fills only
    # when B's bar-2 low reaches it
    d = 4
    o, h, low, c = (np.full((d, 2), 100.0) for _ in range(4))
    h += 1.0
    low -= 0.5
    low[2, 1] = low_b
    entry_a = np.zeros((d, 2), dtype=bool)
    entry_a[0, 0] = True
    entry_b = np.zeros((d, 2), dtype=bool)
    entry_b[2, 1] = True
    mats = {"O": o, "H": h, "L": low, "C": c, "V": np.full((d, 2), 1e6),
            "is_in_universe": np.ones((d, 2), dtype=bool), "entry_a": entry_a, "entry_b": entry_b,
            "false_mat": np.zeros((d, 2), dtype=bool)}
    portfolio = compile_portfolio(strategies, mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=10_000.0, symbols=["AAA", "BBB"])
    state = run_simulation(portfolio, selector_mode="sequential",
                           options={"bar_core": bar_core, "fee_bps": 0.0, "slippage_bps": 0.0, **opts})
    assert state.core_path == ("core" if bar_core == "auto" else None)
    return [(si, t["symbol_idx"], t["entry_date"], t["exit_date"], t["exit_kind"], t["exit_price"],
             abs(float(t["shares"]))) for si, rows in enumerate(state.trades) for t in rows if t["exit_date"] <= 2]


def _holder(exit_stop: str, **kw):
    return AdvancedStrategy(name="a", side="long", entry_setup="entry_a", setup_score="1",
                            exit_rule="false_mat", exit_stop=exit_stop, max_positions=2,
                            qty_type="shares", quantity=10.0, **kw)


def _buyer(**kw):
    kw.setdefault("exit_stop", "50")
    return AdvancedStrategy(name="b", side="long", entry_setup="entry_b", setup_score="1",
                            entry_limit="99.0", exit_rule="false_mat", max_positions=2,
                            qty_type="shares", quantity=kw.pop("quantity", 10.0), **kw)




@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_held_stop_does_not_read_cash_of_a_later_intrabar_entry(bar_core):
    # cash 9,000 after A; B's limit fill for ~990 leaves ~8,010 < 8,500: with look-ahead A's stop
    # becomes 101 and A "exits" at its earlier open of 100
    strategies = [_holder("if(Cash < 8500, 101, 50)"), _buyer()]
    calm = _run(strategies, bar_core=bar_core, low_b=99.5)
    fill = _run(strategies, bar_core=bar_core, low_b=98.0)
    assert calm == []
    assert fill == calm


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_held_stop_does_not_read_poscount_of_a_later_intrabar_entry(bar_core):
    # one strategy: A held, B's limit order fills later in bar 2 (PosCount 1 -> 2)
    s = AdvancedStrategy(name="a", side="long", entry_setup="entry_a or entry_b", setup_score="1",
                         entry_limit="if(entry_b, 99.0, 0)", exit_rule="false_mat",
                         exit_stop="if(PosCount > 1, 101, 50)", max_positions=2,
                         qty_type="shares", quantity=10.0)
    # B's own stop is attached to its fill and reads PosCount 2 after it (unchanged); only A's held stop is checked
    calm = [r for r in _run([s], bar_core=bar_core, low_b=99.5) if r[1] == 0]
    fill = [r for r in _run([s], bar_core=bar_core, low_b=98.0) if r[1] == 0]
    assert calm == []
    assert fill == calm


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_held_exit_qty_does_not_read_cash_of_a_later_intrabar_entry(bar_core):
    # A's stop at 100 trades on bar 2 either way; its ExitQty must stay the opening one (all)
    strategies = [_holder("if(BarsHeld >= 2, 100, 50)", exit_qty="if(Cash < 8500, 0.5, 1)"), _buyer()]
    calm = _run(strategies, bar_core=bar_core, low_b=99.5)
    fill = _run(strategies, bar_core=bar_core, low_b=98.0)
    assert calm == [(0, 0, 0, 2, "stop", 100.0, 10.0)]
    assert fill == calm


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_attached_stop_of_the_new_entry_still_works_the_same_bar(bar_core):
    # B's own stop is attached to its bar-2 limit fill at 99 and reads the cash after that fill
    strategies = [_holder("50"), _buyer(exit_stop="if(Cash < 8500, 98.5, 50)")]
    fill = _run(strategies, bar_core=bar_core, low_b=98.0)
    assert fill == [(1, 1, 2, 2, "stop", 98.5, 10.0)]



def _one_strategy(exit_stop: str, **kw):
    # one strategy: A held from bar 0, B's limit order fills later in bar 2 (the period's entries 0 -> 1)
    return AdvancedStrategy(name="a", side="long", entry_setup="entry_a or entry_b", setup_score="1",
                            entry_limit="if(entry_b, 99.0, 0)", exit_rule="false_mat", exit_stop=exit_stop,
                            max_positions=2, qty_type="shares", quantity=10.0, **kw)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("field", ["S.Entries", "StrategyEntries", "RTEntries"])
def test_held_stop_does_not_read_period_entries_of_a_later_intrabar_entry(field, bar_core):
    # R1b: with look-ahead A's stop turns to 101 once B fills and A "exits" at its earlier open of 100
    s = _one_strategy(f"if({field} > 0, 101, 50)")
    calm = [r for r in _run([s], bar_core=bar_core, low_b=99.5) if r[1] == 0]
    fill = [r for r in _run([s], bar_core=bar_core, low_b=98.0) if r[1] == 0]
    assert calm == []
    assert fill == calm


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_held_exit_qty_does_not_read_period_entries_of_a_later_intrabar_entry(bar_core):
    # R1b: A's stop at 100 trades on bar 2 either way; its ExitQty must stay the opening one (all)
    s = _one_strategy("if(BarsHeld >= 2, 100, 50)", exit_qty="if(S.Entries > 0, 0.5, 1)")
    calm = [r for r in _run([s], bar_core=bar_core, low_b=99.5) if r[1] == 0]
    fill = [r for r in _run([s], bar_core=bar_core, low_b=98.0) if r[1] == 0]
    assert calm == [(0, 0, 0, 2, "stop", 100.0, 10.0)]
    assert fill == calm


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_attached_stop_of_the_new_entry_reads_period_entries_after_it(bar_core):
    # R1b: B's own stop is attached to its bar-2 fill at 99 and counts that entry
    s = _one_strategy("if(S.Entries > 0 and BarsHeld == 0, 98.5, 50)")
    fill = _run([s], bar_core=bar_core, low_b=98.0)
    assert fill == [(0, 1, 2, 2, "stop", 98.5, 10.0)]

def rust_strict(build, frame, options, capital=10_000.):
    """Python and the Rust core on the same run: the run stays on Rust and every trade field, exit piece, curve and
    warning is equal (compare_results kind="case"). Returns the Python result's last row."""
    from photontest.engine.run import run_backtest
    from photontest.engine.rust.compare import compare_results

    rows = lambda result: result if isinstance(result, list) else [result]
    reference = rows(run_backtest(build(), frame, capital, {**options, "core": "python"}))
    candidate = rows(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    return reference[-1]


def _rust_case(b_entry: str, **b_order):
    import pandas as pd

    def panel(symbol):
        dates = pd.bdate_range("2024-09-03", periods=8)
        return pd.DataFrame(dict(O=100., H=100.5, L=99.5, C=100., V=1000.),
                            index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
    frame = pd.concat([panel("A"), panel("B")]).sort_index()
    build = lambda: [
        AdvancedStrategy(name="a", side="long", symbols=["A"], entry_setup="BarNum == 1", exit_rule="BarsHeld >= 9",
                         exit_stop="if(Cash < 8500, 101, 50)", qty_type="shares", quantity=10.),
        AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup=b_entry, exit_rule="BarsHeld >= 9",
                         qty_type="shares", quantity=10., **b_order)]
    options = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)
    return rust_strict(build, frame, options)


def test_rust_sets_a_cash_reading_held_stop_before_a_later_intrabar_entry():
    # Wave S (P7-W): B's intrabar limit entry fills after the open phase, where A's held stop is set: on both engines
    # A's stop reads the opening Cash on B's fill bar and turns to 101 only from the next bar
    reference = _rust_case("BarNum == 3", entry_limit="99.8")
    b_entry = [t["entry_date"] for t in reference["trades"] if t["strategy"] == "b"]
    a_stop = [t["exit_date"] for t in reference["trades"] if t["strategy"] == "a" and t["exit_kind"] == "stop"]
    assert a_stop == [b_entry[0] + 1]


def test_rust_sets_a_cash_reading_held_stop_after_an_opening_entry():
    # B's market entry fills at the open, before A's level on both engines: A's stop reads the cash after it and
    # turns to 101 on B's entry bar
    reference = _rust_case("BarNum == 3")
    b_entry = [t["entry_date"] for t in reference["trades"] if t["strategy"] == "b"]
    a_stop = [t["exit_date"] for t in reference["trades"] if t["strategy"] == "a" and t["exit_kind"] == "stop"]
    assert a_stop == b_entry


def test_rust_cash_reading_stop_when_no_entry_meets_a_held_position():
    # both enter on the same bar and nothing enters later
    _rust_case("BarNum == 1")


def test_rust_sets_a_held_exit_qty_reading_rtentries_before_a_later_entry():
    # R1b: A's stop trades on row 4, where B (same strategy) enters by an intrabar limit after A's level is set: on
    # both engines A's ExitQty keeps the opening count (all)
    import pandas as pd

    def panel(symbol, k):
        dates = pd.bdate_range("2024-09-03", periods=8)
        return pd.DataFrame(dict(O=100. * k, H=100.4 * k, L=99.6 * k, C=100. * k, V=1000.),
                            index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
    frame = pd.concat([panel("A", 1.0), panel("B", 0.5)]).sort_index()
    # Wave S: both entries are limits a little under the previous close, so B's fills intrabar, after A's level
    build = lambda: [AdvancedStrategy(
        name="a", side="long", entry_setup="(BarNum == 1 and C > 75) or (BarNum == 4 and C < 75)",
        entry_limit="C * 0.999", exit_rule="BarsHeld >= 9", exit_stop="if(BarsHeld >= 3, C * 1.005, C * 0.5)",
        exit_qty="if(RTEntries > 0, 0.5, 1)", qty_type="shares", quantity=10., max_positions=2)]
    options = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)
    # 8b B: the strategy's attached exits read the opening account with their own fill on both engines
    reference = rust_strict(build, frame, options)
    a = [(t["exit_date"], abs(t["shares"])) for t in reference["trades"] if t["symbol"] == "A"]
    b_entry = [t["entry_date"] for t in reference["trades"] if t["symbol"] == "B"]
    assert a == [(b_entry[0], 10.0)]
