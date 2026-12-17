"""P7-W: Wave S level timing on the Rust core, strictly against Python.

A resting intraday ExitStop/ExitLimit level and its ExitQty are set when the order exists, on the live account: a
held position's (or one filled in the open phase) at the end of the open phase, before the bar's first intrabar or
close entry fill; an exit attached to an entry that fills mid-bar right after that fill, so it sees its own fill and
never a later one (8b B: when its strategy's levels read the account, on the opening account with only its own fill,
not the intrabar fills before it). Each case has an entry that fills after the level is
set, so a core that evaluates the levels after all of the bar's fills trades differently.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

RT = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options, capital=10_000.0):
    reference = _rows(run_backtest(build(), frame, capital, {**options, "core": "python"}))
    candidate = _rows(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    return [(t.get("strategy"), t["symbol"], t["entry_date"], t["exit_date"], t["exit_kind"], abs(t["shares"]))
            for t in reference[-1]["trades"]]


def _frame(prices=(("A", 100.0), ("B", 50.0)), lows=None):
    """Flat bars (O = C = price, H/L 0.4% away); ``lows`` {(symbol, row): low} moves a bar's low."""
    dates = pd.bdate_range("2024-09-03", periods=8)
    frames = []
    for symbol, k in prices:
        f = pd.DataFrame(dict(O=k, H=k * 1.004, L=k * 0.996, C=k, V=1e6),
                         index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
        for (s, row), low in (lows or {}).items():
            if s == symbol:
                f.iloc[row, f.columns.get_loc("L")] = k * low
        frames.append(f)
    return pd.concat(frames).sort_index()


def _held(exit_stop="50", **kw):
    # A holds 10 A from row 1 (cash 9,000 after it)
    return AdvancedStrategy(name="a", side="long", symbols=["A"], entry_setup="BarNum == 1", exit_rule="BarsHeld >= 9",
                            exit_stop=exit_stop, qty_type="shares", quantity=10., **kw)


def _a(trades):
    return sorted((t[1], t[2], t[3], t[4]) for t in trades if t[1] == "A")


LATER = {"limit": dict(entry_limit="C * 0.999"), "stop": dict(entry_stop="C * 1.002")}  # both fill intrabar


@pytest.mark.parametrize("later", sorted(LATER))
def test_held_cash_stop_is_set_before_a_later_entry_fills(later):
    # B's row-3 fill takes the cash from 9,000 to 8,500; A's stop reads the cash after the open phase and stays at 50
    # on row 3; it turns to 101 and exits at the open from row 4
    build = lambda: [_held("if(Cash < 8700, C * 1.01, 50)"),
                     AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup="BarNum == 3",
                                      exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10., **LATER[later])]
    assert _a(_strict(build, _frame(), RT)) == [("A", 1, 4, "stop")]


@pytest.mark.parametrize("allocator", ["realtest", "sequential"])
def test_held_cash_stop_is_set_before_a_close_entry_fills(allocator):
    # a control: B's NextClose entry fills at row 3's close, after A's level was set (and after the intrabar exits)
    build = lambda: [_held("if(Cash < 8700, C * 1.01, 50)"),
                     AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup="BarNum == 3",
                                      exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10.,
                                      entry_time="next_close")]
    assert _a(_strict(build, _frame(), {**RT, "allocator_mode": allocator})) == [("A", 1, 4, "stop")]


def test_an_open_entry_is_seen_by_a_held_level():
    # the open phase comes before every level: B's market entry at row 3's open moves A's held stop that bar
    build = lambda: [_held("if(Cash < 8700, C * 1.01, 50)"),
                     AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup="BarNum == 3",
                                      exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10.)]
    assert _a(_strict(build, _frame(), RT)) == [("A", 1, 3, "stop")]


def test_an_open_entry_s_attached_stop_does_not_see_a_later_intrabar_entry():
    # finding 5: A buys at the open of row 3 (cash 9,000), B's limit fills later in the bar (8,500): A's attached
    # stop is set after the open phase and stays at 50 on row 3
    build = lambda: [
        AdvancedStrategy(name="a", side="long", symbols=["A"], entry_setup="BarNum == 3", exit_rule="BarsHeld >= 9",
                         exit_stop="if(Cash < 8700, C * 1.01, 50)", qty_type="shares", quantity=10.),
        AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup="BarNum == 3", entry_limit="C * 0.999",
                         exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10.)]
    assert _a(_strict(build, _frame(), RT)) == [("A", 3, 4, "stop")]


def _two_limits(entry_setup, **kw):
    # one strategy on A (100) and B (50); an attached stop above the price exits through its entry the same bar
    return lambda: [AdvancedStrategy(
        name="x", side="long", symbols=["A", "B"], entry_setup=entry_setup, setup_score="C", exit_rule="BarsHeld >= 9",
        exit_stop="if(Cash < 8700, C * 1.01, C * 0.5)", qty_type="shares", quantity=10., max_positions=2, **kw)]


def test_attached_cash_stops_see_only_their_own_fill_on_the_opening_account():
    # two new buy limits on row 3 that both fill intrabar: A's (score 100) fills first. 8b B: each attached stop reads
    # the opening account with only its own fill (A 9,001, B 9,500.5, not the 8,501.5 after both), so neither exits
    # through its entry; on row 4 both held levels read 8,501.5 and stop out
    trades = _strict(_two_limits("BarNum == 3", entry_limit="C * 0.999"), _frame(), RT)
    assert sorted(t[1:5] for t in trades) == [("A", 3, 4, "stop"), ("B", 3, 4, "stop")]


def test_a_working_order_fills_before_a_new_one():
    # B's limit rests from row 2 (row 2's low misses it) and fills on row 3 before A's new limit (working orders
    # first). 8b B: each attached stop reads the opening account with only its own fill (B 9,501, A 9,002, not the
    # 8,503 after both), so neither exits on row 3; on row 4 both held levels read 8,503 and stop out
    build = _two_limits("(BarNum == 2 and C < 75) or (BarNum == 3 and C > 75)", entry_limit="C * 0.998")
    trades = _strict(build, _frame(lows={("B", 2): 0.999}), {**RT, "entry_order_days": 3})
    assert sorted(t[1:5] for t in trades) == [("A", 3, 4, "stop"), ("B", 3, 4, "stop")]


QTY = {
    # (ExitQty, the later entry is A's own strategy (True) or strategy b)
    "rtentries": ("if(RTEntries > 0, 0.5, 1)", True),
    "extern_rtentries": ("if(Extern(@b, RTEntries) > 0, 0.5, 1)", False),
    "rtexposure": ("if(RTExposure > 0.12, 0.5, 1)", True),
    "combined_rtexposure": ("if(Extern(@combined, RTExposure) > 0.12, 0.5, 1)", False),
    "cash": ("if(Cash < 8700, 0.5, 1)", False),
}


@pytest.mark.parametrize("name", sorted(QTY))
@pytest.mark.parametrize("later", sorted(LATER))
def test_held_exit_qty_is_set_before_a_later_entry_fills(name, later):
    # A's stop trades on row 4 either way; a later entry on row 4 (B, half A's price: entries 0 -> 1, exposure
    # 0.10 -> 0.15, cash 9,000 -> 8,500) must not move its ExitQty (all)
    qty, same = QTY[name]
    stop = "if(BarsHeld >= 3, C * 1.005, C * 0.5)"
    if same:
        build = lambda: [AdvancedStrategy(
            name="a", side="long", symbols=["A", "B"], entry_setup="(BarNum == 1 and C > 75) or (BarNum == 4 and C < 75)",
            exit_rule="BarsHeld >= 9", exit_stop=stop, exit_qty=qty, qty_type="shares", quantity=10., max_positions=2,
            **LATER[later])]
    else:
        build = lambda: [
            AdvancedStrategy(name="a", side="long", symbols=["A"], entry_setup="BarNum == 1", exit_rule="BarsHeld >= 9",
                             exit_stop=stop, exit_qty=qty, qty_type="shares", quantity=10.),
            AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup="BarNum == 4", exit_rule="BarsHeld >= 9",
                             qty_type="shares", quantity=10., **LATER[later])]
    trades = _strict(build, _frame(), RT)
    assert [(t[2], t[3], t[5]) for t in trades if t[1] == "A"] == [(1, 4, 10.0)]


def test_attached_exit_qty_counts_its_own_entry():
    # an exit attached to an intrabar entry is set after that fill: RTEntries is 1 there and it exits half
    build = lambda: [AdvancedStrategy(
        name="x", side="long", symbols=["A"], entry_setup="BarNum == 3", entry_limit="C * 0.999",
        exit_rule="BarsHeld >= 9", exit_stop="C * 1.01", exit_qty="if(RTEntries > 0, 0.5, 1)",
        qty_type="shares", quantity=10.)]
    trades = _strict(build, _frame(prices=(("A", 100.0),)), RT)
    assert (trades[0][2], trades[0][3], trades[0][5]) == (3, 3, 5.0)


def test_separate_cash_reads_only_its_own_account():
    # separate strategy cash (5,000 each): A's later limit on C moves A's Cash after the open phase (4,000.1 ->
    # 3,401.1): the held A stop keeps 4,000.1 on row 3, C's attached stop reads 3,401.1 and exits through its entry;
    # B's fill moves neither
    build = lambda: [
        AdvancedStrategy(name="a", side="long", symbols=["A", "C"],
                         entry_setup="(BarNum == 1 and C > 75) or (BarNum == 3 and C < 75)", entry_limit="C * 0.999",
                         exit_rule="BarsHeld >= 9", exit_stop="if(Cash < 3700, C * 1.01, C * 0.5)", qty_type="shares",
                         quantity=10., max_positions=2),
        AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup="BarNum == 3", entry_limit="C * 0.999",
                         exit_rule="BarsHeld >= 9", qty_type="shares", quantity=10.)]
    frame = _frame(prices=(("A", 100.0), ("B", 50.0), ("C", 60.0)))
    trades = _strict(build, frame, {**RT, "shared_cash": False})
    assert sorted(t[1:5] for t in trades if t[0] == "a") == [("A", 1, 7, "eod"), ("C", 3, 3, "stop")]
