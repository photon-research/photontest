"""8b C: an exit's ExitTradeValue reads the position in its formula bar's split units, on Rust as on Python.

[PY] driver.py _trade_value_at_fill: the formula bar is the bar before an open-phase exit (else the fill bar), and
_eval_expr_fallback_ast reads the position there: Shares and PositionShares (the position's shares before the exit)
over R, FillPrice (the raw exit price) times R, R the split ratios after the formula bar up to the live units row. AAA:
10 shares bought at 100 (the bar-1 open), flat at 100, a 2:1 split at the bar-3 open (50 after, 20 shares held). A
NextOpen exit at the split bar's open reads the bar-2 units: 10 shares, an exit price of 100. The base core read the
held 20 shares unconverted for `Shares` (the red run) and refused PositionShares / FillPrice by name; both now run on
the core, exactly equal to the Python loop (bar_core="off"). The entry trade value's position reads across a split keep
their refusal (as do Extern / PositionSum items reading position prices: that check is unchanged).
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

OPTIONS = {"corporate_action_policy": "separate_actions", "liquidate_on_end": True, "allocator_mode": "realtest",
           "selector_mode": "realtest", "timeframe": "1d"}


def _frame(split=True):
    dates = pd.date_range("2025-01-06", periods=7, freq="B")
    px = [100.0, 100.0, 100.0, 50.0, 50.0, 50.0, 50.0] if split else [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0]
    rows = [dict(date=d, symbol="AAA", O=p - (0 if split else .5), H=p * 1.005, L=p * 0.995, C=p, V=1e6,
                 split_ratio=(2.0 if split and k == 3 else 1.0)) for k, (d, p) in enumerate(zip(dates, px))]
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _build(**fields):
    def build():
        spec = dict(name="s", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["AAA"],
                    entry_setup="BarNum == 1", entry_time="next_open", exit_rule="BarNum == 3")
        spec.update(fields)
        return [AdvancedStrategy(**spec)]
    return build


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _strict(build, frame):
    reference = run_backtest(build(), frame.copy(), 100_000., {**OPTIONS, "core": "python", "bar_core": "off"})
    candidate = run_backtest(build(), frame.copy(), 100_000., {**OPTIONS, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is None, fallback
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    return [(t["exit_date"], t["shares"], t["value_out"]) for t in _rows(reference)[0]["trades"]]


def _refused(build, frame, text):
    candidate = run_backtest(build(), frame.copy(), 100_000., {**OPTIONS, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is not None and text in fallback["reason"], fallback
    assert all(row.get("core_path") == "python" for row in _rows(candidate))


# (exit rule, ExitTradeValue): hand values from Python's units rule
CASES = [
    # decided at the bar-2 close, filled at the split bar's open: the bar-2 units (10 shares, 50 x 2 = 100)
    ("BarNum == 3", "Shares", (3, 20.0, 10.0)),
    ("BarNum == 3", "PositionShares", (3, 20.0, 10.0)),
    ("BarNum == 3", "FillPrice * Shares", (3, 20.0, 1_000.0)),
    ("BarNum == 3", "FillPrice", (3, 20.0, 100.0)),
    # filled at the bar after the split: its formula bar (the split bar) is in the live units
    ("BarNum == 4", "Shares", (4, 20.0, 20.0)),
    ("BarNum == 4", "FillPrice * PositionShares", (4, 20.0, 1_000.0)),
    # filled before the split
    ("BarNum == 2", "FillPrice * Shares", (2, 10.0, 1_000.0)),
]


@pytest.mark.parametrize("rule,formula,expected", CASES, ids=[f"{r} {f}" for r, f, _ in CASES])
def test_exit_trade_value_in_its_formula_bar_units(rule, formula, expected):
    assert _strict(_build(exit_rule=rule, exit_trade_value=formula), _frame()) == [expected]


def test_close_phase_exit_reads_its_fill_bar():
    # a ThisClose exit on the split bar: formula bar = fill bar = the live units (20 shares at 50)
    trades = _strict(_build(exit_rule="BarNum == 4", exit_time="this_close", exit_trade_value="FillPrice * Shares"),
                     _frame())
    assert trades == [(3, 20.0, 1_000.0)]


def test_without_a_split_the_open_exit_reads_the_bar_before():
    # rising closes: a NextOpen exit at the bar-3 open reads C of bar 2 (102), not the fill bar's
    assert _strict(_build(exit_trade_value="C + Shares"), _frame(split=False)) == [(3, 10.0, 112.0)]


def test_entry_trade_value_position_reads_keep_their_refusal():
    _refused(_build(entry_trade_value="PositionShares"), _frame(),
             "entry_trade_value reading ['position:positionshares'] across a split is not supported yet")



@pytest.mark.parametrize("formula,expected", [("Shares", 10.0), ("PositionShares", 10.0), ("FillPrice", 100.0),
                                              ("FillPrice * Shares", 1_000.0)])
def test_partial_exit_at_the_split_open_reads_the_shares_before_it(formula, expected):
    # ExitQty 50%: 10 of the 20 post-split shares leave at the split bar's open; the formula reads the 20 held before
    # the exit in the bar-2 units (10), the 50 fill at 100; the rest settles at the end (no trade value there)
    trades = _strict(_build(exit_trade_value=formula, exit_qty="0.5"), _frame())
    assert trades == [(3, 10.0, expected), (6, 10.0, 0.0)]


@pytest.mark.parametrize("formula,expected", [("Shares", 10.0), ("PositionShares", 10.0), ("FillPrice", 100.0),
                                              ("FillPrice * Shares", 1_000.0)])
def test_short_exit_at_the_split_open(formula, expected):
    assert _strict(_build(side="short", exit_trade_value=formula), _frame()) == [(3, 20.0, expected)]
