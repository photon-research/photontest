"""P7-W follow-ups on the Rust core, strictly against Python (the reference).

1. An ExitQty (or ExitRule) reading RTExposure on a market exit at the open divides by the previous bar's allocation:
   the bar's S.Alloc is set after the open exits ([PY] driver.py eq_base_* after _eval_open_target_exits, kernel
   _open_context after _open_exits).
2. An entry stop or limit that evaluates to exactly 0 is absent; an order whose finite legs are all 0 is a market
   order (native c_limit0_*, c_stop0_*), created, sized, filled and costed as one.
"""
from __future__ import annotations

import numpy as np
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
    return reference[-1]["trades"]


def _frame(prices):
    """``prices`` {symbol: closes}; O is the previous close, H/L 0.4% around the bar."""
    dates = pd.bdate_range("2024-09-03", periods=len(next(iter(prices.values()))))
    frames = []
    for symbol, closes in prices.items():
        c = np.asarray(closes, dtype=float)
        o = np.r_[c[0], c[:-1]]
        frames.append(pd.DataFrame(dict(O=o, H=np.maximum(o, c) * 1.004, L=np.minimum(o, c) * 0.996, C=c, V=1e6),
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


@pytest.mark.parametrize("field", ["exit_qty", "exit_rule"])
def test_open_exit_rtexposure_reads_the_previous_bar_allocation(field):
    # 50 shares at 100 from row 1; the price moves to 120 on row 2. The row-3 open exit reads RTExposure at row 2's
    # close: 6,000 over the previous bar's allocation (10,000) = 0.60, not over row 2's (11,000) = 0.545
    frame = _frame({"A": [100.] * 2 + [120.] * 6})
    if field == "exit_qty":
        fields = dict(exit_rule="BarsHeld >= 2", exit_qty="if(RTExposure > 0.58, 0.5, 1)")
    else:
        fields = dict(exit_rule="BarsHeld >= 2 and RTExposure > 0.58")
    build = lambda: [AdvancedStrategy(name="a", side="long", symbols=["A"], entry_setup="BarNum == 1",
                                      qty_type="shares", quantity=50., **fields)]
    trades = _strict(build, frame, RT)
    first = (trades[0]["exit_date"], abs(trades[0]["shares"]))
    assert first == ((3, 25.0) if field == "exit_qty" else (3, 50.0))


LEGS = {  # A's setup on row 1 (C > 75) reads the 0 leg, B's on row 4 (C < 75) a real level (the Rust core runs a
    # strategy with one price leg; stop-limit and close-time price entries are refused there)
    "limit0": (dict(entry_limit="if(C < 75, C * 0.999, 0)"), [("A", 1, "market"), ("B", 4, "limit")]),
    "stop0": (dict(entry_stop="if(C < 75, C * 1.002, 0)"), [("A", 1, "market"), ("B", 4, "stop")]),
    "limit0_gap": (dict(entry_limit="if(C < 75, C * 1.02, 0)"), [("A", 1, "market"), ("B", 4, "limit")]),
}


@pytest.mark.parametrize("name", sorted(LEGS))
@pytest.mark.parametrize("qty_type", ["shares", "percent"])
def test_an_exact_zero_entry_leg_is_a_market_order(name, qty_type):
    # the 0-leg order fills at row 1's open as a market order (open route and costs, sized at the decision close);
    # B's real level still works as a price order (limit0_gap: a limit above the open fills at the open)
    legs, expected = LEGS[name]
    frame = _frame({"A": [100., 100., 101., 102., 103., 102., 101., 100.],
                    "B": [50., 50.5, 51., 50., 49.5, 50., 50.5, 51.]})
    build = lambda: [AdvancedStrategy(
        name="a", side="long", symbols=["A", "B"], entry_setup="(BarNum == 1 and C > 75) or (BarNum == 4 and C < 75)",
        exit_rule="BarsHeld >= 2", qty_type=qty_type, quantity=10. if qty_type == "shares" else 0.2,
        max_positions=2, **legs)]
    trades = _strict(build, frame, {**RT, "slippage_bps": 3.0, "fee_model": "commission", "commission_fixed": 1.0,
                                    "entry_order_days": 3})
    assert [(t["symbol"], t["entry_date"], t["entry_kind"]) for t in trades] == expected


def test_a_zero_leg_on_a_working_order_s_symbol_does_not_replace_it():
    # B's limit (0.97 x the close) rests from row 2; on row 3 the setup reads the 0 leg, a market order, but the cell
    # already has a working order, so nothing fills at the open; the limit fills on row 4
    frame = _frame({"B": [50., 50., 50.5, 50.2, 48.0, 49.5, 50., 50.]})
    build = lambda: [AdvancedStrategy(name="a", side="long", symbols=["B"], entry_setup="BarNum == 2 or BarNum == 3",
                                      entry_limit="if(BarNum == 2, C * 0.97, 0)", exit_rule="BarsHeld >= 2",
                                      qty_type="shares", quantity=10.)]
    trades = _strict(build, frame, {**RT, "entry_order_days": 5})
    assert [(t["entry_date"], t["entry_kind"]) for t in trades] == [(4, "limit")]


def _book_levels(seed, levels):
    from tests.test_rust_core_p7c import _book

    build0, frame, options = _book(seed)

    def build():
        strategies = build0()
        for k, fields in levels.items():
            for name, value in fields.items():
                setattr(strategies[k], name, value)
        return strategies
    return build, frame, options


def test_max_symbol_exposure_does_not_count_queued_this_close_orders_in_the_re_entry_pass():
    # _book(72), MaxSymbolExposure 0.2: on row 55 the re-entry pass sizes s1's S4 against the positions and working
    # orders only; s2's ThisClose S4 order the main pass queued does not count ([PY] kernel _allocate W.symq)
    build, frame, options = _book_levels(72, {0: {"exit_stop": "FillPrice * 0.99"}, 1: {"exit_stop": "C * 1.003"},
                                              2: {"exit_stop": "C * 1.003"}})
    assert options["max_symbol_exposure"] == 0.2
    _strict(build, frame, options, capital=100_000.)


def test_re_entry_frozen_leverage_budget_holds_the_this_close_orders_it_queued():
    # _book(58) with leverage 1.5: on row 88 the re-entry pass queues s2's ThisClose S0 order and freezes s0's S2
    # limit; the frozen size's buying power holds that queued order ([PY] kernel _queued_close_reserved, 3 batches)
    build, frame, options = _book_levels(58, {
        0: {"exit_stop": "C * 1.003", "exit_limit": "FillPrice * 1.05"},
        1: {"exit_stop": "FillPrice * 0.99", "exit_limit": "FillPrice * 1.01"},
        2: {"exit_stop": "FillPrice * 0.99", "exit_limit": "FillPrice * 1.01"}})
    _strict(build, frame, {**options, "enable_leverage": True, "max_leverage": 1.5}, capital=100_000.)
