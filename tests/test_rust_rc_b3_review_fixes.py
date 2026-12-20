"""Review of rc_b3_int (static claims on the sequential selector): each case runs on the Python loop (bar_core="off")
and on the Rust core, and the two must agree exactly; a shape the core cannot match keeps a named refusal and its
Python fallback equals the Python loop.

- A Quantity formula reading Cash under the sequential selector: [PY] _fill_one_entry evaluates Quantity at each fill
  with the cash left after the bar's earlier fills; the core evaluated it at allocation (red: 2 of 74 trade events
  matched). Refused by name, as QtyType fraction already is; the RealTest selector freezes it at allocation on both
  cores and stays on Rust.
- Volume spill beside money caps: an exact 0 entry leg makes a market order, whose spilled remainder the core
  reserved at the order's anchor and Python at the position's fill price. The core refuses it by name at run time.
"""
from __future__ import annotations

import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.test_rust_core_refused_entries import _frame, _options, _rows

pytest.importorskip("photon_rust_core")


def _cash_quantity(**fields):
    def build():
        spec = dict(name="a", side="long", entry_setup="C > C[1] or C < C[2]", setup_score="ROC(C, 2)",
                    exit_rule="BarsHeld >= 2", qty_type="shares", quantity=1., quantity_expr="IIF(Cash >= 9000, 20, 0)",
                    max_positions=4)
        spec.update(fields)
        return [AdvancedStrategy(**spec)]
    return build


@pytest.mark.parametrize("fields", [{}, {"entry_limit": "C * 1.01"}], ids=["market", "limit"])
def test_sequential_quantity_reading_cash_is_refused(fields):
    # a first fill of the bar takes the cash under 9000: Python sizes the bar's later fills at 0 shares
    build, frame = _cash_quantity(**fields), _frame(11, n_sym=5)
    options = _options("sequential", "1d", include_refused_entries=True)
    reference = _rows(run_backtest(build(), frame, 10_000., {**options, "core": "python", "bar_core": "off"}))
    candidate = _rows(run_backtest(build(), frame, 10_000., {**options, "core": "rust", "bar_core": "off"}))
    fallback = next((row["core_fallback"] for row in candidate if row.get("core_fallback")), None)
    assert fallback is not None and "a Quantity formula reading Cash with the sequential selector" in fallback["reason"]
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_realtest_quantity_reading_cash_stays_on_rust():
    build, frame = _cash_quantity(), _frame(11, n_sym=5)
    options = _options("realtest", "1d", include_refused_entries=True)
    reference = _rows(run_backtest(build(), frame, 10_000., {**options, "core": "python", "bar_core": "off"}))
    candidate = _rows(run_backtest(build(), frame, 10_000., {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


# --- volume spill: a market remainder beside money caps, from an exact 0 entry leg ---------------------------------
# [PY] _entry_order_price reads an exact 0 leg as absent, so the order is a market order, and _reserved_order_values
# reserves its spilled remainder at the position's fill price; the core reserves it at the order's anchor. spec.py
# refuses only strategies without entry legs (red: Rust filled y's 80 shares, Python refused them on max_invested).

@pytest.mark.parametrize("leg", ["0", "If(C > 0, 0, C * 0.99)"], ids=["constant", "formula"])
def test_spill_remainder_of_a_zero_leg_market_entry_beside_money_caps_is_refused(leg):
    import photontest.engine.run as run_module
    from tests.test_rust_parity_p3_fill_pre_fee import CAPITAL, RT, _frame as _priced, _strategy as _priced_strategy

    frame = _priced(n=30, symbols=("A", "B"), seed=19)
    frame.loc[(slice(None), "A"), "V"] = 500.0  # 10 % participation: 50 shares a bar, the rest spills

    def build():
        # x spills over four bars; y enters while its remainder is reserved, near the max_invested limit
        x = _priced_strategy(symbols=["A"], setup="BarNum == 2", exit_rule="BarsHeld >= 12", entry_limit=leg,
                             quantity=200.0, slippage="if(IsExit, 0.002, 0.1) * FillPrice")
        y = AdvancedStrategy(name="y", side="long", symbols=["B"], entry_setup="BarNum == 4", entry_stop="C * 0.5",
                             exit_rule="BarsHeld >= 5", qty_type="shares", quantity=80.0,
                             slippage="if(IsExit, 0.002, 0.004) * FillPrice")
        return [x, y]

    options = {**RT, "max_volume_participation": 0.1, "volume_overflow": "spill", "max_invested": 25_000.0,
               "rt_fillprice_pre_fee": False, "include_refused_entries": True}
    options["bar_core"] = "off"  # the fallback runs the Python loop too
    reference = run_module.run_backtest(build(), frame.copy(), CAPITAL, {**options, "core": "python"})
    candidate = run_module.run_backtest(build(), frame.copy(), CAPITAL, {**options, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is not None and "an exact 0 entry leg" in fallback["reason"], fallback
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    assert any(row.get("cap_name") == "max_invested" for row in _rows(reference)[-1]["refused_entries"])
