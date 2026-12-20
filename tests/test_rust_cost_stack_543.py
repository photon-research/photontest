"""543 P5-b2 cost stack: fill-price costs the Rust core refused where the Python loop runs them.

- Row 15 fee_bps (fee_model="price_impact"): the fee is part of every fill price. [PY] _compute_fill_price's fast
  path (no cost formula, fill-type bps, cost model or rounding) multiplies once by slippage_bps + fee_bps; the full
  path multiplies the fee after the slippage, the cost models and the impact model, before PriceRound.
- Row 50b impact_model "linear" / "sqrt" (+ impact_model_coef): extra bps from the fill's participation in the
  previous completed bar's volume, after the slippage model and before the fee; the fill is size-priced.
Parity is Rust (core="rust_only") == Python loop, exact; every case trades and the cost changes the trades.
Target mode keeps both refused (R2.9).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.core.corpus import _frame
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _run(strategies, frame, options, core, capital=100000.):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame.copy(), capital, {**options, "core": core, "bar_core": "off"})


def _trades(result):
    rows = [row for row in _rows(result) if row.get("strategy_name") == "PORTFOLIO"] or _rows(result)
    return sorted((str(t.get("strategy") or rows[0].get("strategy_name")), t["symbol"], int(t["entry_date"]),
                   float(t["shares"]), float(t["entry_price"]), float(t["exit_price"]))
                  for t in rows[0].get("trades") or [])


def _equal_on_rust(strategies, frame, options):
    loop = _run(strategies, frame, options, "python")
    rust = _run(strategies, frame, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, report.text()
    assert _trades(loop)
    return loop


def _frame_543():
    return _frame(np.random.default_rng(54315), pd.bdate_range("2023-01-02", periods=140), 4, gaps=False,
                  nan_fields=False)


def _book(**changes):
    long = dict(name="L", side="long", entry_setup="C < C[1] and C[1] < C[2]", setup_score="-ROC(C, 3)",
                exit_rule="BarsHeld >= 3", exit_stop="Lowest(L, 8) * 0.99", exit_limit="Highest(H, 12)",
                qty_type="percent", quantity=0.2, max_positions=3, entry_time="next_open")
    short = dict(name="S", side="short", entry_setup="C > C[1] and C[1] > C[2]", setup_score="ROC(C, 3)",
                 entry_limit="C * 1.004", exit_rule="BarsHeld >= 2", qty_type="shares", quantity=50.,
                 max_positions=2)
    return [AdvancedStrategy(**{**long, **changes.get("L", {})}),
            AdvancedStrategy(**{**short, **changes.get("S", {})})]


_BASE = {"selector_mode": "realtest", "liquidate_on_end": True, "slippage_bps": 5.0}


# ---------------------------------------------------------------- row 15 fee_bps

@pytest.mark.parametrize("extra,changes", [
    ({}, {}),  # the fast path: one multiplication by slippage_bps + fee_bps
    ({"open_slip_bps": 4.0}, {}),  # a fill-type bps: the full path
    ({}, {"S": {"slippage": "0.01"}}),  # a Slippage formula (price units) on one real strategy: full path for all
    ({}, {"L": {"price_round": 0.01}}),  # a PriceRound on one real strategy: full path for all, the fee before it
    ({"fill_price_round_step": 0.05}, {}),
    ({"slippage_model": "fixed", "slippage_model_bps": 2.0}, {}),
], ids=["fast", "open_slip", "slippage_formula", "price_round", "fill_round", "fixed_model"])
def test_fee_bps_runs_on_rust_equal_to_python(extra, changes):
    options = {**_BASE, "fee_bps": 3.0, **extra}
    loop = _equal_on_rust(_book(**changes), _frame_543(), options)
    without = _run(_book(**changes), _frame_543(), {**options, "fee_bps": 0.0}, "python")
    assert _trades(loop) != _trades(without)


def test_fee_bps_tracker_takes_the_full_path_beside_fast_real_strategies():
    # E.4: a real strategy's fast path reads the real strategies' declarations only; the tracker's own Slippage
    # formula moves the tracker (and only it) to the full path
    book = _book() + [AdvancedStrategy(name="T", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                                       qty_type="shares", quantity=20., max_positions=2, entry_time="next_open",
                                       slippage="0.02", is_tracker=True)]
    _equal_on_rust(book, _frame_543(), {**_BASE, "fee_bps": 2.5})


def test_fee_bps_with_a_target_strategy_stays_refused_on_rust():
    target = AdvancedStrategy(name="G", side="long", position_mode="target", entry_setup="", exit_rule="",
                              quantity_expr="If(C > C[5], 40, 0)", qty_type="shares", entry_time="next_open",
                              exit_time="next_open")
    with pytest.raises(RustFallbackRefused, match="target mode: fee_bps"):
        _run([target], _frame_543(), {**_BASE, "fee_bps": 3.0}, "rust_only")


# ---------------------------------------------------------------- row 50b impact_model

@pytest.mark.parametrize("model,coef", [("linear", 1.0), ("linear", 0.1), ("sqrt", 0.1), ("sqrt", 1.0)])
def test_impact_model_runs_on_rust_equal_to_python(model, coef):
    options = {**_BASE, "impact_model": model, "impact_model_coef": coef}
    loop = _equal_on_rust(_book(), _frame_543(), options)
    without = _run(_book(), _frame_543(), {**options, "impact_model": "none"}, "python")
    assert _trades(loop) != _trades(without)


def test_impact_model_with_the_fee_and_a_fixed_model_keeps_the_python_order():
    # slippage, then the fixed model, then the impact model, then the fee (full path), then PriceRound
    options = {**_BASE, "impact_model": "sqrt", "impact_model_coef": 0.5, "fee_bps": 2.0,
               "slippage_model": "fixed", "slippage_model_bps": 1.5}
    _equal_on_rust(_book(L={"price_round": 0.01}), _frame_543(), options)


def test_impact_model_with_fill_priced_quantity_and_zero_coef_stay_refused_on_rust():
    book = _book(S={"qty_price": "fill_price"})
    with pytest.raises(RustFallbackRefused, match="impact_model with QtyPrice: FillPrice"):
        _run(book, _frame_543(), {**_BASE, "impact_model": "linear", "impact_model_coef": 1.0}, "rust_only")
    with pytest.raises(RustFallbackRefused, match="impact_model with impact_model_coef 0"):
        _run(_book(), _frame_543(), {**_BASE, "impact_model": "linear", "impact_model_coef": 0.0}, "rust_only")


# ---------------------------------------------------------------- delisting payout under size-priced costs

@pytest.mark.parametrize("costs", [
    {"impact_model": "linear", "impact_model_coef": 1.0, "slippage_bps": 10.0},
    {"impact_model": "sqrt", "impact_model_coef": 0.5, "fee_bps": 5.0},
    {"slippage_model": "sqrt_impact", "slippage_model_coef": 0.1, "fee_bps": 5.0},
    {"fee_bps": 5.0, "slippage_bps": 10.0},  # not size-priced: the payout already kept its price
], ids=["impact_linear", "impact_sqrt_fee", "sqrt_impact_fee", "fee_only"])
@pytest.mark.parametrize("delist_date", ["2024-01-10", "2024-01-11"], ids=["on_last_bar", "after_last_bar"])
@pytest.mark.parametrize("price", [3.0, 0.0])
def test_delisting_payout_keeps_its_price_under_fill_price_costs(costs, delist_date, price):
    # Rust-only (KNOWN_BUGS Delist-Price-1: the Python loop ignores delist_price, so there is no Python payout to
    # compare): a known delisting's cash payout books at its declared price with no slippage, fee, impact or rounding,
    # as without costs (tests/test_rust_delist_price.py); the size-priced path used to price it again with its size
    from tests.test_rust_delist_price import _frame as delist_frame

    import photontest as pt

    strategy = pt.AdvancedStrategy(name="S", side="long", qty_type="shares", quantity=100, max_positions=1,
                                   entry_setup="Year == 2024 and Month == 1 and Day == 5", exit_rule="0",
                                   entry_time="next_open", symbols=["ABC"])
    facts = {"ABC": {"delist_date": delist_date, "delist_price": price}}
    result = pt.run_backtest_advanced_fast(strategy, delist_frame(), initial_capital=100_000, options={
        **costs, "core": "rust_only", "instrument_metadata_by_symbol": facts})
    assert result["core_path"] == "rust"
    (trade,) = result["trades"]
    assert trade["entry_price"] > 20.0  # the entry paid its costs
    assert str(result["bar_dates"][trade["exit_date"]].date()) == delist_date
    assert trade["exit_price"] == price and trade["raw_exit_price"] == price
    assert result["final_equity"] == pytest.approx(100_000 - 100 * trade["entry_price"] + 100 * price
                                                   - trade["entry_commission"] - trade["exit_commission"], abs=1e-6)
