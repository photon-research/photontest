"""543 P5-b2 cost stack: fill-price costs the Rust core refused where the Python loop runs them.

- Row 15 fee_bps (fee_model="price_impact"): the fee is part of every fill price. [PY] _compute_fill_price's fast
  path (no cost formula, fill-type bps, cost model or rounding) multiplies once by slippage_bps + fee_bps; the full
  path multiplies the fee after the slippage, the cost models and the impact model, before PriceRound.
- Row 50b impact_model "linear" / "sqrt" (+ impact_model_coef): extra bps from the fill's participation in the
  previous completed bar's volume, after the slippage model and before the fee; the fill is size-priced.
Parity is Rust (core="rust_only") == Python loop, exact; every case trades and the cost changes the trades.
A target strategy pays both, and its OpenSlip and CloseSlip formulas, by hand below.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.engine_cases import _frame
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


TARGET_COSTS = {"fee_model": "price_impact", "fee_bps": 10.0, "impact_model": "linear", "impact_model_coef": 0.1,
                "liquidate_on_end": True}


@pytest.mark.parametrize("core", ("python", "rust_only"))
@pytest.mark.parametrize("side", (1, -1))
@pytest.mark.parametrize("timing,raw,slip", (("next_open", 100.0, 0.98), ("this_close", 98.0, 1.96)))
def test_target_costs_by_hand(core, side, timing, raw, slip):
    # Every day opens at 100, closes at 98 and trades 10,000 shares. Target 100 shares, then 40, then the data end.
    # An opening fill pays OpenSlip or CloseSlip on the decision's close of 98 (1 % and 2 %), a reduction and the forced
    # sale at the last close pay Slippage (0.05). Then the impact: 0.1 x share of the volume (100 shares: 10 bps, 60: 6,
    # 40: 4), then the fee of 10 bps.
    dates = pd.bdate_range("2024-01-01", periods=6, name="date")
    frame = pd.DataFrame({"O": 100.0, "H": 100.0, "L": 98.0, "C": 98.0, "V": 10_000.0, "tq": [0.0, 100.0, 40.0, 40.0, 40.0, 40.0]},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    target = AdvancedStrategy(name="G", side="long", position_mode="target", entry_setup="", exit_rule="",
                              quantity_expr=f"{side} * tq", qty_type="shares", entry_time=timing, exit_time=timing,
                              slippage="0.05", open_slip="FillPrice * 0.01", close_slip="FillPrice * 0.02")
    row = _rows(_run([target], frame, TARGET_COSTS, core))[0]
    fills = [(f["signed_quantity"], f["execution_price"]) for f in row["target"]["fills"]]
    expected = [(side * 100.0, (raw + side * slip) * (1 + side * 0.0010) * (1 + side * 0.001)),
                (-side * 60.0, (raw - side * 0.05) * (1 - side * 0.0006) * (1 - side * 0.001)),
                (-side * 40.0, (98.0 - side * 0.05) * (1 - side * 0.0004) * (1 - side * 0.001))]
    assert [q for q, _ in fills] == [q for q, _ in expected]
    assert [px for _, px in fills] == pytest.approx([px for _, px in expected], rel=1e-12)
    assert row["equity_curve"][-1] == pytest.approx(100_000.0 - sum(q * px for q, px in expected), rel=1e-12)


@pytest.mark.parametrize("timing", ("next_open", "this_close", "next_close"))
@pytest.mark.parametrize("costs", ("fee", "impact", "slips", "all"))
def test_target_costs_are_the_same_on_both_engines(timing, costs):
    # two owners that cross in one stock, a cash clip, a lot step, a stock that lists late and one that ends early
    from tests.test_rust_target_volume import _assert_same, _panel, _run as _run_target, _target
    slips = dict(open_slip="Max(0.02, FillPrice * 0.0005)", close_slip="0.03") if costs in ("slips", "all") else {}
    strategies = [_target("weight", timing, name="t0", expr="If(C > C[3], 0.6, -0.2)", **slips),
                  _target("weight", timing, name="t1", expr="If(C > C[2], -0.1, 0.4)")]
    options = {"liquidate_on_end": True, "slippage_bps": 5.0}
    options |= {"fee_bps": 8.0} if costs in ("fee", "all") else {}
    options |= {"impact_model": "sqrt", "impact_model_coef": 0.02} if costs in ("impact", "all") else {}
    options |= {"fill_price_round_step": 0.01} if costs == "all" else {}
    loop, _ = _assert_same(strategies, _panel(), options, kernel=False)
    free = _run_target([_target("weight", timing, name=s.name, expr=s.quantity_expr) for s in strategies], _panel(),
                       {"liquidate_on_end": True, "slippage_bps": 5.0}, "python")
    assert _rows(loop)[0]["equity_curve"][-1] < _rows(free)[0]["equity_curve"][-1]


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
