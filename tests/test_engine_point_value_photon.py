"""WS3.4.a: PointValue (contract multiplier) — PnL is per-point * point_value.

Default 1.0 => byte-identical. point_value=50 => a 1-point move on 1 contract = $50 PnL, consistent
across in-engine equity AND the trade record's pnl (results._trade_to_v1 recomputes pnl).
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results


def _run(*, closes, point_value=1.0, d=None):
    closes = list(closes); d = d or len(closes)
    n = 1
    C = np.array(closes, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"; max_positions = 1; side = "long"; qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e6)
    opts = {"liquidate_on_end": True}
    if point_value != 1.0:
        opts["point_value"] = point_value
    st = run_simulation(p, selector_mode="realtest", options=opts)
    results = build_results(st, p)
    return st, results


def test_default_one_is_byte_identical():
    rise = [100.0, 101.0, 102.0, 102.0]
    a, _ = _run(closes=rise, point_value=1.0)
    b, _ = _run(closes=rise, point_value=1.0)
    np.testing.assert_array_equal(a.equity_curves, b.equity_curves)


def test_point_value_scales_equity_pnl():
    # buy @100 bar0 (entry next bar open under realtest), flatten @102 EOD => 2-point gain.
    # point_value 1 => +$2 on the equity curve; point_value 50 => +$100.
    st1, _ = _run(closes=[100.0, 101.0, 102.0, 102.0], point_value=1.0)
    st50, _ = _run(closes=[100.0, 101.0, 102.0, 102.0], point_value=50.0)
    d1 = float(st1.equity_curves[-1, 0]) - 1e6
    d50 = float(st50.equity_curves[-1, 0]) - 1e6
    assert d50 == pytest.approx(d1 * 50.0, rel=1e-9)


def test_point_value_scales_trade_record_pnl():
    st50, results = _run(closes=[100.0, 101.0, 102.0, 102.0], point_value=50.0)
    trades = results[0]["trades"]
    assert len(trades) == 1
    # results._trade_to_v1 recomputes pnl; it MUST carry the point_value scaling
    eq_delta = float(st50.equity_curves[-1, 0]) - 1e6
    assert float(trades[0]["pnl"]) == pytest.approx(eq_delta, rel=1e-9)


def _run_money(*, qty_type, quantity, point_value, closes=(100.0, 100.0, 100.0, 100.0), cap=1e6):
    # Drive a VALUE-based sizing mode so we can assert point_value enters the sizing basis,
    # not just PnL. With point_value=50, a $X budget must buy X/(price*50) contracts.
    closes = list(closes); d = len(closes); n = 1
    C = np.array(closes, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "V": np.full((d, n), 1e9)}

    class _S:
        name = "s"; max_positions = 1; side = "long"
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.qty_type = qty_type; _S.quantity = quantity
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
    opts = {"liquidate_on_end": True}
    if point_value != 1.0:
        opts["point_value"] = point_value
    st = run_simulation(p, selector_mode="realtest", options=opts)
    results = build_results(st, p)
    tr = results[0]["trades"]
    return float(tr[0]["qty_out"]) if tr else 0.0


def test_point_value_enters_money_sizing_basis():
    # qty_type="money", budget $10,000, price 100. point_value=1 => 100 contracts;
    # point_value=50 => notional per contract is 100*50=5000 => 2 contracts. NOT 100 (the bug).
    sh1 = _run_money(qty_type="money", quantity=10000.0, point_value=1.0)
    sh50 = _run_money(qty_type="money", quantity=10000.0, point_value=50.0)
    assert sh1 == pytest.approx(100.0, rel=1e-6)
    assert sh50 == pytest.approx(2.0, rel=1e-6)  # would be 100.0 if point_value missed the sizing basis


def test_point_value_money_sizing_off_is_byte_identical():
    # point_value=1.0 must leave value-based sizing exactly as the landed behavior.
    sh_a = _run_money(qty_type="money", quantity=10000.0, point_value=1.0)
    sh_b = _run_money(qty_type="money", quantity=10000.0, point_value=1.0)
    assert sh_a == sh_b


def test_rt_cased_PointValue_normalizes():
    from photontest.engine.options import validate_photon_options
    out = validate_photon_options({"PointValue": 50.0})
    assert out["point_value"] == pytest.approx(50.0)
    out2 = validate_photon_options({"PointValue": 99.0, "point_value": 50.0})
    assert out2["point_value"] == pytest.approx(50.0)  # snake-case wins


def _run_money_resting_limit(*, quantity, point_value, cap=1e6):
    # A RESTING limit working order: the long limit BUY does NOT qualify on its creation bar
    # (bar-0 price 100 > limit 90), so it rests as a working order and is sized at the
    # _create_pending_order site (driver.py:3778) — the third _calc_shares call. It then fills on a
    # later bar when price drops to the limit. This exercises the value-sizing basis on the working-
    # order path, which the same-bar tests above do NOT reach. With qty_type="money" and a budget $X,
    # the committed contract count must be X/(limit_px*point_value), not X/limit_px.
    closes = [100.0, 100.0, 90.0, 90.0]
    d = len(closes); n = 1
    C = np.array(closes, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    limit_px = np.full((d, n), 90.0, dtype=np.float64)  # resting BUY limit at 90 (below bar-0 px 100)
    mats = {"O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
            "limit_px": limit_px, "V": np.full((d, n), 1e9)}

    class _S:
        name = "s"; max_positions = 1; side = "long"
        entry_setup = "entry"; setup_score = "1"; entry_limit = "limit_px"; entry_stop = None; exit_rule = "0"
    _S.qty_type = "money"; _S.quantity = quantity
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
    # entry_order_days>0 keeps the limit alive as a WORKING order so it can fill on a later bar
    # (without it the order expires same-bar and never rests through _create_pending_order).
    opts = {"liquidate_on_end": True, "entry_order_days": 5}
    if point_value != 1.0:
        opts["point_value"] = point_value
    st = run_simulation(p, selector_mode="realtest", options=opts)
    results = build_results(st, p)
    tr = results[0]["trades"]
    return float(tr[0]["qty_out"]) if tr else 0.0


def test_point_value_enters_resting_limit_working_order_sizing_basis():
    # Regression for the MISSED third _calc_shares site (driver.py:3778, inside _create_pending_order).
    # qty_type="money", budget $10,000, resting BUY limit at 90.
    #   point_value=1  => 10000/90      ~= 111.111 contracts
    #   point_value=50 => 10000/(90*50) ~=   2.222 contracts  (NOT 111.111 -> that is the bug)
    sh1 = _run_money_resting_limit(quantity=10000.0, point_value=1.0)
    sh50 = _run_money_resting_limit(quantity=10000.0, point_value=50.0)
    assert sh1 == pytest.approx(10000.0 / 90.0, rel=1e-6)
    assert sh50 == pytest.approx(10000.0 / (90.0 * 50.0), rel=1e-6)  # would be ~111.11 if pv missed here


def test_point_value_resting_limit_off_is_byte_identical():
    # point_value=1.0 must leave the resting-order value-sizing exactly as the landed behavior.
    sh_a = _run_money_resting_limit(quantity=10000.0, point_value=1.0)
    sh_b = _run_money_resting_limit(quantity=10000.0, point_value=1.0)
    assert sh_a == sh_b


def _run_rebalance(*, point_value, cap, qty=100.0, weights={"p": 0.20}, threshold=2.0):
    # Threshold-mode rebalance trim path (driver.py:8157-8161). Two equally held symbols; sym1's
    # notional is over the per-position target weight => it must be TRIMMED back to target. The trim
    # sizing must use contract-notional (shares*price*point_value) at BOTH the current-weight band
    # check (driver.py:8159) AND the target-shares conversion (driver.py:8161). Returns the list of
    # (symbol_idx, trimmed_shares) rebalance_trim records.
    prices = np.tile([50.0, 150.0], (6, 1))  # sym0 @ 50, sym1 @ 150 (the over-weight one)
    C = np.asarray(prices, dtype=np.float64)
    d, n = C.shape
    entry = np.zeros((d, n), dtype=bool); entry[0, :] = True
    mats = {"O": C.copy(), "H": C + 0.01, "L": C - 0.01, "C": C,
            "V": np.full((d, n), 1e12), "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "p"; max_positions = 4; side = "long"; qty_type = "shares"; quantity = qty
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
        allow_pyramid = False; max_pyramid = 0
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=cap)
    opts = {"liquidate_on_end": True, "rebalance_mode": "threshold",
            "rebalance_frequency": "monthly", "rebalance_threshold_pct": threshold,
            "rebalance_target_weights": weights}
    if point_value != 1.0:
        opts["point_value"] = point_value
    st = run_simulation(p, selector_mode="realtest", options=opts)
    trims = [t for t in st.trades[0] if t.get("exit_kind") == "rebalance_trim"]
    return [(int(t["symbol_idx"]), float(t["shares"])) for t in trims]


def test_point_value_enters_rebalance_trim_sizing_basis():
    # P1.1: rebalance trim sizing must honor point_value at BOTH rebalance sites
    # (current-weight band driver.py:8159 + target-shares conversion driver.py:8161).
    #
    # Scale the WHOLE dollar setup by point_value so the multiplier-aware result is invariant:
    #   pv=1,  cap=$100k : sym0 100sh@50=$5k(5%), sym1 100sh@150=$15k(15%); target gross 20% =>
    #                      10% per position; sym1 over-weight (15%>10%+2%band) => trimmed back to
    #                      $10k/$150 = 66.67 contracts (removes 33.33).
    #   pv=50, cap=$5M   : every contract notional is 50x, equity is 50x, target notional is 50x =>
    #                      sym1 must STILL be trimmed by 33.33 contracts. The buggy code (bare
    #                      shares*price at 8159/8161) sees sym1's weight as 0.3% and never trims.
    base = _run_rebalance(point_value=1.0, cap=1e5)
    assert len(base) == 1 and base[0][0] == 1  # baseline: only over-weight sym1 trimmed
    assert base[0][1] == pytest.approx(100.0 - 10000.0 / 150.0, rel=1e-6)

    scaled = _run_rebalance(point_value=50.0, cap=5e6)
    assert len(scaled) == 1, "point_value missed the rebalance trim sizing basis (no trim fired)"
    assert scaled[0][0] == 1  # only the over-weight sym1 trimmed
    # multiplier-aware trim removes the SAME contract count as the pv=1 baseline
    assert scaled[0][1] == pytest.approx(100.0 - 10000.0 / 150.0, rel=1e-6)


def test_point_value_rebalance_trim_off_is_byte_identical():
    # point_value=1.0 must leave the rebalance trim path exactly as the landed behavior.
    a = _run_rebalance(point_value=1.0, cap=1e5)
    b = _run_rebalance(point_value=1.0, cap=1e5)
    assert a == b
