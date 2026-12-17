"""Parity and fallback checks for the static Percent sizing batch."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN

import numpy as np
import pytest

from photontest.engine.driver_entry_semantics import resolve_scheduled_order_price_anchor
from photontest.engine.driver_fill_math import calc_shares
from photontest.engine.static_percent_sizing import (
    _size_candidates,
    size_static_percent_candidates,
)


def _inputs(**changes):
    values = dict(
        strategy_indices=np.array([0], dtype=np.int32),
        symbol_indices=np.array([0], dtype=np.int32),
        execution_prices=np.array([10.0]),
        stop_prices=np.array([np.nan]),
        limit_prices=np.array([np.nan]),
        order_bar_prices=np.array([10.0]),
        price_round_steps=np.array([0.0]),
        quantities=np.array([0.1]),
        qty_round_steps=np.array([0.0]),
        qty_round_explicit=np.array([False]),
        eligible_strategies=np.array([True]),
        equity_base=np.array([1000.0]),
        cash_base=np.array([1000.0]),
        sides=np.array([1], dtype=np.int32),
        global_round_mode=0,
        lot_size=0.0,
        qty_min=0.0,
        point_value=1.0,
    )
    values.update(changes)
    return values


def _scalar_size(values, k=0):
    si = int(values["strategy_indices"][k])
    j = int(values["symbol_indices"][k])
    side = int(values["sides"][si])
    px = float(values["execution_prices"][j])
    anchor = resolve_scheduled_order_price_anchor(
        entry_limit_price=float(values["limit_prices"][k]),
        entry_stop_price=float(values["stop_prices"][k]),
        order_bar_price=float(values["order_bar_prices"][k]),
        fallback_price=px,
        side=side,
        price_round_step_ge1=0.0,
        price_round_step_lt1=0.0,
    )
    q = float(values["quantities"][k])
    eq = float(values["equity_base"][si])
    cash = float(values["cash_base"][si])
    pv = float(values["point_value"])
    step = float(values["qty_round_steps"][k])
    step = float(values["lot_size"]) if values["lot_size"] > 0.0 else step
    sh = calc_shares("Percent", q, price=anchor, equity_base=eq, cash_base=cash,
                       point_value=pv)
    if side > 0 and np.isfinite(cash):
        sh = min(sh, cash / (px * pv))
    before = sh
    mode = 0 if values["qty_round_explicit"][k] else values["global_round_mode"]
    if step > 0.0:
        decimal_step = Decimal(str(step))
        units = Decimal(str(before)) / decimal_step
        rounding = (ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN)[mode]
        sh = float(units.to_integral_value(rounding=rounding) * decimal_step)
        if mode in (1, 2) and side > 0 and np.isfinite(cash) and sh * px * pv > cash:
            sh = float(units.to_integral_value(rounding=ROUND_FLOOR) * decimal_step)
    if values["qty_min"] > 0.0 and sh < values["qty_min"]:
        sh = 0.0
    return anchor, sh


@pytest.mark.parametrize(
    "changes",
    [
        {},
        dict(limit_prices=np.array([11.0]), stop_prices=np.array([12.0])),
        dict(stop_prices=np.array([9.0]), order_bar_prices=np.array([7.0])),
        dict(order_bar_prices=np.array([np.nan])),
        dict(order_bar_prices=np.array([0.0])),
        dict(quantities=np.array([0.0])),
        dict(quantities=np.array([-0.2])),
        dict(equity_base=np.array([0.0])),
        dict(equity_base=np.array([-100.0])),
        dict(cash_base=np.array([-5.0])),
        dict(cash_base=np.array([np.inf])),
        dict(cash_base=np.array([-np.inf])),
        dict(sides=np.array([-1], dtype=np.int32)),
        dict(limit_prices=np.array([np.inf]), stop_prices=np.array([9.0])),
        dict(equity_base=np.array([981.0]), qty_round_steps=np.array([0.7])),
        dict(equity_base=np.array([981.0]), qty_round_steps=np.array([0.7]), global_round_mode=1),
        dict(equity_base=np.array([981.0]), qty_round_steps=np.array([0.7]), global_round_mode=2),
        dict(equity_base=np.array([981.0]), qty_round_steps=np.array([0.7]),
             qty_round_explicit=np.array([True]), global_round_mode=1),
        dict(equity_base=np.array([981.0]), qty_round_steps=np.array([0.7]),
             lot_size=2.0, global_round_mode=2),
        dict(equity_base=np.array([1000.0]), cash_base=np.array([13.0]),
             qty_round_steps=np.array([1.0]), global_round_mode=1),
        dict(equity_base=np.array([1000.0]), cash_base=np.array([13.0]),
             qty_round_steps=np.array([1.0]), global_round_mode=2),
        dict(equity_base=np.array([1000.0]), cash_base=np.array([13.0]),
             qty_round_steps=np.array([1.0]), sides=np.array([-1], dtype=np.int32)),
        dict(order_bar_prices=np.array([8.0]), execution_prices=np.array([12.0])),
        dict(qty_round_steps=np.array([3.0]), qty_min=9.0),
        dict(point_value=5.0, cash_base=np.array([13.0])),
    ],
)
def test_static_percent_matches_scalar_share_arithmetic(changes):
    values = _inputs(**changes)
    anchors, shares, supported = size_static_percent_candidates(**values)
    assert supported[0, 0]
    expected_anchor, expected_shares = _scalar_size(values)
    assert anchors[0, 0] == expected_anchor
    assert shares[0, 0] == expected_shares


def test_mixed_candidates_use_indexed_results_and_local_fallback():
    values = _inputs(
        strategy_indices=np.array([0, 0, 1, 1], dtype=np.int32),
        symbol_indices=np.array([0, 1, 0, 1], dtype=np.int32),
        execution_prices=np.array([10.0, 20.0]),
        stop_prices=np.array([np.nan, np.nan, np.nan, np.nan]),
        limit_prices=np.array([np.nan, np.nan, np.nan, np.nan]),
        order_bar_prices=np.array([10.0, 19.0, 10.0, 20.0]),
        price_round_steps=np.array([0.0, 0.1, 0.0, 0.0]),
        quantities=np.array([0.1, 0.1, 0.2, 0.2]),
        qty_round_steps=np.array([0.0, 0.0, 0.0, -1.0]),
        qty_round_explicit=np.array([False, False, False, True]),
        eligible_strategies=np.array([True, False]),
        equity_base=np.array([1000.0, 1000.0]),
        cash_base=np.array([1000.0, 1000.0]),
        sides=np.array([1, 1], dtype=np.int32),
    )
    anchors, shares, supported = size_static_percent_candidates(**values)
    assert supported.tolist() == [[True, False], [False, False]]
    assert anchors[0, 0] == 10.0
    assert shares[0, 0] == 10.0
    assert np.isnan(shares[0, 1])


@pytest.mark.parametrize("changes", [
    dict(execution_prices=np.array([0.0])),
    dict(limit_prices=np.array([0.0])),
    dict(price_round_steps=np.array([0.1])),
    dict(qty_round_steps=np.array([-1.0])),
    dict(qty_round_steps=np.array([np.nan])),
    dict(equity_base=np.array([np.nan])),
    dict(cash_base=np.array([np.nan])),
    dict(point_value=0.0),
    # A3c: a NaN or infinite Quantity goes to the normal sizing, which sizes it as 0 shares (as this batch did
    # before) and reports the refusal as qty_nonfinite.
    dict(quantities=np.array([np.nan])),
    dict(quantities=np.array([np.inf])),
])
def test_unsupported_numeric_inputs_fall_back(changes):
    _, _, supported = size_static_percent_candidates(**_inputs(**changes))
    assert not supported[0, 0]


def test_no_candidates_returns_without_numba_compilation():
    was_compiled = len(_size_candidates.signatures)
    values = _inputs(
        strategy_indices=np.empty(0, dtype=np.int32),
        symbol_indices=np.empty(0, dtype=np.int32),
    )
    anchors, shares, supported = size_static_percent_candidates(**values)
    assert anchors.shape == shares.shape == supported.shape == (0, 0)
    assert not supported.any()
    assert len(_size_candidates.signatures) == was_compiled


def test_realtest_callback_uses_static_batch_and_preserves_mixed_fallback(monkeypatch):
    from photontest.engine import driver
    from photontest.engine.compiler import compile_portfolio

    class Percent:
        name = "percent"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.1
        qty_round = "0.7"
        entry_setup = "sig_percent > 0"
        setup_score = "1"
        entry_time = "next_open"
        exit_rule = "0"

    class Shares(Percent):
        name = "shares"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "sig_shares > 0"

    px = np.full((3, 2), 10.0)
    mats = {
        "O": px, "H": px, "L": px, "C": px, "V": np.ones_like(px),
        "is_in_universe": np.ones_like(px, dtype=bool),
        "sig_percent": np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        "sig_shares": np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
    }
    options = {
        "bar_core": "off",  # observes the loop's own sizing callbacks
        "use_prev_bar_for_entries": False,
        "start_idx": 0,
        "working_orders_mode": "creation_time",
        "qty_round_mode": "ceil",
    }
    portfolio = compile_portfolio([Percent(), Shares()], mats, options, initial_capital=1000.0)
    original = driver.size_static_percent_candidates
    calls = []

    def observed(**kwargs):
        result = original(**kwargs)
        calls.append(int(np.count_nonzero(result[2])))
        return result

    monkeypatch.setattr(driver, "size_static_percent_candidates", observed)
    batched = driver.run_simulation(portfolio, selector_mode="realtest", options=options)
    assert sum(calls) > 0

    def unsupported(**kwargs):
        anchor, shares, mask = original(**kwargs)
        return anchor, shares, np.zeros_like(mask)

    monkeypatch.setattr(driver, "size_static_percent_candidates", unsupported)
    scalar = driver.run_simulation(portfolio, selector_mode="realtest", options=options)
    np.testing.assert_array_equal(batched.active, scalar.active)
    np.testing.assert_array_equal(batched.shares, scalar.shares)
    np.testing.assert_array_equal(batched.cash, scalar.cash)
    assert batched.shares[0, 0] == pytest.approx(9.8)

    def zero_sizing(**kwargs):
        anchor, shares, mask = original(**kwargs)
        return anchor, np.zeros_like(shares), mask

    monkeypatch.setattr(driver, "size_static_percent_candidates", zero_sizing)
    zeroed = driver.run_simulation(portfolio, selector_mode="realtest", options=options)
    assert not bool(zeroed.active[0, 0])
    assert bool(zeroed.active[1, 1])


def test_realtest_nonzero_price_round_tie_uses_scalar_callback(monkeypatch):
    from photontest.engine import driver
    from photontest.engine.compiler import compile_portfolio

    class RoundedPercent:
        name = "rounded_percent"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 0.1
        entry_setup = "entry > 0"
        setup_score = "1"
        entry_time = "next_open"
        entry_limit = "limit_px"
        price_round = "0.1"
        exit_rule = "0"

    px = np.full((3, 1), 11.0)
    mats = {
        "O": px, "H": px, "L": px, "C": px, "V": np.ones_like(px),
        "is_in_universe": np.ones_like(px, dtype=bool),
        "entry": np.array([[1.0], [0.0], [0.0]]),
        "limit_px": np.full((3, 1), 10.05),
    }
    options = {
        "bar_core": "off",  # observes the loop's own sizing callbacks
        "use_prev_bar_for_entries": False,
        "start_idx": 0,
        "working_orders_mode": "creation_time",
        "entry_order_days": 3,
    }
    portfolio = compile_portfolio([RoundedPercent()], mats, options, initial_capital=1000.0)
    original = driver.size_static_percent_candidates
    observed_support = []

    def observed(**kwargs):
        result = original(**kwargs)
        observed_support.append(int(np.count_nonzero(result[2])))
        return result

    monkeypatch.setattr(driver, "size_static_percent_candidates", observed)
    driver.run_simulation(portfolio, selector_mode="realtest", options=options)
    assert observed_support and sum(observed_support) == 0


def test_realtest_symbol_source_rows_match_scalar_with_shared_cash(monkeypatch):
    from photontest.engine import driver
    from photontest.engine.compiler import compile_portfolio

    class SourcePercent:
        name = "source_percent"
        side = "long"
        max_positions = 2
        qty_type = "percent"
        quantity = 0.7
        entry_setup = "entry > 0"
        setup_score = "C"
        entry_time = "next_open"
        exit_rule = "0"

    open_prices = np.full((3, 2), 10.0)
    closes = np.array([[8.0, 12.0], [9.0, 13.0], [10.0, 14.0]])
    mats = {
        "O": open_prices, "H": np.maximum(open_prices, closes),
        "L": np.minimum(open_prices, closes), "C": closes,
        "V": np.ones_like(closes),
        "is_in_universe": np.ones_like(closes, dtype=bool),
        "entry": np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
    }
    options = {
        "bar_core": "off",  # observes the loop's own sizing callbacks
        "use_prev_bar_for_entries": False,
        "start_idx": 0,
        "working_orders_mode": "creation_time",
    }
    portfolio = compile_portfolio([SourcePercent()], mats, options, initial_capital=1000.0)
    portfolio.strategies[0].entry_source_rows = np.array(
        [[0, -1], [0, -1], [1, -1]], dtype=np.int32
    )
    original = driver.size_static_percent_candidates
    supported_counts = []

    def observed(**kwargs):
        result = original(**kwargs)
        supported_counts.append(int(np.count_nonzero(result[2])))
        return result

    monkeypatch.setattr(driver, "size_static_percent_candidates", observed)
    batched = driver.run_simulation(portfolio, selector_mode="realtest", options=options)
    assert max(supported_counts, default=0) == 2

    def unsupported(**kwargs):
        anchor, shares, mask = original(**kwargs)
        return anchor, shares, np.zeros_like(mask)

    monkeypatch.setattr(driver, "size_static_percent_candidates", unsupported)
    scalar = driver.run_simulation(portfolio, selector_mode="realtest", options=options)
    np.testing.assert_array_equal(batched.active, scalar.active)
    np.testing.assert_array_equal(batched.shares, scalar.shares)
    np.testing.assert_array_equal(batched.cash, scalar.cash)
    np.testing.assert_array_equal(batched.equity_curves, scalar.equity_curves)
    assert batched.trades == scalar.trades

    def zero_sizing(**kwargs):
        anchor, shares, mask = original(**kwargs)
        return anchor, np.zeros_like(shares), mask

    monkeypatch.setattr(driver, "size_static_percent_candidates", zero_sizing)
    zeroed = driver.run_simulation(portfolio, selector_mode="realtest", options=options)
    assert np.any(batched.shares[0] > 0.0)
    assert not np.any(zeroed.shares[0] > 0.0)
