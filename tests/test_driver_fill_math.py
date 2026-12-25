"""Unit tests for the extracted pure fill-price math (WS5.2 driver split)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from photontest.engine.driver_fill_math import (
    apply_cost_bps,
    calc_shares,
    resolve_missing_price_round_step,
    round_order_price,
    round_price_nearest_step,
    sanitize_limit_extra,
)


class _BadFloat:
    def __float__(self):
        raise RuntimeError("bad conversion")


def test_price_round_nearest_step_uses_realtest_half_up_semantics() -> None:
    assert round_price_nearest_step(10.05, 0.1) == pytest.approx(10.1)


def test_price_round_nearest_step_moves_negative_ties_away_from_zero() -> None:
    assert round_price_nearest_step(-10.05, 0.1) == pytest.approx(-10.1)


def test_price_round_nearest_step_does_not_widen_the_tie_boundary() -> None:
    below = float(np.nextafter(10.05, -np.inf))
    above = float(np.nextafter(10.05, np.inf))
    assert round_price_nearest_step(below, 0.1) == pytest.approx(10.0)
    assert round_price_nearest_step(above, 0.1) == pytest.approx(10.1)


@pytest.mark.parametrize(
    ("price", "step", "expected"),
    [
        (10.04, 0.1, 10.0),
        (10.06, 0.1, 10.1),
        (1.125, 0.25, 1.25),
        (-1.125, 0.25, -1.25),
    ],
)
def test_price_round_nearest_step_preserves_non_tie_and_general_step_semantics(
    price: float, step: float, expected: float
) -> None:
    assert round_price_nearest_step(price, step) == pytest.approx(expected)


def test_apply_cost_bps_long_entry_adds_cost():
    assert (
        apply_cost_bps(raw_px=100.0, side=1, is_entry=True, cost_bps=10.0)
        == 100.0 * 1.001
    )


def test_apply_cost_bps_long_exit_subtracts_cost():
    assert (
        apply_cost_bps(raw_px=100.0, side=1, is_entry=False, cost_bps=10.0)
        == 100.0 * 0.999
    )


def test_apply_cost_bps_short_entry_subtracts():
    assert (
        apply_cost_bps(raw_px=100.0, side=-1, is_entry=True, cost_bps=10.0)
        == 100.0 * 0.999
    )


def test_apply_cost_bps_zero_and_nonfinite_passthrough():
    assert apply_cost_bps(raw_px=100.0, side=1, is_entry=True, cost_bps=0.0) == 100.0
    assert math.isnan(
        apply_cost_bps(raw_px=float("nan"), side=1, is_entry=True, cost_bps=10.0)
    )


def test_calc_shares_percent_uses_equity_base():
    sh = calc_shares(
        "percent",
        0.5,
        price=100.0,
        equity_base=1000.0,
        cash_base=500.0,
    )
    assert sh == (1000.0 * 0.5) / 100.0


def test_calc_shares_nonpositive_price():
    # a share count ignores the price (native c_limitneg_long 86a0386c); a value-based size at a
    # nonpositive price is zero (c_limitneg_pct_short dd2cb885)
    kwargs = dict(equity_base=1000.0, cash_base=1000.0)
    assert calc_shares("shares", 5.0, price=0.0, **kwargs) == 5.0
    assert calc_shares("shares", 5.0, price=-1.0, **kwargs) == 5.0
    assert calc_shares("percent", 0.5, price=0.0, **kwargs) == 0.0
    assert calc_shares("percent", 0.5, price=-1.0, **kwargs) == 0.0


def test_price_qualifies_limit_long_buys_at_or_below():
    from photontest.engine.driver_fill_math import price_qualifies_limit

    assert price_qualifies_limit(1, 99.0, 100.0) is True
    assert price_qualifies_limit(1, 100.0, 100.0) is True  # at the limit qualifies
    assert price_qualifies_limit(1, 101.0, 100.0) is False


def test_price_qualifies_limit_short_sells_at_or_above():
    from photontest.engine.driver_fill_math import price_qualifies_limit

    assert price_qualifies_limit(-1, 101.0, 100.0) is True
    assert price_qualifies_limit(-1, 100.0, 100.0) is True
    assert price_qualifies_limit(-1, 99.0, 100.0) is False


def test_price_qualifies_stop_long_triggers_at_or_above():
    from photontest.engine.driver_fill_math import price_qualifies_stop

    assert price_qualifies_stop(1, 101.0, 100.0) is True
    assert price_qualifies_stop(1, 100.0, 100.0) is True
    assert price_qualifies_stop(1, 99.0, 100.0) is False


def test_price_qualifies_stop_short_triggers_at_or_below():
    from photontest.engine.driver_fill_math import price_qualifies_stop

    assert price_qualifies_stop(-1, 99.0, 100.0) is True
    assert price_qualifies_stop(-1, 100.0, 100.0) is True
    assert price_qualifies_stop(-1, 101.0, 100.0) is False


@pytest.mark.parametrize(
    ("fn_name", "side", "market_price"),
    [
        ("limit", 1, 100.49),
        ("limit", -1, 99.51),
        ("stop", 1, 99.51),
        ("stop", -1, 100.49),
    ],
)
def test_price_qualification_never_rounds_outside_market_to_trigger(
    fn_name: str, side: int, market_price: float
) -> None:
    from photontest.engine.driver_fill_math import (
        price_qualifies_limit,
        price_qualifies_stop,
    )

    fn = price_qualifies_limit if fn_name == "limit" else price_qualifies_stop
    assert fn(side, market_price, 100.0) is False


def test_price_qualifies_rejects_non_finite():
    from photontest.engine.driver_fill_math import (
        price_qualifies_limit,
        price_qualifies_stop,
    )

    for fn in (price_qualifies_limit, price_qualifies_stop):
        assert fn(1, float("nan"), 100.0) is False  # NaN price → no fill
        assert fn(1, 100.0, float("nan")) is False  # NaN threshold → no fill
        assert fn(-1, float("inf"), 100.0) is False  # inf price → no fill
        assert fn(-1, 100.0, float("inf")) is False  # inf threshold → no fill


@pytest.mark.parametrize(
    ("fn_name", "side", "outside_direction"),
    [
        ("limit", 1, np.inf),
        ("limit", -1, -np.inf),
        ("stop", 1, -np.inf),
        ("stop", -1, np.inf),
    ],
)
def test_price_qualifies_exact_boundary_and_nextafter_control(
    fn_name: str, side: int, outside_direction: float
):
    from photontest.engine.driver_fill_math import (
        price_qualifies_limit,
        price_qualifies_stop,
    )

    fn = price_qualifies_limit if fn_name == "limit" else price_qualifies_stop
    trigger = 7.05
    assert fn(side, trigger, trigger) is True
    assert fn(side, float(np.nextafter(trigger, outside_direction)), trigger) is False


@pytest.mark.parametrize(
    ("fn_name", "side", "market_price", "level", "expected"),
    [
        # the bar price stored for the level itself
        ("limit", 1, np.float32(0.1515), 0.1515, True),
        ("limit", -1, np.float32(7.05), 7.05, True),
        ("stop", 1, np.float32(3.34), 3.34, True),
        ("stop", -1, np.float32(0.1884), 0.1884, True),
        # a level computed one float64 step beside its float32 tick (0.003133)
        ("limit", 1, np.float32(0.003133), 0.0031329999920899354, True),
        # the next float32 price, the next tick, and a price between two ticks
        ("stop", -1, np.float32(1.82), 1.8199999540229328, False),
        ("stop", -1, 1.8201, 1.82, False),
        ("limit", 1, np.float32(0.6689), 0.6688, False),
        ("stop", 1, np.float32(6.424), 6.4245, False),
    ],
)
def test_a_level_counts_as_the_bar_price_it_is_stored_as(fn_name, side, market_price, level, expected):
    from photontest.engine.driver_fill_math import price_qualifies_limit, price_qualifies_stop

    fn = price_qualifies_limit if fn_name == "limit" else price_qualifies_stop
    assert fn(side, float(market_price), level) is expected


def test_sanitize_limit_extra_clamps_nonfinite_and_negative_values():
    assert sanitize_limit_extra(float("nan")) == 0.0
    assert sanitize_limit_extra(float("inf")) == 0.0
    assert sanitize_limit_extra(-0.25) == 0.0
    assert sanitize_limit_extra(0.0) == 0.0
    assert sanitize_limit_extra(0.25) == 0.25


def test_round_order_price_conservatively_rounds_stop_and_limit_orders():
    kwargs = {"price_round_step_ge1": 0.05, "price_round_step_lt1": 0.01}

    assert round_order_price(100.023, 1, "stop", **kwargs) == pytest.approx(100.05)
    assert round_order_price(100.023, 1, "limit", **kwargs) == pytest.approx(100.0)
    assert round_order_price(100.023, -1, "stop", **kwargs) == pytest.approx(100.0)
    assert round_order_price(100.023, -1, "limit", **kwargs) == pytest.approx(100.05)


def test_round_order_price_uses_sub_dollar_step_and_respects_disabled_rounding():
    assert round_order_price(
        0.987,
        1,
        "stop",
        price_round_step_ge1=0.05,
        price_round_step_lt1=0.01,
    ) == pytest.approx(0.99)
    assert (
        round_order_price(
            100.023,
            1,
            "stop",
            price_round_step_ge1=0.0,
            price_round_step_lt1=0.01,
        )
        == 100.023
    )


@pytest.mark.parametrize(
    ("prices", "fallback", "expected"),
    [
        ((10.123, 10.2, 10.1, 10.15), "ge1_0p01_price_decimals", 0.01),
        ((0.1234, 0.2, 0.1, 0.15), "price_decimals", 0.0001),
        ((0.1234, 0.2, 0.1, 0.15), "ge1_0p01", 0.0),
        ((float("nan"),), "price_decimals", 0.0),
        ((None, "bad", complex(1, 2), 0.1234), "price_decimals", 0.0001),
        ((_BadFloat(), 0.1234), "price_decimals", 0.0001),
        ((float("inf"), 10.0), "ge1_0p01", 0.01),
        ((10.0,), "disabled", 0.0),
    ],
)
def test_resolve_missing_price_round_step_is_a_pure_profile_policy(
    prices: tuple[object, ...], fallback: str, expected: float
) -> None:
    assert resolve_missing_price_round_step(prices, fallback) == expected
