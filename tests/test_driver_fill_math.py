"""Unit tests for the extracted pure fill-price math (WS5.2 driver split)."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from photontest.engine.driver_fill_math import (
    PriceObservationIdentity,
    apply_cost_bps,
    build_trigger_equivalence_context,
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


def _source_proof(
    trigger: float,
    *,
    order_type: str = "limit",
    field: str = "close",
    source_id: str = "ohlcv-v1",
    source_dtype: str = "float32",
    symbol_index: int = 7,
    bar_index: int = 11,
    market: float | None = None,
    raw_order: float | None = None,
    explicit_tick_step: float = 0.0,
):
    observed = float(np.float32(trigger)) if market is None else float(market)
    raw = observed if raw_order is None else float(raw_order)
    context = build_trigger_equivalence_context(
        source_id=source_id,
        source_dtype=source_dtype,
        symbol_index=symbol_index,
        bar_index=bar_index,
        stop_trigger=trigger if order_type == "stop" else float("nan"),
        limit_trigger=trigger if order_type == "limit" else float("nan"),
        raw_stop_price=raw if order_type == "stop" else float("nan"),
        raw_limit_price=raw if order_type == "limit" else float("nan"),
        explicit_tick_step=explicit_tick_step,
        open_price=observed,
        high_price=observed,
        low_price=observed,
        close_price=observed,
    )
    if context is None:
        return None, None, None
    token, identity = context.token_for(
        order_type=order_type, field=field, trigger_price=trigger
    )
    return context, token, identity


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
    assert fn(side, market_price, 100.0, tick_step=1.0) is False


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
    ("fn_name", "side", "authored_value"),
    [
        ("limit", 1, 0.1515),
        ("stop", 1, 3.34),
        ("stop", -1, 0.1884),
    ],
)
def test_price_qualifies_only_bridges_float32_with_exact_source_provenance(
    fn_name: str, side: int, authored_value: float
) -> None:
    from photontest.engine.driver_fill_math import (
        price_qualifies_limit,
        price_qualifies_stop,
    )

    fn = price_qualifies_limit if fn_name == "limit" else price_qualifies_stop
    market = float(np.float32(authored_value))
    assert fn(side, market, authored_value) is False
    _, token, identity = _source_proof(
        authored_value, order_type=fn_name
    )
    assert fn(
        side,
        market,
        authored_value,
        equivalence_token=token,
        observation_identity=identity,
    ) is True


def test_float32_equivalence_token_rejects_wrong_or_stale_observation() -> None:
    from photontest.engine.driver_fill_math import price_qualifies_limit

    authored = 0.1515
    market = float(np.float32(authored))
    _, token, _ = _source_proof(authored)
    for wrong in (
        PriceObservationIdentity("ohlcv-v1", "float32", 7, 12, "close"),
        PriceObservationIdentity("ohlcv-v1", "float32", 8, 11, "close"),
        PriceObservationIdentity("ohlcv-v1", "float32", 7, 11, "open"),
        PriceObservationIdentity("unrelated", "float32", 7, 11, "close"),
        PriceObservationIdentity("ohlcv-v1", "float64", 7, 11, "close"),
    ):
        assert price_qualifies_limit(
            1,
            market,
            authored,
            equivalence_token=token,
            observation_identity=wrong,
        ) is False


def test_float32_equivalence_token_rejects_adjacent_bits_and_trigger_reuse() -> None:
    from photontest.engine.driver_fill_math import price_qualifies_limit

    authored = 0.1515
    market32 = np.float32(authored)
    market = float(market32)
    _, token, identity = _source_proof(authored)
    adjacent = float(np.nextafter(market32, np.float32(np.inf), dtype=np.float32))
    assert price_qualifies_limit(
        1,
        adjacent,
        authored,
        equivalence_token=token,
        observation_identity=identity,
    ) is False
    assert price_qualifies_limit(
        1,
        market,
        float(np.nextafter(authored, -np.inf)),
        equivalence_token=token,
        observation_identity=identity,
    ) is False


def test_float32_equivalence_token_has_no_exposed_concrete_type_or_seal() -> None:
    from photontest.engine import driver_fill_math

    assert not hasattr(driver_fill_math, "PriceEquivalenceToken")
    assert not hasattr(driver_fill_math, "_PriceEquivalenceToken")
    assert not hasattr(driver_fill_math, "_TOKEN_SEAL")


def test_token_minter_rejects_numerical_proximity_without_independent_proof() -> None:
    from photontest.engine import driver_fill_math

    market = float(np.float32(0.1515))
    assert driver_fill_math._mint_proven_equivalence_token(
        source_id="ohlcv-v1",
        symbol_index=7,
        bar_index=11,
        field="low",
        trigger=0.1515,
        market=market,
        raw_order=0.1514,
        explicit_tick_step=0.0,
    ) is None


def test_issued_equivalence_token_is_immutable() -> None:
    _, token, _ = _source_proof(0.1515)
    assert token is not None
    with pytest.raises(FrozenInstanceError):
        token.source_id = "repurposed"  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("fn_name", "side", "trigger_direction"),
    [
        ("limit", 1, -np.inf),
        ("limit", -1, np.inf),
        ("stop", 1, np.inf),
        ("stop", -1, -np.inf),
    ],
)
def test_adjacent_float32_lattice_point_cannot_mint_proof(
    fn_name: str, side: int, trigger_direction: float
) -> None:
    from photontest.engine.driver_fill_math import (
        price_qualifies_limit,
        price_qualifies_stop,
    )

    market = 1.0
    trigger = float(
        np.nextafter(
            np.float32(market), np.float32(trigger_direction), dtype=np.float32
        )
    )
    _, token, identity = _source_proof(
        trigger,
        order_type=fn_name,
        market=market,
        raw_order=trigger,
        explicit_tick_step=abs(trigger),
    )
    assert token is None
    fn = price_qualifies_limit if fn_name == "limit" else price_qualifies_stop
    assert fn(
        side,
        market,
        trigger,
        equivalence_token=token,
        observation_identity=identity,
    ) is False


@pytest.mark.parametrize("neighbor_direction", [-np.inf, np.inf])
def test_float32_midpoint_obeys_ties_to_even_canonical_mapping(
    neighbor_direction: float,
) -> None:
    market = 1.0
    neighbor = float(
        np.nextafter(
            np.float32(market),
            np.float32(neighbor_direction),
            dtype=np.float32,
        )
    )
    midpoint = (market + neighbor) / 2.0
    assert _source_proof(
        midpoint,
        order_type="stop",
        market=market,
        raw_order=market,
    )[1] is not None
    beyond_tie = float(np.nextafter(midpoint, neighbor_direction))
    assert _source_proof(
        beyond_tie,
        order_type="stop",
        market=market,
        raw_order=market,
    )[1] is None


def test_source_interval_proof_accepts_observed_float32_boundary() -> None:
    from photontest.engine.driver_fill_math import price_qualifies_limit

    raw_order = 0.0031326276002801023
    step = float(np.float32(0.000001))
    trigger = float(np.round(raw_order / step) * step)
    market = float(np.float32(0.003133))
    assert market > trigger
    _, token, identity = _source_proof(
        trigger,
        field="low",
        source_id="m40-csv",
        symbol_index=16,
        bar_index=96,
        raw_order=raw_order,
        explicit_tick_step=step,
    )
    assert price_qualifies_limit(
        1,
        market,
        trigger,
        equivalence_token=token,
        observation_identity=identity,
    ) is True


def test_source_interval_proof_rejects_adjacent_outside_interval() -> None:
    from photontest.engine.driver_fill_math import price_qualifies_stop

    trigger = 6.4245
    market = float(np.float32(6.424))
    _, token, identity = _source_proof(
        trigger, order_type="stop", field="high", market=market
    )
    assert price_qualifies_stop(
        1,
        market,
        trigger,
        equivalence_token=token,
        observation_identity=identity,
    ) is False


def test_float64_source_cannot_mint_equivalence_proof() -> None:
    context, token, identity = _source_proof(0.1515, source_dtype="float64")
    assert (context, token, identity) == (None, None, None)


def test_equivalence_context_prebuilds_and_reuses_tokens_and_identities() -> None:
    context, token, identity = _source_proof(0.1515)
    assert context is not None
    assert context.token_for(
        order_type="limit", field="close", trigger_price=0.1515
    ) == (token, identity)
    assert context.token_for(
        order_type="limit", field="close", trigger_price=0.1515
    )[0] is token
    assert context.token_for(
        order_type="limit", field="close", trigger_price=0.1515
    )[1] is identity


@pytest.mark.parametrize(
    ("fn_name", "side", "market", "trigger"),
    [("limit", 1, 99.0, 100.0), ("stop", 1, 101.0, 100.0)],
)
def test_strict_qualification_short_circuits_equivalence_proof(
    monkeypatch: pytest.MonkeyPatch,
    fn_name: str,
    side: int,
    market: float,
    trigger: float,
) -> None:
    from photontest.engine import driver_fill_math

    _, token, identity = _source_proof(trigger, order_type=fn_name)

    def _unexpected_proof(*args, **kwargs):
        raise AssertionError("strict comparisons must not inspect equivalence proof")

    monkeypatch.setattr(driver_fill_math, "_matches_source_equivalence", _unexpected_proof)
    fn = (
        driver_fill_math.price_qualifies_limit
        if fn_name == "limit"
        else driver_fill_math.price_qualifies_stop
    )
    assert fn(
        side,
        market,
        trigger,
        equivalence_token=token,
        observation_identity=identity,
    ) is True


@pytest.mark.parametrize(
    ("fn_name", "side", "market_price", "trigger", "step", "expected"),
    [
        ("limit", 1, float(np.float32(0.1515)), 0.1515, 0.0001, False),
        ("limit", -1, float(np.float32(7.05)), 7.05, 0.01, True),
        ("stop", 1, float(np.float32(3.34)), 3.34, 0.01, False),
        ("stop", -1, float(np.float32(1.82)), 1.8199999540229328, 0.0001, False),
        ("stop", -1, 1.8201, 1.82, 0.0001, False),
    ],
)
def test_price_qualification_ignores_tick_step_for_market_observations(
    fn_name: str,
    side: int,
    market_price: float,
    trigger: float,
    step: float,
    expected: bool,
):
    from photontest.engine.driver_fill_math import (
        price_qualifies_limit,
        price_qualifies_stop,
    )

    fn = price_qualifies_limit if fn_name == "limit" else price_qualifies_stop
    assert fn(side, market_price, trigger, tick_step=step) is expected


def test_price_qualifies_rejects_adjacent_float32_canonical_point():
    from photontest.engine.driver_fill_math import price_qualifies_limit

    market = float(np.float32(0.6689))
    trigger = 0.6688
    assert price_qualifies_limit(1, market, trigger) is False
    _, token, identity = _source_proof(trigger, field="low")
    assert price_qualifies_limit(
        1,
        market,
        trigger,
        equivalence_token=token,
        observation_identity=identity,
    ) is False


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
