from __future__ import annotations

import math

import pytest

from photontest.orders.spec import OrderIntent
from photontest.target_planning import (
    TargetBetaConstraints,
    TargetConstraints,
    TargetInstrument,
    TargetPlanningError,
    TargetPolicy,
    TargetRequest,
    TargetStrategyInput,
    plan_targets,
)


def test_flat_position_plans_absolute_share_target() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="2026-08-15",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="shares",
                    raw_targets={"AAPL": 12.0},
                ),
            ),
            prices={"AAPL": 100.0},
            capital=100_000.0,
        )
    )

    assert len(plan.adjustments) == 1
    adjustment = plan.adjustments[0]
    assert adjustment.projected_quantity == 0.0
    assert adjustment.target_quantity == 12.0
    assert adjustment.approved_delta == 12.0
    assert adjustment.close_quantity == 0.0
    assert adjustment.open_quantity == 12.0

    assert len(plan.orders) == 1
    order = plan.orders[0]
    assert order.symbol == "AAPL"
    assert order.side == "long"
    assert order.quantity == 12.0
    assert order.intent == OrderIntent.ENTRY
    assert order.metadata["target_adjustment_id"] == adjustment.adjustment_id


def test_projection_uses_working_remainder_and_reversal_closes_before_opening() -> None:
    request = TargetRequest(
        owner_id="deployment-1",
        decision_id="decision-1",
        execution_boundary="next_open",
        session_id="2026-08-16",
        strategies=(
            TargetStrategyInput(
                name="allocator",
                qty_type="shares",
                raw_targets={"AAPL": -4.0, "MSFT": 10.0},
            ),
        ),
        prices={"AAPL": 100.0, "MSFT": 50.0},
        capital=100_000.0,
        attributed_positions={
            ("allocator", "AAPL"): 6.0,
            ("allocator", "MSFT"): 5.0,
        },
        working_orders={("allocator", "MSFT"): 5.0},
    )

    plan = plan_targets(request)

    assert len(plan.adjustments) == 1
    reversal = plan.adjustments[0]
    assert reversal.symbol == "AAPL"
    assert reversal.requested_delta == -10.0
    assert reversal.close_quantity == 6.0
    assert reversal.open_quantity == 4.0
    assert plan.orders[0].side == "short"
    assert plan.orders[0].intent == OrderIntent.ENTRY


@pytest.mark.parametrize("side", [1.0, -1.0])
@pytest.mark.parametrize("residual", [0.0, 1e-6])
def test_projection_dust_does_not_displace_a_real_reversal(side, residual) -> None:
    # The next representable float leaves a tiny remainder. It must not claim
    # closing priority and consume MaxPerTurn.
    held = 320.125
    plan = plan_targets(TargetRequest(
        owner_id="backtest", decision_id="dust", execution_boundary="next_close",
        session_id="test", capital=100_000.0,
        strategies=(TargetStrategyInput(
            name="s0", qty_type="shares", raw_targets={"S00": side * 900., "S08": side * 200.},
            setup_scores={"S00": 2., "S08": 1.}, max_per_turn=1,
        ),),
        prices={"S00": 20., "S08": 70.},
        attributed_positions={("s0", "S00"): side * (held - residual),
                              ("s0", "S08"): -side * 105.},
        working_orders={("s0", "S00"): -side * math.nextafter(held, math.inf)},
        instruments={symbol: TargetInstrument(lot_size=5.) for symbol in ("S00", "S08")},
    ))
    by_symbol = {item.symbol: item for item in plan.adjustments}
    if residual == 0.0:
        assert plan.adjustments[0].symbol == "S08"
        assert by_symbol["S00"].projected_quantity == 0.0
        assert by_symbol["S00"].close_quantity == by_symbol["S00"].open_quantity == 0.0
        assert by_symbol["S08"].open_quantity == 200.
    else:
        # A real small closing leg retains its priority; do not erase it.
        assert plan.adjustments[0].symbol == "S00"
        assert by_symbol["S00"].close_quantity > 1e-12
        assert by_symbol["S08"].open_quantity == 0.0


def test_deadbands_suppress_small_adjustments_but_not_explicit_flattening() -> None:
    request = TargetRequest(
        owner_id="backtest",
        decision_id="decision-1",
        execution_boundary="next_open",
        session_id="2026-08-16",
        strategies=(
            TargetStrategyInput(
                name="allocator",
                qty_type="shares",
                raw_targets={"AAPL": 10.5, "MSFT": 0.0, "NVDA": 1.0},
            ),
        ),
        prices={"AAPL": 100.0, "MSFT": 100.0, "NVDA": 100.0},
        capital=100_000.0,
        attributed_positions={
            ("allocator", "AAPL"): 10.0,
            ("allocator", "MSFT"): 2.0,
            ("allocator", "NVDA"): 2.0,
        },
        policy=TargetPolicy(min_delta_weight=0.001, min_trade_value=100.0),
    )

    plan = plan_targets(request)

    assert [adjustment.symbol for adjustment in plan.adjustments] == [
        "MSFT", "NVDA", "AAPL"
    ]
    flatten, reduction, suppressed = plan.adjustments
    assert suppressed.approved_delta == 0.0
    assert suppressed.reason == "below_target_minimum"
    assert flatten.approved_delta == -2.0
    assert flatten.reason == "planned"
    assert reduction.approved_delta == -1.0
    assert [order.symbol for order in plan.orders] == ["MSFT", "NVDA"]


def test_weight_and_percent_use_the_same_fractional_allocation_basis() -> None:
    common = dict(
        owner_id="backtest",
        decision_id="decision-1",
        execution_boundary="next_open",
        session_id="2026-08-16",
        prices={"AAPL": 125.0},
        capital=100_000.0,
    )
    quantities = []
    for qty_type in ("percent", "weight"):
        plan = plan_targets(
            TargetRequest(
                **common,
                strategies=(
                    TargetStrategyInput(
                        name="allocator",
                        qty_type=qty_type,
                        raw_targets={"AAPL": 0.25},
                    ),
                ),
            )
        )
        quantities.append(plan.adjustments[0].target_quantity)

    assert quantities == [200.0, 200.0]


def test_nan_holds_infinity_fails_and_intent_identity_ignores_target_value() -> None:
    def request(decision_id: str, target: float) -> TargetRequest:
        return TargetRequest(
            owner_id="deployment-1",
            decision_id=decision_id,
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="shares",
                    raw_targets={"AAPL": target},
                ),
            ),
            prices={"AAPL": 100.0},
            capital=100_000.0,
        )

    assert plan_targets(request("hold", math.nan)).orders == ()
    with pytest.raises(TargetPlanningError, match="finite, zero, or NaN"):
        plan_targets(request("invalid", math.inf))

    first = plan_targets(request("decision-1", 5.0)).orders[0]
    changed = plan_targets(request("decision-2", 8.0)).orders[0]
    assert first.intent_key == changed.intent_key
    assert first.metadata["target_adjustment_id"] != changed.metadata["target_adjustment_id"]


def test_managed_symbols_retain_positions_and_require_explicit_targets() -> None:
    request = TargetRequest(
        owner_id="backtest",
        decision_id="decision-1",
        execution_boundary="next_open",
        session_id="2026-08-16",
        strategies=(
            TargetStrategyInput(
                name="allocator",
                qty_type="shares",
                raw_targets={"AAPL": 5.0},
                eligible_symbols=frozenset({"AAPL"}),
            ),
        ),
        prices={"AAPL": 100.0, "MSFT": 200.0},
        capital=100_000.0,
        attributed_positions={("allocator", "MSFT"): 2.0},
    )

    with pytest.raises(TargetPlanningError, match="missing target for managed symbol MSFT"):
        plan_targets(request)


def test_symbol_cap_and_lot_rounding_never_block_or_overshoot_reductions() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="shares",
                    raw_targets={"AAPL": 20.0, "MSFT": 5.2},
                ),
            ),
            prices={"AAPL": 100.0, "MSFT": 100.0},
            capital=1_000.0,
            attributed_positions={("allocator", "MSFT"): 10.0},
            instruments={
                "AAPL": TargetInstrument(lot_size=1.0),
                "MSFT": TargetInstrument(lot_size=1.0),
            },
            constraints=TargetConstraints(max_symbol_exposure=1.0),
        )
    )

    by_symbol = {adjustment.symbol: adjustment for adjustment in plan.adjustments}
    assert by_symbol["AAPL"].approved_delta == 10.0
    assert by_symbol["AAPL"].reason == "constrained"
    assert by_symbol["MSFT"].approved_delta == -4.0
    assert by_symbol["MSFT"].projected_quantity + by_symbol["MSFT"].approved_delta == 6.0


def test_forced_symbol_breach_reduction_bypasses_deadband() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="shares",
                    raw_targets={"AAPL": 4.0},
                ),
            ),
            prices={"AAPL": 100.0},
            capital=1_000.0,
            attributed_positions={("allocator", "AAPL"): 8.0},
            account_positions={"AAPL": 8.0},
            policy=TargetPolicy(min_delta_weight=0.9),
            constraints=TargetConstraints(max_symbol_exposure=0.5),
        )
    )

    assert plan.adjustments[0].approved_delta == -4.0
    assert plan.adjustments[0].reason == "planned"


def test_account_caps_apply_after_same_symbol_contributions_net() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="long_sleeve", qty_type="shares", raw_targets={"AAPL": 10.0}
                ),
                TargetStrategyInput(
                    name="short_sleeve", qty_type="shares", raw_targets={"AAPL": -10.0}
                ),
            ),
            prices={"AAPL": 100.0},
            capital=1_000.0,
            constraints=TargetConstraints(
                max_symbol_exposure=0.1,
                max_gross_exposure=0.1,
            ),
        )
    )

    assert [item.approved_delta for item in plan.adjustments] == [10.0, -10.0]


@pytest.mark.parametrize(
    ("constraints", "target", "expected"),
    [
        (TargetConstraints(max_net_exposure=0.25), 0.50, 0.25),
        (TargetConstraints(min_net_exposure=-0.25), -0.50, -0.25),
        (
            TargetConstraints(min_net_exposure=-0.10, max_net_exposure=0.30),
            0.30,
            0.30,
        ),
    ],
)
def test_signed_net_interval_projects_targets_without_crossing_a_bound(
    constraints: TargetConstraints,
    target: float,
    expected: float,
) -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="weight",
                    raw_targets={"AAPL": target},
                ),
            ),
            prices={"AAPL": 100.0},
            capital=10_000.0,
            constraints=constraints,
        )
    )

    final_weight = plan.adjustments[0].approved_delta * 100.0 / 10_000.0
    assert final_weight == pytest.approx(expected)


def test_signed_net_bound_allows_an_already_breached_position_to_improve() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="weight",
                    raw_targets={"AAPL": 0.40},
                ),
            ),
            prices={"AAPL": 100.0},
            capital=10_000.0,
            attributed_positions={("allocator", "AAPL"): 50.0},
            account_positions={"AAPL": 50.0},
            constraints=TargetConstraints(max_net_exposure=0.25),
        )
    )

    assert plan.adjustments[0].approved_delta == -25.0


@pytest.mark.parametrize(
    ("constraints", "target"),
    [
        (TargetConstraints(max_net_exposure=-0.10), 0.20),
        (TargetConstraints(min_net_exposure=0.10), -0.20),
    ],
)
def test_signed_bound_never_invents_an_opposite_side_hedge(
    constraints: TargetConstraints, target: float
) -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="weight",
                    raw_targets={"AAPL": target},
                ),
            ),
            prices={"AAPL": 100.0},
            capital=10_000.0,
            constraints=constraints,
        )
    )

    assert plan.adjustments[0].approved_delta == 0.0
    assert plan.diagnostics["infeasible_reasons"] == (
        "infeasible_raw_exposure_bounds",
    )


def test_unmanaged_residual_exposure_fails_with_explicit_infeasibility() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="weight",
                    raw_targets={"AAPL": 0.0},
                ),
            ),
            prices={"AAPL": 100.0, "MSFT": 100.0},
            capital=10_000.0,
            account_positions={"MSFT": 50.0},
            constraints=TargetConstraints(max_gross_exposure=0.25),
        )
    )

    assert plan.orders == ()
    assert plan.diagnostics["raw_exposure_residuals"] == {
        "max_gross_exposure": 0.25
    }


def test_signed_net_interval_rejects_inverted_bounds() -> None:
    with pytest.raises(TargetPlanningError, match="min_net_exposure cannot exceed"):
        plan_targets(
            TargetRequest(
                owner_id="backtest",
                decision_id="decision-1",
                execution_boundary="next_open",
                session_id="2026-08-16",
                strategies=(
                    TargetStrategyInput(
                        name="allocator",
                        qty_type="weight",
                        raw_targets={"AAPL": 0.0},
                    ),
                ),
                prices={"AAPL": 100.0},
                capital=10_000.0,
                constraints=TargetConstraints(
                    min_net_exposure=0.20,
                    max_net_exposure=0.10,
                ),
            )
        )


@pytest.mark.parametrize(
    ("target", "beta", "minimum", "maximum", "expected_weight"),
    [
        (0.20, 2.0, None, 0.20, 0.10),
        (-0.20, 2.0, -0.20, None, -0.10),
        (0.20, -2.0, -0.20, None, 0.10),
        (-0.20, -2.0, None, 0.20, -0.10),
    ],
)
def test_target_beta_projection_handles_all_weight_beta_sign_quadrants(
    target: float,
    beta: float,
    minimum: float | None,
    maximum: float | None,
    expected_weight: float,
) -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator", qty_type="weight", raw_targets={"AAA": target}
                ),
            ),
            prices={"AAA": 100.0},
            capital=10_000.0,
            beta_constraints=TargetBetaConstraints(
                betas={"AAA": beta},
                sources={"AAA": "rolling"},
                min_net_beta_exposure=minimum,
                max_net_beta_exposure=maximum,
            ),
        )
    )

    adjustment = plan.adjustments[0]
    final_weight = adjustment.constrained_target_quantity * 100.0 / 10_000.0
    assert final_weight == pytest.approx(expected_weight)
    assert adjustment.risk_beta == beta


def test_gross_beta_projection_preserves_offset_and_trims_low_priority_owner() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="spy", qty_type="weight", raw_targets={"SPY": 1.0}, strategy_score=2.0
                ),
                TargetStrategyInput(
                    name="vxx", qty_type="weight", raw_targets={"VXX": 0.1}, strategy_score=1.0
                ),
            ),
            prices={"SPY": 100.0, "VXX": 100.0},
            capital=10_000.0,
            beta_constraints=TargetBetaConstraints(
                betas={"SPY": 1.0, "VXX": -4.0},
                sources={"SPY": "benchmark", "VXX": "override"},
                max_gross_beta_exposure=1.2,
            ),
        )
    )

    by_strategy = {item.strategy_name: item for item in plan.adjustments}
    assert by_strategy["spy"].constrained_target_quantity == 100.0
    assert by_strategy["vxx"].constrained_target_quantity == 5.0
    assert by_strategy["vxx"].reason == "max_gross_beta_exposure"


def test_missing_beta_allows_close_leg_but_blocks_reversal_open_leg() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator", qty_type="shares", raw_targets={"AAA": -5.0}
                ),
            ),
            prices={"AAA": 100.0},
            capital=10_000.0,
            attributed_positions={("allocator", "AAA"): 5.0},
            account_positions={"AAA": 5.0},
            beta_constraints=TargetBetaConstraints(
                betas={"AAA": math.nan},
                max_gross_beta_exposure=1.0,
            ),
        )
    )

    assert plan.adjustments[0].approved_delta == -5.0
    assert plan.adjustments[0].reason == "missing_beta"


def test_remaining_unknown_beta_allows_partial_reduction_but_blocks_known_expansion() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="unknown", qty_type="shares", raw_targets={"AAA": 5.0}
                ),
                TargetStrategyInput(
                    name="known", qty_type="shares", raw_targets={"SPY": 20.0}
                ),
            ),
            prices={"AAA": 100.0, "SPY": 100.0},
            capital=10_000.0,
            attributed_positions={("unknown", "AAA"): 10.0},
            account_positions={"AAA": 10.0},
            beta_constraints=TargetBetaConstraints(
                betas={"AAA": math.nan, "SPY": 1.0},
                max_gross_beta_exposure=1.0,
            ),
        )
    )

    by_strategy = {item.strategy_name: item for item in plan.adjustments}
    assert by_strategy["unknown"].approved_delta == -5.0
    assert by_strategy["known"].approved_delta == 0.0
    assert "infeasible_reasons" not in plan.diagnostics


def test_reductions_run_first_then_scores_choose_competing_increase() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="low",
                    qty_type="shares",
                    raw_targets={"MSFT": 10.0},
                    strategy_score=1.0,
                ),
                TargetStrategyInput(
                    name="reduce",
                    qty_type="shares",
                    raw_targets={"AAPL": 0.0},
                    strategy_score=0.0,
                ),
                TargetStrategyInput(
                    name="high",
                    qty_type="shares",
                    raw_targets={"NVDA": 10.0},
                    strategy_score=2.0,
                ),
            ),
            prices={"AAPL": 10.0, "MSFT": 10.0, "NVDA": 10.0},
            capital=1_000.0,
            attributed_positions={("reduce", "AAPL"): 10.0},
            constraints=TargetConstraints(max_gross_exposure=0.1),
        )
    )

    by_strategy = {adjustment.strategy_name: adjustment for adjustment in plan.adjustments}
    assert [adjustment.strategy_name for adjustment in plan.adjustments] == [
        "reduce",
        "high",
        "low",
    ]
    assert by_strategy["reduce"].approved_delta == -10.0
    assert by_strategy["high"].approved_delta == 10.0
    assert by_strategy["low"].approved_delta == 0.0
    assert by_strategy["low"].reason == "constrained"


def test_ineligible_symbol_can_reduce_or_flatten_but_cannot_add_exposure() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="shares",
                    eligible_symbols=frozenset({"AAPL"}),
                    raw_targets={"AAPL": 2.0, "MSFT": 20.0, "NVDA": -3.0},
                ),
            ),
            prices={"AAPL": 100.0, "MSFT": 100.0, "NVDA": 100.0},
            capital=100_000.0,
            attributed_positions={("allocator", "MSFT"): 10.0},
        )
    )

    by_symbol = {adjustment.symbol: adjustment for adjustment in plan.adjustments}
    assert by_symbol["AAPL"].approved_delta == 2.0
    assert by_symbol["MSFT"].approved_delta == 0.0
    assert by_symbol["MSFT"].reason == "ineligible_increase"
    assert by_symbol["NVDA"].approved_delta == 0.0
    assert by_symbol["NVDA"].reason == "ineligible_increase"


def test_setup_score_and_max_per_turn_limit_only_new_exposure() -> None:
    plan = plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="decision-1",
            execution_boundary="next_open",
            session_id="2026-08-16",
            strategies=(
                TargetStrategyInput(
                    name="allocator",
                    qty_type="shares",
                    raw_targets={"AAPL": 5.0, "MSFT": 5.0, "NVDA": 0.0},
                    setup_scores={"AAPL": 1.0, "MSFT": 2.0, "NVDA": -1.0},
                    max_per_turn=1,
                ),
            ),
            prices={"AAPL": 100.0, "MSFT": 100.0, "NVDA": 100.0},
            capital=100_000.0,
            attributed_positions={("allocator", "NVDA"): 2.0},
        )
    )

    assert [adjustment.symbol for adjustment in plan.adjustments] == [
        "NVDA",
        "MSFT",
        "AAPL",
    ]
    by_symbol = {adjustment.symbol: adjustment for adjustment in plan.adjustments}
    assert by_symbol["NVDA"].approved_delta == -2.0
    assert by_symbol["MSFT"].approved_delta == 5.0
    assert by_symbol["AAPL"].approved_delta == 0.0


def _scored_request(order: tuple[str, ...]) -> TargetRequest:
    scores = {"a": float("nan"), "b": 2.0, "c": 1.0}
    return TargetRequest(
        owner_id="backtest",
        decision_id="decision-nan",
        execution_boundary="next_open",
        session_id="s",
        strategies=tuple(
            TargetStrategyInput(name=name, qty_type="shares", raw_targets={"AAPL": 10.0},
                                strategy_score=scores[name])
            for name in order
        ),
        prices={"AAPL": 10.0},
        capital=1_000.0,
    )


def test_nan_strategy_score_ranks_last_whatever_the_input_order() -> None:
    orders = [("a", "b", "c"), ("c", "a", "b"), ("b", "c", "a"), ("c", "b", "a")]
    ranked = {tuple(adj.strategy_name for adj in plan_targets(_scored_request(order)).adjustments)
              for order in orders}
    assert ranked == {("b", "c", "a")}



def test_unpriced_symbol_is_held_and_the_others_plan() -> None:
    """TGT-2: a symbol without a finite reference price is held (no adjustment, no account
    notional) and reported; the rest of the decision plans (it failed as a whole)."""
    request = TargetRequest(
        owner_id="backtest",
        decision_id="decision-1",
        execution_boundary="next_open",
        session_id="1",
        strategies=(
            TargetStrategyInput(
                name="allocator",
                qty_type="shares",
                raw_targets={"AAPL": 5.0, "MSFT": 3.0},
            ),
        ),
        prices={"AAPL": 100.0, "MSFT": math.nan},
        capital=10_000.0,
        attributed_positions={("allocator", "MSFT"): 2.0},
        account_positions={"MSFT": 2.0},
        constraints=TargetConstraints(max_gross_exposure=1.0),
    )
    plan = plan_targets(request)
    assert [(item.symbol, item.approved_delta) for item in plan.adjustments] == [("AAPL", 5.0)]
    assert plan.diagnostics["unpriced_symbols"] == ("MSFT",)


def test_reduction_legs_stand_when_the_cap_cannot_absorb_the_excess() -> None:
    """TGT-3: over a binding symbol cap, the excess comes out of the risk-increasing legs;
    when that is not enough the reduction legs still stand as a forced breach (the whole
    decision failed with "account cap could not preserve required reduction legs")."""
    request = TargetRequest(
        owner_id="backtest",
        decision_id="decision-1",
        execution_boundary="next_open",
        session_id="1",
        strategies=(
            TargetStrategyInput(name="a", qty_type="shares", raw_targets={"S": 25.0}),
            TargetStrategyInput(name="b", qty_type="shares", raw_targets={"S": -2.0}),
        ),
        prices={"S": 100.0},
        capital=10_000.0,
        attributed_positions={("a", "S"): 20.0, ("b", "S"): -8.0},
        account_positions={"S": 12.0},
        policy=TargetPolicy(min_trade_value=1_000.0),
        constraints=TargetConstraints(max_symbol_exposure=0.1),
    )
    plan = plan_targets(request)
    assert [(item.strategy_name, item.approved_delta, item.reason) for item in plan.adjustments] == [
        ("b", 6.0, "planned"), ("a", 0.0, "constrained")]
