from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.beta_policy import calculate_beta_policy


def _run(
    targets: np.ndarray,
    *,
    qty_type: str = "shares",
    options: dict | None = None,
    initial_capital: float = 1_000.0,
):
    target_matrix = np.asarray(targets, dtype=np.float64)
    if target_matrix.ndim == 1:
        target_matrix = target_matrix[:, None]
    d, n = target_matrix.shape
    prices = np.full((d, n), 100.0, dtype=np.float64)
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=np.bool_),
        "target": target_matrix,
    }
    strategy = AdvancedStrategy(
        name="allocator",
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr="target",
        qty_type=qty_type,
        entry_time="this_close",
        exit_time="this_close",
    )
    compiled = compile_portfolio(
        [strategy], matrices, options={}, initial_capital=initial_capital
    )
    compiled.symbols = [f"S{j}" for j in range(n)]
    return run_simulation(
        compiled,
        selector_mode="realtest",
        options={"liquidate_on_end": False, **(options or {})},
    )


@pytest.mark.parametrize("qty_type", ["percent", "weight"])
def test_fractional_target_units_share_one_native_scale(qty_type: str) -> None:
    state = _run(np.asarray([0.25]), qty_type=qty_type)
    assert state.shares[0, 0] == 2.0
    assert state.cash[0] == 800.0


def test_value_target_converts_through_price_and_point_value() -> None:
    state = _run(
        np.asarray([500.0]),
        qty_type="value",
        options={"point_value": 2.0},
    )
    assert state.shares[0, 0] == 2.0
    assert state.cash[0] == 600.0


def test_target_driver_applies_causal_beta_projection() -> None:
    d, n = 4, 2
    prices = np.asarray(
        [[100.0, 100.0], [102.0, 101.0], [104.0, 102.0], [106.0, 103.0]]
    )
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "target": np.tile(np.asarray([[0.20, 0.0]]), (d, 1)),
    }
    strategy = AdvancedStrategy(
        name="allocator",
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr="target",
        qty_type="weight",
        entry_time="this_close",
        exit_time="this_close",
    )
    portfolio = compile_portfolio(
        [strategy], matrices, options={}, initial_capital=10_000.0
    )
    portfolio.symbols = ["AAA", "SPY"]
    portfolio.bar_dates = list(range(d))
    portfolio.beta_calculation = calculate_beta_policy(
        prices,
        symbols=portfolio.symbols,
        dates=portfolio.bar_dates,
        policy={
            "benchmark": "SPY",
            "lookback": 3,
            "min_periods": 2,
            "max_net_beta_exposure": 0.20,
            "overrides": {"AAA": 2.0},
        },
    )

    state = run_simulation(
        portfolio, selector_mode="realtest", options={"liquidate_on_end": False}
    )

    assert state.target_state is not None
    assert any(
        adjustment.reason == "max_net_beta_exposure"
        for adjustment in state.target_state.adjustments
    )
    assert state.beta_constraint_counts["forced_target_reduction_count"] > 0


def test_target_tracker_is_excluded_from_real_beta_projection() -> None:
    d, n = 4, 2
    prices = np.asarray(
        [[100.0, 100.0], [102.0, 101.0], [104.0, 102.0], [106.0, 103.0]]
    )
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "target": np.tile(np.asarray([[0.20, 0.0]]), (d, 1)),
    }
    strategies = [
        AdvancedStrategy(
            name="real",
            position_mode="target",
            side="long",
            entry_setup="",
            exit_rule="",
            quantity_expr="target",
            qty_type="weight",
            entry_time="this_close",
            exit_time="this_close",
        ),
        AdvancedStrategy(
            name="tracker",
            position_mode="target",
            side="long",
            entry_setup="",
            exit_rule="",
            quantity_expr="-target",
            qty_type="weight",
            entry_time="this_close",
            exit_time="this_close",
            is_tracker=True,
        ),
    ]
    portfolio = compile_portfolio(
        strategies, matrices, options={}, initial_capital=10_000.0
    )
    portfolio.symbols = ["AAA", "SPY"]
    portfolio.bar_dates = list(range(d))
    portfolio.beta_calculation = calculate_beta_policy(
        prices,
        symbols=portfolio.symbols,
        dates=portfolio.bar_dates,
        policy={
            "benchmark": "SPY",
            "lookback": 3,
            "min_periods": 2,
            "max_net_beta_exposure": 0.20,
            "overrides": {"AAA": 2.0},
        },
    )

    state = run_simulation(
        portfolio, selector_mode="realtest", options={"liquidate_on_end": False}
    )

    assert state.target_state is not None
    tracker_adjustments = [
        adjustment
        for adjustment in state.target_state.adjustments
        if adjustment.strategy_name == "tracker"
    ]
    assert tracker_adjustments
    assert all(adjustment.risk_beta is None for adjustment in tracker_adjustments)
    assert all("beta" not in adjustment.reason for adjustment in tracker_adjustments)
    external_net = sum(
        float(fill["external_signed_quantity"])
        for fill in state.target_state.fills
        if fill.get("record_type") == "target_external_fill"
    )
    real_signed = float(state.target_state.sides[0, 0] * state.shares[0, 0])
    assert external_net == pytest.approx(real_signed)


@pytest.mark.parametrize(
    ("target", "options", "expected"),
    [
        (20.0, {}, 10.0),
        (8.0, {"min_free_cash": 300.0}, 7.0),
        (6.0, {"max_invested": 500.0}, 5.0),
    ],
)
def test_account_cash_and_invested_limits_clip_target_increases(
    target: float, options: dict, expected: float
) -> None:
    state = _run(np.asarray([target]), options=options)
    assert state.shares[0, 0] == expected
    assert state.cash[0] == 1_000.0 - 100.0 * expected


def test_cash_is_reserved_across_symbols_in_one_target_decision() -> None:
    state = _run(np.asarray([[6.0, 6.0]]))
    assert state.shares[0].tolist() == [5.0, 5.0]
    assert state.cash[0] == 0.0


def test_target_formula_failure_rejects_the_whole_decision_without_mutation() -> None:
    prices = np.asarray([[100.0]])
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(), "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
    }
    strategy = AdvancedStrategy(
        name="broken",
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr="pow(10, 400)",  # infinite; 1 / 0 is 0 (divide_values)
        qty_type="shares",
        entry_time="this_close",
        exit_time="this_close",
    )
    portfolio = compile_portfolio(
        [strategy], matrices, options={}, initial_capital=1_000.0
    )
    portfolio.symbols = ["S0"]
    state = run_simulation(portfolio, options={"liquidate_on_end": False})
    assert state.target_state is not None
    assert not state.active[0, 0]
    assert state.target_state.fills == []
    assert state.target_state.decisions[0]["status"] == "error"


def test_deadband_suppresses_small_increase_but_not_flatten() -> None:
    state = _run(
        np.asarray([2.0, 2.4, 0.0]),
        options={
            "qty_lot_size": 0.1,
            "target_policy": {"min_delta_weight": 0.05},
        },
    )
    assert not state.active[0, 0]
    assert state.target_state is not None
    assert [item.reason for item in state.target_state.adjustments] == [
        "planned",
        "below_target_minimum",
        "planned",
    ]


def test_symbol_cap_limits_increase_and_deadband_suppresses_discretionary_trim() -> None:
    state = _run(
        np.asarray([8.0, 2.0]),
        options={
            "max_symbol_exposure": 0.5,
            "target_policy": {"min_delta_weight": 0.4},
        },
    )
    assert state.active[0, 0]
    assert state.shares[0, 0] == 5.0
    assert state.target_state is not None
    assert state.target_state.adjustments[0].approved_delta == 5.0
    assert state.target_state.adjustments[1].approved_delta == 0.0
    assert state.target_state.adjustments[1].reason == "below_target_minimum"


def test_symbol_cap_is_also_enforced_for_ordinary_order_strategies() -> None:
    prices = np.full((2, 1), 100.0, dtype=np.float64)
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "entry": np.asarray([[True], [False]]),
    }
    strategy = AdvancedStrategy(
        name="ordinary",
        side="long",
        entry_setup="entry",
        exit_rule="0",
        quantity=3.0,
        qty_type="shares",
        entry_time="this_close",
    )
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )

    state = run_simulation(
        portfolio,
        options={
            "use_prev_bar_for_entries": False,
            "max_symbol_exposure": 0.2,
            "liquidate_on_end": False,
        },
    )

    assert not state.active[0, 0]


def test_one_strategy_can_hold_opposite_sides_across_symbols() -> None:
    state = _run(np.asarray([[2.0, -3.0]]))
    assert state.target_state is not None
    assert state.target_state.sides[0].tolist() == [1, -1]
    assert state.shares[0].tolist() == [2.0, 3.0]
    assert state.equity_curves[-1, 0] == 1_000.0


def test_partial_fill_remainder_is_projected_and_converges_without_duplication() -> None:
    # D8: each bar's budget is the previous bar's volume x 0.002 = 2 shares, none on bar 0: 2 + 2 + 1.
    state = _run(
        np.asarray([5.0, 5.0, 5.0, 5.0]),
        options={"max_volume_participation": 0.002},
    )
    assert state.shares[0, 0] == 5.0
    assert state.target_state is not None
    assert state.target_state.working_orders == {}
    assert [item.approved_delta for item in state.target_state.adjustments] == [5.0]


def test_competing_strategies_reduce_before_increases_under_shared_gross_cap() -> None:
    prices = np.full((2, 1), 100.0, dtype=np.float64)
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(), "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=np.bool_),
        "target_a": np.asarray([[5.0], [0.0]]),
        "target_b": np.asarray([[5.0], [5.0]]),
    }

    def strategy(name: str, expression: str, score: float):
        return AdvancedStrategy(
            name=name,
            position_mode="target",
            side="long",
            entry_setup="",
            exit_rule="",
            quantity_expr=expression,
            qty_type="shares",
            entry_time="this_close",
            exit_time="this_close",
            strategy_score=score,
        )

    compiled = compile_portfolio(
        [strategy("first", "target_a", 2.0), strategy("second", "target_b", 1.0)],
        matrices,
        options={},
        initial_capital=1_000.0,
    )
    compiled.symbols = ["S0"]
    state = run_simulation(
        compiled,
        selector_mode="realtest",
        options={
            "exposure_mode": "weight",
            "max_gross_exposure": 0.5,
            "liquidate_on_end": False,
        },
    )

    assert state.target_state is not None
    assert state.shares[:, 0].tolist() == [0.0, 5.0]
    assert state.target_state.sides[:, 0].tolist() == [0, 1]
    assert state.equity_curves[-1, 0] == 1_000.0


def test_absolute_dollar_caps_bind_the_planner_like_weight_caps() -> None:
    """TGT-7: in the absolute exposure mode a dollar cap binds the planner at the same
    fraction of its capital (it read 500 dollars as 500 times the capital, planned the whole
    target and left it working every bar while the execution check refused it)."""
    absolute = _run(np.asarray([10.0, 10.0]), options={"max_gross_exposure": 500.0})
    weight = _run(np.asarray([10.0, 10.0]),
                  options={"exposure_mode": "weight", "max_gross_exposure": 0.5})
    assert absolute.shares[0, 0] == weight.shares[0, 0] == 5.0
    assert absolute.target_state is not None
    assert absolute.target_state.working_orders == {}


@pytest.mark.parametrize("options", [{"fixed_sizing_capital": 500.0}, {"capital_factor": 0.5}])
def test_capital_sizing_sizes_targets_on_the_sizing_capital(options: dict) -> None:
    """TGT-8: capital sizing sizes a weight target on the sizing capital, as it sizes
    ordinary entries (a weight of 1.0 sized on the full 1,000 of equity)."""
    state = _run(np.asarray([1.0]), qty_type="weight", options=options)
    assert state.shares[0, 0] == 5.0
    assert state.target_state is not None
    assert state.target_state.decisions[0]["capital"] == 500.0


def test_missing_reference_price_holds_the_symbol_with_one_warning() -> None:
    """TGT-2: a symbol without a reference price is held with one runtime warning; the
    other symbols of the decision trade (the decision failed as a whole, silently)."""
    prices = np.asarray([[100.0, np.nan], [100.0, 100.0]])
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(), "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "target": np.full_like(prices, 3.0),
    }
    strategy = AdvancedStrategy(
        name="allocator", position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr="target", qty_type="shares", entry_time="this_close", exit_time="this_close",
    )
    portfolio = compile_portfolio([strategy], matrices, options={}, initial_capital=1_000.0)
    portfolio.symbols = ["S0", "S1"]
    warnings_: list[dict] = []
    state = run_simulation(portfolio, options={"liquidate_on_end": False, "_warning_sink": warnings_.append})
    assert state.target_state is not None
    decision = state.target_state.decisions[0]
    assert decision["status"] == "planned"
    assert decision["diagnostics"]["unpriced_symbols"] == ("S1",)
    assert state.shares[0].tolist() == [3.0, 3.0]
    held = [w for w in warnings_ if w["handler"] == "target_reference_price"]
    assert len(held) == 1 and held[0]["bar"] == 0 and held[0]["message"].endswith("held S1")


def test_account_model_without_shorting_never_opens_a_short_target() -> None:
    """TGT-12: under an account model without shorting a negative target closes the slot to
    flat and opens nothing (a long-declared target strategy used to open the short)."""
    state = _run(
        np.asarray([2.0, -3.0, -1.0, 1.0]),
        options={
            "market": "crypto_spot",
            "account_model": "usdt_crypto_spot",
            "instrument_metadata_by_symbol": {"S0": {"price_currency": "USDT", "point_value": 1}},
        },
    )
    assert state.target_state is not None
    reasons = [item.reason for item in state.target_state.adjustments]
    assert reasons == ["planned", "account_model:short_exposure", "account_model:short_exposure",
                       "planned"]
    assert [fill["signed_quantity"] for fill in state.target_state.fills
            if fill.get("record_type") == "target_attribution_fill"] == [2.0, -2.0, 1.0]
    assert state.shares[0, 0] == 1.0 and state.target_state.sides[0, 0] == 1


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_open_context_counts_a_short_target_as_short(bar_core) -> None:
    # TGT-13: the first open-phase exposure context used the strategies' declared sides,
    # so a short target position of a long-declared target strategy counted as long
    # exposure: a resting limit order filled at the open saw a 1,000 long book and was
    # refused by a 1,500 long cap although the account held no longs.
    d, n = 5, 2
    o = np.full((d, n), 100.0)
    o[2, 1] = 98.0
    c = np.full((d, n), 100.0)
    target = np.zeros((d, n))
    target[:, 0] = -10.0
    sig = np.zeros((d, n), dtype=bool)
    sig[0, 1] = True
    matrices = {"O": o, "H": np.maximum(o, c), "L": np.minimum(o, c), "C": c, "V": np.full((d, n), 1e6),
                "is_in_universe": np.ones((d, n), dtype=bool), "target": target, "sig": sig}
    allocator = AdvancedStrategy(name="allocator", position_mode="target", side="long", entry_setup="",
                                 exit_rule="", quantity_expr="target", qty_type="shares",
                                 entry_time="this_close", exit_time="this_close", symbols=["S0"])
    buyer = AdvancedStrategy(name="B", side="long", entry_setup="sig", entry_limit="99", exit_rule="False",
                             max_positions=1, qty_type="shares", quantity=10.0, symbols=["S1"])
    compiled = compile_portfolio([allocator, buyer], matrices, options={"use_prev_bar_for_entries": False},
                                 initial_capital=100_000.0, symbols=["S0", "S1"])
    state = run_simulation(compiled, selector_mode="realtest", options={
        "liquidate_on_end": False, "entry_order_days": 10,
        "max_long_net_exposure": 1500.0, "bar_core": bar_core})
    assert state.shares[1, 1] == 10.0
