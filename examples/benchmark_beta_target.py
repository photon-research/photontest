"""Runnable target-mode benchmark-beta example with a VXX-like override."""
from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.beta_policy import calculate_beta_policy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.target_planning import (
    TargetBetaConstraints,
    TargetRequest,
    TargetStrategyInput,
    plan_targets,
)


def main() -> None:
    rng = np.random.default_rng(17)
    spy_returns = rng.normal(0.0004, 0.01, 40)
    equity_returns = 1.2 * spy_returns + rng.normal(0.0, 0.004, 40)
    vxx_returns = -3.5 * spy_returns + rng.normal(0.0, 0.02, 40)
    prices = 100.0 * np.exp(np.cumsum(np.column_stack([equity_returns, vxx_returns, spy_returns]), axis=0))
    targets = np.tile(np.asarray([[0.70, 0.20, 0.0]]), (len(prices), 1))
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(), "C": prices.copy(),
        "V": np.full_like(prices, 1_000_000.0),
        "is_in_universe": np.ones_like(prices, dtype=np.bool_), "target": targets,
    }
    strategy = AdvancedStrategy(
        name="allocator", position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr="target", qty_type="weight", entry_time="this_close", exit_time="this_close",
    )
    portfolio = compile_portfolio([strategy], matrices, options={}, initial_capital=100_000.0)
    portfolio.symbols = ["EQUITY", "VXX", "SPY"]
    portfolio.bar_dates = list(range(len(prices)))
    portfolio.beta_calculation = calculate_beta_policy(
        prices,
        symbols=portfolio.symbols,
        dates=portfolio.bar_dates,
        policy={
            "benchmark": "SPY", "lookback": 20, "min_periods": 10,
            "min_net_beta_exposure": -0.25, "max_net_beta_exposure": 0.75,
            "max_gross_beta_exposure": 1.25, "overrides": {"VXX": -4.0},
        },
    )
    state = run_simulation(
        portfolio, selector_mode="realtest", options={"liquidate_on_end": False}
    )

    interval_plans = {}
    for label, minimum, maximum in (
        ("asymmetric", -0.25, 0.75), ("symmetric", -0.50, 0.50)
    ):
        interval_plans[label] = plan_targets(
            TargetRequest(
                owner_id="example", decision_id=label, execution_boundary="this_close",
                session_id="synthetic", capital=100_000.0,
                prices={"EQUITY": 100.0, "VXX": 100.0},
                strategies=(TargetStrategyInput(
                    name="allocator", qty_type="weight",
                    raw_targets={"EQUITY": 0.70, "VXX": 0.20},
                ),),
                beta_constraints=TargetBetaConstraints(
                    betas={"EQUITY": 1.2, "VXX": -4.0},
                    sources={"EQUITY": "rolling", "VXX": "override"},
                    min_net_beta_exposure=minimum, max_net_beta_exposure=maximum,
                    max_gross_beta_exposure=1.25,
                ),
            )
        )

    print("requested_weights", {"EQUITY": 0.70, "VXX": 0.20})
    for label, plan in interval_plans.items():
        print(label, {row.symbol: round(row.constrained_target_quantity * 100 / 100_000, 4) for row in plan.adjustments})
    print("raw_net_weight", 0.90, "gross_weight", 0.90)
    print("requested_net_beta", round(0.70 * 1.2 + 0.20 * -4.0, 4))
    print("forced_target_reductions", state.beta_constraint_counts["forced_target_reduction_count"])
    print("final_beta", state.beta_exposure_series[-1])


if __name__ == "__main__":
    main()
