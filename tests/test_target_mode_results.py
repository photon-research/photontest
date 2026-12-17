from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results


def _portfolio(*, target: bool, lead_bar: bool = False):
    prices = np.asarray([[100.0], [110.0], [120.0]])
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "target": np.asarray([[2.0], [2.0], [0.0]]),
        "entry": np.asarray([[True], [False], [False]]),
    }
    if lead_bar:  # a first bar with no target, so the next bar has a previous bar's volume (D8)
        matrices = {key: np.concatenate([np.zeros_like(value[:1]) if key in {"target", "entry"} else value[:1],
                                         value]) for key, value in matrices.items()}
    strategy = AdvancedStrategy(
        name="allocator",
        side="long",
        position_mode="target" if target else "orders",
        entry_setup="" if target else "entry",
        exit_rule="" if target else "bars_held >= 2",
        quantity_expr="target" if target else None,
        quantity=2.0,
        qty_type="shares",
        entry_time="this_close",
        exit_time="this_close" if target else None,
    )
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )
    portfolio.symbols = ["AAA"]
    portfolio.bar_dates = list(range(len(prices) + int(lead_bar)))
    return portfolio


def test_target_results_are_additive_and_keep_trades_compatible() -> None:
    portfolio = _portfolio(target=True)
    state = run_simulation(portfolio, options={"liquidate_on_end": False})

    strategy_result, portfolio_result = build_results(state, portfolio)

    assert strategy_result["trades"] == []
    assert portfolio_result["trades"] == []
    target = strategy_result["target"]
    assert target["schema_version"] == "photontest.target-result.v1"
    assert len(target["decisions"]) == 3
    assert len(target["adjustments"]) == 2  # unchanged middle target stays sparse
    assert len(target["orders"]) == 2
    assert len(target["fills"]) == 2
    assert len(target["trade_episodes"]) == 1
    assert target["trade_episodes"][0]["record_role"] == (
        "secondary_target_trade_episode"
    )
    assert portfolio_result["target"] == target


def test_ordinary_results_do_not_gain_target_fields() -> None:
    portfolio = _portfolio(target=False)
    state = run_simulation(
        portfolio,
        options={"use_prev_bar_for_entries": False, "liquidate_on_end": False},
    )

    results = build_results(state, portfolio)

    assert all("target" not in result for result in results)
