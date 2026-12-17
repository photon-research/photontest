import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results


def _strategy(name: str, expression: str) -> AdvancedStrategy:
    return AdvancedStrategy(
        name=name,
        side="long",
        entry_setup="",
        exit_rule="",
        position_mode="target",
        quantity_expr=expression,
        qty_type="shares",
        entry_time="this_close",
        exit_time="this_close",
    )


def test_same_symbol_contributions_reverse_independently_with_exact_account_equity():
    prices = np.asarray([[100.0], [110.0]])
    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.full_like(prices, 1_000_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "target_a": np.asarray([[2.0], [-2.0]]),
        "target_b": np.asarray([[-1.0], [1.0]]),
    }
    compiled = compile_portfolio(
        [_strategy("a", "target_a"), _strategy("b", "target_b")],
        matrices,
        options={},
        initial_capital=1_000.0,
        symbols=["SPY"],
    )

    state = run_simulation(
        compiled, selector_mode="realtest", options={"liquidate_on_end": False}
    )

    assert state.target_state is not None
    signed = state.target_state.sides[:, 0] * state.shares[:, 0]
    assert signed.tolist() == [-2.0, 1.0]
    assert signed.sum() == -1.0
    assert np.abs(signed).sum() == 3.0
    assert state.equity_curves[-1, 0] == pytest.approx(1_010.0)
    assert sum(episode.gross_pnl for episode in state.target_state.episodes) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("left", "right", "expected_external"),
    [(10.0, -10.0, 0.0), (10.0, -4.0, 6.0)],
)
def test_same_symbol_uses_one_external_net_fill_and_internal_attribution(
    left: float, right: float, expected_external: float
) -> None:
    prices = np.asarray([[100.0]])
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(), "C": prices.copy(),
        "V": np.full_like(prices, 1_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "left": np.asarray([[left]]), "right": np.asarray([[right]]),
    }
    portfolio = compile_portfolio(
        [_strategy("left", "left"), _strategy("right", "right")],
        matrices,
        options={},
        initial_capital=10_000.0,
        symbols=["SPY"],
    )
    state = run_simulation(
        portfolio,
        options={
            "liquidate_on_end": False,
            "fee_model": "commission",
            "commission_fixed": 2.0,
        },
    )
    assert state.target_state is not None
    attribution_fills = [
        fill for fill in state.target_state.fills
        if fill.get("record_type") == "target_attribution_fill"
    ]
    external_fills = [
        fill for fill in state.target_state.fills
        if fill.get("record_type") == "target_external_fill"
    ]
    assert len(attribution_fills) == 2
    assert sum(fill["signed_quantity"] for fill in attribution_fills) == expected_external
    assert len(external_fills) == (1 if expected_external else 0)
    if external_fills:
        assert external_fills[0]["signed_quantity"] == expected_external
        assert external_fills[0]["commission"] == pytest.approx(2.0)
    metrics = build_results(state, portfolio)[-1]["target"]["metrics"]
    assert metrics["filled_notional"] == pytest.approx(abs(expected_external) * 100.0)
    assert state.cash[0] == pytest.approx(
        10_000.0 - expected_external * 100.0 - (2.0 if expected_external else 0.0)
    )
