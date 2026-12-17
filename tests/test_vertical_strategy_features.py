from __future__ import annotations

import numpy as np
import pytest

from photontest.app_services.adapters.photontest_adapter import build_strategy_from_config
from photontest.app_services.domain.portfolio_config import StrategyConfig
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(*, bars: int = 8, symbols: int = 1) -> dict[str, np.ndarray]:
    close = np.full((bars, symbols), 100.0, dtype=np.float64)
    entry = np.zeros((bars, symbols), dtype=bool)
    entry[0, :] = True
    return {
        "O": close.copy(),
        "H": close.copy(),
        "L": close.copy(),
        "C": close,
        "entry": entry,
        "is_in_universe": np.ones((bars, symbols), dtype=bool),
    }


def _run(cfg: StrategyConfig):
    strategy = build_strategy_from_config(cfg)
    portfolio = compile_portfolio(
        [strategy],
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )
    return portfolio, run_simulation(
        portfolio, options={"slippage_bps": 0.0, "fee_bps": 0.0}
    )


def test_configured_partial_exit_reaches_trade_receipt() -> None:
    portfolio, state = _run(
        StrategyConfig(
            name="Partial",
            entry_setup="entry",
            exit_rule="bars_held >= 1",
            qty_type="shares",
            quantity=10.0,
            max_positions=1,
            exit_qty="0.3",
        )
    )

    assert portfolio.strategies[0].exit_qty_ast is not None
    first_exit = state.trades[0][0]
    assert first_exit["partial"] is True
    assert first_exit["shares"] == pytest.approx(3.0)


def test_configured_ordering_and_final_quantity_fields_reach_compiler_and_runtime() -> None:
    portfolio, state = _run(
        StrategyConfig(
            name="Dynamic",
            entry_setup="entry",
            exit_rule="bars_held >= 4",
            qty_type="shares",
            quantity=5.0,
            max_positions=1,
            entry_score="C",
            entry_time="this_close",
            qty_final="5",
        )
    )

    compiled = portfolio.strategies[0]
    assert compiled.entry_score_matrix is not None or compiled.entry_score_ast is not None
    assert compiled.qty_final_ast is not None
    assert state.trades[0][-1]["shares"] == pytest.approx(5.0)
