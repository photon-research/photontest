from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _missing_next_open_matrices() -> dict[str, np.ndarray]:
    prices = np.asarray([[100.0], [np.nan], [200.0], [200.0]])
    return {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "V": np.asarray([[1_000.0], [0.0], [1_000.0], [1_000.0]]),
        "entry": np.asarray([[True], [False], [False], [False]]),
        "is_in_universe": np.ones((4, 1), dtype=bool),
    }


def _quantity_strategy(expression: str) -> AdvancedStrategy:
    return AdvancedStrategy(
        name="quantity_context",
        side="long",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
        quantity_expr=expression,
        allow_missing_bar=True,
        entry_setup="entry",
        entry_time="next_open",
        exit_rule="False",
    )


@pytest.mark.parametrize(
    ("expression", "compiled_kind"),
    [("C", "matrix"), ("C + 0 * NetExp", "runtime")],
)
@pytest.mark.parametrize(
    ("timing", "expected_shares"),
    [("setup_bar", 100.0)],  # fill_bar (200 shares from the fill bar's close) is refused since Wave Q4
)
def test_delayed_next_open_quantity_uses_selected_source_context(
    expression: str,
    compiled_kind: str,
    timing: str,
    expected_shares: float,
) -> None:
    options = {
        "use_prev_bar_for_entries": True,
        "timeframe": "1d",
        "entry_quantity_expr_timing": timing,
    }
    portfolio = compile_portfolio(
        [_quantity_strategy(expression)],
        _missing_next_open_matrices(),
        options=options,
        initial_capital=100_000.0,
    )
    compiled = portfolio.strategies[0]
    if compiled_kind == "matrix":
        assert compiled.quantity_matrix is not None
        assert compiled.quantity_ast is None
    else:
        assert compiled.quantity_matrix is None
        assert compiled.quantity_ast is not None

    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={**options, "liquidate_on_end": False},
    )

    assert state.shares[0, 0] == pytest.approx(expected_shares)


def test_full_rt_default_uses_setup_bar_quantity_context() -> None:
    options = {
        "use_prev_bar_for_entries": True,
        "timeframe": "1d",
        "full_rt_compatibility": True,
    }
    portfolio = compile_portfolio(
        [_quantity_strategy("C")],
        _missing_next_open_matrices(),
        options=options,
        initial_capital=100_000.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={**options, "liquidate_on_end": False},
    )

    assert state.shares[0, 0] == pytest.approx(100.0)
