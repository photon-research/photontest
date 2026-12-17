"""Strategy symbol scope limits execution while formulas see the full panel."""
from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(*, mode, bar_core, symbols, timing="next_open", expression="0.25"):
    prices = np.full((4, 2), 100.0)
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["V"] = np.full_like(prices, 1_000_000.0)
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    strategy = AdvancedStrategy(
        name="restricted", side="long", symbols=symbols, position_mode=mode,
        entry_setup="" if mode == "target" else "1",
        exit_rule="" if mode == "target" else "0",
        quantity_expr=expression, qty_type="weight" if mode == "target" else "percent",
        entry_time=timing, exit_time=timing, max_positions=2,
    )
    options = {"bar_core": bar_core, "liquidate_on_end": False}
    portfolio = compile_portfolio(
        [strategy], matrices, symbols=["AAA", "BBB"], options=options,
        initial_capital=10_000.0,
    )
    portfolio.symbols = ["AAA", "BBB"]
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    assert state.core_path == ("core" if bar_core == "auto" else None)
    return state


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("timing", ["next_open", "this_close", "next_close"])
@pytest.mark.parametrize("expression", ["0.25", "0.25 + Shares * 0", "Round(Equity / 400) / 100"])
def test_target_honours_strategy_symbols(bar_core, timing, expression):
    state = _run(mode="target", bar_core=bar_core, symbols=["AAA"],
                 timing=timing, expression=expression)

    assert state.shares[0].tolist() == [25.0, 0.0]
    assert {fill["symbol"] for fill in state.target_state.fills} == {"AAA"}
    assert {item.symbol for item in state.target_state.adjustments} == {"AAA"}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_ordinary_strategy_symbols_control(bar_core):
    state = _run(mode="orders", bar_core=bar_core, symbols=["AAA"])

    assert state.shares[0].tolist() == [25.0, 0.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", ["target", "orders"])
@pytest.mark.parametrize("symbols", [None, ["BBB"], ["MISSING"]])
def test_symbol_scope_preserves_unrestricted_and_other_scopes(bar_core, mode, symbols):
    state = _run(mode=mode, bar_core=bar_core, symbols=symbols)

    expected = {
        None: [25.0, 25.0],
        ("BBB",): [0.0, 25.0],
        ("MISSING",): [0.0, 0.0],
    }[None if symbols is None else tuple(symbols)]
    assert state.shares[0].tolist() == expected


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_target_scoped_formula_still_sees_the_full_panel(bar_core):
    state = _run(mode="target", bar_core=bar_core, symbols=["AAA"],
                 expression="0.50 / #Sum(C > 0)")

    assert state.shares[0].tolist() == [25.0, 0.0]
