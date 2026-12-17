"""The global per-symbol exposure cap counts working orders from their creation."""

from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(
    mode: str, *, cap: float | None, first_quantity: float = 1.0,
    next_open_gap: float | None = None,
):
    close = np.full((3, 2), 100.0)
    matrices = {field: close.copy() for field in "OHLC"}
    if next_open_gap is not None:
        for field in "OHLC":
            matrices[field][1, 0] = next_open_gap
    matrices["V"] = np.full((3, 2), 1000.0)
    matrices["is_in_universe"] = np.ones((3, 2), dtype=bool)
    strategies = []
    for name, field, symbol in (("A1", "entry_a1", 0), ("A2", "entry_a2", 0), ("B", "entry_b", 1)):
        entry = np.zeros((3, 2), dtype=bool)
        entry[0, symbol] = True
        matrices[field] = entry
        strategy = type(name, (), {
            "name": name, "side": "long", "entry_setup": field,
            "entry_time": "next_open", "exit_rule": "0", "setup_score": "1",
            "qty_type": "shares", "quantity": first_quantity if name == "A1" else 1.0,
            "max_positions": 1,
        })()
        strategies.append(strategy)
    options = {
        "working_orders_mode": mode,
        "use_prev_bar_for_entries": True,
        "allow_multi_strategy_same_symbol": True,
        "entry_order_days": 1,
    }
    if cap is not None:
        options["max_symbol_exposure"] = cap
    portfolio = compile_portfolio(strategies, matrices, options=options, initial_capital=1000.0)
    return run_simulation(portfolio, selector_mode="realtest", options=options)


@pytest.mark.parametrize("mode", ["creation_time"])
def test_symbol_cap_blocks_cumulative_same_symbol_but_allows_other_symbol(mode: str) -> None:
    assert _run(mode, cap=None).active.astype(int).tolist() == [[1, 0], [1, 0], [0, 1]]
    assert _run(mode, cap=0.15).active.astype(int).tolist() == [[1, 0], [0, 0], [0, 1]]


@pytest.mark.parametrize("mode", ["creation_time"])
def test_symbol_cap_blocks_oversized_entry_but_allows_smaller_peer(mode: str) -> None:
    assert _run(mode, cap=0.15, first_quantity=2.0).active.astype(int).tolist() == [
        [0, 0], [1, 0], [0, 1]
    ]


def test_creation_time_symbol_cap_uses_order_price_before_opening_gap() -> None:
    creation = _run("creation_time", cap=0.15, next_open_gap=200.0)
    assert creation.active.astype(int).tolist() == [[1, 0], [0, 0], [0, 1]]
    assert creation.fill_price[0, 0] == pytest.approx(200.0)
