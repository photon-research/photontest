"""Tracker isolation (driver E.4) inside the entry allocators.

A tracker must not change a real strategy's trades, shares or active flags. These cover
two running views that real candidates shared with trackers: the RealTest allocator's
MaxSameCat count and the global selector's tie order between equal-score candidates.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(days: int, symbols: int, *, price: float = 100.0, **extra):
    px = np.full((days, symbols), price, dtype=np.float64)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones((days, symbols), dtype=bool)
    matrices.update(extra)
    return matrices


def _strategy(name: str, entry_setup: str, *, is_tracker: bool = False, **overrides):
    values = dict(
        name=name,
        side="long",
        entry_setup=entry_setup,
        setup_score="1",
        exit_rule="False",
        max_positions=3,
        qty_type="shares",
        quantity=1.0,
        is_tracker=is_tracker,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _run(
    strategies,
    matrices,
    *,
    selector_mode: str,
    initial_capital: float = 100_000.0,
    **options,
):
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=initial_capital,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    return run_simulation(
        portfolio,
        selector_mode=selector_mode,
        options={"fee_bps": 0.0, "slippage_bps": 0.0, **options},
    )


def _rows(state, index: int):
    return (
        state.trades[index],
        np.asarray(state.shares[index]).tolist(),
        np.asarray(state.active[index]).astype(int).tolist(),
    )


def _category_run(strategies, matrices, *, max_same_cat: int, categories, **options):
    return _run(
        strategies,
        matrices,
        selector_mode="realtest",
        bar_core="off",  # the compiled core refuses max_same_cat
        max_same_cat=max_same_cat,
        symbol_categories=list(categories),
        **options,
    )


@pytest.mark.parametrize("extra", [{}, {"working_orders_mode": "creation_time"}])
def test_realtest_max_same_cat_ignores_tracker_accepts(extra) -> None:
    tracker_entry = np.array([[True, False], [False, False]])
    real_entry = np.array([[False, True], [False, False]])
    matrices = _matrices(2, 2, tracker_entry=tracker_entry, real_entry=real_entry)
    tracker = _strategy("Shadow", "tracker_entry", is_tracker=True)
    real = _strategy("Real", "real_entry")

    alone = _category_run([real], matrices, max_same_cat=1, categories=(1, 1), **extra)
    together = _category_run(
        [tracker, real], matrices, max_same_cat=1, categories=(1, 1), **extra
    )

    assert _rows(alone, 0)[2] == [0, 1]
    assert _rows(together, 1) == _rows(alone, 0)
    assert _rows(together, 0)[2] == [1, 0]


def test_realtest_max_same_cat_ignores_several_tracker_accepts() -> None:
    tracker_entry = np.array([[True, True, False], [False, False, False]])
    real_entry = np.array([[False, False, True], [False, False, False]])
    matrices = _matrices(2, 3, tracker_entry=tracker_entry, real_entry=real_entry)
    tracker = _strategy("Shadow", "tracker_entry", is_tracker=True)
    real = _strategy("Real", "real_entry")

    alone = _category_run([real], matrices, max_same_cat=2, categories=(1, 1, 1))
    together = _category_run(
        [tracker, real], matrices, max_same_cat=2, categories=(1, 1, 1)
    )

    assert _rows(alone, 0)[2] == [0, 0, 1]
    assert _rows(together, 1) == _rows(alone, 0)
    assert _rows(together, 0)[2] == [1, 1, 0]


def test_realtest_max_same_cat_tracker_view_is_unchanged() -> None:
    # The tracker side keeps counting every accept of the call, its own and real ones.
    tracker_entry = np.array([[True, True, False], [False, False, False]])
    real_entry = np.array([[False, False, True], [False, False, False]])
    matrices = _matrices(2, 3, tracker_entry=tracker_entry, real_entry=real_entry)
    tracker = _strategy("Shadow", "tracker_entry", is_tracker=True)
    real = _strategy("Real", "real_entry")

    tracker_first = _category_run(
        [tracker, real], matrices, max_same_cat=1, categories=(1, 1, 1)
    )
    real_first = _category_run(
        [real, tracker], matrices, max_same_cat=1, categories=(1, 1, 1)
    )

    assert sum(_rows(tracker_first, 0)[2]) == 1
    assert _rows(real_first, 0)[2] == [0, 0, 1]
    assert _rows(real_first, 1)[2] == [0, 0, 0]


def _global_run(strategies, matrices, *, bar_core: str):
    return _run(
        strategies,
        matrices,
        selector_mode="global",
        initial_capital=1e9,
        bar_core=bar_core,
        allow_multi_strategy_same_symbol=False,
    )


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("tracker_first", [True, False])
@pytest.mark.parametrize("seed", [0, 1])
def test_global_selector_tie_order_ignores_tracker_rows(bar_core, tracker_first, seed) -> None:
    # A and B tie exactly on every symbol (score 1000 swamps the strategy tie-break), so
    # the sort alone decides which of them takes each symbol.
    symbols = 60
    rng = np.random.default_rng(seed)
    all_entry = np.zeros((2, symbols), dtype=bool)
    all_entry[0, :] = True
    tracker_entry = np.zeros((2, symbols), dtype=bool)
    tracker_entry[0, rng.choice(symbols, size=25, replace=False)] = True
    matrices = _matrices(
        2,
        symbols,
        all_entry=all_entry,
        tracker_entry=tracker_entry,
        score=np.full((2, symbols), 1000.0),
    )
    a = _strategy("A", "all_entry", setup_score="score", max_positions=1000)
    b = _strategy("B", "all_entry", setup_score="score", max_positions=1000)
    tracker = _strategy(
        "T", "tracker_entry", is_tracker=True, setup_score="score", max_positions=1000
    )
    strategies = [tracker, a, b] if tracker_first else [a, b, tracker]
    ia, ib, it = (1, 2, 0) if tracker_first else (0, 1, 2)

    alone = _global_run([a, b], matrices, bar_core=bar_core)
    tracker_alone = _global_run([tracker], matrices, bar_core=bar_core)
    together = _global_run(strategies, matrices, bar_core=bar_core)

    assert _rows(together, ia) == _rows(alone, 0)
    assert _rows(together, ib) == _rows(alone, 1)
    assert _rows(together, it) == _rows(tracker_alone, 0)
    if bar_core == "auto":
        assert (alone.core_path, together.core_path) == ("core", "core")
        loop = _global_run(strategies, matrices, bar_core="off")
        for index in range(3):
            assert _rows(together, index) == _rows(loop, index)
