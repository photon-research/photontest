from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(*, bars: int = 3) -> dict[str, np.ndarray]:
    price = np.full((bars, 2), 100.0)
    return {
        "O": price.copy(),
        "H": price.copy(),
        "L": price.copy(),
        "C": price.copy(),
        "V": np.full((bars, 2), 1_000_000.0),
        "is_in_universe": np.ones((bars, 2), dtype=np.bool_),
        "entry": np.asarray([[True, True]] + [[False, False]] * (bars - 1)),
        "score": np.tile(np.asarray([[2.0, 1.0]]), (bars, 1)),
    }


def _strategy(**kwargs) -> AdvancedStrategy:
    return AdvancedStrategy(
        name="S",
        side="long",
        entry_setup="entry",
        exit_rule="false",
        setup_score="score",
        max_positions=2,
        max_per_turn=1,
        qty_type="shares",
        quantity=1.0,
        **kwargs,
    )


def _run(strategy: AdvancedStrategy, matrices=None, **options):
    portfolio = compile_portfolio(
        [strategy],
        matrices or _matrices(),
        options={"use_prev_bar_for_entries": False, "rt_selection_mode": "turns", **options},
        initial_capital=100_000.0,
    )
    return run_simulation(
        portfolio,
        selector_mode="realtest",
        options={"fee_bps": 0.0, "slippage_bps": 0.0, "rt_selection_mode": "turns", **options},
    )


def test_ordersum_counts_prior_accepted_orders_and_the_candidate():
    # native o10_count (1c26b1bd): the candidate's own order counts, so >= 1 skips every setup
    # and >= 2 lets only the first one enter
    assert not bool(np.any(_run(_strategy(setup_skip="OrderSum(1) >= 1")).active))
    state = _run(_strategy(setup_skip="OrderSum(1) >= 2"))
    assert bool(state.active[0, 0])
    assert not bool(state.active[0, 1])


def test_entryskip_sees_own_frozen_selection_and_consumes_slot():
    state = _run(_strategy(entry_skip="OrderSum(1) >= 1"))
    assert not bool(np.any(state.active))


def test_entryskip_nan_is_fail_closed():
    state = _run(_strategy(entry_skip="pow(-1, 0.5)"))  # NaN; 0 / 0 is 0 (divide_values)
    assert not bool(np.any(state.active))


def test_setupsum_supports_optional_current_symbol_filter():
    state = _run(
        _strategy(setup_skip="SetupSum(1, Symbol) > 1")
    )
    assert int(np.count_nonzero(state.active)) == 2


def test_carried_working_order_is_not_in_current_ordersum():
    matrices = _matrices(bars=4)
    matrices["entry"] = np.asarray(
        [[True, False], [False, True], [False, False], [False, False]],
        dtype=np.bool_,
    )
    matrices["limit_px"] = np.full((4, 2), 90.0)
    strategy = _strategy(
        entry_limit="limit_px",
        setup_skip="OrderSum(1) > 1",  # the candidate's own order counts one
    )
    # F1b findings fix working-order counting to creation-time; the old enable flag was unread.
    state = _run(
        strategy,
        matrices,
        working_orders_mode="creation_time",
        entry_order_days=10,
    )
    assert bool(state.pend_entry[0, 0])
    assert bool(state.pend_entry[0, 1])


import pytest


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_entryskip_ordersum_skips_a_cell_its_entry_score_dropped(bar_core):
    # SEL-3: under a Python selector a non-finite EntryScore drops the cell from the
    # creation order, but it stayed in the scheduled mask, so EntrySkip's OrderSum counted
    # it (2 orders) and skipped the one real order.
    matrices = _matrices()
    matrices["escore"] = np.tile(np.asarray([[np.nan, 1.0]]), (3, 1))
    strategy = AdvancedStrategy(
        name="S", side="long", entry_setup="entry", exit_rule="false", setup_score="score",
        entry_score="escore", entry_skip="OrderSum(1) >= 2", max_positions=2,
        qty_type="shares", quantity=1.0,
    )
    portfolio = compile_portfolio([strategy], matrices, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0)
    state = run_simulation(portfolio, selector_mode="sequential",
                           options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core})
    assert state.active[0].tolist() == [False, True]
