from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.allocator import allocate_entries_global
from photontest.engine.compiler import compile_portfolio


def _compile_stats_group(members, **option_overrides):
    matrices = {
        "O": np.ones((2, 1), dtype=np.float64),
        "H": np.ones((2, 1), dtype=np.float64),
        "L": np.ones((2, 1), dtype=np.float64),
        "C": np.ones((2, 1), dtype=np.float64),
        "is_in_universe": np.ones((2, 1), dtype=bool),
        "entry": np.ones((2, 1), dtype=bool),
    }
    strategies = [
        AdvancedStrategy(
            name=name,
            side="long",
            entry_setup="entry",
            exit_rule="false",
            max_positions=1,
            qty_type="shares",
            quantity=1.0,
        )
        for name in ("one", "two")
    ]
    options = {
        "use_prev_bar_for_entries": False,
        "stats_groups": {
            "Combined": {"members": members, "max_same_symbol": 1}
        },
    }
    options.update(option_overrides)
    return compile_portfolio(
        strategies,
        matrices,
        options=options,
        initial_capital=100.0,
    )


@pytest.mark.parametrize("members", [["ALL"], ("all",), {"*"}])
def test_singleton_collection_stats_group_wildcards_match_string_form(members):
    expected = _compile_stats_group("ALL").stats_group_members
    actual = _compile_stats_group(members).stats_group_members

    np.testing.assert_array_equal(actual, expected)


def test_mixed_stats_group_wildcard_collection_remains_an_error():
    with pytest.raises(ValueError, match="unresolved member 'ALL'"):
        _compile_stats_group(
            ["ALL", "one"], allow_unresolved_group_members=True
        )


def test_stats_group_max_same_symbol_blocks_third_strategy_in_group():
    # 3 strategies, 1 bar, 1 symbol. All 3 want the same symbol.
    S, D, N = 3, 1, 1
    entry_signals = np.ones((S, D, N), dtype=bool)
    setup_scores = np.asarray([[[1.0]], [[2.0]], [[3.0]]], dtype=np.float64)
    setup_skip_packed = np.zeros((S, D, N), dtype=bool)
    is_in_universe = np.ones((D, N), dtype=bool)
    state_active = np.zeros((S, N), dtype=bool)
    state_pend_entry = np.zeros((S, N), dtype=bool)
    state_exited_this_bar = np.zeros((S, N), dtype=bool)
    state_was_active_prev_close = np.zeros((S, N), dtype=bool)
    max_positions = np.full(S, 10, dtype=np.int32)
    pending_count_by_strat = np.zeros(S, dtype=np.int32)
    max_setups = max_positions.copy()

    # One stats group including all 3 strategies, max_same_symbol=2.
    stats_group_members = np.ones((1, S), dtype=bool)
    stats_group_max_same_symbol = np.asarray([2], dtype=np.int32)

    sched_mask, _, _ = allocate_entries_global(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=np.full((S, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(S, dtype=np.int32),
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        max_positions=max_positions,
        pending_count_by_strat=pending_count_by_strat,
        max_setups=max_setups,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=True,
        entry_require_flat_prev_close=True,
        allow_multi_strategy_same_symbol=True,
        sides=np.ones(S, dtype=np.int32),
        allow_opposite_same_sym=True,
    )
    assert int(np.count_nonzero(sched_mask)) == 2


def test_stats_group_max_same_symbol_counts_existing_active_positions():
    # 2 strategies in same group, max_same_symbol=1. One is already active in symbol 0.
    S, D, N = 2, 1, 1
    entry_signals = np.ones((S, D, N), dtype=bool)
    setup_scores = np.asarray([[[1.0]], [[2.0]]], dtype=np.float64)
    setup_skip_packed = np.zeros((S, D, N), dtype=bool)
    is_in_universe = np.ones((D, N), dtype=bool)
    state_active = np.zeros((S, N), dtype=bool)
    state_active[0, 0] = True
    state_pend_entry = np.zeros((S, N), dtype=bool)
    state_exited_this_bar = np.zeros((S, N), dtype=bool)
    state_was_active_prev_close = np.zeros((S, N), dtype=bool)
    max_positions = np.full(S, 10, dtype=np.int32)
    pending_count_by_strat = np.zeros(S, dtype=np.int32)
    max_setups = max_positions.copy()

    stats_group_members = np.ones((1, S), dtype=bool)
    stats_group_max_same_symbol = np.asarray([1], dtype=np.int32)

    sched_mask, _, _ = allocate_entries_global(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=np.full((S, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(S, dtype=np.int32),
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        max_positions=max_positions,
        pending_count_by_strat=pending_count_by_strat,
        max_setups=max_setups,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=True,
        entry_require_flat_prev_close=True,
        allow_multi_strategy_same_symbol=True,
        sides=np.ones(S, dtype=np.int32),
        allow_opposite_same_sym=True,
    )
    assert bool(sched_mask[0, 0]) is False  # already active
    assert bool(sched_mask[1, 0]) is False  # blocked by max_same_symbol=1
