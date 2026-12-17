from __future__ import annotations

import numpy as np

from photontest.engine import codes
from photontest.engine.allocator import allocate_entries_global


def _base_inputs(S: int = 2, D: int = 1, N: int = 1):
    entry_signals = np.zeros((S, D, N), dtype=bool)
    setup_scores = np.zeros((S, D, N), dtype=np.float64)
    setup_skip_packed = np.zeros((S, D, N), dtype=bool)
    is_in_universe = np.ones((D, N), dtype=bool)
    state_active = np.zeros((S, N), dtype=bool)
    state_pend_entry = np.zeros((S, N), dtype=bool)
    state_exited_this_bar = np.zeros((S, N), dtype=bool)
    state_was_active_prev_close = np.zeros((S, N), dtype=bool)
    max_positions = np.ones(S, dtype=np.int32)
    extern_deps_ids = np.full((S, 1), -1, dtype=np.int32)
    extern_deps_counts = np.zeros(S, dtype=np.int32)
    pending_count_by_strat = np.zeros(S, dtype=np.int32)
    max_setups = np.full(S, 100, dtype=np.int32)
    stats_group_members = np.zeros((0, S), dtype=bool)
    stats_group_max_same_symbol = np.zeros((0,), dtype=np.int32)
    return (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        extern_deps_ids,
        extern_deps_counts,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        pending_count_by_strat,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    )


def test_allow_opposite_same_sym_false_rejects_opposite_side_if_held_elsewhere():
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        extern_deps_ids,
        extern_deps_counts,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        pending_count_by_strat,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=2, D=1, N=1)
    sides = np.asarray([1, -1], dtype=np.int32)
    state_active[0, 0] = True
    entry_signals[1, 0, 0] = True
    setup_scores[1, 0, 0] = 1.0

    sched_mask, sched_reason, _ = allocate_entries_global(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=extern_deps_ids,
        extern_deps_counts=extern_deps_counts,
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
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        sides=sides,
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask[1, 0]) is False
    assert int(sched_reason[1, 0]) == int(codes.REJ_OPPOSITE_HELD)


def test_allow_opposite_same_sym_true_allows_opposite_side_if_capacity_allows():
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        extern_deps_ids,
        extern_deps_counts,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        pending_count_by_strat,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=2, D=1, N=1)
    sides = np.asarray([1, -1], dtype=np.int32)
    state_active[0, 0] = True
    entry_signals[1, 0, 0] = True
    setup_scores[1, 0, 0] = 1.0

    sched_mask, sched_reason, _ = allocate_entries_global(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=extern_deps_ids,
        extern_deps_counts=extern_deps_counts,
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
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        sides=sides,
        allow_opposite_same_sym=True,
    )
    assert bool(sched_mask[1, 0]) is True
    assert int(sched_reason[1, 0]) == int(codes.REJ_NONE)

