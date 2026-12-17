from __future__ import annotations

import numpy as np
import pytest

from photontest.engine import codes
from photontest.engine.allocator import (
    allocate_entries_global,
    allocate_entries_realtest,
    allocate_entries_sequential,
    ordered_materialized_attempt_ledger,
)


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
    pending_count_by_strat = np.zeros(S, dtype=np.int32)
    max_setups = max_positions.copy()
    stats_group_members = np.zeros((0, S), dtype=bool)
    stats_group_max_same_symbol = np.zeros((0,), dtype=np.int32)
    return (
        entry_signals,
        setup_scores,
        setup_skip_packed,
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


def _alloc_one_realtest_with_trace(
    *,
    state_active_value: bool = False,
    price: float = 10.0,
    sizing_value: float = 1.0,
    setup_skip_runtime_fn=None,
    side: int = 1,
    risk_beta: float | None = None,
    current_net_beta: float = 0.0,
    current_gross_beta: float = 0.0,
    min_net_beta: float | None = None,
    max_net_beta: float | None = None,
    max_gross_beta: float | None = None,
    reduce: bool = False,
    qty_round_step: float = 0.0,
    max_long_exposure: float = np.inf,
):
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=1, D=1, N=1)
    entry_signals[0, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    state_active[0, 0] = state_active_value
    trace_decisions: list[dict[str, object]] = []

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.array([side], dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([99], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=max_long_exposure,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: sizing_value,
        prices=np.array([price], dtype=np.float64),
        risk_beta_by_symbol=(
            np.array([risk_beta], dtype=np.float64)
            if risk_beta is not None
            else None
        ),
        current_net_beta_exposure=current_net_beta,
        current_gross_beta_exposure=current_gross_beta,
        min_net_beta_exposure=min_net_beta,
        max_net_beta_exposure=max_net_beta,
        max_gross_beta_exposure=max_gross_beta,
        qty_round_step=qty_round_step,
        reduce_flags=np.array([reduce], dtype=bool),
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=False,
        allow_opposite_same_sym=False,
        tracker_flags=None,
        setup_skip_runtime_fn=setup_skip_runtime_fn,
        trace_decisions=trace_decisions,
    )
    return sched_mask, sched_reason, trace_decisions


def test_allocator_beta_cap_rejects_risk_increasing_entry() -> None:
    sched_mask, sched_reason, trace = _alloc_one_realtest_with_trace(
        price=10.0,
        sizing_value=20.0,
        risk_beta=2.0,
        max_net_beta=0.3,
    )

    assert not bool(sched_mask[0, 0])
    assert int(sched_reason[0, 0]) == codes.REJ_CAPACITY
    assert trace[-1]["allocator_reject_detail"] == "beta_capacity"


def test_allocator_beta_cap_reduce_clips_to_available_capacity() -> None:
    sched_mask, sched_reason, _ = _alloc_one_realtest_with_trace(
        price=10.0,
        sizing_value=20.0,
        risk_beta=2.0,
        max_net_beta=0.3,
        reduce=True,
        qty_round_step=1.0,
    )

    assert bool(sched_mask[0, 0])
    assert int(sched_reason[0, 0]) == codes.REJ_NONE


def test_allocator_beta_missing_blocks_new_risk() -> None:
    sched_mask, sched_reason, trace = _alloc_one_realtest_with_trace(
        risk_beta=float("nan"),
        max_net_beta=1.0,
    )

    assert not bool(sched_mask[0, 0])
    assert int(sched_reason[0, 0]) == codes.REJ_CAPACITY
    assert trace[-1]["allocator_reject_detail"] == "missing_beta"


def test_allocator_missing_beta_is_not_reduced_into_a_fill_by_an_exposure_cap() -> None:
    # A missing-beta entry that also breaks an exposure cap stays refused even with Reduce on.
    sched_mask, sched_reason, trace = _alloc_one_realtest_with_trace(
        sizing_value=20.0,
        risk_beta=float("nan"),
        max_net_beta=1.0,
        max_long_exposure=0.05,
        reduce=True,
        qty_round_step=1.0,
    )

    assert not bool(sched_mask[0, 0])
    assert int(sched_reason[0, 0]) == codes.REJ_CAPACITY
    assert trace[-1]["allocator_reject_detail"] == "missing_beta"


def test_allocator_beta_allows_entry_that_reduces_existing_breach() -> None:
    sched_mask, sched_reason, _ = _alloc_one_realtest_with_trace(
        price=10.0,
        sizing_value=10.0,
        side=-1,
        risk_beta=1.0,
        current_net_beta=0.5,
        current_gross_beta=0.5,
        max_net_beta=0.3,
    )

    assert bool(sched_mask[0, 0])
    assert int(sched_reason[0, 0]) == codes.REJ_NONE


def test_allocator_sequential_respects_script_order_on_same_symbol():
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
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
    entry_signals[0, 0, 0] = True
    entry_signals[1, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    setup_scores[1, 0, 0] = 999.0

    sched_mask, sched_reason, _ = allocate_entries_sequential(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=np.full((2, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(2, dtype=np.int32),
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
        allow_multi_strategy_same_symbol=False,
        sides=np.ones(2, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask[0, 0]) is True
    assert bool(sched_mask[1, 0]) is False
    assert int(sched_reason[1, 0]) == codes.REJ_MAX_SAME_SYMBOL


def test_allocator_global_picks_highest_setup_score_on_same_symbol():
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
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
    entry_signals[:, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    setup_scores[1, 0, 0] = 2.0

    sched_mask, _, _ = allocate_entries_global(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=np.full((2, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(2, dtype=np.int32),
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
        allow_multi_strategy_same_symbol=False,
        sides=np.ones(2, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask[1, 0]) is True
    assert bool(sched_mask[0, 0]) is False


def test_allocator_skips_out_of_universe():
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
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
    ) = _base_inputs(S=1, D=1, N=1)
    entry_signals[0, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    is_in_universe[0, 0] = False

    sched_mask, sched_reason, _ = allocate_entries_global(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=np.full((1, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(1, dtype=np.int32),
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
        allow_multi_strategy_same_symbol=False,
        sides=np.ones(1, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_EXTERN


def test_allocator_block_same_bar_reentry_prevents_reentry():
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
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
    ) = _base_inputs(S=1, D=1, N=1)
    entry_signals[0, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    state_exited_this_bar[0, 0] = True

    sched_mask, sched_reason, _ = allocate_entries_global(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=np.full((1, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(1, dtype=np.int32),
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
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=False,
        sides=np.ones(1, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_SAME_BAR_REENTRY


def test_allocator_entry_require_flat_prev_close_blocks_if_active_prev_close():
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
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
    ) = _base_inputs(S=1, D=1, N=1)
    entry_signals[0, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    state_was_active_prev_close[0, 0] = True

    sched_mask, sched_reason, _ = allocate_entries_global(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=np.full((1, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(1, dtype=np.int32),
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
        entry_require_flat_prev_close=True,
        allow_multi_strategy_same_symbol=False,
        sides=np.ones(1, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_HELD_PREV_CLOSE


def test_allocator_realtest_reports_capacity_reason() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=1, D=1, N=1)
    entry_signals[0, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    max_positions[0] = 0

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(1, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([1], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=False,
        allow_opposite_same_sym=False,
        tracker_flags=None,
    )

    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_CAPACITY


def test_allocator_realtest_traces_max_setups_capacity_source() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=1, D=1, N=2)
    entry_signals[0, 0, :] = True
    setup_scores[0, 0, :] = np.array([2.0, 1.0], dtype=np.float64)
    max_positions[0] = 10
    max_setups[0] = 1
    trace_decisions: list[dict[str, object]] = []

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(1, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([99], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0, 10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
        trace_decisions=trace_decisions,
    )

    assert bool(sched_mask[0, 0]) is True
    assert bool(sched_mask[0, 1]) is False
    assert int(sched_reason[0, 1]) == codes.REJ_CAPACITY
    reject = trace_decisions[1]
    assert reject["allocator_reject_detail"] == "max_setups"
    assert reject["max_setups"] == 1
    assert reject["setup_slots_used_before"] == 1


def test_allocator_realtest_max_setups_ignores_not_materialized_candidate() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=1, D=1, N=2)
    entry_signals[0, 0, :] = True
    setup_scores[0, 0, :] = np.array([2.0, 1.0], dtype=np.float64)
    max_positions[0] = 10
    max_setups[0] = 1
    trace_decisions: list[dict[str, object]] = []

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(1, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([99], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0, 10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
        candidate_materializes_as_blocker=np.array([[False, True]], dtype=bool),
        trace_decisions=trace_decisions,
    )

    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_NONE
    assert trace_decisions[0]["allocator_reject_detail"] == "not_materialized"
    assert bool(sched_mask[0, 1]) is True
    assert int(sched_reason[0, 1]) == codes.REJ_NONE


def test_allocator_realtest_max_setups_ignores_zero_sized_candidate() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=1, D=1, N=2)
    entry_signals[0, 0, :] = True
    setup_scores[0, 0, :] = np.array([2.0, 1.0], dtype=np.float64)
    max_positions[0] = 10
    max_setups[0] = 1

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(1, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([99], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 0.0 if j == 0 else 1.0,
        prices=np.array([10.0, 10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
    )

    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_SETUP_SKIP
    assert bool(sched_mask[0, 1]) is True
    assert int(sched_reason[0, 1]) == codes.REJ_NONE


def test_allocator_realtest_max_setups_counts_materialized_same_symbol_skip() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=2, D=1, N=2)
    entry_signals[0, 0, :] = True
    setup_scores[0, 0, :] = np.array([2.0, 1.0], dtype=np.float64)
    state_active[1, 0] = True
    max_positions[:] = np.array([10, 10], dtype=np.int32)
    max_setups[:] = np.array([1, 10], dtype=np.int32)
    stats_group_members = np.array([[True, True]], dtype=bool)
    stats_group_max_same_symbol = np.array([1], dtype=np.int32)

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(2, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0, 1], dtype=np.int32),
        max_per_turn=np.array([99, 99], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0, 10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
        candidate_materializes_as_blocker=np.array(
            [[True, True], [True, True]], dtype=bool
        ),
    )

    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_MAX_SAME_SYMBOL
    assert bool(sched_mask[0, 1]) is False
    assert int(sched_reason[0, 1]) == codes.REJ_CAPACITY


def test_allocator_realtest_traces_max_new_entries_capacity_source() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=1, D=1, N=2)
    entry_signals[0, 0, :] = True
    setup_scores[0, 0, :] = np.array([2.0, 1.0], dtype=np.float64)
    max_positions[0] = 10
    max_setups[0] = 10
    trace_decisions: list[dict[str, object]] = []

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(1, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([99], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=1,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0, 10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
        trace_decisions=trace_decisions,
    )

    assert bool(sched_mask[0, 0]) is True
    assert bool(sched_mask[0, 1]) is False
    assert int(sched_reason[0, 1]) == codes.REJ_CAPACITY
    reject = trace_decisions[1]
    assert reject["allocator_reject_detail"] == "max_new_entries"
    assert reject["max_new_entries"] == 1




def test_allocator_realtest_traces_setupskip_runtime_source() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=1, D=1, N=1)
    entry_signals[0, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    trace_decisions: list[dict[str, object]] = []

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(1, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([99], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=False,
        allow_opposite_same_sym=False,
        tracker_flags=None,
        setup_skip_runtime_fn=lambda si, j, lv, sv, sc, sm, ss: True,
        trace_decisions=trace_decisions,
    )

    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_SETUP_SKIP
    assert trace_decisions[0]["setup_skip_precomputed"] is False
    assert trace_decisions[0]["setup_skip_runtime_value"] is True
    assert trace_decisions[0]["setup_skip_cap_long_triggered"] is False
    assert trace_decisions[0]["setup_skip_cap_short_triggered"] is False
    assert trace_decisions[0]["setup_skip_final"] is True
    assert trace_decisions[0]["setup_skip_source"] == "runtime"
    assert trace_decisions[0]["allocator_reject_detail"] == "setup_skip"


def test_allocator_realtest_traces_active_or_pending_reject_detail() -> None:
    sched_mask, sched_reason, trace_decisions = _alloc_one_realtest_with_trace(
        state_active_value=True,
    )

    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_SETUP_SKIP
    assert trace_decisions[0]["allocator_reject_detail"] == "active_or_pending"


def test_allocator_realtest_traces_zero_sizing_reject_detail() -> None:
    sched_mask, sched_reason, trace_decisions = _alloc_one_realtest_with_trace(
        sizing_value=0.0,
    )

    assert bool(sched_mask[0, 0]) is False
    assert int(sched_reason[0, 0]) == codes.REJ_SETUP_SKIP
    assert trace_decisions[0]["allocator_reject_detail"] == "zero_sizing"


def test_allocator_realtest_counts_same_bar_stats_group_competitor_immediately() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        _,
        _,
    ) = _base_inputs(S=2, D=1, N=1)
    entry_signals[:, 0, 0] = True
    setup_scores[0, 0, 0] = 10.0
    setup_scores[1, 0, 0] = 9.0
    stats_group_members = np.array([[True, True]], dtype=bool)
    stats_group_max_same_symbol = np.array([1], dtype=np.int32)

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(2, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0, 1], dtype=np.int32),
        max_per_turn=np.array([1, 1], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
    )

    assert bool(sched_mask[0, 0]) is True
    assert bool(sched_mask[1, 0]) is False
    assert int(sched_reason[1, 0]) == codes.REJ_MAX_SAME_SYMBOL


def test_allocator_realtest_counts_carried_pending_order_in_stats_group_max_same_symbol() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        _,
        _,
    ) = _base_inputs(S=2, D=1, N=1)
    entry_signals[1, 0, 0] = True
    setup_scores[1, 0, 0] = 9.0
    state_pend_entry[0, 0] = True
    stats_group_members = np.array([[True, True]], dtype=bool)
    stats_group_max_same_symbol = np.array([1], dtype=np.int32)

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(2, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0, 1], dtype=np.int32),
        max_per_turn=np.array([1, 1], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
        count_pending_in_stats_groups=True,
    )

    assert bool(sched_mask[1, 0]) is False
    assert int(sched_reason[1, 0]) == codes.REJ_MAX_SAME_SYMBOL


def test_allocator_sequential_can_count_pending_orders_toward_max_positions() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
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
    ) = _base_inputs(S=1, D=1, N=3)
    state_pend_entry[0, 0] = True
    pending_count_by_strat[0] = 1
    max_positions[0] = 2
    max_setups[0] = 99
    entry_signals[0, 0, 1] = True
    entry_signals[0, 0, 2] = True
    setup_scores[0, 0, 1] = 20.0
    setup_scores[0, 0, 2] = 10.0

    sched_mask, sched_reason, _ = allocate_entries_sequential(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        extern_deps_ids=np.full((1, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(1, dtype=np.int32),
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
        sides=np.ones(1, dtype=np.int32),
        allow_opposite_same_sym=False,
        include_pending_in_capacity=True,
    )

    assert bool(sched_mask[0, 1]) is True
    assert bool(sched_mask[0, 2]) is False
    assert int(sched_reason[0, 2]) == codes.REJ_CAPACITY


def test_allocator_realtest_can_count_pending_orders_toward_max_positions() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=1, D=1, N=2)
    state_pend_entry[0, 0] = True
    entry_signals[0, 0, 1] = True
    setup_scores[0, 0, 1] = 10.0
    max_positions[:] = np.array([1], dtype=np.int32)
    max_setups[:] = np.array([99], dtype=np.int32)

    common_kwargs = dict(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(1, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([99], dtype=np.int32),

        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0, 10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
    )

    sched_mask, _, sched_reason = allocate_entries_realtest(
        **common_kwargs,
        count_pending_in_capacity=False,
    )
    assert bool(sched_mask[0, 1]) is True

    sched_mask_pending, _, sched_reason_pending = allocate_entries_realtest(
        **common_kwargs,
        count_pending_in_capacity=True,
    )
    assert bool(sched_mask_pending[0, 1]) is False
    assert int(sched_reason_pending[0, 1]) == codes.REJ_CAPACITY


def test_allocator_realtest_counts_same_symbol_reject_against_maxsetups_budget() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        stats_group_members,
        stats_group_max_same_symbol,
    ) = _base_inputs(S=2, D=1, N=2)
    entry_signals[0, 0, 0] = True
    entry_signals[1, 0, 0] = True
    entry_signals[1, 0, 1] = True
    setup_scores[0, 0, 0] = 10.0
    setup_scores[1, 0, 0] = 9.0
    setup_scores[1, 0, 1] = 8.0
    max_positions[:] = np.array([1, 2], dtype=np.int32)
    max_setups[:] = np.array([1, 1], dtype=np.int32)

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(2, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0, 1], dtype=np.int32),
        max_per_turn=np.array([99, 99], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0, 10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=False,
        allow_opposite_same_sym=False,
        tracker_flags=None,
    )

    assert bool(sched_mask[0, 0]) is True
    assert bool(sched_mask[1, 0]) is False
    assert int(sched_reason[1, 0]) == codes.REJ_MAX_SAME_SYMBOL
    assert bool(sched_mask[1, 1]) is False
    assert int(sched_reason[1, 1]) == codes.REJ_CAPACITY


def test_allocator_realtest_materialization_aware_max_same_symbol_allows_later_accepted_candidate() -> None:
    (
        entry_signals,
        setup_scores,
        setup_skip_packed,
        is_in_universe,
        state_active,
        state_pend_entry,
        state_exited_this_bar,
        state_was_active_prev_close,
        max_positions,
        _,
        max_setups,
        _,
        _,
    ) = _base_inputs(S=3, D=1, N=1)
    entry_signals[:, 0, 0] = True
    setup_scores[:, 0, 0] = np.array([30.0, 20.0, 10.0], dtype=np.float64)
    max_positions[:] = np.array([1, 1, 1], dtype=np.int32)
    max_setups[:] = np.array([1, 1, 1], dtype=np.int32)
    stats_group_members = np.array([[True, True, True]], dtype=bool)
    stats_group_max_same_symbol = np.array([2], dtype=np.int32)

    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip_packed,
        is_in_universe=is_in_universe,
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        sides=np.ones(3, dtype=np.int32),
        max_positions=max_positions,
        max_setups=max_setups,
        strat_order=np.array([0, 1, 2], dtype=np.int32),
        max_per_turn=np.array([1, 1, 1], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1000.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0], dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
        tracker_flags=None,
        candidate_materializes_as_blocker=np.array([[False], [False], [True]], dtype=bool),
    )

    assert bool(sched_mask[0, 0]) is False
    assert bool(sched_mask[1, 0]) is False
    assert bool(sched_mask[2, 0]) is True
    assert int(sched_reason[2, 0]) == codes.REJ_NONE




def test_ordered_materialized_attempt_ledger_does_not_count_capacity_reject_as_blocker() -> None:
    # The last slot goes to another symbol. The rejected order cannot block
    # a later strategy's entry in the same symbol.
    stats_group_members = np.array([[True, True]], dtype=bool)
    stats_group_max_same_symbol = np.array([2], dtype=np.int32)
    initial_group_symbol_counts = np.zeros((1, 2), dtype=np.int32)
    initial_group_symbol_counts[0, 1] = 1

    out = ordered_materialized_attempt_ledger(
        candidate_strategy_indices=np.array([0, 0, 1], dtype=np.int32),
        candidate_symbol_indices=np.array([0, 1, 1], dtype=np.int32),
        candidate_materializes_as_attempt=np.array([True, True, True], dtype=bool),
        max_positions=np.array([8, 9], dtype=np.int32),
        initial_strategy_attempt_counts=np.array([7, 5], dtype=np.int32),
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        initial_group_symbol_counts=initial_group_symbol_counts,
    )

    assert out["materialized"].tolist() == [True, False, True]
    assert out["capacity_rejected"].tolist() == [False, True, False]
    assert out["same_symbol_blocked"].tolist() == [False, False, False]
    assert out["group_symbol_count_before"].tolist() == [0, 1, 1]
    assert out["final_strategy_attempt_counts"].tolist() == [8, 6]
    assert int(out["final_group_symbol_counts"][0, 1]) == 2


def test_ordered_materialized_attempt_ledger_counts_limit_not_hit_attempt_as_blocker() -> None:
    # The first strategy's same-symbol order is accepted as a
    # limit-not-hit attempt; it becomes the second occupant for the symbol and
    # blocks the later entry.
    stats_group_members = np.array([[True, True]], dtype=bool)
    stats_group_max_same_symbol = np.array([2], dtype=np.int32)
    initial_group_symbol_counts = np.zeros((1, 2), dtype=np.int32)
    initial_group_symbol_counts[0, 1] = 1

    out = ordered_materialized_attempt_ledger(
        candidate_strategy_indices=np.array([0, 0, 1], dtype=np.int32),
        candidate_symbol_indices=np.array([0, 1, 1], dtype=np.int32),
        candidate_materializes_as_attempt=np.array([True, True, True], dtype=bool),
        max_positions=np.array([9, 9], dtype=np.int32),
        initial_strategy_attempt_counts=np.array([7, 5], dtype=np.int32),
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        initial_group_symbol_counts=initial_group_symbol_counts,
    )

    assert out["materialized"].tolist() == [True, True, False]
    assert out["capacity_rejected"].tolist() == [False, False, False]
    assert out["same_symbol_blocked"].tolist() == [False, False, True]
    assert out["strategy_count_before"].tolist() == [7, 8, 5]
    assert out["group_symbol_count_before"].tolist() == [0, 1, 2]
    assert out["final_strategy_attempt_counts"].tolist() == [9, 5]
    assert int(out["final_group_symbol_counts"][0, 1]) == 2


def test_ordered_materialized_attempt_ledger_exposes_max_positions_boundary_matrix() -> None:
    out = ordered_materialized_attempt_ledger(
        candidate_strategy_indices=np.array([0, 0, 0], dtype=np.int32),
        candidate_symbol_indices=np.array([0, 1, 2], dtype=np.int32),
        candidate_materializes_as_attempt=np.array([True, True, True], dtype=bool),
        max_positions=np.array([2], dtype=np.int32),
        initial_strategy_attempt_counts=np.array([0], dtype=np.int32),
        stats_group_members=np.zeros((0, 1), dtype=bool),
        stats_group_max_same_symbol=np.zeros(0, dtype=np.int32),
    )

    assert out["strategy_count_before"].tolist() == [0, 1, 2]
    assert out["materialized"].tolist() == [True, True, False]
    assert out["capacity_rejected"].tolist() == [False, False, True]
    assert out["final_strategy_attempt_counts"].tolist() == [2]


def test_ordered_materialized_attempt_ledger_does_not_materialize_setup_skip() -> None:
    out = ordered_materialized_attempt_ledger(
        candidate_strategy_indices=np.array([0, 0], dtype=np.int32),
        candidate_symbol_indices=np.array([0, 1], dtype=np.int32),
        candidate_materializes_as_attempt=np.array([False, True], dtype=bool),
        max_positions=np.array([1], dtype=np.int32),
        initial_strategy_attempt_counts=np.array([0], dtype=np.int32),
        stats_group_members=np.zeros((0, 1), dtype=bool),
        stats_group_max_same_symbol=np.zeros(0, dtype=np.int32),
    )

    assert out["strategy_count_before"].tolist() == [0, 0]
    assert out["materialized"].tolist() == [False, True]
    assert out["capacity_rejected"].tolist() == [False, False]
    assert out["final_strategy_attempt_counts"].tolist() == [1]


@pytest.mark.parametrize("seed", range(6))
def test_group_symbol_counts_equal_integer_matmul(seed: int) -> None:
    from photontest.engine.allocator import _group_symbol_counts

    rng = np.random.default_rng(seed)
    members = rng.random((5, 7)) < 0.4
    if seed % 2:
        members = members.astype(np.int32) * rng.integers(1, 3, (5, 7))
    mask = rng.random((7, 11)) < (0.05 if seed < 3 else 0.6)
    expected = members.astype(np.int32) @ mask.astype(np.int32)
    counts = _group_symbol_counts(members, mask)
    assert counts.dtype == np.int32
    np.testing.assert_array_equal(counts, expected)


def _reduce(side: int, lv: float, sv: float, *, min_net: float = -np.inf, max_net: float = np.inf,
            group_net: float | None = None) -> float:
    from photontest.engine.allocator import _compute_reduce_shares

    groups = {}
    if group_net is not None:
        groups = dict(gl=np.array([lv]), gs=np.array([sv]),
                      group_caps=np.array([[np.inf, np.inf, group_net, np.inf]]),
                      group_members=np.array([[True]]))
    return _compute_reduce_shares(
        0, side, 10.0, 10.0, 1000.0, lv, sv,
        np.inf, np.inf, min_net, max_net, np.inf, np.inf, np.inf, np.inf,
        groups.get("gl"), groups.get("gs"), groups.get("group_caps"), groups.get("group_members"),
        np.zeros((0, 1), dtype=np.bool_), np.zeros((0, 11)), np.zeros(0), np.zeros(0),
        0.0, 0.0,
    )


def test_reduce_never_rejects_a_trade_toward_the_net_band() -> None:
    # One-sided net band (owner decision 2026-11-15): a far-side net cap never rejects a trade that moves net
    # back toward it; the helper only computes upper headroom on the trade's own side.
    assert _reduce(1, 0.0, -500.0, min_net=-0.2) == 10.0
    assert _reduce(-1, 500.0, 0.0, max_net=0.2) == 10.0
    assert _reduce(1, 0.0, -500.0, group_net=200.0) == 10.0
    assert _reduce(-1, 500.0, 0.0, group_net=200.0) == 10.0
    # a cap met at full size keeps the ordinary headroom rule
    assert _reduce(1, 0.0, -150.0, min_net=-0.2) == 10.0


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_allocator_rounds_category_values_as_the_reservation_does(selector):
    # CAT-10: the allocator truncated category values (1.6 -> 1, 2.4 -> 2) while the
    # reservation rounded them (both 2), so a hand-built portfolio with non-integer values
    # entered two positions of category 2 under MaxSameCategory 1.
    from photontest import AdvancedStrategy
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    d, n = 4, 2
    px = np.full((d, n), 100.0)
    sig = np.zeros((d, n), dtype=bool)
    sig[0, :] = True
    mats = {"O": px, "H": px.copy(), "L": px.copy(), "C": px.copy(), "V": np.full((d, n), 1e6),
            "is_in_universe": np.ones((d, n), dtype=bool), "sig": sig, "cat": np.full((d, n), 2.0)}
    s = AdvancedStrategy(name="A", side="long", entry_setup="sig", exit_rule="False", max_positions=5,
                         qty_type="shares", quantity=10.0, category="cat", max_same_cat=1)
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e6)
    p.category_values_packed[:, :, 0] = 1.6
    p.category_values_packed[:, :, 1] = 2.4
    st = run_simulation(p, selector_mode=selector, options={"bar_core": "off"})
    assert st.active.tolist() == [[True, False]]
    assert st.entry_category.tolist() == [[2, 0]]
