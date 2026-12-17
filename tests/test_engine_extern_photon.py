from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import codes
from photontest.engine.allocator import allocate_entries_sequential
from photontest.engine.compiler import compile_portfolio


def test_compile_portfolio_extracts_and_maps_extern_deps():
    d, n = 1, 1
    matrices = {"C": np.ones((d, n), dtype=np.float64), "is_in_universe": np.ones((d, n), dtype=np.bool_)}
    s0 = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="true",
        exit_rule="false",
        setup_score="1",
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
    )
    s1 = AdvancedStrategy(
        name="s1",
        side="long",
        entry_setup="true",
        exit_rule="false",
        setup_score="1",
        quantity_expr="Extern(S0) * 1",
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
    )
    portfolio = compile_portfolio(
        strategies=[s0, s1],
        matrices=matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10000.0,
    )
    assert [st.extern_deps for st in portfolio.strategies] == [[], [0]]
    assert isinstance(portfolio.extern_deps_ids, np.ndarray)
    assert isinstance(portfolio.extern_deps_counts, np.ndarray)
    assert portfolio.extern_deps_ids.shape[0] == 2
    assert portfolio.extern_deps_counts.shape == (2,)
    assert int(portfolio.extern_deps_counts[1]) == 1
    assert int(portfolio.extern_deps_ids[1, 0]) == 0
    # Review P1-1 (CMP-00): an unknown name is a compile error, not a dropped dependency.
    s1.quantity_expr = "Extern(s0) * 1 + Extern(unknown) * 0"
    with pytest.raises(ValueError, match=r"Extern\(unknown\) matches no strategy"):
        compile_portfolio(strategies=[s0, s1], matrices=matrices,
                          options={"use_prev_bar_for_entries": False}, initial_capital=10000.0)


def test_allocator_sequential_enforces_extern_and_can_optionally_allow_same_symbol():
    S, D, N = 2, 1, 1
    entry_signals = np.zeros((S, D, N), dtype=bool)
    setup_scores = np.zeros((S, D, N), dtype=np.float64)
    setup_skip_packed = np.zeros((S, D, N), dtype=bool)
    is_in_universe = np.ones((D, N), dtype=bool)
    state_active = np.zeros((S, N), dtype=bool)
    state_pend_entry = np.zeros((S, N), dtype=bool)
    state_exited_this_bar = np.zeros((S, N), dtype=bool)
    state_was_active_prev_close = np.zeros((S, N), dtype=bool)
    max_positions = np.ones(S, dtype=np.int32)
    extern_deps_ids = np.asarray([[-1], [0]], dtype=np.int32)
    extern_deps_counts = np.asarray([0, 1], dtype=np.int32)
    stats_group_members = np.zeros((0, S), dtype=bool)
    stats_group_max_same_symbol = np.zeros((0,), dtype=np.int32)
    pending_count_by_strat = np.zeros(S, dtype=np.int32)
    max_setups = np.full(S, 100, dtype=np.int32)

    entry_signals[:, 0, 0] = True
    setup_scores[0, 0, 0] = 1.0
    setup_scores[1, 0, 0] = 2.0

    sched_mask, sched_reason, _ = allocate_entries_sequential(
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
        allow_multi_strategy_same_symbol=False,
        sides=np.ones(2, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask[0, 0]) is True
    assert bool(sched_mask[1, 0]) is False
    assert int(sched_reason[1, 0]) == int(codes.REJ_MAX_SAME_SYMBOL)

    sched_mask2, sched_reason2, _ = allocate_entries_sequential(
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
        sides=np.ones(2, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask2[0, 0]) is True
    assert bool(sched_mask2[1, 0]) is True
    assert int(sched_reason2[1, 0]) == int(codes.REJ_NONE)

    entry_signals3 = entry_signals.copy()
    entry_signals3[0, 0, 0] = False
    sched_mask3, sched_reason3, _ = allocate_entries_sequential(
        bar=0,
        entry_signals=entry_signals3,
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
        sides=np.ones(2, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert bool(sched_mask3[1, 0]) is False
    assert int(sched_reason3[1, 0]) == int(codes.REJ_EXTERN)


def test_compile_portfolio_rejects_extern_in_unsupported_entry_price_fields():
    d, n = 1, 1
    matrices = {"C": np.ones((d, n), dtype=np.float64), "is_in_universe": np.ones((d, n), dtype=np.bool_)}
    strategy = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="true",
        exit_rule="false",
        setup_score="1",
        entry_limit="Extern(s1)",
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
    )

    with pytest.raises(ValueError, match=r"Extern\(\) is not supported in entry_limit"):
        compile_portfolio(
            strategies=[strategy],
            matrices=matrices,
            options={"use_prev_bar_for_entries": False},
            initial_capital=10000.0,
        )


def test_compile_portfolio_rejects_wide_extern_intrinsics_in_dependency_fields():
    d, n = 2, 1
    matrices = {"C": np.ones((d, n), dtype=np.float64), "is_in_universe": np.ones((d, n), dtype=np.bool_)}
    strategy = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="true",
        exit_rule="false",
        setup_score="1",
        quantity_expr="Extern(BTCUSDT, C > C[1]) * 1",
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
    )

    with pytest.raises(ValueError, match=r"quantity_expr only supports Extern\(strategy_name\)"):
        compile_portfolio(
            strategies=[strategy],
            matrices=matrices,
            options={"use_prev_bar_for_entries": False},
            initial_capital=10000.0,
        )

