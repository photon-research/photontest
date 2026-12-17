from __future__ import annotations

import numpy as np

from photontest.engine import codes
from photontest.engine.allocator import allocate_entries_realtest


def _allocate_turns(
    entry_signals: np.ndarray,
    setup_scores: np.ndarray,
    *,
    setup_skip_packed: np.ndarray | None = None,
    max_per_turn: np.ndarray | None = None,
    max_positions: np.ndarray | None = None,
    trace_decisions: list[dict] | None = None,
):
    strategy_count, _, symbol_count = entry_signals.shape
    setup_skip = (
        np.zeros_like(entry_signals)
        if setup_skip_packed is None
        else setup_skip_packed
    )
    order: list[tuple[int, int]] = []
    result = allocate_entries_realtest(
        bar=0,
        entry_signals=entry_signals,
        setup_scores=setup_scores,
        setup_skip_packed=setup_skip,
        is_in_universe=np.ones((1, symbol_count), dtype=np.bool_),
        state_active=np.zeros((strategy_count, symbol_count), dtype=np.bool_),
        state_pend_entry=np.zeros((strategy_count, symbol_count), dtype=np.bool_),
        state_exited_this_bar=np.zeros((strategy_count, symbol_count), dtype=np.bool_),
        state_was_active_prev_close=np.zeros((strategy_count, symbol_count), dtype=np.bool_),
        sides=np.ones(strategy_count, dtype=np.int32),
        max_positions=(
            np.full(strategy_count, symbol_count, dtype=np.int32)
            if max_positions is None
            else max_positions
        ),
        max_setups=np.full(strategy_count, symbol_count, dtype=np.int32),
        strat_order=np.arange(strategy_count, dtype=np.int32),
        rt_selection_mode="turns",
        max_per_turn=(
            np.ones(strategy_count, dtype=np.int32)
            if max_per_turn is None
            else max_per_turn
        ),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=1.0,
        max_long_exposure=float("inf"),
        max_short_exposure=float("inf"),
        max_net_exposure=float("inf"),
        max_gross_exposure=float("inf"),
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=float("inf"),
        max_long_invested=float("inf"),
        max_short_invested=float("inf"),
        max_new_entries=symbol_count * strategy_count,
        sizing_fn=lambda _si, _j, _px: 1.0,
        prices=np.ones(symbol_count, dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=np.zeros((0, strategy_count), dtype=np.bool_),
        stats_group_max_same_symbol=np.zeros(0, dtype=np.int32),
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=False,
        allow_opposite_same_sym=False,
        scheduled_order_out=order,
        trace_decisions=trace_decisions,
    )
    return result, order


def test_turns_retry_rejected_candidate_and_keep_tie_order_across_turns() -> None:
    entry_signals = np.ones((1, 1, 3), dtype=np.bool_)
    setup_scores = np.asarray([[[5.0, 3.0, 3.0]]])
    setup_skip = np.zeros_like(entry_signals)
    setup_skip[0, 0, 0] = True

    (scheduled, shares, reason), order = _allocate_turns(
        entry_signals,
        setup_scores,
        setup_skip_packed=setup_skip,
        max_per_turn=np.asarray([1], dtype=np.int32),
    )

    assert order == [(0, 1), (0, 2)]
    assert scheduled.tolist() == [[False, True, True]]
    assert shares.tolist() == [[0.0, 1.0, 1.0]]
    assert reason[0, 0] == codes.REJ_SETUP_SKIP
    assert reason[0, 1:].tolist() == [codes.REJ_NONE, codes.REJ_NONE]


def test_turns_without_candidates_leave_schedule_empty() -> None:
    entry_signals = np.zeros((2, 1, 3), dtype=np.bool_)
    setup_scores = np.zeros((2, 1, 3), dtype=np.float64)

    (scheduled, shares, reason), order = _allocate_turns(
        entry_signals,
        setup_scores,
    )

    assert order == []
    assert not np.any(scheduled)
    assert not np.any(shares)
    assert not np.any(reason)


def test_turns_skip_empty_strategies_without_renumbering_visited_turns() -> None:
    entry_signals = np.zeros((3, 1, 3), dtype=np.bool_)
    entry_signals[0, 0, :2] = True
    entry_signals[2, 0, 2] = True
    setup_scores = np.zeros_like(entry_signals, dtype=np.float64)
    setup_scores[0, 0, :2] = [2.0, 1.0]
    trace: list[dict] = []

    (_, _, _), order = _allocate_turns(
        entry_signals, setup_scores, trace_decisions=trace
    )

    assert order == [(0, 0), (2, 2), (0, 1)]
    assert [(row["strategy_index"], row["strategy_turn_index"]) for row in trace] == [
        (0, 0), (2, 2), (0, 3)
    ]
