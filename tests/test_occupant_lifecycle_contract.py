"""Lifecycle-specific tests for the realtest capacity occupant contract."""
from __future__ import annotations

import numpy as np

from photontest.engine import codes
from photontest.engine.types import RT_GROUP_CAP_INDEX
from tests.test_phase1_occupant_contract_photon import _alloc


def _signals(strategy_count: int, symbol_count: int, symbols: list[int]) -> tuple[np.ndarray, np.ndarray]:
    entry = np.zeros((strategy_count, 1, symbol_count), dtype=bool)
    scores = np.zeros((strategy_count, 1, symbol_count), dtype=np.float64)
    for rank, symbol in enumerate(symbols):
        entry[0, 0, symbol] = True
        scores[0, 0, symbol] = float(len(symbols) - rank)
    return entry, scores


def test_occupant_lifecycle_preexisting_active_consumes_position_slot() -> None:
    entry, scores = _signals(1, 2, [1])
    active = np.array([[True, False]], dtype=bool)
    mask, _, reason = _alloc(
        1,
        2,
        entry_signals=entry,
        setup_scores=scores,
        state_active=active,
        max_positions=np.array([1], dtype=np.int32),
    )
    assert not bool(mask[0, 1])
    assert int(reason[0, 1]) == int(codes.REJ_CAPACITY)


def test_occupant_lifecycle_accepted_entry_reserves_this_cycle() -> None:
    entry, scores = _signals(1, 2, [0, 1])
    mask, _, reason = _alloc(
        1,
        2,
        entry_signals=entry,
        setup_scores=scores,
        max_positions=np.array([1], dtype=np.int32),
    )
    assert bool(mask[0, 0])
    assert not bool(mask[0, 1])
    assert int(reason[0, 1]) == int(codes.REJ_CAPACITY)


def test_occupant_lifecycle_nonzero_pending_consumes_position_slot() -> None:
    entry, scores = _signals(1, 2, [1])
    pending = np.array([[True, False]], dtype=bool)
    pending_shares = np.array([[2.0, 0.0]], dtype=np.float64)
    mask, _, reason = _alloc(
        1,
        2,
        entry_signals=entry,
        setup_scores=scores,
        state_pend_entry=pending,
        state_pend_entry_shares=pending_shares,
        max_positions=np.array([1], dtype=np.int32),
        count_pending_in_capacity=True,
    )
    assert not bool(mask[0, 1])
    assert int(reason[0, 1]) == int(codes.REJ_CAPACITY)


def test_occupant_lifecycle_zero_quantity_pending_is_not_an_occupant() -> None:
    entry, scores = _signals(1, 2, [1])
    pending = np.array([[True, False]], dtype=bool)
    pending_shares = np.zeros((1, 2), dtype=np.float64)
    mask, _, _ = _alloc(
        1,
        2,
        entry_signals=entry,
        setup_scores=scores,
        state_pend_entry=pending,
        state_pend_entry_shares=pending_shares,
        max_positions=np.array([1], dtype=np.int32),
        count_pending_in_capacity=True,
    )
    assert bool(mask[0, 1])


def test_occupant_lifecycle_cancelled_pending_is_not_an_occupant() -> None:
    entry, scores = _signals(1, 2, [1])
    cancelled = np.array([[False, False]], dtype=bool)
    stale_shares = np.array([[3.0, 0.0]], dtype=np.float64)
    mask, _, _ = _alloc(
        1,
        2,
        entry_signals=entry,
        setup_scores=scores,
        state_pend_entry=cancelled,
        state_pend_entry_shares=stale_shares,
        max_positions=np.array([1], dtype=np.int32),
        count_pending_in_capacity=True,
    )
    assert bool(mask[0, 1])


def test_occupant_lifecycle_expired_pending_is_not_an_occupant() -> None:
    entry, scores = _signals(1, 2, [1])
    expired = np.array([[False, False]], dtype=bool)
    expired_shares = np.array([[4.0, 0.0]], dtype=np.float64)
    mask, _, _ = _alloc(
        1,
        2,
        entry_signals=entry,
        setup_scores=scores,
        state_pend_entry=expired,
        state_pend_entry_shares=expired_shares,
        max_positions=np.array([1], dtype=np.int32),
        count_pending_in_capacity=True,
    )
    assert bool(mask[0, 1])

def test_occupant_lifecycle_scheduled_exit_releases_position_slot() -> None:
    entry, scores = _signals(1, 1, [0])
    active = np.array([[True]], dtype=bool)
    release = np.array([[True]], dtype=bool)
    mask, _, _ = _alloc(
        1,
        1,
        entry_signals=entry,
        setup_scores=scores,
        state_active=active,
        state_exit_release=release,
        max_positions=np.array([1], dtype=np.int32),
    )
    assert bool(mask[0, 0])


def test_max_new_positions_is_not_seeded_from_preexisting_active() -> None:
    entry, scores = _signals(1, 2, [1])
    active = np.array([[True, False]], dtype=bool)
    values = np.full((1, len(RT_GROUP_CAP_INDEX)), np.inf, dtype=np.float64)
    values[0, RT_GROUP_CAP_INDEX["max_positions"]] = 2.0
    values[0, RT_GROUP_CAP_INDEX["max_new_positions"]] = 1.0
    mask, _, _ = _alloc(
        1,
        2,
        entry_signals=entry,
        setup_scores=scores,
        state_active=active,
        max_positions=np.array([2], dtype=np.int32),
        stats_group_cap_members=np.array([[True]], dtype=bool),
        stats_group_cap_values=values,
        stats_group_cap_position_counts=np.array([1.0]),
        stats_group_cap_new_counts=np.array([0.0]),
    )
    assert bool(mask[0, 1])

def test_occupant_lifecycle_runtime_ast_exit_releases_before_next_open_fill() -> None:
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    opens = np.array([[10.0, 20.0], [10.0, 20.0], [10.0, 20.0], [10.0, 20.0]])
    closes = np.full((4, 2), [[10.0, 20.0]], dtype=np.float64)
    highs = np.nan_to_num(opens, nan=10.0) + 1.0
    lows = np.nan_to_num(opens, nan=10.0) - 1.0
    entries = np.zeros((4, 2), dtype=bool)
    entries[0, 0] = True
    entries[2, 1] = True

    class Strategy:
        name = "runtime_exit"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entries"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        entry_time = "next_open"
        exit_time = "next_open"
        exit_rule = "bars_held >= 1"

    portfolio = compile_portfolio(
        [Strategy()],
        {
            "O": opens,
            "H": highs,
            "L": lows,
            "C": closes,
            "is_in_universe": np.ones((4, 2), dtype=bool),
            "entries": entries,
        },
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
    )
    assert portfolio.strategies[0].exit_rule_ast is not None
    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "allocator_mode": "realtest",
            "working_orders_mode": "creation_time",
            "rt_selection_mode": "turns",
            "include_allocator_debug": True,
            "liquidate_on_end": True,
        },
    )
    trades = state.trades[0]
    assert [trade["symbol_idx"] for trade in trades] == [0, 1]
    assert trades[1]["entry_date"] == 3
