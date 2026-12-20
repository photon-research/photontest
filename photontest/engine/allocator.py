"""Photon engine entry allocator (Task 8 + basic 8b).

This module converts per-bar entry signals into a scheduled-entry mask, applying
core execution invariants and RealTest-like gotchas:

- **Universe gate**: `is_in_universe[bar, j]` must be True, otherwise the setup is rejected.
- **No re-entry into an active position**: if `state_active[s, j]` is True, reject.
- **Per-strategy capacity**: `sum(state_active[s]) + scheduled_this_bar[s] <= max_positions[s]`.
- **Same-bar re-entry block**: when `block_same_bar_reentry=True`, if
  `state_exited_this_bar[s, j]` is True, reject with `REJ_SAME_BAR_REENTRY`.
- **Prev-close flat requirement**: when `entry_require_flat_prev_close=True`, if
  `state_was_active_prev_close[s, j]` is True, reject with `REJ_HELD_PREV_CLOSE`.
- **Cross-strategy same-symbol contention**: by default, a symbol can be scheduled by
  at most one strategy per bar; late contenders are rejected with `REJ_MAX_SAME_SYMBOL`.
- **Opposite-side contention**: by default, if any other strategy already holds the same
  symbol with the opposite side (long vs short), new entries are rejected with
  `REJ_OPPOSITE_HELD` (unless `allow_opposite_same_sym=True`).

Gotchas:
- These kernels **do not mutate** the simulation state; they only return scheduling outputs.
- `sched_reason[s, j]` is meaningful primarily when `entry_signals[s, bar, j]` is True.
  For non-signals it is left as `REJ_NONE`.
- Scores must be finite to be considered; non-finite scores are rejected as `REJ_SETUP_SKIP`.
"""

from __future__ import annotations

from .target_execution import symbol_point_value

from photontest.engine.types import RT_GROUP_CAP_INDEX, RT_BOUNDED_GROUP_CAP_FIELDS
import numpy as np
from numba import njit
from numba.extending import register_jitable

from . import codes
from photontest.step_rounding import round_to_step

# Wave E E1 (agreed with the Rust session 2026-11-16): an entry that lands exactly on an
# exposure or invested cap passes. Sizing and the caps read the same decision-close equity,
# so a tie is decided by the last bits of the float sums; a cap blocks only beyond its own
# magnitude times 1e-9. One rule for the Python loop and the Numba core (both call these).
CAP_TIE_LOOSE = 1.0 + 1e-9
CAP_TIE_TIGHT = 1.0 - 1e-9


@register_jitable
def cap_breached_above(after, cap):
    """An upper cap (Max...): ``after > cap * (1 + 1e-9)``, for a negative cap ``cap * (1 - 1e-9)``."""
    return after > (cap * CAP_TIE_LOOSE if cap >= 0.0 else cap * CAP_TIE_TIGHT)


@register_jitable
def cap_breached_below(after, floor):
    """A floor (MinNetExp, -MaxNet): ``after < floor * (1 + 1e-9)``, for a positive floor ``floor * (1 - 1e-9)``."""
    return after < (floor * CAP_TIE_LOOSE if floor < 0.0 else floor * CAP_TIE_TIGHT)


@njit(cache=True)
def bounded_group_cap_headroom(
    side: int, allocation: float, long_value: float, short_value: float,
    new_value: float, caps: np.ndarray, candidate_notional: float,
    free_cash: float = np.inf, symbol_value: float = 0.0,
    category_value: float = 0.0, commission: float = 0.0,
    check_min_net_inv: bool = True, cash_requirement: float = np.nan,
) -> tuple[float, int]:
    """Dollar headroom for the optional native-settled cap row; -1 means absent."""
    headroom = np.inf
    field = -1
    for index in range(8):
        cap = caps[index]
        if not np.isfinite(cap):
            continue
        # MaxNetInv / MinNetInv are one-sided like MaxNetExp / MinNetExp: a short never meets
        # MaxNetInv, a long never MinNetInv (owner decision 2026-11-15).
        if index == 0:
            if side <= 0:
                continue
            available = cap - long_value - short_value
        elif index == 1:
            if side >= 0:
                continue
            if not check_min_net_inv:
                continue
            available = long_value + short_value - cap
            # Native MinNetInv does not reduce shorts itself; other caps may reduce first.
            if candidate_notional > available:
                return 0.0, index
        elif index == 2:
            available = cap * allocation - new_value
        elif index == 3:
            available = cap - new_value
        elif index == 4:
            if np.isfinite(cash_requirement):
                available = free_cash - cap - commission
                if cash_requirement <= available:
                    continue
            elif side < 0:
                if free_cash + candidate_notional - commission < cap:
                    return 0.0, index
                continue
            else:
                available = free_cash - cap - commission
        elif index == 5:
            available = cap * allocation - symbol_value
        elif index == 6:
            available = cap * allocation - category_value
        else:
            available = cap - category_value
        available = max(0.0, available)
        if available < headroom:
            headroom = available
            field = index
    return headroom, field


def reserve_stats_group_cap(
    *,
    stats_group_cap_members: np.ndarray | None,
    stats_group_cap_position_counts: np.ndarray | None,
    stats_group_cap_new_counts: np.ndarray | None,
    stats_group_cap_long_values: np.ndarray | None,
    stats_group_cap_short_values: np.ndarray | None,
    strategy_index: int,
    side: int,
    position_count: float = 1.0,
    new_count: float = 1.0,
    notional: float = 0.0,
) -> None:
    if any(
        array_ is None
        for array_ in (
            stats_group_cap_members,
            stats_group_cap_position_counts,
            stats_group_cap_new_counts,
            stats_group_cap_long_values,
            stats_group_cap_short_values,
        )
    ):
        return
    signed_notional = abs(float(notional)) if int(side) >= 0 else -abs(float(notional))
    for group_index in range(int(stats_group_cap_members.shape[0])):
        if not bool(stats_group_cap_members[group_index, int(strategy_index)]):
            continue
        stats_group_cap_position_counts[group_index] += float(position_count)
        stats_group_cap_new_counts[group_index] += float(new_count)
        if signed_notional > 0.0:
            stats_group_cap_long_values[group_index] += signed_notional
        else:
            stats_group_cap_short_values[group_index] += signed_notional


def adjust_stats_group_cap(
    *,
    stats_group_cap_members: np.ndarray | None,
    stats_group_cap_position_counts: np.ndarray | None,
    stats_group_cap_new_counts: np.ndarray | None,
    stats_group_cap_long_values: np.ndarray | None,
    stats_group_cap_short_values: np.ndarray | None,
    strategy_index: int,
    side: int,
    old_position_count: float = 0.0,
    new_position_count: float = 0.0,
    old_new_count: float = 0.0,
    new_new_count: float = 0.0,
    old_notional: float = 0.0,
    new_notional: float = 0.0,
) -> None:
    if any(
        array_ is None
        for array_ in (
            stats_group_cap_members,
            stats_group_cap_position_counts,
            stats_group_cap_new_counts,
            stats_group_cap_long_values,
            stats_group_cap_short_values,
        )
    ):
        return
    position_delta = float(new_position_count) - float(old_position_count)
    new_delta = float(new_new_count) - float(old_new_count)
    notional_delta = abs(float(new_notional)) - abs(float(old_notional))
    for group_index in range(int(stats_group_cap_members.shape[0])):
        if not bool(stats_group_cap_members[group_index, int(strategy_index)]):
            continue
        stats_group_cap_position_counts[group_index] += position_delta
        stats_group_cap_new_counts[group_index] += new_delta
        if int(side) >= 0:
            stats_group_cap_long_values[group_index] += notional_delta
        else:
            stats_group_cap_short_values[group_index] -= notional_delta


def release_stats_group_cap(
    *,
    stats_group_cap_members: np.ndarray | None,
    stats_group_cap_position_counts: np.ndarray | None,
    stats_group_cap_new_counts: np.ndarray | None,
    stats_group_cap_long_values: np.ndarray | None,
    stats_group_cap_short_values: np.ndarray | None,
    strategy_index: int,
    side: int,
    position_count: float = 0.0,
    new_count: float = 0.0,
    notional: float = 0.0,
) -> None:
    adjust_stats_group_cap(
        stats_group_cap_members=stats_group_cap_members,
        stats_group_cap_position_counts=stats_group_cap_position_counts,
        stats_group_cap_new_counts=stats_group_cap_new_counts,
        stats_group_cap_long_values=stats_group_cap_long_values,
        stats_group_cap_short_values=stats_group_cap_short_values,
        strategy_index=strategy_index,
        side=side,
        old_position_count=float(position_count),
        old_new_count=float(new_count),
        old_notional=float(notional),
    )


def ordered_materialized_attempt_ledger(
    *,
    candidate_strategy_indices: np.ndarray,
    candidate_symbol_indices: np.ndarray,
    candidate_materializes_as_attempt: np.ndarray,
    max_positions: np.ndarray,
    stats_group_members: np.ndarray,
    stats_group_max_same_symbol: np.ndarray,
    initial_strategy_attempt_counts: np.ndarray | None = None,
    initial_group_symbol_counts: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Prototype ordered RealTest materialized-attempt capacity handoff.

    p251 proved the distinction this helper encodes: RealTest counts accepted
    non-filled order attempts such as `limit not hit` as capacity and
    StatsGroup same-symbol occupants, but `max positions` rejects do not become
    same-symbol blockers for later candidates.
    """
    strategy_indices = np.asarray(candidate_strategy_indices, dtype=np.int32)
    symbol_indices = np.asarray(candidate_symbol_indices, dtype=np.int32)
    materializes = np.asarray(candidate_materializes_as_attempt, dtype=np.bool_)
    max_pos = np.asarray(max_positions, dtype=np.int32)
    if strategy_indices.shape != symbol_indices.shape or strategy_indices.shape != materializes.shape:
        raise ValueError("candidate arrays must have identical shape")
    if stats_group_members.ndim != 2:
        raise ValueError("stats_group_members must be a 2-D array")
    group_count, strategy_count = stats_group_members.shape
    if max_pos.shape[0] != strategy_count:
        raise ValueError("max_positions must have one value per strategy")
    if stats_group_max_same_symbol.shape[0] != group_count:
        raise ValueError("stats_group_max_same_symbol must match stats_group_members rows")
    if initial_strategy_attempt_counts is None:
        strategy_counts = np.zeros(strategy_count, dtype=np.int32)
    else:
        strategy_counts = np.asarray(initial_strategy_attempt_counts, dtype=np.int32).copy()
        if strategy_counts.shape[0] != strategy_count:
            raise ValueError("initial_strategy_attempt_counts must have one value per strategy")
    symbol_count = int(np.max(symbol_indices) + 1) if symbol_indices.size else 0
    if initial_group_symbol_counts is None:
        group_symbol_counts = np.zeros((group_count, symbol_count), dtype=np.int32)
    else:
        group_symbol_counts = np.asarray(initial_group_symbol_counts, dtype=np.int32).copy()
        if group_symbol_counts.ndim != 2 or group_symbol_counts.shape[0] != group_count:
            raise ValueError("initial_group_symbol_counts must have one row per stats group")
        if group_symbol_counts.shape[1] < symbol_count:
            expanded = np.zeros((group_count, symbol_count), dtype=np.int32)
            expanded[:, : group_symbol_counts.shape[1]] = group_symbol_counts
            group_symbol_counts = expanded

    capacity_rejected = np.zeros(strategy_indices.shape, dtype=np.bool_)
    same_symbol_blocked = np.zeros(strategy_indices.shape, dtype=np.bool_)
    materialized = np.zeros(strategy_indices.shape, dtype=np.bool_)
    strategy_count_before = np.zeros(strategy_indices.shape, dtype=np.int32)
    group_symbol_count_before = np.zeros(strategy_indices.shape, dtype=np.int32)

    for idx in range(strategy_indices.size):
        si = int(strategy_indices[idx])
        j = int(symbol_indices[idx])
        strategy_count_before[idx] = int(strategy_counts[si])
        for g in range(group_count):
            if not bool(stats_group_members[g, si]):
                continue
            group_limit = int(stats_group_max_same_symbol[g])
            if group_limit <= 0:
                continue
            group_symbol_count_before[idx] = max(
                int(group_symbol_count_before[idx]),
                int(group_symbol_counts[g, j]),
            )
        if int(max_pos[si]) >= 0 and int(strategy_counts[si]) >= int(max_pos[si]):
            capacity_rejected[idx] = True
            continue
        for g in range(group_count):
            if not bool(stats_group_members[g, si]):
                continue
            group_limit = int(stats_group_max_same_symbol[g])
            if group_limit <= 0:
                continue
            if int(group_symbol_counts[g, j]) >= group_limit:
                same_symbol_blocked[idx] = True
        if bool(same_symbol_blocked[idx]) or not bool(materializes[idx]):
            continue
        materialized[idx] = True
        strategy_counts[si] += 1
        for g in range(group_count):
            if bool(stats_group_members[g, si]):
                group_symbol_counts[g, j] += 1

    return {
        "capacity_rejected": capacity_rejected,
        "same_symbol_blocked": same_symbol_blocked,
        "materialized": materialized,
        "strategy_count_before": strategy_count_before,
        "group_symbol_count_before": group_symbol_count_before,
        "final_strategy_attempt_counts": strategy_counts,
        "final_group_symbol_counts": group_symbol_counts,
    }


def _group_symbol_counts(members: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Exact int32 ``members @ mask`` from the few nonzero ``mask`` cells.

    NumPy's integer matmul is unaccelerated, and a float BLAS product spins up
    threads; occupancy masks are sparse, so a single bincount is cheapest.
    """
    groups, symbols = members.shape[0], mask.shape[1]
    rows, cols = np.nonzero(mask)
    group_index, pair_index = np.nonzero(members[:, rows])
    rows, cols = rows[pair_index], cols[pair_index]
    weights = members[group_index, rows].astype(np.int64) * mask[rows, cols].astype(np.int64)
    counts = np.bincount(group_index * symbols + cols, weights=weights, minlength=groups * symbols)
    return counts.reshape(groups, symbols).astype(np.int32)


@njit(cache=True)
def _init_group_counts(group_members: np.ndarray, state_active: np.ndarray) -> np.ndarray:
    G, S = group_members.shape
    N = state_active.shape[1]
    out = np.zeros((G, N), dtype=np.int32)
    for g in range(G):
        for s in range(S):
            if not group_members[g, s]:
                continue
            for j in range(N):
                if state_active[s, j]:
                    out[g, j] += 1
    return out


@njit(cache=True)
def _held_side(sides, held_sides, k, j):
    """The side strategy k holds on symbol j: a target slot's own side (a side="long" target owner may be short),
    else the strategy's side."""
    if held_sides is not None and held_sides[k, j] != 0:
        return int(held_sides[k, j])
    return int(sides[k])


@njit(cache=True)
def try_schedule(  # noqa: PLR0913
    bar: int,
    s: int,
    j: int,
    is_in_universe: np.ndarray,  # (D,N) bool
    setup_skip_packed: np.ndarray,  # (S,D,N) bool
    extern_deps_ids: np.ndarray,  # (S,K) int32 (-1 padded)
    extern_deps_counts: np.ndarray,  # (S,) int32
    enforce_extern: bool,
    state_active: np.ndarray,  # (S,N) bool
    state_pend_entry: np.ndarray,  # (S,N) bool
    state_exited_this_bar: np.ndarray,  # (S,N) bool
    state_was_active_prev_close: np.ndarray,  # (S,N) bool
    max_positions: np.ndarray,  # (S,) int
    pending_count_by_strat: np.ndarray,  # (S,) int
    max_setups: np.ndarray,  # (S,) int
    scheduled_count: np.ndarray,  # (S,) int
    symbol_taken: np.ndarray,  # (N,) bool
    group_members: np.ndarray,  # (G,S) bool (may be empty)
    group_max_same_symbol: np.ndarray,  # (G,) int32 (may be empty)
    group_symbol_counts: np.ndarray,  # (G,N) int32 (may be empty)
    score: float,
    block_same_bar_reentry: bool,
    entry_require_flat_prev_close: bool,
    allow_multi_strategy_same_symbol: bool,
    sides: np.ndarray,  # (S,) int
    allow_opposite_same_sym: bool,
    sched_mask: np.ndarray,  # (S,N) bool
    sched_reason: np.ndarray,  # (S,N) int
    sched_score: np.ndarray,  # (S,N) float
    category_values: np.ndarray,  # (S,D,N) int64; empty disables
    category_caps: np.ndarray,  # (S,) int64; -1 unlimited
    state_entry_category: np.ndarray,  # (S,N) frozen pending/open category
    group_max_same_category: np.ndarray,  # (G,) int64; -1 unlimited
    include_pending_in_capacity: bool = False,
    tracker_flags: np.ndarray | None = None,  # (S,) bool; analytic participants
    refusal_details: np.ndarray | None = None,  # (S,N,2): owner (0=strategy,-1=account,g+1), cap subtype
    held_sides: np.ndarray | None = None,  # (S,N): a target slot's own side (0: the strategy's side)
) -> bool:
    is_tracker = tracker_flags is not None and bool(tracker_flags[s])
    if not is_in_universe[bar, j]:
        sched_reason[s, j] = codes.REJ_EXTERN
        return False
    if setup_skip_packed[s, bar, j]:
        sched_reason[s, j] = codes.REJ_SETUP_SKIP
        return False
    if not np.isfinite(score):
        sched_reason[s, j] = codes.REJ_SETUP_SKIP
        return False
    if enforce_extern:
        cnt = int(extern_deps_counts[s])
        if cnt > 0:
            for kk in range(cnt):
                d = int(extern_deps_ids[s, kk])
                if d < 0 or d == s:
                    continue
                if not sched_mask[d, j]:
                    sched_reason[s, j] = codes.REJ_EXTERN
                    return False
    if state_active[s, j]:
        sched_reason[s, j] = codes.REJ_SETUP_SKIP
        return False
    if state_pend_entry[s, j]:
        sched_reason[s, j] = codes.REJ_SETUP_SKIP
        return False
    if not allow_opposite_same_sym and not is_tracker:
        side_s = int(sides[s])
        for k in range(state_active.shape[0]):
            if k == s:
                continue
            if tracker_flags is not None and bool(tracker_flags[k]):
                continue
            if state_active[k, j] and _held_side(sides, held_sides, k, j) != side_s:
                sched_reason[s, j] = codes.REJ_OPPOSITE_HELD
                return False
    if block_same_bar_reentry and state_exited_this_bar[s, j]:
        sched_reason[s, j] = codes.REJ_SAME_BAR_REENTRY
        return False
    if entry_require_flat_prev_close and state_was_active_prev_close[s, j]:
        sched_reason[s, j] = codes.REJ_HELD_PREV_CLOSE
        return False
    ms = int(max_setups[s])
    if ms > 0 and (int(pending_count_by_strat[s]) + int(scheduled_count[s])) >= ms:
        sched_reason[s, j] = codes.REJ_CAPACITY
        if refusal_details is not None:
            refusal_details[s, j, 1] = 1  # MaxSetups rather than MaxPositions
        return False
    if group_symbol_counts.shape[0] > 0:
        for g in range(group_symbol_counts.shape[0]):
            if not group_members[g, s]:
                continue
            max_same_symbol = int(group_max_same_symbol[g])
            if max_same_symbol > 0 and int(group_symbol_counts[g, j]) >= max_same_symbol:
                sched_reason[s, j] = codes.REJ_MAX_SAME_SYMBOL
                if refusal_details is not None:
                    refusal_details[s, j, 0] = g + 1
                return False
    if category_values.shape[0] > 0:
        candidate_category = int(category_values[s, bar, j])
        if candidate_category != 0:
            strategy_cap = int(category_caps[s])
            if strategy_cap >= 0:
                category_count = 0
                for k in range(state_active.shape[1]):
                    if (
                        (state_active[s, k] or state_pend_entry[s, k])
                        and int(state_entry_category[s, k]) == candidate_category
                    ):
                        category_count += 1
                    if sched_mask[s, k] and int(category_values[s, bar, k]) == candidate_category:
                        category_count += 1
                if category_count >= strategy_cap:
                    sched_reason[s, j] = codes.REJ_MAX_SAME_CATEGORY
                    return False
            if group_max_same_category.shape[0] > 0:
                for g in range(group_max_same_category.shape[0]):
                    group_cap = int(group_max_same_category[g])
                    if group_cap < 0 or not group_members[g, s]:
                        continue
                    category_count = 0
                    for member in range(state_active.shape[0]):
                        if not group_members[g, member]:
                            continue
                        for k in range(state_active.shape[1]):
                            if (
                                (state_active[member, k] or state_pend_entry[member, k])
                                and int(state_entry_category[member, k]) == candidate_category
                            ):
                                category_count += 1
                            if (
                                sched_mask[member, k]
                                and int(category_values[member, bar, k]) == candidate_category
                            ):
                                category_count += 1
                    if category_count >= group_cap:
                        sched_reason[s, j] = codes.REJ_MAX_SAME_CATEGORY
                        if refusal_details is not None:
                            refusal_details[s, j, 0] = g + 1
                        return False
    if symbol_taken[j] and not is_tracker:
        if not (allow_multi_strategy_same_symbol and enforce_extern and int(extern_deps_counts[s]) > 0):
            sched_reason[s, j] = codes.REJ_MAX_SAME_SYMBOL
            if refusal_details is not None:
                refusal_details[s, j, 0] = -1
            return False
    active_cnt = 0
    for k in range(state_active.shape[1]):
        if state_active[s, k]:
            active_cnt += 1
    cap_count = active_cnt + scheduled_count[s]
    if include_pending_in_capacity:
        cap_count += int(pending_count_by_strat[s])
    if cap_count >= int(max_positions[s]):
        sched_reason[s, j] = codes.REJ_CAPACITY
        return False
    sched_mask[s, j] = True
    sched_reason[s, j] = codes.REJ_NONE
    sched_score[s, j] = float(score)
    scheduled_count[s] += 1
    if not allow_multi_strategy_same_symbol and not is_tracker:
        symbol_taken[j] = True
    if group_symbol_counts.shape[0] > 0:
        for g in range(group_symbol_counts.shape[0]):
            if group_members[g, s]:
                group_symbol_counts[g, j] += 1
    return True


@njit(cache=True)
def allocate_entries_sequential(  # noqa: PLR0913
    bar: int,
    entry_signals: np.ndarray,  # (S,D,N) bool
    setup_scores: np.ndarray,  # (S,D,N) float
    setup_skip_packed: np.ndarray,  # (S,D,N) bool
    extern_deps_ids: np.ndarray,  # (S,K) int32 (-1 padded)
    extern_deps_counts: np.ndarray,  # (S,) int32
    is_in_universe: np.ndarray,  # (D,N) bool
    state_active: np.ndarray,  # (S,N) bool
    state_pend_entry: np.ndarray,  # (S,N) bool
    state_exited_this_bar: np.ndarray,  # (S,N) bool
    state_was_active_prev_close: np.ndarray,  # (S,N) bool
    max_positions: np.ndarray,  # (S,) int
    pending_count_by_strat: np.ndarray,  # (S,) int
    max_setups: np.ndarray,  # (S,) int
    stats_group_members: np.ndarray,  # (G,S) bool
    stats_group_max_same_symbol: np.ndarray,  # (G,) int32
    block_same_bar_reentry: bool,
    entry_require_flat_prev_close: bool,
    allow_multi_strategy_same_symbol: bool,
    sides: np.ndarray,  # (S,) int
    allow_opposite_same_sym: bool,
    include_pending_in_capacity: bool = False,
    category_values: np.ndarray | None = None,
    category_caps: np.ndarray | None = None,
    state_entry_category: np.ndarray | None = None,
    stats_group_max_same_category: np.ndarray | None = None,
    tracker_flags: np.ndarray | None = None,
    refusal_details: np.ndarray | None = None,  # (S,N,2): owner (0=strategy,-1=account,g+1), cap subtype
    held_sides: np.ndarray | None = None,  # (S,N): a target slot's own side (0: the strategy's side)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    S, _, N = entry_signals.shape
    sched_mask = np.zeros((S, N), dtype=np.bool_)
    sched_reason = np.zeros((S, N), dtype=np.int16)
    sched_score = np.full((S, N), np.nan, dtype=np.float64)
    scheduled_count = np.zeros(S, dtype=np.int32)
    symbol_taken = np.zeros(N, dtype=np.bool_)
    group_symbol_counts = _init_group_counts(stats_group_members, state_active) if stats_group_members.shape[0] > 0 else np.zeros((0, N), dtype=np.int32)
    category_values_eff = category_values if category_values is not None else np.zeros((0, 0, 0), dtype=np.int64)
    category_caps_eff = category_caps if category_caps is not None else np.full(S, -1, dtype=np.int64)
    state_entry_category_eff = state_entry_category if state_entry_category is not None else np.zeros((S, N), dtype=np.int64)
    group_category_caps_eff = stats_group_max_same_category if stats_group_max_same_category is not None else np.zeros(0, dtype=np.int64)
    for s in range(S):
        scores = setup_scores[s, bar]
        sig = entry_signals[s, bar]
        # ALC-04: a stable sort on the raw score, best first, lower symbol first on ties
        key = np.empty(N, dtype=np.float64)
        for j in range(N):
            key[j] = -float(scores[j]) if sig[j] else np.inf
        order = np.argsort(key, kind="mergesort")
        for kk in range(N):
            j = int(order[kk])
            if not sig[j]:
                continue
            try_schedule(
                bar, s, j, is_in_universe, setup_skip_packed,
                extern_deps_ids, extern_deps_counts, True,
                state_active, state_pend_entry, state_exited_this_bar,
                state_was_active_prev_close, max_positions, pending_count_by_strat,
                max_setups, scheduled_count, symbol_taken,
                stats_group_members, stats_group_max_same_symbol, group_symbol_counts,
                float(scores[j]), block_same_bar_reentry, entry_require_flat_prev_close,
                allow_multi_strategy_same_symbol, sides, allow_opposite_same_sym,
                sched_mask, sched_reason, sched_score,
                category_values_eff, category_caps_eff, state_entry_category_eff,
                group_category_caps_eff, include_pending_in_capacity, tracker_flags, refusal_details, held_sides,
            )
    return sched_mask, sched_reason, sched_score


@njit(cache=True)
def allocate_entries_turns(  # noqa: PLR0913
    bar: int,
    entry_signals: np.ndarray,  # (S,D,N) bool
    setup_scores: np.ndarray,  # (S,D,N) float
    setup_skip_packed: np.ndarray,  # (S,D,N) bool
    extern_deps_ids: np.ndarray,  # (S,K) int32 (-1 padded)
    extern_deps_counts: np.ndarray,  # (S,) int32
    is_in_universe: np.ndarray,  # (D,N) bool
    state_active: np.ndarray,  # (S,N) bool
    state_pend_entry: np.ndarray,  # (S,N) bool
    state_exited_this_bar: np.ndarray,  # (S,N) bool
    state_was_active_prev_close: np.ndarray,  # (S,N) bool
    max_positions: np.ndarray,  # (S,) int
    pending_count_by_strat: np.ndarray,  # (S,) int
    max_setups: np.ndarray,  # (S,) int
    stats_group_members: np.ndarray,  # (G,S) bool
    stats_group_max_same_symbol: np.ndarray,  # (G,) int32
    block_same_bar_reentry: bool,
    entry_require_flat_prev_close: bool,
    allow_multi_strategy_same_symbol: bool,
    sides: np.ndarray,  # (S,) int
    allow_opposite_same_sym: bool,
    include_pending_in_capacity: bool = False,
    category_values: np.ndarray | None = None,
    category_caps: np.ndarray | None = None,
    state_entry_category: np.ndarray | None = None,
    stats_group_max_same_category: np.ndarray | None = None,
    tracker_flags: np.ndarray | None = None,
    refusal_details: np.ndarray | None = None,  # (S,N,2): owner (0=strategy,-1=account,g+1), cap subtype
    held_sides: np.ndarray | None = None,  # (S,N): a target slot's own side (0: the strategy's side)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    S, _, N = entry_signals.shape
    sched_mask = np.zeros((S, N), dtype=np.bool_)
    sched_reason = np.zeros((S, N), dtype=np.int16)
    sched_score = np.full((S, N), np.nan, dtype=np.float64)
    scheduled_count = np.zeros(S, dtype=np.int32)
    symbol_taken = np.zeros(N, dtype=np.bool_)
    group_symbol_counts = _init_group_counts(stats_group_members, state_active) if stats_group_members.shape[0] > 0 else np.zeros((0, N), dtype=np.int32)
    category_values_eff = category_values if category_values is not None else np.zeros((0, 0, 0), dtype=np.int64)
    category_caps_eff = category_caps if category_caps is not None else np.full(S, -1, dtype=np.int64)
    state_entry_category_eff = state_entry_category if state_entry_category is not None else np.zeros((S, N), dtype=np.int64)
    group_category_caps_eff = stats_group_max_same_category if stats_group_max_same_category is not None else np.zeros(0, dtype=np.int64)
    # ALC-04: a stable sort on the raw score, best first, lower symbol first on ties
    order_mat = np.empty((S, N), dtype=np.int32)
    key = np.empty(N, dtype=np.float64)
    for s in range(S):
        scores = setup_scores[s, bar]
        sig = entry_signals[s, bar]
        for j in range(N):
            key[j] = -float(scores[j]) if sig[j] else np.inf
        order_mat[s] = np.argsort(key, kind="mergesort")
    ptr = np.zeros(S, dtype=np.int32)
    made_progress = True
    while made_progress:
        made_progress = False
        for s in range(S):
            scores = setup_scores[s, bar]
            sig = entry_signals[s, bar]
            while ptr[s] < N:
                j = int(order_mat[s, ptr[s]])
                ptr[s] += 1
                if not sig[j]:
                    continue
                ok = try_schedule(
                    bar, s, j, is_in_universe, setup_skip_packed,
                    extern_deps_ids, extern_deps_counts, True,
                    state_active, state_pend_entry, state_exited_this_bar,
                    state_was_active_prev_close, max_positions, pending_count_by_strat,
                    max_setups, scheduled_count, symbol_taken,
                    stats_group_members, stats_group_max_same_symbol, group_symbol_counts,
                    float(scores[j]), block_same_bar_reentry, entry_require_flat_prev_close,
                    allow_multi_strategy_same_symbol, sides, allow_opposite_same_sym,
                    sched_mask, sched_reason, sched_score,
                    category_values_eff, category_caps_eff, state_entry_category_eff,
                    group_category_caps_eff, include_pending_in_capacity, tracker_flags, refusal_details, held_sides,
                )
                if ok:
                    made_progress = True
                    break
    return sched_mask, sched_reason, sched_score


@njit(cache=True)
def allocate_entries_global(  # noqa: PLR0913
    bar: int,
    entry_signals: np.ndarray,  # (S,D,N) bool
    setup_scores: np.ndarray,  # (S,D,N) float
    setup_skip_packed: np.ndarray,  # (S,D,N) bool
    extern_deps_ids: np.ndarray,  # (S,K) int32 (-1 padded)
    extern_deps_counts: np.ndarray,  # (S,) int32
    is_in_universe: np.ndarray,  # (D,N) bool
    state_active: np.ndarray,  # (S,N) bool
    state_pend_entry: np.ndarray,  # (S,N) bool
    state_exited_this_bar: np.ndarray,  # (S,N) bool
    state_was_active_prev_close: np.ndarray,  # (S,N) bool
    max_positions: np.ndarray,  # (S,) int
    pending_count_by_strat: np.ndarray,  # (S,) int
    max_setups: np.ndarray,  # (S,) int
    stats_group_members: np.ndarray,  # (G,S) bool
    stats_group_max_same_symbol: np.ndarray,  # (G,) int32
    block_same_bar_reentry: bool,
    entry_require_flat_prev_close: bool,
    allow_multi_strategy_same_symbol: bool,
    sides: np.ndarray,  # (S,) int
    allow_opposite_same_sym: bool,
    include_pending_in_capacity: bool = False,
    category_values: np.ndarray | None = None,
    category_caps: np.ndarray | None = None,
    state_entry_category: np.ndarray | None = None,
    stats_group_max_same_category: np.ndarray | None = None,
    tracker_flags: np.ndarray | None = None,
    refusal_details: np.ndarray | None = None,  # (S,N,2): owner (0=strategy,-1=account,g+1), cap subtype
    held_sides: np.ndarray | None = None,  # (S,N): a target slot's own side (0: the strategy's side)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    S, _, N = entry_signals.shape
    sched_mask = np.zeros((S, N), dtype=np.bool_)
    sched_reason = np.zeros((S, N), dtype=np.int16)
    sched_score = np.full((S, N), np.nan, dtype=np.float64)
    scheduled_count = np.zeros(S, dtype=np.int32)
    symbol_taken = np.zeros(N, dtype=np.bool_)
    group_symbol_counts = _init_group_counts(stats_group_members, state_active) if stats_group_members.shape[0] > 0 else np.zeros((0, N), dtype=np.int32)
    category_values_eff = category_values if category_values is not None else np.zeros((0, 0, 0), dtype=np.int64)
    category_caps_eff = category_caps if category_caps is not None else np.full(S, -1, dtype=np.int64)
    state_entry_category_eff = state_entry_category if state_entry_category is not None else np.zeros((S, N), dtype=np.int64)
    group_category_caps_eff = stats_group_max_same_category if stats_group_max_same_category is not None else np.zeros(0, dtype=np.int64)
    Kmax = S * N
    cand_key = np.empty(Kmax, dtype=np.float64)
    cand_s = np.empty(Kmax, dtype=np.int32)
    cand_j = np.empty(Kmax, dtype=np.int32)
    k = 0
    # ALC-04: a stable sort on the raw score; ties keep the enumeration order, lower symbol
    # first, then lower strategy. Removing tracker rows leaves the real candidates' order
    # unchanged (E.4), so trackers need no separate pass.
    for j in range(N):
        for s in range(S):
            if not entry_signals[s, bar, j]:
                continue
            sc = float(setup_scores[s, bar, j])
            if not np.isfinite(sc):
                continue
            cand_key[k] = -sc
            cand_s[k] = s
            cand_j[k] = j
            k += 1
    if k == 0:
        return sched_mask, sched_reason, sched_score
    order = np.argsort(cand_key[:k], kind="mergesort")
    for kk in range(k):
        idx = int(order[kk])
        s = int(cand_s[idx])
        j = int(cand_j[idx])
        score = float(setup_scores[s, bar, j])
        try_schedule(
            bar, s, j, is_in_universe, setup_skip_packed,
            extern_deps_ids, extern_deps_counts, False,
            state_active, state_pend_entry, state_exited_this_bar,
            state_was_active_prev_close, max_positions, pending_count_by_strat,
            max_setups, scheduled_count, symbol_taken,
            stats_group_members, stats_group_max_same_symbol, group_symbol_counts,
            score, block_same_bar_reentry, entry_require_flat_prev_close,
            allow_multi_strategy_same_symbol, sides, allow_opposite_same_sym,
            sched_mask, sched_reason, sched_score,
            category_values_eff, category_caps_eff, state_entry_category_eff,
            group_category_caps_eff, include_pending_in_capacity, tracker_flags, refusal_details, held_sides,
        )
    return sched_mask, sched_reason, sched_score


def allocate_entries_realtest(  # noqa: PLR0913
    *,
    bar: int,
    entry_signals: np.ndarray,     # (S,1,N) bool
    setup_scores: np.ndarray,      # (S,1,N) float
    setup_skip_packed: np.ndarray,  # (S,1,N) bool
    is_in_universe: np.ndarray,    # (1,N) bool
    state_active: np.ndarray,      # (S,N) bool
    state_pend_entry: np.ndarray,  # (S,N) bool
    state_exited_this_bar: np.ndarray,  # (S,N) bool
    state_exit_release: np.ndarray | None = None,  # (S,N) bool; next-open exit occupancy release
    state_was_active_prev_close: np.ndarray,  # (S,N) bool
    sides: np.ndarray,             # (S,) int
    max_positions: np.ndarray,     # (S,) int
    max_setups: np.ndarray,        # (S,) int
    strat_order: np.ndarray,       # (S,) int — iteration order (C.2)
    this_close_strategies: np.ndarray | None = None,  # (S,) bool; ordinary orders rank first
    rt_selection_mode: str = "default",
    max_per_turn: np.ndarray,      # (S,) int (C.4)
    # Exposure accumulators (running, updated as entries scheduled)
    long_val: float,
    short_val: float,
    eq_mtm: float,
    max_long_exposure: float,
    max_short_exposure: float,
    min_net_exposure: float = float("-inf"),
    max_net_exposure: float,
    max_gross_exposure: float,
    # B.1 exposure groups
    group_long: np.ndarray | None,   # (G,) float
    group_short: np.ndarray | None,  # (G,) float
    group_caps: np.ndarray | None,   # (G,4) float [max_long, max_short, max_net, max_gross]
    group_members: np.ndarray | None,  # (G,S) bool
    # B.2 categories
    cat_counts: np.ndarray | None,   # (C,) int
    cat_ids: np.ndarray | None,      # (N,) int
    max_same_cat: int,
    # B.3 dollar caps
    max_invested: float,
    max_long_invested: float,
    max_short_invested: float,
    # B.4 entry caps
    max_new_entries: int,
    # Sizing context
    sizing_fn,  # callable(si, j, exec_px[, running_long_exposure]) -> shares
    prices: np.ndarray,  # (N,) live fill prices
    risk_beta_by_symbol: np.ndarray | None = None,
    current_net_beta_exposure: float = 0.0,
    current_gross_beta_exposure: float = 0.0,
    unknown_beta_notional: float = 0.0,
    min_net_beta_exposure: float | None = None,
    max_net_beta_exposure: float | None = None,
    max_gross_beta_exposure: float | None = None,
    beta_constraint_counts_out: dict[str, int] | None = None,
    max_long_exposure_by_strategy: np.ndarray | None = None,
    max_short_exposure_by_strategy: np.ndarray | None = None,
    min_net_exposure_by_strategy: np.ndarray | None = None,
    max_net_exposure_by_strategy: np.ndarray | None = None,
    max_gross_exposure_by_strategy: np.ndarray | None = None,
    setup_skip_max_long_net_by_strategy: np.ndarray | None = None,
    setup_skip_max_short_net_by_strategy: np.ndarray | None = None,
    setup_skip_netexp_source: str = "portfolio",
    constraint_price_fn=None,  # callable(si, j, exec_px) -> OrderPrice anchor
    # P1-B1 Phase 3: when True, sizing_fn is called with a 4th arg = the running long exposure (_lv)
    # so a buying-power-aware sizer shares the leverage budget across same-bar entries. Default False
    # keeps the legacy 3-arg call (and 3-arg sizing_fn lambdas) byte-identical.
    sizing_uses_running_exposure: bool = False,
    qty_round_step: float | np.ndarray,  # Reduce rounding step: scalar or (S,) per strategy
    # C.6 Reduce
    reduce_flags: np.ndarray | None,  # (S,) bool
    qty_min: float,
    reduce_floors: np.ndarray | None = None,  # (S,) dollar floors; True is 1.0
    reduce_floor_fn=None,  # callable(si, j) -> decision-time dollar floor
    # R1.1: contract multiplier. Default 1.0 keeps every cap byte-identical for equity/spot. The
    # caller passes its already-point_value-scaled running exposure (long_val/short_val) and equity
    # (eq_mtm), so the per-candidate notional (pos_val) and the Reduce share-conversion must scale by
    # point_value too — otherwise a futures candidate looks ~point_value× too small and a cap admits
    # ~point_value× too much TRUE exposure.
    point_value: float = 1.0,
    max_symbol_exposure: float = float("inf"),
    symbol_signed_quantity: np.ndarray | None = None,  # (N,) filled and working orders
    # StatsGroup
    stats_group_members: np.ndarray,  # (G',S) bool
    # R-c aggregate StatsGroup caps. Values use RT_GROUP_CAP_FIELDS order.
    stats_group_cap_members: np.ndarray | None = None,
    stats_group_cap_values: np.ndarray | None = None,
    stats_group_cap_bases: np.ndarray | None = None,
    stats_group_cap_position_counts: np.ndarray | None = None,
    stats_group_cap_new_counts: np.ndarray | None = None,
    stats_group_cap_long_values: np.ndarray | None = None,
    stats_group_cap_short_values: np.ndarray | None = None,
    stats_group_bounded_cap_values: np.ndarray | None = None,  # optional (G,8), NaN absent
    stats_group_cap_new_values: np.ndarray | None = None,  # gross selected dollars; caller owns reset
    stats_group_cap_free_cash: np.ndarray | None = None,  # (G,) cash minus reservations
    stats_group_cap_symbol_values: np.ndarray | None = None,  # (G,N) gross investment
    stats_group_cap_category_values: np.ndarray | None = None,  # (G,K) frozen category investment
    stats_group_cap_category_ids: np.ndarray | None = None,  # (K,) sorted category labels, including zero
    entry_futures_margin_fn=None,
    entry_commission_fn=None,  # callable(si,j,shares,order_px) -> commission debit
    stats_group_max_same_symbol: np.ndarray,  # (G',) int
    # Other
    block_same_bar_reentry: bool,
    entry_require_flat_prev_close: bool,
    allow_multi_strategy_same_symbol: bool,
    allow_opposite_same_sym: bool,
    tracker_flags: np.ndarray | None = None,  # (S,) bool — E.4 tracker strategies
    held_sides: np.ndarray | None = None,  # (S,N): a target slot's own side (0: the strategy's side)
    count_exited_this_bar_in_capacity: bool = False,
    count_exited_this_bar_in_stats_groups: bool = False,
    count_pending_in_capacity: bool = False,
    count_pending_in_stats_groups: bool = False,
    setup_skip_runtime_fn=None,
    # (S,) bool: size the candidate's order before its SetupSkip, which counts it in OrderSum,
    # NetExp and the NetExp guards (kernel SS_CAND)
    candidate_order_needed: np.ndarray | None = None,
    # the account's working orders and spill remainders, which the money caps also hold
    # (reservation contract; kernel _reserved_orders)
    reserved_long_val: float = 0.0,
    reserved_short_val: float = 0.0,
    candidate_materializes_as_blocker: np.ndarray | None = None,
    entry_universe_by_strategy: np.ndarray | None = None,
    trace_decisions: list[dict[str, object]] | None = None,
    refused_entry_sink=None,
    scheduled_order_out: list[tuple[int, int]] | None = None,
    reduced_orders_out: set[tuple[int, int]] | None = None,
    materialized_setup_out: np.ndarray | None = None,
    close_reservations_out: dict[tuple[int, int], tuple[float, float, float]] | None = None,
    frozen_close_shares: dict[tuple[int, int], float] | None = None,
    # Canonical pending lifecycle input. Legacy direct callers may omit it; the bool flag is
    # retained as a compatibility fallback, while the driver always supplies realized shares.
    state_pend_entry_shares: np.ndarray | None = None,
    category_values: np.ndarray | None = None,  # (S,1,N) int64
    category_caps: np.ndarray | None = None,  # (S,) int64; -1 unlimited
    state_entry_category: np.ndarray | None = None,  # (S,N) frozen category
    stats_group_max_same_category: np.ndarray | None = None,  # (G',) int64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrated allocator with exposure-aware constraint checking and Reduce.

    Returns (sched_mask, sched_shares, sched_reason) where sched_shares[si,j] > 0 indicates
    pre-computed shares that _fill_scheduled_entries should use (frozen_shares).

    Key property: continuous constraints (exposure caps, group caps, dollar caps) are
    checked with running accumulators that include already-scheduled entries. This prevents
    over-allocation that would only be caught later by _check_and_commit_fill.
    """
    S, _, N = entry_signals.shape
    qty_round_steps = np.broadcast_to(np.asarray(qty_round_step, dtype=np.float64), (S,))
    sched_mask = np.zeros((S, N), dtype=np.bool_)
    sched_shares = np.zeros((S, N), dtype=np.float64)
    sched_reason = np.zeros((S, N), dtype=np.int16)
    if np.isfinite(max_symbol_exposure):
        if symbol_signed_quantity is None or np.shape(symbol_signed_quantity) != (N,):
            raise ValueError("finite max_symbol_exposure requires symbol_signed_quantity (N,)")
        running_symbol_quantity = np.asarray(symbol_signed_quantity, dtype=np.float64).copy()
    else:
        running_symbol_quantity = None
    scheduled_count = np.zeros(S, dtype=np.int32)
    setup_slots_used = np.zeros(S, dtype=np.int32)
    symbol_taken = np.zeros(N, dtype=np.bool_)
    new_entries_total = 0
    # Copy running exposure accumulators (mutated during scheduling)
    _lv = float(long_val)
    _sv = float(short_val)
    _setup_skip_order_only_netexp = (
        str(setup_skip_netexp_source or "portfolio").strip().lower() == "order_only"
    )
    # each strategy's orders accepted so far in this call, signed at the order price
    own_order_val = np.zeros(S, dtype=np.float64)
    # each order's anchor (the price its reservation uses), for a SetupSkip's OrderSum
    sched_order_px = np.full((S, N), np.nan, dtype=np.float64)
    if group_members is not None and tracker_flags is not None:
        group_members = np.asarray(group_members, dtype=np.bool_) & ~np.asarray(
            tracker_flags, dtype=np.bool_
        )[None, :]
    _gl = group_long.copy() if group_long is not None else None
    _gs = group_short.copy() if group_short is not None else None
    _cc = cat_counts.copy() if cat_counts is not None else None
    # E.4: real candidates check MaxSameCat against real accepts only (the fill-time count
    # skips trackers too); tracker candidates keep the running count of every accept (_cc).
    _cc_real = (
        cat_counts.copy()
        if cat_counts is not None and tracker_flags is not None
        else _cc
    )
    _category_values = (
        np.asarray(category_values, dtype=np.int64)
        if category_values is not None else None
    )
    _category_caps = (
        np.asarray(category_caps, dtype=np.int64)
        if category_caps is not None else None
    )
    _entry_category = (
        np.asarray(state_entry_category, dtype=np.int64)
        if state_entry_category is not None else None
    )
    _group_category_caps = (
        np.asarray(stats_group_max_same_category, dtype=np.int64)
        if stats_group_max_same_category is not None else None
    )
    G_cap = (
        int(stats_group_cap_members.shape[0])
        if stats_group_cap_members is not None
        and np.asarray(stats_group_cap_members).ndim == 2
        and np.asarray(stats_group_cap_members).shape[1] == S
        else 0
    )
    if G_cap > 0:
        _cap_mem = np.asarray(stats_group_cap_members, dtype=np.bool_)
        _cap_values = np.asarray(stats_group_cap_values, dtype=np.float64)
        if _cap_values.shape != (G_cap, len(RT_GROUP_CAP_INDEX)):
            raise ValueError(
                "allocate_entries_realtest: stats_group_cap_values shape does not match cap members"
            )
        _cap_pos = (
            np.asarray(stats_group_cap_position_counts, dtype=np.float64)
            if stats_group_cap_position_counts is not None
            else np.zeros(G_cap, dtype=np.float64)
        )
        _cap_new = (
            np.asarray(stats_group_cap_new_counts, dtype=np.float64)
            if stats_group_cap_new_counts is not None
            else np.zeros(G_cap, dtype=np.float64)
        )
        _cap_lv = (
            np.asarray(stats_group_cap_long_values, dtype=np.float64)
            if stats_group_cap_long_values is not None
            else np.zeros(G_cap, dtype=np.float64)
        )
        _cap_sv = (
            np.asarray(stats_group_cap_short_values, dtype=np.float64)
            if stats_group_cap_short_values is not None
            else np.zeros(G_cap, dtype=np.float64)
        )
    else:
        _cap_mem = np.zeros((0, S), dtype=np.bool_)
        _cap_values = np.zeros((0, len(RT_GROUP_CAP_INDEX)), dtype=np.float64)
        _cap_pos = np.zeros(0, dtype=np.float64)
        _cap_new = np.zeros(0, dtype=np.float64)
        _cap_lv = np.zeros(0, dtype=np.float64)
        _cap_sv = np.zeros(0, dtype=np.float64)
    _bounded_caps = None
    _bounded_new = None
    _bounded_cash = None
    _bounded_symbol = None
    _bounded_category = None
    _bounded_category_ids = None
    if stats_group_bounded_cap_values is not None:
        _bounded_caps = np.asarray(stats_group_bounded_cap_values, dtype=np.float64)
        if G_cap == 0 or _bounded_caps.shape != (G_cap, len(RT_BOUNDED_GROUP_CAP_FIELDS)):
            raise ValueError("allocate_entries_realtest: stats_group_bounded_cap_values shape does not match cap members")
        for field_index, field_name in enumerate(RT_BOUNDED_GROUP_CAP_FIELDS):
            if np.any(np.isinf(_bounded_caps[:, field_index])):
                raise ValueError(f"allocate_entries_realtest: {field_name} must be finite or absent (NaN)")
        if np.any(np.isfinite(_bounded_caps[:, 2:4])):
            if stats_group_cap_new_values is None:
                raise ValueError("allocate_entries_realtest: new-order budget caps require stats_group_cap_new_values")
        if stats_group_cap_new_values is not None:
            _bounded_new = np.asarray(stats_group_cap_new_values, dtype=np.float64)
            if _bounded_new.shape != (G_cap,):
                raise ValueError("allocate_entries_realtest: stats_group_cap_new_values shape does not match cap members")
        if np.any(np.isfinite(_bounded_caps[:, 4])) and stats_group_cap_free_cash is None:
            raise ValueError("allocate_entries_realtest: min_free_cash requires stats_group_cap_free_cash")
        if np.any(np.isfinite(_bounded_caps[:, 5])) and stats_group_cap_symbol_values is None:
            raise ValueError("allocate_entries_realtest: max_symbol_exposure requires stats_group_cap_symbol_values")
        if np.any(np.isfinite(_bounded_caps[:, 6:8])) and (
            stats_group_cap_category_values is None or stats_group_cap_category_ids is None
        ):
            raise ValueError("allocate_entries_realtest: monetary category caps require category book and ids")
        if stats_group_cap_free_cash is not None:
            _bounded_cash = np.asarray(stats_group_cap_free_cash, dtype=np.float64)
            if _bounded_cash.shape != (G_cap,):
                raise ValueError("allocate_entries_realtest: stats_group_cap_free_cash shape does not match cap members")
        if stats_group_cap_symbol_values is not None:
            _bounded_symbol = np.asarray(stats_group_cap_symbol_values, dtype=np.float64)
            if _bounded_symbol.shape != (G_cap, N):
                raise ValueError("allocate_entries_realtest: stats_group_cap_symbol_values shape does not match cap members")
        if stats_group_cap_category_values is not None:
            _bounded_category = np.asarray(stats_group_cap_category_values, dtype=np.float64)
            _bounded_category_ids = np.asarray(stats_group_cap_category_ids, dtype=np.int64)
            if _bounded_category.shape != (G_cap, _bounded_category_ids.size):
                raise ValueError("allocate_entries_realtest: stats_group_cap_category_values shape does not match cap members")
    G_sg = int(stats_group_members.shape[0]) if stats_group_members.ndim == 2 and stats_group_members.shape[0] > 0 else 0
    if state_exit_release is None:
        _exit_release = np.zeros((S, N), dtype=np.bool_)
    else:
        _exit_release = np.asarray(state_exit_release, dtype=np.bool_)
        if _exit_release.shape != (S, N):
            raise ValueError(
                f"allocate_entries_realtest: state_exit_release has shape {tuple(_exit_release.shape)}, "
                f"expected {(S, N)}"
            )
    if state_pend_entry_shares is None:
        # Compatibility for direct allocator callers that predate realized-share state.
        pending_occupant = np.asarray(state_pend_entry, dtype=np.bool_).copy()
    else:
        pending_shares = np.asarray(state_pend_entry_shares, dtype=np.float64)
        if pending_shares.shape != (S, N):
            raise ValueError(
                f"allocate_entries_realtest: state_pend_entry_shares has shape {tuple(pending_shares.shape)}, "
                f"expected {(S, N)}"
            )
        pending_occupant = np.asarray(state_pend_entry, dtype=np.bool_) & np.isfinite(pending_shares) & (
            np.abs(pending_shares) > 0.0
        )
    # Category caps always count resting orders ("pending occupants")
    # where they do not take capacity slots.
    category_occupant = pending_occupant.copy()
    # a spill remainder's position already holds its slot (kernel W.po)
    pending_occupant &= ~np.asarray(state_active, dtype=np.bool_)
    if not count_pending_in_capacity and not count_pending_in_stats_groups:
        pending_occupant[:, :] = False
    setup_slots_used[:] = np.count_nonzero(pending_occupant, axis=1)
    sg_sym_counts = np.zeros((G_sg, N), dtype=np.int32) if G_sg > 0 else np.zeros((0, N), dtype=np.int32)
    if G_sg > 0:
        # Vectorized masked reduction (byte-identical integer counts) of the per-(g, si, j) loop:
        # sg_sym_counts[g, j] = number of member strategies of group g with an active position in
        # symbol j, plus (optionally) pending-not-active and exited-this-bar members.
        _active_for_capacity = state_active & (~_exit_release)
        sg_sym_counts += _group_symbol_counts(stats_group_members, _active_for_capacity)
        if count_pending_in_stats_groups:
            sg_sym_counts += _group_symbol_counts(
                stats_group_members, pending_occupant & ~state_active
            )
        if count_exited_this_bar_in_stats_groups:
            sg_sym_counts += _group_symbol_counts(stats_group_members, state_exited_this_bar)

    # Validate the ordinary candidate materialization mask once before allocation.
    if candidate_materializes_as_blocker is not None:
        blocker = np.asarray(candidate_materializes_as_blocker)
        if blocker.shape != (S, N):
            raise ValueError(
                f"allocate_entries_realtest: candidate_materializes_as_blocker has shape "
                f"{tuple(blocker.shape)}, expected {(S, N)}"
            )
        if blocker.dtype != np.bool_ and not np.issubdtype(blocker.dtype, np.integer):
            raise ValueError(
                "allocate_entries_realtest: candidate_materializes_as_blocker must be a "
                f"boolean matrix, got {blocker.dtype}"
            )

    def _validate_cap_vector(arr, name):
        if arr is None:
            return
        a = np.asarray(arr)
        if a.shape != (S,):
            raise ValueError(
                f"allocate_entries_realtest: {name} has shape {tuple(a.shape)}, expected {(S,)}"
            )
        if not np.issubdtype(a.dtype, np.number):
            raise ValueError(
                f"allocate_entries_realtest: {name} must be numeric, got {a.dtype}"
            )

    _validate_cap_vector(max_long_exposure_by_strategy, "max_long_exposure_by_strategy")
    _validate_cap_vector(max_short_exposure_by_strategy, "max_short_exposure_by_strategy")
    _validate_cap_vector(min_net_exposure_by_strategy, "min_net_exposure_by_strategy")
    _validate_cap_vector(max_net_exposure_by_strategy, "max_net_exposure_by_strategy")
    _validate_cap_vector(max_gross_exposure_by_strategy, "max_gross_exposure_by_strategy")
    def _setup_skip_net_caps(arr, name):
        # SetupSkip exposure-cap guards: one cap per strategy, or per (strategy, symbol)
        # when a clocked strategy reads its cap at a per-symbol source row.
        if arr is None:
            return None
        a = np.asarray(arr)
        if a.shape == (S, N):
            if not np.issubdtype(a.dtype, np.number):
                raise ValueError(
                    f"allocate_entries_realtest: {name} must be numeric, got {a.dtype}"
                )
            return a
        _validate_cap_vector(a, name)
        return a[:, None]

    # (S, 1) or (S, N); read as [si, j] or [si, 0]
    setup_skip_max_long_net_caps = _setup_skip_net_caps(
        setup_skip_max_long_net_by_strategy, "setup_skip_max_long_net_by_strategy"
    )
    setup_skip_max_short_net_caps = _setup_skip_net_caps(
        setup_skip_max_short_net_by_strategy, "setup_skip_max_short_net_by_strategy"
    )
    if min_net_exposure > max_net_exposure:
        raise ValueError("min_net_exposure cannot exceed max_net_exposure")
    if (
        min_net_exposure_by_strategy is not None
        and max_net_exposure_by_strategy is not None
        and np.any(
            np.asarray(min_net_exposure_by_strategy, dtype=np.float64)
            > np.asarray(max_net_exposure_by_strategy, dtype=np.float64)
        )
    ):
        raise ValueError(
            "min_net_exposure_by_strategy cannot exceed max_net_exposure_by_strategy"
        )
    if G_cap > 0 and np.any(
        _cap_values[:, RT_GROUP_CAP_INDEX["min_net_exposure"]]
        > _cap_values[:, RT_GROUP_CAP_INDEX["max_net_exposure"]]
    ):
        raise ValueError("StatsGroup min_net_exposure cannot exceed max_net_exposure")
    if risk_beta_by_symbol is not None:
        risk_beta_by_symbol = np.asarray(risk_beta_by_symbol, dtype=np.float64)
        if risk_beta_by_symbol.shape != (N,):
            raise ValueError(
                f"risk_beta_by_symbol has shape {risk_beta_by_symbol.shape}, expected {(N,)}"
            )
        if (
            min_net_beta_exposure is not None
            and max_net_beta_exposure is not None
            and min_net_beta_exposure > max_net_beta_exposure
        ):
            raise ValueError(
                "min_net_beta_exposure cannot exceed max_net_beta_exposure"
            )

    running_net_beta = float(current_net_beta_exposure)
    running_gross_beta = float(current_gross_beta_exposure)

    decision_index = 0
    rt_turns_enabled = str(rt_selection_mode or "default").strip().lower() == "turns"
    turn_cursor = np.zeros(S, dtype=np.int32)
    # Signals, scores and universe membership do not change while this bar is
    # allocated. Turns only change the cursor and the running cap book.
    candidates_by_strategy: list[list[tuple[int, float]]] = []
    for si in range(S):
        sig = entry_signals[si, bar]
        scores = setup_scores[si, bar]
        candidates: list[tuple[int, float]] = []
        for candidate_index in np.flatnonzero(sig):
            j = int(candidate_index)
            in_universe = (
                bool(entry_universe_by_strategy[si, j])
                if entry_universe_by_strategy is not None
                else bool(is_in_universe[bar, j])
            )
            if not in_universe:
                sched_reason[si, j] = codes.REJ_EXTERN
                continue
            score = float(scores[j])
            if not np.isfinite(score):
                sched_reason[si, j] = codes.REJ_SETUP_SKIP
                continue
            candidates.append((j, score))
        candidates.sort(
            key=lambda item: item[1],
            reverse=True,
        )
        candidates_by_strategy.append(candidates)
    # Empty strategy turns have no state effects. Keep their original index in
    # the trace for each turn that does inspect a candidate.
    max_rounds = max((len(items) for items in candidates_by_strategy), default=0)
    # Native places ordinary orders a pass before ThisClose. Finish their Turns before
    # starting the close cohort, with the same running reservation book throughout.
    close_passes = (False, True) if this_close_strategies is not None else (False,)
    if rt_turns_enabled:
        active_offsets = [
            offset
            for offset in range(S)
            if candidates_by_strategy[int(strat_order[offset])]
            and int(max_per_turn[int(strat_order[offset])]) > 0
        ]
        turn_indices = (
            round_index * S + offset
            for close_pass in close_passes
            for round_index in range(max_rounds)
            for offset in active_offsets
            if this_close_strategies is None
            or bool(this_close_strategies[int(strat_order[offset])]) == close_pass
            if turn_cursor[int(strat_order[offset])]
            < len(candidates_by_strategy[int(strat_order[offset])])
        )
    else:
        turn_indices = (
            offset for close_pass in close_passes for offset in range(S)
            if this_close_strategies is None
            or bool(this_close_strategies[int(strat_order[offset])]) == close_pass
        )
    for strategy_turn_index in turn_indices:
        strategy_order_index = strategy_turn_index % S if rt_turns_enabled else strategy_turn_index
        si = int(strat_order[strategy_order_index])
        side = int(sides[si])
        account_participant = not (tracker_flags is not None and tracker_flags[si])
        cap_long_si = float(max_long_exposure_by_strategy[si]) if max_long_exposure_by_strategy is not None else float(max_long_exposure)
        cap_short_si = float(max_short_exposure_by_strategy[si]) if max_short_exposure_by_strategy is not None else float(max_short_exposure)
        min_net_si = float(min_net_exposure_by_strategy[si]) if min_net_exposure_by_strategy is not None else float(min_net_exposure)
        max_net_si = float(max_net_exposure_by_strategy[si]) if max_net_exposure_by_strategy is not None else float(max_net_exposure)
        cap_gross_si = float(max_gross_exposure_by_strategy[si]) if max_gross_exposure_by_strategy is not None else float(max_gross_exposure)
        cands = candidates_by_strategy[si]
        if not cands:
            continue
        entries_this_turn = 0
        mpt = int(max_per_turn[si])
        if rt_turns_enabled:
            candidate_start = int(turn_cursor[si])
            cands = cands[candidate_start:]
        else:
            candidate_start = 0
        candidate_rank = candidate_start
        candidate_offset = 0
        # state_active is not mutated within this allocator, so the strategy's active-position
        # count is invariant across its candidates — hoist it out of the per-candidate loop.
        active_count_before = int(np.count_nonzero(state_active[si] & (~_exit_release[si])))
        capacity_base = active_count_before
        if count_pending_in_capacity:
            capacity_base += int(np.count_nonzero(pending_occupant[si]))
        if count_exited_this_bar_in_capacity:
            capacity_base += int(np.count_nonzero(state_exited_this_bar[si]))
        for j, sc in cands:
            if rt_turns_enabled and entries_this_turn >= max(0, int(mpt)):
                break
            candidate_rank += 1
            if rt_turns_enabled:
                candidate_offset += 1
                # Advance past inspected candidates, including rejected candidates. This is
                # the RT Turns retry order that lets a failed candidate be followed by the
                # next eligible setup without spending the accepted-entry quota.
                turn_cursor[si] = int(candidate_start + candidate_offset)
            decision_index += 1
            if materialized_setup_out is not None:
                materialized_setup_out[si, j] = True
            scheduled_before = int(scheduled_count[si])
            remaining_slots_before = max(0, int(max_positions[si]) - active_count_before - scheduled_before)
            entries_this_turn_before = int(entries_this_turn)
            turn_slots_remaining_before = max(0, int(mpt) - entries_this_turn_before)
            new_entries_total_before = int(new_entries_total)
            symbol_taken_before = bool(symbol_taken[j])
            candidate_materializes = True
            if candidate_materializes_as_blocker is not None:
                # CR9: shape/dtype validated up front, so index directly (no silent swallow).
                candidate_materializes = bool(candidate_materializes_as_blocker[si, j])
            # exposure_trace_before is consumed ONLY by the diagnostic trace dicts below (all
            # `**exposure_trace_before` splats run under `if trace_decisions is not None`), so skip
            # building this per-candidate dict entirely on the normal (untraced) path.
            # the candidate's order, sized as below, when its SetupSkip reads it (native o10_*)
            candidate_shares = float("nan")
            candidate_val = 0.0
            frozen_shares = None if frozen_close_shares is None else frozen_close_shares.get((si, j))
            # A queued ThisClose order already passed the admission checks.
            check_admission = frozen_shares is None
            if check_admission and candidate_order_needed is not None and bool(candidate_order_needed[si]):
                cand_px = float(prices[j])
                if np.isfinite(cand_px) and cand_px > 0.0:
                    cand_sh = float(sizing_fn(si, j, cand_px, _lv + float(reserved_long_val))
                                    if sizing_uses_running_exposure else sizing_fn(si, j, cand_px))
                    if cand_sh > 0.0:
                        cand_cpx = cand_px
                        if constraint_price_fn is not None:
                            cand_cpx = float(constraint_price_fn(si, j, cand_px))
                            if not np.isfinite(cand_cpx) or cand_cpx <= 0.0:
                                cand_cpx = cand_px
                        candidate_shares = cand_sh
                        candidate_val = float(side) * float(cand_sh * cand_cpx * symbol_point_value(point_value, j))
                        sched_order_px[si, j] = cand_cpx
            if _setup_skip_order_only_netexp:
                setup_skip_long_val_for_net = float(own_order_val[si])
                setup_skip_short_val_for_net = 0.0
            else:
                setup_skip_long_val_for_net = float(_lv)
                setup_skip_short_val_for_net = float(_sv)
            if trace_decisions is not None:
                eq_safe = float(eq_mtm) if np.isfinite(eq_mtm) and float(eq_mtm) != 0.0 else 1.0
                exposure_trace_before = {
                    "setup_skip_net_exp_before": float(
                        (setup_skip_long_val_for_net + setup_skip_short_val_for_net) / eq_safe
                    ),
                    "setup_skip_long_exp_before": float(_lv / eq_safe),
                    "setup_skip_short_exp_before": float(_sv / eq_safe),
                    "setup_skip_gross_exp_before": float((_lv - _sv) / eq_safe),
                    "candidate_materializes_as_blocker": bool(candidate_materializes),
                }
            else:
                exposure_trace_before = None
            reason_code = int(codes.REJ_NONE)
            scheduled_flag = False
            setup_skip_precomputed = check_admission and bool(setup_skip_packed[si, bar, j])
            setup_skip_runtime_value: bool | None = None
            setup_skip_cap_long_triggered = False
            setup_skip_cap_short_triggered = False
            setup_skip_live = bool(setup_skip_precomputed)
            if check_admission and setup_skip_runtime_fn is not None:
                # None: the strategy has no runtime SetupSkip, keep the static matrix value
                # the candidate's order goes to callers that asked for it (candidate_order_needed)
                _runtime_skip = setup_skip_runtime_fn(
                    int(si),
                    int(j),
                    float(_lv),
                    float(_sv),
                    scheduled_count,
                    sched_mask,
                    sched_shares,
                    *(() if candidate_order_needed is None
                      else (candidate_shares, candidate_val, float(own_order_val[si]), sched_order_px)),
                )
                if _runtime_skip is not None:
                    setup_skip_runtime_value = bool(_runtime_skip)
                    setup_skip_live = bool(setup_skip_runtime_value)
            net_before = float(setup_skip_long_val_for_net + setup_skip_short_val_for_net + candidate_val)
            if check_admission and not setup_skip_live and setup_skip_max_long_net_caps is not None:
                max_long_net = float(
                    setup_skip_max_long_net_caps[si, j if setup_skip_max_long_net_caps.shape[1] > 1 else 0]
                )
                if np.isfinite(max_long_net) and net_before > max_long_net * float(eq_mtm):
                    setup_skip_live = True
                    setup_skip_cap_long_triggered = True
            if check_admission and not setup_skip_live and setup_skip_max_short_net_caps is not None:
                max_short_net = float(
                    setup_skip_max_short_net_caps[si, j if setup_skip_max_short_net_caps.shape[1] > 1 else 0]
                )
                if np.isfinite(max_short_net) and net_before < -max_short_net * float(eq_mtm):
                    setup_skip_live = True
                    setup_skip_cap_short_triggered = True
            if setup_skip_cap_long_triggered:
                setup_skip_source = "cap_long"
            elif setup_skip_cap_short_triggered:
                setup_skip_source = "cap_short"
            elif setup_skip_runtime_value is not None:
                setup_skip_source = "runtime"
            elif setup_skip_precomputed:
                setup_skip_source = "precomputed"
            else:
                setup_skip_source = "none"
            if setup_skip_live:
                reason_code = int(codes.REJ_SETUP_SKIP)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'setup_skip', 'strategy', si)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "setup_skip_precomputed": bool(setup_skip_precomputed),
                            "setup_skip_runtime_value": (
                                None if setup_skip_runtime_value is None else bool(setup_skip_runtime_value)
                            ),
                            "setup_skip_cap_long_triggered": bool(setup_skip_cap_long_triggered),
                            "setup_skip_cap_short_triggered": bool(setup_skip_cap_short_triggered),
                            "setup_skip_final": bool(setup_skip_live),
                            "setup_skip_source": str(setup_skip_source),
                            "allocator_reject_detail": "setup_skip",
                            **exposure_trace_before,
                        }
                    )
                continue
            if entries_this_turn >= mpt:
                reason_code = int(codes.REJ_CAPACITY)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'max_per_turn', 'strategy', si)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "allocator_reject_detail": "max_per_turn",
                            **exposure_trace_before,
                        }
                    )
                break
            # Count constraints
            if (state_active[si, j] and not _exit_release[si, j]) or pending_occupant[si, j]:
                reason_code = int(codes.REJ_SETUP_SKIP)
                sched_reason[si, j] = reason_code
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "allocator_reject_detail": "active_or_pending",
                            **exposure_trace_before,
                        }
                    )
                continue
            if check_admission and block_same_bar_reentry and state_exited_this_bar[si, j]:
                reason_code = int(codes.REJ_SAME_BAR_REENTRY)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'same_bar_reentry', 'strategy', si)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            **exposure_trace_before,
                        }
                    )
                continue
            if entry_require_flat_prev_close and state_was_active_prev_close[si, j]:
                reason_code = int(codes.REJ_HELD_PREV_CLOSE)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'flat_prev_close', 'strategy', si)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            **exposure_trace_before,
                        }
                    )
                continue
            if (
                not allow_opposite_same_sym
                and not (tracker_flags is not None and tracker_flags[si])
            ):
                _opp = False
                for k in range(S):
                    if k == si:
                        continue
                    # E.4: skip tracker strategies when checking cross-strategy constraints
                    if tracker_flags is not None and tracker_flags[k]:
                        continue
                    # CR11: a carried opposite-side working order on the same symbol is part of the
                    # realized order book and occupies the symbol just like an active position or a
                    # same-bar scheduled entry. Count it under the same gate as same-side pending
                    # occupancy (count_pending_in_capacity == creation_time mode) for consistency.
                    occupied_opposite = (
                        (state_active[k, j] and not _exit_release[k, j])
                        or sched_mask[k, j]
                        or (count_pending_in_capacity and bool(pending_occupant[k, j]))
                    )
                    held_side = int(held_sides[k, j]) if held_sides is not None and held_sides[k, j] != 0 \
                        else int(sides[k])  # a target slot's own side
                    if occupied_opposite and held_side != side:
                        _opp = True
                        break
                if _opp:
                    reason_code = int(codes.REJ_OPPOSITE_HELD)
                    sched_reason[si, j] = reason_code
                    if refused_entry_sink is not None:
                        refused_entry_sink(si, j, reason_code, 'opposite_held', 'account', -1)
                    if trace_decisions is not None:
                        trace_decisions.append(
                            {
                                "decision_index": int(decision_index),
                                "strategy_turn_index": int(strategy_turn_index),
                                "strategy_index": int(si),
                                "symbol_index": int(j),
                                "candidate_rank_strategy": int(candidate_rank),
                                "score": float(sc),
                                "scheduled": False,
                                "reason_code": int(reason_code),
                                "sort_ascending": False,
                                "active_count_before": int(active_count_before),
                                "scheduled_count_before": int(scheduled_before),
                                "remaining_slots_before": int(remaining_slots_before),
                                "entries_this_turn_before": int(entries_this_turn_before),
                                "turn_slots_remaining_before": int(turn_slots_remaining_before),
                                "new_entries_total_before": int(new_entries_total_before),
                                "max_positions": int(max_positions[si]),
                                "max_per_turn": int(mpt),
                                "symbol_taken_before": bool(symbol_taken_before),
                                "scheduled_count_after": int(scheduled_before),
                                "remaining_slots_after": int(remaining_slots_before),
                                "entries_this_turn_after": int(entries_this_turn_before),
                                "new_entries_total_after": int(new_entries_total_before),
                                "symbol_taken_after": bool(symbol_taken_before),
                                **exposure_trace_before,
                            }
                        )
                    continue
            if not candidate_materializes:
                sched_reason[si, j] = int(codes.REJ_NONE)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(codes.REJ_NONE),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "allocator_reject_detail": "not_materialized",
                            **exposure_trace_before,
                        }
                    )
                continue
            setup_slot_counted = False
            if int(setup_slots_used[si]) >= int(max_setups[si]):
                reason_code = int(codes.REJ_CAPACITY)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'max_setups', 'strategy', si)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "max_setups": int(max_setups[si]),
                            "setup_slots_used_before": int(setup_slots_used[si]),
                            "allocator_reject_detail": "max_setups",
                            **exposure_trace_before,
                        }
                    )
                continue
            setup_slots_used[si] += 1
            setup_slot_counted = True
            if (
                symbol_taken[j]
                and not allow_multi_strategy_same_symbol
                and not (tracker_flags is not None and tracker_flags[si])
            ):
                reason_code = int(codes.REJ_MAX_SAME_SYMBOL)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'max_same_symbol', 'account', -1)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            **exposure_trace_before,
                        }
                    )
                continue
            # StatsGroup MaxSameSymbol. RealTest reports a strategy's exhausted
            # MaxPositions before a competing same-symbol group cap.
            _priority_active_count = capacity_base + int(scheduled_count[si])
            if G_sg > 0 and _priority_active_count < int(max_positions[si]):
                _sg_blocked = False
                for g in range(G_sg):
                    if (
                        stats_group_members[g, si]
                        and int(stats_group_max_same_symbol[g]) > 0
                        and sg_sym_counts[g, j] >= int(stats_group_max_same_symbol[g])
                    ):
                        _sg_blocked = True
                        break
                if _sg_blocked:
                    reason_code = int(codes.REJ_MAX_SAME_SYMBOL)
                    sched_reason[si, j] = reason_code
                    if refused_entry_sink is not None:
                        refused_entry_sink(si, j, reason_code, 'max_same_symbol', 'stats_group', g)
                    if trace_decisions is not None:
                        trace_decisions.append(
                            {
                                "decision_index": int(decision_index),
                                "strategy_turn_index": int(strategy_turn_index),
                                "strategy_index": int(si),
                                "symbol_index": int(j),
                                "candidate_rank_strategy": int(candidate_rank),
                                "score": float(sc),
                                "scheduled": False,
                                "reason_code": int(reason_code),
                                "sort_ascending": False,
                                "active_count_before": int(active_count_before),
                                "scheduled_count_before": int(scheduled_before),
                                "remaining_slots_before": int(remaining_slots_before),
                                "entries_this_turn_before": int(entries_this_turn_before),
                                "turn_slots_remaining_before": int(turn_slots_remaining_before),
                                "new_entries_total_before": int(new_entries_total_before),
                                "max_positions": int(max_positions[si]),
                                "max_per_turn": int(mpt),
                                "symbol_taken_before": bool(symbol_taken_before),
                                "scheduled_count_after": int(scheduled_before),
                                "remaining_slots_after": int(remaining_slots_before),
                                "entries_this_turn_after": int(entries_this_turn_before),
                                "new_entries_total_after": int(new_entries_total_before),
                                "symbol_taken_after": bool(symbol_taken_before),
                                **exposure_trace_before,
                            }
                        )
                    continue
            # MaxPositions
            active_cnt = capacity_base + int(scheduled_count[si])
            if active_cnt >= int(max_positions[si]):
                reason_code = int(codes.REJ_CAPACITY)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'max_positions', 'strategy', si)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "allocator_reject_detail": "max_positions",
                            **exposure_trace_before,
                        }
                    )
                continue
            # B.2 MaxSameCat
            if max_same_cat > 0 and _cc is not None and cat_ids is not None:
                _cc_view = _cc_real if account_participant else _cc
                if _cc_view[int(cat_ids[j])] >= max_same_cat:
                    reason_code = int(codes.REJ_CAPACITY)
                    sched_reason[si, j] = reason_code
                    if refused_entry_sink is not None:
                        refused_entry_sink(si, j, reason_code, 'max_same_cat', 'account', -1)
                    if trace_decisions is not None:
                        trace_decisions.append(
                            {
                                "decision_index": int(decision_index),
                                "strategy_turn_index": int(strategy_turn_index),
                                "strategy_index": int(si),
                                "symbol_index": int(j),
                                "candidate_rank_strategy": int(candidate_rank),
                                "score": float(sc),
                                "scheduled": False,
                                "reason_code": int(reason_code),
                                "sort_ascending": False,
                                "active_count_before": int(active_count_before),
                                "scheduled_count_before": int(scheduled_before),
                                "remaining_slots_before": int(remaining_slots_before),
                                "entries_this_turn_before": int(entries_this_turn_before),
                                "turn_slots_remaining_before": int(turn_slots_remaining_before),
                                "new_entries_total_before": int(new_entries_total_before),
                                "max_positions": int(max_positions[si]),
                                "max_per_turn": int(mpt),
                                "symbol_taken_before": bool(symbol_taken_before),
                                "scheduled_count_after": int(scheduled_before),
                                "remaining_slots_after": int(remaining_slots_before),
                                "entries_this_turn_after": int(entries_this_turn_before),
                                "new_entries_total_after": int(new_entries_total_before),
                                "symbol_taken_after": bool(symbol_taken_before),
                                "max_same_cat": int(max_same_cat),
                                "allocator_reject_detail": "max_same_cat",
                                **exposure_trace_before,
                            }
                        )
                    continue
            if (
                _category_values is not None
                and _category_values.size > 0  # empty when no category cap is in effect
                and _category_caps is not None
                and _entry_category is not None
            ):
                candidate_category = int(_category_values[si, bar, j])
                category_blocked = False
                category_owner_type, category_owner_index = "strategy", si
                if candidate_category != 0:
                    strategy_category_cap = int(_category_caps[si])
                    if strategy_category_cap >= 0:
                        category_count = 0
                        for category_j in range(N):
                            if (
                                # CAT-7: a position released for its next-open exit is not an
                                # occupant, as for MaxPositions and MaxSameSymbol
                                (
                                    (state_active[si, category_j] and not _exit_release[si, category_j])
                                    or category_occupant[si, category_j]
                                )
                                and int(_entry_category[si, category_j]) == candidate_category
                            ):
                                category_count += 1
                            if (
                                sched_mask[si, category_j]
                                and int(_category_values[si, bar, category_j]) == candidate_category
                            ):
                                category_count += 1
                        category_blocked = category_count >= strategy_category_cap
                    if not category_blocked and _group_category_caps is not None:
                        for category_group in range(G_sg):
                            group_category_cap = int(_group_category_caps[category_group])
                            if (
                                group_category_cap < 0
                                or not stats_group_members[category_group, si]
                            ):
                                continue
                            category_count = 0
                            for category_member in range(S):
                                if not stats_group_members[category_group, category_member]:
                                    continue
                                for category_j in range(N):
                                    if (
                                        (
                                            (
                                                state_active[category_member, category_j]
                                                and not _exit_release[category_member, category_j]
                                            )
                                            or category_occupant[category_member, category_j]
                                        )
                                        and int(_entry_category[category_member, category_j]) == candidate_category
                                    ):
                                        category_count += 1
                                    if (
                                        sched_mask[category_member, category_j]
                                        and int(_category_values[category_member, bar, category_j]) == candidate_category
                                    ):
                                        category_count += 1
                            if category_count >= group_category_cap:
                                category_blocked = True
                                category_owner_type, category_owner_index = "stats_group", category_group
                                break
                if category_blocked:
                    if setup_slot_counted:
                        setup_slots_used[si] -= 1
                    reason_code = int(codes.REJ_MAX_SAME_CATEGORY)
                    sched_reason[si, j] = reason_code
                    if refused_entry_sink is not None:
                        refused_entry_sink(si, j, reason_code, 'max_same_category', category_owner_type, category_owner_index)
                    if trace_decisions is not None:
                        trace_decisions.append(
                            {
                                "decision_index": int(decision_index),
                                "strategy_turn_index": int(strategy_turn_index),
                                "strategy_index": int(si),
                                "symbol_index": int(j),
                                "candidate_rank_strategy": int(candidate_rank),
                                "score": float(sc),
                                "scheduled": False,
                                "reason_code": int(reason_code),
                                "sort_ascending": False,
                                "active_count_before": int(active_count_before),
                                "scheduled_count_before": int(scheduled_before),
                                "remaining_slots_before": int(remaining_slots_before),
                                "entries_this_turn_before": int(entries_this_turn_before),
                                "turn_slots_remaining_before": int(turn_slots_remaining_before),
                                "new_entries_total_before": int(new_entries_total_before),
                                "max_positions": int(max_positions[si]),
                                "max_per_turn": int(mpt),
                                "symbol_taken_before": bool(symbol_taken_before),
                                "scheduled_count_after": int(scheduled_before),
                                "remaining_slots_after": int(remaining_slots_before),
                                "entries_this_turn_after": int(entries_this_turn_before),
                                "new_entries_total_after": int(new_entries_total_before),
                                "symbol_taken_after": bool(symbol_taken_before),
                                "category": int(candidate_category),
                                "allocator_reject_detail": "max_same_category",
                                **exposure_trace_before,
                            }
                        )
                    continue
            # B.4 MaxNewEntries
            if new_entries_total >= max_new_entries and not (tracker_flags is not None and tracker_flags[si]):
                reason_code = int(codes.REJ_CAPACITY)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'max_new_entries', 'account', -1)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "max_new_entries": int(max_new_entries),
                            "allocator_reject_detail": "max_new_entries",
                            **exposure_trace_before,
                        }
                    )
                break
            # Compute shares via sizing function
            px = float(prices[j])
            if not np.isfinite(px) or px <= 0.0:
                if setup_slot_counted:
                    setup_slots_used[si] -= 1
                reason_code = int(codes.REJ_SETUP_SKIP)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'invalid_price', 'strategy', si)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "allocator_reject_detail": "invalid_price",
                            **exposure_trace_before,
                        }
                    )
                continue
            # D15: the buying power is one budget: the running long value plus the long reservations
            sh = frozen_shares
            if sh is None:
                sh = float(sizing_fn(si, j, px, _lv + float(reserved_long_val)) if sizing_uses_running_exposure
                           else sizing_fn(si, j, px))
            if sh <= 0.0:
                if setup_slot_counted:
                    setup_slots_used[si] -= 1
                reason_code = int(codes.REJ_SETUP_SKIP)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'zero_sizing', 'strategy', si)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "allocator_reject_detail": "zero_sizing",
                            **exposure_trace_before,
                        }
                    )
                continue
            constraint_px = float(px)
            if constraint_price_fn is not None:
                constraint_px = float(constraint_price_fn(si, j, px))
                if not np.isfinite(constraint_px) or constraint_px <= 0.0:
                    constraint_px = float(px)
            pos_val = float(sh * constraint_px * symbol_point_value(point_value, j))  # R1.1: contract notional
            beta_net_delta = 0.0
            beta_gross_delta = 0.0
            beta_reject_detail: str | None = None
            if account_participant and risk_beta_by_symbol is not None:
                risk_beta = float(risk_beta_by_symbol[j])
                if not np.isfinite(risk_beta):
                    beta_reject_detail = "missing_beta"
                else:
                    from photontest.engine.beta_policy import beta_capacity_scale

                    full_net_delta = float(side) * pos_val / float(eq_mtm) * risk_beta
                    full_gross_delta = abs(full_net_delta)
                    beta_scale = beta_capacity_scale(
                        current_net=running_net_beta,
                        current_gross=running_gross_beta,
                        net_delta=full_net_delta,
                        gross_delta=full_gross_delta,
                        unknown_notional=unknown_beta_notional,
                        min_net=min_net_beta_exposure,
                        max_net=max_net_beta_exposure,
                        max_gross=max_gross_beta_exposure,
                    )
                    if beta_scale < 1.0 - 1e-12:
                        if frozen_shares is None and reduce_flags is not None and reduce_flags[si]:
                            reduced_shares = float(sh * beta_scale)
                            step_si = float(qty_round_steps[si])
                            if step_si > 0.0:
                                reduced_shares = float(
                                    round_to_step(reduced_shares, step_si)
                                )
                            if reduced_shares >= qty_min and reduced_shares > 0.0:
                                sh = reduced_shares
                                pos_val = float(sh * constraint_px * symbol_point_value(point_value, j))
                                full_net_delta = (
                                    float(side) * pos_val / float(eq_mtm) * risk_beta
                                )
                                full_gross_delta = abs(full_net_delta)
                            else:
                                beta_reject_detail = "beta_capacity"
                        else:
                            beta_reject_detail = "beta_capacity"
                    beta_net_delta = full_net_delta
                    beta_gross_delta = full_gross_delta
            # Check continuous constraints
            blocked_continuous = beta_reject_detail is not None
            # Refusal-table label only; the decision trace keeps "capacity" for these caps, as before.
            exposure_reject_detail = None
            continuous_owner_type, continuous_owner_index = "account", -1
            if account_participant:
                _lvc = _lv + float(reserved_long_val)
                _svc = _sv + float(reserved_short_val)
                if side > 0:
                    if cap_breached_above(_lvc + pos_val, cap_long_si * eq_mtm):
                        blocked_continuous = True
                        exposure_reject_detail = "max_long_exposure"
                        continuous_owner_type, continuous_owner_index = ("strategy", si) if cap_long_si != float(max_long_exposure) else ("account", -1)
                    # One-sided net band (owner decision 2026-11-15): a long is checked
                    # against MaxNetExp only, never blocked by MinNetExp.
                    net_after = _lvc + pos_val + _svc
                    if cap_breached_above(net_after, max_net_si * eq_mtm):
                        blocked_continuous = True
                        exposure_reject_detail = "max_net_exposure"
                        continuous_owner_type, continuous_owner_index = ("strategy", si) if max_net_si != float(max_net_exposure) else ("account", -1)
                    if cap_breached_above(_lvc + pos_val - _svc, cap_gross_si * eq_mtm):
                        blocked_continuous = True
                        exposure_reject_detail = "max_gross_exposure"
                        continuous_owner_type, continuous_owner_index = ("strategy", si) if cap_gross_si != float(max_gross_exposure) else ("account", -1)
                    if cap_breached_above(_lvc + pos_val, max_long_invested):
                        blocked_continuous = True
                        exposure_reject_detail = "max_long_invested"
                        continuous_owner_type, continuous_owner_index = ("account", -1)
                    if cap_breached_above(_lvc + pos_val - _svc, max_invested):
                        blocked_continuous = True
                        exposure_reject_detail = "max_invested"
                        continuous_owner_type, continuous_owner_index = ("account", -1)
                else:
                    if cap_breached_above(abs(_svc) + pos_val, abs(cap_short_si) * eq_mtm):
                        blocked_continuous = True
                        exposure_reject_detail = "max_short_exposure"
                        continuous_owner_type, continuous_owner_index = ("strategy", si) if cap_short_si != float(max_short_exposure) else ("account", -1)
                    # A short is checked against MinNetExp only, never blocked by MaxNetExp.
                    net_after = _lvc + _svc - pos_val
                    if cap_breached_below(net_after, min_net_si * eq_mtm):
                        blocked_continuous = True
                        exposure_reject_detail = "min_net_exposure"
                        continuous_owner_type, continuous_owner_index = ("strategy", si) if min_net_si != float(min_net_exposure) else ("account", -1)
                    if cap_breached_above(_lvc - _svc + pos_val, cap_gross_si * eq_mtm):
                        blocked_continuous = True
                        exposure_reject_detail = "max_gross_exposure"
                        continuous_owner_type, continuous_owner_index = ("strategy", si) if cap_gross_si != float(max_gross_exposure) else ("account", -1)
                    if cap_breached_above(abs(_svc) + pos_val, max_short_invested):
                        blocked_continuous = True
                        exposure_reject_detail = "max_short_invested"
                        continuous_owner_type, continuous_owner_index = ("account", -1)
                    if cap_breached_above(_lvc - _svc + pos_val, max_invested):
                        blocked_continuous = True
                        exposure_reject_detail = "max_invested"
                        continuous_owner_type, continuous_owner_index = ("account", -1)
            continuous_reject_detail = beta_reject_detail or "capacity"
            if beta_reject_detail is not None:
                continuous_owner_type, continuous_owner_index = "account", -1
            # B.1 group caps
            if G_cap > 0:
                for gi in range(G_cap):
                    if not _cap_mem[gi, si]:
                        continue
                    cap_pos = float(_cap_values[gi, RT_GROUP_CAP_INDEX["max_positions"]])
                    if np.isfinite(cap_pos) and _cap_pos[gi] + 1.0 > cap_pos:
                        blocked_continuous = True
                        # Count caps are not reducible. RealTest reports the aggregate
                        # MaxPositions rejection with the same diagnostic as the
                        # per-strategy MaxPositions gate.
                        continuous_reject_detail = "max_positions"
                        continuous_owner_type, continuous_owner_index = "stats_group", gi
                        break
                    cap_new = float(_cap_values[gi, RT_GROUP_CAP_INDEX["max_new_positions"]])
                    if np.isfinite(cap_new) and _cap_new[gi] + 1.0 > cap_new:
                        blocked_continuous = True
                        continuous_reject_detail = "max_new_positions"
                        continuous_owner_type, continuous_owner_index = "stats_group", gi
                        break
            # CASH-8: percent group caps divide by the entering strategy's allocation
            sg_eq = (
                float(stats_group_cap_bases[si])
                if stats_group_cap_bases is not None
                else float(eq_mtm)
            )
            if not blocked_continuous and G_cap > 0:
                for gi in range(G_cap):
                    if not _cap_mem[gi, si]:
                        continue
                    gl_gi = float(_cap_lv[gi])
                    gs_gi = float(_cap_sv[gi])
                    if side > 0:
                        long_after = gl_gi + pos_val
                        net_after = gl_gi + gs_gi + pos_val
                        gross_after = gl_gi - gs_gi + pos_val
                        checks = (
                            ("max_long_invested", long_after),
                            ("max_invested", gross_after),
                            ("max_long_exposure", long_after / sg_eq),
                            ("max_net_exposure", net_after / sg_eq),
                            ("max_gross_exposure", gross_after / sg_eq),
                        )
                    else:
                        short_after = abs(gs_gi) + pos_val
                        net_after = gl_gi + gs_gi - pos_val
                        gross_after = gl_gi - gs_gi + pos_val
                        checks = (
                            ("max_short_invested", short_after),
                            ("max_invested", gross_after),
                            ("max_short_exposure", short_after / sg_eq),
                            ("min_net_exposure", net_after / sg_eq),
                            ("max_gross_exposure", gross_after / sg_eq),
                        )
                    for cap_name, after_value in checks:
                        cap_value = float(_cap_values[gi, RT_GROUP_CAP_INDEX[cap_name]])
                        breached = (
                            cap_breached_below(after_value, cap_value)
                            if cap_name == "min_net_exposure"
                            else cap_breached_above(after_value, cap_value)
                        )
                        if np.isfinite(cap_value) and breached:
                            blocked_continuous = True
                            continuous_reject_detail = (
                                "max_invested" if cap_name == "max_short_invested" else cap_name
                            )
                            continuous_owner_type, continuous_owner_index = "stats_group", gi
                            break
                    if blocked_continuous:
                        break
            if not blocked_continuous and _gl is not None and _gs is not None and group_caps is not None and group_members is not None:
                for gi in range(group_caps.shape[0]):
                    if not group_members[gi, si]:
                        continue
                    gl_gi = float(_gl[gi])
                    gs_gi = float(_gs[gi])
                    if side > 0:
                        if cap_breached_above(gl_gi + pos_val, float(group_caps[gi, 0])):
                            blocked_continuous = True
                            break
                        if cap_breached_above(gl_gi + pos_val + gs_gi, float(group_caps[gi, 2])):
                            blocked_continuous = True
                            break
                        if cap_breached_above(gl_gi + pos_val - gs_gi, float(group_caps[gi, 3])):
                            blocked_continuous = True
                            break
                    else:
                        if cap_breached_above(abs(gs_gi) + pos_val, float(group_caps[gi, 1])):
                            blocked_continuous = True
                            break
                        if cap_breached_below(gl_gi + gs_gi - pos_val, -float(group_caps[gi, 2])):
                            blocked_continuous = True
                            break
                        if cap_breached_above(gl_gi - gs_gi + pos_val, float(group_caps[gi, 3])):
                            blocked_continuous = True
                            break
            margin_unit = float(entry_futures_margin_fn(si, j)) if entry_futures_margin_fn is not None else 0.0
            if margin_unit != margin_unit:
                # FuturesMargin n/a at the decision drops the setup (native, no Skip row)
                if setup_slot_counted:
                    setup_slots_used[si] -= 1
                reason_code = int(codes.REJ_SETUP_SKIP)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, 'futures_margin_unavailable', 'strategy', si)
                continue
            margin_floor_blocked = False
            bounded_headroom = np.inf
            bounded_reject_field = -1
            bounded_owner_index = -1
            bounded_category_index = -1
            entry_commission = 0.0
            if _bounded_caps is not None:
                if _bounded_cash is not None and entry_commission_fn is not None:
                    entry_commission = float(entry_commission_fn(si, j, sh, constraint_px))
                if _bounded_category is not None:
                    category = (0 if _category_values is None or _category_values.size == 0 else
                                int(_category_values[si, bar if _category_values.shape[1] > 1 else 0, j]))
                    bounded_category_index = int(np.searchsorted(_bounded_category_ids, category))
                    if bounded_category_index >= _bounded_category_ids.size or _bounded_category_ids[bounded_category_index] != category:
                        raise ValueError(f"allocate_entries_realtest: category {category} missing from stats_group_cap_category_ids")
                for gi in range(G_cap):
                    if not _cap_mem[gi, si]:
                        continue
                    group_headroom, group_field = bounded_group_cap_headroom(
                        side, sg_eq, _cap_lv[gi], _cap_sv[gi],
                        0.0 if _bounded_new is None else _bounded_new[gi], _bounded_caps[gi], pos_val,
                        np.inf if _bounded_cash is None else _bounded_cash[gi],
                        0.0 if _bounded_symbol is None else _bounded_symbol[gi, j],
                        0.0 if _bounded_category is None else _bounded_category[gi, bounded_category_index],
                        entry_commission, cash_requirement=sh * margin_unit if margin_unit != 0.0 else np.nan,
                    )
                    if margin_unit != 0.0 and np.isfinite(_bounded_caps[gi, 4]) and sh * margin_unit + entry_commission > _bounded_cash[gi] - _bounded_caps[gi, 4]:
                        margin_floor_blocked = True
                        blocked_continuous = True
                        continuous_reject_detail = "min_free_cash"
                        continuous_owner_type, continuous_owner_index = "stats_group", gi
                    if group_headroom < bounded_headroom:
                        bounded_headroom = group_headroom
                        bounded_reject_field = group_field
                        bounded_owner_index = gi
                if not blocked_continuous and pos_val > bounded_headroom:
                    blocked_continuous = True
                    continuous_reject_detail = RT_BOUNDED_GROUP_CAP_FIELDS[bounded_reject_field]
                    continuous_owner_type, continuous_owner_index = "stats_group", bounded_owner_index
            reduced_entry = False
            reduce_cut = False
            if account_participant and running_symbol_quantity is not None and not blocked_continuous:
                projected_symbol_value = abs(
                    (float(running_symbol_quantity[j]) + float(side) * float(sh))
                    * constraint_px * symbol_point_value(point_value, j)
                )
                if projected_symbol_value > max(0.0, float(eq_mtm)) * max_symbol_exposure + 1e-12:
                    blocked_continuous = True
                    continuous_reject_detail = "max_symbol_exposure"
            # C.6 Reduce: try to shrink position to fit
            if (
                blocked_continuous
                and frozen_shares is None
                and continuous_reject_detail
                not in {
                    "max_positions",
                    "max_new_positions",
                    "missing_beta",
                    "beta_capacity",
                }
                and reduce_flags is not None
                and reduce_flags[si]
            ):
                max_sh = _compute_reduce_shares(
                    si, side, constraint_px, sh, eq_mtm,
                    _lv + float(reserved_long_val), _sv + float(reserved_short_val),
                    cap_long_si, cap_short_si, min_net_si, max_net_si, cap_gross_si,
                    max_invested, max_long_invested, max_short_invested,
                    _gl, _gs, group_caps, group_members,
                    _cap_mem, _cap_values, _cap_lv, _cap_sv,
                    float(qty_round_steps[si]), qty_min, symbol_point_value(point_value, j),
                    account_participant=account_participant, group_eq=sg_eq,
                    max_symbol_exposure=(max_symbol_exposure if running_symbol_quantity is not None else np.inf),
                    symbol_quantity=(float(running_symbol_quantity[j]) if running_symbol_quantity is not None else 0.0),
                )
                if _bounded_caps is not None and side < 0 and bounded_reject_field == 1:
                    # Apply independent limits across every scope before the native lower check.
                    other_headroom = max_sh * constraint_px * symbol_point_value(point_value, j)
                    for gi in range(G_cap):
                        if not _cap_mem[gi, si]:
                            continue
                        group_headroom, _ = bounded_group_cap_headroom(
                            side, sg_eq, _cap_lv[gi], _cap_sv[gi],
                            0.0 if _bounded_new is None else _bounded_new[gi], _bounded_caps[gi], pos_val,
                            np.inf if _bounded_cash is None else _bounded_cash[gi],
                            0.0 if _bounded_symbol is None else _bounded_symbol[gi, j],
                            0.0 if _bounded_category is None else _bounded_category[gi, bounded_category_index],
                            entry_commission, False,
                        )
                        other_headroom = min(other_headroom, group_headroom)
                    max_sh = min(max_sh, other_headroom / (constraint_px * symbol_point_value(point_value, j)))
                    step = float(qty_round_steps[si])
                    if step > 0.0:
                        max_sh = float(round_to_step(max_sh, step))
                    if max_sh < qty_min:
                        max_sh = 0.0
                    bounded_headroom = np.inf
                    candidate_notional = max_sh * constraint_px * symbol_point_value(point_value, j)
                    for gi in range(G_cap):
                        if not _cap_mem[gi, si]:
                            continue
                        group_headroom, group_field = bounded_group_cap_headroom(
                            side, sg_eq, _cap_lv[gi], _cap_sv[gi],
                            0.0 if _bounded_new is None else _bounded_new[gi], _bounded_caps[gi], candidate_notional,
                            np.inf if _bounded_cash is None else _bounded_cash[gi],
                            0.0 if _bounded_symbol is None else _bounded_symbol[gi, j],
                            0.0 if _bounded_category is None else _bounded_category[gi, bounded_category_index],
                            entry_commission,
                        )
                        if group_headroom < bounded_headroom:
                            bounded_headroom = group_headroom
                            bounded_reject_field = group_field
                        bounded_owner_index = gi
                if margin_floor_blocked:
                    native_sh = bounded_headroom / (constraint_px * symbol_point_value(point_value, j))
                    step = float(qty_round_steps[si])
                    if step > 0.:
                        native_sh = float(round_to_step(native_sh, step))
                    if native_sh > sh + 1e-12:
                        raise ValueError("MinFreeCash Reduce requires native quantity enlargement; unsupported")
                if _bounded_caps is not None and np.isfinite(bounded_headroom):
                    max_sh = min(max_sh, bounded_headroom / (constraint_px * symbol_point_value(point_value, j)))
                    step = float(qty_round_steps[si])
                    if step > 0.0:
                        max_sh = float(round_to_step(max_sh, step))
                    if max_sh < qty_min:
                        max_sh = 0.0
                # Native m checks the dollar floor before declared QtyRound/lot
                # rounding in the existing post-allocation pass.
                if 0.0 < max_sh < sh:
                    if reduce_floor_fn is not None:
                        floor = reduce_floor_fn(si, j)
                    else:
                        floor = reduce_floors[si] if reduce_floors is not None else 0.0
                    if not np.isfinite(floor) or max_sh * constraint_px * symbol_point_value(point_value, j) < floor:
                        max_sh = 0.0
                if max_sh > 0.0:
                    reduced_entry = True
                    reduce_cut = max_sh < sh
                    sh = max_sh
                    pos_val = float(sh * constraint_px * symbol_point_value(point_value, j))  # R1.1: contract notional
                    blocked_continuous = False
                    if G_cap > 0:
                        for gi in range(G_cap):
                            if not _cap_mem[gi, si]:
                                continue
                            gl_gi = float(_cap_lv[gi])
                            gs_gi = float(_cap_sv[gi])
                            if side > 0:
                                checks = (
                                    ('max_long_invested', gl_gi + pos_val),
                                    ('max_invested', gl_gi - gs_gi + pos_val),
                                    ('max_long_exposure', (gl_gi + pos_val) / sg_eq),
                                    ('max_net_exposure', (gl_gi + gs_gi + pos_val) / sg_eq),
                                    ('max_gross_exposure', (gl_gi - gs_gi + pos_val) / sg_eq),
                                )
                            else:
                                checks = (
                                    ('max_short_invested', abs(gs_gi) + pos_val),
                                    ('max_invested', gl_gi - gs_gi + pos_val),
                                    ('max_short_exposure', (abs(gs_gi) + pos_val) / sg_eq),
                                    ('min_net_exposure', (gl_gi + gs_gi - pos_val) / sg_eq),
                                    ('max_gross_exposure', (gl_gi - gs_gi + pos_val) / sg_eq),
                                )
                            for cap_name, after_value in checks:
                                cap_value = float(_cap_values[gi, RT_GROUP_CAP_INDEX[cap_name]])
                                breached = (
                                    cap_breached_below(after_value, cap_value)
                                    if cap_name == "min_net_exposure"
                                    else cap_breached_above(after_value, cap_value)
                                )
                                if np.isfinite(cap_value) and breached:
                                    blocked_continuous = True
                                    continuous_reject_detail = (
                                        'max_invested' if cap_name == 'max_short_invested' else cap_name
                                    )
                                    continuous_owner_type, continuous_owner_index = "stats_group", gi
                                    break
                            if blocked_continuous:
                                break
            if reduced_entry and account_participant and not blocked_continuous:
                net_after = _lv + reserved_long_val + _sv + reserved_short_val + side * pos_val
                if side < 0 and cap_breached_below(net_after, min_net_si * eq_mtm):
                    blocked_continuous = True
                    continuous_reject_detail = "min_net_exposure"
                    continuous_owner_type, continuous_owner_index = (
                        ("strategy", si) if min_net_si != float(min_net_exposure) else ("account", -1))
                elif side > 0 and cap_breached_above(net_after, max_net_si * eq_mtm):
                    blocked_continuous = True
                    continuous_reject_detail = "max_net_exposure"
                    continuous_owner_type, continuous_owner_index = (
                        ("strategy", si) if max_net_si != float(max_net_exposure) else ("account", -1))

            if _bounded_caps is not None and reduced_entry:
                if _bounded_cash is not None and entry_commission_fn is not None:
                    entry_commission = float(entry_commission_fn(si, j, sh, constraint_px))
                for gi in range(G_cap):
                    if not _cap_mem[gi, si]:
                        continue
                    group_headroom, group_field = bounded_group_cap_headroom(
                        side, sg_eq, _cap_lv[gi], _cap_sv[gi],
                        0.0 if _bounded_new is None else _bounded_new[gi], _bounded_caps[gi], pos_val,
                        np.inf if _bounded_cash is None else _bounded_cash[gi],
                        0.0 if _bounded_symbol is None else _bounded_symbol[gi, j],
                        0.0 if _bounded_category is None else _bounded_category[gi, bounded_category_index],
                        entry_commission, cash_requirement=sh * margin_unit if margin_unit != 0.0 else np.nan,
                    )
                    if margin_unit != 0.0 and np.isfinite(_bounded_caps[gi, 4]) and sh * margin_unit + entry_commission > _bounded_cash[gi] - _bounded_caps[gi, 4]:
                        raise ValueError("MinFreeCash Reduce still breaches futures collateral floor; unsupported")
                    if pos_val > group_headroom:
                        blocked_continuous = True
                        continuous_reject_detail = RT_BOUNDED_GROUP_CAP_FIELDS[group_field]
                        continuous_owner_type, continuous_owner_index = "stats_group", gi
                        break
            if risk_beta_by_symbol is not None and not blocked_continuous:
                risk_beta = float(risk_beta_by_symbol[j])
                beta_net_delta = (
                    float(side) * pos_val / float(eq_mtm) * risk_beta
                )
                beta_gross_delta = abs(beta_net_delta)
            if account_participant and running_symbol_quantity is not None and not blocked_continuous:
                projected_symbol_value = abs(
                    (float(running_symbol_quantity[j]) + float(side) * float(sh))
                    * constraint_px * symbol_point_value(point_value, j)
                )
                if projected_symbol_value > max(0.0, float(eq_mtm)) * max_symbol_exposure + 1e-12:
                    blocked_continuous = True
                    continuous_reject_detail = "max_symbol_exposure"
            if blocked_continuous:
                if beta_reject_detail is not None and beta_constraint_counts_out is not None:
                    beta_constraint_counts_out["constrained_order_count"] = int(
                        beta_constraint_counts_out.get("constrained_order_count", 0)
                    ) + 1
                    if beta_reject_detail == "missing_beta":
                        beta_constraint_counts_out["missing_beta_block_count"] = int(
                            beta_constraint_counts_out.get("missing_beta_block_count", 0)
                        ) + 1
                reason_code = int(codes.REJ_CAPACITY)
                sched_reason[si, j] = reason_code
                if refused_entry_sink is not None:
                    refused_entry_sink(si, j, reason_code, str(exposure_reject_detail if continuous_reject_detail == "capacity" and exposure_reject_detail else continuous_reject_detail), continuous_owner_type, continuous_owner_index)
                if trace_decisions is not None:
                    trace_decisions.append(
                        {
                            "decision_index": int(decision_index),
                            "strategy_turn_index": int(strategy_turn_index),
                            "strategy_index": int(si),
                            "symbol_index": int(j),
                            "candidate_rank_strategy": int(candidate_rank),
                            "score": float(sc),
                            "scheduled": False,
                            "reason_code": int(reason_code),
                            "sort_ascending": False,
                            "active_count_before": int(active_count_before),
                            "scheduled_count_before": int(scheduled_before),
                            "remaining_slots_before": int(remaining_slots_before),
                            "entries_this_turn_before": int(entries_this_turn_before),
                            "turn_slots_remaining_before": int(turn_slots_remaining_before),
                            "new_entries_total_before": int(new_entries_total_before),
                            "max_positions": int(max_positions[si]),
                            "max_per_turn": int(mpt),
                            "symbol_taken_before": bool(symbol_taken_before),
                            "scheduled_count_after": int(scheduled_before),
                            "remaining_slots_after": int(remaining_slots_before),
                            "entries_this_turn_after": int(entries_this_turn_before),
                            "new_entries_total_after": int(new_entries_total_before),
                            "symbol_taken_after": bool(symbol_taken_before),
                            "allocator_reject_detail": str(continuous_reject_detail),
                            **exposure_trace_before,
                        }
                    )
                continue
            # Accept entry
            sched_mask[si, j] = True
            sched_shares[si, j] = float(sh)
            if reduce_cut and reduced_orders_out is not None:
                reduced_orders_out.add((si, j))
            sched_reason[si, j] = int(codes.REJ_NONE)
            scheduled_count[si] += 1
            own_order_val[si] += float(side) * pos_val
            sched_order_px[si, j] = constraint_px
            entries_this_turn += 1
            if not (tracker_flags is not None and tracker_flags[si]):
                new_entries_total += 1
            if (
                not allow_multi_strategy_same_symbol
                and not (tracker_flags is not None and tracker_flags[si])
            ):
                symbol_taken[j] = True
            # Update account exposure only for participating strategies.
            if account_participant:
                if running_symbol_quantity is not None:
                    running_symbol_quantity[j] += float(side) * float(sh)
                if side > 0:
                    _lv += pos_val
                else:
                    _sv -= pos_val
                running_net_beta += beta_net_delta
                running_gross_beta += beta_gross_delta
            if _gl is not None and _gs is not None and group_members is not None:
                for gi in range(group_members.shape[0]):
                    if group_members[gi, si]:
                        if side > 0:
                            _gl[gi] += pos_val
                        else:
                            _gs[gi] -= pos_val
            if _cc is not None and cat_ids is not None and max_same_cat > 0:
                _cc[int(cat_ids[j])] += 1
                if account_participant and _cc_real is not _cc:
                    _cc_real[int(cat_ids[j])] += 1
            if G_cap > 0:
                reserve_stats_group_cap(
                    stats_group_cap_members=_cap_mem,
                    stats_group_cap_position_counts=_cap_pos,
                    stats_group_cap_new_counts=_cap_new,
                    stats_group_cap_long_values=_cap_lv,
                    stats_group_cap_short_values=_cap_sv,
                    strategy_index=si,
                    side=side,
                    notional=pos_val,
                )
            # Native setup reservations credit selected commission for both sides.
            cash_reservation = sh * margin_unit - entry_commission if margin_unit != 0.0 else side * pos_val - entry_commission
            if _bounded_caps is not None:
                for gi in range(G_cap):
                    if not _cap_mem[gi, si]:
                        continue
                    if _bounded_new is not None:
                        _bounded_new[gi] += pos_val
                    if _bounded_cash is not None:
                        _bounded_cash[gi] -= cash_reservation
                    if _bounded_symbol is not None:
                        _bounded_symbol[gi, j] += pos_val
                    if _bounded_category is not None:
                        _bounded_category[gi, bounded_category_index] += pos_val
            if close_reservations_out is not None and this_close_strategies[si]:
                # Capture the booked amount before the driver's post-allocation QtyRound.
                close_reservations_out[si, j] = (sh, pos_val, cash_reservation)
            if G_sg > 0:
                for g in range(G_sg):
                    if stats_group_members[g, si]:
                        sg_sym_counts[g, j] += 1
            scheduled_flag = True
            if scheduled_order_out is not None:
                scheduled_order_out.append((int(si), int(j)))
            if trace_decisions is not None:
                trace_decisions.append(
                    {
                        "decision_index": int(decision_index),
                        "strategy_turn_index": int(strategy_turn_index),
                        "strategy_index": int(si),
                        "symbol_index": int(j),
                        "candidate_rank_strategy": int(candidate_rank),
                        "score": float(sc),
                        "scheduled": bool(scheduled_flag),
                        "reason_code": int(codes.REJ_NONE),
                        "sort_ascending": False,
                        "active_count_before": int(active_count_before),
                        "scheduled_count_before": int(scheduled_before),
                        "remaining_slots_before": int(remaining_slots_before),
                        "entries_this_turn_before": int(entries_this_turn_before),
                        "turn_slots_remaining_before": int(turn_slots_remaining_before),
                        "new_entries_total_before": int(new_entries_total_before),
                        "max_positions": int(max_positions[si]),
                        "max_per_turn": int(mpt),
                        "symbol_taken_before": bool(symbol_taken_before),
                        "scheduled_count_after": int(scheduled_count[si]),
                        "remaining_slots_after": int(max(0, int(max_positions[si]) - active_count_before - int(scheduled_count[si]))),
                        "entries_this_turn_after": int(entries_this_turn),
                        "new_entries_total_after": int(new_entries_total),
                        "symbol_taken_after": bool(symbol_taken[j]),
                        **exposure_trace_before,
                    }
                )
    return sched_mask, sched_shares, sched_reason


def _compute_reduce_shares(
    si: int, side: int, px: float, full_sh: float, eq_mtm: float,
    lv: float, sv: float,
    cap_long: float, cap_short: float, min_net: float, max_net: float, cap_gross: float,
    max_invested: float, max_long_invested: float, max_short_invested: float,
    gl: np.ndarray | None, gs: np.ndarray | None,
    group_caps: np.ndarray | None, group_members: np.ndarray | None,
    stats_group_cap_members: np.ndarray, stats_group_cap_values: np.ndarray,
    stats_group_cap_long_values: np.ndarray, stats_group_cap_short_values: np.ndarray,
    qty_round_step: float, qty_min: float, point_value: float = 1.0,
    account_participant: bool = True, group_eq: float | None = None,
    max_symbol_exposure: float = float("inf"), symbol_quantity: float = 0.0,
) -> float:
    """Compute maximum shares that fit all continuous constraints (Reduce).

    The net band is one-sided: a long reduces to MaxNetExp and is never resized by
    MinNetExp; a short is checked against MinNetExp afterwards in the caller (it does
    not reduce to it) and is never blocked by MaxNetExp. ``group_eq``: the StatsGroup percent caps' base,
    the entering strategy's allocation (CASH-8; default ``eq_mtm``)."""
    full_val = float(full_sh * px * point_value)
    sg_eq = float(eq_mtm) if group_eq is None else float(group_eq)
    limits = []
    if account_participant:
        if np.isfinite(max_symbol_exposure):
            # The account cap uses the signed, netted symbol book. An opposing
            # entry can cross through zero before reaching the other boundary.
            limits.append(max(0.0, max(0.0, eq_mtm) * max_symbol_exposure
                              - side * symbol_quantity * px * point_value))
        if side > 0:
            if cap_long * eq_mtm < np.inf:
                limits.append(max(0.0, cap_long * eq_mtm - lv))
            if max_net * eq_mtm < np.inf:
                limits.append(max(0.0, max_net * eq_mtm - lv - sv))
            if cap_gross * eq_mtm < np.inf:
                limits.append(max(0.0, cap_gross * eq_mtm - lv + sv))
            if max_long_invested < np.inf:
                limits.append(max(0.0, max_long_invested - lv))
            if max_invested < np.inf:
                limits.append(max(0.0, max_invested - lv + sv))
        else:
            if abs(cap_short) * eq_mtm < np.inf:
                limits.append(max(0.0, abs(cap_short) * eq_mtm - abs(sv)))
            if cap_gross * eq_mtm < np.inf:
                limits.append(max(0.0, cap_gross * eq_mtm - lv + sv))
            if max_short_invested < np.inf:
                limits.append(max(0.0, max_short_invested - abs(sv)))
            if max_invested < np.inf:
                limits.append(max(0.0, max_invested - lv + sv))
    # Group caps
    if gl is not None and gs is not None and group_caps is not None and group_members is not None:
        for gi in range(group_caps.shape[0]):
            if not group_members[gi, si]:
                continue
            gl_gi = float(gl[gi])
            gs_gi = float(gs[gi])
            if side > 0:
                if group_caps[gi, 0] < np.inf:
                    limits.append(max(0.0, float(group_caps[gi, 0]) - gl_gi))
                if group_caps[gi, 2] < np.inf:
                    # Long: net_after = (gl+gs) + x, want |net_after| <= cap
                    limits.append(max(0.0, float(group_caps[gi, 2]) - gl_gi - gs_gi))
                if group_caps[gi, 3] < np.inf:
                    limits.append(max(0.0, float(group_caps[gi, 3]) - gl_gi + gs_gi))
            else:
                if group_caps[gi, 1] < np.inf:
                    limits.append(max(0.0, float(group_caps[gi, 1]) - abs(gs_gi)))
                if group_caps[gi, 2] < np.inf:
                    # Short: net_after = (gl+gs) - x, want |net_after| <= cap â†’ x <= cap + (gl+gs)
                    limits.append(max(0.0, float(group_caps[gi, 2]) + gl_gi + gs_gi))
                if group_caps[gi, 3] < np.inf:
                    limits.append(max(0.0, float(group_caps[gi, 3]) - gl_gi + gs_gi))
    if stats_group_cap_members is not None and stats_group_cap_values is not None:
        for gi in range(int(stats_group_cap_members.shape[0])):
            if not bool(stats_group_cap_members[gi, si]):
                continue
            gl_gi = float(stats_group_cap_long_values[gi])
            gs_gi = float(stats_group_cap_short_values[gi])
            if side > 0:
                headrooms = (
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_invested"]]) - gl_gi + gs_gi,
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_long_invested"]]) - gl_gi,
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_net_exposure"]]) * sg_eq - gl_gi - gs_gi,
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_gross_exposure"]]) * sg_eq - gl_gi + gs_gi,
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_long_exposure"]]) * sg_eq - gl_gi,
                )
            else:
                headrooms = (
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_invested"]]) - gl_gi + gs_gi,
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_short_invested"]]) - abs(gs_gi),
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_gross_exposure"]]) * sg_eq - gl_gi + gs_gi,
                    float(stats_group_cap_values[gi, RT_GROUP_CAP_INDEX["max_short_exposure"]]) * sg_eq - abs(gs_gi),
                )
            for headroom in headrooms:
                if np.isfinite(headroom):
                    limits.append(max(0.0, headroom))
    if not limits:
        return full_sh
    max_notional = min(limits)
    # R1.1: limits are dollar headroom; one contract costs px*point_value, so convert the dollar
    # headroom into a contract count by dividing by the contract notional. point_value==1.0 is
    # byte-identical to the prior `max_notional / px`.
    _contract_px = float(px) * float(point_value)
    max_sh = max_notional / _contract_px if _contract_px > 0.0 else 0.0
    # Round down
    if qty_round_step > 0.0:
        max_sh = float(round_to_step(max_sh, qty_round_step))
    if max_sh < qty_min:
        return 0.0
    return min(max_sh, full_sh)


__all__ = [
    'reserve_stats_group_cap',
    'adjust_stats_group_cap',
    'release_stats_group_cap',
    "_init_group_counts",
    "try_schedule",
    "allocate_entries_sequential",
    "allocate_entries_turns",
    "allocate_entries_global",
    "allocate_entries_realtest",
    "ordered_materialized_attempt_ledger",
]
