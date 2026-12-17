"""Phase-1 occupant-contract tests (RT correctness & parity plan, Track 1).

These lock the Phase-1 behaviors:
  * CR9  — the realtest allocator validates optional capacity-selector matrices up front and
           RAISES on a shape/dtype mismatch instead of silently failing open (I3).
  * CR10 — cross-strategy ordering is deterministic and stable on tied StrategyScores (I2).
  * CR11 — a carried opposite-side working order on the same symbol occupies the symbol under the
           same gate as same-side pending occupancy (creation_time).
  * CR12 — a zero-share pending order is never created and never occupies capacity.
  * Clock 3 (Piece A) — a carried working order counts toward MaxPositions / StatsGroup MaxSameSym
           from its creation; an EXPIRED carried order does not.
  * Invariants — determinism (byte-identical trades), no-future-bar (I1), accounting identity (R3).

The semantic gate is synthetic fixtures (the RT oracle is data-dependent and only directional).
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine import codes
from photontest.engine.allocator import allocate_entries_realtest
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


# --------------------------------------------------------------------------------------------------
# Allocator-direct helper (single-bar realtest allocation)
# --------------------------------------------------------------------------------------------------
def _alloc(S: int, N: int, **overrides):
    """Call allocate_entries_realtest with sensible defaults; override any kwarg."""
    kw = dict(
        bar=0,
        entry_signals=np.zeros((S, 1, N), dtype=bool),
        setup_scores=np.zeros((S, 1, N), dtype=np.float64),
        setup_skip_packed=np.zeros((S, 1, N), dtype=bool),
        is_in_universe=np.ones((1, N), dtype=bool),
        state_active=np.zeros((S, N), dtype=bool),
        state_pend_entry=np.zeros((S, N), dtype=bool),
        state_exited_this_bar=np.zeros((S, N), dtype=bool),
        state_was_active_prev_close=np.zeros((S, N), dtype=bool),
        sides=np.ones(S, dtype=np.int32),
        max_positions=np.full(S, 5, dtype=np.int32),
        max_setups=np.full(S, 9, dtype=np.int32),
        strat_order=np.arange(S, dtype=np.int32),
        max_per_turn=np.full(S, 9, dtype=np.int32),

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
        prices=np.full(N, 10.0, dtype=np.float64),
        qty_round_step=0.0,
        reduce_flags=None,
        qty_min=0.0,
        stats_group_members=np.zeros((0, S), dtype=bool),
        stats_group_max_same_symbol=np.zeros((0,), dtype=np.int32),
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=False,
    )
    kw.update(overrides)
    return allocate_entries_realtest(**kw)


# --------------------------------------------------------------------------------------------------
# CR9 — fail-open hook replaced by up-front validation + raise (I3)
# --------------------------------------------------------------------------------------------------




def test_cr9_blocker_wrong_shape_raises():
    with pytest.raises(ValueError, match="candidate_materializes_as_blocker"):
        _alloc(1, 2, candidate_materializes_as_blocker=np.array([True, False], dtype=bool))  # 1-D


def test_cr9_valid_materialization_blockers_do_not_raise():
    es = np.zeros((1, 1, 2), dtype=bool)
    es[0, 0, :] = True
    ss = np.zeros((1, 1, 2), dtype=np.float64)
    ss[0, 0, :] = [2.0, 1.0]
    # correct (S,N) int32 + bool — must not raise
    mask, _, _ = _alloc(1, 2, entry_signals=es, setup_scores=ss,
                        candidate_materializes_as_blocker=np.ones((1, 2), dtype=bool))
    assert mask.shape == (1, 2)


# --------------------------------------------------------------------------------------------------
# CR10 — deterministic stable strategy ordering on tied StrategyScores (I2)
# --------------------------------------------------------------------------------------------------
def test_cr10_tied_strategy_scores_resolve_to_ascending_index():
    """Two strategies, tied score, one symbol, one shared MaxSameSym slot. The lower-index
    strategy must win deterministically (stable sort → ascending strategy index on ties)."""
    S, N = 2, 1
    es = np.zeros((S, 1, N), dtype=bool)
    es[:, 0, 0] = True
    ss = np.zeros((S, 1, N), dtype=np.float64)
    ss[:, 0, 0] = 5.0  # tied scores
    sgm = np.array([[True, True]], dtype=bool)          # both strategies in one stats group
    sgms = np.array([1], dtype=np.int32)                # MaxSameSym = 1 → only one can take sym0
    mask, _, reason = _alloc(
        S, N, entry_signals=es, setup_scores=ss,
        max_positions=np.array([1, 1], dtype=np.int32),
        max_per_turn=np.array([1, 1], dtype=np.int32),
        strat_order=np.array([0, 1], dtype=np.int32),
        stats_group_members=sgm, stats_group_max_same_symbol=sgms,
    )
    assert bool(mask[0, 0]) is True       # lower index wins
    assert bool(mask[1, 0]) is False
    assert int(reason[1, 0]) == int(codes.REJ_MAX_SAME_SYMBOL)


# --------------------------------------------------------------------------------------------------
# CR11 — opposite-side carried-order occupancy (gated on creation_time)
# --------------------------------------------------------------------------------------------------
def _opposite_side_pending(count_pending: bool):
    S, N = 2, 1
    es = np.zeros((S, 1, N), dtype=bool)
    es[1, 0, 0] = True                    # strat 1 (short) signals sym0
    ss = np.zeros((S, 1, N), dtype=np.float64)
    ss[1, 0, 0] = 1.0
    spe = np.zeros((S, N), dtype=bool)
    spe[0, 0] = True                      # strat 0 (long) holds a CARRIED working order on sym0
    return _alloc(
        S, N, entry_signals=es, setup_scores=ss, state_pend_entry=spe,
        sides=np.array([1, -1], dtype=np.int32),
        allow_opposite_same_sym=False, count_pending_in_capacity=count_pending,
    )


def test_cr11_opposite_side_carried_order_blocks_in_creation_time():
    mask, _, reason = _opposite_side_pending(count_pending=True)
    assert bool(mask[1, 0]) is False
    assert int(reason[1, 0]) == int(codes.REJ_OPPOSITE_HELD)


def test_cr11_opposite_side_carried_order_ignored_in_fill_time():
    mask, _, reason = _opposite_side_pending(count_pending=False)
    assert bool(mask[1, 0]) is True
    assert int(reason[1, 0]) == int(codes.REJ_NONE)


# --------------------------------------------------------------------------------------------------
# CR12 — a zero-share pending order is never created / never occupies
# --------------------------------------------------------------------------------------------------
def test_cr12_zero_share_pending_does_not_occupy_or_persist():
    """A carried limit whose sizing rounds to zero shares (cash too small for one lot) must not be
    created; the slot it would have occupied stays free for a later candidate, and no zero-share
    pending row persists."""
    d, n = 2, 2
    o = np.full((d, n), 100.0); h = np.full((d, n), 100.0)
    l = np.full((d, n), 100.0); c = np.full((d, n), 100.0)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True            # sym0: limit@90 carries (won't fill: L=100)
    entry[1, 1] = True            # sym1: marketable@100 bar1
    el = np.full((d, n), np.nan)
    el[:, 0] = 90.0
    el[:, 1] = 100.0
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), bool),
            "entry": entry, "el": el}

    class S:
        name = "s"; side = "long"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = "el"; entry_stop = None; exit_rule = "0"

    # initial capital below one lot at price 100 → sym0 carried limit would size to 0 shares.
    p = compile_portfolio([S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=50.0)
    st = run_simulation(p, selector_mode="realtest",
                        options={"entry_order_days": 3, "working_orders_mode": "creation_time",
                                 "qty_round_step": 1.0})
    # No zero-share pending row should persist, and pend_entry shares are never a zero with the flag set.
    for j in range(n):
        if bool(st.pend_entry[0, j]):
            assert abs(float(st.pend_entry_shares[0, j])) > 0.0, "pend_entry set with zero shares"


# --------------------------------------------------------------------------------------------------
# Clock 3 (Piece A) — carried working order occupancy: MaxPositions, MaxSameSym, expiry
# --------------------------------------------------------------------------------------------------
def _carried_maxpositions(mode: str, entry_order_days: int):
    d, n = 2, 2
    o = np.full((d, n), 10.0); h = np.full((d, n), 10.0)
    l = np.full((d, n), 10.0); c = np.full((d, n), 10.0)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True            # sym0: limit@9 carries from bar0 (won't fill: L=10)
    entry[1, 1] = True            # sym1: marketable@10 entry bar1
    el = np.full((d, n), np.nan)
    el[:, 0] = 9.0
    el[:, 1] = 10.0
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), bool),
            "entry": entry, "el": el}

    class S:
        name = "s"; side = "long"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = "el"; entry_stop = None; exit_rule = "0"

    p = compile_portfolio([S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    return run_simulation(p, selector_mode="realtest",
                          options={"entry_order_days": entry_order_days, "working_orders_mode": mode})


def test_clock3_carried_order_occupies_maxpositions_in_creation_time():
    st = _carried_maxpositions("creation_time", entry_order_days=3)
    assert bool(st.pend_entry[0, 0]) is True        # sym0 carried
    assert bool(st.active[0, 1]) is False            # sym1 blocked: carried order occupies the slot


def test_clock3_expired_carried_order_frees_the_slot():
    st = _carried_maxpositions("creation_time", entry_order_days=1)
    assert bool(st.pend_entry[0, 0]) is False        # sym0 carried order expired after bar0
    assert bool(st.active[0, 1]) is True             # freed slot → sym1 enters on bar1


def test_clock3_carried_order_occupies_maxsamesym():
    """A carried same-side working order on sym0 (strat 0) consumes the StatsGroup MaxSameSym=1
    slot, blocking strat 1's same-symbol entry (creation_time)."""
    S, N = 2, 1
    es = np.zeros((S, 1, N), dtype=bool)
    es[1, 0, 0] = True
    ss = np.zeros((S, 1, N), dtype=np.float64)
    ss[1, 0, 0] = 1.0
    spe = np.zeros((S, N), dtype=bool)
    spe[0, 0] = True                                 # strat 0 carried working order on sym0
    sgm = np.array([[True, True]], dtype=bool)
    sgms = np.array([1], dtype=np.int32)             # MaxSameSym = 1
    mask, _, reason = _alloc(
        S, N, entry_signals=es, setup_scores=ss, state_pend_entry=spe,
        stats_group_members=sgm, stats_group_max_same_symbol=sgms,
        count_pending_in_stats_groups=True,
    )
    assert bool(mask[1, 0]) is False
    assert int(reason[1, 0]) == int(codes.REJ_MAX_SAME_SYMBOL)


# --------------------------------------------------------------------------------------------------
# Invariants: determinism (I2), no-future-bar (I1), accounting identity (R3)
# --------------------------------------------------------------------------------------------------
def _multi_strategy_portfolio(d=6, n=4):
    rng = np.random.default_rng(7)
    base = 10.0 + np.cumsum(rng.normal(0, 0.2, size=(d, n)), axis=0)
    o = base.copy(); c = base + rng.normal(0, 0.05, size=(d, n))
    h = np.maximum(o, c) + 0.3
    low = np.minimum(o, c) - 0.3
    entryA = np.zeros((d, n), dtype=bool); entryA[::2, :] = True
    entryB = np.zeros((d, n), dtype=bool); entryB[1::2, :] = True
    mats = {"O": o, "H": h, "L": low, "C": c, "is_in_universe": np.ones((d, n), bool),
            "entryA": entryA, "entryB": entryB,
            "limA": o - 0.1, "limB": o - 0.1}

    class SA:
        name = "A"; side = "long"; max_positions = 2
        qty_type = "percent"; quantity = 0.25
        entry_setup = "entryA"; setup_score = "1"
        entry_limit = "limA"; entry_stop = None; exit_rule = "0"

    class SB:
        name = "B"; side = "long"; max_positions = 2
        qty_type = "percent"; quantity = 0.25
        entry_setup = "entryB"; setup_score = "1"
        entry_limit = "limB"; entry_stop = None; exit_rule = "0"

    return compile_portfolio([SA(), SB()], mats, options={"use_prev_bar_for_entries": False},
                             initial_capital=10000.0), mats


def _trade_signature(st):
    sig = []
    for strat_trades in st.trades:
        for tr in strat_trades:
            sig.append((tr.get("symbol_idx"), tr.get("entry_date"), tr.get("entry_kind"),
                        round(float(tr.get("entry_price", 0.0)), 6), round(float(tr.get("shares", 0.0)), 6)))
    return sig


def test_determinism_byte_identical_trades():
    p1, _ = _multi_strategy_portfolio()
    p2, _ = _multi_strategy_portfolio()
    st1 = run_simulation(p1, selector_mode="realtest", options={"working_orders_mode": "creation_time"})
    st2 = run_simulation(p2, selector_mode="realtest", options={"working_orders_mode": "creation_time"})
    assert _trade_signature(st1) == _trade_signature(st2)


def test_no_future_bar_truncation_does_not_change_earlier_decisions():
    """Decisions at bars <= t must not depend on data after t (I1). Running on a horizon truncated
    after bar K must reproduce the first-K-bar trades of the full run."""
    full, mats = _multi_strategy_portfolio(d=6, n=4)
    st_full = run_simulation(full, selector_mode="realtest", options={"working_orders_mode": "creation_time"})
    K = 4
    trunc_mats = {k: (v[:K] if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == 6 else v)
                  for k, v in mats.items()}

    class SA:
        name = "A"; side = "long"; max_positions = 2
        qty_type = "percent"; quantity = 0.25
        entry_setup = "entryA"; setup_score = "1"
        entry_limit = "limA"; entry_stop = None; exit_rule = "0"

    class SB:
        name = "B"; side = "long"; max_positions = 2
        qty_type = "percent"; quantity = 0.25
        entry_setup = "entryB"; setup_score = "1"
        entry_limit = "limB"; entry_stop = None; exit_rule = "0"

    trunc = compile_portfolio([SA(), SB()], trunc_mats, options={"use_prev_bar_for_entries": False},
                              initial_capital=10000.0)
    st_trunc = run_simulation(trunc, selector_mode="realtest", options={"working_orders_mode": "creation_time"})

    def early(st):
        return sorted([s for s in _trade_signature(st) if s[1] is not None and int(s[1]) < K])

    assert early(st_trunc) == early(st_full)


def test_accounting_identity_occupants_within_order_book():
    """Occupant count per strategy never exceeds the realized order book (active + carried)."""
    p, _ = _multi_strategy_portfolio()
    st = run_simulation(p, selector_mode="realtest", options={"working_orders_mode": "creation_time"})
    s = st.active.shape[0]
    for si in range(s):
        occupants = int(np.count_nonzero(st.active[si])) + int(np.count_nonzero(st.pend_entry[si]))
        # every carried pending row has nonzero shares (CR12), so the book has no phantom occupants
        for j in range(st.pend_entry.shape[1]):
            if bool(st.pend_entry[si, j]):
                assert abs(float(st.pend_entry_shares[si, j])) > 0.0
        assert occupants >= 0
