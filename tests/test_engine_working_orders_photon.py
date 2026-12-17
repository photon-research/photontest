from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_working_entry_limit_persists_and_fills_when_touched_later():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.asarray([[10.0], [9.0], [10.0]], dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[2, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "exit": exit_}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"entry_order_days": 2, "exit_time": "this_close"})
    tr = st.trades[0][0]
    assert tr["entry_kind"] == "limit"
    assert tr["entry_date"] == 1
    assert tr["entry_price"] == 9.5


def test_zero_strategy_allocation_entry_records_cash_basis_without_name_error():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "exit": exit_}

    class _ZeroAlloc:
        name = "s"
        side = "long"
        allocation = 0.0
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "exit"

    class _Funded:
        name = "funded"
        side = "long"
        allocation = 1.0
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "false"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "false"

    p = compile_portfolio([_ZeroAlloc(), _Funded()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"exit_time": "this_close"})
    assert st.trades[0][0]["allocation_basis"] == 100.0


def test_working_entry_expires_after_entry_order_days_and_does_not_fill():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.asarray([[10.0], [10.0], [9.0]], dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"entry_order_days": 1, "exit_time": "this_close"})
    assert len(st.trades[0]) == 0
    assert bool(st.active[0, 0]) is False
    assert bool(st.pend_entry[0, 0]) is False


def test_allocator_gate_prevents_rescheduling_while_pending_age_increments():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.ones((d, n), dtype=bool)
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"entry_order_days": 999999, "exit_time": "this_close"})
    assert len(st.trades[0]) == 0
    assert bool(st.active[0, 0]) is False
    assert bool(st.pend_entry[0, 0]) is True
    assert int(st.pend_entry_age[0, 0]) == 3


def test_pending_entry_uses_precomputed_shares_from_scheduling_time():
    """Pending entries should use shares frozen at scheduling time (RT/V2 parity).

    Two symbols, one strategy. Symbol 0 takes an open fill on bar 0 (a marketable limit, price ==
    open) which deploys cash and then marks up (100→200), changing equity. Symbol 1 gets a limit
    entry scheduled on bar 0 that fills on bar 1; its shares should match bar-0 equity, not bar-1
    post-gain equity.

    NOTE: sym 0 uses a *marketable* limit rather than a NaN "market" — for a strategy that declares
    an entry_limit the engine treats a NaN limit as "no order" (no silent market fallback), so the
    open fill is expressed as a limit whose price already crosses the open.
    """
    d, n = 4, 2
    o = np.asarray([[100, 100], [200, 100], [200, 100], [200, 100]], dtype=np.float64)
    h = np.asarray([[100, 100], [200, 100], [200, 100], [200, 100]], dtype=np.float64)
    l = np.asarray([[100, 100], [200, 85], [200, 100], [200, 100]], dtype=np.float64)
    c = np.asarray([[100, 100], [200, 100], [200, 100], [200, 100]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True  # sym 0: marketable limit (price == open) → open fill on bar 0
    entry[0, 1] = True  # sym 1: limit entry (limit=90, L=100 on bar 0 → not touched)
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[3, :] = True
    el = np.full((d, n), np.nan, dtype=np.float64)
    el[:, 1] = 90.0  # limit price for symbol 1 (fills bar 1)
    el[:, 0] = 100.0  # marketable limit for symbol 0 (== open → open fill bar 0)
    mats = {
        "O": o, "H": h, "L": l, "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry, "exit": exit_, "el": el,
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 5
        qty_type = "percent"
        quantity = 0.20
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "el"
        entry_stop = None
        exit_rule = "exit"

    p = compile_portfolio(
        [_S()], mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10000.0,
    )
    st = run_simulation(
        p, selector_mode="sequential",
        options={"entry_order_days": 2, "exit_time": "this_close"},
    )
    trades = st.trades[0]
    assert len(trades) >= 2, f"Expected at least 2 trades, got {len(trades)}"
    # sym 1 is the order scheduled bar 0 / filled bar 1 whose sizing we are pinning (sym 0 is the
    # bar-0 open fill). Both are "limit" kind, so select by symbol rather than entry_kind.
    limit_trade = [t for t in trades if t["symbol_idx"] == 1]
    assert len(limit_trade) == 1, "Should have 1 scheduled-then-filled trade on symbol 1"
    tr = limit_trade[0]
    assert tr["entry_date"] == 1, "Limit entry should fill on bar 1"
    # B's shares should be based on bar-0 equity (10000), not bar-1 equity (after
    # sym 0's mark-to-market gain from 100→200).
    expected_shares = 0.20 * 10000.0 / 90.0
    assert abs(tr["shares"] - expected_shares) < 0.5, (
        f"Shares {tr['shares']:.4f} should match scheduling-time sizing {expected_shares:.4f}, "
        f"not be re-computed from changed equity"
    )


def test_creation_time_freezes_pending_limit_price_instead_of_refreshing():
    d, n = 4, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.asarray([[10.0], [9.4], [10.0], [10.0]], dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[3, 0] = True
    entry_limit = np.asarray([[9.5], [8.0], [8.0], [8.0]], dtype=np.float64)
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "exit": exit_,
        "entry_limit": entry_limit,
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "entry_limit"
        entry_stop = None
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)

    st_creation = run_simulation(
        p,
        selector_mode="sequential",
        options={"entry_order_days": 3, "working_orders_mode": "creation_time", "exit_time": "this_close"},
    )
    assert len(st_creation.trades[0]) == 1
    assert st_creation.trades[0][0]["entry_price"] == 9.5


def test_creation_time_pending_open_fill_beats_intraday_touch_on_shared_cash():
    d, n = 3, 2
    o = np.asarray([[11.0, 11.0], [11.0, 9.5], [11.0, 9.5]], dtype=np.float64)
    h = np.asarray([[11.0, 11.0], [11.0, 9.5], [11.0, 9.5]], dtype=np.float64)
    l = np.asarray([[10.5, 10.5], [10.0, 9.5], [11.0, 9.5]], dtype=np.float64)
    c = np.asarray([[11.0, 11.0], [10.5, 9.5], [11.0, 9.5]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[2, :] = True
    entry_limit = np.full((d, n), 10.0, dtype=np.float64)
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "exit": exit_,
        "entry_limit": entry_limit,
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 2
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "entry_limit"
        entry_stop = None
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=10.0)
    st = run_simulation(
        p,
        selector_mode="sequential",
        options={"entry_order_days": 3, "working_orders_mode": "creation_time", "qty_round_step": 1.0, "exit_time": "this_close"},
    )
    trades = st.trades[0]
    assert len(trades) == 1
    assert trades[0]["symbol_idx"] == 1


def test_creation_time_scheduled_open_fill_beats_pending_intraday_touch_on_shared_cash():
    d, n = 3, 2
    o = np.asarray([[11.0, 10.0], [11.0, 10.0], [11.0, 10.0]], dtype=np.float64)
    h = np.asarray([[11.0, 10.0], [11.0, 10.0], [11.0, 10.0]], dtype=np.float64)
    l = np.asarray([[10.5, 10.0], [10.0, 10.0], [11.0, 10.0]], dtype=np.float64)
    c = np.asarray([[11.0, 10.0], [10.5, 10.0], [11.0, 10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True  # sym 0: limit@10 scheduled bar 0, carries, touches intraday on bar 1
    entry[1, 1] = True  # sym 1: marketable limit (==open) scheduled bar 1 → open fill bar 1
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[2, :] = True
    entry_limit = np.full((d, n), np.nan, dtype=np.float64)
    entry_limit[:, 0] = 10.0
    # sym 1 uses a marketable limit (price == open) to express a scheduled open fill on bar 1.
    # A NaN entry_limit would be "no order" (no market fallback) for an entry-price strategy, so
    # we cannot use NaN to mean "market" here; a marketable limit fills at the open identically.
    entry_limit[:, 1] = 10.0
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "exit": exit_,
        "entry_limit": entry_limit,
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 2
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "entry_limit"
        entry_stop = None
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=10.0)
    st = run_simulation(
        p,
        selector_mode="sequential",
        options={"entry_order_days": 3, "working_orders_mode": "creation_time", "qty_round_step": 1.0, "exit_time": "this_close"},
    )
    trades = st.trades[0]
    # sym 1's scheduled open fill (bar 1) wins the shared cash over sym 0's carried intraday touch.
    assert len(trades) == 1
    assert trades[0]["symbol_idx"] == 1
    assert trades[0]["entry_kind"] == "limit"  # marketable limit → open fill (open beats intraday)


def test_creation_time_freezes_qty_final_for_pending_orders():
    d, n = 4, 1
    o = np.full((d, n), 100.0, dtype=np.float64)
    h = np.full((d, n), 100.0, dtype=np.float64)
    l = np.asarray([[100.0], [85.0], [100.0], [100.0]], dtype=np.float64)
    c = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[3, 0] = True
    entry_limit = np.full((d, n), 90.0, dtype=np.float64)
    qty_final = np.asarray([[10.0], [12.0], [12.0], [12.0]], dtype=np.float64)
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "exit": exit_,
        "entry_limit": entry_limit,
        "qty_final": qty_final,
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 100.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "entry_limit"
        entry_stop = None
        qty_final = "qty_final"
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100000.0)
    st_creation = run_simulation(
        p,
        selector_mode="sequential",
        options={"entry_order_days": 3, "working_orders_mode": "creation_time", "exit_time": "this_close"},
    )
    assert len(st_creation.trades[0]) == 1
    assert st_creation.trades[0][0]["shares"] == 10.0

    st_fill = run_simulation(
        p,
        selector_mode="sequential",
        options={"entry_order_days": 3, "exit_time": "this_close"},
    )
    assert len(st_fill.trades[0]) == 1
    # fill_time re-evaluates QtyFinal with fill-time account state, but its bar data
    # stays on the order's setup row (creation bar 0 here, an unshifted strategy);
    # reading bar 1 would see the close after the intraday fill.
    assert st_fill.trades[0][0]["shares"] == 10.0
