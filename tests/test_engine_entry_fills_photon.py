from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_entry_fill_long_limit_touched_by_low_fills_at_limit_price():
    d, n = 2, 1
    o = np.asarray([[10.0], [10.0]], dtype=np.float64)
    h = np.asarray([[10.0], [10.0]], dtype=np.float64)
    l = np.asarray([[9.0], [10.0]], dtype=np.float64)
    c = np.asarray([[10.0], [10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True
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
    st = run_simulation(p, selector_mode="sequential", options={"exit_time": "this_close"})
    tr = st.trades[0][0]
    assert tr["entry_kind"] == "limit"
    assert tr["entry_price"] == 9.5


def test_entry_fill_long_stop_touched_by_high_fills_at_stop_price():
    d, n = 2, 1
    o = np.asarray([[10.0], [10.0]], dtype=np.float64)
    h = np.asarray([[11.0], [10.0]], dtype=np.float64)
    l = np.asarray([[10.0], [10.0]], dtype=np.float64)
    c = np.asarray([[10.0], [10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "exit": exit_}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = "10.5"
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"exit_time": "this_close"})
    tr = st.trades[0][0]
    assert tr["entry_kind"] == "stop"
    assert tr["entry_price"] == 10.5


def test_rt_entry_stop_with_nonfinite_order_price_does_not_fallback_to_market():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 20.0, dtype=np.float64)
    l = np.full((d, n), 9.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    highest_h_3 = h.copy()
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "highest_H_3": highest_h_3,
        "is_in_universe": np.ones((d, n), dtype=bool),
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = "1"
        entry_limit = None
        entry_stop = "Highest(H,3)"
        exit_rule = "0"

    p = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False, "allocator_mode": "realtest"},
        initial_capital=1000.0,
    )
    st = run_simulation(p, selector_mode="sequential", options={"exit_time": "this_close"})

    assert st.trades[0] == []


def test_entry_fill_long_stop_gap_above_fills_at_open_price():
    d, n = 2, 1
    o = np.asarray([[11.0], [10.0]], dtype=np.float64)
    h = np.asarray([[12.0], [10.0]], dtype=np.float64)
    l = np.asarray([[10.0], [10.0]], dtype=np.float64)
    c = np.asarray([[11.0], [10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "exit": exit_}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = "10.5"
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    st = run_simulation(p, selector_mode="sequential", options={"exit_time": "this_close"})
    tr = st.trades[0][0]
    assert tr["entry_kind"] == "stop"
    assert tr["entry_price"] == 11.0


def test_entry_fill_short_stop_gap_below_fills_at_open_price():
    d, n = 2, 1
    o = np.asarray([[9.0], [10.0]], dtype=np.float64)
    h = np.asarray([[10.0], [10.0]], dtype=np.float64)
    l = np.asarray([[8.0], [10.0]], dtype=np.float64)
    c = np.asarray([[9.0], [10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "exit": exit_}

    class _S:
        name = "s"
        side = "short"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = "9.5"
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    st = run_simulation(p, selector_mode="sequential", options={"exit_time": "this_close"})
    tr = st.trades[0][0]
    assert tr["entry_kind"] == "stop"
    assert tr["entry_price"] == 9.0
