from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_long_market_entry_then_market_exit_with_fee_bps_loses_money_and_records_raw_exec_prices():
    d, n = 2, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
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
        entry_stop = None
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    # R3: fee accounting coverage preserves its original same-close round trip.
    st = run_simulation(
        p,
        selector_mode="sequential",
        options={
            "exit_time": "this_close",
            "fee_bps": 100.0,
            "slippage_bps": 0.0,
            "rt_fillprice_pre_fee": True,
        },
    )
    assert float(st.equity_curves[-1, 0]) == pytest.approx(99.8)
    tr = st.trades[0][0]
    assert tr["entry_price"] == pytest.approx(10.1)
    assert tr["exit_price"] == pytest.approx(9.9)
    assert tr["raw_entry_price"] == pytest.approx(10.0)
    assert tr["raw_exit_price"] == pytest.approx(10.0)


def test_rt_fillprice_pre_fee_true_stores_raw_fill_price_while_exec_is_used_for_accounting():
    d, n = 1, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    mats = {"O": o, "H": o, "L": o, "C": o, "is_in_universe": np.ones((d, n), dtype=bool), "entry": np.ones((d, n), dtype=bool)}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = None

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"fee_bps": 100.0, "slippage_bps": 0.0, "rt_fillprice_pre_fee": True})
    assert bool(st.active[0, 0]) is True
    assert float(st.fill_price[0, 0]) == pytest.approx(10.0)
    assert float(st.fill_price_exec[0, 0]) == pytest.approx(10.1)


def test_exit_limit_uses_executed_fill_price_when_rt_fillprice_pre_fee_true():
    d, n = 3, 1
    o = np.asarray([[10.0], [9.0], [8.5]], dtype=np.float64)
    h = np.asarray([[10.0], [10.0], [8.5]], dtype=np.float64)
    l = np.asarray([[10.0], [7.9], [7.5]], dtype=np.float64)
    c = np.asarray([[10.0], [8.5], [8.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
    }

    class _S:
        name = "s"
        side = "short"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = None
        exit_limit = "fill_price * 0.8"
        slippage = "0.5 - if(is_exit, 0.5, 0)"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(
        p,
        selector_mode="sequential",
        options={"fee_bps": 0.0, "slippage_bps": 0.0, "rt_fillprice_pre_fee": True},
    )

    assert len(st.trades[0]) == 1
    tr = st.trades[0][0]
    assert tr["entry_date"] == 0
    assert tr["exit_date"] == 2
    assert tr["entry_price"] == pytest.approx(9.5)
    assert tr["raw_entry_price"] == pytest.approx(10.0)
    assert tr["exit_price"] == pytest.approx(7.6)
    assert tr["raw_exit_price"] == pytest.approx(7.6)
