from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_driver_single_trade_bars_held_fill_bar_entry_counts_as_0():
    d, n = 5, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    c = np.asarray([[10.0], [11.0], [12.0], [13.0], [14.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[1, 0] = True
    mats = {"O": o, "H": o, "L": o, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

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
        exit_rule = "bars_held >= 0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    # R2: the RT fill-bar rule observes zero BarsHeld on an entry-day exit.
    st = run_simulation(
        p,
        selector_mode="sequential",
        options={"exit_time": "this_close"},
    )
    assert len(st.trades) == 1
    assert len(st.trades[0]) == 1
    tr = st.trades[0][0]
    assert tr["entry_date"] == 1
    assert tr["exit_date"] == 1
    assert tr["symbol_idx"] == 0
    assert tr["entry_price"] == 10.0
    assert tr["exit_price"] == 11.0
    assert tr["shares"] == 1.0
    assert tr["side"] == 1
    assert tr["bars"] == 0


def test_driver_liquidates_open_positions_at_end_of_backtest():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    c = np.asarray([[10.0], [11.0], [12.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": c, "L": c, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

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
        exit_rule = "0"  # never exits via rule

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"price_on_market": "open", "liquidate_on_end": True})
    assert len(st.trades) == 1 and len(st.trades[0]) == 1
    tr = st.trades[0][0]
    assert tr["entry_date"] == 0
    assert tr["exit_date"] == d - 1
    assert tr["exit_kind"] == "eod"
    assert float(st.equity_curves[d - 1, 0]) == 102.0
