from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_fills_short_entry_exit_pnl_sign_sanity():
    d, n = 2, 1
    o = np.asarray([[10.0], [10.0]], dtype=np.float64)
    c = np.asarray([[10.0], [8.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((d, n), dtype=bool)
    exit_[1, 0] = True
    mats = {"O": o, "H": o, "L": o, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "exit": exit_}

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
        exit_rule = "exit"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    # R3: PnL-sign coverage preserves its original same-close exit scenario.
    st = run_simulation(
        p,
        selector_mode="sequential",
        options={"exit_time": "this_close"},
    )
    tr = st.trades[0][0]
    pnl = (tr["exit_price"] - tr["entry_price"]) * tr["shares"] * tr["side"]
    assert pnl > 0.0
    assert float(st.equity_curves[-1, 0]) == 102.0
