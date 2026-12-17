from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_dynamic_maxsetups_expression_caps_staged_orders():
    # Bar 0: marketable limit on sym 0 (limit price == open) fills at the open, so S.Positions=1.
    #   NOTE: a NaN entry_limit is "no order" (not a market order) for a strategy that declares an
    #   entry_limit — the engine does not silently fall back to market (driver._resolve_stop_limit /
    #   the has_entry_price_order gate). To get an open fill on bar 0 we use a marketable limit.
    # Bar 1: signals for all symbols but limit orders won't fill; MaxSetups="2 - S.Positions" => 1 staged order.
    d, n = 2, 3
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    entry[1, :] = True
    lim = np.asarray([[10.0, np.nan, np.nan], [9.5, 9.5, 9.5]], dtype=np.float64)
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "lim": lim}

    class _S:
        name = "s"
        side = "long"
        max_positions = 10
        max_setups = "2 - S.Positions"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "lim"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"entry_order_days": 999999})
    assert int(np.count_nonzero(st.active[0])) == 1
    assert int(np.count_nonzero(st.pend_entry[0])) == 1

