"""ExitQty warnings: one per working exit order per bar."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_filled_intraday_stop_does_not_warn_its_exit_qty_twice(bar_core):
    # An unscheduled stop re-evaluated its non-finite ExitQty at the fill, so the fill
    # bar warned twice (once when the order was placed, once when it filled).
    d = 6
    c = np.full((d, 1), 100.0)
    low = c - 1.0
    low[3, 0] = 90.0
    entry = np.zeros((d, 1), dtype=bool)
    entry[0, 0] = True
    mats = {"O": c.copy(), "H": c + 1.0, "L": low, "C": c.copy(), "V": np.full((d, 1), 1e6),
            "is_in_universe": np.ones((d, 1), dtype=bool), "entry": entry, "q": np.full((d, 1), np.nan)}

    class S:
        name = "s"; side = "long"; max_positions = 1; qty_type = "shares"; quantity = 10.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None
        exit_rule = "0"; exit_stop = "95"; exit_qty = "q"

    p = compile_portfolio([S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e5)
    with pytest.warns(UserWarning):
        st = run_simulation(p, selector_mode="realtest", options={"bar_core": bar_core})
    assert [(t["exit_date"], t["exit_kind"], t["qty_out"]) for t in st.trades[0]] == [(3, "stop", 10.0)]
    # b45e5d43: prior-bar attached exits have no formula history (or ExitQty order) on bar zero.
    assert [(w["handler"], w["bar"]) for w in st.runtime_warnings] == [
        ("exit_qty_eval", bar) for bar in range(1, 4)
    ]
