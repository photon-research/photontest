"""3.9: a NaN entry price means "no order" (NOT a market fallback) for an entry-price strategy.

Locks the deliberate `has_entry_price_order` semantic (driver.py): a strategy that declares an
`entry_limit`/`entry_stop` does NOT silently fall back to a market order on bars where the price is
NaN — it places no order. Market fallback applies only to a strategy with no entry-price field.
(The Phase-1 "red" tests were fixture bugs that assumed the opposite.)
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(entry_limit_matrix, mode):
    d, n = 1, 1
    o = np.full((d, n), 10.0); h = np.full((d, n), 10.0)
    l = np.full((d, n), 10.0); c = np.full((d, n), 10.0)
    entry = np.ones((d, n), dtype=bool)
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), bool), "entry": entry}
    has_el = entry_limit_matrix is not None
    if has_el:
        mats["el"] = entry_limit_matrix

    class _S:
        name = "s"; side = "long"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = "el" if has_el else None
        entry_stop = None; exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    return run_simulation(p, selector_mode=mode, options={})


@pytest.mark.parametrize("mode", ["realtest", "sequential"])
def test_nan_entry_limit_places_no_order(mode):
    st = _run(np.full((1, 1), np.nan, dtype=np.float64), mode)
    assert len(st.trades[0]) == 0          # NaN limit on an entry-price strategy → no order
    assert not bool(st.active[0, 0])


@pytest.mark.parametrize("mode", ["realtest", "sequential"])
def test_no_entry_price_strategy_uses_market_fallback(mode):
    st = _run(None, mode)                   # no entry-price field → market entry fills at the open
    assert bool(st.active[0, 0])
