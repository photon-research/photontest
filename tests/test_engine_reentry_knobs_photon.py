from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_reentry_block_same_bar_reentry_blocks_or_allows_reentry(bar_core):
    d, n = 3, 1
    o = np.asarray([[10.0], [10.0], [10.0]], dtype=np.float64)
    h = np.asarray([[10.0], [10.0], [10.0]], dtype=np.float64)
    l = np.asarray([[10.0], [8.5], [10.0]], dtype=np.float64)
    c = np.asarray([[10.0], [9.5], [10.0]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[:2, 0] = True
    # Wave Q1: a re-entry after bar 1's intrabar stop can only fill at that bar's close, so the
    # entries are ThisClose (bar 0's close, then the re-entry at bar 1's close); these tests used
    # to re-enter at the open of the bar whose later low hit the stop.
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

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
        exit_stop = "9.0"
        exit_limit = None
        entry_time = "this_close"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st_blocked = run_simulation(p, selector_mode="sequential", options={"bar_core": bar_core, "block_same_bar_reentry": True, "entry_require_flat_prev_close": False})
    assert len(st_blocked.trades[0]) == 1
    assert st_blocked.trades[0][0]["exit_date"] == 1
    assert bool(st_blocked.active[0, 0]) is False

    st_allowed = run_simulation(p, selector_mode="sequential", options={"bar_core": bar_core, "block_same_bar_reentry": False, "entry_require_flat_prev_close": False})
    assert len(st_allowed.trades[0]) == 1
    assert st_allowed.trades[0][0]["exit_date"] == 1
    assert bool(st_allowed.active[0, 0]) is True

    if bar_core == "auto":
        assert st_blocked.core_path == st_allowed.core_path == "core"


def test_reentry_entry_require_flat_prev_close_blocks_when_enabled():
    d, n = 2, 1
    o = np.asarray([[10.0], [10.0]], dtype=np.float64)
    h = np.asarray([[10.0], [10.0]], dtype=np.float64)
    l = np.asarray([[10.0], [8.5]], dtype=np.float64)
    c = np.asarray([[10.0], [9.5]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[:, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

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
        exit_stop = "9.0"
        exit_limit = None
        entry_time = "this_close"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st_blocked = run_simulation(p, selector_mode="sequential", options={"block_same_bar_reentry": False, "entry_require_flat_prev_close": True})
    assert len(st_blocked.trades[0]) == 1
    assert st_blocked.trades[0][0]["exit_date"] == 1
    assert bool(st_blocked.active[0, 0]) is False

    st_allowed = run_simulation(p, selector_mode="sequential", options={"block_same_bar_reentry": False, "entry_require_flat_prev_close": False})
    assert len(st_allowed.trades[0]) == 1
    assert st_allowed.trades[0][0]["exit_date"] == 1
    assert bool(st_allowed.active[0, 0]) is True

