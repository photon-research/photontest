from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options


def test_gap_through_open_long_stop_fills_at_the_open():
    d, n = 2, 1
    o = np.asarray([[10.0], [8.0]], dtype=np.float64)
    h = np.asarray([[10.0], [8.2]], dtype=np.float64)
    l = np.asarray([[10.0], [7.5]], dtype=np.float64)
    c = np.asarray([[10.0], [8.0]], dtype=np.float64)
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
        entry_limit = None
        entry_stop = None
        exit_rule = None
        exit_stop = "9.0"
        exit_limit = None

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    trade = run_simulation(p, selector_mode="sequential", options={}).trades[0][0]
    assert trade["exit_kind"] == "stop"
    assert trade["exit_price"] == 8.0


def test_gap_aware_exits_option_is_removed():
    # True describes the engine's behavior, so the engine accepts and drops it.
    assert "gap_aware_exits" not in validate_photon_options({"gap_aware_exits": True})
    with pytest.raises(ValueError, match="'gap_aware_exits' was removed"):
        validate_photon_options({"gap_aware_exits": False})


def test_run_identity_keeps_the_removed_option_value():
    # Run identities (and optimization journals) hashed the Desk schema's filled False; a dropped
    # True stays True, so removing the option moves no identity.
    from photontest.app_services.services.run_resolution import _canonical_engine_options

    assert _canonical_engine_options({})[0]["gap_aware_exits"] is False
    assert _canonical_engine_options({"gap_aware_exits": True})[0]["gap_aware_exits"] is True
