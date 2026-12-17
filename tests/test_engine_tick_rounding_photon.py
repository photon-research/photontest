"""P2-B4: opt-in fill-price tick rounding (snap exec_px to a tick grid), byte-identity-preserving.

fill_price_round_step default 0 => off => byte-identical. When >0, the final fill (exec) price is
snapped to the nearest multiple of the step (round-to-nearest, neutral).
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(*, round_step=0.0, slippage_bps=0.0, raw=100.037, d=4, side="long"):
    n = 1
    px = np.full((d, n), raw, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": px.copy(),
        "H": px.copy(),
        "L": px.copy(),
        "C": px.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "V": np.full((d, n), 1000.0),
    }

    class _S:
        name = "s"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    _S.side = side

    p = compile_portfolio(
        [_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7
    )
    opts = {
        "liquidate_on_end": True,
        "fill_price_round_step": round_step,
        "slippage_bps": slippage_bps,
    }
    return run_simulation(p, selector_mode="realtest", options=opts)


def _entry_px(st):
    t = st.trades[0]
    return float(t[0]["entry_price"]) if t else None


def test_off_is_byte_identical():
    on = _run(round_step=0.0, raw=100.037)
    n, d = 1, 4
    px = np.full((d, n), 100.037)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": px.copy(),
        "H": px.copy(),
        "L": px.copy(),
        "C": px.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "V": np.full((d, n), 1000.0),
    }

    class _S:
        name = "s"
        max_positions = 1
        side = "long"
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio(
        [_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7
    )
    bare = run_simulation(
        p, selector_mode="realtest", options={"liquidate_on_end": True}
    )
    np.testing.assert_array_equal(on.equity_curves, bare.equity_curves)


def test_fill_snaps_to_nearest_tick():
    # raw 100.037, step 0.05 => nearest multiple of 0.05 is 100.05
    assert _entry_px(_run(round_step=0.05, raw=100.037)) == pytest.approx(
        100.05, abs=1e-9
    )
    # raw 100.037, step 0.01 => 100.04
    assert _entry_px(_run(round_step=0.01, raw=100.037)) == pytest.approx(
        100.04, abs=1e-9
    )
    # raw 100.012, step 0.05 => 100.00
    assert _entry_px(_run(round_step=0.05, raw=100.012)) == pytest.approx(
        100.00, abs=1e-9
    )


def test_rounding_composes_with_slippage():
    # slippage 30 bps on 100.0 => 100.30 exactly; step 0.25 => snaps to 100.25
    assert _entry_px(
        _run(round_step=0.25, raw=100.0, slippage_bps=30.0)
    ) == pytest.approx(100.25, abs=1e-9)


def test_zero_step_no_rounding():
    # explicit 0 step => raw price preserved (no snap)
    assert _entry_px(_run(round_step=0.0, raw=100.037)) == pytest.approx(
        100.037, abs=1e-9
    )


def test_scaling_prices_and_tick_together_scales_fill_price() -> None:
    base = _entry_px(_run(round_step=0.05, raw=100.037))
    scaled = _entry_px(_run(round_step=0.5, raw=1000.37))
    assert scaled == pytest.approx(base * 10.0, abs=1e-9)
