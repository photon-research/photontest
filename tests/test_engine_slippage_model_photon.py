"""Opt-in slippage-model library (fixed / sqrt_impact), byte-identity-preserving.

Adds an EXTRA adverse slippage component on each fill. Default slippage_model='none' => byte-identical
(fast fill-price path untouched). 'fixed' applies a constant bps; 'sqrt_impact' applies
coef*sqrt(|shares|/bar_volume)*1e4 bps (square-root market impact), inert when volume is non-finite/<=0.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(*, slippage_model="none", model_bps=0.0, model_coef=0.0, qty=1.0, vol=1000.0, d=4, side="long"):
    n = 1
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[1, 0] = True  # D8: sqrt_impact reads the previous completed bar's volume; bar 0 has none
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
            "V": np.full((d, n), vol, dtype=np.float64)}

    class _S:
        name = "s"; max_positions = 1
        qty_type = "shares"; quantity = qty
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.side = side

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    opts = {"liquidate_on_end": True, "slippage_model": slippage_model,
            "slippage_model_bps": model_bps, "slippage_model_coef": model_coef}
    return run_simulation(p, selector_mode="realtest", options=opts)


def _entry_exec_px(st):
    t = st.trades[0]
    return float(t[0]["entry_price"]) if t else None


def test_off_is_byte_identical():
    on = _run(slippage_model="none")
    n, d = 1, 4
    px = np.full((d, n), 100.0)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "V": np.full((d, n), 1000.0)}

    class _S:
        name = "s"; max_positions = 1; side = "long"
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    bare = run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": True})
    np.testing.assert_array_equal(on.equity_curves, bare.equity_curves)


def test_fixed_model_raises_long_entry_price():
    # a long entry pays UP by the fixed bps vs the raw 100.0
    px = _entry_exec_px(_run(slippage_model="fixed", model_bps=50.0))  # 50 bps
    assert px == pytest.approx(100.0 * (1 + 50.0 / 1e4), rel=1e-9)


def test_fixed_model_off_when_bps_zero_is_baseline():
    # slippage_model='fixed' but 0 bps => no extra cost => same entry price as 'none'
    assert _entry_exec_px(_run(slippage_model="fixed", model_bps=0.0)) == pytest.approx(
        _entry_exec_px(_run(slippage_model="none")))


def _exit_exec_px(st):
    t = st.trades[0]
    return float(t[0]["exit_price"]) if t else None


def test_sqrt_impact_scales_with_participation_on_entry_and_exit():
    # sqrt_impact needs the fill size: the entry is priced again once sized (DRV1-00) and exits
    # pass their size. coef * sqrt(shares/vol) * 1e4 bps; shares=100, vol=10000 => 1.0 bps.
    st = _run(slippage_model="sqrt_impact", model_coef=0.001, qty=100.0, vol=10000.0)
    expected_bps = 0.001 * (100.0 / 10000.0) ** 0.5 * 1e4  # 1.0 bps
    assert _entry_exec_px(st) == pytest.approx(100.0 * (1 + expected_bps / 1e4), rel=1e-9)
    px = _exit_exec_px(st)
    # long exit (sell) slips DOWN (adverse) by the impact bps
    assert px == pytest.approx(100.0 * (1 - expected_bps / 1e4), rel=1e-9)
    # bigger participation (thinner volume) => more slippage => lower exit price
    px_thin = _exit_exec_px(_run(slippage_model="sqrt_impact", model_coef=0.001, qty=100.0, vol=1000.0))
    assert px_thin < px


def test_sqrt_impact_inert_on_zero_volume():
    assert _exit_exec_px(_run(slippage_model="sqrt_impact", model_coef=0.01, qty=100.0, vol=0.0)) == pytest.approx(
        _exit_exec_px(_run(slippage_model="none")))


def test_short_entry_slips_down():
    # a short entry fills BELOW raw (adverse for the short = receives less)
    px = _entry_exec_px(_run(slippage_model="fixed", model_bps=50.0, side="short"))
    assert px == pytest.approx(100.0 * (1 - 50.0 / 1e4), rel=1e-9)
