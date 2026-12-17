"""P1-C1a (slice 1): opt-in HARD volume-participation cap on ENTRY fills (no spill).

An entry is truncated to at most max_volume_participation * the previous completed bar's volume (D8); the un-fillable remainder
is dropped this bar (no carry-forward — that's C1b). Default 0 => OFF => byte-identical. Inert when
the option is non-finite/<=0 or the bar volume is non-finite/<=0. Applies to both long and short
(volume is consumed regardless of direction). Exit-capping is intentionally NOT in this slice (it
interacts with stops / the EOD flatten that recon expects to fully realize).
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(*, cap=0.0, side="long", vol=1000.0, want=1000.0, d=4):
    n = 1
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[1, 0] = True  # D8: the cap reads the previous completed bar's volume; the first bar has none
    mats = {
        "O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
        "V": np.full((d, n), vol, dtype=np.float64),
    }

    class _S:
        name = "s"; max_positions = 1
        qty_type = "shares"; quantity = want
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.side = side

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e9)
    opts = {"liquidate_on_end": True}
    if cap:
        opts["max_volume_participation"] = cap
    st = run_simulation(p, selector_mode="realtest", options=opts)
    return st


def _entry_qty(st):
    # entry_fill_qty is reset to 0 on full close; the realized position size is the (single)
    # trade's `shares` (entry qty == full-exit qty for a single entry + EOD flatten).
    trades = st.trades[0]
    return float(trades[0]["shares"]) if trades else 0.0


def test_off_fills_full_requested_qty():
    # no cap: request 1000 shares, ample cash => fills 1000 (volume ignored)
    assert _entry_qty(_run(cap=0.0, want=1000.0, vol=500.0)) == pytest.approx(1000.0)


def test_cap_truncates_entry_to_participation_of_volume():
    # cap 0.2 of vol 1000 = 200 shares max; requested 1000 => filled 200
    assert _entry_qty(_run(cap=0.2, want=1000.0, vol=1000.0)) == pytest.approx(200.0)


def test_cap_not_binding_when_request_below_cap():
    # request 50, cap allows 200 => fills 50 (cap not binding)
    assert _entry_qty(_run(cap=0.2, want=50.0, vol=1000.0)) == pytest.approx(50.0)


def test_cap_applies_to_short_entries():
    # shorts consume volume too: cap 0.1 of 1000 = 100
    assert _entry_qty(_run(cap=0.1, side="short", want=1000.0, vol=1000.0)) == pytest.approx(100.0)


def test_full_close_trade_preserves_original_entry_fill_quantity():
    trade = _run(cap=0.2, want=1000.0, vol=1000.0).trades[0][0]

    assert trade["qty_in"] == pytest.approx(200.0)
    assert trade["qty_out"] == pytest.approx(200.0)


def test_zero_volume_is_a_zero_budget():
    # SPILL-10: bar volume 0 (e.g. missing) is a zero participation budget (RealTest takes no
    # fill on a zero-volume bar); it used to lift the cap and fill the full request
    st = _run(cap=0.2, want=300.0, vol=0.0)
    assert not st.trades[0] and not bool(st.active[0, 0])


def test_non_finite_cap_is_off():
    for bad in (float("nan"), float("inf"), -0.5):
        assert _entry_qty(_run(cap=bad, want=1000.0, vol=500.0)) == pytest.approx(1000.0)


def test_byte_identical_equity_curve_when_off():
    on = _run(cap=0.0, want=10.0, vol=1000.0)
    n, d = 1, 4
    px = np.full((d, n), 100.0)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
            "V": np.full((d, n), 1000.0)}

    class _S:
        name = "s"; max_positions = 1; side = "long"
        qty_type = "shares"; quantity = 10.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e9)
    bare = run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": True})
    np.testing.assert_array_equal(on.equity_curves, bare.equity_curves)
