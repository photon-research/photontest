"""P1-C1c: opt-in exit-side volume-participation cap.

A discretionary exit closes at most participation*bar_volume shares per bar (via the existing
partial-close machinery); the remainder stays open and re-exits on later bars. Default off =>
byte-identical (exits fully realize in one bar, matching RealTest). Forced EOD liquidation and
zero/NaN-volume (delisted) bars are exempt and always full-realize.
"""
from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strat(exit_rule="bars_held >= 2", qty=100.0):
    class _S:
        pass
    s = _S()
    s.name = "s"; s.side = "long"; s.max_positions = 1; s.qty_type = "percent"; s.quantity = qty
    s.entry_setup = "entry"; s.setup_score = "1"; s.entry_limit = None; s.entry_stop = None
    s.exit_rule = exit_rule
    return s


def _mats(d=8, n=1, px=100.0, vol=200.0):
    C = np.full((d, n), px, dtype=np.float64)
    e = np.zeros((d, n), dtype=bool); e[0, :] = True
    return {"O": C.copy(), "H": C + 0.01, "L": C - 0.01, "C": C.copy(),
            "V": np.full((d, n), vol, dtype=np.float64),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": e}


def _run(strats, mats, *, cap=None, liquidate=False, cap_only_kwargs=None):
    p = compile_portfolio(strats, mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e4)
    opts = {}
    if cap is not None:
        opts["exit_volume_participation"] = cap
    if liquidate:
        opts["liquidate_on_end"] = True
    return run_simulation(p, selector_mode="sequential", options=opts)


def test_off_exits_fully_realize():
    st = _run([_strat()], _mats())
    trades = st.trades[0]
    assert len(trades) == 1 and abs(trades[0]["qty_out"] - 100.0) < 1e-6   # full close, one trade


def test_on_partial_drain_over_bars():
    # vol=200, participation=0.25 => 50 sh/bar; a 100sh position drains over 2 bars (2 partial trades).
    st = _run([_strat()], _mats(), cap=0.25)
    trades = st.trades[0]
    assert len(trades) == 2
    assert all(abs(t["qty_out"] - 50.0) < 1e-6 for t in trades)


def test_shares_and_pnl_conserved_vs_uncapped():
    # The cap only SPREADS the exit over bars; total shares exited + realized PnL are unchanged (flat px).
    off = _run([_strat()], _mats())
    on = _run([_strat()], _mats(), cap=0.25)
    off_qty = sum(t["qty_out"] for t in off.trades[0])
    on_qty = sum(t["qty_out"] for t in on.trades[0])
    assert abs(off_qty - on_qty) < 1e-6
    np.testing.assert_allclose(off.equity_curves[-1], on.equity_curves[-1], rtol=0, atol=1e-6)


def test_forced_drain_one_shot_signal_no_liquidate():
    # Codex #1 (HIGH): a ONE-SHOT exit signal (bars_held == 2, fires only once) that is volume-capped
    # must still drain to flat on later bars via the forced-drain pass — even with liquidate_on_end OFF.
    # vol=200, cap=0.25 => 50sh/bar; 100sh position => 50 closes at bar 2 (signal), the remaining 50 is
    # force-drained at bar 3 (signal no longer firing). Without the drain the 50 would be stuck open.
    st = _run([_strat(exit_rule="bars_held == 2")], _mats(d=8), cap=0.25, liquidate=False)
    trades = st.trades[0]
    assert abs(sum(t["qty_out"] for t in trades) - 100.0) < 1e-6   # fully drained, not stuck
    assert len(trades) >= 2                                        # closed across >=2 bars
    assert any(str(t["exit_kind"]) == "exit_drain" for t in trades)  # the remainder used the drain pass


def test_eod_liquidation_exempt():
    # A never-exiting position is force-closed by liquidate_on_end at the last bar. Even with a tiny
    # cap (50sh/bar) that "eod" close must FULL-realize the 100sh position in one trade (no stuck remainder).
    st = _run([_strat(exit_rule="0")], _mats(), cap=0.25, liquidate=True)
    trades = st.trades[0]
    assert len(trades) == 1
    assert abs(trades[0]["qty_out"] - 100.0) < 1e-6
    assert str(trades[0]["exit_kind"]) == "eod"


def test_zero_volume_bar_is_a_zero_exit_budget():
    # SPILL-10: a zero-volume bar is a zero budget for the exit cap (RealTest takes no fill
    # on a zero-volume bar); it used to lift the cap and close in full. The exit waits, and
    # the forced end-of-data close still realizes the position.
    m = _mats()
    m["V"] = np.zeros_like(m["V"])           # no volume from the start
    st = _run([_strat()], m, cap=0.25)
    assert st.trades[0] == [] and bool(st.active[0, 0])
    st = _run([_strat()], m, cap=0.25, liquidate=True)
    trades = st.trades[0]
    assert len(trades) == 1 and abs(trades[0]["qty_out"] - 100.0) < 1e-6
    assert trades[0]["exit_kind"] == "eod"


def test_off_byte_identical_equity():
    base = _run([_strat()], _mats())
    off = _run([_strat()], _mats(), cap=0.0)   # cap=0 == off
    np.testing.assert_array_equal(base.equity_curves, off.equity_curves)


import pytest


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_uncapped_partial_exit_keeps_its_remainder(bar_core):
    # SPILL-1: with the exit volume cap on, every partial exit was flagged for the forced
    # drain, even when the cap did not cut it, so an ExitQty 0.25 exit closed the whole
    # position over the next bars. Only a cut close drains.
    s = _strat(exit_rule="bars_held == 2")
    s.exit_qty = "0.25"
    p = compile_portfolio([s], _mats(d=8), options={"use_prev_bar_for_entries": False}, initial_capital=1e4)
    st = run_simulation(p, selector_mode="sequential",
                        options={ "exit_volume_participation": 0.5, "bar_core": bar_core})
    assert [float(t["qty_out"]) for t in st.trades[0]] == [25.0]
    assert float(st.shares[0, 0]) == 75.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_uncut_partial_exit_under_the_cap_equals_the_uncapped_run(bar_core):
    # SPILL-13: an exit the cap does not cut keeps its own fraction; recomputing it as
    # shares / total (0.30000000000000004 / 3) moved the pro-rated entry commission in
    # the last bit.
    s = _strat(exit_rule="bars_held == 2")
    s.qty_type = "shares"
    s.quantity = 3.0
    s.exit_qty = "0.1"

    def run(cap):
        p = compile_portfolio([s], _mats(d=8), options={"use_prev_bar_for_entries": False},
                              initial_capital=1e4)
        opts = { "fee_model": "commission", "commission_fixed": 1.0, "bar_core": bar_core}
        if cap is not None:
            opts["exit_volume_participation"] = cap
        return run_simulation(p, selector_mode="sequential", options=opts)

    uncapped, capped = run(None), run(0.5)
    assert len(capped.trades[0]) == 1
    assert capped.trades[0][0]["entry_commission"] == 0.1
    assert capped.trades[0] == uncapped.trades[0]
    np.testing.assert_array_equal(capped.equity_curves, uncapped.equity_curves)
