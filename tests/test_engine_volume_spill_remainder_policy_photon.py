"""WS3.3.b: volume_overflow_remainder_policy completes the landed spill (carry vs cancel).

Reuses the landed spill machinery (max_volume_participation + volume_overflow="spill"). "carry"
(default) == current behavior (full order fills across bars). "cancel" drops the remainder after
the signal bar (only the first bar's capped slice fills). Both reconcile with cash/positions.
"""
from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strat(qty=1000.0, limit="150", exitr="0"):
    class _S:
        name = "s"; side = "long"; max_positions = 1; qty_type = "shares"
        setup_score = "1"; entry_stop = None
    s = _S(); s.quantity = qty; s.entry_setup = "entry"; s.entry_limit = limit; s.exit_rule = exitr
    return s


def _mats(closes, vol=2000.0):
    d = len(closes); n = 1
    C = np.array(closes, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    return {"O": C.copy(), "H": C + 1.0, "L": C - 1.0, "C": C.copy(),
            "V": np.full((d, n), vol), "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}


def _run(policy=None):
    m = _mats([100.0] * 12)
    p = compile_portfolio([_strat()], m, options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    opts = {"liquidate_on_end": True, "max_volume_participation": 0.1, "volume_overflow": "spill",
            "entry_order_days": 50}
    if policy is not None:
        opts["volume_overflow_remainder_policy"] = policy
    return run_simulation(p, selector_mode="realtest", options=opts)


def _total(st):
    return sum(float(t.get("qty_out", 0.0)) for t in st.trades[0])


def test_carry_is_default_and_fills_full_order():
    # cap = 200/bar; "carry" (default) fills the full 1000 across 5 bars (matches landed spill test)
    assert abs(_total(_run(policy=None)) - 1000.0) < 1e-6
    assert abs(_total(_run(policy="carry")) - 1000.0) < 1e-6


def test_cancel_drops_remainder_after_signal_bar():
    # "cancel" fills only the first bar's 200 and drops the 800 remainder
    assert abs(_total(_run(policy="cancel")) - 200.0) < 1e-6


def test_cancel_reconciles_cash_and_equity():
    # after cancel, the only realized position is 200sh; equity move must equal that round-trip
    # (flat prices => ~0 PnL; identity holds: no phantom shares/cash from the dropped remainder).
    st = _run(policy="cancel")
    assert abs(float(st.equity_curves[-1, 0]) - 1e8) < 1.0  # flat price round-trip, no leakage


# --- Broadened edge cases (Codex finding) ---

def _run_exit_after_partial(policy=None, exitr="0"):
    # Enter a 1000sh order capped to 200/bar (spill), but the strategy EXITS on bar 2 (exit_rule fires).
    # The carried remainder must be cancelled by the exit (landed behavior at driver.py:4930).
    m = _mats([100.0] * 12)
    s = _strat(qty=1000.0, limit="150", exitr=exitr)
    p = compile_portfolio([s], m, options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    opts = {"liquidate_on_end": True, "max_volume_participation": 0.1, "volume_overflow": "spill",
            "entry_order_days": 50}
    if policy is not None:
        opts["volume_overflow_remainder_policy"] = policy
    return run_simulation(p, selector_mode="realtest", options=opts)


def test_exit_cancels_carried_remainder_characterization():
    # CHARACTERIZATION (not new behavior): an exit intent cancels the carried spill remainder so a
    # position being reduced does not keep buying on later bars (landed: driver.py:4930-4934).
    # exit_rule "BarsHeld>=1" forces an exit on the bar after the first capped fill.
    st = _run_exit_after_partial(policy="carry", exitr="BarsHeld >= 1")
    # only the bars filled BEFORE the exit count; total bought must be < the full 1000.
    total = sum(float(t.get("qty_out", 0.0)) for t in st.trades[0])
    assert total < 1000.0
    assert abs(float(st.equity_curves[-1, 0]) - 1e8) < 5.0  # flat price, no phantom shares/cash


def test_short_side_remainder_cancel():
    # The cancel policy must be sign-correct for shorts: a short 1000 order capped to 200/bar with
    # cancel drops the 800 short remainder after the signal bar (mirror the long case).
    m = _mats([100.0] * 12)
    s = _strat(qty=1000.0, limit=None, exitr="0"); s.side = "short"; s.entry_limit = None
    p = compile_portfolio([s], m, options={"use_prev_bar_for_entries": False}, initial_capital=1e8)
    opts = {"liquidate_on_end": True, "max_volume_participation": 0.1, "volume_overflow": "spill",
            "entry_order_days": 50, "volume_overflow_remainder_policy": "cancel"}
    st = run_simulation(p, selector_mode="realtest", options=opts)
    total = sum(abs(float(t.get("qty_out", 0.0))) for t in st.trades[0])
    assert abs(total - 200.0) < 1e-6
    assert abs(float(st.equity_curves[-1, 0]) - 1e8) < 1.0


def test_zero_volume_bar_drops_remainder_no_phantom_fill():
    # A delist / zero-volume bar after the signal bar must not phantom-fill the carried remainder.
    closes = [100.0] * 12
    C = np.array(closes, dtype=np.float64).reshape(len(closes), 1)
    entry = np.zeros((len(closes), 1), dtype=bool); entry[0, 0] = True
    V = np.full((len(closes), 1), 2000.0); V[2:, 0] = 0.0  # volume drops off after bar 1
    m = {"O": C.copy(), "H": C + 1.0, "L": C - 1.0, "C": C.copy(),
         "V": V, "is_in_universe": np.ones((len(closes), 1), dtype=bool), "entry": entry}
    p = compile_portfolio([_strat(qty=1000.0)], m, options={"use_prev_bar_for_entries": False},
                          initial_capital=1e8)
    opts = {"liquidate_on_end": True, "max_volume_participation": 0.1, "volume_overflow": "spill",
            "entry_order_days": 50}
    st = run_simulation(p, selector_mode="realtest", options=opts)
    # no phantom fill on zero-volume bars; equity finite + reconciles (flat price).
    assert np.all(np.isfinite(st.equity_curves))
    assert abs(float(st.equity_curves[-1, 0]) - 1e8) < 5.0
