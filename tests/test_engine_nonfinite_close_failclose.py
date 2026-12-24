"""P1.3: a held position whose close is NaN / <=0 on its exit/mark bar must NOT
silently vanish from equity.

Before P1.3 the engine would (a) no-op the EOD liquidation `_close_position`
(the position stays "active") and (b) mark equity with `np.nansum`, which treats
the NaN mark as 0 — so the held position's value silently disappeared from the
recorded equity curve, with no warning and no accounting-audit catch (the audit
mark uses `np.nansum` too, so both sides agree on dropping the NaN).

P1.3 makes this path fail CLOSED:
  * default (no `data_validation_mode`)  -> RAISES (NonFiniteCloseViolation)
  * `data_validation_mode="warn"`/`"off"` -> since 19add48ef (as the Rust core) a
                                            malformed bar is never a mark: the held
                                            position keeps its last executable close

These tests drive the driver directly (bypassing the DataFrame boundary
validation) because a NaN close cell is treated as "missing/padding" by the
boundary check and is skipped in EVERY mode — so the only place this can be
caught is the held-position mark inside the driver.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import (
    NonFiniteCloseViolation,
    run_simulation,
)


def _run(*, last_close, liquidate_on_end, opts=None, capital=1000.0, d=6, bad_bar=None, wholly_missing=False):
    """Hold a long through a poisoned bar; default to an interior bar after E5 (094ea761)."""
    n = 1
    closes = np.full((d, n), 100.0, dtype=np.float64)
    bad_bar = d - 2 if bad_bar is None else int(bad_bar)
    closes[bad_bar, 0] = float(last_close)
    C = closes
    # OHLC mirror the close so only the selected close is poisoned; the bad cell is a
    # genuine non-finite/<=0 mark, not an OHLC-invariant violation.
    # G4: a non-finite close keeps the bar's O/H/L (a partly missing bar): a wholly missing bar inside
    # the data is a gap and carries the last close instead (test_wholly_missing_interior_bar_is_carried)
    OHL = C.copy()
    if not np.isfinite(float(last_close)) and not wholly_missing:
        OHL[bad_bar, 0] = 100.0
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": OHL.copy(), "H": OHL.copy(), "L": OHL.copy(), "C": C.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry, "V": np.full((d, n), 1e6),
    }

    class _S:
        name = "s"; max_positions = 1; qty_type = "shares"
        side = "long"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None
        exit_rule = "0"  # never exits -> held to the end

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=capital)
    run_opts = {"liquidate_on_end": liquidate_on_end}
    if opts:
        run_opts.update(opts)
    return run_simulation(p, selector_mode="realtest", options=run_opts)


# --- strict default: a held NaN/<=0 close must RAISE (fail closed) ---

@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0.0, -5.0])
@pytest.mark.parametrize("liquidate_on_end", [True, False])
def test_held_position_bad_close_raises_by_default(bad, liquidate_on_end):
    """E5 (094ea761) settles terminal gaps; an interior invalid mark still raises."""
    # No data_validation_mode set -> this path defaults to strict and RAISES;
    # the held position must never silently vanish from equity.
    with pytest.raises(NonFiniteCloseViolation):
        _run(last_close=bad, liquidate_on_end=liquidate_on_end)


@pytest.mark.parametrize("bad", [np.nan, 0.0])
def test_held_position_bad_close_raises_strict_explicit(bad):
    """Explicit strict mode still rejects an interior invalid mark after E5 (094ea761)."""
    with pytest.raises(NonFiniteCloseViolation):
        _run(last_close=bad, liquidate_on_end=True,
             opts={"data_validation_mode": "strict"})


def test_realtime_compat_unknown_symbol_end_is_held_at_its_last_close():
    """Q5: trailing missing rows of an unknown ending carry the last finite close (was:
    settled on that close at the last bar, E5 094ea761) with a warning, not a raise."""
    d = 4
    n = 1
    closes = np.array([[100.0], [101.0], [np.nan], [np.nan]], dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": closes.copy(), "H": closes.copy(), "L": closes.copy(), "C": closes.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry, "V": np.full((d, n), 1e6),
    }

    class _S:
        name = "s"; max_positions = 1; qty_type = "shares"
        side = "long"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    warning_payloads = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st = run_simulation(
            p,
            selector_mode="realtest",
            options={
                "liquidate_on_end": True,
                "full_rt_compatibility": True,
                "use_available_bars": True,
                "_warning_sink": warning_payloads.append,
            },
        )

    assert len(st.trades) == 1
    assert len(st.trades[0]) == 1
    trade = st.trades[0][0]
    assert trade["exit_kind"] == "eod"
    assert trade["exit_date"] == 3
    assert trade["raw_exit_price"] == pytest.approx(101.0)
    assert np.isfinite(float(st.equity_curves[-1, 0]))
    assert st.symbol_data_endings == [{
        "symbol": "SYM0", "last_bar": 1, "last_date": None,
        "known_delisting": False, "delist_date": None, "delisting_source": None,
    }]
    # Whoever takes the warnings says them (run_backtest does, once a run); without a taker the simulation does.
    assert not any("data ended early" in str(w.message) for w in caught)
    assert any("data ended early, not a known delisting" in payload["message"] for payload in warning_payloads)
    handlers = {payload.get("handler") for payload in warning_payloads}
    assert "symbol_data_end" in handlers
    assert "held_position_nonfinite_close" not in handlers


# --- warn: the held position keeps its last executable close (19add48ef, as the Rust core) ---

@pytest.mark.parametrize("bad", [np.nan, 0.0])
def test_held_position_bad_close_warn_does_not_silently_drop(bad):
    """Warn mode values a held position on a malformed bar at its last executable close (19add48ef: a
    malformed bar is never an execution or mark price; was: equity fell back to cash, dropping the position).
    The counted warning for the bad row comes from the DataFrame boundary validation
    (tests/test_daily_journey_contract.py); this driver-level run has no boundary."""
    bad_bar = 4
    st = _run(last_close=bad, liquidate_on_end=False, bad_bar=bad_bar, opts={"data_validation_mode": "warn"})
    cash = float(st.cash[0])
    eq_bad = float(st.equity_curves[bad_bar, 0])
    # One share bought at 100 from 1000: the position is in equity at the last good close, not dropped.
    assert cash == pytest.approx(900.0, abs=1e-9)
    assert eq_bad == pytest.approx(cash + 100.0, abs=1e-9)


# --- off: legacy behaviour preserved (full opt-out, no raise) ---

def test_held_position_bad_close_off_is_legacy_silent():
    """The P1.3 opt-out remains silent for an interior mark after E5 (094ea761)."""
    # Full opt-out (research escape hatch): the P1.3 check is inert under "off".
    # The independent per-bar accounting audit (P1.2) is a SEPARATE gate and would
    # still catch the unvaluable mark, so the genuine legacy-silent combination also
    # disables it — P1.3 "off" never re-arms a gate it does not own.
    st = _run(last_close=np.nan, liquidate_on_end=False,
              opts={"data_validation_mode": "off", "accounting_audit": False})
    assert st is not None
    # Legacy behaviour: no raise; equity is recorded (silently nansum-dropped mark).
    assert np.isfinite(float(st.equity_curves[-1, 0]))


def test_held_position_bad_close_off_does_not_arm_p13_but_audit_independent():
    """With "off" and the accounting audit on, the malformed bar's mark is the last executable close
    (19add48ef), so the position is valued and the audit's ledger identity holds (was: the unvaluable mark
    raised AccountingIdentityViolation)."""
    st = _run(last_close=np.nan, liquidate_on_end=False,
              opts={"data_validation_mode": "off", "accounting_audit": True})
    assert float(st.equity_curves[4, 0]) == pytest.approx(float(st.cash[0]) + 100.0, abs=1e-9)


@pytest.mark.parametrize("mode", [None, "strict", "warn", "off"])
def test_wholly_missing_interior_bar_is_carried(mode):
    """G4: a wholly missing bar inside the data (all of O/H/L/C) is a gap, not a bad close: the held
    position is valued at its last close there in every mode, with one DataCoverageWarning (was: raised
    in strict, cash in warn, the audit in off)."""
    payloads = []
    opts = {"_warning_sink": payloads.append, "accounting_audit": True}
    if mode is not None:
        opts["data_validation_mode"] = mode
    st = _run(last_close=np.nan, liquidate_on_end=False, wholly_missing=True, opts=opts)
    np.testing.assert_array_equal(st.equity_curves[:, 0], [1000.0] * 6)
    assert [(p["handler"], p["bar"]) for p in payloads if p.get("stage") in ("data", "runtime")] == [
        ("symbol_data_gap", 4)]


# --- clean run is byte-unaffected (dead path when no bad close) ---

def test_clean_run_unaffected():
    st = _run(last_close=100.0, liquidate_on_end=True)
    eq_last = float(st.equity_curves[-1, 0])
    assert np.isfinite(eq_last)
    # flat after EOD liquidation -> equity == cash
    assert eq_last == pytest.approx(float(st.cash[0]), abs=1e-9)
