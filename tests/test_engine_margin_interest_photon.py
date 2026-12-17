"""P1-B1 (slice 1): opt-in financing / borrow INTEREST accrual (byte-identity-preserving).

A per-position ANNUAL rate, converted per-bar via financing_periods_per_year: long strategies pay
long_financing_rate_annual on long notional (margin financing); short strategies pay
short_borrow_rate_annual on short notional (borrow/locate). Always a cost (cash out). Default OFF
and non-positive rates accrue nothing => equity byte-identical. Distinct from perp funding.

NOTE: the engine is cash-constrained (no leverage / negative cash), so this models an explicit
financing rate on held notional — NOT true margin borrowing (positions exceeding cash), which is a
deferred, larger change.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(*, accrue=True, side="long", long_rate=0.252, short_rate=0.252, ppy=252.0, d=4):
    n = 1
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
    }

    class _S:
        name = "s"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.side = side

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    opts = {"liquidate_on_end": True, "accrue_financing_interest": accrue,
            "long_financing_rate_annual": long_rate, "short_borrow_rate_annual": short_rate,
            "financing_periods_per_year": ppy}
    return run_simulation(p, selector_mode="realtest", options=opts)


def _final_eq(st):
    return float(st.equity_curves[-1, 0])


# 1 share @100 held 4 active bars; annual 0.252 / 252 = 0.001/bar => 4 * 100 * 0.001 = 0.40 cost.
_EXPECTED = 4 * 100.0 * 0.001


def test_off_is_flat_baseline():
    state = _run(accrue=False)
    assert _final_eq(state) == pytest.approx(1000.0)
    assert state.ledger_component_totals is None


def test_long_pays_financing_interest():
    state = _run(accrue=True, side="long")
    on = _final_eq(state)
    off = _final_eq(_run(accrue=False, side="long"))
    assert on < off
    assert off - on == pytest.approx(_EXPECTED, abs=1e-6)
    assert state.ledger_component_totals == {
        "margin_interest_debit": pytest.approx(-_EXPECTED, abs=1e-6)
    }


def test_short_pays_borrow_interest():
    # short strategy pays short_borrow_rate on short notional (also a cost => equity DOWN)
    on = _final_eq(_run(accrue=True, side="short", long_rate=0.0, short_rate=0.252))
    off = _final_eq(_run(accrue=False, side="short"))
    assert on < off
    assert off - on == pytest.approx(_EXPECTED, abs=1e-6)


def test_long_rate_does_not_charge_short_strategy():
    # a long_financing_rate must not touch a short strategy (and vice-versa)
    on = _final_eq(_run(accrue=True, side="short", long_rate=0.252, short_rate=0.0))
    off = _final_eq(_run(accrue=False, side="short"))
    assert on == pytest.approx(off)


def test_zero_rates_accrue_nothing():
    assert _final_eq(_run(accrue=True, long_rate=0.0, short_rate=0.0)) == pytest.approx(_final_eq(_run(accrue=False)))


def test_negative_rate_is_no_charge_not_a_credit():
    # a non-positive per-bar rate must NOT credit cash (interest is a cost or nothing)
    assert _final_eq(_run(accrue=True, side="long", long_rate=-0.5)) == pytest.approx(1000.0)


def test_byte_identical_equity_curve_when_off():
    on = _run(accrue=False, side="long")
    # explicit-off equals not-passing-the-option-at-all
    n, d = 1, 4
    px = np.full((d, n), 100.0)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"; max_positions = 1; side = "long"
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    bare = run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": True})
    np.testing.assert_array_equal(on.equity_curves, bare.equity_curves)


def test_non_finite_options_never_charge_or_leak_nan():
    # Codex review: NaN/Inf rate or periods_per_year must NOT bypass the guard (NaN <= 0 is False)
    # and write NaN/Inf into cash — they accrue nothing, equity stays at the flat baseline.
    for kwargs in (
        dict(long_rate=float("nan"), short_rate=0.0, ppy=252.0),
        dict(long_rate=float("inf"), short_rate=0.0, ppy=252.0),
        dict(long_rate=0.0, short_rate=0.0, ppy=float("nan")),
        dict(long_rate=0.0, short_rate=0.0, ppy=float("inf")),
    ):
        eq = _final_eq(_run(accrue=True, side="long", **kwargs))
        assert np.isfinite(eq) and eq == pytest.approx(1000.0)


def test_periods_per_year_scales_charge():
    # doubling periods_per_year halves the per-bar charge
    half = 1000.0 - (_final_eq(_run(accrue=True, side="long", ppy=252.0)))  # cost at 252
    dbl = 1000.0 - (_final_eq(_run(accrue=True, side="long", ppy=504.0)))   # cost at 504
    assert dbl == pytest.approx(half / 2.0, abs=1e-6)


def test_default_periods_per_year_follows_the_bar_size():
    # FUND-5: without financing_periods_per_year the annual rate is spread over the test
    # timeframe's bars per year, so an hourly run is not charged the daily rate every hour.
    from photontest.timeframe import make_timeframe_config

    n, d = 1, 4
    px = np.full((d, n), 100.0)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"; max_positions = 1; side = "long"
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"

    def cost(**extra):
        p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
        opts = {"liquidate_on_end": True, "accrue_financing_interest": True,
                "long_financing_rate_annual": 0.252, "timeframe": "1h", **extra}
        return 1000.0 - _final_eq(run_simulation(p, selector_mode="realtest", options=opts))

    bars_per_year = make_timeframe_config(timeframe="1h").periods_per_year
    assert bars_per_year > 252.0
    assert cost() == pytest.approx(4 * 100.0 * 0.252 / bars_per_year, abs=1e-9)
    assert cost(financing_periods_per_year=252.0) == pytest.approx(_EXPECTED, abs=1e-9)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_negative_close_finances_its_magnitude(bar_core):
    # FUND-7: a negative close (an oil-futures-style print) made the financing notional
    # negative and calculate_interest_transition raised, ending the run. The notional is a
    # size, so the bar now finances |close| * shares (funding already handled the sign).
    px = np.asarray([[100.0], [-50.0], [100.0]], dtype=np.float64)
    mats = {"O": np.abs(px), "H": np.abs(px), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((3, 1), dtype=bool), "entry": np.asarray([[True], [False], [False]])}

    class _S:
        name = "s"; max_positions = 1; side = "long"
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    state = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": True, "accrue_financing_interest": True, "long_financing_rate_annual": 0.252,
        "financing_periods_per_year": 252.0, "data_validation_mode": "off", "bar_core": bar_core})
    # Since 19add48ef (C35, the Rust rule): under warn/off a bar with a nonpositive price is malformed, never an
    # execution price or a mark; the held share is valued at its last valid close (100) on bar 1. The run must still
    # not raise: 3 bars x 100 x 0.252 / 252 = 0.30 (it was 100 + 50 + 100 -> 0.25 before C35).
    assert state.ledger_component_totals["margin_interest_debit"] == pytest.approx(-0.30, abs=1e-9)
