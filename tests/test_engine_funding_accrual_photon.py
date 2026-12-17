"""3.10: perpetual funding-cost accrual (opt-in, perp-only).

Positive funding_rate ⇒ longs pay / shorts receive. Default OFF leaves equity strategies
byte-identical. Symbols with no funding_rate accrue nothing.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run_perp(accrue, *, side="long", rate=0.001, with_funding_matrix=True, d=4, asset_class="crypto_linear_perp"):
    n = 1
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
    }
    if with_funding_matrix:
        mats["funding_rate"] = np.full((d, n), rate, dtype=np.float64)

    class _S:
        name = "s"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"

    _S.side = side
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    opts = {"liquidate_on_end": True, "asset_class": asset_class, "bar_core": "off"}
    if accrue is not None:
        opts["accrue_funding"] = accrue
    st = run_simulation(p, selector_mode="realtest", options=opts)
    return float(st.equity_curves[-1, 0])


# A long holding 1 share @100 across 4 active bars at rate 0.001 accrues 4 * 100 * 0.001 = 0.40.
_EXPECTED = 4 * 100.0 * 0.001


def test_funding_off_is_flat_baseline():
    # price flat ⇒ no trade PnL; funding OFF ⇒ equity unchanged from initial capital.
    assert _run_perp(False) == pytest.approx(1000.0)


def test_long_pays_funding():
    on, off = _run_perp(True, side="long"), _run_perp(False, side="long")
    assert on < off
    assert off - on == pytest.approx(_EXPECTED, abs=1e-6)


def test_short_receives_funding():
    on, off = _run_perp(True, side="short"), _run_perp(False, side="short")
    assert on > off
    assert on - off == pytest.approx(_EXPECTED, abs=1e-6)


def test_default_off_equals_explicit_off():
    assert _run_perp(None) == pytest.approx(_run_perp(False))


def test_accrue_funding_without_matrix_is_error_for_perpetuals():
    with pytest.raises(ValueError, match="accrue_funding=True.*funding_rate.*perpetual"):
        _run_perp(True, with_funding_matrix=False)


@pytest.mark.parametrize("asset_class", ["equity", "crypto_spot", "futures", None])
def test_missing_funding_matrix_is_unused_for_non_perpetual_portfolios(asset_class):
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eq = _run_perp(True, with_funding_matrix=False, asset_class=asset_class)
    assert eq == 1000.0
    assert not any("funding_rate" in str(w.message) for w in caught)


def test_zero_rate_accrues_nothing():
    assert _run_perp(True, rate=0.0) == pytest.approx(_run_perp(False))
