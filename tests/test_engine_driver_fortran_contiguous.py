"""Regression test: F-contiguous (Fortran-order) arrays must not crash the engine.

The fix (np.ascontiguousarray) is in photontest/engine/driver.py (~line 157).
This test ensures it stays in place.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest


def _make_fortran_df() -> pd.DataFrame:
    """Build a small MultiIndex DataFrame with F-contiguous OHLCV arrays."""
    n_dates, n_syms = 30, 3
    rng = np.random.default_rng(99)
    symbols = ["AAA", "BBB", "CCC"]
    dates = pd.date_range("2024-01-02", periods=n_dates, freq="B")

    # Generate C-contiguous first, then force F-contiguous copies
    prices = 100 + np.cumsum(rng.standard_normal((n_dates, n_syms)), axis=0)
    O = np.asfortranarray(prices)
    H = np.asfortranarray(prices * 1.01)
    L = np.asfortranarray(prices * 0.99)
    C = np.asfortranarray(prices)
    V = np.asfortranarray(np.ones((n_dates, n_syms)) * 1e6)

    # Ensure OHLC invariants hold (H >= max(O,C), L <= min(O,C))
    H_fixed = np.maximum(np.maximum(O, C), H)
    L_fixed = np.minimum(np.minimum(O, C), L)

    assert not np.isfortran(prices), "sanity: original prices should be C-contiguous"
    assert np.isfortran(O), "O must be F-contiguous for this test to be meaningful"

    # Build long-format DataFrame
    rows = []
    for si, sym in enumerate(symbols):
        for di, date in enumerate(dates):
            rows.append(
                (
                    date,
                    sym,
                    float(O[di, si]),
                    float(H_fixed[di, si]),
                    float(L_fixed[di, si]),
                    float(C[di, si]),
                    float(V[di, si]),
                )
            )

    df = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index(["date", "symbol"]).sort_index()


def test_fortran_contiguous_arrays_do_not_crash_engine():
    """Engine must not raise TypingError when indicator matrices are F-contiguous."""
    df = _make_fortran_df()

    strat = AdvancedStrategy(
        name="fortran_test",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 5",
        max_positions=2,
        qty_type="percent",
        quantity=0.25,
    )

    # Should not raise numba.core.errors.TypingError or any other error
    result = run_backtest(
        strat,
        df,
        initial_capital=100_000.0,
        options={"use_prev_bar_for_entries": True},
    )

    assert isinstance(result, dict), "result should be a dict"
    equity_curve = result.get("equity_curve", [])
    assert len(equity_curve) > 0, "equity_curve must have length > 0"
    assert all(np.isfinite(v) for v in equity_curve), "equity_curve must be finite"
