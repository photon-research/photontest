"""Trusted ``@pt.column`` functions for script column tests.

Tests trust this module through ``PHOTONTEST_TRUSTED_COLUMN_MODULES=tests.columns_fixtures``. Every function takes
``bars`` (lazy ``O``, ``H``, ``L``, ``C``, ``V`` DataFrames, dates x symbols, calendar rows) and returns DataFrames
on the same labels.
"""
from __future__ import annotations

import photontest as pt


@pt.column("mean", warmup=lambda window: window)
def rolling_mean(bars, window=3):
    """Causal: the mean of the last ``window`` closes."""
    return bars.C.rolling(window).mean()


@pt.column("z", warmup=1)
def cross_sectional_z(bars):
    """Causal: each day's one-bar return as a z-score across symbols."""
    returns = bars.C / bars.C.shift(1) - 1
    return returns.sub(returns.mean(axis=1), axis=0).div(returns.std(axis=1), axis=0)


@pt.column("next_close")
def peek_next_close(bars):
    """Peeks: tomorrow's close on today's row (fails the cut test)."""
    return bars.C.shift(-1)


@pt.column("from_start")
def first_row_baseline(bars):
    """Depends on where history starts: the close minus the first row's close (fails the short-history test)."""
    return bars.C - bars.C.iloc[0]


@pt.column(["ret", "range"], warmup=lambda lookback: lookback)
def return_and_range(bars, lookback=2):
    """Two outputs: the ``lookback``-bar return and the bar's range over its close."""
    return {
        "ret": bars.C / bars.C.shift(lookback) - 1,
        "range": (bars.H - bars.L) / bars.C,
    }


@pt.column("up")
def up_day(bars):
    """No warm-up; NaN > NaN is False, so it would give 0 before a symbol's first bar unless masked."""
    return bars.C > bars.O
