"""Simple inverse-volatility allocation (a risk-parity approximation).

Rules:
1. Use adjusted SPY, TLT, GLD and DBC closes and daily simple returns.
2. At month end estimate sample realised volatility over the last 60 returns.
3. Normalize inverse volatilities to positive weights summing to one.
4. Submit native target weights, trade next open, and hold quantities until next clock.
5. Fully invested, no leverage; do not allocate until all four vol estimates exist.
Source: round-number inverse-volatility recipe from the batch brief; no claim
of equal covariance-aware risk contributions or replication of All Weather.
Features: native target weights, volatility sizing, monthly/weekly/quarterly clocks.
Adapt: change lookback and frequency; supply total-return-adjusted common-date bars.
Zero-volatility input cannot be inverted and raises at a scheduled decision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from examples.strategy_library._data import (
    ETF_OPTIONS, clock, close_panel, target_frame, target_strategy)

SYMBOLS = ["SPY", "TLT", "GLD", "DBC"]
ENGINE_OPTIONS = dict(ETF_OPTIONS)


def prepare_data(data, vol_lookback=60, frequency="monthly"):
    if vol_lookback < 2:
        raise ValueError("vol_lookback must be at least two returns")
    prices = close_panel(data, SYMBOLS)
    volatility = prices.pct_change(fill_method=None).rolling(vol_lookback).std(ddof=1)
    weights = pd.DataFrame(np.nan, index=prices.index, columns=SYMBOLS)
    for date in prices.index[clock(prices.index, frequency)]:
        vol = volatility.loc[date]
        if vol.isna().any():
            continue
        if (vol <= 0).any():
            raise ValueError("inverse-volatility weights require positive volatility")
        inverse = 1 / vol
        weights.loc[date] = inverse / inverse.sum()
    return target_frame(data, weights)


def create_strategies():
    return [target_strategy("InverseVolatility", SYMBOLS)]


if __name__ == "__main__":
    import sys
    from examples.strategy_library._data import run_example
    run_example(sys.modules[__name__], SYMBOLS)
