"""Five-ETF global trend allocation with uninvested sleeves in cash.

Rules:
1. At the last NYSE monthly close sample SPY, EFA, IEF, VNQ and DBC.
2. For each ETF compute the SMA of its last 10 month-end closes, including today.
3. Target 20% equity when its close is strictly above that average; otherwise 0%.
4. Trade all targets next open; keep quantities unchanged between monthly clocks.
5. Cash earns no yield; no leverage. The default rebalance deadband is zero.
Source: Faber (2007), https://mebfaber.com/white-papers/ (GTAA ETF proxy).
Features: native target weights, cash sleeves, monthly clock and deadband.
Adapt: change SMA months; engine_options(threshold) sets an absolute portfolio-
weight deadband (0..0.05), not a price/trend filter; full exits bypass deadbands.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from examples.strategy_library._data import (
    ETF_OPTIONS, clock, close_panel, target_frame, target_strategy)

SYMBOLS = ["SPY", "EFA", "IEF", "VNQ", "DBC"]
ENGINE_OPTIONS = dict(ETF_OPTIONS)


def prepare_data(data, sma_months=10):
    if sma_months < 1:
        raise ValueError("sma_months must be positive")
    prices = close_panel(data, SYMBOLS)
    at_close = clock(prices.index)
    monthly = prices.loc[at_close]
    average = monthly.rolling(sma_months).mean()
    weights = pd.DataFrame(np.nan, index=prices.index, columns=SYMBOLS)
    valid = average.notna().all(axis=1)
    weights.loc[monthly.index[valid]] = (monthly.loc[valid] > average.loc[valid]).astype(float) * 0.2
    return target_frame(data, weights)


def create_strategies():
    return [target_strategy("GlobalTrendAllocation", SYMBOLS)]


def engine_options(rebalance_threshold=0.0):
    if not 0 <= rebalance_threshold <= 0.05:
        raise ValueError("rebalance threshold must be an equity fraction in 0..0.05")
    return {**ETF_OPTIONS, "target_policy": {"min_delta_weight": rebalance_threshold}}


if __name__ == "__main__":
    import sys
    from examples.strategy_library._data import run_example
    run_example(sys.modules[__name__], SYMBOLS)
