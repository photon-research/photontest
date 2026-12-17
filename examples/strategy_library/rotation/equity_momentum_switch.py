"""Equity momentum switch, an ETF proxy (SPY/EFA/BIL signals, AGG fallback).

Rules:
1. At each last NYSE monthly close compute 12-month adjusted-close total returns.
2. If SPY beats BIL, hold the better of SPY/EFA (a tie chooses SPY).
3. Otherwise hold AGG; BIL is a signal reference, never a traded sleeve.
4. Submit target weights at that close; trade at the next session's open.
5. Hold quantities between clocks; no leverage, fully invested apart from costs.
Source: Antonacci (2014), https://www.optimalmomentum.com/global-equities-momentum/.
EFA is the brief's developed-market ETF proxy, not the full original ex-US index.
Features: native target weights, monthly clock, cross-asset comparison, fallback.
Adapt: supply complete common-date total-return-adjusted OHLC; change lookback
months or move both current and historical observations earlier by the same
offset NYSE sessions. Compare observations exactly that many calendar months apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from examples.strategy_library._data import (
    ETF_OPTIONS, clock, close_panel, target_frame, target_strategy)

SYMBOLS = ["SPY", "EFA", "BIL", "AGG"]
ENGINE_OPTIONS = dict(ETF_OPTIONS)


def prepare_data(data, lookback_months=12, rebalance_offset=0):
    if lookback_months < 1:
        raise ValueError("lookback_months must be positive")
    prices = close_panel(data, SYMBOLS)
    weights = pd.DataFrame(np.nan, index=prices.index, columns=SYMBOLS)
    decisions = prices.index[clock(prices.index, offset=rebalance_offset)]
    observations = prices.loc[decisions].copy()
    observations.index = observations.index.to_period("M")
    for date in decisions:
        previous_month = date.to_period("M") - lookback_months
        if previous_month not in observations.index:
            continue  # no matching monthly observation: remain in cash
        returns = prices.loc[date] / observations.loc[previous_month] - 1
        chosen = ("SPY" if returns.SPY >= returns.EFA else "EFA") if returns.SPY > returns.BIL else "AGG"
        weights.loc[date] = 0.0
        weights.loc[date, chosen] = 1.0
    return target_frame(data, weights)


def create_strategies():
    return [target_strategy("EquityMomentumSwitch", ["SPY", "EFA", "AGG"])]


if __name__ == "__main__":
    import sys
    from examples.strategy_library._data import run_example
    run_example(sys.modules[__name__], SYMBOLS)
