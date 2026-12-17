"""SPY/TLT weekly relative-momentum tilt (brief-defined adaptation).

Rules:
1. At Friday's completed close compare SPY and TLT 60-session simple returns.
2. Target 75% SPY when SPY's return is strictly greater; otherwise 25% SPY.
3. TLT receives the remainder; equality favors TLT, not an all-cash fallback.
4. Fill next session open and hold quantities between Fridays; skip holiday Fridays.
5. Long only, no leverage; native whole-share/cash clipping leaves residual cash.
Source: Antonacci's relative-momentum principle, https://www.optimalmomentum.com/
The 60-day weekly 75/25 rule is the brief's illustration, not Antonacci's GEM.
Features: sparse weekly target decisions, cross-symbol returns, next-open fills.
Adapt: lookback_days and tilt (winning SPY weight, 0.60..0.90); no absolute gate.
Costs: 1 bp per side using B2's adverse execution-price convention.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import ETF_OPTIONS
from examples.strategy_library._data import positive_close_panel as close_panel

SYMBOLS = ["SPY", "TLT"]
ENGINE_OPTIONS = {**ETF_OPTIONS, "instrument_metadata_by_symbol": {
    symbol: {"price_currency": "USD", "point_value": 1.0} for symbol in SYMBOLS}}


def prepare_data(data, lookback_days=60, tilt=0.75):
    if not isinstance(lookback_days, int) or lookback_days < 1 or not 0.5 <= tilt <= 1:
        raise ValueError("Use positive integer lookback_days and tilt in 0.5..1")
    prices = close_panel(data, SYMBOLS)
    returns = prices / prices.shift(lookback_days) - 1
    valid = returns.notna().all(axis=1) & (prices.index.day_of_week == 4)
    stock_weight = pd.Series(np.where(returns.SPY > returns.TLT, tilt, 1-tilt),
                             index=prices.index)
    weights = pd.DataFrame({"SPY": stock_weight, "TLT": 1-stock_weight})
    weights.loc[~valid] = np.nan  # NaN targets hold existing quantities.
    result = data.loc[(slice(None), SYMBOLS), :].sort_index().copy()
    result["b6_weight"] = weights.rename_axis(columns="symbol").stack(future_stack=True)
    return result


def create_strategy():
    return AdvancedStrategy(name="SPYTLTMomentumTilt", symbols=SYMBOLS, side="long",
        position_mode="target", entry_setup="", exit_rule="", qty_type="weight",
        quantity_expr="b6_weight", entry_time="next_open", exit_time="next_open")


if __name__ == "__main__":
    import argparse
    from photontest.engine.run import run_backtest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", help="User-supplied (date,symbol) OHLCV parquet")
    args = parser.parse_args()
    result = run_backtest([create_strategy()], prepare_data(pd.read_parquet(args.parquet)),
                          initial_capital=1_000_000, options=ENGINE_OPTIONS)
    account = result[-1] if isinstance(result, list) else result
    print(f"Target fills: {len(account['target']['fills'])}; "
          f"final equity: ${account['final_equity']:,.2f}")
