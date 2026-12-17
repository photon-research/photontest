"""QQQ/TLT ratio regime switch (BuildAlpha futures-rule adaptation).

Rules:
1. At each close compare QQQ/TLT with SMA(10, QQQ)/SMA(10, TLT).
2. Target 100% QQQ when the price ratio is strictly below the average ratio.
3. Otherwise target 100% TLT, including equality; wait for complete warmup.
4. Decide using today's completed close; fill at the next session open.
5. Long only, no leverage; native whole-share/cash clipping leaves residual cash.
Source: BuildAlpha, Market Regime Switching Models, Free Friday #16,
https://www.buildalpha.com/free-friday-16-market-regime-switching-models/
The source uses ES/10-year Note futures and <=; this brief uses QQQ/TLT and <.
Features: aligned cross-symbol signals, native target weights, next-open fills.
Adapt: vary ma_days (5..20) and ma_type (SMA/EMA); EMA uses span=ma_days,
adjust=False and ma_days warmup. Prices and parquet are supplied by the user.
Costs: 1 bp per side using B2's adverse execution-price convention.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import ETF_OPTIONS, positive_close_panel as close_panel

SYMBOLS = ["QQQ", "TLT"]
ENGINE_OPTIONS = {**ETF_OPTIONS, "instrument_metadata_by_symbol": {
    symbol: {"price_currency": "USD", "point_value": 1.0} for symbol in SYMBOLS}}


def prepare_data(data, ma_days=10, ma_type="SMA"):
    if not isinstance(ma_days, int) or ma_days < 1 or ma_type not in ("SMA", "EMA"):
        raise ValueError("Use a positive integer ma_days and ma_type SMA or EMA")
    prices = close_panel(data, SYMBOLS)
    average = (prices.rolling(ma_days).mean() if ma_type == "SMA" else
               prices.ewm(span=ma_days, adjust=False, min_periods=ma_days).mean())
    valid = average.notna().all(axis=1)
    risk_on = prices.QQQ / prices.TLT < average.QQQ / average.TLT
    weights = pd.DataFrame({"QQQ": risk_on.astype(float),
                            "TLT": (~risk_on).astype(float)}, index=prices.index)
    weights.loc[~valid] = np.nan
    result = data.loc[(slice(None), SYMBOLS), :].sort_index().copy()
    result["b6_weight"] = weights.rename_axis(columns="symbol").stack(future_stack=True)
    return result


def create_strategy():
    return AdvancedStrategy(name="QQQTLTRatioSwitch", symbols=SYMBOLS, side="long",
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
