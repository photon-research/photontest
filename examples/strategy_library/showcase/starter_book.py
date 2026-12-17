"""Starter book: two ETF sleeves for global trend and QQQ dip buying.

Rules:
1. R2 (40%): five equal ETF slots above their 10-month SMA; rebalance next open.
2. A1 (30%): QQQ IBS < .2 buys this close; C > prior H exits this close.
3. One cash account; admission caps 100% gross and 40% per symbol.
Sources: Faber (2007) and Pagonidis IBS (2013/2014);
see the imported sleeve docstrings for their source readings and adaptations.
Features: native target weights, strategy capital, MaxPositions, shared cash,
and account/symbol caps. Market moves can exceed admission
caps between decisions; these controls do not continuously liquidate positions.
Adapt: supply adjusted daily OHLCV for the six ETFs, then vary only book weights.
Default weights are round choices fixed before evaluation, never optimized.
"""
from __future__ import annotations

import pandas as pd
from examples.strategy_library.rotation import global_trend_allocation as r2
from examples.strategy_library.single_asset import ibs_mean_reversion as a1
from examples.strategy_library._data import ETF_OPTIONS

CORE_SYMBOLS = list(r2.SYMBOLS)
ETF_SYMBOLS = [*CORE_SYMBOLS, "QQQ"]


def prepare_data(data):
    """Reuse frozen signal builders on their own symbol panels; no price padding."""
    result = data.sort_index().copy()
    symbols = result.index.get_level_values("symbol")
    core = r2.prepare_data(result.loc[symbols.isin(CORE_SYMBOLS)])
    dip = a1.prepare_data(result.loc[symbols == "QQQ"])
    result["b2_target"] = core["b2_target"].reindex(result.index)
    for column in ("b2_ibs", "b2_exit"):
        result[column] = dip[column].reindex(result.index)
    return result


def create_strategies(*, r2_weight=.40, a1_weight=.30):
    """Book weights size each sleeve from account equity, not isolated P&L."""
    if not (r2_weight > 0 and a1_weight > 0 and r2_weight + a1_weight <= 1):
        raise ValueError("sleeve weights must be positive and sum to at most one")
    core = r2.create_strategies()[0]
    core.allocation = r2_weight  # Native targets: .20 of this account-equity base.
    etf = a1.create_strategy()
    etf.allocation = a1_weight  # Initial reporting capital; cash stays shared.
    etf.allocation_basis = "combined"
    etf.allocation_scale = a1_weight  # Orders: account equity times sleeve weight.
    return [core, etf]


def engine_options(data):
    """Cash-equities account plus universal aggregate QQQ/symbol and gross caps."""
    return {**ETF_OPTIONS, "use_combined_equity": True,
            "exposure_mode": "weight", "max_gross_exposure": 1.0,
            "max_symbol_exposure": .40,  # Across all sleeves, including any QQQ.
            "instrument_metadata_by_symbol": {
                s: {"price_currency": "USD", "point_value": 1.0}
                for s in data.index.get_level_values("symbol").unique()}}


if __name__ == "__main__":
    import argparse
    from photontest.engine.run import run_backtest
    from photontest.metrics.reporting import calculate_metrics
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", help="User-supplied adjusted ETF OHLCV")
    args = parser.parse_args()
    bars = pd.read_parquet(args.parquet)
    results = run_backtest(create_strategies(), prepare_data(bars),
                           initial_capital=1_000_000, options={**engine_options(bars), "core": "rust_only"})
    print(calculate_metrics(results[-1]))
