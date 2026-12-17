"""BTC/ETH daily trend with a capped realized-volatility target.

Rules:
1. Use complete Binance USD-M daily bars, labelled by their UTC opening date.
2. Long when close exceeds the midpoint of the *prior* 50-day high/low channel.
3. Target min(40% / (30-day sample std of daily returns * sqrt(365)), 50%).
4. Adjust each asset daily at the next open; otherwise target zero, long only.
5. Cap gross decision targets at 1x; charge 4.5 bp taker + 1 bp spread/side and funding.

Inspired by Moskowitz, Ooi & Pedersen (2012), Time Series Momentum,
https://doi.org/10.1016/j.jfineco.2011.11.003 . This is the brief's illustrative
channel rule, not a replication of that paper. Shows native target sizing,
fractional crypto positions, funding and a 24/7 calendar. Adapt the channel and
vol target with prepare_data(); keep the 30-day vol estimate and caps explicit.
Funding uses the engine's daily sum-rate times closing notional approximation,
not event-time mark prices. Never substitute zero for unavailable funding.

Run: python -m examples.strategy_library.crypto.trend_vol_target --start 2020-01-01 --end 2022-12-31
Users supply their own FlexData store; no market data is bundled.

E8b scales all target increases by one common factor at actual fill prices to
fit cash and exposure caps. Decision weights remain frozen-share targets; opening
marked weights may be smaller after gaps, costs, or the binding symbol cap.
Caps guard increasing legs; held positions and reductions may retain inherited
marked breaches. Costs, price drift and funding also move weights between
boundaries. This is not a continuously unlevered or venue-liquidation model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import (
    crypto_engine_options as engine_options,
    load_crypto_market_data as load_market_data,
)

DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT"]


def prepare_data(data: pd.DataFrame, channel_length: int = 50,
                 vol_target: float = 0.40) -> pd.DataFrame:
    """Add causal close-decision weights; calendar gaps do not become returns."""
    if channel_length < 1 or not 0 < vol_target:
        raise ValueError("channel_length and vol_target must be positive")
    parts = []
    for symbol in DEFAULT_SYMBOLS:
        bars = data.xs(symbol, level="symbol").sort_index().copy()
        calendar = pd.date_range(bars.index.min(), bars.index.max(), freq="D")
        daily = bars.reindex(calendar)
        midpoint = (daily.H.shift(1).rolling(channel_length).max()
                    + daily.L.shift(1).rolling(channel_length).min()) / 2
        vol = daily.C.pct_change(fill_method=None).rolling(30).std(ddof=1) * np.sqrt(365)
        # A constant-price window reaches the cap; an unavailable window is flat.
        weight = (vol_target / vol).clip(upper=0.50)
        daily["c1_weight"] = weight.where((daily.C > midpoint) & vol.notna(), 0.0)
        bars["c1_weight"] = daily.loc[bars.index, "c1_weight"]
        bars["symbol"] = symbol
        parts.append(bars.reset_index(names="date").set_index(["date", "symbol"]))
    return pd.concat(parts).sort_index()


def create_strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="CryptoTrendVolTarget", symbols=DEFAULT_SYMBOLS, side="long",
        position_mode="target", entry_setup="", exit_rule="",
        qty_type="weight", quantity_expr="c1_weight",
        entry_time="next_open", exit_time="next_open",
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2022-12-31")
    args = parser.parse_args()
    from photontest.engine.run import run_backtest

    warm = (pd.Timestamp(args.start) - pd.Timedelta(days=110)).strftime("%Y-%m-%d")
    data = prepare_data(load_market_data(DEFAULT_SYMBOLS, warm, args.end))
    data = data.loc[data.index.get_level_values("date") >= pd.Timestamp(args.start) - pd.Timedelta(days=1)]
    result = run_backtest(create_strategy(), data, initial_capital=100_000,
                          options=engine_options(DEFAULT_SYMBOLS))
    rows = result if isinstance(result, list) else [result]
    row = next(r for r in rows if r["strategy_name"] == "CryptoTrendVolTarget")
    print(f"Final equity: {row['equity_curve'][-1]:,.2f} USDT; "
          f"filled legs: {len(row['target']['fills'])}")


if __name__ == "__main__":
    main()
