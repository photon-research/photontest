"""Weekly momentum in the historical top-50 liquid Binance USD-M perps.

Rules:
1. Rank all observed USDT perps by the last 30 calendar days' mean quote volume.
2. Exclude stablecoin/index-like contracts; select the top 50 at each Sunday close.
3. Hold the five highest 28-day close returns, each at 1/5 of equity.
4. Only rebalance at Monday 00:00 UTC open, and only if BTC close > daily SMA(50).
5. Otherwise flatten on that Monday; pay 4.5 bp taker + 1 bp spread/side and funding.

Inspired by Liu, Tsyvinski & Wu (2022), Common Risk Factors in Cryptocurrency,
https://doi.org/10.1111/jofi.13119 . The brief defines this long-only illustration,
not the paper's factor portfolio. Shows point-in-time liquidity selection, native
target weights, Extern(BTCUSDT, ...) daily regime and 24/7 timing. Adapt lookback
and N via prepare_data(); never replace the historical panel with today's names.
Ties sort by symbol. A coin needs continuous volume/momentum history; fewer than
N eligible coins leave the unfilled slots in cash. Missing rows are never filled.
Source endings settle at their last close under the engine's historical-data rule;
this is a settlement proxy, not an executable delisting fill. Funding uses summed
daily rates at closing notional. Users supply data; none is bundled.

Run: python -m examples.strategy_library.crypto.xs_momentum_top5 --start 2020-01-01 --end 2022-12-31

E8b shares opening shortfalls across all selected increases at fill prices and
drops them at that boundary. The CLI retains only each contract's funded price
prefix before its first missing daily funding or calendar price row. No zero
rates are invented, and there is no re-entry after a funding gap. Endpoint settlement remains a
research proxy; these exclusions do not establish exact venue lifecycle data.

Requires E8b's common fill-price allocation scaling, E10's full-exit FIFO dust
handling, and E10b's reconciliation of shares with compensated FIFO quantities.
The fixed rule is unchanged by those engine corrections.

Status: weak, kept as a lesson in decay (2020-22 CAGR 206%, 2023-25 -35% a year with
an 88% drawdown); excluded from the preset catalog.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from examples.strategy_library._data import crypto_engine_options, load_crypto_market_data

# Fixed asset-type exclusions, not current venue membership or a liquidity list.
EXCLUDED_SYMBOLS = {
    "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT", "USDPUSDT", "DAIUSDT",
    "USDEUSDT", "USTCUSDT", "USTUSDT", "EURUSDT", "AEURUSDT",
    "DEFIUSDT", "BTCDOMUSDT", "BLUEBIRDUSDT",
}


def eligible_symbols(symbols) -> list[str]:
    return sorted(s for s in set(map(str, symbols))
                  if s.endswith("USDT") and "_" not in s and s not in EXCLUDED_SYMBOLS)


def prepare_data(data: pd.DataFrame, lookback_days: int = 28,
                 n_held: int = 5) -> pd.DataFrame:
    """Causal Sunday weights; NaN on other dates means hold existing shares."""
    if lookback_days < 1 or not 1 <= n_held <= 50:
        raise ValueError("lookback_days must be positive and n_held must be in 1..50")
    if "quote_volume" not in data:
        raise ValueError("Historical quote_volume is required; V * C is not a substitute")
    work = data.sort_index().copy()
    if "BTCUSDT" not in work.index.get_level_values("symbol"):
        raise ValueError("BTCUSDT daily history is required for the external regime")
    symbols = eligible_symbols(work.index.get_level_values("symbol"))
    work = work.loc[work.index.get_level_values("symbol").isin(symbols)].copy()
    calendar = pd.date_range(work.index.get_level_values("date").min(),
                             work.index.get_level_values("date").max(), freq="D")
    close = work.C.unstack("symbol").reindex(index=calendar, columns=symbols)
    volume = work.quote_volume.unstack("symbol").reindex(index=calendar, columns=symbols)
    liquidity = volume.rolling(30).mean()
    momentum = close / close.shift(lookback_days) - 1
    momentum = momentum.where(close.rolling(lookback_days + 1).count() == lookback_days + 1)
    weights = pd.DataFrame(np.nan, index=calendar, columns=symbols)
    for day in calendar[calendar.day_of_week == 6]:
        weights.loc[day] = 0.0
        # Columns are alphabetic; mergesort supplies a deterministic tie-break.
        top50 = liquidity.loc[day].dropna().sort_values(ascending=False, kind="mergesort").head(50).index
        topn = momentum.loc[day, sorted(top50)].dropna().sort_values(ascending=False, kind="mergesort").head(n_held).index
        weights.loc[day, topn] = 1.0 / n_held
    work["c2_weight"] = weights.stack(future_stack=True).reindex(work.index)
    work["c2_rebalance"] = work.index.get_level_values("date").day_of_week == 6
    risk_on = close.BTCUSDT > close.BTCUSDT.rolling(50).mean()
    work["c2_btc_risk_on"] = risk_on.reindex(work.index.get_level_values("date")).to_numpy()
    return work


def create_strategy(symbols: list[str]) -> AdvancedStrategy:
    return AdvancedStrategy(
        name="CryptoXSMomentumTop5", symbols=eligible_symbols(symbols), side="long",
        position_mode="target", entry_setup="", exit_rule="", qty_type="weight",
        quantity_expr="If(c2_rebalance, If(Extern(BTCUSDT, c2_btc_risk_on), c2_weight, 0), c2_weight)",
        entry_time="next_open", exit_time="next_open",
    )


def historical_symbols() -> list[str]:
    """Discover stored daily histories, retaining delisted contracts.

    This enumerates local files without a network or current-membership filter.
    """
    import photondata as fd
    return eligible_symbols(fd.symbols(source="binance", market="crypto", timeframe="1d"))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2022-12-31")
    args = parser.parse_args()
    from photontest.engine.run import run_backtest
    data = prepare_data(load_crypto_market_data(historical_symbols(), "2019-09-13", args.end,
                                         truncate_missing_funding=True))
    data = data.loc[data.index.get_level_values("date") >= pd.Timestamp(args.start) - pd.Timedelta(days=1)]
    symbols = data.index.get_level_values("symbol").unique().tolist()
    options = crypto_engine_options(symbols)
    options.update(max_symbol_exposure=1.0, market="crypto")
    result = run_backtest(create_strategy(symbols), data, initial_capital=100_000,
                          options=options)
    rows = result if isinstance(result, list) else [result]
    row = next(r for r in rows if r["strategy_name"] == "CryptoXSMomentumTop5")
    print(f"Final equity: {row['equity_curve'][-1]:,.2f} USDT; "
          f"filled legs: {len(row['target']['fills'])}")


if __name__ == "__main__":
    main()
