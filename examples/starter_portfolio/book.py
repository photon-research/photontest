"""Starter portfolio: five sleeves, one shared cash account, nothing optimised.

Rules:
1. R2 (25%): five equal ETF slots above their 10-month SMA; rebalance next open.
2. A1 (20%): QQQ IBS < .2 enters; a close above the prior high exits; next open.
3. C1 (10%): a spot bitcoin ETF held only above its 200-day SMA; next open.
4. A2 (20%): GLD held only above its 200-day SMA; next open. Same rule as C1.
5. S2 (25%, optional): PIT S&P 500, 12-1 momentum, top ten, only while SPY>SMA200.
6. One cash account; admission caps 100% gross, 40% per symbol; no borrowing.
Sources: Faber (2007), Pagonidis IBS (2013/2014), Jegadeesh and Titman (1993);
see each imported sleeve's docstring for its own reading and adaptations.
Features: native target weights beside ordinary sleeves, strategy capital,
shared cash, account/symbol caps, a symbol-agnostic rule reused on two assets.
Adapt: supply adjusted daily OHLCV, then vary only the book weights. Default
weights are round choices fixed before any result was seen, never optimised.

Two sleeves carry explicit limits, and they are limits of the data, not of the
rules. The crypto ETF has existed only since 2024, so before that its weight
simply holds cash. The stock sleeve needs point-in-time membership whose
coverage is near-complete only from 2019; supply `pit_member` and stock symbols
to switch it on, or leave them out and its weight holds cash too.

Timing contract for every sleeve: signals are read at a session's close and
every order fills at the next session's open. The frozen A1 recipe normally
enters and exits on the signal bar's own close; this book moves it to the next
open, because a close-based signal filled at that same close is flattering in a
direction you cannot trade, and because a next-open order is one a reader can
actually place.
"""
from __future__ import annotations

import pandas as pd

from examples.starter_portfolio import crypto_etf_trend as c1
from examples.strategy_library._data import ETF_OPTIONS
from examples.strategy_library.rotation import global_trend_allocation as r2
from examples.strategy_library.single_asset import ibs_mean_reversion as a1
from examples.strategy_library.single_asset import trend_filter as a2
from examples.strategy_library.stocks import stock_monthly_momentum as s2

CORE_SYMBOLS = list(r2.SYMBOLS)
DIP_SYMBOL = "QQQ"
GOLD_SYMBOL = "GLD"
CRYPTO_SYMBOL = "IBIT"
ETF_SYMBOLS = [*CORE_SYMBOLS, DIP_SYMBOL, GOLD_SYMBOL, CRYPTO_SYMBOL]
WEIGHTS = {"rotation": .25, "dip": .20, "gold": .20, "crypto": .10, "stocks": .25}
# `size` scales what every sleeve actually trades. At 1.0 the shares sum to one
# and the book is a cash account that is roughly 40% invested on an average day,
# because a sleeve sitting in cash leaves its share idle. At 2.0 the shares sum
# to 150%, one sleeve can use the pool while the others are flat, and the book
# needs a margin account to let overlap days through. Both are supported; the
# multiplier is the only number that changes.
DEFAULT_SIZE = 1.0
SYMBOL_CAP = .40        # per symbol, scaled by `size` alongside the sleeves
MARGIN_RATE = .06       # charged on the borrowed balance; idle cash earns nothing


def prepare_data(data, *, stock_symbols=()):
    """Run each frozen sleeve's own builder on its own symbol panel, then merge.

    The dip and trend sleeves both publish a column named `b2_exit`, with
    different formulas. Their symbol sets are disjoint, so one column can carry
    both, but a mistake here would silently overwrite one sleeve's exit signal
    with another's. `assert_signals_owned` refuses to let that pass.
    """
    result = data.sort_index().copy()
    symbols = result.index.get_level_values("symbol")
    present = set(symbols.unique())

    core = r2.prepare_data(result.loc[symbols.isin(CORE_SYMBOLS)])
    result["b2_target"] = core["b2_target"].reindex(result.index)

    dip = a1.prepare_data(result.loc[symbols == DIP_SYMBOL])
    result["b2_ibs"] = dip["b2_ibs"].reindex(result.index)
    dip_exit = dip["b2_exit"].reindex(result.index)

    trend_symbols = [s for s in (GOLD_SYMBOL, CRYPTO_SYMBOL) if s in present]
    if trend_symbols:
        trend = a2.prepare_data(result.loc[symbols.isin(trend_symbols)])
        result["b2_entry"] = trend["b2_entry"].reindex(result.index)
        trend_exit = trend["b2_exit"].reindex(result.index)
        result["b2_exit"] = dip_exit.where(trend_exit.isna(), trend_exit)
    else:
        result["b2_entry"] = float("nan")
        result["b2_exit"] = dip_exit

    stock_symbols = [s for s in stock_symbols if s in present]
    if stock_symbols:
        if "pit_member" not in result:
            raise ValueError("stock sleeve requires point-in-time pit_member bars")
        panel = result.loc[symbols.isin([*stock_symbols, "SPY"])]
        prepared = s2.prepare_data(panel[["O", "H", "L", "C", "V"]])
        result["momentum_12_1"] = prepared["momentum_12_1"].reindex(result.index)
        # The Rust core refuses categorical/bool inputs, so the regime flag is
        # carried as 0.0/1.0 floats. Same values, supported dtype.
        result["spy_ready"] = (prepared["spy_ready"].reindex(result.index)
                               .fillna(False).astype(float))
        result["pit_member"] = result["pit_member"].fillna(False).astype(bool)
    else:
        result["momentum_12_1"] = float("nan")
        result["spy_ready"] = 0.0
        result["pit_member"] = False
    # ETF sleeves are never stock-sleeve candidates, whatever the caller sent.
    result.loc[symbols.isin([*ETF_SYMBOLS, "SPY"]), "pit_member"] = False
    assert_signals_owned(result, stock_symbols)
    return result


SIGNAL_OWNERS = {
    "b2_target": set(CORE_SYMBOLS),
    "b2_ibs": {DIP_SYMBOL},
    "b2_entry": {GOLD_SYMBOL, CRYPTO_SYMBOL},
    "b2_exit": {DIP_SYMBOL, GOLD_SYMBOL, CRYPTO_SYMBOL},
}


def assert_signals_owned(data, stock_symbols=()):
    """Refuse to run if a signal column leaked onto a symbol that does not own it."""
    symbols = data.index.get_level_values("symbol")
    for column, owners in SIGNAL_OWNERS.items():
        stray = sorted(set(symbols[data[column].notna() & ~symbols.isin(owners)]))
        if stray:
            raise ValueError(f"{column} is non-null on non-owner symbols: {stray[:8]}")
    allowed = set(stock_symbols) | {"SPY"}
    stray = sorted(set(symbols[data["momentum_12_1"].notna() & ~symbols.isin(allowed)]))
    if stray:
        raise ValueError(f"momentum_12_1 is non-null on non-stock symbols: {stray[:8]}")


def create_strategies(stock_symbols=(), *, weights=None, size=DEFAULT_SIZE):
    """Sleeve weights are sizing bases read off account equity, not isolated P&L.

    A sleeve whose weight is zero, or whose instrument the caller did not
    supply, is not built at all: its share of the account simply holds cash.
    That is deliberate. Redistributing an absent sleeve's weight across the
    sleeves that happened to work would quietly flatter the book.
    """
    w = dict(WEIGHTS if weights is None else weights)
    if abs(sum(w.values()) - 1.0) > 1e-9 or any(x < 0 for x in w.values()):
        raise ValueError("sleeve weights must be nonnegative and sum to one")
    if size <= 0:
        raise ValueError("size must be positive")
    stocks = list(stock_symbols)
    if set(stocks).intersection(ETF_SYMBOLS):
        raise ValueError("stock symbols must be disjoint from the ETF sleeves")

    # `allocation` is reporting capital and the engine requires it to sum to at
    # most 1.0; for a target sleeve it is also the base its weights apply to.
    # `allocation_scale` is what sizes an ordinary sleeve's orders. So `size`
    # scales the target sleeve's allocation and the ordinary sleeves' scales,
    # and the ordinary reporting allocations are normalised into the room left.
    strategies = []
    rotation_alloc = min(.95, w["rotation"] * size)
    if w["rotation"]:
        core = r2.create_strategies()[0]
        core.allocation = rotation_alloc  # Native targets: a fifth of this base each.
        strategies.append(core)

    dip = a1.create_strategy(DIP_SYMBOL)
    # Next-open fills: a close-based signal must not be filled at that close.
    dip.entry_time = dip.exit_time = "next_open"
    ordinary = [(dip, w["dip"]),
                (a2.create_strategy(GOLD_SYMBOL), w["gold"]),
                (c1.create_strategy(CRYPTO_SYMBOL), w["crypto"])]
    if stocks and w["stocks"]:
        ordinary.append((s2.create_strategy(stocks), w["stocks"]))
    live = [(st, weight) for st, weight in ordinary if weight]
    base_sum = sum(weight for _, weight in live) or 1.0
    room = max(0.0, 1.0 - rotation_alloc)
    for strategy, weight in live:
        strategy.allocation = weight / base_sum * room  # Reporting capital only.
        strategy.allocation_basis = "combined"
        strategy.allocation_scale = weight * size  # Orders: equity times this.
        strategies.append(strategy)
    return strategies


def engine_options(data, *, size=DEFAULT_SIZE, gross_cap=None, margin_rate=MARGIN_RATE):
    """Admission caps and, above 100% gross, a margin account that pays to borrow.

    The per-symbol cap scales with `size` for the same reason the sleeves do: a
    sleeve asked to hold 40% of equity under a 40% per-symbol cap has half its
    entries refused whenever the price moves between signal and fill.
    """
    cap = gross_cap if gross_cap is not None else max(1.0, round(size, 2))
    options = {**ETF_OPTIONS, "use_combined_equity": True,
               "exposure_mode": "weight", "max_gross_exposure": cap,
               "max_symbol_exposure": SYMBOL_CAP * size,
               "instrument_metadata_by_symbol": {
                   s: {"price_currency": "USD", "point_value": 1.0}
                   for s in data.index.get_level_values("symbol").unique()}}
    if cap > 1.0:
        # The Rust core refuses leverage under its default sequential selector
        # but runs the identical book under the realtest selector.
        options.update({"account_model": "usd_margin_equities", "account_type": "margin",
                        "enable_leverage": True, "max_leverage": cap,
                        "selector_mode": "realtest",
                        "account_interest_model": "balances_v1",
                        "margin_interest_rate_annual": margin_rate,
                        "cash_interest_rate_annual": 0.0})
    return options


if __name__ == "__main__":
    import argparse

    from photontest.engine.run import run_backtest
    from photontest.metrics.reporting import calculate_metrics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", help="User-supplied adjusted daily OHLCV")
    parser.add_argument("--start", help="First session to trade; earlier bars warm up")
    parser.add_argument("--size", type=float, default=DEFAULT_SIZE,
                        help="Sleeve size multiplier; 2.0 doubles every sleeve and "
                             "allows gross exposure above 100%% on a margin account")
    parser.add_argument("--gross-cap", type=float, default=None,
                        help="Maximum gross exposure; defaults to the size multiplier")
    args = parser.parse_args()
    bars = pd.read_parquet(args.parquet)
    stocks = []
    if "pit_member" in bars:
        member = bars.loc[bars.pit_member.astype(bool)]
        stocks = [s for s in member.index.get_level_values("symbol").unique()
                  if s not in ETF_SYMBOLS and s != "SPY"]
    options = engine_options(bars, size=args.size, gross_cap=args.gross_cap)
    if args.start:
        options["analysis_start"] = args.start
    results = run_backtest(create_strategies(stocks, size=args.size),
                           prepare_data(bars, stock_symbols=stocks),
                           initial_capital=1_000_000, options=options)
    print(calculate_metrics(results[-1]))
