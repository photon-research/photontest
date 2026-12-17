"""First-candle opening range on QQQ or raw front-month NQ (research example).

Rules:
1. Use the first five minutes of the 09:30–16:00 New York session.
2. An up candle buys the next minute's open; a down candle sells short.
3. A doji does nothing; take at most one trade per session.
4. Stop at the opposite range edge, including on the entry bar.
5. Exit at the close of the 15:59 minute with explicit close execution.

Source: Zarattini and Aziz (2023), Can Day Trading Really Be Profitable?
https://ssrn.com/abstract=4416622 . This is the brief's unlevered direction
rule, not the paper's leveraged/risk-sized portfolio. Shows native stops,
session clocks, completed-bar aggregation and ETF versus futures economics.
Adapt opening_minutes and stop_fraction; supply your own minute OHLCV data.
ETF small-order costs default to 0.25 bp per side (including stops); use
etf_cost_bps=1.0 for the stress row. No licensed market data is bundled. Run with `python -m` and --help.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from examples.strategy_library._data import (
    POINT_VALUE, regular_sessions, aggregate_minutes, futures_commission, engine_options,
)

DEFAULT_SYMBOLS = ["QQQ", "NQ"]


def prepare_data(data: pd.DataFrame, symbol: str = "QQQ", *, opening_minutes: int = 5,
                 stop_fraction: float = 1.0) -> pd.DataFrame:
    if opening_minutes < 5 or opening_minutes > 30 or opening_minutes % 5:
        raise ValueError("opening_minutes must be a multiple of five in 5..30")
    if not np.isfinite(stop_fraction) or stop_fraction <= 0:
        raise ValueError("stop_fraction must be positive")
    frame = regular_sessions(data, symbol)
    periods = aggregate_minutes(frame, opening_minutes)
    first = periods.groupby(periods.index.get_level_values("date").normalize()).head(1)
    first.index = first.index.get_level_values("date").normalize()
    day = frame.index.get_level_values("date").normalize()
    direction = np.sign(first["C"] - first["O"])
    frame["orb_direction"] = day.map(direction).to_numpy()
    high, low = day.map(first["H"]).to_numpy(), day.map(first["L"]).to_numpy()
    known = frame["session_minute"] >= opening_minutes - 1
    frame["orb_direction"] = frame["orb_direction"].where(known, 0.0)
    frame["orb_long_stop"] = np.where(known, high - stop_fraction * (high - low), np.nan)
    frame["orb_short_stop"] = np.where(known, low + stop_fraction * (high - low), np.nan)
    frame["orb_decision"] = (frame["session_minute"] == opening_minutes - 1).astype(float)
    return frame


def create_strategies(symbol: str = "QQQ") -> list[AdvancedStrategy]:
    return [AdvancedStrategy(
        name=f"ORB_{symbol}_{side}", side=side, symbols=[symbol],
        entry_setup=f"orb_decision == 1 & orb_direction {comparison} 0",
        entry_time="next_open", exit_rule="flat_at_close == 1", exit_time="this_close",
        exit_stop=f"orb_{side}_stop", exit_stop_time="intraday",
        max_positions=1, qty_type="percent", quantity=1.0,
        commission=futures_commission(symbol),
    ) for side, comparison in (("long", ">"), ("short", "<"))]


def run_example(data: pd.DataFrame, symbol: str = "QQQ", *, initial_capital: float = 1_000_000,
                opening_minutes: int = 5, stop_fraction: float = 1.0,
                etf_cost_bps: float = 0.25):
    prepared = prepare_data(data, symbol, opening_minutes=opening_minutes, stop_fraction=stop_fraction)
    if not np.isfinite(etf_cost_bps) or etf_cost_bps < 0:
        raise ValueError("etf_cost_bps must be finite and nonnegative")
    options = engine_options(symbol)
    if symbol in ("SPY", "QQQ"):
        for key in ("open_slip_bps", "close_slip_bps", "stop_slip_bps", "limit_slip_bps"):
            options[key] = etf_cost_bps
    return run_backtest(create_strategies(symbol), prepared, initial_capital, options=options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=DEFAULT_SYMBOLS, default="QQQ")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    from photontest.data import load_flexdata
    from examples.strategy_library._common import print_named_results
    futures = args.symbol in ("ES", "NQ")
    data = load_flexdata([args.symbol], start=args.start, end=args.end, timeframe="1m",
                         market="futures" if futures else "equities", session="rth",
                         adjusted=False, include_contract=futures, sync=False, realtime=False)
    result = run_example(data, args.symbol)
    print_named_results(result, create_strategies(args.symbol), f"ORB {args.symbol}")


if __name__ == "__main__":
    main()
