"""First-half-hour direction predicts the last half hour (SPY / raw ES).

Rules:
1. Read the return from the previous RTH close to the 09:59 minute close.
2. Keep its sign fixed after the first 30-minute candle completes at 10:00.
3. Buy at the 15:30 minute open if positive, short if negative; zero is flat.
4. Hold 100% equity notional, using whole futures contracts from $1,000,000.
5. Exit at the 15:59 minute close via an explicit close-execution order.

Source: Gao, Han, Li and Zhou (2018), Market Intraday Momentum,
https://ssrn.com/abstract=2440866 . Shows Daily(C) feeding minute orders,
native completed-candle aggregation and time-of-day rules. Adapt the first
window end (10:00–11:00) and entry (15:00–15:30); never tune on the holdout.
Futures roll-day signals and sessions following missing/incomplete sessions
are skipped: a different contract's close must not become an overnight return.
ETF small-order costs default to 0.25 bp per side; etf_cost_bps=1.0 is
the stress row. Own minute data is required; no vendor data ships. Run as `python -m`.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from examples.strategy_library._data import (
    regular_sessions, aggregate_minutes, engine_options, futures_commission,
)

DEFAULT_SYMBOLS = ["SPY", "ES"]


def prepare_data(data: pd.DataFrame, symbol: str = "SPY", *, first_window_end: int = 600,
                 entry_time: int = 930) -> pd.DataFrame:
    """Times are minutes from midnight ET, not HHMM: 600=10:00, 930=15:30."""
    if not 600 <= first_window_end <= 660 or not 900 <= entry_time <= 930:
        raise ValueError("Use first_window_end in 600..660 and entry_time in 900..930")
    frame = regular_sessions(data, symbol)
    window = first_window_end - 570
    candle = aggregate_minutes(frame, window)
    first = candle.groupby(candle.index.get_level_values("date").normalize()).head(1)
    first.index = first.index.get_level_values("date").normalize()
    day = frame.index.get_level_values("date").normalize()
    frame["first_window_close"] = day.map(first["C"]).to_numpy()
    frame["first_window_close"] = frame["first_window_close"].where(frame.session_minute >= window - 1)
    frame["momentum_decision"] = (frame.session_minute == entry_time - 570 - 1).astype(float)
    frame["previous_close_valid"] = frame.previous_session_close.notna().astype(float)
    return frame


def create_strategies(symbol: str = "SPY") -> list[AdvancedStrategy]:
    return [AdvancedStrategy(
        name=f"LastHalfHour_{symbol}_{side}", side=side, symbols=[symbol],
        entry_setup=f"momentum_decision == 1 & previous_close_valid == 1 & first_window_close {comparison} Daily(C)",
        entry_time="next_open", exit_rule="flat_at_close == 1", exit_time="this_close",
        max_positions=1, qty_type="percent", quantity=1.0,
        commission=futures_commission(symbol),
    ) for side, comparison in (("long", ">"), ("short", "<"))]


def run_example(data: pd.DataFrame, symbol: str = "SPY", *, initial_capital: float = 1_000_000,
                first_window_end: int = 600, entry_time: int = 930,
                etf_cost_bps: float = 0.25):
    prepared = prepare_data(data, symbol, first_window_end=first_window_end, entry_time=entry_time)
    if not np.isfinite(etf_cost_bps) or etf_cost_bps < 0:
        raise ValueError("etf_cost_bps must be finite and nonnegative")
    options = engine_options(symbol)
    if symbol in ("SPY", "QQQ"):
        for key in ("open_slip_bps", "close_slip_bps", "stop_slip_bps", "limit_slip_bps"):
            options[key] = etf_cost_bps
    return run_backtest(create_strategies(symbol), prepared, initial_capital, options=options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=DEFAULT_SYMBOLS, default="SPY")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    from photontest.data import load_flexdata
    from examples.strategy_library._common import print_named_results
    futures = args.symbol == "ES"
    data = load_flexdata([args.symbol], start=args.start, end=args.end, timeframe="1m",
                         market="futures" if futures else "equities", session="rth",
                         adjusted=False, include_contract=futures, sync=False, realtime=False)
    print_named_results(run_example(data, args.symbol), create_strategies(args.symbol), "Last half hour")


if __name__ == "__main__":
    main()
