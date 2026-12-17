"""Half-hour intraday momentum beyond a causal noise band (SPY / raw ES).

Rules:
1. At each minute, average absolute open-to-that-minute returns over 14 prior sessions.
2. Upper/lower anchors are max/min(open, previous close minus today's cash dividend).
3. At 10:00, 10:30, ..., 15:30 buy above both upper band and VWAP, short below both lower band and VWAP.
4. At those same checkpoints exit long below max(upper band,VWAP), short above min(lower band,VWAP).
5. Size to 2% daily volatility, cap both instruments at 4x, and flatten at the final minute close.

Source: Zarattini, Aziz and Barbon (2024), Beat the Market,
https://ssrn.com/abstract=4824172 . Shows completed 30-minute signals,
daily-to-intraday sizing, sampled trailing exits and session VWAP. VWAP uses
minute typical price (H+L+C)/3 times volume: an OHLCV proxy, not trade VWAP.
Signal at 09:59 close fills at 10:00 open; sampled stops also fill next open.
They are NOT intrabar touch stops. Final exit explicitly uses 15:59 close.
Quantity uses current allocation and entry price, not fixed prior-day AUM/open.
Exact paper sizing is blocked by native historical account-equity reads. This
is an explicitly approximate native example, not an exact paper replication.
The volatility estimate uses the last 14 available valid daily returns, avoiding
a 14-session blackout after an excluded session/roll. The roll session's own
previous-close anchor remains unavailable. ETF costs default to 0.25 bp per
side, including sampled exits; etf_cost_bps=1.0 is the stress row. For SPY,
supply a cash_dividend column repeated on every minute of each ex-date (zero
otherwise) for the authors' dividend-adjusted anchor; omitted means zero.
Adapt lookback_days and band_multiplier.
Supply your own data; run as `python -m`; no market data is bundled.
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


def prepare_data(data: pd.DataFrame, symbol: str = "SPY", *, lookback_days: int = 14,
                 band_multiplier: float = 1.0) -> pd.DataFrame:
    if lookback_days < 2 or not np.isfinite(band_multiplier) or band_multiplier <= 0:
        raise ValueError("Use lookback_days >= 2 and positive band_multiplier")
    frame = regular_sessions(data, symbol)
    day = frame.index.get_level_values("date").normalize()
    opening = frame.groupby(day)["O"].transform("first")
    move = (frame.C / opening - 1).abs()
    # One observation per minute per day. shift(1) excludes today's observation.
    sigma = move.groupby(frame.session_minute).transform(
        lambda x: x.shift(1).rolling(lookback_days, min_periods=lookback_days).mean())
    previous = frame.previous_session_close
    if "cash_dividend" in frame:
        dividend = frame.cash_dividend.astype(float)
        if (not np.isfinite(dividend).all() or (dividend < 0).any()
                or (dividend.groupby(day).nunique() != 1).any()):
            raise ValueError("cash_dividend must be finite, nonnegative and constant within each session")
        previous = previous - dividend
    frame["upper_band"] = np.maximum(opening, previous) * (1 + band_multiplier * sigma)
    frame["lower_band"] = np.minimum(opening, previous) * (1 - band_multiplier * sigma)
    volume = frame.V.groupby(day).cumsum()
    frame["session_vwap"] = (((frame.H + frame.L + frame.C) / 3 * frame.V).groupby(day).cumsum()
                              / volume.replace(0, np.nan))
    daily = frame.groupby(day).agg(close=("C", "last"), previous=("previous_session_close", "first"))
    daily_return = daily.close / daily.previous - 1
    # Fixed 14 prior close-to-close returns for sizing, independent of band grid.
    # A missing/rolled return removes that observation, not every subsequent
    # rolling window. Only returns known before this session can enter sizing.
    known_vol = daily_return.dropna().rolling(14, min_periods=14).std(ddof=1)
    vol = known_vol.reindex(daily.index).ffill().shift(1)
    cap = 4.0
    leverage = (0.02 / vol).clip(upper=cap)
    leverage = leverage.where(vol > 0, cap)
    leverage = leverage.where(vol.notna())
    frame["noise_leverage"] = day.map(leverage).to_numpy()
    # Aggregated close becomes readable only on its final constituent minute.
    half_hours = aggregate_minutes(frame, 30)
    completion = half_hours.index.get_level_values("date") + pd.Timedelta(minutes=29)
    close = pd.Series(half_hours.C.to_numpy(), index=completion)
    frame["checkpoint_close"] = frame.index.get_level_values("date").map(close).to_numpy()
    frame["noise_decision"] = ((frame.session_minute >= 29) & (frame.session_minute < 389)
                               & ((frame.session_minute + 1) % 30 == 0)).astype(float)
    return frame


def create_strategies(symbol: str = "SPY", *, etf_cost_bps: float = 0.25) -> list[AdvancedStrategy]:
    if not np.isfinite(etf_cost_bps) or etf_cost_bps < 0:
        raise ValueError("etf_cost_bps must be finite and nonnegative")
    commission = futures_commission(symbol)
    if commission is None:
        commission = f"FillValue * {etf_cost_bps} / 10000"
    return [AdvancedStrategy(
        name=f"NoiseBand_{symbol}_{side}", side=side, symbols=[symbol],
        entry_setup=f"noise_decision == 1 & noise_leverage > 0 & checkpoint_close {entry_cmp} {band} & checkpoint_close {entry_cmp} session_vwap",
        entry_time="next_open",
        exit_rule=f"noise_decision == 1 & checkpoint_close {exit_cmp} {stop}", exit_time="next_open",
        # A separate close-timed family keeps sampled exits at next open and EOD at close.
        exit_limit="if(flat_at_close == 1, C, nan)", exit_limit_time="this_close",
        max_positions=1, qty_type="percent", quantity=1.0, quantity_expr="noise_leverage",
        commission=commission,
    ) for side, band, entry_cmp, exit_cmp, stop in (
        ("long", "upper_band", ">", "<", "Max(upper_band, session_vwap)"),
        ("short", "lower_band", "<", ">", "Min(lower_band, session_vwap)"))]


def run_example(data: pd.DataFrame, symbol: str = "SPY", *, initial_capital: float = 1_000_000,
                lookback_days: int = 14, band_multiplier: float = 1.0,
                etf_cost_bps: float = 0.25):
    prepared = prepare_data(data, symbol, lookback_days=lookback_days, band_multiplier=band_multiplier)
    options = engine_options(symbol, leverage=4.0)
    # ETF costs are booked once in the commission formula at actual fill notional.
    for key in ("open_slip_bps", "close_slip_bps", "stop_slip_bps", "limit_slip_bps"):
        options[key] = 0.0
    return run_backtest(create_strategies(symbol, etf_cost_bps=etf_cost_bps), prepared, initial_capital, options=options)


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
    print_named_results(run_example(data, args.symbol), create_strategies(args.symbol), "Noise band")


if __name__ == "__main__":
    main()
