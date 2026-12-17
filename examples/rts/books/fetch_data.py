"""Fetch adjusted Yahoo daily bars for the PhotonTest example books."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

BOOKS = {
    "starter": ("SPY", "QQQ", "EFA", "IEF", "VNQ", "DBC"),
    "core_satellite": ("SPY", "IEF", "XLK", "XLY", "XLV", "XLP", "XLU", "XLI"),
    "complete_demo": ("SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "BIL"),
    "demo_long": ("SPY", "QQQ", "IWM", "GLD", "TLT"),
    "rotation_demo": ("SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "BIL"),
}
TREND_ETFS = ("SPY", "EFA", "IEF", "VNQ", "DBC")


def fetch(symbols, output, through=None):
    import yfinance as yf

    yf.set_tz_cache_location(str(output / ".yahoo-cache"))
    now = pd.Timestamp.now(tz="UTC")
    last = now.tz_convert("America/New_York").date()
    if through:
        last = min(last, pd.Timestamp(through).date())
    start = "1993-01-01"
    schedule = mcal.get_calendar("NYSE").schedule(start, last)
    sessions = schedule.index[schedule.market_close < now]
    end = (sessions[-1] + pd.Timedelta(days=1)).date().isoformat()
    raw = yf.download(list(symbols), start=start, end=end, interval="1d", auto_adjust=False,
                      group_by="ticker", ignore_tz=True, keepna=True, progress=False, threads=False)
    adjusted = {}
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    # Yahoo leaves the newest close empty for hours after the bell: end at the last session every symbol completed
    # (at most three sessions back; an older gap still fails below).
    for _ in range(3):
        if all(np.isfinite(raw[symbol][fields].reindex([sessions[-1]]).to_numpy(dtype=float)).all() for symbol in symbols):
            break
        sessions = sessions[:-1]
    for symbol in symbols:
        frame = raw[symbol][fields].dropna(how="all").loc[:sessions[-1]]
        if frame.empty or frame.index.has_duplicates:
            raise ValueError(f"Yahoo returned empty or duplicate bars for {symbol}")
        expected = sessions[sessions >= frame.index[0]]
        if not frame.index.equals(expected):
            missing = expected.difference(frame.index)
            extra = frame.index.difference(expected)
            raise ValueError(f"{symbol}: missing sessions {list(missing[:5])}, extra {list(extra[:5])}")
        if not np.isfinite(frame).all().all() or (frame[fields[:-1]] <= 0).any().any() or (frame.Volume < 0).any():
            raise ValueError(f"{symbol}: invalid prices or volume")
        prices = frame[fields[:4]].mul(frame["Adj Close"] / frame.Close, axis=0)
        prices.columns = list("OHLC")
        adjusted[symbol] = prices.assign(V=frame.Volume)
    return adjusted


def book_panel(adjusted, symbols):
    first = max(adjusted[symbol].index[0] for symbol in symbols)
    return pd.concat({symbol: adjusted[symbol].loc[first:] for symbol in symbols},
                     names=["symbol", "date"]).swaplevel().sort_index()


def prepare_starter(panel):
    """Prepare the month-end targets for the trend ETFs."""
    dates = panel.index.get_level_values("date")
    symbols = panel.index.get_level_values("symbol")
    prices = panel.loc[symbols.isin(TREND_ETFS), "C"].unstack("symbol").loc[:, list(TREND_ETFS)]
    if prices.isna().any().any() or not prices.index.equals(dates.unique()):
        raise ValueError("The Starter Book needs complete bars for all five trend ETFs")
    first, last = prices.index[[0, -1]]
    calendar = mcal.get_calendar("NYSE").valid_days(first, last + pd.offsets.MonthEnd(0))
    sessions = calendar.tz_localize(None)
    month_ends = sessions.to_series().groupby(sessions.to_period("M")).last()
    monthly = prices.loc[prices.index.isin(month_ends)]
    average = monthly.rolling(10).mean()
    targets = (8.0 * (monthly > average)).where(average.notna())
    return panel.assign(trend_target=targets.stack(future_stack=True).reindex(panel.index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--through", help="Last date to request, inclusive")
    parser.add_argument("--book", choices=[*BOOKS, "all"], default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    books = BOOKS if args.book == "all" else {args.book: BOOKS[args.book]}
    symbols = dict.fromkeys(symbol for group in books.values() for symbol in group)
    adjusted = fetch(symbols, args.output, args.through)
    for book, group in books.items():
        panel = book_panel(adjusted, group)
        if book == "starter":
            panel = prepare_starter(panel)
        path = args.output / f"{book}.parquet"
        panel.to_parquet(path)
        dates = panel.index.get_level_values("date")
        print(f"{path}: {dates.min().date()} to {dates.max().date()}, {len(group)} symbols", flush=True)


if __name__ == "__main__":
    main()
