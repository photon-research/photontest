"""A weights book that trades during the day: at 09:35, then every 15 minutes until 11:15, and flat at 11:20.

    python examples/weight_books/opening_book.py      # runs the book, and writes opening_demo.csv for opening_book.rts

Made-up 5-minute bars of three symbols (a sine wave a day), so the results mean nothing. A teaching example, not a
recommended strategy. Guide: docs/guides/WEIGHT_BOOKS.md, "A part that trades during the day".
"""
from __future__ import annotations

from pathlib import Path

import photontest as pt
from photontest import tree as t
from photontest.data_sources.public_demo import intraday_demo

DAY = 78  # 5-minute bars in a session: a warm-up counts the bars of the run


@pt.column(warmup=2 * DAY)
def against_the_gap(bars, size=0.15):
    """Long what opened below yesterday's close, short what opened above it."""
    opened = bars.O.groupby(bars.O.index.normalize()).transform("first")
    close = bars.tf("1d", lambda day: day.C)  # the last finished day's close, on every row
    return (opened < close) * size - (opened > close) * size


@pt.column(warmup=30)
def quarter_trend(bars, lookback=8, weight=0.15):
    """Long above the average of the last `lookback` finished 15-minute closes."""
    return bars.tf("15m", lambda b: (b.C > b.C.rolling(lookback).mean()) * weight)


OPENING_BOOK = t.book(
    t.node("Opening", t.leaf(against_the_gap, size=0.15), t.leaf(quarter_trend, lookback=8),
           slot=t.times("09:35", "every 15m 09:45-11:15", flat="11:20")),
)


def main() -> None:
    bars = intraday_demo("2024-02-20", "2024-03-28")
    result = pt.run_backtest_advanced_fast(pt.weights("Core", OPENING_BOOK), bars, initial_capital=1_000_000,
                                           options={"timeframe": "5m", "calendar": "XNYS", "bar_label": "start",
                                                    "check_columns": True})
    print(pt.summary(result))
    print("fills", result["target"]["metrics"]["fill_count"])

    table = bars.reset_index()
    out = Path(__file__).with_name("opening_demo.csv")
    table.assign(date=table["date"].dt.strftime("%Y-%m-%d"), time=table["date"].dt.strftime("%H:%M")).rename(
        columns={"date": "Date", "time": "Time", "symbol": "Symbol", "O": "Open", "H": "High", "L": "Low", "C": "Close",
                 "V": "Volume"}).round(4).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
