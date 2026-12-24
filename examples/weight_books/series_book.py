"""series_book.py: weights books whose leaves read dated series that are not symbols: a made-up volatility index
(SERIES_BOOK) and a made-up overnight move known before the open (PRE_OPEN_BOOK, run_pre_open_book.py).

The series has its own history from 2018, two years before the stocks start, so its 250-day z-score is ready on
the first bar. Name the series in the run options: ``series: {"VolIdx": {"path": "vol_index.parquet"}}``. Guide:
docs/guides/COLUMNS_AND_LEARN.md, "Dated series that are not symbols". A teaching example, not a recommended strategy.
"""
from __future__ import annotations

import pandas as pd

from photontest import tree as t


def calm_trend(bars, lookback=60, calm=1.0):
    """Equal weights in the stocks above their moving average, only while the index is calm (z-score below
    ``calm``)."""
    index = bars["VolIdx"]  # a pandas Series: its own rows before the first bar, then one value per bar row
    z = (index - index.rolling(250).mean()) / index.rolling(250).std()
    calm_now = (z.reindex(bars.C.index) < calm).astype(float)
    up = bars.C > bars.C.rolling(lookback, min_periods=lookback // 2).mean()
    weights = up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)
    return weights.mul(calm_now, axis=0)


SERIES_BOOK = t.book(
    t.node("calm", t.leaf(calm_trend, warmup=lambda lookback=60: lookback, inputs=("VolIdx",)),
           slot="close_to_close"),
)


def gap_day(bars, threshold=0.3):
    """Holds the stocks for the day (bought at the open, sold at the close) when an overnight move measured before
    the open (``Move``, in percent) is above ``threshold``; equal weights. A day without a move value buys nothing."""
    move = bars["Move"].reindex(bars.C.index)  # at: open: the value dated d sits on the row before d
    stocks = [symbol for symbol in bars.C.columns if symbol != "IDX"]
    out = pd.DataFrame(0.0, index=bars.C.index, columns=bars.C.columns)
    weight = (move > threshold).astype(float) / max(len(stocks), 1)
    for symbol in stocks:
        out[symbol] = weight
    return out


# A pre-open input: series: {"Move": {"path": ..., "at": "open", "stale": "missing"}}. Live, the deployment's
# schedule key pre_open_minutes sets the open event's decision time (the move is read as of it).
PRE_OPEN_BOOK = t.book(t.node("gap", t.leaf(gap_day, inputs=("Move",)), slot="day"))
