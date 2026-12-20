"""A sample weights book: three textbook sleeves in three slots, a hedge and an interval cap (made-up data).

Trust it before a run names it (``PHOTONTEST_TRUSTED_COLUMN_MODULES=sample_book`` with this folder on the
import path); ``run_sample_book.py`` does both. A teaching example, not a recommended strategy.
"""
from __future__ import annotations

from photontest import tree as t

HEDGE = "IDX"


def trend(bars, lookback=60):
    """Close to close: equal weight in the symbols above their `lookback`-bar average (the index excluded)."""
    close = bars.C.drop(columns=[HEDGE], errors="ignore")
    up = close > close.rolling(lookback, min_periods=lookback // 2).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)


def day_reversal(bars, top=2):
    """Day: buy the `top` symbols that fell most today, held from the next open to the next close."""
    move = (bars.C / bars.C.shift(1) - 1).drop(columns=[HEDGE], errors="ignore")
    picked = move.rank(axis=1) <= top
    return picked.astype(float) / top


def overnight_strength(bars, top=2):
    """Overnight: hold the `top` symbols that closed nearest their high, from the close to the next open."""
    location = ((bars.C - bars.L) / (bars.H - bars.L)).drop(columns=[HEDGE], errors="ignore")
    picked = location.rank(axis=1, ascending=False) <= top
    return picked.astype(float) / top


SAMPLE_BOOK = t.column(t.book(
    t.node("trend", t.leaf(trend, warmup=60, lookback=60), slot="close_to_close", weight=0.6,
           overlays=[t.vol_target(0.10, lookback=20)]),
    t.node("day", t.leaf(day_reversal, warmup=1, top=2), slot="day", weight=0.3),
    t.node("night", t.leaf(overnight_strength, top=2), slot="overnight", weight=0.3),
    event_overlays=[t.hedge(HEDGE, lookback=60), t.interval_cap(overnight=1.0, day=1.2)],
))
