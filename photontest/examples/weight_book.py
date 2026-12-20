"""A tiny weights book on the shipped demo data, for the reference pack (``photontest reference check``).

One symbol: 50 % held close to close while the close is above its 3-bar average, plus 30 % for the next day after a
down close. A teaching example on made-up data, not a recommended strategy.
"""
from __future__ import annotations

from photontest import tree as t


def above_average(bars, length=3):
    """0.5 while the close is above its `length`-bar average."""
    return (bars.C > bars.C.rolling(length).mean()).astype(float) * 0.5


def after_down_close(bars):
    """0.3 for the next day after a down close."""
    return (bars.C < bars.C.shift(1)).astype(float) * 0.3


DEMO_BOOK = t.column(t.book(
    t.node("trend", t.leaf(above_average, warmup=3, length=3), slot="close_to_close"),
    t.node("dip", t.leaf(after_down_close, warmup=1), slot="day"),
))
