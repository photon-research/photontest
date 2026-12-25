"""Four tiny weights books on the shipped demo data, for the reference pack (``photontest reference check``).

One symbol. DEMO_BOOK: 50 % held close to close while the close is above its 3-bar average, plus 30 % for the next day
after a down close. RISK_BOOK: the same average and a 90 % holding share the node by one over their volatility, and
trade at the end of each week. TIMES_BOOK runs on 5-minute bars: 60 % while the last finished 15-minute bar closed above
the one before, at 09:35 and from 09:45 to 10:00, flat at 10:15. NEXT_OPEN_BOOK: DEMO_BOOK's average, decided at the close and
traded at the next open, held at 8 % volatility. Teaching examples on made-up data, not recommended strategies.
"""
from __future__ import annotations

from photontest import tree as t


def above_average(bars, length=3):
    """0.5 while the close is above its `length`-bar average."""
    return (bars.C > bars.C.rolling(length).mean()).astype(float) * 0.5


def after_down_close(bars):
    """0.3 for the next day after a down close."""
    return (bars.C < bars.C.shift(1)).astype(float) * 0.3


def always(bars, size=0.9):
    """`size` on every symbol with a bar."""
    return bars.C.notna().astype(float) * size


def rising_quarters(bars, size=0.6):
    """`size` while the last finished 15-minute bar closed above the one before."""
    return bars.tf("15m", lambda b: (b.C > b.C.shift(1)) * size)


DEMO_BOOK = t.book(
    t.node("trend", t.leaf(above_average, warmup=3, length=3), slot="close_to_close"),
    t.node("dip", t.leaf(after_down_close, warmup=1), slot="day"),
)
RISK_BOOK = t.book(
    t.node("core", t.leaf(always, size=0.9), t.leaf(above_average, warmup=3, length=3), slot="close_to_close",
           combine=t.inverse_vol(5), overlays=[t.rebalance("week_end")]),
)
TIMES_BOOK = t.book(
    t.node("opening", t.leaf(rising_quarters, warmup=6, size=0.6),
           slot=t.times("09:35", "every 15m 09:45-10:00", flat="10:15")),
)
NEXT_OPEN_BOOK = t.book(
    t.node("trend", t.leaf(above_average, warmup=3, length=3), slot="next_open",
           overlays=[t.vol_target(0.08, lookback=5)]),
)
