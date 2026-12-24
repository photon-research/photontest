"""A sample weights book: three textbook sleeves in three slots, a hedge and an interval cap (made-up data).

``run_sample_book.py`` runs it. The leaves are marked ``@pt.column`` so a script's ``Node:`` sections can use them too
(``sample_book.rts``); a script, and a live deployment, read this module by name and need it trusted
(``PHOTONTEST_TRUSTED_COLUMN_MODULES=sample_book`` with this folder on the import path). A teaching example, not a
recommended strategy.
"""
from __future__ import annotations

import photontest as pt
from photontest import tree as t

HEDGE = "IDX"


@pt.column(warmup=lambda lookback=60: lookback)
def trend(bars, lookback=60):
    """Close to close: equal weight in the symbols above their `lookback`-bar average (the index excluded)."""
    close = bars.C.drop(columns=[HEDGE], errors="ignore")
    up = close > close.rolling(lookback, min_periods=lookback // 2).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)


@pt.column(warmup=1)
def day_reversal(bars, top=2):
    """Day: buy the `top` symbols that fell most today, held from the next open to the next close."""
    move = (bars.C / bars.C.shift(1) - 1).drop(columns=[HEDGE], errors="ignore")
    picked = move.rank(axis=1) <= top
    return picked.astype(float) / top


@pt.column
def overnight_strength(bars, top=2):
    """Overnight: hold the `top` symbols that closed nearest their high, from the close to the next open."""
    location = ((bars.C - bars.L) / (bars.H - bars.L)).drop(columns=[HEDGE], errors="ignore")
    picked = location.rank(axis=1, ascending=False) <= top
    return picked.astype(float) / top


SAMPLE_BOOK = t.book(
    t.node("trend", t.leaf(trend, lookback=60), slot="close_to_close", weight=0.6,
           overlays=[t.vol_target(0.10, lookback=20)]),
    t.node("day", t.leaf(day_reversal, top=2), slot="day", weight=0.3),
    t.node("night", t.leaf(overnight_strength, top=2), slot="overnight", weight=0.3),
    event_overlays=[t.hedge(HEDGE, lookback=60), t.interval_cap(overnight=1.0, day=1.2)],
)


def paper_book():
    """The sleeve for a live or paper deployment (``sample_book_paper.yaml``, ``portfolio_path:
    "sample_book:paper_book"``). It names the book, so the deployment can archive its module; set the book's
    parameters here."""
    return pt.weights("Core", "sample_book:SAMPLE_BOOK")
