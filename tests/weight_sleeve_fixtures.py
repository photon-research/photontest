"""Weights books with fixed weights for the sleeve tests (tests/test_weight_sleeve.py).

Trusted through ``PHOTONTEST_TRUSTED_COLUMN_MODULES=tests.weight_sleeve_fixtures``.
"""
from __future__ import annotations

import pandas as pd

import photontest as pt
from photontest import tree as t


def fixed(bars, symbol="AAA", size=0.5):
    """``size`` on ``symbol`` every row (0 elsewhere)."""
    return pd.DataFrame({symbol: size}, index=bars.C.index)


def everywhere(bars, size=0.4):
    """``size`` on every symbol with a bar."""
    return bars.C.notna().astype(float) * size


def peek(bars):
    """A planted look-ahead: long AAA when tomorrow's close is higher."""
    return (bars.C.shift(-1) > bars.C).astype(float)


def open_leak(bars):
    """A day weight that reads the open it trades at (row t+1's open on row t)."""
    return (bars.O.shift(-1) > bars.C).astype(float) * 0.5


HOLD = t.column(t.book(t.node("hold", t.leaf(fixed, size=0.5), slot="close_to_close")))
HOLD_BOTH = t.column(t.book(t.node("hold", t.leaf(everywhere, size=0.4), slot="close_to_close")))
SLOTS = t.column(t.book(
    t.node("hold", t.leaf(fixed, size=0.5), slot="close_to_close"),
    t.node("night", t.leaf(fixed, size=0.3), slot="overnight"),
    t.node("gap", t.leaf(fixed, size=0.2), slot="day"),
))
NETTED = t.column(t.book(
    t.node("night", t.leaf(fixed, size=0.3), slot="overnight"),
    t.node("gap", t.leaf(fixed, size=0.3), slot="day"),
))
LEVERED = t.column(t.book(t.node("hold", t.leaf(fixed, size=1.5), slot="close_to_close")))
HEDGED = t.column(t.book(t.node("hold", t.leaf(fixed, symbol="BBB", size=1.0), slot="close_to_close"),
                         event_overlays=[t.hedge("AAA", lookback=5)]))
PEEK = t.column(t.book(t.node("peek", t.leaf(peek), slot="close_to_close")))
OPEN_LEAK = t.column(t.book(t.node("gap", t.leaf(open_leak), slot="day")))


@pt.column("v")
def plain_column(bars):
    return bars.C
