"""Leaves, a user overlay and Python twins for the ``Node:`` section tests (tests/test_rts_nodes.py).

Trusted through ``PHOTONTEST_TRUSTED_COLUMN_MODULES=tests.rts_node_fixtures``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import photontest as pt
from photontest import tree as t
from photontest.tree._library import vol_target as reexported  # a function of another module (no block here)


@pt.column
def fixed(bars, symbol="AAA", size=0.5):
    """``size`` on ``symbol`` every row (0 elsewhere)."""
    return pd.DataFrame({symbol: size}, index=bars.C.index)


@pt.column
def everywhere(bars, size=0.4):
    """``size`` on every symbol with a bar."""
    return bars.C.notna().astype(float) * size


@pt.column(warmup=lambda lookback=3: lookback)
def momentum(bars, lookback=3):
    """0.5 long where the close is above the close ``lookback`` bars back, else 0.5 short."""
    up = bars.C > bars.C.shift(lookback)
    return up.astype(float) - 0.5


@pt.column(warmup=lambda lookback: lookback)
def slow(bars, lookback=2):
    """``momentum`` whose warm-up function has no default: the leaf's default fills it."""
    return momentum(bars, lookback)


class Scaler:
    """A class of this module (callable, but no block)."""

    def __init__(self, *args, **kwargs):
        pass


@pt.column
def peek(bars):
    """A planted look-ahead: long AAA when tomorrow's close is higher."""
    return (bars.C.shift(-1) > bars.C).astype(float)


@pt.column(["a", "b"])
def two_outputs(bars):
    return {"a": bars.C * 0, "b": bars.C * 0}


def _scale(weights, returns, bars, factor=1.0):
    return weights * factor


#: A user node overlay (``Block("tests.rts_node_fixtures:SCALE", factor = ...)``).
SCALE = t.overlay(_scale, factor=1.0, name="scale")

SLOTS = t.column(t.book(
    t.node("Hold", t.leaf(fixed, size=0.5), slot="close_to_close"),
    t.node("Night", t.leaf(fixed, size=0.3), slot="overnight", weight=0.5),
    t.node("Gap", t.leaf(fixed, symbol="BBB", size=0.2), slot="day"),
))

NESTED = t.column(t.book(
    t.node("Equity",
           t.node("Mom", t.leaf(momentum, warmup=momentum.__photontest_column__.warmup, lookback=1),
                  t.leaf(fixed, weight=0.5, size=0.6), weight=0.7, combine=t.priority(0.8),
                  overlays=[t.drawdown_brake(0.2, 0.5, full_history=True),
                            t.overlay(_scale, factor=0.8, name="scale")]),
           t.leaf(everywhere, weight=0.3, size=0.2),
           slot="close_to_close", overlays=[t.vol_target(0.2, lookback=2, max_scale=2.0)]),
    t.node("Gap", t.leaf(fixed, symbol="BBB", size=0.3), slot="day", weight=0.5),
    event_overlays=[t.interval_cap(overnight=1.0, day=0.9)],
))


@pt.column
def resize_and_enter(bars, at="2024-01-16"):
    """BBB held at 0.2 and raised to 0.4 from the date ``at``, where AAA enters at 0.3."""
    later = bars.C.index >= pd.Timestamp(at)
    return pd.DataFrame({"AAA": [0.3 if flag else 0.0 for flag in later],
                         "BBB": [0.4 if flag else 0.2 for flag in later]}, index=bars.C.index)


# --- decision times (tests/test_rts_decision_times.py) ---------------------------------------------------------------


@pt.column(warmup=2 * 390)
def gap(bars, size=0.3):
    """Against the opening gap: today's first open against the last finished day's close."""
    opened = bars.O.groupby(bars.O.index.normalize()).transform("first")
    return np.sign(bars.tf("1d", lambda d: d.C) - opened).fillna(0.0) * size


@pt.column(warmup=60)
def up_5m(bars, lookback=12, weight=0.4):
    """Long above the average of the finished 5-minute closes."""
    return bars.tf("5m", lambda b: (b.C > b.C.rolling(lookback).mean()) * weight)


@pt.column(warmup=390)
def band(bars, lookback=3):
    """Long above the average of the finished hourly closes."""
    return bars.tf("1h", lambda h: (h.C > h.C.rolling(lookback).mean()) * 0.5)


OPENING = t.book(t.node("OpenMoves", t.leaf(gap, size=0.3), t.leaf(up_5m, lookback=12),
                        slot=t.times("09:31", "every 5m 09:35-11:15", flat="11:20"),
                        overlays=[t.gross_cap(0.8)]))
HOURLY = t.book(t.node("Band", t.leaf(band, lookback=3), slot=t.times("every 1h 10:30-close")))
TWO_TIMES = t.book(
    t.node("Early", t.node("Inner", t.leaf(everywhere, size=0.4)), slot=t.times("10:00", flat="11:00"), weight=0.5),
    t.node("Band", t.leaf(band, lookback=3), slot=t.times("every 1h 10:30-close")),
    event_overlays=[t.symbol_caps(long=0.3)])
