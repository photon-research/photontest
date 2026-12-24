"""Trusted column fixtures for dated input series (``photontest.series``): neutral textbook rules on synthetic data."""
from __future__ import annotations

import pandas as pd

import photontest as pt
from photontest import tree as t

PAIR = ("AAA", "BBB")


def _tilt(spread: pd.Series, like: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Long AAA and short BBB when the spread is above its trailing mean, the reverse below (0.5 each)."""
    level = spread - spread.rolling(lookback, min_periods=lookback).mean()
    side = level.apply(lambda value: 0.0 if pd.isna(value) else (0.5 if value > 0 else -0.5))
    side = side[~side.index.duplicated(keep="last")].reindex(like.index).fillna(0.0)
    out = pd.DataFrame(0.0, index=like.index, columns=like.columns)
    for symbol, sign in (("AAA", 1.0), ("BBB", -1.0)):
        if symbol in out:
            out[symbol] = sign * side
    return out


def spread_tilt(bars, lookback=40):
    """Reads the series ``Spread`` (its own history before the first bar counts)."""
    return _tilt(bars["Spread"], bars.C, lookback)


def carrier_tilt(bars, lookback=40):
    """The workaround: the same spread as the data column ``SpreadCol`` on a never-traded carrier symbol."""
    return _tilt(bars["SpreadCol"]["SPRD"], bars.C, lookback)


def spread_peek(bars):
    """Peeks: tomorrow's spread on today's row."""
    return _tilt(bars["Spread"].shift(-1), bars.C, 5)


def move_long(bars):
    """Buys AAA when the open-time ``Move`` is above zero (a day weight: bought at that open, sold at the close)."""
    move = bars["Move"].reindex(bars.C.index)
    out = pd.DataFrame(0.0, index=bars.C.index, columns=bars.C.columns)
    if "AAA" in out:
        out["AAA"] = (move > 0).astype(float)
    return out


def move_size(bars):
    """Holds AAA for the day at a weight of the open-time ``Move`` (0 to 0.5); a missing Move stays missing."""
    move = bars["Move"].reindex(bars.C.index)
    out = pd.DataFrame(0.0, index=bars.C.index, columns=bars.C.columns)
    if "AAA" in out:
        out["AAA"] = move.clip(0.0, 0.5)
    return out


def move_above_two(bars):
    """Buys AAA when the open-time ``Move`` is above 2 (a threshold rule)."""
    move = bars["Move"].reindex(bars.C.index)
    out = pd.DataFrame(0.0, index=bars.C.index, columns=bars.C.columns)
    if "AAA" in out:
        out["AAA"] = (move > 2).astype(float)
    return out


def move_scale(slots, bars):
    """An event overlay that carries the open-time ``Move`` into every slot (a close target too)."""
    scale = (bars["Move"].reindex(bars.C.index) > 0).astype(float) + 1.0
    return {name: frame.mul(scale, axis=0) for name, frame in slots.items()}


SPREAD = t.column(t.book(t.node("pair", t.leaf(spread_tilt, warmup=1, inputs=("Spread",)), slot="close_to_close")))
CARRIER = t.column(t.book(t.node("pair", t.leaf(carrier_tilt, warmup=1, inputs=("SpreadCol",), full_history=True),
                                 slot="close_to_close")))
SPREAD_PEEK = t.column(t.book(t.node("pair", t.leaf(spread_peek, inputs=("Spread",)), slot="close_to_close")))
MOVE_DAY = t.column(t.book(t.node("move", t.leaf(move_long, inputs=("Move",)), slot="day")))
MOVE_DAY_SIZE = t.column(t.book(t.node("move", t.leaf(move_size, inputs=("Move",)), slot="day")))
MOVE_CLOSE = t.column(t.book(t.node("move", t.leaf(move_long, inputs=("Move",)), slot="close_to_close")))
MOVE_CLOSE_TWO = t.column(t.book(t.node("move", t.leaf(move_above_two, inputs=("Move",)), slot="close_to_close")))
MOVE_OVERLAY = t.column(t.book(
    t.node("pair", t.leaf(spread_tilt, warmup=1, lookback=5, inputs=("Spread",)), slot="close_to_close"),
    t.node("move", t.leaf(move_long, inputs=("Move",)), slot="day"),
    event_overlays=[t.overlay(move_scale, inputs=("Move",))],
))
TWO_NODES = t.column(t.book(
    t.node("pair", t.leaf(spread_tilt, warmup=1, lookback=5, inputs=("Spread",)), slot="close_to_close"),
    t.node("move", t.leaf(move_long, inputs=("Move",)), slot="day"),
))


def month_start_move(bars):
    """``move_long`` on the last bar of a month only (held for the first day of the next)."""
    dates = bars.C.index
    last = pd.Series(dates.month, index=dates).diff(-1).fillna(0) != 0
    return move_long(bars).mul(last.astype(float), axis=0)


def _capped(leaf, separate):
    return t.column(t.book(
        t.node("pair", t.leaf(spread_tilt, warmup=1, lookback=5, inputs=("Spread",)), slot="close_to_close"),
        t.node("move", t.leaf(leaf, inputs=("Move",)), slot="day"),
        event_overlays=[t.interval_cap(overnight=1.0, day=1.0, separate=separate)]))


MOVE_CAP, MOVE_CAP_OWN = _capped(move_long, False), _capped(move_long, True)
MONTH_CAP = _capped(month_start_move, False)


@pt.column("v", inputs=("Spread",))
def spread_level(bars):
    """A plain column: the spread on every symbol's row."""
    spread = bars["Spread"].reindex(bars.C.index)
    return pd.DataFrame({symbol: spread for symbol in bars.C.columns})


@pt.column("v", inputs=("Move",))
def move_level(bars):
    """A plain column reading an open-time series (refused)."""
    move = bars["Move"].reindex(bars.C.index)
    return pd.DataFrame({symbol: move for symbol in bars.C.columns})


@pt.column("v", inputs=("Spread",))
def spread_mean(bars, lookback=40):
    """A plain column: the series' mean over its last ``lookback`` own rows, on every symbol's row."""
    mean = bars["Spread"].rolling(lookback).mean().reindex(bars.C.index)
    return pd.DataFrame({symbol: mean for symbol in bars.C.columns})
