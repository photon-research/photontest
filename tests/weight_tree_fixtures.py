"""Weights trees for the tree and sleeve tests (textbook rules on synthetic data).

Tests trust this module through ``PHOTONTEST_TRUSTED_COLUMN_MODULES=tests.weight_tree_fixtures``.
"""
from __future__ import annotations

import photontest as pt
from photontest import tree as t

CALLS: list[int] = []


def trend(bars, lookback=10):
    """Equal weight in the symbols above their moving average."""
    up = bars.C > bars.C.rolling(lookback, min_periods=lookback).mean()
    return up.astype(float).div(up.sum(axis=1).clip(lower=1), axis=0)


def reversal(bars, lookback=5):
    """Long the symbols that fell most over ``lookback`` bars (half of the panel), equal weight."""
    move = bars.C / bars.C.shift(lookback) - 1
    low = move.rank(axis=1) <= move.notna().sum(axis=1).div(2).to_numpy()[:, None]
    return low.astype(float).div(low.sum(axis=1).clip(lower=1), axis=0)


def counted(bars, lookback=10):
    """``trend``, counting its calls."""
    CALLS.append(len(bars.C))
    return trend(bars, lookback)


def peek(bars):
    """Plants a look-ahead: tomorrow's move decides today's weight."""
    return (bars.C.shift(-1) > bars.C).astype(float) / bars.C.shape[1]


def open_leak(bars):
    """A day weight that reads the open it trades at (row t+1's open on row t)."""
    return (bars.O.shift(-1) > bars.C).astype(float) / bars.C.shape[1]


def from_start(bars):
    """Depends on where history starts: long while above the first close (a bad rolling part)."""
    return (bars.C > bars.C.iloc[0]).astype(float) / bars.C.shape[1]


def earnings_tilt(bars):
    """Reads a declared extra input: weight 1/n where Earn > 0."""
    return (bars["Earn"] > 0).astype(float) / bars.C.shape[1]


def _running_peak_cut(weights, returns, bars):
    """An overlay that reads its whole history without declaring it: half size below the running peak."""
    equity = (1 + returns).cumprod()
    return weights.mul((equity >= equity.cummax()).map({True: 1.0, False: 0.5}), axis=0)


SAMPLE = t.column(t.book(
    t.node("trend", t.leaf(trend, warmup=10, lookback=10), slot="close_to_close", weight=0.6,
           overlays=[t.vol_target(0.10, lookback=10)]),
    t.node("swing", t.leaf(reversal, warmup=5, lookback=5), slot="day", weight=0.4),
    event_overlays=[t.interval_cap(overnight=1.0, day=1.5)],
))

COUNTED = t.column(t.book(t.node("trend", t.leaf(counted, warmup=10, lookback=10), slot="close_to_close")))
PEEK = t.column(t.book(t.node("peek", t.leaf(peek), slot="close_to_close")))
OPEN_LEAK = t.column(t.book(t.node("gap", t.leaf(open_leak), slot="day")))
EARNINGS = t.column(t.book(t.node("earn", t.leaf(earnings_tilt, inputs=("Earn",)), slot="close_to_close")))

BRAKE = t.column(t.book(
    t.node("core", t.leaf(trend, warmup=10, lookback=10), slot="close_to_close",
           overlays=[t.drawdown_brake(0.05, 0.5, full_history=True)]),
))
BRAKE_BESIDE_BAD = t.column(t.book(
    t.node("core", t.leaf(trend, warmup=10, lookback=10), slot="close_to_close",
           overlays=[t.drawdown_brake(0.05, 0.5, full_history=True)]),
    t.node("bad", t.leaf(from_start), slot="close_to_close"),
))
UNDECLARED_PEAK = t.column(t.book(
    t.node("core", t.leaf(trend, warmup=10, lookback=10), slot="close_to_close",
           overlays=[t.overlay(_running_peak_cut, warmup=1)]),
))


@pt.column("v", full_history=True)
def above_first_close(bars):
    """A plain column that reads from the start on purpose (declared)."""
    return (bars.C > bars.C.iloc[0]).astype(float)


@pt.column("v", inputs=("Earn",))
def next_earn(bars):
    """Peeks through an input: tomorrow's Earn on today's row."""
    return bars["Earn"].shift(-1)


@pt.column("v")
def undeclared_input(bars):
    return bars["Earn"]


@pt.column(["fast", "slow"], warmup={"fast": 2, "slow": 6})
def two_means(bars):
    return {"fast": bars.C.rolling(2).mean(), "slow": bars.C.rolling(6).mean()}



@pt.column(["mean", "peek"], warmup={"mean": 3, "peek": 0})
def mean_and_peek(bars):
    """A causal output beside a leaking one (tomorrow's close)."""
    return {"mean": bars.C.rolling(3).mean(), "peek": bars.C.shift(-1)}


same_mean_and_peek = mean_and_peek  # the same function under a second name


@pt.column("v", warmup=lambda lookback: lookback)
def needs_lookback(bars, lookback):
    """A parameter without a default."""
    return bars.C.rolling(lookback).mean()


class _Pair:
    """A column function as a method: two module names below read it through two bound methods of one instance."""

    @pt.column(["mean", "peek"], warmup={"mean": 3, "peek": 0})
    def both(self, bars):
        return {"mean": bars.C.rolling(3).mean(), "peek": bars.C.shift(-1)}


_PAIR = _Pair()
bound_a = _PAIR.both
bound_b = _PAIR.both


def short_first(bars):
    """Short 100 % of the first symbol."""
    return -(bars.C.iloc[:, :1].notna().astype(float))


SHORT_BRAKE = t.column(t.book(t.node("short", t.leaf(short_first), slot="close_to_close",
                                     overlays=[t.drawdown_brake(0.5, 0.2, lookback=2)])))
