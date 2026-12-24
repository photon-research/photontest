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

#: A 5-bar leaf under a 60-bar hedge: a symbol listed late trades after the leaf's 5 bars.
SHORT_LEAF_HEDGED = t.column(t.book(t.node("rev", t.leaf(reversal, warmup=5, lookback=5), slot="close_to_close"),
                                    event_overlays=[t.hedge("AAA", lookback=60)]))
#: Blocks that read NEW, which the tests list late.
LATE_REFERENCE = t.column(t.book(
    t.node("trend", t.leaf(trend, warmup=10, lookback=10), slot="close_to_close",
           overlays=[t.atr_gate("NEW", short=2, long=5), t.dispersion_scale(["AAA", "BBB", "NEW"], period=2, window=10)]),
    t.node("night", t.leaf(reversal, warmup=5, lookback=5), slot="overnight", weight=0.3),
    event_overlays=[t.hedge("NEW", lookback=10, threshold=0.001, vol_lookbacks=[5, 10]), t.min_change(absolute=0.01),
                    t.stress_scale("NEW", span=5, window=5)]))
LATE_HEDGE = t.column(t.book(t.node("trend", t.leaf(trend, warmup=10, lookback=10), slot="close_to_close"),
                             event_overlays=[t.hedge("NEW", lookback=10)]))
COUNTED = t.column(t.book(t.node("trend", t.leaf(counted, warmup=10, lookback=10), slot="close_to_close")))
PEEK = t.column(t.book(t.node("peek", t.leaf(peek), slot="close_to_close")))
#: Many nodes: the look-ahead check compares two outputs of each. One leaf in the middle peeks, but its node is switched
#: off, so no target of the book shows it.
WIDE = t.column(t.book(*(t.node(f"n{number}", t.leaf(trend, warmup=10, lookback=10), slot="close_to_close", weight=0.02)
                         for number in range(40))))
WIDE_PEEK = t.column(t.book(*(t.node(f"n{number}", t.leaf(peek if number == 7 else reversal), slot="close_to_close",
                                     weight=0.0 if number == 7 else 0.02) for number in range(12))))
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


def broken(bars):
    """A leaf that always fails (a live step holds its node's logged row)."""
    raise RuntimeError("broken leaf")


def fixed_bbb(bars):
    """0.6 in BBB on every row."""
    weights = bars.C * 0.0
    weights["BBB"] = 0.6
    return weights


# A held node with a row for a symbol listed later (NEW), under a gross cap that also scales the other symbols.
HELD_LATE = t.column(t.book(
    t.node("held", t.leaf(broken), slot="close_to_close"),
    t.node("fixed", t.leaf(fixed_bbb), slot="close_to_close"),
    event_overlays=[t.interval_cap(overnight=1.0, day=1.0)],
))


def _rising_share(children, weights, bars):
    """A combiner that reads the bars: the sum times 0.5 + half the share of symbols that rose today."""
    up = (bars.C > bars.C.shift(1)).mean(axis=1)
    return t.weighted_sum(children, weights).mul(0.5 + 0.5 * up, axis=0)


def _peeking(children, weights, bars):
    """A planted look-ahead in a combiner: the sum times the share of symbols that rise tomorrow."""
    return t.weighted_sum(children, weights).mul((bars.C.shift(-1) > bars.C).mean(axis=1), axis=0)


#: Every library block in one book (tests/test_weight_library.py runs it through the look-ahead checks).
LIBRARY = t.column(t.book(
    t.node("trend", t.node("inner", t.leaf(trend, warmup=10, lookback=10), weight=0.7),
           t.leaf(reversal, warmup=5, lookback=5, weight=0.3), slot="close_to_close", weight=0.6,
           combine=t.overlay(_rising_share, warmup=1),
           overlays=[t.gross_cap(1.0), t.scale(0.9), t.weekday_scale({"Fri": 0.9}), t.vol_ratio(3, 10),
                     t.dispersion_scale(["AAA", "BBB", "CCC"], period=3, window=20),
                     t.atr_gate("IDX", short=2, long=6, rules=[[1.1, 0.5], [1.3, 0.2]])]),
    t.node("swing", t.node("fast", t.leaf(reversal, warmup=3, lookback=3)),
           t.node("slow", t.leaf(trend, warmup=10, lookback=10)), slot="day", weight=0.4,
           combine=t.priority(1.0, tiers=[2, 1])),
    event_overlays=[t.event_window("Earn", scale=0.5), t.pair_netting([["AAA", "BBB"]]),
                    t.symbol_caps(long=0.5, short=0.3), t.min_change(absolute=0.01),
                    t.hedge("IDX", 10, threshold=0.001, vol_lookbacks=[5, 10]), t.stress_scale("CCC", span=5, window=5),
                    t.interval_cap(1.0, 1.5, separate=True), t.drawdown_ladder([0.05, 0.1], [0.7, 0.4], buffer=0.01)],
))
#: Parts weighted by risk and rebalance dates, in slots that hold and slots that trade every day.
MONTHLY_PEEK = t.book(t.node("monthly", t.leaf(peek), slot="overnight", overlays=[t.rebalance("month_end")]))
RISK_AND_DATES = t.book(
    t.node("monthly", t.node("up", t.leaf(trend, warmup=10, lookback=10)),
           t.node("down", t.leaf(reversal, warmup=5, lookback=5), weight=2.0),
           slot="close_to_close", weight=0.5, combine=t.inverse_vol(20), overlays=[t.rebalance("month_end")]),
    t.node("day", t.node("up_day", t.leaf(trend, warmup=10, lookback=10)),
           t.node("down_day", t.leaf(reversal, warmup=5, lookback=5)), slot="day",
           weight=0.3, combine=t.inverse_vol(10), overlays=[t.rebalance(3)]))
PEEKING_COMBINER = t.column(t.book(t.node("peek", t.leaf(trend, warmup=10, lookback=10), slot="close_to_close",
                                          combine=_peeking)))
