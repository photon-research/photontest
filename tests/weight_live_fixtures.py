"""A weights book for the live tests: each leaf reads its weights from a data column, so a test scripts them per row.

Nodes: ``core`` (close_to_close, a pass-through overlay ``core_scale`` over its child node ``trend``, which reads
``wc``), ``night`` (overnight, reads ``wn``) and ``day`` (day, reads ``wd``); the event overlay ``guard`` passes the
slots through. A name in ``FAIL`` makes that part raise: ``trend``, ``night``, ``day``, ``core`` (the overlay of the
parent node) or ``fold`` (the event overlay); ``leak`` makes ``trend`` read tomorrow's row, ``leak2`` the row after
(beyond the forming row: only the daily full check sees it), ``slow`` makes ``trend`` sleep (``pool_slow``: in a fold
pool worker only, ``fold_workers``) and ``child_fold`` makes
``guard`` raise in a forked child (the daily check) only, ``child_rerun`` only in a rerun of that check on
cut history, and ``gap_leak`` makes ``gap`` (of ``SERIES``) buy where
tomorrow's ``Move`` is exactly 1. ``MISSING`` adds a node
``extra`` that reads the input ``wx``, which the data does not have.

The leaves are also ``@pt.column`` functions, so ``TREE`` (the same book as a tree spec, as a script's ``Node:``
sections give it) can name them.

Tests trust this module through ``PHOTONTEST_TRUSTED_COLUMN_MODULES=tests.weight_live_fixtures``.
"""
from __future__ import annotations

import os
import time

import photontest as pt
from photontest import tree as t

FAIL: set[str] = set()
_PID = os.getpid()
_CHILD_ROWS: list[int] = []  # the rows of each fold in a forked child
_GROUP = os.getpgrp()  # a fold pool worker stays in it; the daily check's child makes its own


def _fail(name: str) -> None:
    if name in FAIL:
        raise RuntimeError(f"planted failure of {name}")


@pt.column(inputs="wc")
def trend_weights(bars):
    _fail("trend")
    if ("slow" in FAIL or ("pool_slow" in FAIL and os.getpgrp() == _GROUP)) and os.getpid() != _PID:
        time.sleep(600)
    return bars["wc"].shift(-2 if "leak2" in FAIL else -1 if "leak" in FAIL else 0)


@pt.column(inputs="wn")
def night_weights(bars):
    _fail("night")
    return bars["wn"]


@pt.column(inputs="wd")
def day_weights(bars):
    _fail("day")
    return bars["wd"]


def extra_weights(bars):
    return bars["wx"]


def core_scale(weights, returns, bars):
    _fail("core")
    return weights


def guard(slots, bars):
    _fail("fold")
    if "child_fold" in FAIL and os.getpid() != _PID:
        raise RuntimeError("planted failure of the fold in the daily check")
    if "child_rerun" in FAIL and os.getpid() != _PID:
        _CHILD_ROWS.append(len(bars.C))
        if _CHILD_ROWS[-1] < _CHILD_ROWS[0]:
            raise MemoryError("planted")
    return dict(slots)


def _nodes(*more):
    return (t.node("core", t.node("trend", t.leaf(trend_weights, inputs="wc")), slot="close_to_close",
                   overlays=[t.overlay(core_scale)]),
            t.node("night", t.leaf(night_weights, inputs="wn"), slot="overnight"),
            t.node("day", t.leaf(day_weights, inputs="wd"), slot="day"), *more)


BOOK = t.column(t.book(*_nodes(), event_overlays=[t.overlay(guard)]))
MISSING = t.column(t.book(*_nodes(t.node("extra", t.leaf(extra_weights, inputs="wx"), slot="close_to_close")),
                          event_overlays=[t.overlay(guard)]))
def _sized(*on_core, over_book=()):
    """The slots of ``BOOK`` with a block that reads what a part, or the whole book, earned."""
    return t.column(t.book(t.node("core", t.leaf(trend_weights, inputs="wc"), slot="close_to_close", overlays=on_core),
                           t.node("night", t.leaf(night_weights, inputs="wn"), slot="overnight"),
                           t.node("day", t.leaf(day_weights, inputs="wd"), slot="day"), event_overlays=over_book))


SIZED_NODE = _sized(t.vol_target(0.01, lookback=2))
SIZED_BOOK = _sized(over_book=[t.vol_target(0.01, lookback=2)])


def _leaf_node(name, leaf, slot=None):
    return {"name": name, "slot": slot, "weight": 1.0, "combine": {"block": "weighted_sum", "params": {}},
            "parts": [{"leaf": f"{__name__}:{leaf}", "params": {}, "weight": 1.0}], "overlays": []}


#: ``BOOK`` as a tree spec (``photontest.tree.from_rts`` of the same Node sections).
TREE = {"nodes": [{**_leaf_node("core", "trend_weights", "close_to_close"),
                   "parts": [{"node": _leaf_node("trend", "trend_weights")}],
                   "overlays": [{"block": f"{__name__}:core_scale", "params": {}}]},
                  _leaf_node("night", "night_weights", "overnight"), _leaf_node("day", "day_weights", "day")],
        "event_overlays": [{"block": f"{__name__}:guard", "params": {}}]}


def calm_weights(bars):
    """SPY 0.1 while the series ``VIX`` is at or below 20 (a close series: today's value at the decision time)."""
    vix = bars["VIX"].reindex(bars.C.index)
    out = bars.C * 0.0
    out["SPY"] = 0.1 * (vix <= 20).astype(float)
    return out


def gap_weights(bars):
    """BBB 0.1 for the day when the open-time series ``Move`` is above zero (bought at that open, sold at its
    close)."""
    move = bars["Move"].reindex(bars.C.index)
    buy = move > 0
    if "gap_leak" in FAIL:  # tomorrow's Move where it is exactly 1: only that row's own value shows the leak
        buy = bars["Move"].shift(-1).reindex(bars.C.index) == 1.0
    out = bars.C * 0.0
    out["BBB"] = 0.1 * buy.astype(float)
    return out


#: Series inputs (``options["series"]``): ``calm`` reads ``VIX`` (at the close), ``gap`` reads ``Move`` (at the open),
#: ``night`` reads the data column ``wn`` and never a series.
SERIES = t.column(t.book(
    t.node("calm", t.leaf(calm_weights, inputs="VIX"), slot="close_to_close"),
    t.node("gap", t.leaf(gap_weights, inputs="Move"), slot="day"),
    t.node("night", t.leaf(night_weights, inputs="wn"), slot="overnight"),
))
