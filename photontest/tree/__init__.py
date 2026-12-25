# SPDX-License-Identifier: MIT
"""Weights trees: a book of target weights built from pure functions, as one ``@pt.column`` function.

A *leaf* is ``fn(bars, **params) -> DataFrame`` of weights (fractions of equity, dates x symbols, decision rows:
row t holds the weights decided on data up to the close of t). A *node* combines its children (leaves or nodes)
with a *combiner* and applies its *overlays*; a *slot* on a subtree root says when its weights are held
(``close_to_close``, ``overnight``, ``day``; ``next_open`` for a whole book; or ``times(...)`` on bars finer than a day). The *book* adds its subtrees up by slot and applies *event overlays*
that see every slot. A *script part* (``t.script``) is a whole RTS script beside the nodes: it runs as a model on its
own capital and adds its weights after each close and next open. ``t.column(book)`` turns the book into a column function whose outputs are the event targets
``book_open`` and ``book_close`` (and ``<node>_open``, ``<node>_close`` for each node standing alone), ready for a
target strategy's ``target_events`` (``pt.weights``). A script's ``Node:`` sections build the same records
(``from_rts`` reads one for a Python or live config).

Everything here is a frozen record or a pure function: no engine objects and no state.
"""
from __future__ import annotations

from photontest.tree._book import (
    SLOTS,
    Book,
    Node,
    Part,
    Script,
    book,
    column,
    describe,
    leaf,
    node,
    overlay,
    script,
)
from photontest.tree._library import (
    atr_gate,
    dispersion_scale,
    drawdown_brake,
    drawdown_ladder,
    event_window,
    gross_cap,
    hedge,
    interval_cap,
    inverse_vol,
    min_change,
    pair_netting,
    priority,
    rebalance,
    scale,
    stress_scale,
    symbol_caps,
    to_slots,
    vol_ratio,
    vol_target,
    weekday_scale,
    weighted_sum,
)
from photontest.tree._sleeve import WeightsSleeve, latest_weights, weights
from photontest.tree._spec import from_rts
from photontest.tree._times import Times, times

__all__ = [
    "SLOTS",
    "Book",
    "Node",
    "Part",
    "Script",
    "Times",
    "WeightsSleeve",
    "atr_gate",
    "book",
    "column",
    "describe",
    "dispersion_scale",
    "drawdown_brake",
    "drawdown_ladder",
    "event_window",
    "from_rts",
    "gross_cap",
    "hedge",
    "interval_cap",
    "inverse_vol",
    "latest_weights",
    "leaf",
    "min_change",
    "node",
    "overlay",
    "pair_netting",
    "priority",
    "rebalance",
    "scale",
    "script",
    "stress_scale",
    "symbol_caps",
    "times",
    "to_slots",
    "vol_ratio",
    "vol_target",
    "weekday_scale",
    "weighted_sum",
    "weights",
]
