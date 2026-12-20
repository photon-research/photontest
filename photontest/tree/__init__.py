# SPDX-License-Identifier: MIT
"""Weights trees: a book of target weights built from pure functions, as one ``@pt.column`` function.

A *leaf* is ``fn(bars, **params) -> DataFrame`` of weights (fractions of equity, dates x symbols, decision rows:
row t holds the weights decided on data up to the close of t). A *node* combines its children (leaves or nodes)
with a *combiner* and applies its *overlays*; a *slot* on a subtree root says when its weights are held
(``close_to_close``, ``overnight``, ``day``). The *book* adds its subtrees up by slot and applies *event overlays*
that see every slot. ``t.column(book)`` turns the book into a column function whose outputs are the event targets
``book_open`` and ``book_close`` (and ``<node>_open``, ``<node>_close`` for each node standing alone), ready for a
target strategy's ``target_events`` (``pt.weights``).

Everything here is a frozen record or a pure function: no engine objects and no state.
"""
from __future__ import annotations

from photontest.tree._book import (
    SLOTS,
    Book,
    Node,
    Part,
    book,
    column,
    describe,
    leaf,
    node,
    overlay,
)
from photontest.tree._library import (
    drawdown_brake,
    hedge,
    interval_cap,
    priority,
    vol_target,
    weighted_sum,
)
from photontest.tree._sleeve import weights

__all__ = [
    "SLOTS",
    "Book",
    "Node",
    "Part",
    "book",
    "column",
    "describe",
    "drawdown_brake",
    "hedge",
    "interval_cap",
    "leaf",
    "node",
    "overlay",
    "priority",
    "vol_target",
    "weighted_sum",
    "weights",
]
