# SPDX-License-Identifier: MIT
"""``pt.weights``: a weights book (a ``t.column(book)`` column) as a target sleeve."""
from __future__ import annotations

from typing import Any


def weights(name: str, column: str, *, trackers: bool = False, **params: Any) -> tuple[list[Any], list[Any]]:
    """The sleeve of the weights book ``column`` ("module:NAME" of a trusted ``t.column(book)``).

    Returns ``(strategies, columns)``: the owner, a target strategy (``qty_type="weight"``) whose ``target_events``
    read ``<name>_book_open`` at the next open and ``<name>_book_close`` at this close, plus with ``trackers=True``
    one tracker per node (``<name>_<node>``, reading ``<name>_<node>_open`` and ``_close``); and the column specs to
    put in ``options["feature_providers"]``, one per output read. ``params`` are the book's parameters
    (``<node>__<param>``). Pass both to the run (Rust core, backtests).
    """
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.columns import Column, _resolve
    from photontest.tree._book import _walk

    fn, _info = _resolve(f"weights {name!r}", str(column).strip())
    tree = getattr(fn, "__photontest_tree__", None)
    if tree is None:
        raise ValueError(f"weights {name!r}: {column} is not a weights book (make it with t.column(t.book(...)))")
    owners = [(name, "book", False)] + ([(f"{name}_{item.name}", item.name, True) for item in _walk(tree.nodes)]
                                        if trackers else [])
    strategies, specs = [], []
    for strategy_name, part, tracker in owners:
        reads = {event: f"{name}_{part}_{suffix}" for event, suffix in (("next_open", "open"), ("this_close", "close"))}
        specs += [Column(column, out=f"{part}_{suffix}", alias=reads[event], **params)
                  for event, suffix in (("next_open", "open"), ("this_close", "close"))]
        strategies.append(AdvancedStrategy(name=strategy_name, side="long", entry_setup="", exit_rule="",
                                           position_mode="target", qty_type="weight", is_tracker=tracker,
                                           target_events=reads))
    return strategies, specs
