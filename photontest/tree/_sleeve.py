# SPDX-License-Identifier: MIT
"""``pt.weights``: a weights book as a sleeve that carries its own columns, from a run to a live deployment, and
``pt.latest_weights``: what it holds next."""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import numpy as np
import pandas as pd


class WeightsSleeve(NamedTuple):
    """What ``pt.weights`` returns. Pass it to a run beside other strategies as it is (``[core, dip]``), or return it
    from a live portfolio function; its columns go with it. It is also the pair ``strategies, columns``, for a caller
    that puts the columns into ``options["feature_providers"]`` itself."""

    #: the owner, a target strategy, then with ``trackers=True`` one tracker per node and script part
    strategies: list[Any]
    #: the column specs the strategies read, two (open and close) per strategy; one for a book of one event (the slot
    #: ``next_open``, or decision times)
    columns: list[Any]

    def __repr__(self) -> str:
        trackers = len(self.strategies) - 1
        return (f"<weights sleeve {self.strategies[0].name!r}: 1 strategy, {trackers} "
                f"tracker{'' if trackers == 1 else 's'}, {len(self.columns)} columns>")


def weights(name: str, column: Any, *, trackers: bool = False, causal_check: str | None = None,
            **params: Any) -> WeightsSleeve:
    """The sleeve that trades the weights book ``column``.

    ``column`` is the ``t.book(...)`` itself (or its ``t.column``), which runs in this process and needs no trust step;
    ``"module:NAME"`` of a book in a trusted module, the form a live deployment archives; or a tree spec
    (``t.from_rts(path, node)``: a script's Nodes).

    The sleeve holds the owner, a target strategy (``qty_type="weight"``) whose ``target_events`` read
    ``<name>_book_open`` at the next open and ``<name>_book_close`` at this close (a book of the slot ``next_open`` or
    of decision times, ``t.times``: a target strategy that reads ``<name>_book_open`` for the next bar's open alone);
    with ``trackers=True`` one tracker per node and script part (``<name>_<node>``, reading ``<name>_<node>_open`` and
    ``_close``); and the columns they read. Pass it to a run as it is. ``causal_check`` (``"on"`` or ``"off"``; omitted: off in backtests, on in live and
    paper) sets the columns' look-ahead check. ``params`` are the book's parameters: ``<node>__<param>``,
    ``<node>__weight`` (0: that part holds nothing), and ``weight``, the part of the account the sleeve trades (0.45: every target times 0.45).
    """
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.columns import Column, _resolve, tree_column_spec
    from photontest.tree._book import Book, _walk, check_weight, event_outputs
    from photontest.tree._spec import book_from_spec

    check_weight(params.get("weight", 1.0))
    if isinstance(column, str):
        fn, _info = _resolve(f"weights {name!r}", column.strip())
        tree = getattr(fn, "__photontest_tree__", None)
        if tree is None:
            raise ValueError(f"weights {name!r}: {column} is not a weights book (a t.book(...))")
    elif isinstance(column, Mapping):
        tree = book_from_spec(column)
    else:
        tree = column = getattr(column, "__photontest_tree__", column)
        if not isinstance(tree, Book):
            raise TypeError(f"weights {name!r} needs a t.book(...), the \"module:NAME\" of one or a tree spec "
                            f"(t.from_rts), not a {type(tree).__name__}")
    owners = [(name, "book", False)] + ([(f"{name}_{item.name}", item.name, True) for item in _walk(tree.nodes)]
                                        if trackers else [])
    strategies, specs = [], []
    for strategy_name, part, tracker in owners:
        outs = {event.key: out for event, out in zip(tree.events, event_outputs(part, tree.events))}
        reads = {event: f"{name}_{out}" for event, out in outs.items()}
        specs += [(Column(column, out=out, alias=reads[event], causal_check=causal_check, **params)
                   if isinstance(column, str)
                   else tree_column_spec(reads[event], column, out, params, causal_check=causal_check))
                  for event, out in outs.items()]
        form = ({"quantity_expr": reads["next_open"], "entry_time": "next_open", "exit_time": "next_open"}
                if len(tree.events) == 1 else {"target_events": reads})
        strategies.append(AdvancedStrategy(name=strategy_name, side="long", entry_setup="", exit_rule="",
                                           position_mode="target", qty_type="weight", is_tracker=tracker, **form))
    return WeightsSleeve(strategies, specs)


def sleeve_columns(strategies: Any, options: Mapping[str, Any] | None) -> tuple[Any, Any]:
    """``(strategies, options)`` with each ``pt.weights`` sleeve replaced by its strategies and its columns added to
    ``options["feature_providers"]``; both as given when there is no sleeve. A column named in both is refused."""
    from photontest.tree._book import Book

    if isinstance(strategies, WeightsSleeve):
        strategies = [strategies]
    for item in strategies if isinstance(strategies, (list, tuple)) else [strategies]:
        if isinstance(getattr(item, "__photontest_tree__", item), Book):
            raise TypeError('a weights book is not a strategy yet: give it a name with pt.weights("Core", book) and run that')
    if not isinstance(strategies, (list, tuple)) or not any(isinstance(item, WeightsSleeve) for item in strategies):
        return strategies, options
    from photontest.columns import script_column_aliases

    given = (options or {}).get("feature_providers") or []
    given = [given] if isinstance(given, (str, Mapping)) else list(given)
    listed: list[Any] = []
    carried: list[Any] = []
    for item in strategies:
        if not isinstance(item, WeightsSleeve):
            listed.append(item)
            continue
        twice = sorted(set(script_column_aliases(item.columns)) & set(script_column_aliases(given)))
        if twice:
            raise ValueError(f"the weights sleeve {item.strategies[0].name!r} carries its own columns, and "
                             f"feature_providers lists {', '.join(twice)} too; remove them there")
        listed += item.strategies
        carried += item.columns
    return listed, {**(options or {}), "feature_providers": [*given, *carried]}


def latest_weights(sleeve: WeightsSleeve, data: pd.DataFrame, options: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """The weights the sleeve decides on the last bar of ``data``: one row per symbol, fractions of equity.

    ``this_close`` is what it holds after the close of that bar, ``next_open`` what it holds after the next open
    (their header names the bar's date). Equal and not zero: held through the open, no order. 0: flat. Missing: the
    symbol has no bar on that date, so there is no decision and a position stays as it is. A book of the slot
    ``next_open`` has the one column ``next_open``. The numbers come from the
    same computation as a run on this data with these ``options`` (needed for what the book reads, such as ``series``,
    and for the ``calendar``, which leaves out a row dated on a market holiday)."""
    from photontest.engine.orders_mode import next_bar_orders
    from photontest.engine.run import _drop_off_calendar_rows
    from photontest.engine.rust.spec import _feature_provider_outputs

    if not isinstance(sleeve, WeightsSleeve):
        raise TypeError(f"latest_weights needs the sleeve pt.weights(...) returns, not a {type(sleeve).__name__}")
    from photontest.columns import resolve_column_spec

    owner, book = sleeve.strategies[:1], resolve_column_spec("", sleeve.columns[0]["config"])[0].__photontest_tree__
    if book.times:
        raise ValueError("latest_weights reads a book of daily slots; this one has decision times (t.times)")
    specs = sleeve.columns[:len(book.events)]  # the owner's
    reads = {event.key: spec["config"]["alias"] for event, spec in zip(book.events, specs)}
    if (options or {}).get("calendar"):  # as a run does
        data = _drop_off_calendar_rows(data, options["calendar"], options)
    with next_bar_orders() as capture:  # the next bar, so an input known before the next open is read as of it
        frame, options = capture.prepare(owner, data, {**(options or {}), "feature_providers": specs})
        made = _feature_provider_outputs(frame, owner, options)
    last = {event: np.asarray(made["outputs"][alias][-2], dtype=float) for event, alias in reads.items()}
    if "this_close" in last:
        close, open_ = last["this_close"], last["next_open"]
        last = {"this_close": close, "next_open": np.where(np.isnan(open_), close, open_)}
    return pd.DataFrame(last,
                        index=pd.Index(made["symbols"], name="symbol"),
                        ).rename_axis(columns=str(capture.last_timestamp.date()))
