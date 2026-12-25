# SPDX-License-Identifier: MIT
"""The tree records, their constructors, the fold and ``column`` (see ``photontest.tree``)."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
import gc
import inspect
import json
import marshal
from numbers import Real
import re
from typing import TYPE_CHECKING, Any, Callable, Mapping, NamedTuple

import numpy as np
import pandas as pd

from photontest.engine.driver_runtime import stale_close_table
from photontest.tree._times import Plan, Times, check_blocks

if TYPE_CHECKING:
    from photontest.tree._live import Hold

#: When a slot's weights are held; each is decided at the close of row t.
#: close_to_close: from the close of t to the close of t+1 (and on); overnight: from the close of t to the open of
#: t+1; day: from the open of t+1 to the close of t+1.
SLOTS = ("close_to_close", "overnight", "day")
#: The slot of a whole book that trades at the next open alone: decided at the close of row t, held from the open of t+1
#: to the open of t+2 (and on). In the fold it stands in ``close_to_close``, held over the night and the day.
NEXT_OPEN = "next_open"
#: What a run's notes say of each slot.
SLOT_WORDS = {"close_to_close": "decided and traded at the close", "overnight": "bought at the close, sold at the next open",
              "day": "decided at the close, bought at the next open, sold at that day's close",
              NEXT_OPEN: "decided at the close, traded at the next open"}


class Event(NamedTuple):
    """An event a book trades at: its key in a strategy's ``target_events``, the word that ends the output names it
    trades (and names it in the live log), and the script field that reads it."""

    key: str
    word: str
    field: str


#: Both are decided on row t: the targets at its close and at the open after it. ``event_outputs`` and ``_events`` keep
#: this order.
EVENTS = (Event("next_open", "open", "TargetNextOpen"), Event("this_close", "close", "TargetThisClose"))


def event_outputs(part: str, events: tuple[Event, ...] = EVENTS) -> tuple[str, ...]:
    """The output names of ``part`` (``book``, a node or a script part), one per event (``Book.events``)."""
    return tuple(f"{part}_{event.word}" for event in events)


#: An open target this close to the close target holds through the open (NaN = no decision there).
HOLD_TOLERANCE = 1e-12
_WORD = r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*"
#: A node name: a word, or words joined by ``__`` (the Nodes of a weights script part, ``<part>__<node>``).
_NAME = re.compile(rf"{_WORD}(?:__{_WORD})*")
_RESERVED = ("book",)
#: Where a part fits (``Part.kind``).
KIND_WORDS = {"leaf": "a leaf", "combiner": "a combiner", "overlay": "a node overlay", "event": "an event overlay",
              "size": "an overlay"}


def fits(kind: str, place: str) -> bool:
    """Whether a part of ``kind`` may stand at ``place`` (a kind too). ``size``: a node overlay that sizes by the returns
    alone, so it may also stand over the whole book, among the event overlays."""
    return kind in ("", place) or kind == "size" and place in ("overlay", "event")


@dataclass(frozen=True)
class Part:
    """A pure function with its parameter defaults: a leaf, a combiner, a node overlay or an event overlay.

    ``warmup``: bars a leaf or a combiner needs before its weights are stable, or returns an overlay needs (a whole
    number, or a function of some of the part's parameters by name). ``inputs``: extra data columns the part reads as
    ``bars["Name"]``. ``full_history``: the part reads history from the start on purpose (the short-history check
    skips the outputs that depend on it). ``name``: an overlay's parameter prefix. ``weight``: a leaf's weight in
    its node (what the combiner gets for it, as a child node's ``weight``). ``kind``: where it fits (``KIND_WORDS``),
    checked by ``t.node`` and ``t.book``; empty for ``t.overlay``, which declares any function but a leaf.
    """

    fn: Callable[..., Any]
    params: tuple[tuple[str, Any], ...] = ()
    warmup: int | Callable[..., int] = 0
    inputs: tuple[str, ...] = ()
    full_history: bool = False
    name: str = ""
    weight: float = 1.0
    kind: str = ""

    def bars_needed(self, values: Mapping[str, Any]) -> int:
        """The warm-up for these parameter values."""
        warmup = self.warmup
        if callable(warmup):  # it gets these values, and the part function's defaults for names they leave out
            names = set(inspect.signature(warmup).parameters)
            defaults = {key: item.default for key, item in inspect.signature(self.fn).parameters.items()
                        if item.default is not inspect.Parameter.empty}
            warmup = warmup(**{key: value for key, value in {**defaults, **values}.items() if key in names})
        if isinstance(warmup, Mapping) and len(warmup) == 1:  # a one-output column's warm-up by output name
            (warmup,) = warmup.values()
        if isinstance(warmup, bool) or not isinstance(warmup, (int, np.integer)) or warmup < 0:
            raise ValueError(f"the warm-up of {_label(self)} must be a whole number of bars >= 0, not {warmup!r}")
        return int(warmup)


@dataclass(frozen=True)
class Node:
    """A named node: children (leaves or nodes) combined by ``combine``, times ``weight`` in its parent, then its
    ``overlays`` in order. ``slot`` is set on a subtree root and inherited (None: taken from the children).
    ``script``: the weights script on disk ``t.script`` read it from (empty: none)."""

    name: str
    children: tuple[Any, ...]
    slot: str | Times | None = None
    weight: float = 1.0
    combine: Part = None  # type: ignore[assignment]
    overlays: tuple[Part, ...] = ()
    script: str = ""


@dataclass(frozen=True)
class Script:
    """A whole RTS script as a part of the book (``t.script``): it runs as a model on its own capital inside the fold
    and adds its signed weights after each close and next open, times ``weight``. ``files`` and ``lists`` hold its
    composed text (Include files inlined) and its symbol lists (``photontest.tree._script.embed``); ``params``
    override its Parameters (book parameters ``<name>__<param>``); ``targets`` are the installed modules its own
    Columns run."""

    name: str
    path: str
    files: Mapping[str, str]
    lists: Mapping[str, Any]
    params: tuple[tuple[str, Any], ...] = ()
    weight: float = 1.0
    targets: tuple[str, ...] = ()


@dataclass(frozen=True)
class Book:
    """The root: subtrees added up by slot (each times its weight), then the event overlays in order. A ``Script``
    stands at this level only, beside the nodes."""

    nodes: tuple[Node | Script, ...]
    event_overlays: tuple[Part, ...] = ()

    @property
    def times(self) -> tuple[Times, ...]:
        """The slots of its nodes when they are decision times (``t.times``), else none."""
        return tuple(slot for slot in self.slots if isinstance(slot, Times))

    @property
    def events(self) -> tuple[Event, ...]:
        """The events it trades at: the open and the close, or with decision times or the slot ``next_open`` the next
        bar's open alone."""
        return EVENTS[:1] if self.times or self.next_open else EVENTS

    @property
    def slots(self) -> tuple[str | Times, ...]:
        """The slots of its nodes, each once."""
        return tuple(dict.fromkeys(_resolve_slot(item, None) for item in self.nodes if isinstance(item, Node)))

    @property
    def next_open(self) -> bool:
        """Whether its parts have the slot ``next_open`` (all or none: ``book``)."""
        return NEXT_OPEN in self.slots

    def __deepcopy__(self, memo: Any) -> Book:
        """The record itself: it is frozen, and the open and close columns of one book must keep sharing it (one fold)
        when a run copies its options."""
        return self


def _label(part: Part) -> str:
    return part.name or getattr(part.fn, "__name__", repr(part.fn))


def _part(where: str, fn: Any, kind: str) -> Part:
    """The combiner or overlay ``fn`` as a ``Part`` of ``kind``; one made for another place is refused by name."""
    if isinstance(fn, Part):
        if not fits(fn.kind, kind):
            raise TypeError(f"{where}: {_label(fn)} is {KIND_WORDS[fn.kind]}, not {KIND_WORDS[kind]}")
        return fn
    if not callable(fn):
        raise TypeError(f"{where}: {KIND_WORDS[kind]} must be a function, a library block or a t.overlay(...), not "
                        f"{fn!r}")
    return Part(fn=fn, name=getattr(fn, "__name__", kind), kind=kind)


def _named_apart(parts: Any) -> tuple[Part, ...]:
    """A second block of one name becomes ``<name>_2`` (and so on), so their parameter names do not clash."""
    seen: dict[str, int] = {}
    out: list[Part] = []
    for part in parts:
        seen[part.name] = seen.get(part.name, 0) + 1
        out.append(part if seen[part.name] == 1 else replace(part, name=f"{part.name}_{seen[part.name]}"))
    return tuple(out)


def leaf(fn: Callable[..., Any], *, weight: float = 1.0, warmup: int | Callable[..., int] | None = None,
         inputs: Any = None, full_history: bool | None = None, **params: Any) -> Part:
    """A leaf: ``fn(bars, **params) -> DataFrame`` of weights (fractions of equity, decision rows). ``weight`` is its
    weight in its node (as ``weight`` of a child node): the combiner gets it beside the leaf's frame. ``warmup``,
    ``inputs`` and ``full_history`` left out come from the function's ``@pt.column`` marks (without marks: 0, none,
    False)."""
    if not callable(fn):
        raise TypeError(f"t.leaf needs a function, not {fn!r}")
    marks = getattr(fn, "__photontest_column__", None)
    if marks is not None and len(marks.outputs) != 1:
        raise ValueError(f"leaf {getattr(fn, '__name__', fn)!r} declares {len(marks.outputs)} outputs "
                         f"({', '.join(marks.outputs)}); a leaf is a column with one output")
    warmup = getattr(marks, "warmup", 0) if warmup is None else warmup
    inputs = getattr(marks, "inputs", ()) if inputs is None else inputs
    full_history = getattr(marks, "full_history", False) if full_history is None else full_history
    names = (inputs,) if isinstance(inputs, str) else tuple(inputs)
    return Part(fn=fn, params=tuple(sorted(params.items())), warmup=warmup, inputs=names,
                full_history=bool(full_history), name=getattr(fn, "__name__", "leaf"), weight=float(weight),
                kind="leaf")


def overlay(fn: Callable[..., Any], *, warmup: int | Callable[..., int] = 0, inputs: Any = (),
            full_history: bool = False, name: str | None = None, **params: Any) -> Part:
    """A node overlay ``fn(weights, returns, bars, **params) -> DataFrame`` (``warmup``: returns it needs; one that
    names a ``slot`` parameter gets the node's slot) or an event overlay ``fn(slots, bars, **params) -> dict`` (one that
    names ``returns`` gets the whole book's model return). ``name`` (default: the function's name) prefixes its
    parameters."""
    if not callable(fn):
        raise TypeError(f"t.overlay needs a function, not {fn!r}")
    names = (inputs,) if isinstance(inputs, str) else tuple(inputs)
    return Part(fn=fn, params=tuple(sorted(params.items())), warmup=warmup, inputs=names,
                full_history=bool(full_history), name=name or getattr(fn, "__name__", "overlay"))


def weighted_sum(children: list[pd.DataFrame], weights: list[float]) -> pd.DataFrame:
    """The default combiner: the sum of each child frame times its weight."""
    total = children[0] * weights[0]
    for frame, weight in zip(children[1:], weights[1:]):
        total = total + frame * weight
    return total


def node(name: str, *children: Any, slot: str | Times | None = None, weight: float = 1.0,
         combine: Callable[..., Any] | Part = weighted_sum, overlays: Any = (), **params: Any) -> Node:
    """A node. ``params`` go to the combiner (with any it already carries, e.g. ``t.priority(budget)``)."""
    if not children:
        raise ValueError(f"node {name!r} needs at least one child")
    for child in children:
        if isinstance(child, Script):
            raise TypeError(f"node {name!r}: a script part ({child.name!r}) stands at the book's level only, beside "
                            "the nodes (t.book(..., t.script(...))); blend it there with event_overlays")
        if not isinstance(child, (Node, Part)):
            raise TypeError(f"node {name!r}: a child must be a t.leaf(...) or a t.node(...), not {child!r}")
        if isinstance(child, Part) and child.kind not in ("", "leaf"):
            raise TypeError(f"node {name!r}: {_label(child)} is {KIND_WORDS[child.kind]}, not a leaf")
    if slot is not None and slot not in (*SLOTS, NEXT_OPEN) and not isinstance(slot, Times):
        raise ValueError(f"node {name!r}: slot must be one of {', '.join((*SLOTS, NEXT_OPEN))} or t.times(...), not "
                         f"{slot!r}")
    combiner = _part(f"node {name!r}", combine, "combiner")
    if params:
        merged = dict(combiner.params)
        merged.update(params)
        combiner = replace(combiner, params=tuple(sorted(merged.items())))
    return Node(name=name, children=tuple(children), slot=slot, weight=float(weight), combine=combiner,
                overlays=_named_apart(_part(f"node {name!r}", item, "overlay") for item in overlays))


def script(name: str, path: str, *, weight: float = 1.0, **params: Any) -> Script | tuple[Node, ...]:
    """A whole RTS script as a part of the book: ``path`` (an .rts file), ``params`` overriding its Parameters by
    name. The script is read, composed and checked now and held in the record (Include and list files too); a later
    edit of the file does not change this book. Warns once when the script has intraday orders (they act only at the
    next open or close in a blend). A weights script (``Node:`` sections read by one strategy) gives its root's
    nodes instead, named ``<name>__<node>`` and each times ``weight``, for ``t.book`` (which takes them as they
    come)."""
    from photontest.tree._script import embed

    if not isinstance(path, str) or not path.strip().casefold().endswith(".rts"):
        raise TypeError(f"t.script {name!r} needs the path of an .rts file, not {path!r}")
    spec = embed(path, params, name=name)
    if spec["notice"]:
        import warnings

        warnings.warn(spec["notice"], UserWarning, stacklevel=2)
    if "subtree" in spec:
        from photontest.tree._spec import book_from_spec

        nodes = book_from_spec({"nodes": [{**item, "weight": item["weight"] * weight}
                                          for item in spec["subtree"]["nodes"]]}).nodes
        return tuple(replace(item, script=path) if isinstance(item, Node) else item for item in nodes)
    return script_from_spec(name, spec, weight)


def script_from_spec(name: str, spec: Mapping[str, Any], weight: float = 1.0) -> Script:
    """The ``Script`` record of a script part spec (``photontest.tree._spec``)."""
    return Script(name=name, path=str(spec["path"]), files=dict(sorted(dict(spec["files"]).items())),
                  lists=dict(sorted(dict(spec.get("lists") or {}).items())),
                  params=tuple(sorted(dict(spec.get("params") or {}).items())), weight=float(weight),
                  targets=tuple(spec.get("targets") or ()))


def _walk(nodes: Any):
    for item in nodes:
        yield item
        if isinstance(item, Node):
            yield from _walk(child for child in item.children if isinstance(child, Node))


def _resolve_slot(item: Node, inherited: str | Times | None) -> str | Times:
    """The node's slot: its own, else the inherited one, else its children's common slot."""
    if item.slot and inherited and item.slot != inherited:
        raise ValueError(f"node {item.name!r} has slot '{item.slot}' inside a '{inherited}' subtree")
    slot = item.slot or inherited
    found = {_resolve_slot(child, slot) for child in item.children if isinstance(child, Node)}
    if slot is None:
        if len(found) > 1:
            raise ValueError(f"node {item.name!r} has children of different slots "
                             f"({', '.join(sorted(map(str, found)))}); only the book adds slots together")
        if not found:
            raise ValueError(f"node {item.name!r} has no slot; set slot= on it or on a node above it")
        slot = found.pop()
    return slot


def _parameters(tree: Book) -> dict[str, tuple[Part, str, Any]]:
    """Every exposed parameter: name -> (part, the part's own parameter name, default).

    Leaf and combiner parameters are ``<node>__<param>``, node overlay parameters ``<node>__<overlay>__<param>``,
    event overlay parameters ``<overlay>__<param>``."""
    found: dict[str, tuple[Part, str, Any]] = {}

    def add(prefix: str, part: Part) -> None:
        for key, value in part.params:
            name = f"{prefix}__{key}"
            if name in found:
                raise ValueError(f"parameter {name!r} is defined twice; put the parts in their own nodes or give "
                                 "the overlays different names")
            found[name] = (part, key, value)

    for item in _walk(tree.nodes):
        if isinstance(item, Script):
            add(item.name, item)
            continue
        add(item.name, item.combine)
        for child in item.children:
            if isinstance(child, Part):
                add(item.name, child)
        for part in item.overlays:
            add(f"{item.name}__{part.name}", part)
    for part in tree.event_overlays:
        add(part.name, part)
    return found


def own_weights(tree: Book) -> dict[str, float]:
    """The weight of each node and script part as a parameter of the book, ``<node>__weight``, with the tree's own as its
    default. A combiner or script part that has a parameter of that name keeps it, and that weight stays fixed."""
    taken = _parameters(tree)
    return {name: item.weight for item in _walk(tree.nodes) if (name := f"{item.name}__weight") not in taken}


def book(*nodes: Node, event_overlays: Any = ()) -> Book:
    """The root of a weights tree; checks names, slots and parameter names. A tuple of nodes (``t.script`` of a
    weights script) stands for its nodes."""
    nodes = tuple(item for arg in nodes for item in (arg if isinstance(arg, tuple) else (arg,)))
    if not nodes:
        raise ValueError("a book needs at least one node")
    for item in nodes:
        if not isinstance(item, (Node, Script)):
            raise TypeError(f"a book holds nodes (t.node(...)) and script parts (t.script(...)), not {item!r}")
    tree = Book(nodes=tuple(nodes),
                event_overlays=_named_apart(_part("the book", item, "event") for item in event_overlays))
    seen: set[str] = set()
    for item in _walk(tree.nodes):
        if not isinstance(item.name, str) or not _NAME.fullmatch(item.name) or item.name in _RESERVED:
            raise ValueError(f"node name {item.name!r} must be letters and digits joined by single underscores, "
                             f"starting with a letter (or such words joined by __), and not {', '.join(_RESERVED)}")
        if item.name in seen:
            raise ValueError(f"node name {item.name!r} is used twice")
        seen.add(item.name)
    for item in tree.nodes:
        if isinstance(item, Script):
            clash = next((key for key in event_outputs(item.name) if key in seen), None)
            if clash is not None:
                raise ValueError(f"node name {clash!r} is the live hold key of script part {item.name!r}; rename one")
        else:
            _resolve_slot(item, None)
    if tree.times:
        _check_times(tree)
    elif tree.next_open:
        _check_next_open(tree)
    _parameters(tree)
    return tree


def _check_next_open(tree: Book) -> None:
    """A book trades at the next open with all its parts or with none: its owner has one event or two."""
    slots = [(item, NEXT_OPEN if isinstance(item, Script) else _resolve_slot(item, None)) for item in tree.nodes]
    late = next(item.name for item, slot in slots if slot == NEXT_OPEN and isinstance(item, Node))
    for item, slot in slots:
        if isinstance(item, Script) or slot != NEXT_OPEN:
            other = (f"script part {item.name!r} trades at opens and closes" if isinstance(item, Script)
                     else f"node {item.name!r} {slot}")
            raise ValueError(f"node {late!r} has slot {NEXT_OPEN} and {other}: a book trades at the next open with all "
                             "its parts or with none; give every part one timing, or make two books")


def _check_times(tree: Book) -> None:
    """A book with decision times has no daily slot, no script part and only blocks that work on one row alone."""
    for item in tree.nodes:
        if isinstance(item, Script):
            raise ValueError(f"script part {item.name!r} trades at daily opens and closes; it cannot stand beside a "
                             "part with decision times (t.times)")
        if not isinstance(_resolve_slot(item, None), Times):
            raise ValueError(f"node {item.name!r} has a daily slot beside a part with decision times (t.times): one "
                             "book runs on daily bars or on finer ones; make two books")
    for item in _walk(tree.nodes):
        check_blocks(f"node {item.name!r}", [item.combine], "combiner")
        check_blocks(f"node {item.name!r}", item.overlays, "overlay")
    check_blocks("the book", tree.event_overlays, "event")


# --- the fold -------------------------------------------------------------------------------------------------------


def _args(prefix: str, part: Part, values: Mapping[str, Any]) -> dict[str, Any]:
    """The part's parameter values under ``prefix`` (see ``_parameters``)."""
    return {key: values[f"{prefix}__{key}"] for key, _default in part.params}


def _frame(where: str, value: Any, like: pd.DataFrame, unready: Any = None) -> pd.DataFrame:
    """A part's result on the bars' labels, NaN counted as 0, and 0 where ``unready`` (a leaf's warm-up). Labels the
    bars do not have and an infinite weight are errors: a zero there would close the holding."""
    from photontest.columns import _aligned

    array = _aligned(where, "it", value, like.index, list(like.columns))
    array[np.isnan(array) if unready is None else np.isnan(array) | unready] = 0.0
    if np.isinf(array).any():
        row, column = np.argwhere(np.isinf(array))[0]
        raise ValueError(f"{where}: an infinite weight for {like.columns[column]} on {like.index[row].date()} (a "
                         "division by zero?); return NaN or 0 where there is no position")
    return pd.DataFrame(array, index=like.index, columns=like.columns)


def slot_moves(slot: str, bars: Any) -> pd.DataFrame:
    """Row t: what a weight of 1 decided on row t-1 earns over the slot that ends on row t, as a part of the equity at the
    close of t-1, at which its shares are counted (missing without its prices); for ``next_open`` the day's whole move, on
    a holding that stays."""
    close, before = bars.C, bars.C.shift(1)
    if slot in ("close_to_close", NEXT_OPEN):
        return close / before - 1.0
    if slot == "overnight":
        return bars.O / before - 1.0
    return (close - bars.O) / before


def model_legs(slots: Mapping[str, pd.DataFrame], next_open: bool, bars: Any) -> tuple[np.ndarray, dict]:
    """What the shares of each decision earn, as a part of the equity at that decision: per row t those of row t-1, and
    ``{t: {row: earned}}`` those of older rows. Older shares are held through the night of a ``next_open`` book and,
    in every slot, over the rows on which a symbol has no bar: it keeps what it held after its last trade, earns the whole
    move when its price comes back and trades again at that close, unless the account has closed it at its last price in
    between (``stale_close_table``: five sessions without a bar). That is what the account does."""
    def earned(weights: pd.DataFrame, moves: pd.DataFrame) -> np.ndarray:
        return (weights * moves).sum(axis=1, min_count=0).fillna(0.0).to_numpy()

    new = sum(earned(weights.shift(1), slot_moves("day" if next_open else name, bars)) for name, weights in slots.items())
    older: dict[int, dict[int, float]] = {}
    if next_open:
        night = (bars.O - bars.C.shift(1)) / bars.C.shift(2)
        older = {row: {row - 2: move} for row, move in enumerate(earned(slots["close_to_close"].shift(2), night)) if move}
    close, has = bars.C.to_numpy(dtype=float), bars.C.notna().to_numpy()
    begins = has[:1].sum() + (has[1:] & ~has[:-1]).sum()
    if begins == has.any(axis=0).sum():  # no symbol comes back
        return new, older
    rows = np.arange(len(has))[:, None]
    own = np.maximum.accumulate(np.where(has, rows, -1), axis=0)
    last = np.vstack([np.full((1, has.shape[1]), -1), own[:-1]])  # the row of its newest bar before each row
    back = has & (last >= 0) & (last < rows - 1)
    closed, sessions = np.full(has.shape, -1), FOLD.get().sessions
    at, column = stale_close_table(has, sessions(bars.C.index) if sessions else None)
    closed[at, column] = at
    ended = back & (np.maximum.accumulate(closed, axis=0) > last)
    held = sum((table.to_numpy() for name, table in slots.items() if name != "day"), np.zeros(has.shape))
    decided, at = last, back & ~ended
    if next_open:  # its orders fill on the row after the decision, if both have a bar
        filled = np.maximum.accumulate(np.where((has & (last == rows - 1) & (rows > 0)) | ended, rows, 0), axis=0)
        newest = np.take_along_axis(filled, np.maximum(last, 0), axis=0)
        decided = np.where(np.take_along_axis(ended, newest, axis=0), -1, newest - 1)
        at = has & (last >= 0) & ~ended & (decided >= 0) & (back | (decided < rows - 2))
    row, column = np.nonzero(at)
    start, until = decided[row, column], np.where(back, close, bars.O.to_numpy(dtype=float))[row, column]
    moves = held[start, column] * (until - close[last[row, column], column]) / close[start, column]
    pairs, place = np.unique(row * len(has) + start, return_inverse=True)
    for pair, total in zip(pairs.tolist(), np.bincount(place, weights=np.nan_to_num(moves)).tolist()):
        found = older.setdefault(pair // len(has), {})
        found[pair % len(has)] = found.get(pair % len(has), 0.0) + total
    return new, older


def model_returns(legs: tuple[np.ndarray, dict], size: Callable[[int, float], float] = lambda row, move: 1.0) -> np.ndarray:
    """Row t: the model return, before costs, as a part of the equity at the close of t-1: the account's own on the
    shares its ``legs`` hold. ``size(t, return)``: the part of the book it decides to hold at the close of t (the ladder)."""
    new, older = legs
    out, sizes, equity = np.zeros(len(new)), np.ones(len(new) + 1), np.ones(len(new) + 1)  # [-1]: before the first row
    for row, move in enumerate(new):
        out[row] = sizes[row - 1] * move
        if row in older and equity[row - 1] > 0:
            out[row] += sum(sizes[start] * equity[start] * earned for start, earned in older[row].items()) / equity[row - 1]
        equity[row], sizes[row] = equity[row - 1] * (1.0 + out[row]), size(row, out[row])
    return out


def to_slots(close: pd.DataFrame, open_: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Event targets back to slots: ``close_to_close`` is the part held through both events (the same sign at the
    close and the next open, the smaller size), ``overnight`` and ``day`` the rest, so close_to_close + overnight =
    ``close`` and close_to_close + day = ``open_``. For an event overlay that works on the event targets."""
    same = ((close > 0) & (open_ > 0)) | ((close < 0) & (open_ < 0))
    both = (np.sign(close) * np.minimum(close.abs(), open_.abs())).where(same, 0.0)
    return {"close_to_close": both, "overnight": close - both, "day": open_ - both}


def _events(slots: Mapping[str, pd.DataFrame], has_bar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(open, close) targets of the slots: NaN where the symbol has no bar, and at the open where it equals the close
    and is not zero (hold); a zero stays an explicit zero, so a closing exit that did not fill is retried at the next
    open."""
    close = (slots["close_to_close"] + slots["overnight"]).where(has_bar)
    open_ = (slots["close_to_close"] + slots["day"]).where(has_bar)
    return open_.mask(((open_ - close).abs() <= HOLD_TOLERANCE) & (open_.abs() > HOLD_TOLERANCE)), close


class Lazy(Mapping):
    """Tables by name, each made when it is read. A fold's outputs are twice its nodes, each as big as the bars'
    closes: all at once they need several times the fold's memory, so a check that compares them reads one at a time."""

    def __init__(self, names: Any, make: Callable[[str], Any]) -> None:
        self._names, self._make = dict.fromkeys(names), make

    def __getitem__(self, name: str) -> Any:
        if name not in self._names:
            raise KeyError(name)
        return self._make(name)

    def __contains__(self, name: Any) -> bool:  # asked without making the table
        return name in self._names

    def __iter__(self) -> Any:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


def _packed(frame: pd.DataFrame) -> Callable[[], pd.DataFrame]:
    """``frame`` kept as its non-zero cells where that is smaller (most nodes hold few symbols): a function that gives
    it back."""
    index, columns, values = frame.index, frame.columns, frame.to_numpy()
    cells = np.flatnonzero(values)
    if 2 * cells.size >= values.size:
        return lambda: frame
    held, shape = values.ravel()[cells], values.shape

    def unpacked() -> pd.DataFrame:
        full = np.zeros(shape)
        full.ravel()[cells] = held
        return pd.DataFrame(full, index=index, columns=columns, copy=False)

    return unpacked


@dataclass(frozen=True)
class FoldSettings:
    """What the column adapter (``photontest.columns``) tells the fold of a run; the defaults are a plain call."""

    #: a live step's node hold (``photontest.tree._live.Hold``); None elsewhere, where a failing part raises as always
    live: Hold | None = None
    #: the leaf workers (run and portfolio option ``fold_workers``; 1: serial, no fork; ``photontest.tree._pool``)
    workers: int = 1
    #: the outputs the run reads (None: all); a node whose outputs are not among them is dropped once its parent has
    #: combined it
    keep: frozenset | None = None
    #: a look-ahead check's rerun: a script part that held nothing is an error only in the full run
    rerun: bool = False
    #: the run's exchange calendar (run option ``calendar``), for a block that counts sessions; None: it has none
    calendar: str | None = None
    #: the session of each of these rows as the account counts them, or None where a row is a session (days and longer)
    sessions: Callable[[pd.DatetimeIndex], np.ndarray | None] | None = None


FOLD: ContextVar[FoldSettings] = ContextVar("photontest_tree_fold", default=FoldSettings())


def _missing_inputs(where: str, parts: Any, live: Hold | None) -> None:
    """In a live step, raise before a part reads a declared input that is not loaded (never probed: the Rust glue
    records an absent read as a refusal of the whole run)."""
    if live is None:
        return
    for part in parts:
        for name in part.inputs:
            if not live.has(name):
                raise ValueError(f"{where}: the declared input {name!r} is not loaded")


def _asked(part: Part, **given: Any) -> dict[str, Any]:
    """The entries of ``given`` (``bars``, the node's ``slot`` and ``node_share``, the book's ``returns`` and ``legs``) that a combiner's or overlay's
    function names as parameters, but for its own settings."""
    try:
        names = set(inspect.signature(part.fn).parameters) - {key for key, _value in part.params}
    except (TypeError, ValueError):
        return {}
    return {key: value for key, value in given.items() if key in names}


def _refuse_daily_slots(tree: Book, index: Any) -> None:
    """The ``overnight`` and ``day`` slots need one row per day: on finer bars they would trade every bar's open and
    close."""
    if not index.normalize().has_duplicates:
        return
    for item in tree.nodes:
        slot = _resolve_slot(item, None) if isinstance(item, Node) else ""
        if slot in ("overnight", "day"):
            raise ValueError(f"node {item.name!r} has slot {slot!r}, which is for daily bars; these bars have several "
                             "rows a day, so it would trade at every bar. Say when it trades and when it is flat: "
                             'slot=t.times("09:31", flat="15:55"), or without flat to hold overnight')


def _fold(tree: Book, bars: Any, values: Mapping[str, Any]) -> Mapping[str, pd.DataFrame]:
    """Fold ``tree`` over ``bars``: its event outputs by name, each node's made when it is read. After a pooled fold,
    run one full collection once the fold's frame has exited so cyclic fold closures promoted to generation 2 by
    ``LeafPool``'s ``gc.freeze``/``gc.unfreeze`` do not pin ``bars`` and its declared-input frames through later engine
    phases."""
    pooled = [False]
    try:
        return _fold_run(tree, bars, values, pooled)
    finally:
        if pooled[0]:
            gc.collect()


def _fold_run(tree: Book, bars: Any, values: Mapping[str, Any], pooled: list[bool]) -> Mapping[str, pd.DataFrame]:
    like = bars.C
    times, next_open, sized = tree.times, tree.next_open, own_weights(tree)
    weight = values.get("weight", 1.0)
    plan = Plan(times, bars.clock(), like) if times else None
    if plan is None:
        _refuse_daily_slots(tree, like.index)
        own_bars = like.notna().cumsum()
    else:  # the leaves see every bar; from there on a table with one row per decision
        like = plan.table
    zero = pd.DataFrame(0.0, index=like.index, columns=like.columns)
    standing: dict[str, Callable[[], tuple[pd.DataFrame, ...]]] = {}  # a kept part's tables, one per event, by its name
    settings = FOLD.get()
    live, keep = settings.live, settings.keep

    def held(key: str) -> pd.DataFrame:
        """The newest logged row under ``key`` (a node's name, a script part's hold key) on every row from each
        symbol's first bar (zeros before it, as a computed node gives, and when it has none: it adds nothing)."""
        row = live.held.get(key)
        if row is None:
            return zero
        symbols, numbers = row
        series = pd.Series(np.asarray(numbers, dtype=float), index=[str(symbol) for symbol in symbols])
        series = series[~series.index.duplicated()].reindex(like.columns).fillna(0.0)
        frame = pd.DataFrame(np.tile(series.to_numpy(), (len(like.index), 1)), index=like.index, columns=like.columns)
        return frame.where(own_bars > 0, 0.0)

    def size(item: Node | Script) -> float:
        """The item's weight in its parent: its parameter ``<node>__weight``."""
        name = f"{item.name}__weight"
        return float(values.get(name, item.weight)) if name in sized else item.weight

    def stands(slot: str) -> str:
        return "close_to_close" if slot == NEXT_OPEN else slot

    def targets(slots: Mapping[str, pd.DataFrame]) -> tuple[pd.DataFrame, ...]:
        """The targets of the slots, one table per event (``Book.events``)."""
        return (slots["close_to_close"].where(has_bar),) if next_open else _events(slots, has_bar)

    def leaf(item: Node, child: Part) -> pd.DataFrame:
        """A leaf's frame: its result on the bars' labels, zero within its warm-up."""
        where = f"leaf {_label(child)!r} of node {item.name!r}"
        own_args = _args(item.name, child, values)
        unready = own_bars <= child.bars_needed(own_args) if plan is None else plan.bars <= child.bars_needed(own_args)
        try:
            value = child.fn(bars, **own_args)
        except Exception as exc:
            if live is not None:  # a live step holds the node and logs why under its name
                raise
            raise RuntimeError(f"{where}: {type(exc).__name__}: {exc}") from exc
        marks = getattr(child.fn, "__photontest_column__", None)
        if marks is not None and isinstance(value, Mapping):  # a column may return its one output by name
            value = value.get(marks.outputs[0], value)
        if plan is not None:
            return plan.pick(_frame(where, value, plan.like).to_numpy(), unready)
        return _frame(where, value, like, unready.to_numpy())

    def own(item: Node, slot: str, share: float, nodes: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
        """The node's own work: its leaves, its combiner over its children, its overlays."""
        _missing_inputs(f"node {item.name!r}", [child for child in item.children if isinstance(child, Part)]
                        + [item.combine, *item.overlays], live)
        frames, weights = [], []
        for position, child in enumerate(item.children):
            if isinstance(child, Node):
                frames.append(nodes[position])
                weights.append(size(child))
            else:
                given = pool.take((item.name, position)) if pool is not None else None
                frames.append(leaf(item, child) if given is None else
                              pd.DataFrame(given, index=like.index, columns=like.columns, copy=False))
                weights.append(child.weight)
        weights_now = _frame(f"the combiner of node {item.name!r}",
                             item.combine.fn(frames, weights, **_asked(item.combine, bars=bars, slot=slot),
                                             **_args(item.name, item.combine, values)), like)
        for part in item.overlays:
            returns = None if plan is not None else pd.Series(
                model_returns(model_legs({stands(slot): weights_now}, next_open, bars)), index=like.index)
            weights_now = _frame(f"overlay {part.name!r} of node {item.name!r}",
                                 part.fn(weights_now, returns, bars, **_asked(part, slot=slot, node_share=share),
                                         **_args(f"{item.name}__{part.name}", part, values)), like)
        return weights_now

    def run(item: Node, slot: str, share: float) -> pd.DataFrame:
        """``share``: the part of the account the node's weights are a fraction of (its weight times those above it;
        under a combiner that is no plain sum a weight is no such share and counts as 1)."""
        plain = item.combine.fn is weighted_sum
        # child nodes always compute: a failed node holds only its own result (live)
        nodes = {position: run(child, slot, share * size(child) if plain else share)
                 for position, child in enumerate(item.children) if isinstance(child, Node)}
        if live is not None and live.force is not None and item.name in live.force:
            weights_now = held(item.name)
        elif live is not None and live.force is None:
            try:
                weights_now = own(item, slot, share, nodes)
            except Exception as exc:
                live.failed[item.name] = f"{type(exc).__name__}: {exc}"[:300]
                weights_now = held(item.name)
            logged(item.name, weights_now)
        else:
            weights_now = own(item, slot, share, nodes)
        if keep is None or keep.intersection(event_outputs(item.name)):
            table = _packed(weights_now)
            standing[item.name] = (
                (lambda: targets({name: table() if name == stands(slot) else zero for name in SLOTS})) if plan is None
                else lambda: (plan.place(plan.standing(slot, table()), [slot]),))
        return weights_now

    def logged(key: str, weights_now: pd.DataFrame) -> None:
        # copies: a view of a row keeps the node's whole table
        live.rows[key] = weights_now.iloc[-1].to_numpy(dtype=float, copy=True) if len(weights_now) else ()
        live.before[key] = weights_now.iloc[-2].to_numpy(dtype=float, copy=True) if len(weights_now) > 1 else ()

    def script_part(item: Script) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(close, open) weights of a script part, one run per script and parameters (a live step's failing run holds
        its newest logged rows)."""
        from photontest.tree._script import event_weights

        args = _args(item.name, item, values)
        memo = (item.path, json.dumps([item.files, item.lists, args], sort_keys=True, default=repr))
        open_key, close_key = event_outputs(item.name)  # its rows' names in a live block
        if live is not None and live.force is not None and item.name in live.force:
            return held(close_key), held(open_key)
        try:
            if memo not in scripts:
                scripts[memo] = event_weights(item.name, item.path, item.files, item.lists, args, bars)
            close, open_ = scripts[memo]
        except Exception as exc:
            if live is None or live.force is not None:
                raise
            live.failed[item.name] = f"{type(exc).__name__}: {exc}"[:300]
            close, open_ = held(close_key), held(open_key)
        if live is not None and live.force is None:
            logged(close_key, close)
            logged(open_key, open_)
        return close, open_

    def event_overlays(slots: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        for part in tree.event_overlays:
            _missing_inputs(f"event overlay {part.name!r}", [part], live)
            args, given = _args(part.name, part, values), _asked(part, returns=None, legs=None)
            if given:  # it reads what the book itself earned
                legs = model_legs(slots, next_open, bars)
                given = _asked(part, returns=pd.Series(model_returns(legs), index=like.index), legs=legs)
            if part.kind == "size":  # a node overlay over the whole book: one scale for every slot
                result = {name: part.fn(table, bars=bars, **given, **args) for name, table in slots.items()}
            else:
                result = part.fn(dict(slots), bars, **given, **args)
            if not isinstance(result, Mapping) or set(result) != set(SLOTS):
                raise ValueError(f"event overlay {part.name!r} must return a dict of the slots {', '.join(SLOTS)}")
            slots = {name: _frame(f"event overlay {part.name!r}", result[name], like) for name in SLOTS}
            split = next((name for name in ("overnight", "day") if next_open and slots[name].to_numpy().any()), None)
            if split:
                raise ValueError(f"event overlay {part.name!r} puts weights into the slot {split}, but this book trades "
                                 f"at the next open alone (slot {NEXT_OPEN}): one holding for the night and the day, in "
                                 "close_to_close")
        return slots if weight == 1.0 else {name: table * weight for name, table in slots.items()}

    def leaf_pool() -> Any:
        """The forked leaf workers (``FoldSettings.workers`` above 1, ``photontest.tree._pool``), or None (serial):
        every leaf the walk will compute, in walk order, but those of a node a rerun holds or whose declared input is
        not loaded (the walk does not run them); every price field and declared input loaded first, so workers read
        loaded frames only."""
        from photontest.tree import _pool

        if settings.workers <= 1:
            return None
        jobs: list[tuple[tuple[str, int], Callable[[], np.ndarray]]] = []
        reads = ["O", "H", "L", "C", "V"]

        def add(item: Node) -> None:
            for child in item.children:
                if isinstance(child, Node):
                    add(child)
            if live is not None and live.force is not None and item.name in live.force:
                return
            try:
                _missing_inputs(item.name, [child for child in item.children if isinstance(child, Part)]
                                + [item.combine, *item.overlays], live)
            except ValueError:
                return
            for position, child in enumerate(item.children):
                if isinstance(child, Part):
                    jobs.append(((item.name, position), lambda item=item, child=child: leaf(item, child).to_numpy()))
                    reads.extend(child.inputs)

        for item in tree.nodes:
            if isinstance(item, Node):
                add(item)
        preload = getattr(bars, "_preload", None)
        if callable(preload) and len(jobs) > 1:
            preload(tuple(dict.fromkeys(reads)))
        pool = _pool.start(jobs, settings.workers)
        if pool is None and _pool.BROKEN is not None and len(jobs) > 1 and live is not None:
            live.serial = (f"an earlier fold's workers stopped ({_pool.BROKEN}); this process folds serially "
                              "until it restarts")
        return pool

    scripts: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
    slots = {name: zero for name in SLOTS}
    pool = leaf_pool()
    if pool is not None:
        pooled[0] = True
    try:
        for item in tree.nodes:
            if isinstance(item, Script):
                # A script holds something at the close and something else at the next open: what it holds through
                # both is close to close, the rest is overnight (close only) or day (open only).
                parts = to_slots(*script_part(item))
                for name in SLOTS:
                    slots[name] = slots[name] + parts[name] * size(item)
                if keep is None or keep.intersection(event_outputs(item.name)):
                    standing[item.name] = lambda parts=parts: _events(parts, has_bar)
                continue
            slot = _resolve_slot(item, None)
            made = run(item, slot, size(item) * weight)
            if plan is not None:  # what each part holds, one sum
                slot, made = "close_to_close", plan.standing(slot, made)
            slots[stands(slot)] = slots[stands(slot)] + made * size(item)
    finally:
        run = None  # it calls itself: only a full collection would free it and every frame it reaches
        if pool is not None:
            pool.close()
            if pool.broken is not None and live is not None:
                live.serial = pool.broken
    has_bar = like.notna()
    if live is not None and live.force is None:
        # The continuing book, for a live step's own run only (a failed fold trades toward it): the event overlays on
        # the close-to-close slot alone (held through the open and the close). No output of the column.
        continuing = event_overlays({name: slots[name] if name == "close_to_close" else zero for name in SLOTS})
        live.continuing = continuing["close_to_close"].where(has_bar)
    slots = event_overlays(slots)
    made = targets(slots) if plan is None else (plan.place(slots["close_to_close"], times),)
    given = dict(zip(event_outputs("book", tree.events), made))
    owner = {name: part for part in standing for name in event_outputs(part, tree.events)}

    @lru_cache(maxsize=1)  # a part's two outputs are read one after the other
    def events(part: str) -> dict[str, pd.DataFrame]:
        return dict(zip(event_outputs(part, tree.events), standing[part]()))

    return Lazy((*given, *owner), lambda name: given[name] if name in given else events(owner[name])[name])


# --- warm-ups, full history, identity -------------------------------------------------------------------------------


def _outputs(tree: Book) -> tuple[str, ...]:
    """The declared outputs: the script parts', the book's, then each node's."""
    scripts = [item.name for item in tree.nodes if isinstance(item, Script)]
    nodes = [item.name for item in _walk(tree.nodes) if isinstance(item, Node)]
    return tuple(name for part in (*scripts, "book", *nodes) for name in event_outputs(part, tree.events))


def compare_order(tree: Book) -> list[str]:
    """The outputs with every part before what is built on it: the script parts, each node after its child nodes, then
    the book. The look-ahead check compares in this order, so the first one that fails is the part that reads ahead.
    A node's close comes first: its open is missing wherever it holds."""
    scripts, nodes = [], []

    def add(item: Node | Script) -> None:
        if isinstance(item, Script):
            scripts.extend(event_outputs(item.name))
            return
        for child in item.children:
            if isinstance(child, Node):
                add(child)
        nodes.extend(reversed(event_outputs(item.name, tree.events)))

    for item in tree.nodes:
        add(item)
    return [*scripts, *nodes, *event_outputs("book", tree.events)]


def _warmups(tree: Book, values: Mapping[str, Any]) -> dict[str, int]:
    """Per output, the largest sum along a path of the leaf's warm-up and the combiners' and overlays' above it (each
    node overlay adds the return's lag); the book adds its event overlays (a ``size`` one with that lag)."""
    def need(prefix: str, part: Part) -> int:
        return part.bars_needed(_args(prefix, part, values))

    per_node: dict[str, int] = {}
    lag = 3 if tree.next_open else 1  # its return reads the decision before too, and the equity between the two

    def path(item: Node | Script) -> int:
        if isinstance(item, Script):  # a model from its own start: warm-up 0, full history
            per_node[item.name] = 0
            return 0
        longest = max(path(child) if isinstance(child, Node) else need(item.name, child) for child in item.children)
        lags = [need(f"{item.name}__{part.name}", part) for part in item.overlays]
        total = longest + need(item.name, item.combine) + sum(bars + lag for bars in lags)
        per_node[item.name] = total
        return total

    book_bars = (max(path(item) for item in tree.nodes)
                 + sum(need(part.name, part) + lag * (part.kind == "size") for part in tree.event_overlays))
    return {name: bars for part, bars in {"book": book_bars, **per_node}.items()
            for name in event_outputs(part, tree.events)}


def _full_history(tree: Book) -> tuple[str, ...]:
    """Outputs that depend on a full-history part."""
    whole: list[str] = []

    def touches(item: Node | Script) -> bool:
        if isinstance(item, Script):  # its holdings are path dependent
            whole.extend(event_outputs(item.name))
            return True
        hit = item.combine.full_history or any(part.full_history for part in item.overlays)
        for child in item.children:
            hit = (touches(child) if isinstance(child, Node) else child.full_history) or hit
        if hit:
            whole.extend(event_outputs(item.name, tree.events))
        return hit

    if any([touches(item) for item in tree.nodes]) or any(part.full_history for part in tree.event_overlays) \
            or len(set(tree.times)) > 1:  # at one part's time the book needs the other parts' last decisions
        whole[:0] = event_outputs("book", tree.events)
    return tuple(whole)


def _parts(tree: Book):
    for item in _walk(tree.nodes):
        if isinstance(item, Script):
            continue
        yield item.combine
        yield from (child for child in item.children if isinstance(child, Part))
        yield from item.overlays
    yield from tree.event_overlays


def _inputs(tree: Book) -> tuple[str, ...]:
    """The data columns the book reads besides O, H, L, C, V: its parts' declared inputs and its script parts'."""
    from photontest.tree._script import script_inputs

    names = [name for part in _parts(tree) for name in part.inputs]
    for item in tree.nodes:
        if isinstance(item, Script):
            names += script_inputs(item.path, item.files, item.lists, dict(item.params))
    return tuple(dict.fromkeys(names))


def _identity(tree: Book) -> bytes:
    """The structure (a script part's text, lists and parameters included), then every function's code and module
    source and the source of each module a script part's own Columns run; b"" when one has no source file."""
    import importlib.util

    chunks = [repr(tree).encode()]
    for target in (target for item in tree.nodes if isinstance(item, Script) for target in item.targets):
        try:
            found = importlib.util.find_spec(target.partition(":")[0])
            with open(found.origin, "rb") as handle:
                chunks.append(handle.read())
        except (AttributeError, ImportError, OSError, TypeError, ValueError):
            return b""
    for part in _parts(tree):
        for fn in (part.fn, part.warmup):
            if not callable(fn):
                continue
            try:
                path = inspect.getsourcefile(fn)
                if not path:
                    return b""
                with open(path, "rb") as handle:
                    chunks.append(marshal.dumps(fn.__code__) + handle.read())
            except (AttributeError, OSError, TypeError, ValueError):
                return b""
    return b"\0".join(chunks)


def describe(tree: Book) -> dict[str, Any]:
    """A JSON-ready outline: every node (parent, slot, weight, combiner, leaves, overlays; a slot of decision times as
    ``{"at": [...], "flat": ...}``), the event overlays and, when the book has any, its script parts (name, path,
    weight, parameters), each of which ``runs_as`` a model on its own capital; the nodes of a weights script that joined the
    book as nodes name it under ``script``."""
    nodes: list[dict[str, Any]] = []

    def visit(item: Node, parent: str | None, slot: str | Times) -> None:
        nodes.append({"name": item.name, "parent": parent,
                      "slot": slot.spec() if isinstance(slot, Times) else slot, "weight": item.weight,
                      "combiner": _label(item.combine),
                      "leaves": [_label(child) for child in item.children if isinstance(child, Part)],
                      "overlays": [part.name for part in item.overlays],
                      **({"script": item.script} if item.script else {})})
        for child in item.children:
            if isinstance(child, Node):
                visit(child, item.name, slot)

    scripts = [{"name": item.name, "path": item.path, "weight": item.weight, "parameters": dict(item.params),
                "runs_as": "model"}
               for item in tree.nodes if isinstance(item, Script)]
    for item in tree.nodes:
        if isinstance(item, Node):
            visit(item, None, _resolve_slot(item, None))
    out = {"nodes": nodes, "event_overlays": [part.name for part in tree.event_overlays]}
    if scripts:
        out["scripts"] = scripts
    return out


def check_weight(weight: Any) -> None:
    """Refuse a ``weight`` that is no part of an account."""
    if isinstance(weight, bool) or not isinstance(weight, Real) or not 0 < weight < float("inf"):
        raise ValueError(f"weight, the part of the account the book trades, must be a number above 0, not {weight!r}")


def column(tree: Book) -> Callable[..., Any]:
    """The book as a ``@pt.column`` function ``fn(bars, **params)`` giving its event outputs by name (each node's table
    is made when it is read).

    Outputs: ``book_open``, ``book_close`` and ``<node>_open``, ``<node>_close`` per node and script part. Parameters:
    every leaf, combiner and overlay parameter (``<node>__<param>``, ``<node>__<overlay>__<param>``,
    ``<overlay>__<param>``), script part parameter (``<script>__<param>``) and the weight of every node and script part
    (``<node>__weight``) with the tree's defaults. Warm-ups are per output; outputs over a ``full_history`` part are marked. ``weight`` (1) is the part of the account the book
    trades: a factor on its two targets after the event overlays, not on the node outputs.
    """
    return weighted_column(tree, 1.0)


def weighted_column(tree: Book, weight: float) -> Callable[..., Any]:
    """``column`` with the default of ``weight`` that a tree spec carries."""
    from photontest.columns import ColumnInfo

    if not isinstance(tree, Book):
        raise TypeError(f"t.column needs a t.book(...), not {tree!r}")
    sizes = own_weights(tree)
    defaults = {**{name: default for name, (_part, _key, default) in _parameters(tree).items()}, **sizes, "weight": weight}

    def fn(bars: Any, **values: Any) -> Mapping[str, pd.DataFrame]:
        unknown = sorted(set(values) - set(defaults))
        if unknown:
            raise TypeError(f"the book has no parameter {unknown[0]!r}")
        values = {**defaults, **values}
        check_weight(values["weight"])
        for name in sizes:
            if isinstance(values[name], bool) or not isinstance(values[name], Real) or not np.isfinite(values[name]):
                raise ValueError(f"{name}, the weight of a part in the book, must be a number, not {values[name]!r}")
        return _fold(tree, bars, values)

    def warmup(**values: Any) -> dict[str, int]:
        return _warmups(tree, {**defaults, **{key: value for key, value in values.items() if key in defaults}})

    fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter("bars", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        + [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=value) for name, value in defaults.items()])
    fn.__photontest_column__ = ColumnInfo(  # type: ignore[attr-defined]
        outputs=_outputs(tree), warmup=warmup, full_history=_full_history(tree),
        inputs=_inputs(tree),
        identity=lambda: _identity(tree))
    fn.__photontest_tree__ = tree  # type: ignore[attr-defined]
    return fn
