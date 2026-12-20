# SPDX-License-Identifier: MIT
"""The tree records, their constructors, the fold and ``column`` (see ``photontest.tree``)."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import marshal
import re
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

#: When a slot's weights are held; each is decided at the close of row t.
#: close_to_close: from the close of t to the close of t+1 (and on); overnight: from the close of t to the open of
#: t+1; day: from the open of t+1 to the close of t+1.
SLOTS = ("close_to_close", "overnight", "day")
#: An open target this close to the close target holds through the open (NaN = no decision there).
HOLD_TOLERANCE = 1e-12
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*")
_RESERVED = ("book",)


@dataclass(frozen=True)
class Part:
    """A pure function with its parameter defaults: a leaf, a combiner, a node overlay or an event overlay.

    ``warmup``: bars a leaf needs before its weights are stable, or returns an overlay needs (a whole number, or a
    function of some of the part's parameters by name). ``inputs``: extra data columns the part reads as
    ``bars["Name"]``. ``full_history``: the part reads history from the start on purpose (the short-history check
    skips the outputs that depend on it). ``name``: an overlay's parameter prefix.
    """

    fn: Callable[..., Any]
    params: tuple[tuple[str, Any], ...] = ()
    warmup: int | Callable[..., int] = 0
    inputs: tuple[str, ...] = ()
    full_history: bool = False
    name: str = ""

    def bars_needed(self, values: Mapping[str, Any]) -> int:
        """The warm-up for these parameter values."""
        warmup = self.warmup
        if callable(warmup):
            names = set(inspect.signature(warmup).parameters)
            warmup = warmup(**{key: value for key, value in values.items() if key in names})
        if isinstance(warmup, bool) or not isinstance(warmup, (int, np.integer)) or warmup < 0:
            raise ValueError(f"the warm-up of {_label(self)} must be a whole number of bars >= 0, not {warmup!r}")
        return int(warmup)


@dataclass(frozen=True)
class Node:
    """A named node: children (leaves or nodes) combined by ``combine``, times ``weight`` in its parent, then its
    ``overlays`` in order. ``slot`` is set on a subtree root and inherited (None: taken from the children)."""

    name: str
    children: tuple[Any, ...]
    slot: str | None = None
    weight: float = 1.0
    combine: Part = None  # type: ignore[assignment]
    overlays: tuple[Part, ...] = ()


@dataclass(frozen=True)
class Book:
    """The root: subtrees added up by slot (each times its weight), then the event overlays in order."""

    nodes: tuple[Node, ...]
    event_overlays: tuple[Part, ...] = ()


def _label(part: Part) -> str:
    return part.name or getattr(part.fn, "__name__", repr(part.fn))


def _part(fn: Any, kind: str, **fields: Any) -> Part:
    if isinstance(fn, Part):
        return fn
    if not callable(fn):
        raise TypeError(f"a {kind} must be a function or a t.{kind}(...), not {fn!r}")
    return Part(fn=fn, name=getattr(fn, "__name__", kind), **fields)


def leaf(fn: Callable[..., Any], *, warmup: int | Callable[..., int] = 0, inputs: Any = (),
         full_history: bool = False, **params: Any) -> Part:
    """A leaf: ``fn(bars, **params) -> DataFrame`` of weights (fractions of equity, decision rows)."""
    if not callable(fn):
        raise TypeError(f"t.leaf needs a function, not {fn!r}")
    names = (inputs,) if isinstance(inputs, str) else tuple(inputs)
    return Part(fn=fn, params=tuple(sorted(params.items())), warmup=warmup, inputs=names,
                full_history=bool(full_history), name=getattr(fn, "__name__", "leaf"))


def overlay(fn: Callable[..., Any], *, warmup: int | Callable[..., int] = 0, inputs: Any = (),
            full_history: bool = False, name: str | None = None, **params: Any) -> Part:
    """A node overlay ``fn(weights, returns, bars, **params) -> DataFrame`` (``warmup``: returns it needs) or an
    event overlay ``fn(slots, bars, **params) -> dict``. ``name`` (default: the function's name) prefixes its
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


def node(name: str, *children: Any, slot: str | None = None, weight: float = 1.0,
         combine: Callable[..., Any] | Part = weighted_sum, overlays: Any = (), **params: Any) -> Node:
    """A node. ``params`` go to the combiner (with any it already carries, e.g. ``t.priority(budget)``)."""
    if not children:
        raise ValueError(f"node {name!r} needs at least one child")
    for child in children:
        if not isinstance(child, (Node, Part)):
            raise TypeError(f"node {name!r}: a child must be a t.leaf(...) or a t.node(...), not {child!r}")
    if slot is not None and slot not in SLOTS:
        raise ValueError(f"node {name!r}: slot must be one of {', '.join(SLOTS)}, not {slot!r}")
    combiner = _part(combine, "combiner")
    if params:
        merged = dict(combiner.params)
        merged.update(params)
        combiner = Part(fn=combiner.fn, params=tuple(sorted(merged.items())), name=combiner.name)
    return Node(name=name, children=tuple(children), slot=slot, weight=float(weight), combine=combiner,
                overlays=tuple(_part(item, "overlay") for item in overlays))


def _walk(nodes: Any):
    for item in nodes:
        yield item
        yield from _walk(child for child in item.children if isinstance(child, Node))


def _resolve_slot(item: Node, inherited: str | None) -> str:
    """The node's slot: its own, else the inherited one, else its children's common slot."""
    if item.slot and inherited and item.slot != inherited:
        raise ValueError(f"node {item.name!r} has slot {item.slot!r} inside a {inherited!r} subtree")
    slot = item.slot or inherited
    found = {_resolve_slot(child, slot) for child in item.children if isinstance(child, Node)}
    if slot is None:
        if len(found) > 1:
            raise ValueError(f"node {item.name!r} has children of different slots ({', '.join(sorted(found))}); "
                             "only the book adds slots together")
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
        add(item.name, item.combine)
        for child in item.children:
            if isinstance(child, Part):
                add(item.name, child)
        for part in item.overlays:
            add(f"{item.name}__{part.name}", part)
    for part in tree.event_overlays:
        add(part.name, part)
    return found


def book(*nodes: Node, event_overlays: Any = ()) -> Book:
    """The root of a weights tree; checks names, slots and parameter names."""
    if not nodes:
        raise ValueError("a book needs at least one node")
    for item in nodes:
        if not isinstance(item, Node):
            raise TypeError(f"a book holds nodes (t.node(...)), not {item!r}")
    tree = Book(nodes=tuple(nodes), event_overlays=tuple(_part(item, "overlay") for item in event_overlays))
    seen: set[str] = set()
    for item in _walk(tree.nodes):
        if not isinstance(item.name, str) or not _NAME.fullmatch(item.name) or item.name in _RESERVED:
            raise ValueError(f"node name {item.name!r} must be letters and digits joined by single underscores, "
                             f"starting with a letter, and not {', '.join(_RESERVED)}")
        if item.name in seen:
            raise ValueError(f"node name {item.name!r} is used twice")
        seen.add(item.name)
    for item in tree.nodes:
        _resolve_slot(item, None)
    _parameters(tree)
    return tree


# --- the fold -------------------------------------------------------------------------------------------------------


def _args(prefix: str, part: Part, values: Mapping[str, Any]) -> dict[str, Any]:
    """The part's parameter values under ``prefix`` (see ``_parameters``)."""
    return {key: values[f"{prefix}__{key}"] for key, _default in part.params}


def _frame(where: str, value: Any, like: pd.DataFrame) -> pd.DataFrame:
    """A part's result on the bars' labels, NaN counted as 0 (labels the bars do not have are an error)."""
    from photontest.columns import _aligned

    array = _aligned(where, "it", value, like.index, list(like.columns))
    return pd.DataFrame(np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0), index=like.index,
                        columns=like.columns)


def _model_returns(weights: pd.DataFrame, slot: str, bars: Any) -> pd.Series:
    """Row t: sum over symbols of w(t-1) * r(t), r by slot; a missing price counts as no return."""
    close = bars.C
    if slot == "close_to_close":
        move = close / close.shift(1) - 1.0
    elif slot == "overnight":
        move = bars.O / close.shift(1) - 1.0
    else:
        move = close / bars.O - 1.0
    return (weights.shift(1) * move).sum(axis=1, min_count=0).fillna(0.0)


def _events(close_to_close: pd.DataFrame, overnight: pd.DataFrame, day: pd.DataFrame,
            has_bar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(open, close) targets: NaN where the symbol has no bar, and at the open where it equals the close (hold)."""
    close = (close_to_close + overnight).where(has_bar)
    open_ = (close_to_close + day).where(has_bar)
    return open_.mask((open_ - close).abs() <= HOLD_TOLERANCE), close


def _fold(tree: Book, bars: Any, values: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    like = bars.C
    zero = pd.DataFrame(0.0, index=like.index, columns=like.columns)
    own_bars = like.notna().cumsum()
    standing: dict[str, tuple[str, pd.DataFrame]] = {}

    def run(item: Node, slot: str) -> pd.DataFrame:
        frames, weights = [], []
        for child in item.children:
            if isinstance(child, Node):
                frames.append(run(child, slot))
                weights.append(child.weight)
            else:
                where = f"leaf {_label(child)!r} of node {item.name!r}"
                own = _args(item.name, child, values)
                frame = _frame(where, child.fn(bars, **own), like)
                frames.append(frame.mask(own_bars <= child.bars_needed(own), 0.0))
                weights.append(1.0)
        weights_now = _frame(f"the combiner of node {item.name!r}",
                             item.combine.fn(frames, weights, **_args(item.name, item.combine, values)), like)
        for part in item.overlays:
            returns = _model_returns(weights_now, slot, bars)
            weights_now = _frame(f"overlay {part.name!r} of node {item.name!r}",
                                 part.fn(weights_now, returns, bars, **_args(f"{item.name}__{part.name}", part,
                                                                              values)), like)
        standing[item.name] = (slot, weights_now)
        return weights_now

    slots = {name: zero for name in SLOTS}
    for item in tree.nodes:
        slot = _resolve_slot(item, None)
        slots[slot] = slots[slot] + run(item, slot) * item.weight
    for part in tree.event_overlays:
        result = part.fn(dict(slots), bars, **_args(part.name, part, values))
        if not isinstance(result, Mapping) or set(result) != set(SLOTS):
            raise ValueError(f"event overlay {part.name!r} must return a dict of the slots {', '.join(SLOTS)}")
        slots = {name: _frame(f"event overlay {part.name!r}", result[name], like) for name in SLOTS}

    has_bar = like.notna()
    out: dict[str, pd.DataFrame] = {}
    out["book_open"], out["book_close"] = _events(slots["close_to_close"], slots["overnight"], slots["day"], has_bar)
    for name, (slot, frame) in standing.items():
        parts = {key: (frame if key == slot else zero) for key in SLOTS}
        out[f"{name}_open"], out[f"{name}_close"] = _events(parts["close_to_close"], parts["overnight"],
                                                            parts["day"], has_bar)
    return out


# --- warm-ups, full history, identity -------------------------------------------------------------------------------


def _outputs(tree: Book) -> tuple[str, ...]:
    return ("book_open", "book_close") + tuple(f"{item.name}_{event}" for item in _walk(tree.nodes)
                                               for event in ("open", "close"))


def _warmups(tree: Book, values: Mapping[str, Any]) -> dict[str, int]:
    """Per output, the largest sum along a path of the leaf's warm-up and the overlays' above it (each node overlay
    adds one bar for the return lag); the book adds its event overlays."""
    def need(prefix: str, part: Part) -> int:
        return part.bars_needed(_args(prefix, part, values))

    per_node: dict[str, int] = {}

    def path(item: Node) -> int:
        longest = max(path(child) if isinstance(child, Node) else need(item.name, child) for child in item.children)
        lags = [need(f"{item.name}__{part.name}", part) for part in item.overlays]
        total = longest + sum(bars + 1 for bars in lags)
        per_node[item.name] = total
        return total

    book_bars = (max(path(item) for item in tree.nodes)
                 + sum(need(part.name, part) for part in tree.event_overlays))
    result = {"book_open": book_bars, "book_close": book_bars}
    for name, bars in per_node.items():
        result[f"{name}_open"] = result[f"{name}_close"] = bars
    return result


def _full_history(tree: Book) -> tuple[str, ...]:
    """Outputs that depend on a full-history part."""
    whole: list[str] = []

    def touches(item: Node) -> bool:
        hit = any(part.full_history for part in item.overlays)
        for child in item.children:
            hit = (touches(child) if isinstance(child, Node) else child.full_history) or hit
        if hit:
            whole.extend((f"{item.name}_open", f"{item.name}_close"))
        return hit

    if any([touches(item) for item in tree.nodes]) or any(part.full_history for part in tree.event_overlays):
        whole[:0] = ["book_open", "book_close"]
    return tuple(whole)


def _parts(tree: Book):
    for item in _walk(tree.nodes):
        yield item.combine
        yield from (child for child in item.children if isinstance(child, Part))
        yield from item.overlays
    yield from tree.event_overlays


def _identity(tree: Book) -> bytes:
    """The structure, then every function's code and module source; b"" when one has no source file."""
    chunks = [repr(tree).encode()]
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
    """A JSON-ready outline: every node (parent, slot, weight, combiner, leaves, overlays) and the event overlays."""
    nodes: list[dict[str, Any]] = []

    def visit(item: Node, parent: str | None, slot: str) -> None:
        nodes.append({"name": item.name, "parent": parent, "slot": slot, "weight": item.weight,
                      "combiner": _label(item.combine),
                      "leaves": [_label(child) for child in item.children if isinstance(child, Part)],
                      "overlays": [part.name for part in item.overlays]})
        for child in item.children:
            if isinstance(child, Node):
                visit(child, item.name, slot)

    for item in tree.nodes:
        visit(item, None, _resolve_slot(item, None))
    return {"nodes": nodes, "event_overlays": [part.name for part in tree.event_overlays]}


def column(tree: Book) -> Callable[..., Any]:
    """The book as a ``@pt.column`` function ``fn(bars, **params) -> dict`` of its event outputs.

    Outputs: ``book_open``, ``book_close`` and ``<node>_open``, ``<node>_close`` per node. Parameters: every leaf,
    combiner and overlay parameter (``<node>__<param>``, ``<node>__<overlay>__<param>``, ``<overlay>__<param>``)
    with the tree's defaults. Warm-ups are per output; outputs over a ``full_history`` part are marked.
    """
    from photontest.columns import ColumnInfo

    if not isinstance(tree, Book):
        raise TypeError(f"t.column needs a t.book(...), not {tree!r}")
    defaults = {name: default for name, (_part, _key, default) in _parameters(tree).items()}

    def fn(bars: Any, **values: Any) -> dict[str, pd.DataFrame]:
        unknown = sorted(set(values) - set(defaults))
        if unknown:
            raise TypeError(f"the book has no parameter {unknown[0]!r}")
        return _fold(tree, bars, {**defaults, **values})

    def warmup(**values: Any) -> dict[str, int]:
        return _warmups(tree, {**defaults, **{key: value for key, value in values.items() if key in defaults}})

    fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter("bars", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        + [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=value) for name, value in defaults.items()])
    fn.__photontest_column__ = ColumnInfo(  # type: ignore[attr-defined]
        outputs=_outputs(tree), warmup=warmup, full_history=_full_history(tree),
        inputs=tuple(dict.fromkeys(name for part in _parts(tree) for name in part.inputs)),
        identity=lambda: _identity(tree))
    fn.__photontest_tree__ = tree  # type: ignore[attr-defined]
    return fn
