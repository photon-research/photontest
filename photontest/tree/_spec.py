# SPDX-License-Identifier: MIT
"""A weights tree as plain data (the *tree spec*), the book it builds, and ``from_rts``.

A script's ``Node:`` sections (``photontest.rts_import``) become a tree spec; a ``Column`` spec carries it under
``tree`` instead of a ``target`` (``photontest.columns``), and the run builds the same ``t.book`` records from it. The
spec is JSON:

- book: ``{"nodes": [node, ...], "event_overlays": [block, ...]}``, and ``"weight": w``, the part of the account it
  trades unless ``pt.weights(..., weight=...)`` says another (the ``Budget`` of the script it was read from);
- node: ``{"name", "slot", "weight", "combine": block, "parts": [part, ...], "overlays": [block, ...]}``; ``slot`` is
  None, a daily slot's name (``next_open`` too) or decision times, ``{"at": ["09:31", "every 5m 09:35-11:15"], "flat": "11:20" or None}``;
- part: ``{"leaf": "module:function", "params": {...}, "weight": w}``, ``{"node": node}`` or a script part
  ``{"script": {"path", "files": {path: composed text}, "lists": {path: symbol lists}, "targets": [module:NAME ...],
  "params": {...}}}`` (``photontest.tree._script.embed``), the only part of its node, which then has no slot,
  combiner other than ``weighted_sum`` or overlays and stands in the book's ``nodes`` (its name and weight are the
  script part's). A weights script (``Node:`` sections) is no script part here: the reader puts its Nodes in the
  spec instead, named ``<part>__<node>``;
- block: ``{"block": name, "params": {...}}``, ``name`` a library block (``BLOCKS``) or ``"module:NAME"`` of a
  ``t.overlay(...)`` / combiner ``Part`` or a plain function defined in that trusted module (the trust rule of
  ``Column``; a name imported from elsewhere or a class is no block).

A leaf is a trusted ``@pt.column`` function with one output; its warm-up, inputs and full history come from its
``@pt.column`` marks.
"""
from __future__ import annotations

from dataclasses import replace
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from photontest.tree._book import (KIND_WORDS, Book, Part, _parts, book, fits, leaf, node,
                                   script_from_spec, weighted_column, weighted_sum)
from photontest.tree import _library
from photontest.tree._times import times

#: The library blocks: name -> constructor, whose ``kind`` says where the block fits (``photontest.tree._book.Part``).
BLOCKS: dict[str, Callable[..., Part]] = {
    "weighted_sum": _library._makes("combiner")(lambda: Part(fn=weighted_sum, name="weighted_sum")),
    **{make.__name__: make for make in (
        _library.priority, _library.inverse_vol, _library.rebalance, _library.vol_target, _library.drawdown_brake,
        _library.gross_cap, _library.scale, _library.weekday_scale, _library.vol_ratio, _library.dispersion_scale,
        _library.atr_gate, _library.hedge, _library.interval_cap, _library.symbol_caps, _library.pair_netting,
        _library.min_change, _library.event_window, _library.stress_scale, _library.drawdown_ladder)}}


def _stand_in(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("a stand-in leaf of a checked tree spec does not run")


def _leaf(where: str, item: Mapping[str, Any], stand_in: bool) -> Part:
    target = str(item["leaf"]).strip()
    params = dict(item.get("params") or {})
    weight = float(item.get("weight", 1.0))
    if stand_in:
        return Part(fn=_stand_in, params=tuple(sorted(params.items())), name=target.rpartition(":")[2], weight=weight,
                    kind="leaf")
    from photontest.columns import _resolve

    return replace(leaf(_resolve(where, target)[0], weight=weight), params=tuple(sorted(params.items())))


def _block(where: str, item: Mapping[str, Any], kind: str, stand_in: bool) -> Part:
    """A library block of ``kind`` or a user block (``module:NAME``) from a trusted module."""
    name = str(item["block"]).strip()
    params = dict(item.get("params") or {})
    if ":" not in name:
        if name not in BLOCKS:
            raise ValueError(f"{where}: {name!r} is no block")
        make = BLOCKS[name]
        if not fits(make.kind, kind):
            raise ValueError(f"{where}: {name} is {KIND_WORDS[make.kind]}, not {KIND_WORDS[kind]}")
        try:
            return make(**params)
        except TypeError as exc:
            raise ValueError(f"{where}: {name}: {exc}") from None
    if stand_in:
        return Part(fn=_stand_in, params=tuple(sorted(params.items())), name=name.rpartition(":")[2])
    from photontest.columns import FeatureProviderError, _import, column_trust

    module_name, _, attr = name.partition(":")
    if not column_trust(name):
        raise FeatureProviderError(f"{where}: module '{module_name}' is not trusted (a block follows the trust rule "
                                   "of Column)")
    obj = getattr(_import(module_name), attr, None)
    if isinstance(obj, Part):
        unknown = sorted(set(params) - {key for key, _value in obj.params})
        if unknown:
            raise ValueError(f"{where}: {name} has no parameter {unknown[0]!r}")
        return replace(obj, params=tuple(sorted({**dict(obj.params), **params}.items())))
    if inspect.isfunction(obj) and obj.__module__ == module_name:
        return Part(fn=obj, params=tuple(sorted(params.items())), name=obj.__name__)
    raise ValueError(f"{where}: {name} is not a t.overlay(...), a combiner Part or a function of {module_name}")


def book_from_spec(spec: Mapping[str, Any], *, stand_in: bool = False) -> Book:
    """The ``t.book`` a tree spec describes. Leaves resolve through the trust rule of ``Column`` (``stand_in``: no
    import, a stand-in function per leaf and user block, for the script check)."""
    def build(item: Mapping[str, Any]):
        where = f"node {item['name']!r}"
        if any("script" in part for part in item["parts"]):
            combine = (item.get("combine") or {}).get("block", "weighted_sum")
            if len(item["parts"]) != 1 or item.get("slot") or item.get("overlays") or combine != "weighted_sum":
                raise ValueError(f"{where}: a script part is the only part of its node, which has no slot, combiner "
                                 "or overlays")
            return script_from_spec(str(item["name"]), item["parts"][0]["script"], float(item.get("weight", 1.0)))
        children = []
        for part in item["parts"]:
            children.append(build(part["node"]) if "node" in part else _leaf(f"{where}, leaf {part['leaf']!r}",
                                                                              part, stand_in))
        combine = _block(f"{where}, Combine", item.get("combine") or {"block": "weighted_sum"}, "combiner", stand_in)
        overlays = [_block(f"{where}, Overlays", block, "overlay", stand_in) for block in item.get("overlays") or ()]
        slot = item.get("slot")
        if isinstance(slot, Mapping):
            slot = times(*slot["at"], flat=slot.get("flat"))
        return node(str(item["name"]), *children, slot=slot, weight=float(item.get("weight", 1.0)),
                    combine=combine, overlays=overlays)

    events = [_block("EventOverlays", block, "event", stand_in) for block in spec.get("event_overlays") or ()]
    return book(*[build(item) for item in spec["nodes"]], event_overlays=events)


#: Built column functions by spec (bounded): the open and close Column specs of one book share one function, so one
#: evaluation and one look-ahead check, as two Column items of one Python book do.
_BUILT: dict[str, tuple[tuple[Any, ...], Callable[..., Any]]] = {}
_KEEP = 32


def column_from_spec(spec: Mapping[str, Any] | Book) -> Callable[..., Any]:
    """``t.column`` of the book a tree spec describes, the same function again for the same spec and leaf functions; or
    of a ``t.book(...)`` record, the same function again for the same record."""
    if isinstance(spec, Book):
        tree, weight, key, functions = spec, 1.0, f"book {id(spec)}", ()  # its function holds the record, so the id stays its own
    else:
        tree, weight = book_from_spec(spec), spec.get("weight", 1.0)
        key = json.dumps(spec, sort_keys=True, default=repr)
        functions = tuple(id(part.fn) for part in _parts(tree))
    found = _BUILT.get(key)
    if found is not None and found[0] == functions:
        return found[1]
    fn = weighted_column(tree, weight)
    _BUILT.pop(key, None)
    _BUILT[key] = (functions, fn)
    while len(_BUILT) > _KEEP:
        _BUILT.pop(next(iter(_BUILT)))
    return fn


def from_rts(path: str | Path, node_name: str) -> dict[str, Any]:
    """The tree spec of the Node ``node_name`` of the script ``path``, for ``pt.weights(name, spec)``: a Python or
    live config then trades the script's Nodes without a Python copy. A root Node gives its book (event overlays
    included) and, as its ``weight``, the Budget of the strategy that trades it, so the book keeps the size it has in
    the script; another Node gives its subtree standing alone (its slot, weight 1, no event overlays), as its
    ``<node>_open`` / ``<node>_close`` outputs. Parameters names resolve to the script's values. A script error
    raises, naming each one."""
    from photontest.rts_nodes import node_tree_spec

    return node_tree_spec(path, node_name)


__all__ = ["BLOCKS", "book_from_spec", "column_from_spec", "from_rts"]
