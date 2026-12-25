# SPDX-License-Identifier: MIT
"""``Node:`` sections (a PhotonTest extension): a weights tree written in a script, from installed blocks only.

A Node combines its parts (installed leaves, ``Leaf("module:function", ...)``, and other Nodes) with a combiner and
its node overlays; the root Node also takes the event overlays. A strategy reads a Node through ``Weights``, which
stands for the fields of a target strategy (``lower_weights``). The reader turns each root into a tree spec (``photontest.tree._spec``)
that a ``Column`` spec carries, so the run builds the same ``t.book`` records as Python, with one fold and one
look-ahead check. Nothing here imports a leaf.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from photontest.bar_clock import intraday_minutes
from photontest.tree._book import EVENTS, NEXT_OPEN, fits
from photontest.tree._spec import BLOCKS, book_from_spec
from photontest.tree._times import check_slot, times

#: The fields of a Node section, by their casefolded name.
FIELDS = {name.casefold(): name for name in ("Parts", "Slot", "Combine", "Overlays", "EventOverlays")}
#: The library blocks by script name (casefolded): (script spelling, tree spec name); ``vol_target`` is ``VolTarget``,
#: and the default combiner is ``Sum``.
BLOCK_NAMES = {spelling.casefold(): (spelling, spec) for spelling, spec in (
    ("Sum" if spec == "weighted_sum" else spec.title().replace("_", ""), spec) for spec in BLOCKS)}
_SLOTS = {"closetoclose": "close_to_close", "overnight": "overnight", "day": "day",
          "nextopen": NEXT_OPEN}
_FIELD_KIND = {"Combine": "combiner", "Overlays": "overlay", "EventOverlays": "event"}
_KIND_WORDS = {"combiner": "a combiner (Combine)", "overlay": "a node overlay (Overlays)",
               "event": "an event overlay (EventOverlays)", "size": "an overlay (Overlays or EventOverlays)"}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*")
_TARGET = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")
# A keyword that an Include's Namespace qualified (NS.lookback = ...): keyword names have no dots.
_QUALIFIED_KEYWORD = re.compile(r"(?<![\w.])(?:[A-Za-z_]\w*\.)+([A-Za-z_]\w*)(?=\s*=(?!=))")
_EVENT_WORD = {event.field: event.word for event in EVENTS}
#: Part kinds of a whole script: a model (``script``) or a weights script's Nodes (``subtree``).
_SCRIPT_KINDS = ("script", "subtree")


def _note(level: str, path: str, message: str, original: str = "") -> Any:
    from photontest.rts_import import _source_note

    return _source_note(level, path, message, original)


def _path(name: str, field: str = "") -> str:
    return f"_portfolio.node.{name}" + (f".{field}" if field else "")


def read_node_section(name: str, items: list[tuple[str, str]], file: str, nodes: dict[str, dict[str, str]],
                      files: dict[str, str], notes: list[Any]) -> None:
    """One ``Node: name`` section: its fields into ``nodes[name]`` (the authored name). Problems are error notes."""
    if not _NAME.fullmatch(name) or name.casefold() == "book":
        notes.append(_note("error", _path(name), f"Node name {name!r} must be letters and digits joined by single "
                           "underscores, starting with a letter, and not Book", name))
        return
    previous = next((key for key in nodes if key.casefold() == name.casefold()), None)
    if previous is not None:
        where = "" if files.get(previous) == file else " (in another file; Node names are not namespaced)"
        notes.append(_note("error", _path(name), f"Node '{name}' is defined twice{where}", name))
        return
    fields: dict[str, str] = {}
    for key, value in items:
        field = FIELDS.get(key.casefold())
        if field is None:
            notes.append(_note("error", _path(name, key), f"Node '{name}': {key} is no Node field; the fields are "
                               + ", ".join(FIELDS.values()), value))
        elif field in fields:
            notes.append(_note("error", _path(name, field), f"Node '{name}': {field} is given twice", value))
        else:
            fields[field] = value
    nodes[name] = fields
    files[name] = file


def node_alias(name: str, field: str) -> str:
    """The column a strategy's ``TargetNextOpen`` / ``TargetThisClose`` reads for the Node ``name``."""
    return f"{name}_{_EVENT_WORD[field]}"


#: What ``Weights`` stands for, so a strategy gives it or these.
_WEIGHTS_FOR = ("DynamicSizing", "QtyType", *(event.field for event in EVENTS), "Quantity", "EntryTime", "ExitTime")


def lower_weights(strategy: Any, nodes: Mapping[str, Mapping[str, str]], notes: list[Any]) -> Any:
    """``Weights: Core`` on a strategy's template-merged fields: the target strategy that trades the Node ``Core``
    (``DynamicSizing: True``, ``QtyType: Weight`` and the Node's column at each event). ``Weights`` stays among the
    fields."""
    from dataclasses import replace

    key = next(field for field in strategy.fields if str(field).casefold() == "weights")
    value = str(strategy.fields[key]).strip()
    name = next((node for node in nodes if node.casefold() == value.casefold()), None)

    def refuse(message: str) -> None:
        notes.append(_note("error", f"{strategy.name}.{key}", f"Strategy '{strategy.name}' {message}", value))

    if name is None:
        refuse(f"Weights: {value!r} is no Node; " + (f"the Nodes are {', '.join(nodes)}" if nodes else
                                                     "the script has no Node section"))
    given = {str(field).casefold(): field for field in strategy.fields}
    for field in _WEIGHTS_FOR:
        if field.casefold() in given:
            refuse(f"has Weights and {field}: Weights stands for DynamicSizing, QtyType and the target fields, so "
                   f"remove {field}")
    fields = {field: text for field, text in strategy.fields.items()
              if str(field).casefold() not in {item.casefold() for item in _WEIGHTS_FOR}}
    fields.update(DynamicSizing="True", QtyType="Weight",
                  **{field: node_alias(name, field) if name else "0" for field in _EVENT_WORD})
    return replace(strategy, fields=fields)


def rewrite_node_reads(nodes: Mapping[str, Mapping[str, str]], field_blocks: Iterable[dict[str, str]],
                       item_names: Iterable[str], notes: list[Any]) -> dict[str, tuple[str, str]]:
    """Point every ``TargetNextOpen`` / ``TargetThisClose`` whose whole value is a Node name at that Node's column
    (``node_alias``), in place, in each of ``field_blocks`` (strategy and template fields). Returns the aliases read,
    those of ``Weights`` (``lower_weights``) included: alias -> (Node, ``open`` or ``close``)."""
    by_name = {name.casefold(): name for name in nodes}
    items = {str(name).casefold(): str(name) for name in item_names}
    for name in nodes:
        clash = items.get(name.casefold())
        if clash is not None:
            notes.append(_note("error", _path(name), f"Node '{name}' and the script item '{clash}' share a name; "
                               "rename one", name))
        for field in _EVENT_WORD:
            alias = node_alias(name, field)
            if alias.casefold() in items:
                notes.append(_note("error", _path(name), f"Node '{name}' is read as '{alias}', which is also a script "
                                   "item; rename one", name))
    reads: dict[str, tuple[str, str]] = {}
    for fields in field_blocks:
        for key, value in list(fields.items()):
            name = by_name.get(str(value).strip().casefold())
            if name is not None and str(key).casefold() == "weights":
                reads.update((node_alias(name, field), (name, word)) for field, word in _EVENT_WORD.items())
                continue
            field = next((item for item in _EVENT_WORD if item.casefold() == str(key).casefold()), None)
            if field is None or name is None:
                continue
            fields[key] = node_alias(name, field)
            reads[fields[key]] = (name, _EVENT_WORD[field])
    return reads


def _script_words(message: str) -> str:
    """A message of the Python tree in the script's words: its slot and its blocks as a script writes them."""
    message = message.replace("t.times", "Times")
    for spelling, spec in BLOCK_NAMES.values():
        if "_" in spec:  # a one-word block (scale, hedge) reads as it is, in either case
            message = re.sub(rf"\b{spec}\b", spelling, message)
    return message


# --- the tree specs -------------------------------------------------------------------------------------------------


class _Refused(Exception):
    pass


def _parse_list(text: str) -> list[ast.expr]:
    text = _QUALIFIED_KEYWORD.sub(r"\1", text)
    try:
        return list(ast.parse(f"[{text}]", mode="eval").body.elts)
    except SyntaxError as exc:
        raise _Refused(f"does not read as a list of parts or blocks: {exc.msg}") from None


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return None if head is None else f"{head}.{node.attr}"
    return None


class _Values:
    """Keyword and weight values: literals, lists, a ``{"SYM": rate}`` mapping, or Parameters names."""

    def __init__(self, context: Mapping[str, Any], axes: Mapping[str, str]) -> None:
        self.context = {str(key).casefold(): value for key, value in context.items()}
        self.axes = axes

    def __call__(self, node: ast.AST) -> Any:
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self(item) for item in node.elts]
        if isinstance(node, ast.Dict):
            if not all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.keys):
                raise _Refused("a mapping's keys must be quoted text")
            return {key.value: self(value) for key, value in zip(node.keys, node.values)}
        if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (bool, int, float, str))):
            return node.value
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
                and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
                and not isinstance(node.operand.value, bool)):
            return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
        name = _dotted(node)
        if name is not None:
            if name.casefold() in ("true", "false"):
                return name.casefold() == "true"
            if name.casefold() in self.axes:
                raise _Refused(f"{name} is an Ensemble axis; a Node takes one value, so give a number or a "
                               "Parameters name that is not an Ensemble axis")
            if name.casefold() in self.context:
                from photontest.columns import _plain_number

                return _plain_number(self.context[name.casefold()])
            raise _Refused(f"{name} is not a Parameters name")
        raise _Refused(f"{ast.unparse(node)} must be a number, quoted text, a list or a Parameters name (no formulas)")

    def keywords(self, call: ast.Call, what: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for item in call.keywords:
            if item.arg is None:
                raise _Refused(f"{what}: **mapping is not allowed; write each keyword as name = value")
            if item.arg in out:
                raise _Refused(f"{what}: keyword '{item.arg}' is given more than once")
            out[item.arg] = self(item.value)
        return out


def _slot(text: str) -> str | dict[str, Any]:
    """A Node's ``Slot``: the name of a daily slot, or decision times as the tree spec holds them."""
    named = _SLOTS.get(text.strip().replace("_", "").casefold())
    if named is not None:
        return named
    form = 'Times("09:31", flat = "15:55")'
    items = _parse_list(text) if re.match(r"\s*Times\b", text, re.I) else []
    call = items[0] if len(items) == 1 else None
    if not isinstance(call, ast.Call) or (_dotted(call.func) or "").casefold() != "times":
        raise _Refused(f"Slot must be CloseToClose, Overnight, Day, NextOpen or {form}, not {text.strip()!r}")
    given = [*call.args, *(item.value for item in call.keywords)]
    if [item.arg for item in call.keywords] not in ([], ["flat"]):
        raise _Refused(f"Times takes its times and one keyword, flat: {form}")
    if not all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in given):
        raise _Refused(f"Times takes quoted text: {form}")
    try:
        return times(*(item.value for item in call.args), **{item.arg: item.value.value for item in call.keywords}).spec()
    except ValueError as exc:
        raise _Refused(_script_words(str(exc))) from None


def _block(node: ast.expr, field: str, values: _Values) -> dict[str, Any]:
    call = node if isinstance(node, ast.Call) else None
    head = call.func if call is not None else node
    word = _dotted(head) or ast.unparse(node)
    if word.casefold() == "block":
        if (call is None or len(call.args) != 1 or not isinstance(call.args[0], ast.Constant)
                or not isinstance(call.args[0].value, str) or not _TARGET.fullmatch(call.args[0].value.strip())):
            raise _Refused('Block needs one quoted "module:NAME" before its keywords')
        return {"block": call.args[0].value.strip(), "params": values.keywords(call, "Block")}
    found = BLOCK_NAMES.get(word.casefold())
    if found is None:
        raise _Refused(f"{word} is no block; the blocks are " + ", ".join(spelling for spelling, _ in
                                                                         BLOCK_NAMES.values())
                       + ' and Block("module:NAME", ...)')
    kind = BLOCKS[found[1]].kind
    if not fits(kind, _FIELD_KIND[field]):
        raise _Refused(f"{found[0]} is {_KIND_WORDS[kind]}, not {_KIND_WORDS[_FIELD_KIND[field]]}")
    if call is not None and call.args:
        raise _Refused(f"{found[0]} takes keywords only, for example {found[0]}(name = value)")
    return {"block": found[1], "params": values.keywords(call, found[0]) if call is not None else {}}


def _part(node: ast.expr, values: _Values, by_name: Mapping[str, str], file: str | None = None, owner: str = ""
          ) -> tuple[str, Any, float]:
    """(``node``, ``leaf``, ``script`` or ``subtree``; the Node name, the leaf dict, the script part spec or the
    weights script's subtree; weight). A Script path is relative to ``file``, the file the Node is written in."""
    weight: Any = 1.0
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        weight, node = values(node.left), node.right
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise _Refused(f"a part's weight must be a number or a Parameters name, not {weight!r}")
    if isinstance(node, ast.Call) and (_dotted(node.func) or "").casefold() == "script":
        first = node.args[0] if len(node.args) == 1 else None
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)
                and first.value.strip().casefold().endswith(".rts")):
            raise _Refused('Script needs one quoted "file.rts" before its keywords')
        if weight != 1.0:
            raise _Refused("a Script part takes no weight; give its Node a weight in the parent (0.4 * Swing)")
        from photontest.tree._script import ScriptPartError, embed

        base = str(Path(file).resolve().parent) if file else None
        try:
            spec = embed(first.value.strip(), values.keywords(node, "Script"), base=base, name=owner, origin=file)
        except ScriptPartError as exc:
            raise _Refused(f'Script("{first.value.strip()}"): {exc}') from None
        return ("subtree" if "subtree" in spec else "script"), spec, 1.0
    if isinstance(node, ast.Call) and (_dotted(node.func) or "").casefold() == "leaf":
        first = node.args[0] if len(node.args) == 1 else None
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)
                and _TARGET.fullmatch(first.value.strip())):
            raise _Refused('Leaf needs one quoted "module:function" before its keywords')
        params = values.keywords(node, "Leaf")
        if "weight" in params:
            raise _Refused("a Leaf's weight goes before it (0.5 * Leaf(...)), not in its keywords")
        return "leaf", {"leaf": node.args[0].value.strip(), "params": params}, float(weight)
    name = _dotted(node)
    if name is None or name.casefold() not in by_name:
        raise _Refused(f"{ast.unparse(node)} is no Node; a part is a Node name, Leaf(\"module:function\", ...) or "
                       "Script(\"file.rts\", ...), with an optional weight before a Node or Leaf (0.5 * Part)")
    return "node", by_name[name.casefold()], float(weight)


def node_trees(nodes: Mapping[str, Mapping[str, str]], context: Mapping[str, Any], axes: Mapping[str, str],
               notes: list[Any], files: Mapping[str, str] | None = None
               ) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, Any]]:
    """The tree spec of each root Node, each Node's root, and each Node's own or inherited slot.

    A root with only Node parts and no Slot, Combine (other than Sum) or Overlays adds its parts up by slot, like
    ``t.book``; any other root is one node inside a one-node book. A Node with a ``Script(...)`` part holds only it
    and nothing else, and is a root or a part of a root that adds its parts up by slot; a weights script there stands
    in the book as its root's book-level nodes (``<Node>__<node>``, each times the Node's weight). ``files``: the
    file of each Node (Script paths are relative to it). Problems are error notes; a root with one gives no spec. Every spec is
    checked by building its records with stand-in leaves (``book_from_spec(stand_in=True)``)."""
    values = _Values(context, axes)
    by_name = {name.casefold(): name for name in nodes}
    parsed: dict[str, dict[str, Any]] = {}
    bad: set[str] = set()
    for name, fields in nodes.items():
        entry: dict[str, Any] = {"slot": None, "parts": [], "combine": None, "overlays": [], "events": []}
        for field, text in fields.items():
            try:
                if field == "Slot":
                    entry["slot"] = _slot(text)
                elif field == "Parts":
                    entry["parts"] = [_part(item, values, by_name, (files or {}).get(name), name)
                                      for item in _parse_list(text)]
                elif field == "Combine":
                    items = _parse_list(text)
                    if len(items) != 1:
                        raise _Refused("Combine takes one combiner")
                    entry["combine"] = _block(items[0], field, values)
                else:
                    entry["overlays" if field == "Overlays" else "events"] = [
                        _block(item, field, values) for item in _parse_list(text)]
            except _Refused as exc:
                notes.append(_note("error", _path(name, field), f"Node '{name}', {field}: {exc}", text))
                bad.add(name)
        if not entry["parts"] and name not in bad:
            notes.append(_note("error", _path(name, "Parts"), f"Node '{name}' needs Parts", ""))
            bad.add(name)
        if any(kind in _SCRIPT_KINDS for kind, *_ in entry["parts"]) and name not in bad:
            extra = [field for field in ("Slot", "Combine", "Overlays", "EventOverlays") if field in fields]
            if len(entry["parts"]) != 1 or extra:
                notes.append(_note("error", _path(name, extra[0] if extra else "Parts"),
                                   f"Node '{name}': a Script part is the only part of its Node, which has no Slot, "
                                   "Combine, Overlays or EventOverlays (blend it in the parent Node, with "
                                   "EventOverlays at the root)", fields.get(extra[0] if extra else "Parts", "")))
                bad.add(name)
            for kind, spec, _weight in entry["parts"]:
                notice = spec.pop("notice", None) if kind in _SCRIPT_KINDS else None
                if notice:
                    notes.append(_note("warning", _path(name, "Parts"), notice,
                                       fields.get("Parts", "")))
                if kind == "script" and "runs as a model" not in (notice or ""):
                    how = "runs as a model on its own capital and adds its weights at each event"
                elif kind == "subtree":
                    how = "joins the book as its Nodes " + ", ".join(item["name"] for item in spec["subtree"]["nodes"])
                else:
                    continue
                notes.append(_note("info", _path(name, "Parts"), f"Node '{name}': the script {how}",
                                   fields.get("Parts", "")))
        parsed[name] = entry

    parents: dict[str, str] = {}
    for name, entry in parsed.items():
        for kind, child, _weight in entry["parts"]:
            if kind != "node":
                continue
            if child in parents and parents[child] != name:
                notes.append(_note("error", _path(name, "Parts"), f"Node '{child}' is a part of '{parents[child]}' and "
                                   f"of '{name}'; a Node has one parent", nodes[name].get("Parts", "")))
                bad.add(name)
            parents.setdefault(child, name)

    def root_of(name: str) -> str | None:
        seen = [name]
        while seen[-1] in parents:
            seen.append(parents[seen[-1]])
            if seen[-1] in seen[:-1]:
                return None
        return seen[-1]

    cycles: set[str] = set()
    for name in parsed:
        if root_of(name) is None and name not in cycles:
            chain = [name]
            while parents[chain[-1]] not in chain:
                chain.append(parents[chain[-1]])
            loop = chain[chain.index(parents[chain[-1]]):] + [parents[chain[-1]]]
            if set(loop) & cycles:
                continue
            cycles.update(loop)
            notes.append(_note("error", _path(name, "Parts"), "Nodes form a cycle: " + " -> ".join(reversed(loop)),
                               nodes[name].get("Parts", "")))
    roots = {name: root_of(name) for name in parsed if name not in cycles}

    def adds_slots(entry: Mapping[str, Any]) -> bool:
        return (entry["slot"] is None and not entry["overlays"] and all(kind == "node" for kind, *_ in entry["parts"])
                and (entry["combine"] is None or entry["combine"]["block"] == "weighted_sum"))

    for name, entry in parsed.items():
        parent = parents.get(name)
        if parent is None or not any(kind in _SCRIPT_KINDS for kind, *_ in entry["parts"]):
            continue
        if parent in parents or not adds_slots(parsed[parent]):
            notes.append(_note("error", _path(parent, "Parts"), f"Node '{name}' holds a Script part, so it is a root "
                               "or a part of a root that only adds its Node parts (no Slot, Combine other than Sum "
                               "or Overlays): put the overlay inside the script as its own Nodes, or use "
                               "EventOverlays at the root", nodes[parent].get("Parts", "")))
            bad.add(parent)
    for name, entry in parsed.items():
        if entry["events"] and name in parents:
            notes.append(_note("error", _path(name, "EventOverlays"), f"Node '{name}' is a part of '{parents[name]}'; "
                               "only a root Node takes EventOverlays", nodes[name]["EventOverlays"]))
            bad.add(name)

    def spec(name: str, weight: float) -> dict[str, Any]:
        entry = parsed[name]
        parts = [{"node": spec(child, child_weight)} if kind == "node" else {"script": child} if kind == "script"
                 else {**child, "weight": child_weight} for kind, child, child_weight in entry["parts"]]
        return {"name": name, "slot": entry["slot"], "weight": weight,
                "combine": entry["combine"] or {"block": "weighted_sum", "params": {}}, "parts": parts,
                "overlays": entry["overlays"]}

    def book_nodes(name: str, weight: float) -> list[dict[str, Any]]:
        """The book-level node specs the Node ``name`` stands for: a weights script's nodes, each times ``weight``,
        else the Node itself."""
        kind, child, _weight = parsed[name]["parts"][0]
        if kind == "subtree":
            return [{**item, "weight": item["weight"] * weight} for item in child["subtree"]["nodes"]]
        return [spec(name, weight)]

    def tree_names(name: str) -> list[str]:
        children = [child for kind, child, _ in parsed[name]["parts"] if kind == "node"]
        return [name] + [item for child in children for item in tree_names(child)]

    trees: dict[str, dict[str, Any]] = {}
    for root in sorted({root for root in roots.values() if root is not None}, key=list(parsed).index):
        if any(name in bad or name in cycles for name in tree_names(root)):
            continue
        entry = parsed[root]
        nodes_spec = ([item for _, child, weight in entry["parts"] for item in book_nodes(child, weight)]
                      if adds_slots(entry) else book_nodes(root, 1.0))
        tree = {"nodes": nodes_spec, "event_overlays": entry["events"]}
        try:
            book_from_spec(tree, stand_in=True)
        except (TypeError, ValueError) as exc:
            notes.append(_note("error", _path(root), f"Node '{root}': {_script_words(str(exc))}", root))
            continue
        trees[root] = tree

    slots: dict[str, Any] = {}

    def inherit(name: str, slot: Any) -> None:
        slots[name] = parsed[name]["slot"] or slot
        for kind, child, _ in parsed[name]["parts"]:
            if kind == "node":
                inherit(child, slots[name])

    for root in trees:
        inherit(root, None)
    return trees, {name: root for name, root in roots.items() if root is not None}, slots


def _context_axes(script: Any) -> dict[str, str]:
    return {label.casefold(): label for ensemble in script.ensembles for label, _ in ensemble.axes
            if not label.startswith("Ensemble(")}


def node_specs(script: Any, context: Mapping[str, Any], strategies: Iterable[Any], notes: list[Any]
               ) -> list[dict[str, Any]]:
    """The Column specs of the Node columns the script's strategies read (``RTSScript.node_reads``), in read order.
    A strategy whose ``Weights`` names a Node of one event (decision times, NextOpen) gets the fields of its one event, in place (the next
    bar's open, as ``pt.weights`` trades it). A strategy's Budget is the ``weight`` of the book it reads, as in
    ``pt.weights(..., weight=0.45)``. Also refuses a Node read with a QtyType other than Weight and warns of a
    root Node no strategy reads."""
    if not script.nodes:
        return []
    from photontest.columns import tree_column_spec
    from photontest.rts_import import _ci_get, _cn

    trees, roots, slots = node_trees(script.nodes, context, _context_axes(script), notes, script.node_files)
    # decision times or NextOpen: books of one event, the next bar's open
    timed = {roots[name] for name, slot in slots.items() if isinstance(slot, Mapping) or slot == NEXT_OPEN}
    read_roots = {roots.get(name) for name, _event in script.node_reads.values()}
    for root in trees:
        if root not in read_roots:
            notes.append(_note("warning", _path(root), f"Node '{root}' is read by no strategy; one that trades it "
                               f"says Weights: {root}", root))
    budgets: dict[str, float | None] = {}  # Node -> the Budget of the strategies that read it
    for strategy in strategies:
        fields = strategy.fields
        reads = [field for field in _EVENT_WORD if str(_ci_get(fields, field) or "").strip() in script.node_reads]
        qty_type = str(_ci_get(fields, "QtyType") or "Shares").strip()
        if reads and qty_type.casefold() != "weight":
            notes.append(_cn("error", strategy.name, "QtyType", f"{reads[0]} reads a Node, whose targets are fractions "
                             "of equity (0.25 = 25 %); set QtyType: Weight", qty_type))
        name = script.node_reads[str(_ci_get(fields, reads[0])).strip()][0] if reads else None
        for read in dict.fromkeys(script.node_reads[str(_ci_get(fields, field)).strip()][0] for field in reads):
            if strategy.budget is not None and roots.get(read, read) != read:
                notes.append(_note("error", _path(read), f"Node '{read}' is a part of Node '{roots[read]}', and the "
                                   f"Budget of strategy '{strategy.name}' scales a whole book: budget the strategy that "
                                   f"reads '{roots[read]}', or make '{read}' a Node of its own", read))
            if budgets.setdefault(read, strategy.budget) != strategy.budget:
                notes.append(_note("error", _path(read), f"Node '{read}' is read by strategies with different Budgets; "
                                   "a Node trades one part of the account, so write it once more for the other", read))
        if roots.get(name) not in timed:
            continue
        if _ci_get(fields, "Weights") is None:
            notes.append(_cn("error", strategy.name, reads[0], f"Node '{name}' has no close target (Slot: NextOpen or Times); "
                             f"write Weights: {name} in place of DynamicSizing, QtyType, TargetNextOpen and "
                             "TargetThisClose", name))
            continue
        for event in EVENTS:
            fields.pop(event.field)
        fields.update(Quantity=node_alias(name, EVENTS[0].field), EntryTime="NextOpen", ExitTime="NextOpen")
    specs = []
    for alias, (name, event) in script.node_reads.items():
        tree = trees.get(roots.get(name, ""))
        if tree is None or (roots[name] in timed and event != EVENTS[0].word):
            continue
        if roots[name] != name and _find_node(tree["nodes"], name) is None:
            notes.append(_note("error", _path(name), f"Node '{name}' holds a weights script, whose Nodes the book "
                               f"takes in its place ({name}__...); read the root Node instead", name))
            continue
        out = f"book_{event}" if roots[name] == name else f"{name}_{event}"
        params = None if budgets.get(name) is None else {"weight": budgets[name]}
        specs.append(tree_column_spec(alias, tree, out, params))
    return specs


def slot_notes(config: Mapping[str, Any]) -> list[Any]:
    """The slots of the Nodes an imported script reads against its bars (``config``'s run options): times that no
    session of the exchange has, daily slots on finer bars, and times without a calendar to place them on."""
    options = config.get("engine_options") or {}
    size, calendar, notes = options.get("timeframe"), options.get("calendar"), []
    given = options.get("flexdata_timeframe") or size  # the Import's bars
    daily = size is not None and intraday_minutes(size) is None

    def visit(item: Mapping[str, Any]) -> None:
        slot, path = item["slot"], _path(item["name"], "Slot")
        if isinstance(slot, Mapping):
            text = ", ".join(slot["at"])
            if daily:
                notes.append(_note("error", path, f"Node '{item['name']}': Slot: Times needs bars finer than a day; "
                                   f"this script has {size} bars (BarSize)", text))
            elif given != size:
                notes.append(_note("error", path, f"Node '{item['name']}': Slot: Times runs on the bars of the data: the "
                                   f"Import has {given} bars and Settings {size}; give both the same BarSize", text))
            elif not calendar:
                notes.append(_note("warning", path, f"Node '{item['name']}': Slot: Times is in the exchange's time; name "
                                   "the exchange in Settings (Calendar: XNYS for US stocks) or in the run option "
                                   "calendar, or the run stops", text))
            elif size:
                try:
                    check_slot(times(*slot["at"], flat=slot["flat"]), size, calendar)
                except ValueError as exc:
                    notes.append(_note("error", path, f"Node '{item['name']}', Slot: {exc}", text))
        elif slot in ("overnight", "day") and size is not None and not daily:
            notes.append(_note("error", path, f"Node '{item['name']}': the slot {slot} is for daily bars, and these are "
                               f'{size} bars. Say when it trades and when it is flat: Times("09:31", flat = "15:55"), '
                               "or without flat to hold overnight", slot))
        for part in item["parts"]:
            if "node" in part:
                visit(part["node"])

    seen = []
    for spec in options.get("feature_providers") or ():
        tree = spec["config"].get("tree")
        if tree and tree not in seen:
            seen.append(tree)
            for item in tree["nodes"]:
                visit(item)
    return notes


def _find_node(items: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """The node spec ``name`` among ``items`` and their child nodes, else None."""
    for item in items:
        if item["name"] == name:
            return item
        inner = _find_node([part["node"] for part in item["parts"] if "node" in part], name)
        if inner is not None:
            return inner
    return None


def node_tree_spec(path: str | Path, name: str) -> dict[str, Any]:
    """``photontest.tree.from_rts``: the tree spec of the Node ``name`` of the script ``path``."""
    from photontest.rts_import import (
        _ci_get, _convert_parameters, _lowered_rts, _resolve_effective_strategies, _resolve_static_numeric_context,
        _rts_data_and_library, parse_rts_file,
    )

    source = Path(path).expanduser().resolve()
    script = parse_rts_file(source)
    notes = list(script.source_notes)
    data_definitions, library = _rts_data_and_library(script, notes, source_path=source)
    context = _resolve_static_numeric_context(_convert_parameters(script.parameters), library, data_definitions,
                                              notes)
    found = next((item for item in script.nodes if item.casefold() == str(name).casefold()), None)
    trees, roots, slots = node_trees(script.nodes, context, _context_axes(script), notes, script.node_files)
    errors = [f"{note.path}: {note.message}" for note in notes
              if note.level == "error" and str(note.path).startswith("_portfolio.node.")]
    if found is None:
        errors.append(f"{source.name} has no Node {name!r}" + (f"; its Nodes are {', '.join(script.nodes)}"
                                                               if script.nodes else ""))
    if errors:
        raise ValueError("; ".join(errors))
    tree = trees.get(roots.get(found, ""))
    if tree is None:
        raise ValueError(f"Node {found!r} has no tree; see the script's other errors (photontest -check)")
    if roots[found] == found:
        size: list[Any] = []
        traders = _lowered_rts(script, _resolve_effective_strategies(script, size), context, size, mode="test").strategies
        wrong = [f"{note.path}: {note.message}" for note in size if note.level == "error" and "statsgroup." in str(note.path)]
        if wrong:
            raise ValueError("; ".join(wrong))
        budgets = {trader.budget for trader in traders for field in _EVENT_WORD
                   if script.node_reads.get(str(_ci_get(trader.fields, field) or "").strip(), ("",))[0] == found}
        if len(budgets) > 1:
            raise ValueError(f"Node {found!r} is read by strategies with different Budgets")
        return tree if budgets <= {None} else {"weight": budgets.pop(), **tree}
    item = _find_node(tree["nodes"], found)
    if item is None:
        raise ValueError(f"Node {found!r} holds a weights script, whose Nodes the book takes in its place; read the "
                         "root Node instead")
    return {"nodes": [{**item, "slot": slots[found], "weight": 1.0}], "event_overlays": []}
