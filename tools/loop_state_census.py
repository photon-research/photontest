"""List run_simulation names that can carry state from one bar to the next.

A name is a candidate when it is bound in run_simulation before the bar loop
and the bar loop, or a closure defined before the loop, rebinds it or changes
it in place; or when it is bound only inside the bar loop and a closure reads
it (the closure may run in the next bar before the loop rebinds it). Bindings
inside the ``if resume is not None:`` block are restores, not bindings. Each
candidate must be classified in
tools/loop_state_classification.txt (see its header); the test
tests/test_loop_state_census.py fails on unclassified or stale entries.

Usage: python tools/loop_state_census.py [--all]
"""
from __future__ import annotations

import argparse
import ast
import symtable
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "photontest" / "engine" / "driver.py"
CLASSIFICATION = REPO / "tools" / "loop_state_classification.txt"
CATEGORIES = ("carried", "loop_carried", "set_once", "scratch", "cache", "state_object")

MUTATING_METHODS = frozenset(
    {
        "append", "extend", "clear", "update", "pop", "popitem", "add", "discard",
        "setdefault", "insert", "remove", "sort", "fill", "resize", "put",
        "appendleft", "extendleft", "__setitem__", "__delitem__", "finish_period",
    }
)
MUTATING_NUMPY_FUNCS = frozenset({"copyto", "put", "place", "putmask", "fill_diagonal"})


@dataclass
class Candidate:
    name: str
    bound_at: list[int] = field(default_factory=list)
    changes: list[tuple[int, str, str]] = field(default_factory=list)  # (line, where, how)


def _function_node(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise LookupError(name)


def _bar_loop(func: ast.FunctionDef) -> ast.For:
    for node in func.body:
        if (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "t"
            and isinstance(node.iter, ast.Call)
            and getattr(node.iter.func, "id", None) == "range"
        ):
            return node
    raise LookupError("bar loop")


def _walk_scope(nodes):
    """Yield nodes of one scope, not descending into nested function bodies."""
    stack = list(reversed(list(nodes)))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))


def _target_names(target) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for elt in target.elts for n in _target_names(elt)]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return []


def _bound_names(nodes) -> dict[str, list[int]]:
    bound: dict[str, list[int]] = defaultdict(list)
    for node in _walk_scope(nodes):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                for name in _target_names(target):
                    bound[name].append(node.lineno)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            for name in _target_names(node.target):
                bound[name].append(node.lineno)
        elif isinstance(node, (ast.For, ast.comprehension)):
            for name in _target_names(node.target):
                bound[name].append(getattr(node, "lineno", 0))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            for name in _target_names(node.optional_vars):
                bound[name].append(node.optional_vars.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound[node.name].append(node.lineno)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound[(alias.asname or alias.name).split(".")[0]].append(node.lineno)
        elif isinstance(node, ast.NamedExpr):
            bound[node.target.id].append(node.lineno)
    return bound


def _root_name(node) -> str | None:
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _in_place_changes(nodes) -> list[tuple[str, int, str]]:
    """(name, line, how) for in-place changes of a name's object in one scope."""
    out: list[tuple[str, int, str]] = []
    for node in _walk_scope(nodes):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        for target in targets:
            for elt in (target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]):
                if isinstance(elt, (ast.Subscript, ast.Attribute)):
                    root = _root_name(elt)
                    if root:
                        out.append((root, node.lineno, "store"))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in MUTATING_METHODS:
                root = _root_name(node.func.value)
                if root:
                    out.append((root, node.lineno, f".{node.func.attr}()"))
            if node.func.attr in MUTATING_NUMPY_FUNCS and node.args:
                root = _root_name(node.args[0])
                if root:
                    out.append((root, node.lineno, f"np.{node.func.attr}()"))
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "out":
                    root = _root_name(keyword.value)
                    if root:
                        out.append((root, node.lineno, "out="))
    return out


def _closures(nodes) -> list[ast.FunctionDef]:
    """Function definitions anywhere in the given region, including nested ones."""
    return [
        node
        for node in (n for top in nodes for n in ast.walk(top))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _is_resume_block(node: ast.stmt) -> bool:
    test = getattr(node, "test", None)
    return (
        isinstance(node, ast.If)
        and isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "resume"
        and isinstance(test.ops[0], ast.IsNot)
    )


def _closure_free_names(source: str) -> set[str]:
    table = symtable.symtable(source, str(DRIVER), "exec")
    run = next(c for c in table.get_children() if c.get_name() == "run_simulation")
    free: set[str] = set()
    stack = list(run.get_children())
    while stack:
        child = stack.pop()
        if child.get_type() == "function":
            free.update(child.get_frees())
        stack.extend(child.get_children())
    return free


def census() -> dict[str, Candidate]:
    source = DRIVER.read_text(encoding="utf-8")
    tree = ast.parse(source)
    func = _function_node(tree, "run_simulation")
    loop = _bar_loop(func)
    index = func.body.index(loop)
    pre_loop = [node for node in func.body[:index] if not _is_resume_block(node)]
    params = [a.arg for a in func.args.args + func.args.kwonlyargs]

    bound = _bound_names(pre_loop)
    for name in params:
        bound[name].append(func.lineno)
    candidates: dict[str, Candidate] = {}

    def note(name: str, line: int, where: str, how: str) -> None:
        if name not in bound:
            return
        candidate = candidates.setdefault(name, Candidate(name, sorted(set(bound[name]))))
        candidate.changes.append((line, where, how))

    # Names bound only inside the loop that a closure reads.
    loop_body = list(loop.body) + list(loop.orelse)
    free = _closure_free_names(source)
    for name, lines in _bound_names(loop_body).items():
        if name not in bound and name in free and name != "t":
            candidates[name] = Candidate(name, [], [(min(lines), "loop", "bound in loop, read by a closure")])

    # The bar loop: rebinding and in-place changes (nested defs excluded here).
    for name, lines in _bound_names(loop_body).items():
        for line in lines:
            note(name, line, "loop", "rebind")
    for name, line, how in _in_place_changes(loop_body):
        note(name, line, "loop", how)

    # Closures anywhere in run_simulation: nonlocal rebinding and in-place
    # changes of names they do not bind themselves.
    for closure in _closures(func.body):
        local = set(_bound_names(closure.body)) | {
            a.arg for a in closure.args.args + closure.args.kwonlyargs
        }
        if closure.args.vararg:
            local.add(closure.args.vararg.arg)
        if closure.args.kwarg:
            local.add(closure.args.kwarg.arg)
        nonlocals = {
            name
            for node in _walk_scope(closure.body)
            if isinstance(node, ast.Nonlocal)
            for name in node.names
        }
        where = f"closure {closure.name}@{closure.lineno}"
        for name, lines in _bound_names(closure.body).items():
            if name in nonlocals:
                for line in lines:
                    note(name, line, where, "nonlocal rebind")
        for name, line, how in _in_place_changes(closure.body):
            if name not in local or name in nonlocals:
                note(name, line, where, how)
    return candidates


def load_classification() -> dict[str, tuple[str, str]]:
    table: dict[str, tuple[str, str]] = {}
    for raw in CLASSIFICATION.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, category, *note = [part.strip() for part in line.split("|")]
        if category not in CATEGORIES:
            raise ValueError(f"{name}: unknown category {category!r}")
        table[name] = (category, note[0] if note else "")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="also list classified names")
    args = parser.parse_args()
    candidates = census()
    table = load_classification() if CLASSIFICATION.exists() else {}
    unclassified = sorted(set(candidates) - set(table))
    stale = sorted(set(table) - set(candidates))
    for name in sorted(candidates) if args.all else unclassified:
        c = candidates[name]
        category = table.get(name, ("UNCLASSIFIED", ""))[0]
        changes = ", ".join(f"{line}:{where}:{how}" for line, where, how in sorted(set(c.changes))[:6])
        more = "" if len(set(c.changes)) <= 6 else f" (+{len(set(c.changes)) - 6})"
        print(f"{name} [{category}] bound {c.bound_at[:3]} changed {changes}{more}")
    for name in stale:
        print(f"STALE {name}")
    print(f"candidates={len(candidates)} unclassified={len(unclassified)} stale={len(stale)}")
    return 1 if unclassified or stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
