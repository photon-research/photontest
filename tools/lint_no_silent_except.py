"""AST lint: forbid NEW silent money-path catches in engine + live daemon.

Usage (CI):  python tools/lint_no_silent_except.py photontest/engine photontest_live/daemon
Exits non-zero and prints file:line for each violation.
"""
from __future__ import annotations

import ast
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

_SURFACE_CALLS = {"warn", "warning", "error", "critical", "exception", "emit", "log",
                  "_emit_runtime_warning", "_emit_build_warning", "fail_closed"}


@dataclass(frozen=True)
class Hit:
    path: str
    line: int
    kind: str
    scope: str
    body_hash: str
    occurrence: int = 1

    @property
    def identity(self) -> str:
        return (
            f"{self.path}::{self.scope}::{self.kind}::"
            f"{self.body_hash}.{self.occurrence}"
        )


def _body_surfaces_or_raises(body: list[ast.stmt]) -> bool:
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in _SURFACE_CALLS:
                return True
    return False


def _is_silent_constant_return(body: list[ast.stmt]) -> bool:
    stmts = [s for s in body if not (isinstance(s, ast.Expr)
             and isinstance(getattr(s, "value", None), ast.Constant))]
    if len(stmts) == 1 and isinstance(stmts[0], ast.Return):
        return isinstance(stmts[0].value, ast.Constant) or stmts[0].value is None
    if len(stmts) == 1 and isinstance(stmts[0], (ast.Pass, ast.Continue)):
        return True
    return False


def _definition_spans(tree: ast.AST) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append(
                (
                    node.lineno,
                    getattr(node, "end_lineno", node.lineno),
                    node.name,
                )
            )
    return spans


def _scope_for_line(spans: list[tuple[int, int, str]], line: int) -> str:
    enclosing = [
        (start, end, name)
        for start, end, name in spans
        if start <= line <= end
    ]
    if not enclosing:
        return "<module>"
    enclosing.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    return ".".join(name for _, _, name in enclosing)


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }


def _handler_body_hash(
    node: ast.ExceptHandler,
    parents: dict[ast.AST, ast.AST] | None = None,
) -> str:
    parent = (parents or {}).get(node)
    guarded_body = (
        parent.body
        if isinstance(parent, (ast.Try, ast.TryStar))
        else []
    )
    normalized = ast.dump(
        ast.Module(body=[*guarded_body, *node.body], type_ignores=[]),
        annotate_fields=True,
        include_attributes=False,
    ).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:16]


def find_silent_excepts(source: str, path: str) -> list[Hit]:
    tree = ast.parse(source)
    spans = _definition_spans(tree)
    parents = _parent_map(tree)
    hits: list[Hit] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        is_bare = node.type is None
        is_broad = isinstance(node.type, ast.Name) and node.type.id == "Exception"
        if not (is_bare or is_broad):
            continue
        if _body_surfaces_or_raises(node.body):
            continue
        if is_bare and (_is_silent_constant_return(node.body)
                        or all(isinstance(s, (ast.Pass, ast.Continue)) for s in node.body)):
            kind = "bare_except"
        elif is_bare:
            kind = "bare_except"
        elif _is_silent_constant_return(node.body):
            kind = "silent_constant_return"
        else:
            continue
        hits.append(
            Hit(
                path=path,
                line=node.lineno,
                kind=kind,
                scope=_scope_for_line(spans, node.lineno),
                body_hash=_handler_body_hash(node, parents),
            )
        )
    occurrences: dict[tuple[str, str, str], int] = {}
    resolved: list[Hit] = []
    for hit in sorted(hits, key=lambda item: item.line):
        key = (hit.scope, hit.kind, hit.body_hash)
        occurrence = occurrences.get(key, 0) + 1
        occurrences[key] = occurrence
        resolved.append(
            Hit(
                path=hit.path,
                line=hit.line,
                kind=hit.kind,
                scope=hit.scope,
                body_hash=hit.body_hash,
                occurrence=occurrence,
            )
        )
    return resolved


def load_allowlist(lines) -> set[tuple[str, int] | str]:
    """Parse stable identities and legacy ``path:line`` entries."""
    allow: set[tuple[str, int] | str] = set()
    for raw in lines or []:
        s = str(raw).split("#", 1)[0].strip()
        if not s:
            continue
        if s.count("::") == 3:
            path, scope, kind, body_identity = s.split("::")
            body_hash, separator, occurrence = body_identity.partition(".")
            if (
                path
                and scope
                and kind in {"bare_except", "silent_constant_return"}
                and len(body_hash) == 16
                and all(char in "0123456789abcdef" for char in body_hash)
                and separator == "."
                and occurrence.isdigit()
                and int(occurrence) > 0
            ):
                allow.add(s)
            continue
        if ":" not in s:
            continue
        path, _, ln = s.rpartition(":")
        try:
            allow.add((path.strip(), int(ln.strip())))
        except Exception:
            continue
    return allow


def filter_allowlisted(hits, allow):
    """Drop only handlers matching an exact stable or legacy identity."""
    identities = allow or set()
    return [
        hit
        for hit in hits
        if hit.identity not in identities and (hit.path, hit.line) not in identities
    ]


_DEFAULT_ALLOWLIST = Path("tools/lint_no_silent_except_allowlist.txt")


def main(argv: list[str]) -> int:
    args = list(argv)
    if args and (
        Path(args[0]).name == Path(__file__).name
        or args[0] in {"lint", "lint_no_silent_except"}
    ):
        args = args[1:]
    allowlist_path: Path | None = None
    if "--allowlist" in args:
        i = args.index("--allowlist")
        allowlist_path = Path(args[i + 1])
        del args[i:i + 2]
    elif _DEFAULT_ALLOWLIST.exists():
        allowlist_path = _DEFAULT_ALLOWLIST

    roots = [Path(a) for a in args] or [Path("photontest/engine"),
                                        Path("photontest_live/daemon")]
    all_hits: list[Hit] = []
    scanned = 0
    for root in roots:
        if root.is_file():
            files = [root] if root.suffix == ".py" else []
        elif root.is_dir():
            files = sorted(root.rglob("*.py"))
        else:
            print(f"{root.as_posix()}: path does not exist", file=sys.stderr)
            return 2
        for py in files:
            scanned += 1
            all_hits += find_silent_excepts(
                py.read_text(encoding="utf-8"), py.as_posix()
            )

    if scanned == 0:
        print("silent-except lint scanned zero Python files", file=sys.stderr)
        return 2

    if allowlist_path and allowlist_path.exists():
        allow = load_allowlist(allowlist_path.read_text(encoding="utf-8").splitlines())
        all_hits = filter_allowlisted(all_hits, allow)

    for h in all_hits:
        print(
            f"{h.path}:{h.line}: silent money-path catch ({h.kind}); "
            f"identity={h.identity}"
        )
    return 1 if all_hits else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
