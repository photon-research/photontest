"""Broad exception-handler audit for engine/live hardening.

This is an inventory/triage helper, not a replacement for
``tools/lint_no_silent_except.py``. The lint remains the hard gate for new
silent money-path catches; this helper classifies all broad handlers so the
remaining exception debt can be reviewed by risk class.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import ast
import json
import sys
from typing import Iterable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.lint_no_silent_except import (
    _body_surfaces_or_raises,
    _definition_spans,
    _handler_body_hash,
    _parent_map,
    _scope_for_line,
    find_silent_excepts,
    load_allowlist,
)


@dataclass(frozen=True)
class ExceptionHandlerAuditHit:
    path: str
    line: int
    kind: str
    classification: str
    scope: str
    risk_hint: str
    identity: str


_EXECUTION_ADJACENT_SCOPE_KEYWORDS = (
    "submit",
    "cancel",
    "reconcile",
    "fill",
    "order",
    "broker",
    "sync",
    "kill",
    "breaker",
    "parity",
    "approval",
    "risk",
    "execute",
    "execution",
    "run",
)


def _iter_python_files(paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.py")))
        elif path.suffix == ".py":
            files.append(path)
    return files


def _path_key(path: Path, root: Path | None) -> str:
    if root is None:
        return str(path)
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _handler_kind(node: ast.ExceptHandler) -> str | None:
    if node.type is None:
        return "bare_except"
    if isinstance(node.type, ast.Name) and node.type.id == "Exception":
        return "except_exception"
    return None


def _risk_hint(path_key: str, scope: str) -> str:
    text = f"{path_key} {scope}".lower()
    if any(keyword in text for keyword in _EXECUTION_ADJACENT_SCOPE_KEYWORDS):
        return "execution_adjacent"
    return "general"


def classify_broad_exception_handlers(
    paths: Iterable[str | Path],
    *,
    allowlist: set[tuple[str, int]] | None = None,
    root: str | Path | None = None,
) -> list[ExceptionHandlerAuditHit]:
    """Classify broad exception handlers under ``paths``.

    Classifications:
    - ``silent_unallowlisted``: would be flagged by the no-silent lint.
    - ``silent_allowlisted``: lint-flagged, but line-pinned as reviewed best-effort.
    - ``surfaced_or_raises``: logs/warns/emits or raises.
    - ``ambiguous_unsurfaced``: broad handler is not silent-constant, but also does
      not obviously surface or raise. This needs human review before cleanup claims.
    """
    allow = allowlist or set()
    root_path = Path(root) if root is not None else None
    hits: list[ExceptionHandlerAuditHit] = []
    for py in _iter_python_files(paths):
        source = py.read_text(encoding="utf-8")
        path_key = _path_key(py, root_path)
        silent_by_line = {
            hit.line: hit for hit in find_silent_excepts(source, path_key)
        }
        tree = ast.parse(source)
        parents = _parent_map(tree)
        spans = _definition_spans(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            kind = _handler_kind(node)
            if kind is None:
                continue
            key = (path_key, node.lineno)
            silent_hit = silent_by_line.get(node.lineno)
            if silent_hit is not None:
                classification = (
                    "silent_allowlisted"
                    if key in allow or silent_hit.identity in allow
                    else "silent_unallowlisted"
                )
            elif _body_surfaces_or_raises(node.body):
                classification = "surfaced_or_raises"
            else:
                classification = "ambiguous_unsurfaced"
            scope = _scope_for_line(spans, node.lineno)
            hits.append(
                ExceptionHandlerAuditHit(
                    path=path_key,
                    line=node.lineno,
                    kind=kind,
                    classification=classification,
                    scope=scope,
                    risk_hint=_risk_hint(path_key, scope),
                    identity=(
                        silent_hit.identity
                        if silent_hit is not None
                        else (
                            f"{path_key}::{scope}::{kind}::"
                            f"{_handler_body_hash(node, parents)}.1"
                        )
                    ),
                )
            )
    return sorted(hits, key=lambda hit: (hit.path, hit.line))


def summarize_exception_audit(
    hits: Iterable[ExceptionHandlerAuditHit],
) -> dict[str, int]:
    summary = {
        "total": 0,
        "silent_unallowlisted": 0,
        "silent_allowlisted": 0,
        "surfaced_or_raises": 0,
        "ambiguous_unsurfaced": 0,
    }
    for hit in hits:
        summary["total"] += 1
        summary[hit.classification] = summary.get(hit.classification, 0) + 1
    return summary


def summarize_exception_risk_hints(
    hits: Iterable[ExceptionHandlerAuditHit],
) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for hit in hits:
        bucket = summary.setdefault(hit.classification, {})
        bucket[hit.risk_hint] = bucket.get(hit.risk_hint, 0) + 1
    return summary


def _format_text(hits: list[ExceptionHandlerAuditHit]) -> str:
    summary = summarize_exception_audit(hits)
    lines = ["Exception handler audit summary:"]
    for key in sorted(summary):
        lines.append(f"- {key}: {summary[key]}")
    lines.append("")
    lines.append("Handlers:")
    for hit in hits:
        lines.append(
            f"{hit.path}:{hit.line}: {hit.kind} {hit.classification} "
            f"[{hit.risk_hint}] {hit.scope}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", default=["photontest_live/daemon"])
    parser.add_argument(
        "--allowlist",
        default="tools/lint_no_silent_except_allowlist.txt",
        help="Line-pinned allowlist used by tools/lint_no_silent_except.py.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON.")
    args = parser.parse_args(argv)

    allowlist_path = Path(args.allowlist)
    allow = (
        load_allowlist(allowlist_path.read_text(encoding="utf-8").splitlines())
        if allowlist_path.exists()
        else set()
    )
    hits = classify_broad_exception_handlers(args.paths, allowlist=allow, root=Path.cwd())
    payload = {
        "summary": summarize_exception_audit(hits),
        "risk_summary": summarize_exception_risk_hints(hits),
        "handlers": [asdict(hit) for hit in hits],
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_text(hits))
    return 1 if payload["summary"].get("silent_unallowlisted", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
