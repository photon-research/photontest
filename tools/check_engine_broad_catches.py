"""Verify every broad engine exception handler has a stable classification key."""
from __future__ import annotations

import argparse
import ast
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path


ALLOWED_DISPOSITIONS = {
    "best_effort_diagnostic",
    "defensive_conversion",
    "optional_dependency",
    "surfaced_degraded_outcome",
}


@dataclass(frozen=True)
class Catch:
    path: str
    line: int
    function: str
    body_hash: str
    occurrence: int
    kind: str

    @property
    def key(self) -> str:
        return f"{self.path}::{self.function}::{self.body_hash}::{self.occurrence}"


def _handler_kind(node: ast.ExceptHandler) -> str | None:
    if node.type is None:
        return "bare_except"
    if isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"}:
        return "broad_exception"
    return None


def _body_hash(node: ast.ExceptHandler) -> str:
    options = {"show_empty": True} if sys.version_info >= (3, 13) else {}  # 3.13 omits empty fields by default
    body = ast.dump(ast.Module(body=node.body, type_ignores=[]), include_attributes=False, **options)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def discover(root: Path, *, repo: Path) -> list[Catch]:
    catches: list[Catch] = []

    def visit(node: ast.AST, scopes: tuple[str, ...], rel: str) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes = (*scopes, node.name)
        if isinstance(node, ast.ExceptHandler):
            kind = _handler_kind(node)
            if kind:
                catches.append(
                    Catch(rel, node.lineno, ".".join(scopes) or "<module>", _body_hash(node), 0, kind)
                )
        for child in ast.iter_child_nodes(node):
            visit(child, scopes, rel)

    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.resolve().relative_to(repo.resolve()).as_posix()
        visit(tree, (), rel)
    counts: dict[tuple[str, str, str], int] = {}
    with_occurrences = []
    for item in sorted(catches, key=lambda catch: (catch.path, catch.line, catch.kind)):
        identity = (item.path, item.function, item.body_hash)
        occurrence = counts.get(identity, 0) + 1
        counts[identity] = occurrence
        with_occurrences.append(
            Catch(item.path, item.line, item.function, item.body_hash, occurrence, item.kind)
        )
    return with_occurrences


def load_manifest(path: Path) -> tuple[dict[str, tuple[str, str, str]], list[str]]:
    rows: dict[str, tuple[str, str, str]] = {}
    errors: list[str] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = [part.strip() for part in stripped.split("|", 3)]
        if len(parts) != 4 or "::" not in parts[0]:
            errors.append(f"{path.as_posix()}:{line_number}: malformed classification")
            continue
        key = parts[0]
        kind, disposition, reason = parts[1:]
        if key in rows:
            errors.append(f"{path.as_posix()}:{line_number}: duplicate classification {key}")
        elif disposition not in ALLOWED_DISPOSITIONS:
            errors.append(f"{path.as_posix()}:{line_number}: invalid disposition {disposition!r}")
        elif not reason:
            errors.append(f"{path.as_posix()}:{line_number}: empty reason")
        else:
            rows[key] = (kind, disposition, reason)
    return rows, errors


def check(root: Path, manifest: Path, *, repo: Path) -> list[str]:
    actual_items = discover(root, repo=repo)
    actual: dict[str, Catch] = {}
    errors: list[str] = []
    for item in actual_items:
        actual[item.key] = item
    classified, manifest_errors = load_manifest(manifest)
    errors.extend(manifest_errors)
    for key, item in actual.items():
        row = classified.get(key)
        if row is None:
            errors.append(f"{key}: unclassified {item.kind}")
        elif row[0] != item.kind:
            errors.append(f"{key}: kind changed from {row[0]} to {item.kind}")
    for key in classified.keys() - actual.keys():
        errors.append(f"{key}: stale broad-catch classification")
    return sorted(errors)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--root", type=Path, default=Path("photontest/engine"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("tools/engine_broad_catch_classification.txt"),
    )
    args = parser.parse_args(argv)
    errors = check(args.repo / args.root, args.repo / args.manifest, repo=args.repo)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
