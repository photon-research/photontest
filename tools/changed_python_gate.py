"""Compile every Python file changed between two explicit Git revisions.

The emitted JSON is a deterministic, reviewable manifest.  Deleted Python files
remain in the manifest but are not compiled.  ``--include-untracked`` is a local
worktree aid and is intentionally opt-in; CI should compare immutable revisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable


SCHEMA_VERSION = "photontest.changed-python-compile-manifest.v1"


class ChangedPythonGateError(RuntimeError):
    """Raised when the changed-file set cannot form a valid compile gate."""


class NoPythonChangesError(ChangedPythonGateError):
    """Raised when a strict gate discovers no changed Python files."""


@dataclass(frozen=True)
class Change:
    status: str
    path: str
    old_path: str | None = None
    source: str = "revision_diff"


def _git(repo: Path, *args: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ChangedPythonGateError(message or f"git {' '.join(args)} failed")
    return completed.stdout


def _canonical_path(raw: str) -> str:
    path = PurePosixPath(raw.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ChangedPythonGateError(f"unsafe repository path: {raw!r}")
    return path.as_posix()


def _parse_name_status(payload: bytes) -> list[Change]:
    fields = payload.decode("utf-8", errors="surrogateescape").split("\0")
    if fields and fields[-1] == "":
        fields.pop()
    changes: list[Change] = []
    i = 0
    while i < len(fields):
        status_token = fields[i]
        i += 1
        status = status_token[:1]
        if status in {"R", "C"}:
            if i + 1 >= len(fields):
                raise ChangedPythonGateError("truncated Git rename/copy record")
            old_path = _canonical_path(fields[i])
            path = _canonical_path(fields[i + 1])
            i += 2
            changes.append(Change(status=status, path=path, old_path=old_path))
        else:
            if i >= len(fields):
                raise ChangedPythonGateError("truncated Git name-status record")
            path = _canonical_path(fields[i])
            i += 1
            changes.append(Change(status=status, path=path))
    return changes


def discover_changes(
    repo: Path,
    *,
    base: str,
    head: str,
    include_untracked: bool = False,
) -> tuple[str, str, list[Change]]:
    repo = repo.resolve()
    base_sha = _git(repo, "rev-parse", "--verify", f"{base}^{{commit}}").decode().strip()
    head_sha = _git(repo, "rev-parse", "--verify", f"{head}^{{commit}}").decode().strip()
    changes = _parse_name_status(
        _git(
            repo,
            "diff",
            "--name-status",
            "-z",
            "--find-renames",
            base_sha,
            head_sha,
            "--",
        )
    )
    if include_untracked:
        raw = _git(repo, "ls-files", "--others", "--exclude-standard", "-z", "--", "*.py")
        for value in raw.decode("utf-8", errors="surrogateescape").split("\0"):
            if value:
                changes.append(
                    Change(status="?", path=_canonical_path(value), source="local_untracked")
                )
    python_changes: list[Change] = []
    for change in changes:
        if change.path.endswith(".py"):
            python_changes.append(change)
        elif change.old_path and change.old_path.endswith(".py"):
            # A Python file renamed to a non-Python path is a Python deletion for
            # gate purposes.  Keep the removed path visible without compiling the
            # non-Python destination.
            python_changes.append(Change(status="D", path=change.old_path))
    python_changes.sort(key=lambda item: (item.path, item.status, item.old_path or "", item.source))
    return base_sha, head_sha, python_changes


def _source_for_change(repo: Path, head_sha: str, change: Change) -> bytes:
    if change.source == "local_untracked":
        return (repo / Path(change.path)).read_bytes()
    return _git(repo, "show", f"{head_sha}:{change.path}")


def build_manifest(
    repo: Path,
    *,
    base: str,
    head: str,
    include_untracked: bool = False,
    fail_on_empty: bool = True,
) -> dict:
    repo = repo.resolve()
    base_sha, head_sha, changes = discover_changes(
        repo, base=base, head=head, include_untracked=include_untracked
    )
    if not changes and fail_on_empty:
        raise NoPythonChangesError("changed-Python gate discovered zero Python files")

    entries: list[dict] = []
    failures: list[dict] = []
    compiled_count = 0
    for change in changes:
        entry = {
            "change": change.status,
            "compile_status": "not_applicable" if change.status == "D" else "pending",
            "old_path": change.old_path,
            "path": change.path,
            "source": change.source,
        }
        if change.status != "D":
            try:
                source = _source_for_change(repo, head_sha, change)
                # ``compile`` accepts bytes and honors a PEP 263 encoding cookie.
                compile(source, change.path, "exec", dont_inherit=True)
                entry["compile_status"] = "passed"
                entry["sha256"] = hashlib.sha256(source).hexdigest()
                compiled_count += 1
            except Exception as exc:  # surfaced in the deterministic gate report
                entry["compile_status"] = "failed"
                entry["error"] = f"{type(exc).__name__}: {exc}"
                failures.append({"path": change.path, "error": entry["error"]})
        entries.append(entry)

    return {
        "base_sha": base_sha,
        "changed_python_count": len(entries),
        "compiled_count": compiled_count,
        "entries": entries,
        "failures": failures,
        "head_sha": head_sha,
        "include_untracked": bool(include_untracked),
        "schema_version": SCHEMA_VERSION,
        "status": "failed" if failures else "passed",
    }


def _write_manifest(manifest: dict, output: str) -> None:
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if output == "-":
        sys.stdout.write(text)
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base", required=True, help="base Git revision")
    parser.add_argument("--head", required=True, help="head Git revision")
    parser.add_argument("--include-untracked", action="store_true")
    parser.add_argument("--allow-empty", action="store_true")
    parser.add_argument("--output", default="-", help="JSON path, or '-' for stdout")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        manifest = build_manifest(
            args.repo,
            base=args.base,
            head=args.head,
            include_untracked=args.include_untracked,
            fail_on_empty=not args.allow_empty,
        )
    except ChangedPythonGateError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    _write_manifest(manifest, args.output)
    return 1 if manifest["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
