#!/usr/bin/env python3
"""A shared store of numba's compiled engine, so a new worktree does not recompile it (593 s cold, 14 s warm).

A stale compiled engine would silently give wrong backtest results, so every rule here prefers a miss.

Key: sha256 of a schema version, the Python, numba, numpy and llvmlite versions, the NUMBA_* settings (except thread
settings), and the path and content of every file in the import closure. The closure is every package file reachable
from a module that imports numba. It is recomputed from the tree each time, because numba keys a function only on its
own source file and the engine's dependency lists (engine/numba_cache.py) are incomplete. A package file that does not
parse is a miss: it could import numba or change the closure.

seed: on a key hit, replaces the tree's numba cache with independent clones from the store, then gives each closure
source the modification time the cache was built against, which is what numba's stamps compare. A miss changes nothing.
publish: the lane stores a cache only when this tree started with none and `photontest warmup` alone filled it, never
after tests ran, because a test can compile under a patched constant the key cannot see. Every cache file must also have
been written after the last change to every closure source.
Change time counts as well as modification time, so a source restored with an old date (`cp -p`, `rsync -t`) still
blocks publishing. A long-lived tree whose cache predates an edit can hold stale code and never publishes.

Store: ~/.cache/photontest/compile-cache/<key>/, newest 6 keys. A NUMBA_CACHE_DIR setting turns this tool off.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import suppress
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
STORE = Path.home() / ".cache" / "photontest" / "compile-cache"
SCHEMA = 1
KEEP_KEYS = 6
PACKAGE = "photontest"
# Thread settings do not change generated code. NUMBA_CACHE_DIR turns this tool off.
IGNORED_NUMBA_SETTINGS = {"NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER", "NUMBA_THREADING_LAYER_PRIORITY",
                          "NUMBA_CACHE_DIR"}
CACHE_SUFFIXES = (".nbc", ".nbi", ".stamp")  # the order files go live: an index never precedes its data
FICLONE = 0x40049409
DYNAMIC_IMPORT = re.compile(r"\b(import_module|__import__)\s*\(")
MODULE_STRING = re.compile(r"\.*[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")
STALE_TEMP_SECONDS = 86_400


class CacheMiss(Exception):
    """The tree cannot use or fill the store; the reason is the message."""


class _SourcesChanged(Exception):
    """A source was edited while seeding. The store entry is still good; this tree must go cold."""


def _module_file(tree: Path, parts: list[str]) -> Path | None:
    base = tree.joinpath(*parts)
    for candidate in (base.with_name(base.name + ".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _parse(path: Path) -> tuple[str, ast.Module]:
    try:
        text = path.read_text(encoding="utf-8")
        return text, ast.parse(text)
    except (OSError, SyntaxError, ValueError) as error:
        raise CacheMiss(f"cannot parse {path.name}: {error}") from error


def _imports_numba(module: ast.Module) -> bool:
    for node in ast.walk(module):
        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "numba" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "numba":
            return True
    return False


def _imported_modules(text: str, module: ast.Module, package: list[str]) -> set[tuple[str, ...]]:
    """Dotted names this file may import, as parts. A file that imports by string (the package's lazy exports) counts
    every string in it that looks like a module, so a lazily imported file stays in the closure."""
    names: set[tuple[str, ...]] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            names |= {tuple(alias.name.split(".")) for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level > len(package):
                continue
            base = package[:len(package) - node.level + 1] if node.level else []
            base = [*base, *(node.module.split(".") if node.module else [])]
            names.add(tuple(base))
            names |= {(*base, alias.name) for alias in node.names if alias.name != "*"}
    if DYNAMIC_IMPORT.search(text):
        for node in ast.walk(module):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and MODULE_STRING.fullmatch(node.value):
                dots = len(node.value) - len(node.value.lstrip("."))
                parts = node.value.lstrip(".").split(".")
                names.add(tuple(parts))
                if dots <= len(package):
                    names.add((*package[:len(package) - max(dots, 1) + 1], *parts))
    return {name for name in names if name and name[0] == PACKAGE}


def closure(tree: Path) -> list[str]:
    """Sorted relative paths of every package file reachable from a module that imports numba, with parent packages."""
    package_root = tree / PACKAGE
    if not (package_root / "__init__.py").is_file():
        raise CacheMiss(f"no {PACKAGE} package in {tree}")
    parsed = {path: _parse(path) for path in package_root.rglob("*.py") if "__pycache__" not in path.parts}
    todo = [path for path, (_, module) in parsed.items() if _imports_numba(module)]
    seen: set[Path] = set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        parts = list(path.relative_to(tree).with_suffix("").parts)
        package = parts[:-1]  # for __init__.py the last part is "__init__", so this is the package itself
        for depth in range(1, len(package) + 1):
            parent = tree.joinpath(*package[:depth], "__init__.py")
            if parent.is_file():
                todo.append(parent)
        text, module = parsed[path]
        for name in _imported_modules(text, module, package):
            found = _module_file(tree, list(name))
            if found in parsed:
                todo.append(found)
    return sorted(path.relative_to(tree).as_posix() for path in seen)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _environment() -> dict:
    return {
        "schema": SCHEMA,
        "python": sys.version,
        "implementation": sys.implementation.cache_tag,
        "machine": platform.machine(),
        "packages": {name: metadata.version(name) for name in ("numba", "numpy", "llvmlite")},
        "numba_settings": {name: value for name, value in sorted(os.environ.items())
                           if name.startswith("NUMBA_") and name not in IGNORED_NUMBA_SETTINGS},
    }


def compute_key(tree: Path) -> tuple[str, list[str]]:
    files = closure(tree)
    digest = hashlib.sha256(json.dumps(_environment(), sort_keys=True).encode())
    for relative in files:
        digest.update(f"{relative}\0{_sha256(tree / relative)}\n".encode())
    return digest.hexdigest(), files


def _cache_files(tree: Path) -> list[Path]:
    found = []
    for folder, _, names in os.walk(tree / PACKAGE):
        if os.path.basename(folder) == "__pycache__":
            found += [Path(folder, name) for name in names if name.endswith(CACHE_SUFFIXES)]
    return found


def _source_changed_ns(tree: Path, files: list[str]) -> int:
    """The latest modification or change time of the closure. Change time cannot be set back."""
    stats = [(tree / relative).stat() for relative in files]
    return max(max(stat.st_mtime_ns, stat.st_ctime_ns) for stat in stats)


def _compiled_bytes(paths: list[Path]) -> int:
    return sum(path.stat().st_size for path in paths if path.suffix == ".nbc")


def _publish_problem(tree: Path, files: list[str], cached: list[Path]) -> str | None:
    """Why this tree's cache cannot be trusted to match its current sources."""
    if not any(path.suffix == ".nbc" for path in cached):
        return "nothing compiled"
    closure_files = set(files)
    for path in cached:
        if path.suffix == ".stamp":
            continue
        source = (path.parent.parent / f"{path.name.split('.')[0]}.py").relative_to(tree).as_posix()
        if source not in closure_files:
            return f"{path.name} was compiled from {source}, which is outside the closure"
    newest_source = _source_changed_ns(tree, files)
    oldest_cache = min(path.stat().st_mtime_ns for path in cached)
    if oldest_cache <= newest_source:
        return "a cache file is older than a source, so it may hold stale code"
    return None


def _clone(source: Path, target: Path) -> None:
    """An independent copy: a reflink where the filesystem has them, otherwise a normal copy. Never a hardlink."""
    with source.open("rb") as reader, target.open("xb") as writer:
        try:
            import fcntl
            fcntl.ioctl(writer.fileno(), FICLONE, reader.fileno())
        except (ImportError, OSError):
            shutil.copyfileobj(reader, writer)


def _read_manifest(entry: Path, key: str) -> dict | None:
    """The entry's manifest, or None when it is missing, interrupted or corrupt."""
    try:
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
        if manifest["schema"] != SCHEMA or manifest["key"] != key:
            return None
        for relative, info in manifest["files"].items():
            parts = Path(relative).parts
            if parts[0] != PACKAGE or ".." in parts or parts[-2] != "__pycache__" \
                    or not relative.endswith(CACHE_SUFFIXES):
                return None
            if (entry / "files" / relative).stat().st_size != info["size"]:
                return None
        if not all(isinstance(value, int) for value in manifest["closure"].values()):
            return None
        return manifest
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None


def seed(tree: Path) -> tuple[str, str | None]:
    """Returns (what happened, key). The key is set only on a miss in a tree with no cache: warmup then fills it from
    clean sources and the lane may publish it. Anything already in a tree may have been compiled during a test."""
    if os.environ.get("NUMBA_CACHE_DIR"):
        return "skipped: NUMBA_CACHE_DIR is set", None
    try:
        key, files = compute_key(tree)
    except CacheMiss as miss:
        return f"miss: {miss}", None
    entry = STORE / key
    manifest = _read_manifest(entry, key)
    cached = _cache_files(tree)
    if manifest is None or set(manifest["closure"]) != set(files):
        return f"miss {key[:12]}", (None if cached else key)
    if cached and _publish_problem(tree, files, cached) is None \
            and _compiled_bytes(cached) >= manifest["compiled_bytes"]:
        return f"kept this tree's cache {key[:12]}", None

    # Stage and verify every file first; until this succeeds the tree is untouched.
    suffix = f".seed.{uuid.uuid4().hex[:12]}"
    staged: list[tuple[Path, Path]] = []
    replacing = False
    try:
        for relative, info in manifest["files"].items():
            target = tree / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + suffix)
            staged.append((temporary, target))
            _clone(entry / "files" / relative, temporary)
            if _sha256(temporary) != info["sha256"]:
                raise CacheMiss(f"{target.name} in the store is corrupt")
        # The old cache goes first: restoring a date could otherwise make one of its stale indexes look valid.
        replacing = True
        for path in _cache_files(tree):
            path.unlink()
        for relative, mtime_ns in manifest["closure"].items():
            source = tree / relative
            stat = source.stat()
            if stat.st_mtime_ns != mtime_ns:
                os.utime(source, ns=(stat.st_atime_ns, mtime_ns))
                # Python checks a .pyc by date and size, so an old one could now pass for this source.
                for compiled in source.parent.glob(f"__pycache__/{source.stem}.*.pyc"):
                    compiled.unlink(missing_ok=True)
        # An edit made since the key was computed has just had its date set back, which would hide it from numba.
        try:
            unchanged = compute_key(tree)[0] == key
        except CacheMiss:
            unchanged = False
        if not unchanged:
            raise _SourcesChanged
        time.sleep(0.05)  # file times tick coarsely; the seeded files must read as newer than the restored sources
        for wanted in CACHE_SUFFIXES:
            for temporary, target in staged:
                if target.suffix == wanted:
                    os.replace(temporary, target)
                    os.utime(target)
    except BaseException as error:
        for temporary, target in staged:
            temporary.unlink(missing_ok=True)
        if replacing:  # a part-seeded cache is never left behind: the tree goes cold
            for path in _cache_files(tree):
                path.unlink(missing_ok=True)
        if isinstance(error, _SourcesChanged):  # a fresh date on every source: nothing old can pass for it
            now = time.time_ns()
            for relative in manifest["closure"]:
                with suppress(OSError):
                    os.utime(tree / relative, ns=(now, now))
            return f"miss {key[:12]}: a source changed while seeding", None
        if isinstance(error, CacheMiss):  # drop the bad entry, so this lane can publish a good one
            _remove_entry(entry)
            return f"miss {key[:12]}: {error}, entry removed", (None if replacing or cached else key)
        raise
    with suppress(OSError):
        os.utime(entry)  # the store keeps the most recently used keys
    return f"hit {key[:12]}: {len(staged)} files", None


def _remove_entry(path: Path) -> None:
    trash = STORE / f".tmp-trash-{uuid.uuid4().hex}"
    try:
        os.rename(path, trash)  # a reader sees the whole entry or none of it
    except FileNotFoundError:
        return
    shutil.rmtree(trash, ignore_errors=True)


def _prune() -> None:
    now = time.time()
    entries = []
    for path in STORE.iterdir():
        if path.name.startswith(".tmp-"):
            with suppress(OSError):
                if now - path.stat().st_mtime > STALE_TEMP_SECONDS:
                    shutil.rmtree(path, ignore_errors=True)
        elif path.is_dir():
            with suppress(OSError):
                entries.append((path.stat().st_mtime_ns, path))
    for _, path in sorted(entries, key=lambda item: item[0], reverse=True)[KEEP_KEYS:]:
        _remove_entry(path)


def publish(tree: Path, expect_key: str | None = None, since_ns: int | None = None) -> str:
    if os.environ.get("NUMBA_CACHE_DIR"):
        return "skipped: NUMBA_CACHE_DIR is set"
    try:
        key, files = compute_key(tree)
    except CacheMiss as miss:
        return f"not published: {miss}"
    if expect_key is not None and key != expect_key:
        return "not published: the sources changed during the lane"
    if since_ns is not None and _source_changed_ns(tree, files) >= since_ns:
        return "not published: a source was touched during the lane"
    cached = _cache_files(tree)
    problem = _publish_problem(tree, files, cached)
    if problem:
        return f"not published: {problem}"
    compiled = _compiled_bytes(cached)
    entry = STORE / key
    existing = _read_manifest(entry, key)
    if existing and existing["compiled_bytes"] >= compiled:
        return f"already stored {key[:12]}"

    STORE.mkdir(parents=True, exist_ok=True)
    temporary = STORE / f".tmp-{key[:12]}-{uuid.uuid4().hex}"
    try:
        changed_before = _source_changed_ns(tree, files)
        entries = {}
        for path in cached:
            relative = path.relative_to(tree).as_posix()
            target = temporary / "files" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            _clone(path, target)
            entries[relative] = {"sha256": _sha256(target), "size": target.stat().st_size}
        if _source_changed_ns(tree, files) != changed_before or _publish_problem(tree, files, _cache_files(tree)):
            return "not published: the tree changed while it was being stored"
        manifest = {"schema": SCHEMA, "key": key, "compiled_bytes": compiled, "files": entries,
                    "closure": {relative: (tree / relative).stat().st_mtime_ns for relative in files}}
        (temporary / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for _ in range(3):
            try:
                os.rename(temporary, entry)
                break
            except OSError:  # another process published this key first
                current = _read_manifest(entry, key)
                if current and current["compiled_bytes"] >= compiled:
                    return f"already stored {key[:12]}"
                _remove_entry(entry)
        else:
            return "not published: the store kept changing"
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    _prune()
    return f"published {key[:12]}: {len(entries)} files, {compiled / 1e6:.0f} MB compiled"


def status(tree: Path) -> str:
    entries = [path for path in STORE.iterdir() if path.is_dir() and not path.name.startswith(".tmp-")] \
        if STORE.is_dir() else []
    size = sum(file.stat().st_size for path in entries for file in path.rglob("*") if file.is_file())
    try:
        key, files = compute_key(tree)
    except CacheMiss as miss:
        return f"tree: {miss}; store: {len(entries)} keys, {size / 1e9:.2f} GB"
    stored = "stored" if _read_manifest(STORE / key, key) else "not stored"
    problem = _publish_problem(tree, files, _cache_files(tree))
    return (f"key {key[:12]} ({stored}), {len(files)} closure files; tree cache "
            f"{'can publish' if problem is None else f'cannot publish: {problem}'}; "
            f"store: {len(entries)} keys, {size / 1e9:.2f} GB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("seed", "publish", "status"))
    parser.add_argument("--tree", type=Path, default=ROOT)
    parser.add_argument("--expect-key", help="publish only if the key is still this one (printed by seed)")
    parser.add_argument("--since-ns", type=int, help="publish only if no source changed after this time")
    args = parser.parse_args()
    tree = args.tree.resolve()
    try:
        if args.command == "seed":
            outcome, key = seed(tree)
            print(f"compile cache: {outcome}", file=sys.stderr, flush=True)
            if key:  # read by tools/test_lane.py and passed back to publish
                print(key, time.time_ns())
        elif args.command == "publish":
            if not args.expect_key or args.since_ns is None:
                parser.error("publish runs only from tools/test_lane.py, with the key and time seed printed")
            print(f"compile cache: {publish(tree, args.expect_key, args.since_ns)}", file=sys.stderr, flush=True)
        else:
            print(f"compile cache: {status(tree)}", flush=True)
    except Exception as error:  # the lane must go on cold; a seed failure has already cleaned the tree
        print(f"compile cache: {args.command} failed, continuing cold: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
