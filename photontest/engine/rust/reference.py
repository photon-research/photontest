"""Cached Python-engine results used as the Rust comparison reference."""

from __future__ import annotations

import hashlib
import json
import pickle
from functools import cache
from pathlib import Path
from typing import Any, Callable


CACHE_ROOT = Path.home() / ".cache" / "photontest" / "rust_core_reference"
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@cache
def engine_source_digest() -> str:
    """Return the process-cached digest of Python engine source files."""
    digest = hashlib.sha256()
    sources = sorted(
        path
        for path in _PACKAGE_ROOT.rglob("*.py")
        if path.relative_to(_PACKAGE_ROOT).parts[:2] != ("engine", "rust")
    )
    for path in sources:
        relative_path = path.relative_to(_PACKAGE_ROOT).as_posix().encode("utf-8")
        digest.update(relative_path)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def cached_python_run(key_parts: dict, run: Callable[[], Any]) -> Any:
    """Return a cached Python run result, recomputing when its key is absent."""
    key_data = json.dumps(key_parts, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(
        (engine_source_digest() + key_data).encode("utf-8")
    ).hexdigest()
    cache_path = CACHE_ROOT / f"{key}.pkl"

    try:
        with cache_path.open("rb") as cache_file:
            return pickle.load(cache_file)
    except Exception:
        pass

    result = run()
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as cache_file:
        pickle.dump(result, cache_file, protocol=pickle.HIGHEST_PROTOCOL)
    return result
