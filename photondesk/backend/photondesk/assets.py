"""Build-time manifest and runtime integrity checks for packaged PhotonDesk assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


MANIFEST_NAME = "asset-manifest.json"


class AssetIntegrityError(RuntimeError):
    """Raised when packaged frontend assets are absent or do not match the build."""


def _files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != MANIFEST_NAME
    }


def build_manifest(root: Path, *, product_version: str) -> dict[str, Any]:
    files = _files(root)
    if "index.html" not in files:
        raise AssetIntegrityError("PhotonDesk build is missing index.html")
    return {
        "schema_version": 1,
        "product_version": product_version,
        "files": files,
    }


def validate_assets(root: Path, *, expected_version: str) -> dict[str, Any]:
    manifest_path = root / MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssetIntegrityError(f"invalid PhotonDesk asset manifest: {exc}") from exc
    if manifest.get("schema_version") != 1:
        raise AssetIntegrityError("unsupported PhotonDesk asset manifest schema")
    if manifest.get("product_version") != expected_version:
        raise AssetIntegrityError(
            "PhotonDesk asset version does not match the installed Python package"
        )
    actual = _files(root)
    if manifest.get("files") != actual:
        expected_names = set(manifest.get("files", {}))
        actual_names = set(actual)
        details = []
        if expected_names - actual_names:
            details.append(f"missing={sorted(expected_names - actual_names)!r}")
        if actual_names - expected_names:
            details.append(f"unexpected={sorted(actual_names - expected_names)!r}")
        changed = sorted(
            name
            for name in expected_names & actual_names
            if manifest["files"][name] != actual[name]
        )
        if changed:
            details.append(f"changed={changed!r}")
        raise AssetIntegrityError("PhotonDesk asset integrity failure: " + ", ".join(details))
    return manifest
