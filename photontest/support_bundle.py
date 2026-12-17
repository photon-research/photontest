"""User-triggered, local-only, redacted support bundle."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from photontest import __version__
from photontest.config_schema import PORTFOLIO_SCHEMA_VERSION
from photontest.diagnostics import (
    DIAGNOSTIC_SCHEMA_VERSION,
    redact_diagnostic_text,
)
from photontest.result_contract import (
    MIN_SUPPORTED_RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
    RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
    RESULT_SCHEMA_VERSION,
)


SUPPORT_BUNDLE_SCHEMA_VERSION = "photontest.support-bundle.v1"
MAX_SUPPORT_ENTRIES_PER_SECTION = 50
MAX_SUPPORT_CONTAINER_ITEMS = 50
MAX_SUPPORT_NESTING_DEPTH = 8
MAX_SUPPORT_TEXT_LENGTH = 2_000
MAX_SUPPORT_MANIFEST_BYTES = 2_000_000
_DEPENDENCY_ALLOWLIST = (
    "photontest",
    "numpy",
    "pandas",
    "pydantic",
    "fastapi",
)
_REDACTED = "[redacted]"
_SENSITIVE_KEY_FRAGMENTS = (
    "account",
    "api_key",
    "authorization",
    "broker_payload",
    "broker_ref",
    "cookie",
    "credential",
    "environment",
    "env_var",
    "market_data",
    "password",
    "portfolio_config",
    "raw_data",
    "refresh_token",
    "secret",
    "strategy_code",
    "strategy_source",
    "token",
)
_HIGH_ENTROPY_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9+/=_-]{32,}(?![A-Za-z0-9])")


def _redact(value: Any, *, key: str = "", depth: int = 0) -> Any:
    normalized_key = str(key).lower()
    if any(fragment in normalized_key for fragment in _SENSITIVE_KEY_FRAGMENTS):
        return _REDACTED
    if depth >= MAX_SUPPORT_NESTING_DEPTH:
        return "[truncated-depth]"
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for index, (item_key, item) in enumerate(value.items()):
            if index >= MAX_SUPPORT_CONTAINER_ITEMS:
                result["__truncated_items__"] = len(value) - index
                break
            result[str(item_key)] = _redact(item, key=str(item_key), depth=depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        result = [
            _redact(item, depth=depth + 1)
            for item in value[:MAX_SUPPORT_CONTAINER_ITEMS]
        ]
        if len(value) > MAX_SUPPORT_CONTAINER_ITEMS:
            result.append(
                {"__truncated_items__": len(value) - MAX_SUPPORT_CONTAINER_ITEMS}
            )
        return result
    if isinstance(value, Path):
        return "[local-path]"
    if isinstance(value, str):
        preserve_digest = any(
            marker in normalized_key
            for marker in (
                "hash",
                "sha",
                "digest",
                "correlation_id",
                "deployment_id",
                "run_id",
            )
        )
        redacted = redact_diagnostic_text(
            value,
            limit=MAX_SUPPORT_TEXT_LENGTH,
        )
        if _HIGH_ENTROPY_RE.search(redacted) and not preserve_digest:
            return _HIGH_ENTROPY_RE.sub(_REDACTED, redacted)
        return redacted
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact_diagnostic_text(value, limit=MAX_SUPPORT_TEXT_LENGTH)


def _bounded_section(values: Sequence[Any]) -> tuple[list[Any], int]:
    selected = [_redact(value) for value in values[:MAX_SUPPORT_ENTRIES_PER_SECTION]]
    return selected, max(0, len(values) - len(selected))


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in _DEPENDENCY_ALLOWLIST:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "not-installed"
    return versions


def _source_identity(repo_root: Path | None) -> dict[str, object]:
    if repo_root is None or not (repo_root / ".git").exists():
        return {"commit_sha": "unavailable", "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain=v1", "--untracked-files=normal"],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit_sha": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit_sha": "unavailable", "dirty": None}


def _runtime_schema_versions() -> dict[str, object]:
    versions: dict[str, object] = {
        "support_bundle": SUPPORT_BUNDLE_SCHEMA_VERSION,
        "diagnostic": DIAGNOSTIC_SCHEMA_VERSION,
        "portfolio_document": PORTFOLIO_SCHEMA_VERSION,
        "result_contract": RESULT_SCHEMA_VERSION,
        "result_payload_current": RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
        "result_payload_min_supported": MIN_SUPPORTED_RESULT_MODEL_PERSISTED_PAYLOAD_VERSION,
    }
    from photontest.research.trial_registry import (
        MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION,
        TRIAL_REGISTRY_SCHEMA_VERSION,
    )

    versions["trial_registry_current"] = TRIAL_REGISTRY_SCHEMA_VERSION
    versions["trial_registry_min_migratable"] = (
        MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION
    )
    try:
        from photontest_live.store.control_store import (
            SCHEMA_VERSION as CONTROL_STORE_SCHEMA_VERSION,
        )
        from photontest_live.store.scheduled_batch_store import (
            SCHEMA_VERSION as SCHEDULED_STORE_SCHEMA_VERSION,
        )

        versions["live_control_store_current"] = CONTROL_STORE_SCHEMA_VERSION
        versions["live_scheduled_store_current"] = SCHEDULED_STORE_SCHEMA_VERSION
    except ImportError:
        versions["live_control_store_current"] = "not-installed"
        versions["live_scheduled_store_current"] = "not-installed"
    return versions


def create_support_bundle(
    destination: str | Path,
    *,
    repo_root: str | Path | None = None,
    diagnostics: Sequence[Mapping[str, object]] = (),
    warnings: Sequence[object] = (),
    errors: Sequence[object] = (),
    logs: Sequence[object] = (),
    capability_state: Mapping[str, object] | None = None,
    receipts: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """Write one bounded manifest ZIP locally; never crawls files or uploads."""
    target = Path(destination).resolve()
    if target.exists():
        raise FileExistsError(f"support bundle already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    root = Path(repo_root).resolve() if repo_root is not None else None
    redacted_sections: dict[str, list[Any]] = {}
    omitted: dict[str, int] = {}
    for name, values in (
        ("diagnostics", diagnostics),
        ("warnings", warnings),
        ("errors", errors),
        ("sanitized_logs", logs),
        ("receipts", receipts),
    ):
        redacted_sections[name], omitted[name] = _bounded_section(values)
    manifest = {
        "schema_version": SUPPORT_BUNDLE_SCHEMA_VERSION,
        "product": {"name": "photontest", "version": __version__},
        "source_identity": _source_identity(root),
        "platform": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "dependencies": _dependency_versions(),
        "schema_versions": _runtime_schema_versions(),
        "diagnostics": redacted_sections["diagnostics"],
        "warnings": redacted_sections["warnings"],
        "errors": redacted_sections["errors"],
        "sanitized_logs": redacted_sections["sanitized_logs"],
        "capability_state": _redact(dict(capability_state or {})),
        "receipts": redacted_sections["receipts"],
        "limits": {
            "entries_per_section": MAX_SUPPORT_ENTRIES_PER_SECTION,
            "container_items": MAX_SUPPORT_CONTAINER_ITEMS,
            "nesting_depth": MAX_SUPPORT_NESTING_DEPTH,
            "text_length": MAX_SUPPORT_TEXT_LENGTH,
            "manifest_bytes": MAX_SUPPORT_MANIFEST_BYTES,
        },
        "truncation": {
            "omitted_entries": omitted,
            "occurred": any(count > 0 for count in omitted.values()),
        },
        "privacy": {
            "collection": "explicit_arguments_only",
            "upload": "none",
            "environment_variables_collected": False,
            "raw_files_collected": False,
        },
    }
    payload = json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8")
    if len(payload) > MAX_SUPPORT_MANIFEST_BYTES:
        raise ValueError(
            "support bundle manifest exceeds "
            f"{MAX_SUPPORT_MANIFEST_BYTES} bytes after bounded redaction"
        )
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr("support_manifest.json", payload)
        os.chmod(temporary, 0o600)
        temporary.rename(target)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(target),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "byte_size": target.stat().st_size,
        "schema_version": SUPPORT_BUNDLE_SCHEMA_VERSION,
    }


__all__ = [
    "MAX_SUPPORT_CONTAINER_ITEMS",
    "MAX_SUPPORT_ENTRIES_PER_SECTION",
    "MAX_SUPPORT_MANIFEST_BYTES",
    "MAX_SUPPORT_NESTING_DEPTH",
    "MAX_SUPPORT_TEXT_LENGTH",
    "SUPPORT_BUNDLE_SCHEMA_VERSION",
    "create_support_bundle",
]


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Create a local, redacted PhotonTest support bundle."
    )
    parser.add_argument("destination", help="New .zip path; existing files are refused")
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional PhotonTest checkout used only for commit/dirty identity",
    )
    args = parser.parse_args(argv)
    result = create_support_bundle(args.destination, repo_root=args.repo_root)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
