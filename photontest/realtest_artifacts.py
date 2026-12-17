"""Artifact contracts for RealTest source-run evidence.

The helpers in this module are intentionally small and dependency-light. They
describe file identity and validate the JSON envelopes emitted by the RTS run
spine; they do not execute RealTest and do not read private evidence paths.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


FIXTURE_MANIFEST_SCHEMA_VERSION = "photontest.realtest.fixture-manifest.v1"
RUN_METADATA_SCHEMA_VERSION = "photontest.realtest.run-metadata.v1"
SOURCE_IMPORT_SCHEMA_VERSION = "photontest.realtest.source-import.v1"
SOURCE_IR_SCHEMA_VERSION = "photontest.realtest.source-ir.v1"
SOURCE_STATS_SCHEMA_VERSION = "photontest.realtest.source-stats.v1"
SOURCE_TRADES_SCHEMA_VERSION = "photontest.realtest.source-trades.v1"
SOURCE_TESTLIST_SCHEMA_VERSION = "photontest.realtest.source-testlist.v1"
SOURCE_ALLOCATOR_TRACE_SCHEMA_VERSION = "photontest.realtest.source-allocator-trace.v1"
PROFILE_LINEAGE_SCHEMA_VERSION = "photontest.realtest.profile-lineage.v1"
RECONCILIATION_SCHEMA_VERSION = "photontest.realtest.reconciliation.v1"

MISMATCH_BUCKETS = {
    "not_comparable_evidence",
    "data_profile_mismatch",
    "formula_or_runtime_mismatch",
    "accounting_or_fx_mismatch",
    "artifact_workflow_only",
    "unsupported_or_recipe_required",
    "realtest_export_missing",
    "photontest_execution_not_run",
    "manual_review_required",
}


class ArtifactValidationError(ValueError):
    """Raised when an artifact or manifest violates the public contract."""


@dataclass(frozen=True)
class FileIdentity:
    path: str
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


def _portable_path(path: Path, *, base_dir: Path | None = None) -> str:
    resolved = path.resolve()
    if base_dir is not None:
        try:
            resolved = resolved.relative_to(base_dir.resolve())
        except ValueError:
            pass
    return resolved.as_posix()


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path: str | Path, *, base_dir: str | Path | None = None) -> FileIdentity:
    p = Path(path)
    if not p.exists():
        raise ArtifactValidationError(f"file does not exist: {p}")
    base = Path(base_dir) if base_dir is not None else None
    return FileIdentity(
        path=_portable_path(p, base_dir=base),
        sha256=sha256_file(p),
        size_bytes=p.stat().st_size,
    )


def stable_json_sha256(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def write_json_artifact(path: str | Path, payload: Mapping[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return p


def _require_mapping(payload: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ArtifactValidationError(f"{label} must be an object")
    return payload


def _require_keys(payload: Mapping[str, Any], keys: tuple[str, ...], label: str) -> None:
    missing = [key for key in keys if key not in payload]
    if missing:
        raise ArtifactValidationError(f"{label} missing keys: {', '.join(missing)}")


def validate_fixture_manifest(payload: Mapping[str, Any]) -> None:
    manifest = _require_mapping(payload, "fixture manifest")
    _require_keys(
        manifest,
        ("schema_version", "fixture_id", "source", "data", "symbols"),
        "fixture manifest",
    )
    if manifest["schema_version"] != FIXTURE_MANIFEST_SCHEMA_VERSION:
        raise ArtifactValidationError("unsupported fixture manifest schema_version")
    _require_mapping(manifest["source"], "fixture manifest source")
    _require_mapping(manifest["data"], "fixture manifest data")
    if "data_derivation" in manifest:
        from photontest.realtest_data_derivation import (
            DataDerivationError,
            data_derivation_from_fixture_manifest,
        )

        try:
            data_derivation_from_fixture_manifest(manifest)
        except DataDerivationError as exc:
            raise ArtifactValidationError(str(exc)) from exc


def validate_run_metadata(payload: Mapping[str, Any]) -> None:
    metadata = _require_mapping(payload, "run metadata")
    _require_keys(
        metadata,
        ("schema_version", "status", "source", "artifacts", "engine_options"),
        "run metadata",
    )
    if metadata["schema_version"] != RUN_METADATA_SCHEMA_VERSION:
        raise ArtifactValidationError("unsupported run metadata schema_version")
    if metadata["status"] not in {"completed", "blocked", "failed"}:
        raise ArtifactValidationError("run metadata status must be completed, blocked, or failed")
    _require_mapping(metadata["source"], "run metadata source")
    _require_mapping(metadata["artifacts"], "run metadata artifacts")


def validate_source_ir(payload: Mapping[str, Any]) -> None:
    source_ir = _require_mapping(payload, "source IR")
    _require_keys(source_ir, ("schema_version", "status", "source", "strategies"), "source IR")
    if source_ir["schema_version"] != SOURCE_IR_SCHEMA_VERSION:
        raise ArtifactValidationError("unsupported source IR schema_version")
    if source_ir["status"] not in {"compiled", "blocked"}:
        raise ArtifactValidationError("source IR status must be compiled or blocked")
    if not isinstance(source_ir["strategies"], list):
        raise ArtifactValidationError("source IR strategies must be a list")


def validate_reconciliation(payload: Mapping[str, Any]) -> None:
    reconciliation = _require_mapping(payload, "reconciliation")
    _require_keys(
        reconciliation,
        (
            "schema_version",
            "status",
            "case_id",
            "source",
            "realtest_exports",
            "photontest_artifacts",
            "mismatch_buckets",
            "mismatches",
        ),
        "reconciliation",
    )
    if reconciliation["schema_version"] != RECONCILIATION_SCHEMA_VERSION:
        raise ArtifactValidationError("unsupported reconciliation schema_version")
    if reconciliation["status"] not in {"matched", "mismatched", "not_comparable", "blocked"}:
        raise ArtifactValidationError(
            "reconciliation status must be matched, mismatched, not_comparable, or blocked"
        )
    buckets = _require_mapping(reconciliation["mismatch_buckets"], "reconciliation mismatch_buckets")
    unknown_buckets = sorted(set(buckets) - MISMATCH_BUCKETS)
    if unknown_buckets:
        raise ArtifactValidationError(f"unknown mismatch buckets: {', '.join(unknown_buckets)}")
    mismatches = reconciliation["mismatches"]
    if not isinstance(mismatches, list):
        raise ArtifactValidationError("reconciliation mismatches must be a list")
    for mismatch in mismatches:
        item = _require_mapping(mismatch, "reconciliation mismatch")
        _require_keys(
            item,
            ("bucket", "field", "realtest_value", "photontest_value", "tolerance", "evidence", "hypothesis", "next_action"),
            "reconciliation mismatch",
        )
        if item["bucket"] not in MISMATCH_BUCKETS:
            raise ArtifactValidationError(f"unknown mismatch bucket: {item['bucket']}")
