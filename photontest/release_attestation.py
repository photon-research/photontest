"""Exact-candidate release attestation and fail-closed gate receipt verification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Iterable, Mapping

ATTESTATION_SCHEMA = "photontest.release-attestation.v1"
GATE_RECEIPT_SCHEMA = "photontest.release-gate-receipt.v1"
CANDIDATE_SCHEMA = "photontest.release-candidate-identity.v1"

DEFAULT_CONFIG_PATHS = (
    "pyproject.toml",
    ".github/workflows/ci.yml",
    "docs/dev/TEST_GATE_COMMANDS.md",
    "photondesk/backend/uv.lock",
    "photondesk/frontend/package-lock.json",
)


@dataclass(frozen=True, slots=True)
class GateRequirement:
    gate_id: str
    category: str
    evidence_scope: str
    description: str


REQUIRED_GATES: tuple[GateRequirement, ...] = (
    GateRequirement(
        "local_aggregate",
        "local",
        "local",
        "Exact-candidate backend and Python aggregate gates",
    ),
    GateRequirement(
        "frontend_release",
        "local",
        "local",
        "Frontend unit, typecheck, production build, and selected E2E",
    ),
    GateRequirement(
        "installed_wheel",
        "local",
        "local",
        "Built wheel install and unrelated-working-directory launch",
    ),
    GateRequirement(
        "generated_matrices",
        "local",
        "local",
        "Generated support/capability matrices agree with sources",
    ),
    GateRequirement(
        "recomputed_packets",
        "local",
        "local",
        "Required reconciliation/evidence packets recomputed for candidate",
    ),
    GateRequirement(
        "docs_migrations_rollback",
        "local",
        "local",
        "Current docs, migration, backup, and rollback evidence",
    ),
    GateRequirement(
        "skeptical_final_review",
        "local",
        "local",
        "Final skeptical review against release authority",
    ),
    GateRequirement(
        "remote_ci",
        "ci",
        "remote_ci",
        "Required remote CI partitions on exact candidate",
    ),
    GateRequirement(
        "human_accessibility",
        "external",
        "human",
        "R6.2 non-implementer and assistive-technology acceptance",
    ),
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(
    value: Mapping[str, object], *, excluded_keys: Iterable[str] = ()
) -> str:
    excluded = set(excluded_keys)
    payload = {key: item for key, item in value.items() if key not in excluded}
    return _sha256_bytes(_canonical_bytes(payload))


def _git(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _tracked_and_untracked_paths(repo_root: Path) -> list[str]:
    completed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )
    return sorted(
        path.decode("utf-8").replace("\\", "/")
        for path in completed.stdout.split(b"\0")
        if path
    )


def digest_worktree(repo_root: Path) -> dict[str, object]:
    rows: list[bytes] = []
    byte_size = 0
    paths = _tracked_and_untracked_paths(repo_root)
    for relative in paths:
        target = repo_root / relative
        if target.is_file():
            content = target.read_bytes()
            byte_size += len(content)
            digest = _sha256_bytes(content)
        else:
            digest = "DELETED"
        rows.append(f"{relative}\t{digest}\n".encode("utf-8"))
    return {
        "algorithm": "sha256(path<TAB>(sha256(file-bytes)|DELETED)<LF>), sorted git tracked/non-ignored paths",
        "file_count": len(paths),
        "byte_size": byte_size,
        "sha256": _sha256_bytes(b"".join(rows)),
    }


def _hash_paths(repo_root: Path, relative_paths: Iterable[str]) -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    for relative in relative_paths:
        normalized = str(relative).replace("\\", "/")
        path = repo_root / normalized
        if not path.is_file():
            files[normalized] = {"status": "missing", "sha256": None, "byte_size": None}
            continue
        content = path.read_bytes()
        files[normalized] = {
            "status": "present",
            "sha256": _sha256_bytes(content),
            "byte_size": len(content),
        }
    return {"files": files, "bundle_sha256": _sha256_bytes(_canonical_bytes(files))}


def _constant_from_file(path: Path, name: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(
        rf"^{re.escape(name)}\s*=\s*([^#\r\n]+)", text, flags=re.MULTILINE
    )
    if match is None:
        return "missing"
    return match.group(1).strip().strip("\"'")


def discover_schema_versions(repo_root: Path) -> dict[str, str]:
    return {
        "release_attestation": ATTESTATION_SCHEMA,
        "diagnostic": _constant_from_file(
            repo_root / "photontest/diagnostics.py", "DIAGNOSTIC_SCHEMA_VERSION"
        ),
        "support_bundle": _constant_from_file(
            repo_root / "photontest/support_bundle.py",
            "SUPPORT_BUNDLE_SCHEMA_VERSION",
        ),
        "release_rehearsal": _constant_from_file(
            repo_root / "tools/release_rehearsal.py",
            "REHEARSAL_SCHEMA_VERSION",
        ),
        "portfolio_document": _constant_from_file(
            repo_root / "photontest/config_schema.py", "PORTFOLIO_SCHEMA_VERSION"
        ),
        "result_contract": _constant_from_file(
            repo_root / "photontest/result_contract.py", "RESULT_SCHEMA_VERSION"
        ),
        "result_payload_current": _constant_from_file(
            repo_root / "photontest/result_contract.py",
            "RESULT_MODEL_PERSISTED_PAYLOAD_VERSION",
        ),
        "result_payload_min_supported": _constant_from_file(
            repo_root / "photontest/result_contract.py",
            "MIN_SUPPORTED_RESULT_MODEL_PERSISTED_PAYLOAD_VERSION",
        ),
        "legacy_result_store_current": _constant_from_file(
            repo_root / "photontest/app_services/services/result_store.py",
            "SCHEMA_VERSION",
        ),
        "legacy_result_store_min_migratable": _constant_from_file(
            repo_root / "photontest/app_services/services/result_store.py",
            "MIN_MIGRATABLE_SCHEMA_VERSION",
        ),
        "live_control_store_current": _constant_from_file(
            repo_root / "photontest_live/store/control_store.py", "SCHEMA_VERSION"
        ),
        "live_scheduled_store_current": _constant_from_file(
            repo_root / "photontest_live/store/scheduled_batch_store.py",
            "SCHEMA_VERSION",
        ),
        "photondesk_workspace_current": _constant_from_file(
            repo_root / "photondesk/backend/photondesk/db.py", "CURRENT_SCHEMA_VERSION"
        ),
        "photondesk_workspace": _constant_from_file(
            repo_root / "photondesk/backend/photondesk/db.py", "CURRENT_SCHEMA_VERSION"
        ),
        "photondesk_workspace_min_migratable": _constant_from_file(
            repo_root / "photondesk/backend/photondesk/db.py",
            "MIN_MIGRATABLE_SCHEMA_VERSION",
        ),
        "run_input_manifest": _constant_from_file(
            repo_root / "photontest/reconciliation_manifest.py",
            "RUN_INPUT_MANIFEST_SCHEMA_VERSION",
        ),
        "trial_registry_current": _constant_from_file(
            repo_root / "photontest/research/trial_registry.py",
            "TRIAL_REGISTRY_SCHEMA_VERSION",
        ),
        "trial_registry_min_migratable": _constant_from_file(
            repo_root / "photontest/research/trial_registry.py",
            "MIN_MIGRATABLE_TRIAL_REGISTRY_SCHEMA_VERSION",
        ),
    }


def build_candidate_identity(
    repo_root: Path,
    *,
    wheel_path: Path | None = None,
    artifact_paths: Mapping[str, Path] | None = None,
    config_paths: Iterable[str] = DEFAULT_CONFIG_PATHS,
    schema_versions: Mapping[str, str] | None = None,
) -> dict[str, object]:
    root = repo_root.resolve()
    commit_sha = _git(root, "rev-parse", "HEAD")
    commit_tree_sha = _git(root, "rev-parse", "HEAD^{tree}")
    dirty = bool(_git(root, "status", "--porcelain=v1", "--untracked-files=normal"))
    worktree = digest_worktree(root)
    config = _hash_paths(root, config_paths)
    schemas = dict(schema_versions or discover_schema_versions(root))
    schema_bundle_sha256 = _sha256_bytes(_canonical_bytes(schemas))
    wheel: dict[str, object]
    if wheel_path is None:
        wheel = {
            "status": "missing",
            "filename": None,
            "sha256": None,
            "byte_size": None,
        }
    else:
        wheel_resolved = wheel_path.resolve()
        if not wheel_resolved.is_file():
            raise FileNotFoundError(f"wheel does not exist: {wheel_resolved}")
        content = wheel_resolved.read_bytes()
        wheel = {
            "status": "present",
            "filename": wheel_resolved.name,
            "sha256": _sha256_bytes(content),
            "byte_size": len(content),
        }
    artifacts: dict[str, dict[str, object]] = {}
    for name, artifact_path in sorted((artifact_paths or {}).items()):
        resolved = artifact_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"artifact does not exist: {resolved}")
        content = resolved.read_bytes()
        artifacts[str(name)] = {
            "filename": resolved.name,
            "sha256": _sha256_bytes(content),
            "byte_size": len(content),
        }
    candidate: dict[str, object] = {
        "schema": CANDIDATE_SCHEMA,
        "commit_sha": commit_sha,
        "commit_tree_sha": commit_tree_sha,
        "worktree": worktree,
        "dirty": dirty,
        "wheel": wheel,
        "artifacts": artifacts,
        "configuration": config,
        "schema_versions": schemas,
        "schema_bundle_sha256": schema_bundle_sha256,
    }
    candidate["identity_sha256"] = canonical_sha256(
        candidate, excluded_keys=("identity_sha256",)
    )
    return candidate


def _is_lower_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    )


def validate_candidate_identity(candidate: Mapping[str, object]) -> list[str]:
    """Validate an exact candidate without trusting its embedded bundle digests."""

    errors: list[str] = []
    candidate_digest = str(candidate.get("identity_sha256") or "")
    if candidate.get("schema") != CANDIDATE_SCHEMA:
        errors.append(f"candidate schema must be {CANDIDATE_SCHEMA}")
    if (
        canonical_sha256(candidate, excluded_keys=("identity_sha256",))
        != candidate_digest
    ):
        errors.append("candidate identity_sha256 mismatch")
    if candidate.get("dirty") is not False:
        errors.append("candidate working tree is dirty")

    configuration = (
        candidate.get("configuration")
        if isinstance(candidate.get("configuration"), dict)
        else {}
    )
    config_files = (
        configuration.get("files")
        if isinstance(configuration.get("files"), dict)
        else {}
    )
    configuration_incomplete = not config_files
    if config_files:
        for filename, identity in config_files.items():
            if not isinstance(identity, dict):
                errors.append(
                    f"candidate configuration file {filename} identity is invalid"
                )
                continue
            if identity.get("status") != "present":
                configuration_incomplete = True
                continue
            if not _is_lower_sha256(identity.get("sha256")):
                errors.append(
                    f"candidate configuration file {filename} sha256 is invalid"
                )
            byte_size = identity.get("byte_size")
            if (
                isinstance(byte_size, bool)
                or not isinstance(byte_size, int)
                or byte_size < 0
            ):
                errors.append(
                    f"candidate configuration file {filename} byte_size is invalid"
                )
    if configuration_incomplete:
        errors.append("candidate configuration identity is incomplete")
    expected_config_bundle = _sha256_bytes(_canonical_bytes(config_files))
    if configuration.get("bundle_sha256") != expected_config_bundle:
        errors.append("candidate configuration bundle_sha256 mismatch")

    schemas = (
        candidate.get("schema_versions")
        if isinstance(candidate.get("schema_versions"), dict)
        else {}
    )
    if not schemas or any(
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(value, str)
        or value in ("", "missing")
        for name, value in schemas.items()
    ):
        errors.append("candidate schema identity is incomplete")
    expected_schema_bundle = _sha256_bytes(_canonical_bytes(schemas))
    if candidate.get("schema_bundle_sha256") != expected_schema_bundle:
        errors.append("candidate schema_bundle_sha256 mismatch")

    wheel = candidate.get("wheel") if isinstance(candidate.get("wheel"), dict) else {}
    if wheel.get("status") != "present":
        errors.append("candidate wheel identity is missing")
    else:
        if not str(wheel.get("filename") or "").strip():
            errors.append("candidate wheel filename is missing")
        if not _is_lower_sha256(wheel.get("sha256")):
            errors.append("candidate wheel sha256 is invalid")
        byte_size = wheel.get("byte_size")
        if (
            isinstance(byte_size, bool)
            or not isinstance(byte_size, int)
            or byte_size <= 0
        ):
            errors.append("candidate wheel byte_size must be positive")
    return errors


def seal_gate_receipt(receipt: Mapping[str, object]) -> dict[str, object]:
    payload = dict(receipt)
    payload["canonical_sha256"] = canonical_sha256(
        payload, excluded_keys=("canonical_sha256",)
    )
    return payload


def _parse_utc(value: object, *, field_name: str) -> datetime:
    text = str(value or "").strip()
    if not text.endswith("Z"):
        raise ValueError(f"{field_name} must be ISO-8601 UTC ending in Z")
    parsed = datetime.fromisoformat(text[:-1] + "+00:00")
    return parsed.astimezone(timezone.utc)


def validate_gate_receipt(
    receipt: Mapping[str, object],
    *,
    requirement: GateRequirement,
    candidate_identity_sha256: str,
    now: datetime | None = None,
) -> list[str]:
    errors: list[str] = []
    if receipt.get("schema") != GATE_RECEIPT_SCHEMA:
        errors.append(f"schema must be {GATE_RECEIPT_SCHEMA}")
    if receipt.get("gate_id") != requirement.gate_id:
        errors.append(f"gate_id must be {requirement.gate_id}")
    if receipt.get("outcome") != "passed":
        errors.append("outcome must be passed")
    if receipt.get("evidence_scope") != requirement.evidence_scope:
        errors.append(f"evidence_scope must be {requirement.evidence_scope}")
    if receipt.get("candidate_identity_sha256") != candidate_identity_sha256:
        errors.append("candidate_identity_sha256 mismatch")
    expected_seal = canonical_sha256(receipt, excluded_keys=("canonical_sha256",))
    if receipt.get("canonical_sha256") != expected_seal:
        errors.append("canonical_sha256 mismatch")
    try:
        issued_at = _parse_utc(receipt.get("issued_at_utc"), field_name="issued_at_utc")
        expires_at = _parse_utc(
            receipt.get("expires_at_utc"), field_name="expires_at_utc"
        )
        current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if issued_at > current:
            errors.append("issued_at_utc is in the future")
        if expires_at <= issued_at:
            errors.append("expires_at_utc must be after issued_at_utc")
        if expires_at <= current:
            errors.append("receipt is stale")
    except (TypeError, ValueError) as exc:
        errors.append(str(exc))
    evidence = (
        receipt.get("evidence") if isinstance(receipt.get("evidence"), dict) else {}
    )
    evidence_sha = str(evidence.get("sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", evidence_sha):
        errors.append("evidence.sha256 must be a lowercase SHA-256 digest")
    if not str(evidence.get("identity") or "").strip():
        errors.append("evidence.identity is required")
    if not str(receipt.get("issuer") or "").strip():
        errors.append("issuer is required")
    return errors


def build_release_attestation(
    candidate: Mapping[str, object],
    *,
    receipts: Mapping[str, Mapping[str, object]],
    requirements: Iterable[GateRequirement] = REQUIRED_GATES,
    now: datetime | None = None,
) -> dict[str, object]:
    candidate_digest = str(candidate.get("identity_sha256") or "")
    candidate_errors = validate_candidate_identity(candidate)

    gate_results: list[dict[str, object]] = []
    for requirement in requirements:
        receipt = receipts.get(requirement.gate_id)
        if receipt is None:
            gate_results.append(
                {
                    "gate_id": requirement.gate_id,
                    "category": requirement.category,
                    "status": "pending",
                    "description": requirement.description,
                    "errors": ["required receipt missing"],
                    "receipt_sha256": None,
                }
            )
            continue
        errors = validate_gate_receipt(
            receipt,
            requirement=requirement,
            candidate_identity_sha256=candidate_digest,
            now=now,
        )
        gate_results.append(
            {
                "gate_id": requirement.gate_id,
                "category": requirement.category,
                "status": "failed" if errors else "passed",
                "description": requirement.description,
                "errors": errors,
                "receipt_sha256": _sha256_bytes(_canonical_bytes(receipt)),
            }
        )

    categories: dict[str, str] = {}
    for category in ("local", "ci", "external"):
        statuses = [
            item["status"] for item in gate_results if item["category"] == category
        ]
        if any(status == "failed" for status in statuses):
            categories[category] = "failed"
        elif statuses and all(status == "passed" for status in statuses):
            categories[category] = "passed"
        else:
            categories[category] = "pending"
    ready = not candidate_errors and all(
        item["status"] == "passed" for item in gate_results
    )
    payload: dict[str, object] = {
        "schema": ATTESTATION_SCHEMA,
        "generated_at_utc": (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "status": "ready" if ready else "not_ready",
        "release_authorized": ready,
        "candidate": dict(candidate),
        "candidate_errors": candidate_errors,
        "categories": categories,
        "gates": gate_results,
        "claim_boundary": (
            "Only an exact-candidate ready result authorizes release advancement. Missing, stale, malformed, "
            "or mismatched CI/external evidence remains pending or failed and is never inferred from local tests."
        ),
    }
    payload["canonical_sha256"] = canonical_sha256(
        payload, excluded_keys=("canonical_sha256",)
    )
    return payload


def validate_release_attestation(
    attestation: Mapping[str, object],
    *,
    expected_candidate_identity_sha256: str | None = None,
    require_ready: bool = False,
) -> list[str]:
    """Validate a persisted manifest without trusting its status booleans."""

    errors: list[str] = []
    if attestation.get("schema") != ATTESTATION_SCHEMA:
        errors.append(f"schema must be {ATTESTATION_SCHEMA}")
    expected_seal = canonical_sha256(attestation, excluded_keys=("canonical_sha256",))
    if attestation.get("canonical_sha256") != expected_seal:
        errors.append("canonical_sha256 mismatch")
    candidate = (
        attestation.get("candidate")
        if isinstance(attestation.get("candidate"), dict)
        else {}
    )
    candidate_digest = str(candidate.get("identity_sha256") or "")
    candidate_errors = validate_candidate_identity(candidate)
    errors.extend(candidate_errors)
    if (
        expected_candidate_identity_sha256 is not None
        and candidate_digest != expected_candidate_identity_sha256
    ):
        errors.append("manifest candidate does not match expected candidate")
    gates = [gate for gate in attestation.get("gates", []) if isinstance(gate, dict)]
    gate_ids = [str(gate.get("gate_id") or "") for gate in gates]
    expected_gate_ids = [requirement.gate_id for requirement in REQUIRED_GATES]
    if gate_ids != expected_gate_ids:
        errors.append("required gate inventory mismatch")
    statuses = [gate.get("status") for gate in gates]
    if any(status not in {"passed", "pending", "failed"} for status in statuses):
        errors.append("invalid gate status")
    recorded_candidate_errors = list(attestation.get("candidate_errors") or [])
    if recorded_candidate_errors != candidate_errors:
        errors.append("candidate_errors do not match candidate identity")
    derived_ready = (
        not candidate_errors
        and len(gates) == len(REQUIRED_GATES)
        and all(status == "passed" for status in statuses)
    )
    if attestation.get("status") != ("ready" if derived_ready else "not_ready"):
        errors.append("status does not match evidence")
    if attestation.get("release_authorized") is not derived_ready:
        errors.append("release_authorized does not match evidence")
    if require_ready and not derived_ready:
        errors.append("release attestation is not ready")
    return errors


def render_readiness_markdown(attestation: Mapping[str, object]) -> str:
    categories = (
        attestation.get("categories")
        if isinstance(attestation.get("categories"), dict)
        else {}
    )
    lines = [
        "# Exact-Candidate Release Readiness",
        "",
        f"Overall: **{attestation.get('status', 'not_ready')}**",
        f"Release authorized: **{str(bool(attestation.get('release_authorized'))).lower()}**",
        "",
        "| Evidence class | Status |",
        "|---|---|",
        f"| Local | {categories.get('local', 'pending')} |",
        f"| Remote CI | {categories.get('ci', 'pending')} |",
        f"| External / human | {categories.get('external', 'pending')} |",
        "",
        "## Candidate",
        "",
    ]
    candidate = (
        attestation.get("candidate")
        if isinstance(attestation.get("candidate"), dict)
        else {}
    )
    wheel = candidate.get("wheel") if isinstance(candidate.get("wheel"), dict) else {}
    lines.extend(
        [
            f"- Commit: `{candidate.get('commit_sha', 'missing')}`",
            f"- Commit tree: `{candidate.get('commit_tree_sha', 'missing')}`",
            f"- Candidate identity: `{candidate.get('identity_sha256', 'missing')}`",
            f"- Dirty working tree: `{candidate.get('dirty', True)}`",
            f"- Wheel: `{wheel.get('sha256') or 'missing'}`",
            "",
            "## Required gates",
            "",
            "| Gate | Class | Status | Reason |",
            "|---|---|---|---|",
        ]
    )
    for gate in attestation.get("gates", []):
        if not isinstance(gate, dict):
            continue
        reason = (
            "; ".join(str(item) for item in gate.get("errors", [])) or "receipt valid"
        )
        lines.append(
            f"| {gate.get('gate_id')} | {gate.get('category')} | {gate.get('status')} | {reason} |"
        )
    candidate_errors = list(attestation.get("candidate_errors") or [])
    if candidate_errors:
        lines.extend(["", "## Candidate blockers", ""])
        lines.extend(f"- {item}" for item in candidate_errors)
    lines.extend(["", str(attestation.get("claim_boundary") or ""), ""])
    return "\n".join(lines)


def load_receipts(directory: Path) -> dict[str, Mapping[str, object]]:
    receipts: dict[str, Mapping[str, object]] = {}
    if not directory.exists():
        return receipts
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            receipts[path.stem] = {
                "gate_id": path.stem,
                "_load_error": "malformed receipt JSON",
            }
            continue
        if isinstance(payload, dict):
            receipts[str(payload.get("gate_id") or path.stem)] = payload
    return receipts
