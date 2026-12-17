from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PRIVATE_EVIDENCE_SCHEMA_VERSION = "realtest_release_evidence/v1"
RELEASE_READINESS_SCHEMA_VERSION = "realtest_release_readiness/v1"
PUBLIC_SUITE_STATUSES = {"passed", "failed", "not_run"}
ARTIFACT_WORKFLOW_STATUSES = {"passed", "failed", "not_run"}


class ReleaseEvidenceError(ValueError):
    pass


def write_release_evidence_packet(
    path: Path,
    *,
    commit_sha: str,
    command: str,
    public_suite_status: str,
    private_fixture_identity: str | None,
    private_fixture_path: str | None,
    static_profile_summary: dict[str, Any],
    actual_rt_profile_summary: dict[str, Any] | None,
    mismatch_buckets: dict[str, int],
    perf_summary: dict[str, Any],
    redaction_status: str,
) -> None:
    if private_fixture_path and redaction_status != "redacted":
        raise ValueError("private fixture paths require redaction_status='redacted'")
    payload = {
        "schema_version": PRIVATE_EVIDENCE_SCHEMA_VERSION,
        "commit_sha": commit_sha,
        "command": command,
        "public_suite_status": public_suite_status,
        "private_fixture_identity": private_fixture_identity,
        "private_fixture_path": "<redacted>" if private_fixture_path else None,
        "static_profile_summary": dict(static_profile_summary),
        "actual_rt_profile_summary": actual_rt_profile_summary,
        "mismatch_buckets": dict(mismatch_buckets),
        "perf_summary": dict(perf_summary),
        "redaction_status": redaction_status,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json_packet(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReleaseEvidenceError(f"unable to read private RealTest packet: {exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReleaseEvidenceError(f"malformed private RealTest packet: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReleaseEvidenceError("private RealTest packet must be a JSON object")
    return payload


def summarize_private_realtest_packet(path: Path) -> dict[str, Any]:
    payload = _read_json_packet(path)
    schema_version = payload.get("schema_version")
    if schema_version != PRIVATE_EVIDENCE_SCHEMA_VERSION:
        raise ReleaseEvidenceError(
            f"private RealTest packet schema_version must be {PRIVATE_EVIDENCE_SCHEMA_VERSION!r}"
        )
    private_fixture_path = payload.get("private_fixture_path")
    if private_fixture_path not in (None, "<redacted>"):
        raise ReleaseEvidenceError("private RealTest packet contains an unredacted private_fixture_path")
    return {
        "status": "provided",
        "schema_version": schema_version,
        "commit_sha": payload.get("commit_sha"),
        "public_suite_status": payload.get("public_suite_status"),
        "private_fixture_identity": payload.get("private_fixture_identity"),
        "private_fixture_path": private_fixture_path,
        "static_profile_summary": dict(payload.get("static_profile_summary") or {}),
        "actual_rt_profile_summary": payload.get("actual_rt_profile_summary"),
        "mismatch_buckets": dict(payload.get("mismatch_buckets") or {}),
        "perf_summary": dict(payload.get("perf_summary") or {}),
        "redaction_status": payload.get("redaction_status"),
    }


def build_release_readiness_packet(
    *,
    commit_sha: str,
    public_suite_status: str,
    private_realtest: dict[str, Any] | None = None,
    artifact_workflow_status: str = "not_run",
) -> dict[str, Any]:
    if public_suite_status not in PUBLIC_SUITE_STATUSES:
        raise ReleaseEvidenceError(f"unknown public suite status: {public_suite_status}")
    if artifact_workflow_status not in ARTIFACT_WORKFLOW_STATUSES:
        raise ReleaseEvidenceError(f"unknown artifact workflow status: {artifact_workflow_status}")
    return {
        "schema_version": RELEASE_READINESS_SCHEMA_VERSION,
        "commit_sha": str(commit_sha),
        "claim_boundary": (
            "Linux-only public tests are not RealTest/Windows parity evidence; "
            "paper-live and paid-live claims require separate owner-approved evidence."
        ),
        "public_suite": {"status": public_suite_status},
        "private_realtest": private_realtest or {"status": "not_run"},
        "artifact_workflow": {"status": artifact_workflow_status},
        "paper_live": {
            "status": "blocked",
            "reason": "paper-live evidence is not supplied by Linux-only release evidence tooling",
        },
        "paid_live": {
            "status": "blocked",
            "reason": "paid-live release requires owner approval, pilot evidence, and release decisions",
        },
    }


def write_release_readiness_packet(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
