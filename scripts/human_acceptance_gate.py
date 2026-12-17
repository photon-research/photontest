"""Capture and verify external human/accessibility acceptance receipts.

This tool provides local infrastructure only. It never creates success evidence:
blank templates are ``not_recorded``, sealing requires explicit human attestations,
and release verification rejects test fixtures by default.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from photontest.release_attestation import (
    GATE_RECEIPT_SCHEMA,
    seal_gate_receipt,
    validate_release_attestation,
)


PROTOCOL = {
    "schema_version": "photontest.human-acceptance-protocol.v2",
    "authority": [
        "12_DETAILED_IMPLEMENTATION_PLAN.md#slice-62-human-and-accessibility-acceptance",
        "13_IMPLEMENTATION_TRACEABILITY.md#ux-06",
        "14_IMPLEMENTATION_PLAN_REVIEW_2026-07-22.md",
    ],
    "required_sessions": {
        "non_implementer_standard": 5,
        "keyboard_only": 1,
        "screen_reader": 1,
    },
    "journey_reuse": {
        "installed": "photontest-example research-journey",
        "capacity_schema": "photontest.product-capacity.v2",
        "provider_surface": "PhotonDesk Data Explorer and provider status",
    },
    "tasks": [
        {
            "task_id": "install_and_open",
            "instruction": "From the candidate wheel instructions, install PhotonTest and open PhotonDesk without using a source checkout path.",
            "critical": True,
        },
        {
            "task_id": "inspect_data_capabilities",
            "instruction": "Use Data Explorer and provider status to identify what data is available, unavailable, or blocked before running.",
            "critical": True,
        },
        {
            "task_id": "configure_strategy_and_portfolio",
            "instruction": "Select or edit a strategy, configure its parameters, assemble a portfolio, and use the session validator to identify any blocking errors before Run.",
            "critical": True,
        },
        {
            "task_id": "run_daily_and_intraday",
            "instruction": "Run one daily and one intraday journey, inspect progress and result metrics, and identify the intraday session semantics.",
            "critical": True,
        },
        {
            "task_id": "interpret_reconciliation_warning",
            "instruction": "Open an unverified or incompatible reconciliation state and explain why it cannot be treated as exact/promoted evidence.",
            "critical": True,
        },
        {
            "task_id": "recover_broken_config",
            "instruction": "Attempt the supplied broken configuration, identify the blocking error, correct it, and confirm no success artifact was created for the failed run.",
            "critical": True,
        },
        {
            "task_id": "reopen_and_export_result",
            "instruction": "Reopen a persisted result, verify it is the intended run, and export it or identify the supported export action.",
            "critical": True,
        },
    ],
    "accessibility_checks": {
        "keyboard_only": [
            "logical_focus_order",
            "visible_focus",
            "no_keyboard_trap",
            "critical_action_activation",
            "dialog_and_error_recovery",
            "result_reopen_and_export",
        ],
        "screen_reader": [
            "form_labels_and_descriptions",
            "table_headers_and_navigation",
            "dialog_name_role_state",
            "progress_and_error_announcements",
            "chart_text_alternatives",
        ],
    },
    "recorded_measures": [
        "completion",
        "time_seconds",
        "error_count",
        "assistance",
        "confidence",
        "notes",
    ],
}

OBSERVER_ATTESTATION = (
    "I personally observed this human session and recorded its outcomes; "
    "this receipt was not generated from an automated test."
)


RECEIPT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "photontest.human-acceptance-receipt.v2",
    "title": "PhotonTest human acceptance receipt",
    "type": "object",
    "required": [
        "schema_version",
        "evidence_class",
        "session_id",
        "participant",
        "observer",
        "modality",
        "environment",
        "protocol",
        "tasks",
        "accessibility_checks",
        "blockers",
        "cosmetic_preferences",
        "started_at",
        "ended_at",
        "receipt_sha256",
    ],
    "properties": {
        "schema_version": {"const": "photontest.human-acceptance-receipt.v2"},
        "evidence_class": {"enum": ["external_human", "test_fixture"]},
        "session_id": {"type": "string", "minLength": 1},
        "participant": {
            "type": "object",
            "required": [
                "anonymous_id",
                "relationship",
                "non_implementer_attested",
            ],
            "properties": {
                "anonymous_id": {"type": "string", "minLength": 1},
                "relationship": {"const": "non_implementer"},
                "non_implementer_attested": {"const": True},
            },
            "additionalProperties": False,
        },
        "observer": {
            "type": "object",
            "required": ["observer_id", "human_observed", "attestation"],
            "properties": {
                "observer_id": {"type": "string", "minLength": 1},
                "human_observed": {"const": True},
                "attestation": {"const": OBSERVER_ATTESTATION},
            },
            "additionalProperties": False,
        },
        "modality": {
            "enum": ["standard", "keyboard_only", "screen_reader"]
        },
        "environment": {
            "type": "object",
            "required": [
                "candidate_identity_sha256",
                "platform",
                "python_version",
            ],
            "properties": {
                "candidate_identity_sha256": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{64}$",
                },
                "platform": {"type": "string", "minLength": 1},
                "python_version": {"type": "string", "minLength": 1},
            },
            "additionalProperties": False,
        },
        "protocol": {
            "type": "object",
            "required": ["schema_version", "protocol_sha256"],
            "properties": {
                "schema_version": {
                    "const": "photontest.human-acceptance-protocol.v2"
                },
                "protocol_sha256": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{64}$",
                },
            },
            "additionalProperties": False,
        },
        "tasks": {
            "type": "array",
            "minItems": 7,
            "maxItems": 7,
            "items": {
                "type": "object",
                "required": [
                    "task_id",
                    "completion",
                    "time_seconds",
                    "error_count",
                    "assistance",
                    "confidence",
                    "notes",
                ],
                "properties": {
                    "task_id": {"type": "string"},
                    "completion": {"enum": ["completed", "blocked", "failed"]},
                    "time_seconds": {"type": "number", "minimum": 0},
                    "error_count": {"type": "integer", "minimum": 0},
                    "assistance": {"type": "string", "minLength": 1},
                    "confidence": {"type": "integer", "minimum": 1, "maximum": 5},
                    "notes": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        "accessibility_checks": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["check_id", "result", "notes"],
                "properties": {
                    "check_id": {"type": "string", "minLength": 1},
                    "result": {"enum": ["pass", "fail"]},
                    "notes": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        "blockers": {"type": "array", "items": {"type": "string"}},
        "cosmetic_preferences": {
            "type": "array",
            "items": {"type": "string"},
        },
        "started_at": {"type": "string", "format": "date-time"},
        "ended_at": {"type": "string", "format": "date-time"},
        "receipt_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    },
    "additionalProperties": False,
}


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def protocol_sha256() -> str:
    return _sha256(PROTOCOL)


def _accessibility_template(modality: str) -> list[dict[str, str]]:
    checks = PROTOCOL["accessibility_checks"].get(modality, [])
    return [
        {"check_id": check_id, "result": "not_recorded", "notes": ""}
        for check_id in checks
    ]


def new_receipt_template(
    *,
    session_id: str,
    participant_id: str,
    modality: str,
    evidence_class: str = "external_human",
) -> dict[str, Any]:
    if modality not in {"standard", "keyboard_only", "screen_reader"}:
        raise ValueError("modality must be standard, keyboard_only, or screen_reader")
    if evidence_class not in {"external_human", "test_fixture"}:
        raise ValueError("evidence_class must be external_human or test_fixture")
    return {
        "schema_version": "photontest.human-acceptance-receipt.v2",
        "evidence_class": evidence_class,
        "session_id": session_id,
        "participant": {
            "anonymous_id": participant_id,
            "relationship": "non_implementer",
            "non_implementer_attested": False,
        },
        "observer": {
            "observer_id": "",
            "human_observed": False,
            "attestation": "",
        },
        "modality": modality,
        "environment": {
            "candidate_identity_sha256": "",
            "platform": "",
            "python_version": "",
        },
        "protocol": {
            "schema_version": PROTOCOL["schema_version"],
            "protocol_sha256": protocol_sha256(),
        },
        "tasks": [
            {
                "task_id": task["task_id"],
                "completion": "not_recorded",
                "time_seconds": None,
                "error_count": None,
                "assistance": "not_recorded",
                "confidence": None,
                "notes": "",
            }
            for task in PROTOCOL["tasks"]
        ],
        "accessibility_checks": _accessibility_template(modality),
        "blockers": None,
        "cosmetic_preferences": None,
        "started_at": "",
        "ended_at": "",
        "receipt_sha256": "",
    }


def _require_hash(value: object, field: str, *, lengths: tuple[int, ...] = (64,)) -> None:
    text = str(value or "")
    if len(text) not in lengths or any(char not in "0123456789abcdef" for char in text):
        allowed = "/".join(str(length) for length in lengths)
        raise ValueError(f"{field} must be a lowercase hex digest of length {allowed}")


def _parse_timestamp(value: object, field: str) -> datetime:
    text = str(value or "")
    if not text:
        raise ValueError(f"{field} is required")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed


def _validate_receipt_payload(
    receipt: dict[str, Any], *, allow_test_fixture: bool, require_hash: bool
) -> None:
    if receipt.get("schema_version") != "photontest.human-acceptance-receipt.v2":
        raise ValueError("unsupported human acceptance receipt schema")
    evidence_class = receipt.get("evidence_class")
    if evidence_class not in {"external_human", "test_fixture"}:
        raise ValueError("invalid evidence_class")
    if evidence_class == "test_fixture" and not allow_test_fixture:
        raise ValueError("test_fixture cannot satisfy external human acceptance")
    if not str(receipt.get("session_id") or "").strip():
        raise ValueError("session_id is required")
    participant = receipt.get("participant")
    if not isinstance(participant, dict):
        raise ValueError("participant is required")
    observer = receipt.get("observer")
    if not isinstance(observer, dict) or observer.get("human_observed") is not True:
        raise ValueError("observer human_observed must be true")
    if not str(observer.get("observer_id") or "").strip():
        raise ValueError("observer_id is required")
    if observer.get("attestation") != OBSERVER_ATTESTATION:
        raise ValueError("observer attestation does not confirm a human-observed session")
    if participant.get("relationship") != "non_implementer":
        raise ValueError("participant must be a non_implementer")
    if participant.get("non_implementer_attested") is not True:
        raise ValueError("participant non_implementer_attested must be true")
    if not str(participant.get("anonymous_id") or "").strip():
        raise ValueError("participant anonymous_id is required")
    modality = receipt.get("modality")
    if modality not in {"standard", "keyboard_only", "screen_reader"}:
        raise ValueError("invalid modality")
    environment = receipt.get("environment")
    if not isinstance(environment, dict):
        raise ValueError("environment is required")
    expected_environment_fields = {
        "candidate_identity_sha256",
        "platform",
        "python_version",
    }
    if set(environment) != expected_environment_fields:
        raise ValueError(
            "environment fields must be candidate_identity_sha256, platform, and "
            "python_version"
        )
    _require_hash(
        environment.get("candidate_identity_sha256"),
        "candidate_identity_sha256",
    )
    for field in ("platform", "python_version"):
        if not str(environment.get(field) or "").strip():
            raise ValueError(f"{field} is required")
    protocol = receipt.get("protocol")
    if protocol != {
        "schema_version": PROTOCOL["schema_version"],
        "protocol_sha256": protocol_sha256(),
    }:
        raise ValueError("receipt protocol identity does not match this task script")
    tasks = receipt.get("tasks")
    if not isinstance(tasks, list):
        raise ValueError("tasks must be a list")
    expected_task_ids = [task["task_id"] for task in PROTOCOL["tasks"]]
    if [task.get("task_id") for task in tasks if isinstance(task, dict)] != expected_task_ids:
        raise ValueError("receipt tasks do not match the versioned task script")
    for task in tasks:
        if task.get("completion") not in {"completed", "blocked", "failed"}:
            raise ValueError(f"task {task.get('task_id')} completion is not recorded")
        seconds = task.get("time_seconds")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds < 0:
            raise ValueError(f"task {task.get('task_id')} time_seconds is invalid")
        errors = task.get("error_count")
        if isinstance(errors, bool) or not isinstance(errors, int) or errors < 0:
            raise ValueError(f"task {task.get('task_id')} error_count is invalid")
        if not str(task.get("assistance") or "").strip() or task.get("assistance") == "not_recorded":
            raise ValueError(f"task {task.get('task_id')} assistance is not recorded")
        confidence = task.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, int) or not 1 <= confidence <= 5:
            raise ValueError(f"task {task.get('task_id')} confidence must be 1..5")
    checks = receipt.get("accessibility_checks")
    if not isinstance(checks, list):
        raise ValueError("accessibility_checks must be a list")
    expected_checks = PROTOCOL["accessibility_checks"].get(modality, [])
    if [check.get("check_id") for check in checks if isinstance(check, dict)] != expected_checks:
        raise ValueError("accessibility checks do not match the selected modality")
    for check in checks:
        if check.get("result") not in {"pass", "fail"}:
            raise ValueError(f"accessibility check {check.get('check_id')} is not recorded")
    if not isinstance(receipt.get("blockers"), list):
        raise ValueError("blockers must be a list")
    if not isinstance(receipt.get("cosmetic_preferences"), list):
        raise ValueError("cosmetic_preferences must be a list")
    started = _parse_timestamp(receipt.get("started_at"), "started_at")
    ended = _parse_timestamp(receipt.get("ended_at"), "ended_at")
    if ended < started:
        raise ValueError("ended_at precedes started_at")
    if require_hash:
        supplied_hash = receipt.get("receipt_sha256")
        material = copy.deepcopy(receipt)
        material.pop("receipt_sha256", None)
        if supplied_hash != _sha256(material):
            raise ValueError("receipt_sha256 mismatch")


def seal_receipt(
    receipt: dict[str, Any], *, allow_test_fixture: bool = False
) -> dict[str, Any]:
    sealed = copy.deepcopy(receipt)
    sealed.pop("receipt_sha256", None)
    _validate_receipt_payload(
        sealed, allow_test_fixture=allow_test_fixture, require_hash=False
    )
    sealed["receipt_sha256"] = _sha256(sealed)
    return sealed


def verify_receipts(
    receipts: Iterable[dict[str, Any]],
    *,
    release_attestation: dict[str, Any],
    wheel_path: Path,
    allow_test_fixtures: bool = False,
) -> dict[str, Any]:
    rows = list(receipts)
    input_errors = [
        f"release attestation: {error}"
        for error in validate_release_attestation(
            release_attestation,
            require_ready=False,
        )
    ]
    candidate = (
        release_attestation.get("candidate")
        if isinstance(release_attestation.get("candidate"), dict)
        else {}
    )
    candidate_identity_sha256 = str(candidate.get("identity_sha256") or "")
    wheel = candidate.get("wheel") if isinstance(candidate.get("wheel"), dict) else {}
    if not wheel_path.is_file():
        input_errors.append(f"candidate wheel does not exist: {wheel_path}")
    else:
        wheel_bytes = wheel_path.read_bytes()
        if wheel_path.name != wheel.get("filename"):
            input_errors.append("candidate wheel filename mismatch")
        if len(wheel_bytes) != wheel.get("byte_size"):
            input_errors.append("candidate wheel byte_size mismatch")
        if hashlib.sha256(wheel_bytes).hexdigest() != wheel.get("sha256"):
            input_errors.append("candidate wheel sha256 mismatch")

    receipt_errors: list[str] = []
    valid: list[dict[str, Any]] = []
    for index, receipt in enumerate(rows):
        try:
            _validate_receipt_payload(
                receipt,
                allow_test_fixture=allow_test_fixtures,
                require_hash=True,
            )
        except ValueError as exc:
            receipt_errors.append(f"receipt[{index}]: {exc}")
        else:
            valid.append(receipt)
    rejected_fixture_boundary = bool(receipt_errors) and all(
        "test_fixture cannot satisfy external human acceptance" in error
        for error in receipt_errors
    )
    errors = [*input_errors, *receipt_errors]
    standard = [row for row in valid if row["modality"] == "standard"]
    keyboard = [row for row in valid if row["modality"] == "keyboard_only"]
    screen_reader = [row for row in valid if row["modality"] == "screen_reader"]
    unique_participants = {
        row["participant"]["anonymous_id"] for row in valid
    }
    counts = {
        "non_implementer_standard_sessions": len(standard),
        "keyboard_only_sessions": len(keyboard),
        "screen_reader_sessions": len(screen_reader),
        "unique_participants": len(unique_participants),
    }
    fixture_boundary = False
    if not receipt_errors:
        if len({row["participant"]["anonymous_id"] for row in standard}) < 5:
            errors.append("five unique non-implementer standard sessions are required")
        if len(keyboard) < 1:
            errors.append("one keyboard_only session is required")
        if len(screen_reader) < 1:
            errors.append("one screen_reader session is required")
        for row in valid:
            if (
                row["environment"]["candidate_identity_sha256"]
                != candidate_identity_sha256
            ):
                errors.append(
                    f"session {row['session_id']} candidate_identity_sha256 mismatch"
                )
            if any(task["completion"] != "completed" for task in row["tasks"]):
                errors.append(f"session {row['session_id']} has incomplete or failed tasks")
            if any(check["result"] != "pass" for check in row["accessibility_checks"]):
                errors.append(f"session {row['session_id']} has failed accessibility checks")
            if row["blockers"]:
                errors.append(f"session {row['session_id']} has unresolved blockers")
        if any(row["evidence_class"] == "test_fixture" for row in valid):
            fixture_boundary = True
            errors.append("test_fixture cannot satisfy external human acceptance")
    fixture_only = (rejected_fixture_boundary or fixture_boundary) and all(
        "test_fixture" in error for error in errors
    )
    if input_errors:
        status = "failed"
    elif not rows or fixture_only:
        status = "not_verified_external"
    elif errors:
        status = "failed"
    else:
        status = "passed"
    report = {
        "schema_version": "photontest.human-acceptance-verification.v2",
        "status": status,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "candidate_identity_sha256": candidate_identity_sha256,
        "protocol_sha256": protocol_sha256(),
        "counts": counts,
        "receipt_sha256s": [row.get("receipt_sha256") for row in valid],
        "errors": errors,
        "external_boundary": (
            "Human usability and assistive-technology observations must be performed by humans; local tests and automated accessibility scans cannot satisfy this gate."
        ),
    }
    report["verification_sha256"] = _sha256(report)
    return report


def build_human_accessibility_gate_receipt(
    verification: dict[str, Any],
    *,
    issuer: str,
    issued_at_utc: str,
    expires_at_utc: str,
) -> dict[str, Any]:
    """Convert one already-passed v2 verification into the existing gate receipt."""

    if (
        verification.get("schema_version")
        != "photontest.human-acceptance-verification.v2"
        or verification.get("status") != "passed"
        or verification.get("errors") != []
    ):
        raise ValueError("an already-passed human acceptance verification is required")
    candidate_identity = verification.get("candidate_identity_sha256")
    _require_hash(candidate_identity, "candidate_identity_sha256")
    if verification.get("protocol_sha256") != protocol_sha256():
        raise ValueError(
            "verification protocol identity does not match this task script"
        )
    verification_digest = verification.get("verification_sha256")
    material = copy.deepcopy(verification)
    material.pop("verification_sha256", None)
    if verification_digest != _sha256(material):
        raise ValueError("verification_sha256 mismatch")
    if not issuer.strip():
        raise ValueError("issuer is required")
    issued_at = _parse_timestamp(issued_at_utc, "issued_at_utc")
    expires_at = _parse_timestamp(expires_at_utc, "expires_at_utc")
    if not issued_at_utc.endswith("Z") or not expires_at_utc.endswith("Z"):
        raise ValueError("gate receipt timestamps must be ISO-8601 UTC ending in Z")
    if expires_at <= issued_at:
        raise ValueError("expires_at_utc must be after issued_at_utc")
    return seal_gate_receipt(
        {
            "schema": GATE_RECEIPT_SCHEMA,
            "gate_id": "human_accessibility",
            "outcome": "passed",
            "evidence_scope": "human",
            "candidate_identity_sha256": candidate_identity,
            "issued_at_utc": issued_at_utc,
            "expires_at_utc": expires_at_utc,
            "issuer": issuer,
            "evidence": {
                "identity": (
                    "photontest.human-acceptance-verification.v2:"
                    f"{verification_digest}"
                ),
                "sha256": verification_digest,
            },
        }
    )


def _load_receipts(paths: list[Path]) -> list[dict[str, Any]]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted(path.glob("*.json")))
        else:
            expanded.append(path)
    return [json.loads(path.read_text(encoding="utf-8")) for path in expanded]


def _write_or_print(value: object, output: Path | None) -> None:
    rendered = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        print(rendered, end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    protocol_parser = subparsers.add_parser("protocol")
    protocol_parser.add_argument("--output", type=Path)
    schema_parser = subparsers.add_parser("schema")
    schema_parser.add_argument("--output", type=Path)
    init_parser = subparsers.add_parser("init")
    init_parser.add_argument("--session-id", required=True)
    init_parser.add_argument("--participant-id", required=True)
    init_parser.add_argument(
        "--modality",
        required=True,
        choices=("standard", "keyboard_only", "screen_reader"),
    )
    init_parser.add_argument("--output", type=Path, required=True)
    seal_parser = subparsers.add_parser("seal")
    seal_parser.add_argument("receipt", type=Path)
    seal_parser.add_argument("--output", type=Path)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("receipts", nargs="+", type=Path)
    verify_parser.add_argument("--release-attestation", type=Path, required=True)
    verify_parser.add_argument("--wheel", type=Path, required=True)
    verify_parser.add_argument("--output", type=Path)
    verify_parser.add_argument("--gate-receipt-output", type=Path)
    verify_parser.add_argument("--issuer")
    verify_parser.add_argument("--issued-at-utc")
    verify_parser.add_argument("--expires-at-utc")
    args = parser.parse_args(argv)
    if args.command == "protocol":
        _write_or_print(PROTOCOL, args.output)
        return 0
    if args.command == "schema":
        _write_or_print(RECEIPT_SCHEMA, args.output)
        return 0
    if args.command == "init":
        template = new_receipt_template(
            session_id=args.session_id,
            participant_id=args.participant_id,
            modality=args.modality,
        )
        _write_or_print(template, args.output)
        return 0
    if args.command == "seal":
        receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
        sealed = seal_receipt(receipt)
        _write_or_print(sealed, args.output or args.receipt)
        return 0
    gate_metadata = (args.issuer, args.issued_at_utc, args.expires_at_utc)
    if args.gate_receipt_output is not None and not all(gate_metadata):
        parser.error(
            "--issuer, --issued-at-utc, and --expires-at-utc are required with "
            "--gate-receipt-output"
        )
    if args.gate_receipt_output is None and any(gate_metadata):
        parser.error("gate receipt metadata requires --gate-receipt-output")
    receipts = _load_receipts(args.receipts)
    release_attestation = json.loads(
        args.release_attestation.read_text(encoding="utf-8")
    )
    report = verify_receipts(
        receipts,
        release_attestation=release_attestation,
        wheel_path=args.wheel,
    )
    _write_or_print(report, args.output)
    if args.gate_receipt_output is not None and report["status"] == "passed":
        gate_receipt = build_human_accessibility_gate_receipt(
            report,
            issuer=args.issuer,
            issued_at_utc=args.issued_at_utc,
            expires_at_utc=args.expires_at_utc,
        )
        _write_or_print(gate_receipt, args.gate_receipt_output)
    if report["status"] == "passed":
        return 0
    if report["status"] == "not_verified_external":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
