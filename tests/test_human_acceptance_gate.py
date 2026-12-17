from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import runpy
import subprocess

import pytest

from photontest.release_attestation import (
    REQUIRED_GATES,
    build_candidate_identity,
    build_release_attestation,
    validate_gate_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "scripts/human_acceptance_gate.py"))
NOW = datetime(2026, 8, 31, 12, 0, tzinfo=timezone.utc)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _release_inputs(tmp_path: Path) -> tuple[dict, Path, dict]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "release.toml").write_text("mode = 'release'\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "candidate")
    wheel = tmp_path / "photontest-1.0-py3-none-any.whl"
    wheel.write_bytes(b"exact candidate wheel")
    candidate = build_candidate_identity(
        repo,
        wheel_path=wheel,
        config_paths=("release.toml",),
        schema_versions={"result_contract": "2"},
    )
    attestation = build_release_attestation(candidate, receipts={}, now=NOW)
    return attestation, wheel, candidate


def _completed_receipt(
    participant: str, modality: str, candidate_identity_sha256: str
) -> dict:
    template = MODULE["new_receipt_template"](
        session_id=f"session-{participant}-{modality}",
        participant_id=participant,
        modality=modality,
        evidence_class="test_fixture",
    )
    template["observer"] = {
        "observer_id": "test-observer",
        "human_observed": True,
        "attestation": MODULE["OBSERVER_ATTESTATION"],
    }
    template["participant"]["non_implementer_attested"] = True
    template["environment"] = {
        "candidate_identity_sha256": candidate_identity_sha256,
        "platform": "test-only",
        "python_version": "test-only",
    }
    template["started_at"] = "2026-07-22T10:00:00Z"
    template["ended_at"] = "2026-07-22T10:30:00Z"
    for task in template["tasks"]:
        task.update(
            {
                "completion": "completed",
                "time_seconds": 60.0,
                "error_count": 0,
                "assistance": "none",
                "confidence": 5,
                "notes": "test fixture only",
            }
        )
    for check in template["accessibility_checks"]:
        check.update({"result": "pass", "notes": "test fixture only"})
    template["blockers"] = []
    template["cosmetic_preferences"] = []
    return MODULE["seal_receipt"](template, allow_test_fixture=True)


def test_protocol_is_versioned_and_covers_the_exact_human_acceptance_journey() -> None:
    protocol = MODULE["PROTOCOL"]

    assert protocol["schema_version"] == "photontest.human-acceptance-protocol.v2"
    assert [task["task_id"] for task in protocol["tasks"]] == [
        "install_and_open",
        "inspect_data_capabilities",
        "configure_strategy_and_portfolio",
        "run_daily_and_intraday",
        "interpret_reconciliation_warning",
        "recover_broken_config",
        "reopen_and_export_result",
    ]
    assert protocol["journey_reuse"]["installed"] == "photontest-example research-journey"
    assert protocol["journey_reuse"]["capacity_schema"] == "photontest.product-capacity.v2"
    assert len(MODULE["protocol_sha256"]()) == 64
    schema = MODULE["RECEIPT_SCHEMA"]
    assert schema["$id"] == "photontest.human-acceptance-receipt.v2"
    assert set(schema["properties"]["environment"]["required"]) == {
        "candidate_identity_sha256",
        "platform",
        "python_version",
    }
    assert schema["properties"]["tasks"]["minItems"] == 7
    assert schema["properties"]["observer"]["properties"]["human_observed"] == {
        "const": True
    }


def test_blank_template_is_not_release_evidence() -> None:
    receipt = MODULE["new_receipt_template"](
        session_id="session-1",
        participant_id="participant-1",
        modality="standard",
    )

    with pytest.raises(ValueError, match="human_observed"):
        MODULE["seal_receipt"](receipt)


def test_release_verifier_rejects_test_fixtures_even_when_complete(
    tmp_path: Path,
) -> None:
    attestation, wheel, candidate = _release_inputs(tmp_path)
    receipts = [
        *[
            _completed_receipt(f"p{i}", "standard", candidate["identity_sha256"])
            for i in range(5)
        ],
        _completed_receipt(
            "keyboard-user", "keyboard_only", candidate["identity_sha256"]
        ),
        _completed_receipt(
            "reader-user", "screen_reader", candidate["identity_sha256"]
        ),
    ]

    local_schema_check = MODULE["verify_receipts"](
        receipts,
        release_attestation=attestation,
        wheel_path=wheel,
        allow_test_fixtures=True,
    )
    release_check = MODULE["verify_receipts"](
        receipts,
        release_attestation=attestation,
        wheel_path=wheel,
    )

    assert local_schema_check["status"] == "not_verified_external"
    assert (
        local_schema_check["candidate_identity_sha256"]
        == candidate["identity_sha256"]
    )
    assert release_check["status"] == "not_verified_external"
    assert "test_fixture" in release_check["errors"][0]


def test_complete_test_bundle_proves_counts_and_tamper_detection(
    tmp_path: Path,
) -> None:
    attestation, wheel, candidate = _release_inputs(tmp_path)
    receipts = [
        *[
            _completed_receipt(f"p{i}", "standard", candidate["identity_sha256"])
            for i in range(5)
        ],
        _completed_receipt(
            "keyboard-user", "keyboard_only", candidate["identity_sha256"]
        ),
        _completed_receipt(
            "reader-user", "screen_reader", candidate["identity_sha256"]
        ),
    ]
    report = MODULE["verify_receipts"](
        receipts,
        release_attestation=attestation,
        wheel_path=wheel,
        allow_test_fixtures=True,
    )

    assert report["status"] == "not_verified_external"
    assert report["counts"] == {
        "non_implementer_standard_sessions": 5,
        "keyboard_only_sessions": 1,
        "screen_reader_sessions": 1,
        "unique_participants": 7,
    }
    tampered = copy.deepcopy(receipts)
    tampered[0]["tasks"][0]["confidence"] = 1
    tampered_report = MODULE["verify_receipts"](
        tampered,
        release_attestation=attestation,
        wheel_path=wheel,
        allow_test_fixtures=True,
    )
    assert tampered_report["status"] == "failed"
    assert any("receipt_sha256" in error for error in tampered_report["errors"])


def test_verifier_rejects_wrong_candidate_and_different_wheel(tmp_path: Path) -> None:
    attestation, wheel, candidate = _release_inputs(tmp_path)
    receipt = _completed_receipt(
        "p0", "standard", candidate["identity_sha256"]
    )
    receipt["environment"]["candidate_identity_sha256"] = "0" * 64
    receipt = MODULE["seal_receipt"](receipt, allow_test_fixture=True)

    wrong_candidate = MODULE["verify_receipts"](
        [receipt],
        release_attestation=attestation,
        wheel_path=wheel,
        allow_test_fixtures=True,
    )
    other_wheel = tmp_path / wheel.name
    other_wheel.write_bytes(b"different wheel")
    wrong_wheel = MODULE["verify_receipts"](
        [],
        release_attestation=attestation,
        wheel_path=other_wheel,
    )

    assert wrong_candidate["status"] == "failed"
    assert any(
        "candidate_identity_sha256 mismatch" in error
        for error in wrong_candidate["errors"]
    )
    assert wrong_wheel["status"] == "failed"
    assert "candidate wheel byte_size mismatch" in wrong_wheel["errors"]
    assert "candidate wheel sha256 mismatch" in wrong_wheel["errors"]


def test_v1_receipt_is_explicitly_unsupported(tmp_path: Path) -> None:
    attestation, wheel, _candidate = _release_inputs(tmp_path)

    report = MODULE["verify_receipts"](
        [{"schema_version": "photontest.human-acceptance-receipt.v1"}],
        release_attestation=attestation,
        wheel_path=wheel,
    )

    assert report["status"] == "failed"
    assert report["errors"] == [
        "receipt[0]: unsupported human acceptance receipt schema"
    ]


def test_v2_receipt_rejects_removed_provider_and_benchmark_digests() -> None:
    receipt = _completed_receipt("p0", "standard", "a" * 64)
    receipt["environment"]["capability_snapshot_sha256"] = "b" * 64
    receipt["environment"]["benchmark_summary_sha256"] = "c" * 64

    with pytest.raises(ValueError, match="environment fields"):
        MODULE["seal_receipt"](receipt, allow_test_fixture=True)


def test_gate_receipt_builder_purely_binds_an_already_passed_verification() -> None:
    candidate_identity = "a" * 64
    verification = {
        "schema_version": "photontest.human-acceptance-verification.v2",
        "status": "passed",
        "verified_at": NOW.isoformat(),
        "candidate_identity_sha256": candidate_identity,
        "protocol_sha256": MODULE["protocol_sha256"](),
        "counts": {
            "non_implementer_standard_sessions": 5,
            "keyboard_only_sessions": 1,
            "screen_reader_sessions": 1,
            "unique_participants": 7,
        },
        "receipt_sha256s": ["b" * 64],
        "errors": [],
        "external_boundary": "human evidence boundary",
    }
    verification["verification_sha256"] = MODULE["_sha256"](verification)

    receipt = MODULE["build_human_accessibility_gate_receipt"](
        verification,
        issuer="release-owner",
        issued_at_utc=NOW.isoformat().replace("+00:00", "Z"),
        expires_at_utc=(NOW + timedelta(days=7))
        .isoformat()
        .replace("+00:00", "Z"),
    )

    requirement = next(
        item for item in REQUIRED_GATES if item.gate_id == "human_accessibility"
    )
    assert validate_gate_receipt(
        receipt,
        requirement=requirement,
        candidate_identity_sha256=candidate_identity,
        now=NOW,
    ) == []
    assert receipt["evidence"] == {
        "identity": (
            "photontest.human-acceptance-verification.v2:"
            f"{verification['verification_sha256']}"
        ),
        "sha256": verification["verification_sha256"],
    }

    verification["status"] = "not_verified_external"
    with pytest.raises(ValueError, match="already-passed"):
        MODULE["build_human_accessibility_gate_receipt"](
            verification,
            issuer="release-owner",
            issued_at_utc=NOW.isoformat().replace("+00:00", "Z"),
            expires_at_utc=(NOW + timedelta(days=7))
            .isoformat()
            .replace("+00:00", "Z"),
        )

    verification["status"] = "passed"
    verification["counts"]["unique_participants"] = 6
    with pytest.raises(ValueError, match="verification_sha256 mismatch"):
        MODULE["build_human_accessibility_gate_receipt"](
            verification,
            issuer="release-owner",
            issued_at_utc=NOW.isoformat().replace("+00:00", "Z"),
            expires_at_utc=(NOW + timedelta(days=7))
            .isoformat()
            .replace("+00:00", "Z"),
        )


def test_verify_command_keeps_fixture_bundle_external_and_emits_no_gate_receipt(
    tmp_path: Path,
) -> None:
    attestation, wheel, candidate = _release_inputs(tmp_path)
    receipts = [
        *[
            _completed_receipt(f"p{i}", "standard", candidate["identity_sha256"])
            for i in range(5)
        ],
        _completed_receipt(
            "keyboard-user", "keyboard_only", candidate["identity_sha256"]
        ),
        _completed_receipt(
            "reader-user", "screen_reader", candidate["identity_sha256"]
        ),
    ]
    receipt_dir = tmp_path / "receipts"
    receipt_dir.mkdir()
    for index, receipt in enumerate(receipts):
        (receipt_dir / f"receipt-{index}.json").write_text(
            json.dumps(receipt), encoding="utf-8"
        )
    attestation_path = tmp_path / "draft-release-attestation.json"
    attestation_path.write_text(json.dumps(attestation), encoding="utf-8")
    verification_path = tmp_path / "verification.json"
    gate_path = tmp_path / "human-accessibility-gate.json"

    exit_code = MODULE["main"](
        [
            "verify",
            str(receipt_dir),
            "--release-attestation",
            str(attestation_path),
            "--wheel",
            str(wheel),
            "--output",
            str(verification_path),
            "--gate-receipt-output",
            str(gate_path),
            "--issuer",
            "release-owner",
            "--issued-at-utc",
            NOW.isoformat().replace("+00:00", "Z"),
            "--expires-at-utc",
            (NOW + timedelta(days=7)).isoformat().replace("+00:00", "Z"),
        ]
    )

    assert exit_code == 2
    assert json.loads(verification_path.read_text(encoding="utf-8"))["status"] == (
        "not_verified_external"
    )
    assert not gate_path.exists()
