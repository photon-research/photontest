from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from photontest.diagnostics import (
    DIAGNOSTIC_SCHEMA_VERSION,
    build_diagnostic,
)
from photontest.support_bundle import (
    MAX_SUPPORT_CONTAINER_ITEMS,
    MAX_SUPPORT_ENTRIES_PER_SECTION,
    SUPPORT_BUNDLE_SCHEMA_VERSION,
    create_support_bundle,
)


def test_main_cli_exposes_support_bundle(tmp_path: Path, capsys) -> None:
    from photontest.cli import main

    destination = tmp_path / "support.zip"

    assert main(["support", str(destination)]) == 0
    receipt = json.loads(capsys.readouterr().out)

    assert destination.is_file()
    assert receipt["path"] == str(destination.resolve())
    assert receipt["schema_version"] == SUPPORT_BUNDLE_SCHEMA_VERSION


def test_diagnostic_envelope_is_stable_correlated_and_redacted() -> None:
    diagnostic = build_diagnostic(
        code="RUN_FAILED",
        explanation=(
            "api_key=plain-secret account_id=PA-123 "
            "at C:\\Users\\private\\strategy.py"
        ),
        surface="test",
        field="portfolio",
        cohort="paper",
        state_changed=False,
        retryable=True,
        remedy="Inspect C:\\Users\\private\\logs.txt",
        correlation_id="corr-1",
        run_id="run-1",
        deployment_id="dep-1",
    )

    assert diagnostic == {
        "code": "RUN_FAILED",
        "explanation": "api_key=[redacted] account_id=[redacted] at [local-path]",
        "surface": "test",
        "field": "portfolio",
        "cohort": "paper",
        "state_changed": False,
        "retryable": True,
        "remedy": "Inspect [local-path]",
        "correlation_id": "corr-1",
        "run_id": "run-1",
        "deployment_id": "dep-1",
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
    }


def test_support_bundle_is_manifest_only_local_and_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHOULD_NEVER_BE_COLLECTED", "environment-secret")
    destination = tmp_path / "support.zip"
    result = create_support_bundle(
        destination,
        repo_root=Path(__file__).resolve().parents[1],
        diagnostics=[
            build_diagnostic(
                code="BROKER_FAILED",
                explanation="token=plain-token account_ref=private-account",
                surface="live",
                deployment_id="dep-1",
            )
        ],
        warnings=["password=hunter2 at C:\\private\\warning.log"],
        errors=[{"broker_payload": {"order": "private-order"}}],
        logs=["authorization=Bearer private-token"],
        capability_state={
            "live_available": False,
            "account_id": "private-account",
            "strategy_source": "Buy = C > 0",
            "market_data": [1, 2, 3],
        },
        receipts=[{"receipt_sha256": "a" * 64, "account_ref": "private-account"}],
    )

    assert result["schema_version"] == SUPPORT_BUNDLE_SCHEMA_VERSION
    assert result["sha256"]
    with zipfile.ZipFile(destination) as archive:
        assert archive.namelist() == ["support_manifest.json"]
        payload_bytes = archive.read("support_manifest.json")
    payload = json.loads(payload_bytes)
    assert payload["privacy"] == {
        "collection": "explicit_arguments_only",
        "upload": "none",
        "environment_variables_collected": False,
        "raw_files_collected": False,
    }
    assert payload["capability_state"]["live_available"] is False
    assert payload["capability_state"]["account_id"] == "[redacted]"
    assert payload["receipts"][0]["receipt_sha256"] == "a" * 64
    for forbidden in (
        b"environment-secret",
        b"plain-token",
        b"private-token",
        b"private-account",
        b"private-order",
        b"Buy = C > 0",
        b"C:\\\\private",
    ):
        assert forbidden not in payload_bytes


def test_support_bundle_refuses_overwrite(tmp_path: Path) -> None:
    destination = tmp_path / "support.zip"
    destination.write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        create_support_bundle(destination)

    assert destination.read_bytes() == b"keep"


def test_support_bundle_redacts_adversarial_raw_string_forms(tmp_path: Path) -> None:
    sentinels = (
        "json-secret",
        "escaped-secret",
        "query-secret",
        "header-secret",
        "bearer-secret",
        "cookie-secret",
        "mixed-secret",
        "private-account",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdef",
    )
    destination = tmp_path / "adversarial.zip"
    create_support_bundle(
        destination,
        logs=[
            '{"token":"json-secret","account_id":"private-account"}',
            r'{\"api_key\":\"escaped-secret\"}',
            "https://example.invalid/path?access_token=query-secret&ok=1",
            "Authorization: Basic header-secret",
            "prefix Bearer bearer-secret suffix",
            "Cookie: session=cookie-secret; safe=no",
            "PaSsWoRd = mixed-secret\nnext=line",
            f"embedded {sentinels[-1]} value",
        ],
    )

    with zipfile.ZipFile(destination) as archive:
        bundle_bytes = archive.read("support_manifest.json")
    for sentinel in sentinels:
        assert sentinel.encode() not in bundle_bytes


def test_support_bundle_records_deterministic_entry_truncation(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "bounded.zip"
    warnings = [f"warning-{index}" for index in range(MAX_SUPPORT_ENTRIES_PER_SECTION + 5)]

    create_support_bundle(destination, warnings=warnings)

    with zipfile.ZipFile(destination) as archive:
        manifest = json.loads(archive.read("support_manifest.json"))
    assert len(manifest["warnings"]) == MAX_SUPPORT_ENTRIES_PER_SECTION
    assert manifest["warnings"][-1] == f"warning-{MAX_SUPPORT_ENTRIES_PER_SECTION - 1}"
    assert manifest["truncation"] == {
        "occurred": True,
        "omitted_entries": {
            "diagnostics": 0,
            "errors": 0,
            "receipts": 0,
            "sanitized_logs": 0,
            "warnings": 5,
        },
    }


def test_support_bundle_refuses_oversized_manifest_after_nested_bounds(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "too-large.zip"
    capability_state = {
        f"public_{outer}": {
            f"field_{inner}": "bounded text " * 180
            for inner in range(MAX_SUPPORT_CONTAINER_ITEMS)
        }
        for outer in range(MAX_SUPPORT_CONTAINER_ITEMS)
    }

    with pytest.raises(ValueError, match="manifest exceeds"):
        create_support_bundle(
            destination,
            capability_state=capability_state,
        )

    assert not destination.exists()


def test_mcp_failure_adds_redacted_diagnostic(monkeypatch: pytest.MonkeyPatch) -> None:
    from photontest_mcp.server import PhotonTestMCPServer

    server = PhotonTestMCPServer(permissions="write_safe")

    def fail(*_args, **_kwargs):
        raise ValueError(
            "token=private-token at C:\\Users\\private\\portfolio.json"
        )

    monkeypatch.setattr(server, "_dispatch", fail)
    response = server.handle_tool_call("validate_portfolio", {})

    assert response["success"] is False
    assert response["diagnostic"]["schema_version"] == DIAGNOSTIC_SCHEMA_VERSION
    assert response["diagnostic"]["surface"] == "mcp"
    assert response["diagnostic"]["state_changed"] is None
    assert "private-token" not in json.dumps(response)
    assert "Users" not in json.dumps(response)
