from __future__ import annotations

import json
from pathlib import Path

import pytest

from photontest.realtest_release_evidence import write_release_evidence_packet


def test_release_evidence_packet_redacts_private_fixture_path(tmp_path: Path) -> None:
    out = tmp_path / "packet.json"

    write_release_evidence_packet(
        out,
        commit_sha="abc123",
        command=".venv/bin/python -m pytest -q",
        public_suite_status="passed",
        private_fixture_identity="sha256:fixture-hash",
        private_fixture_path="/home/user/private/realtest/export.json",
        static_profile_summary={"symbols": 2, "fields": 4},
        actual_rt_profile_summary=None,
        mismatch_buckets={"unrun": 1},
        perf_summary={"runtime_seconds": 12.5},
        redaction_status="redacted",
    )

    payload = json.loads(out.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "realtest_release_evidence/v1"
    assert payload["commit_sha"] == "abc123"
    assert payload["private_fixture_identity"] == "sha256:fixture-hash"
    assert payload["private_fixture_path"] == "<redacted>"
    assert payload["actual_rt_profile_summary"] is None
    assert payload["mismatch_buckets"] == {"unrun": 1}
    assert payload["perf_summary"] == {"runtime_seconds": 12.5}
    assert payload["redaction_status"] == "redacted"


def test_release_evidence_packet_keeps_missing_private_path_as_null(tmp_path: Path) -> None:
    out = tmp_path / "packet.json"

    write_release_evidence_packet(
        out,
        commit_sha="abc123",
        command=".venv/bin/python -m pytest -q",
        public_suite_status="passed",
        private_fixture_identity=None,
        private_fixture_path=None,
        static_profile_summary={},
        actual_rt_profile_summary=None,
        mismatch_buckets={"not_run": 1},
        perf_summary={},
        redaction_status="not_applicable",
    )

    payload = json.loads(out.read_text(encoding="utf-8"))

    assert payload["private_fixture_path"] is None
    assert payload["private_fixture_identity"] is None
    assert payload["redaction_status"] == "not_applicable"


def test_release_evidence_packet_is_stable_json(tmp_path: Path) -> None:
    out = tmp_path / "packet.json"

    write_release_evidence_packet(
        out,
        commit_sha="abc123",
        command="cmd",
        public_suite_status="passed",
        private_fixture_identity=None,
        private_fixture_path=None,
        static_profile_summary={"z": 1, "a": 2},
        actual_rt_profile_summary=None,
        mismatch_buckets={},
        perf_summary={},
        redaction_status="not_applicable",
    )

    text = out.read_text(encoding="utf-8")

    assert text.endswith("\n")
    assert text.index('"actual_rt_profile_summary"') < text.index('"commit_sha"')


def test_release_evidence_packet_rejects_unredacted_private_path(tmp_path: Path) -> None:
    out = tmp_path / "packet.json"

    with pytest.raises(ValueError, match="redaction_status"):
        write_release_evidence_packet(
            out,
            commit_sha="abc123",
            command="cmd",
            public_suite_status="passed",
            private_fixture_identity="sha256:fixture-hash",
            private_fixture_path="/home/user/private/export.json",
            static_profile_summary={},
            actual_rt_profile_summary=None,
            mismatch_buckets={},
            perf_summary={},
            redaction_status="not_applicable",
        )
