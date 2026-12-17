from __future__ import annotations

from pathlib import Path

import pytest

from photontest.realtest_private_fixtures import (
    PRIVATE_REALTEST_FIXTURE_ENV,
    resolve_private_realtest_fixture,
)


def test_private_fixture_lane_disabled_when_env_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PRIVATE_REALTEST_FIXTURE_ENV, raising=False)

    policy = resolve_private_realtest_fixture()

    assert policy.enabled is False
    assert policy.path is None
    assert policy.reason == "private lane not requested"


def test_private_fixture_lane_fails_closed_when_requested_file_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "missing-private-fixture.json"
    monkeypatch.setenv(PRIVATE_REALTEST_FIXTURE_ENV, str(missing))

    with pytest.raises(FileNotFoundError, match=PRIVATE_REALTEST_FIXTURE_ENV):
        resolve_private_realtest_fixture()


def test_private_fixture_lane_accepts_existing_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fixture = tmp_path / "private-fixture.json"
    fixture.write_text("{}", encoding="utf-8")
    monkeypatch.setenv(PRIVATE_REALTEST_FIXTURE_ENV, str(fixture))

    policy = resolve_private_realtest_fixture()

    assert policy.enabled is True
    assert policy.path == fixture.resolve()
    assert policy.reason == "private lane requested"


def test_private_fixture_lane_accepts_existing_export_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    export_dir = tmp_path / "realtest-exports"
    export_dir.mkdir()
    monkeypatch.setenv(PRIVATE_REALTEST_FIXTURE_ENV, str(export_dir))

    policy = resolve_private_realtest_fixture()

    assert policy.enabled is True
    assert policy.path == export_dir.resolve()
    assert policy.reason == "private lane requested"
