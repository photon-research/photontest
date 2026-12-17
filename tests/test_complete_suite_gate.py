from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from scripts.complete_suite_gate import run_verification
import scripts.complete_suite_gate as complete_suite_gate


def test_complete_suite_gate_rejects_existing_root(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()

    with pytest.raises(ValueError, match="must not already exist"):
        run_verification(
            output_root=output,
            command=[sys.executable, "-c", "print('ok')"],
            collect_command=None,
            timeout_seconds=10,
            repo_root=tmp_path,
        )


def test_complete_suite_gate_records_closed_log_and_environment(tmp_path: Path) -> None:
    output = tmp_path / "success"
    work = tmp_path / "work"

    result = run_verification(
        output_root=output,
        command=[sys.executable, "-c", "print('3 passed, 1 skipped in 0.01s')"],
        collect_command=[sys.executable, "-c", "print('4 tests collected in 0.01s')"],
        timeout_seconds=30,
        repo_root=tmp_path,
        work_root=work,
    )

    metadata = json.loads((output / "verification.json").read_text())
    assert result == 0
    assert metadata["status"] == "passed"
    assert metadata["exit_code"] == 0
    assert metadata["collect_only_count"] == 4
    assert metadata["test_totals"] == {"passed": 3, "skipped": 1}
    assert len(metadata["log_sha256"]) == 64
    assert metadata["root_pid"] > 0
    assert metadata["remaining_descendants"] == []
    assert metadata["temp_root"] == str(work.resolve())
    assert not (output / "temp").exists()


def test_complete_suite_gate_kills_only_owned_tree_on_timeout(tmp_path: Path) -> None:
    output = tmp_path / "timeout"

    result = run_verification(
        output_root=output,
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        collect_command=None,
        timeout_seconds=0.2,
        repo_root=tmp_path,
    )

    metadata = json.loads((output / "verification.json").read_text())
    assert result != 0
    assert metadata["status"] == "timed_out"
    assert metadata["timeout_tree"][0]["pid"] == metadata["root_pid"]
    assert metadata["remaining_descendants"] == []


def test_complete_suite_gate_child_timeout_excludes_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Environment/collection setup must not consume the owned child budget."""
    output = tmp_path / "preflight"
    real_monotonic = complete_suite_gate._monotonic
    offset = 0.0

    def synthetic_monotonic() -> float:
        return real_monotonic() + offset

    def slow_environment_metadata() -> dict:
        nonlocal offset
        offset = 30.0
        return {"fixture": "slow-preflight"}

    monkeypatch.setattr(complete_suite_gate, "_monotonic", synthetic_monotonic)
    monkeypatch.setattr(
        complete_suite_gate, "_environment_metadata", slow_environment_metadata
    )
    result = run_verification(
        output_root=output,
        command=[sys.executable, "-c", "print('1 passed')"],
        collect_command=None,
        timeout_seconds=60.0,
        repo_root=tmp_path,
    )

    metadata = json.loads((output / "verification.json").read_text())
    assert result == 0
    assert metadata["status"] == "passed"
    assert metadata["preflight_duration_seconds"] >= 30.0
    # This is a correctness watchdog, not a host-performance budget. Calibrated
    # timing lives in the private performance-matrix tests.
    assert metadata["command_duration_seconds"] < 60.0
