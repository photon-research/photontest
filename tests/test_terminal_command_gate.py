from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from scripts.complete_suite_gate import run_verification
from tools.run_terminal_gate import main


ROOT = Path(__file__).resolve().parent.parent


def test_generic_gate_supports_distinct_command_cwd_and_log_name(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    command_cwd = repo / "nested"
    command_cwd.mkdir(parents=True)
    output = tmp_path / "output"

    result = run_verification(
        output_root=output,
        command=[sys.executable, "-c", "from pathlib import Path; print(Path.cwd())"],
        collect_command=None,
        timeout_seconds=30,
        repo_root=repo,
        command_cwd=command_cwd,
        schema="photontest.terminal-command-gate.v1",
        log_filename="command.log",
    )

    metadata = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert result == 0
    assert metadata["schema"] == "photontest.terminal-command-gate.v1"
    assert metadata["command_cwd"] == str(command_cwd.resolve())
    assert str(command_cwd.resolve()) in (output / "command.log").read_text(
        encoding="utf-8"
    )
    assert metadata["remaining_descendants"] == []


def test_generic_cli_runs_command_after_separator(tmp_path: Path) -> None:
    output = tmp_path / "cli-output"

    result = main(
        [
            "--output-root",
            str(output),
            "--repo-root",
            str(tmp_path),
            "--timeout-seconds",
            "30",
            "--",
            sys.executable,
            "-c",
            "print('terminal-gate-ok')",
        ]
    )

    metadata = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert result == 0
    assert metadata["status"] == "passed"
    assert metadata["command"][-2:] == ["-c", "print('terminal-gate-ok')"]
    assert "terminal-gate-ok" in (output / "command.log").read_text(encoding="utf-8")


def test_generic_cli_is_directly_runnable_outside_the_source_root(
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tools/run_terminal_gate.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr


def test_generic_gate_reaps_spawned_descendants_on_timeout(tmp_path: Path) -> None:
    output = tmp_path / "descendant-timeout"
    parent_code = (
        "import subprocess,sys,time;"
        "subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']);"
        "time.sleep(30)"
    )

    result = run_verification(
        output_root=output,
        command=[sys.executable, "-c", parent_code],
        collect_command=None,
        timeout_seconds=0.75,
        repo_root=tmp_path,
        schema="photontest.terminal-command-gate.v1",
        log_filename="command.log",
    )

    metadata = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert result == 124
    assert metadata["status"] == "timed_out"
    assert len(metadata["timeout_tree"]) >= 2
    assert metadata["remaining_descendants"] == []
