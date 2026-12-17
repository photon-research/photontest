"""Run the monolithic release suite in one owned, bounded process tree."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from typing import Any, Sequence

import psutil


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _monotonic() -> float:
    """Clock seam for deterministic timeout-boundary tests."""
    return time.monotonic()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo_root: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _process_record(process: psutil.Process) -> dict[str, Any]:
    try:
        return {
            "pid": process.pid,
            "create_time": process.create_time(),
            "name": process.name(),
        }
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return {"pid": process.pid, "create_time": None, "name": "unavailable"}


def _owned_tree(root_pid: int) -> list[psutil.Process]:
    try:
        root = psutil.Process(root_pid)
        return [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def _terminate_owned_tree(root_pid: int) -> tuple[list[dict[str, Any]], list[int]]:
    processes = _owned_tree(root_pid)
    records = [_process_record(process) for process in processes]
    for process in reversed(processes):
        try:
            process.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(processes, timeout=5.0)
    for process in alive:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(alive, timeout=5.0)
    return records, [process.pid for process in alive if process.is_running()]


def _test_totals(text: str) -> dict[str, int]:
    totals: dict[str, int] = {}
    for count, label in re.findall(
        r"(\d+)\s+(passed|failed|skipped|xfailed|xpassed|errors?)\b", text
    ):
        canonical = "error" if label.startswith("error") else label
        totals[canonical] = int(count)
    return totals


def _collect_count(text: str) -> int | None:
    matches = re.findall(r"(\d+)\s+(?:tests?|items?)\s+collected", text)
    return int(matches[-1]) if matches else None


def _environment_metadata() -> dict[str, Any]:
    packages = sorted(
        (
            {"name": distribution.metadata.get("Name", distribution.name), "version": distribution.version}
            for distribution in importlib.metadata.distributions()
        ),
        key=lambda row: str(row["name"]).casefold(),
    )
    plugins = sorted(
        {
            entry.name
            for entry in importlib.metadata.entry_points(group="pytest11")
        }
    )
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "installed_packages": packages,
        "pytest_plugins": plugins,
    }


def run_verification(
    *,
    output_root: Path,
    command: Sequence[str],
    collect_command: Sequence[str] | None,
    timeout_seconds: float,
    repo_root: Path,
    work_root: Path | None = None,
    command_cwd: Path | None = None,
    schema: str = "photontest.complete-suite-gate.v1",
    log_filename: str = "pytest.log",
) -> int:
    if output_root.exists():
        raise ValueError("output root must not already exist")
    output_root.mkdir(parents=True)
    command_cwd = repo_root if command_cwd is None else command_cwd
    if not command_cwd.is_dir():
        raise ValueError(f"command cwd does not exist: {command_cwd}")
    if Path(log_filename).name != log_filename:
        raise ValueError("log filename must be a plain filename")
    temp_root = work_root if work_root is not None else output_root / "temp"
    if temp_root.exists():
        raise ValueError("work root must not already exist")
    temp_root.mkdir(parents=True)
    overall_started = _monotonic()
    start_utc = _utc()
    env = os.environ.copy()
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            # This release gate runs the whole suite on purpose; tests/conftest.py stops a bare whole-suite run otherwise.
            "PHOTONTEST_ALLOW_FULL_PYTEST": "1",
            "TEMP": str(temp_root.resolve()),
            "TMP": str(temp_root.resolve()),
        }
    )
    commit = _git(repo_root, "rev-parse", "HEAD")
    dirty = _git(repo_root, "status", "--porcelain")
    start_payload = {
        "schema": schema,
        "start_utc": start_utc,
        "cwd": str(repo_root.resolve()),
        "command_cwd": str(command_cwd.resolve()),
        "commit": commit,
        "dirty": bool(dirty),
        "dirty_paths": dirty.splitlines(),
        "command": list(command),
        "collect_command": list(collect_command) if collect_command else None,
        "timeout_seconds": float(timeout_seconds),
        "temp_root": str(temp_root.resolve()),
        "environment": _environment_metadata(),
    }
    (output_root / "verification.start.json").write_text(
        json.dumps(start_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    collect_count = None
    collect_exit_code = None
    collect_log = output_root / "collect.log"
    if collect_command is not None:
        collect = subprocess.run(
            list(collect_command),
            cwd=command_cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(60.0, min(float(timeout_seconds), 1800.0)),
        )
        collect_text = collect.stdout + collect.stderr
        collect_log.write_text(collect_text, encoding="utf-8")
        collect_exit_code = int(collect.returncode)
        collect_count = _collect_count(collect_text)

    log_path = output_root / log_filename
    creation_flags = (
        subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    )
    timed_out = False
    peak_rss = 0
    timeout_tree: list[dict[str, Any]] = []
    remaining: list[int] = []
    with log_path.open("w", encoding="utf-8", newline="") as log:
        command_started = _monotonic()
        process = subprocess.Popen(
            list(command),
            cwd=command_cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        root_pid = process.pid
        root_creation_time = psutil.Process(root_pid).create_time()
        while process.poll() is None:
            elapsed = _monotonic() - command_started
            for owned in _owned_tree(root_pid):
                try:
                    peak_rss = max(peak_rss, owned.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if elapsed >= float(timeout_seconds):
                timed_out = True
                timeout_tree, remaining = _terminate_owned_tree(root_pid)
                break
            time.sleep(0.1)
        if timed_out:
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                remaining.append(root_pid)
        exit_code = process.returncode
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    command_duration = _monotonic() - command_started
    totals = _test_totals(log_text)
    if timed_out:
        status = "timed_out"
        result_code = 124
    elif exit_code == 0 and (collect_exit_code in (None, 0)):
        status = "passed"
        result_code = 0
    else:
        status = "failed"
        result_code = int(exit_code if exit_code is not None else 1)
    metadata = {
        **start_payload,
        "end_utc": _utc(),
        "duration_seconds": _monotonic() - overall_started,
        "preflight_duration_seconds": command_started - overall_started,
        "command_duration_seconds": command_duration,
        "status": status,
        "root_pid": root_pid,
        "root_creation_time": root_creation_time,
        "exit_code": exit_code,
        "collect_exit_code": collect_exit_code,
        "collect_only_count": collect_count,
        "test_totals": totals,
        "peak_rss_bytes": peak_rss,
        "log_sha256": _sha256(log_path),
        "log_byte_size": log_path.stat().st_size,
        "collect_log_sha256": _sha256(collect_log) if collect_log.exists() else None,
        "timeout_tree": timeout_tree,
        "remaining_descendants": sorted(set(remaining)),
    }
    (output_root / "verification.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=3 * 60 * 60)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--work-root",
        type=Path,
        help="Nonexistent short TEMP/TMP root; keep it outside synchronized artifact trees.",
    )
    args = parser.parse_args(argv)
    python = str((args.repo_root / ".venv/Scripts/python.exe").resolve())
    return run_verification(
        output_root=args.output_root,
        command=[python, "-m", "pytest", "-q", "--disable-warnings"],
        collect_command=[python, "-m", "pytest", "--collect-only", "-q"],
        timeout_seconds=args.timeout_seconds,
        repo_root=args.repo_root,
        work_root=args.work_root,
    )


if __name__ == "__main__":
    raise SystemExit(main())
