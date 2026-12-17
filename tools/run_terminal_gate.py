"""Run one command in an owned, bounded process tree with immutable evidence."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).parent.resolve()
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.complete_suite_gate import run_verification


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--command-cwd", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a command is required after --")

    repo_root = args.repo_root.resolve()
    command_cwd = (
        args.command_cwd.resolve() if args.command_cwd is not None else repo_root
    )
    return run_verification(
        output_root=args.output_root,
        command=command,
        collect_command=None,
        timeout_seconds=args.timeout_seconds,
        repo_root=repo_root,
        work_root=args.work_root,
        command_cwd=command_cwd,
        schema="photontest.terminal-command-gate.v1",
        log_filename="command.log",
    )


if __name__ == "__main__":
    raise SystemExit(main())
