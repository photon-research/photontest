#!/usr/bin/env python3
"""Rebuild every generated or copied file that a `bookkeeping` test compares, then run those tests (about a minute).

A lane failure in a test marked `bookkeeping` (pyproject.toml) means a derived file, count or hand list is behind the
code, not that trading behaviour broke. Run this, commit what it changed, and the branch needs no new full lane. What it
cannot rebuild needs a person: the test it prints at the end names the list to edit (the engine broad-except
classification).

    python tools/refresh_generated.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# The ledger rewrites a section of docs/RTS_LANGUAGE.md that llms-full.txt copies, so it runs before the llms files.
GENERATORS = ("tools/generate_realtest_compatibility_ledger.py", "tools/generate_datasets_doc.py",
              "tools/generate_llms_txt.py")
FAULT_TABLE_FIXTURE = ROOT / "photondesk/backend/tests/fixtures/live_fault_table.json"
KNOWN_BUGS = ROOT / "KNOWN_BUGS.md"
# (file, its bullet label in KNOWN_BUGS.md): tests/test_known_bugs_silent_except_counts.py checks the same pairs.
EXCEPT_COUNTED = (("photontest/engine_advanced_fast.py", "engine_advanced_fast.py"),
                  ("photontest/fast_compile.py", "fast_compile.py"),
                  ("photontest_live/daemon/service.py", "photontest_live/daemon/service.py"))


def refresh_fault_table() -> None:
    """The PhotonDesk fault-table fixture is a copy of the daemon's table (the UI's vitest renders it)."""
    from photontest_live.fault_policy import fault_table

    FAULT_TABLE_FIXTURE.write_text(json.dumps(fault_table(), indent=1) + "\n", encoding="utf-8")


def refresh_except_counts() -> None:
    text = KNOWN_BUGS.read_text(encoding="utf-8")
    for path, label in EXCEPT_COUNTED:
        count = len(re.findall(r"except Exception", (ROOT / path).read_text(encoding="utf-8")))
        text = re.sub(r"(-\s*`" + re.escape(label) + r"`\s*:\s*)\d+", rf"\g<1>{count}", text, count=1)
    KNOWN_BUGS.write_text(text, encoding="utf-8")


def main() -> int:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))}
    left = []
    for script in GENERATORS:
        print(f"refresh: {script}", flush=True)
        if subprocess.run([sys.executable, script], cwd=ROOT, env=env).returncode:
            print(f"refresh: {script} failed (see above); the others go on", flush=True)
            left.append(script)
    sys.path.insert(0, str(ROOT))
    refresh_fault_table()
    refresh_except_counts()
    print("refresh: fault-table fixture, KNOWN_BUGS.md except counts", flush=True)
    for tests, extra in (("tests", ()), ("photondesk/backend/tests", (str(ROOT / "photondesk/backend"),))):
        test_env = {**env, "PYTHONPATH": os.pathsep.join((*extra, env["PYTHONPATH"]))}
        code = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-o", "addopts=",
                               "-m", "bookkeeping", tests], cwd=ROOT, env=test_env).returncode
        if code:  # 5 (nothing ran) is a failure too: both folders hold bookkeeping tests
            print(f"bookkeeping tests still fail in {tests}: edit the list each failure names", flush=True)
            return 1
    print(f"bookkeeping tests pass; commit the refreshed files{', but these are not refreshed: ' + ', '.join(left) if left else ''}", flush=True)
    return 1 if left else 0


if __name__ == "__main__":
    raise SystemExit(main())
