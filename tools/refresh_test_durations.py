#!/usr/bin/env python3
"""Rebuild tools/test_file_durations.json (the per-file seconds tools/select_test_gates.py balances shards with)
from pytest junit XML files, such as the ones tools/test_lane.py writes when TEST_LANE_JUNIT_DIR is set.

Each test file's seconds are the sum of its test cases' times. A file the junit files cover gets its new value; a file
they do not cover keeps its old one, so a partial run (one lane, one shard) refreshes only what it ran. Files under
two seconds are left out, as select_test_gates counts a missing file as DEFAULT_FILE_SECONDS.

    python tools/refresh_test_durations.py ~/.cache/nightly-tests/logs/junit-2026-11-26
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DURATIONS_PATH = ROOT / "tools/test_file_durations.json"
MIN_SECONDS = 2


def _test_file(classname: str) -> str | None:
    """The repository test file of a junit classname (dotted path, then any class names), or None."""
    parts = classname.split(".")
    for end in range(len(parts), 0, -1):
        path = "/".join(parts[:end]) + ".py"
        if (ROOT / path).is_file():
            return path
    return None


def file_seconds(paths: list[Path]) -> dict[str, float]:
    seconds: dict[str, float] = defaultdict(float)
    files = [xml for path in paths for xml in (sorted(path.glob("*.xml")) if path.is_dir() else [path])]
    for xml in files:
        for case in ET.parse(xml).iter("testcase"):
            path = _test_file(case.get("classname", ""))
            if path is not None:
                seconds[path] += float(case.get("time") or 0.0)
    return dict(seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("junit", nargs="+", type=Path, help="junit XML files, or directories of them")
    args = parser.parse_args(argv)
    measured = file_seconds(args.junit)
    if not measured:
        print("no test cases found; durations left unchanged")
        return 1
    durations = json.loads(DURATIONS_PATH.read_text(encoding="utf-8"))
    for path, value in measured.items():
        durations.pop(path, None)
        if value >= MIN_SECONDS:
            durations[path] = round(value)
    DURATIONS_PATH.write_text(json.dumps(dict(sorted(durations.items())), indent=2) + "\n", encoding="utf-8")
    print(f"{len(measured)} file(s) measured; {len(durations)} file(s) in {DURATIONS_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
