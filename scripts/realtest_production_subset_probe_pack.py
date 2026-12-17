#!/usr/bin/env python
"""Run the public RealTest production-subset probe pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from photontest.realtest_artifacts import write_json_artifact
from photontest.realtest_production_subset import (
    run_public_production_subset_probe_pack,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("reconciliation_outputs/realtest_production_subset_probe"),
    )
    parser.add_argument("--packet-output", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    packet = run_public_production_subset_probe_pack(output_root=args.output_root)
    if args.packet_output:
        write_json_artifact(args.packet_output, packet)
    if args.json:
        print(json.dumps(packet, indent=2, sort_keys=True))
    return 1 if packet["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
