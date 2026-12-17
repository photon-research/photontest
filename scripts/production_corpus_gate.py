#!/usr/bin/env python
"""Run the production corpus gate for selected tiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from photontest.production_corpus import DEFAULT_RELEASE_TIERS, run_production_corpus


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("reconciliation_outputs/production_corpus"),
    )
    parser.add_argument(
        "--tier",
        action="append",
        dest="tiers",
        help="Corpus tier to run. Defaults to tiny+standard release tiers.",
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tiers = tuple(args.tiers) if args.tiers else DEFAULT_RELEASE_TIERS
    report = run_production_corpus(output_root=args.output_root, tiers=tiers)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] in {"passed", "completed_with_skips"} else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
