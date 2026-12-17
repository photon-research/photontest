from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.realtest_release_evidence import (
    ARTIFACT_WORKFLOW_STATUSES,
    PUBLIC_SUITE_STATUSES,
    ReleaseEvidenceError,
    build_release_readiness_packet,
    summarize_private_realtest_packet,
    write_release_readiness_packet,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a tiered RealTest release-readiness evidence packet."
    )
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument(
        "--public-suite-status",
        required=True,
        choices=sorted(PUBLIC_SUITE_STATUSES),
    )
    parser.add_argument(
        "--artifact-workflow-status",
        default="not_run",
        choices=sorted(ARTIFACT_WORKFLOW_STATUSES),
    )
    parser.add_argument("--private-realtest-packet", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        private_summary = (
            summarize_private_realtest_packet(args.private_realtest_packet)
            if args.private_realtest_packet
            else None
        )
        payload = build_release_readiness_packet(
            commit_sha=args.commit_sha,
            public_suite_status=args.public_suite_status,
            private_realtest=private_summary,
            artifact_workflow_status=args.artifact_workflow_status,
        )
        write_release_readiness_packet(args.output, payload)
    except ReleaseEvidenceError as exc:
        raise SystemExit(f"error: private RealTest packet: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
