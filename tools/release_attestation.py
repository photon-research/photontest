from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.release_attestation import (
    build_candidate_identity,
    build_release_attestation,
    load_receipts,
    render_readiness_markdown,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an exact-candidate release readiness attestation."
    )
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--receipts-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--require-ready", action="store_true")
    parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="bind an additional executable artifact; repeat as needed",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    artifacts: dict[str, Path] = {}
    for value in args.artifact:
        name, separator, path = value.partition("=")
        if not separator or not name.strip() or not path.strip():
            raise SystemExit("--artifact must use NAME=PATH")
        if name in artifacts:
            raise SystemExit(f"duplicate --artifact name: {name}")
        candidate_path = Path(path)
        artifacts[name] = (
            candidate_path
            if candidate_path.is_absolute()
            else args.repo_root / candidate_path
        )
    candidate = build_candidate_identity(
        args.repo_root,
        wheel_path=args.wheel,
        artifact_paths=artifacts,
    )
    attestation = build_release_attestation(
        candidate, receipts=load_receipts(args.receipts_dir)
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(attestation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_readiness_markdown(attestation), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": attestation["status"],
                "release_authorized": attestation["release_authorized"],
                "output_json": str(args.output_json),
                "output_md": str(args.output_md),
            },
            sort_keys=True,
        )
    )
    if args.require_ready and not attestation["release_authorized"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
