from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.realtest_windows_packet import (
    RealTestWindowsPacketError,
    build_return_manifest,
    load_request_packet,
    verify_return_manifest,
    write_request_packet,
    write_return_manifest,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate blind Windows RealTest request and return packets."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser(
        "create-request", help="validate and canonicalize a JSON request descriptor"
    )
    create.add_argument("descriptor", type=Path)
    create.add_argument("--output", required=True, type=Path)
    validate = commands.add_parser("validate-request")
    validate.add_argument("request", type=Path)
    finalize = commands.add_parser(
        "finalize-return",
        help="hash explicitly named native artifacts and write a return manifest",
    )
    finalize.add_argument("--request", required=True, type=Path)
    finalize.add_argument("--bundle-root", required=True, type=Path)
    finalize.add_argument("--realtest-version", required=True)
    finalize.add_argument(
        "--run-mode", required=True, choices=["test", "scan", "orders", "optimize"]
    )
    finalize.add_argument(
        "--status", required=True, choices=["complete", "partial", "failed"]
    )
    finalize.add_argument(
        "--artifact",
        action="append",
        default=[],
        metavar="NAME=RELATIVE_PATH",
        help="repeat for each explicitly requested artifact",
    )
    finalize.add_argument("--manual-steps-recorded", action="store_true")
    finalize.add_argument("--output", required=True, type=Path)
    verify = commands.add_parser("verify-return")
    verify.add_argument("--request", required=True, type=Path)
    verify.add_argument("--manifest", required=True, type=Path)
    verify.add_argument("--bundle-root", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "create-request":
            descriptor = json.loads(args.descriptor.read_text(encoding="utf-8"))
            result = write_request_packet(args.output, descriptor)
        elif args.command == "validate-request":
            request = load_request_packet(args.request)
            from photontest.realtest_windows_packet import request_sha256

            result = {
                "valid": True,
                "request_id": request["request_id"],
                "sha256": request_sha256(request),
            }
        elif args.command == "finalize-return":
            request = load_request_packet(args.request)
            artifacts: dict[str, str] = {}
            for item in args.artifact:
                if "=" not in item:
                    raise RealTestWindowsPacketError(
                        "--artifact must use NAME=RELATIVE_PATH"
                    )
                name, relative = item.split("=", 1)
                if name in artifacts:
                    raise RealTestWindowsPacketError(
                        f"duplicate --artifact name {name!r}"
                    )
                artifacts[name] = relative
            manifest = build_return_manifest(
                request,
                bundle_root=args.bundle_root,
                realtest_version=args.realtest_version,
                run_mode=args.run_mode,
                status=args.status,
                outputs=artifacts,
                manual_steps_recorded=args.manual_steps_recorded,
            )
            result = write_return_manifest(
                args.output, manifest, request, bundle_root=args.bundle_root
            )
        else:
            request = load_request_packet(args.request)
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            result = verify_return_manifest(
                manifest, request, bundle_root=args.bundle_root
            )
    except (OSError, json.JSONDecodeError, RealTestWindowsPacketError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
