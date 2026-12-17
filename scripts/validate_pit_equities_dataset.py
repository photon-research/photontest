from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.data_sources.pit_contract import validate_pit_equities_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a PhotonTest PIT equities dataset")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--identity", action="store_true", help="include compact run identity")
    args = parser.parse_args()
    report = validate_pit_equities_dataset(args.dataset, args.sidecar)
    payload = report.to_dict()
    if args.identity and report.status != "FAIL":
        payload["data_identity"] = report.data_identity()
    print(json.dumps(payload, indent=2, default=str))
    return 1 if report.status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
