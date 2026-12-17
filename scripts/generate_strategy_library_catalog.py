"""Generate the shared source/wheel/PhotonDesk strategy preset data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.strategy_library import DOMAIN_DEMOS, PRODUCT_STARTERS


OUTPUT = ROOT / "photontest" / "examples" / "data" / "strategy_library_presets.json"


def rendered_catalog() -> str:
    payload = {
        "schema_version": 1,
        "starters": PRODUCT_STARTERS,
        "domain_demos": DOMAIN_DEMOS,
    }
    return json.dumps(payload, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the checked-in JSON is stale")
    args = parser.parse_args()
    expected = rendered_catalog()
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != expected:
            print(f"stale generated catalog: {OUTPUT.relative_to(ROOT)}")
            return 1
        print(f"catalog is current ({len(PRODUCT_STARTERS)} starters, {len(DOMAIN_DEMOS)} domain demos)")
        return 0
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({len(PRODUCT_STARTERS)} starters, {len(DOMAIN_DEMOS)} domain demos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
