from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.strategy_library._audit import DEFAULT_CSV_PATH
from examples.strategy_library._audit import DEFAULT_JSON_PATH
from examples.strategy_library._audit import audit_strategy_library
from examples.strategy_library._audit import write_audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit the bundled strategy library with guardrails.")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_PATH)
    parser.add_argument("--csv-out", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--oos-fraction", type=float, default=0.30)
    args = parser.parse_args(argv)

    rows = audit_strategy_library(oos_fraction=args.oos_fraction)
    write_audit(rows, json_path=args.json_out, csv_path=args.csv_out)
    research_only = sum(1 for row in rows if row["decision_grade"] != "candidate")
    print(
        json.dumps(
            {
                "rows": len(rows),
                "research_only": research_only,
                "json": str(args.json_out),
                "csv": str(args.csv_out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())