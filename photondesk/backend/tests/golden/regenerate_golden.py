"""Regenerate the committed golden snapshot (R-0/F1).

Run AFTER an *intended* engine field change (when the drift test in
``test_golden_run.py`` fails because the contract legitimately moved):

    cd photondesk/backend && \
      .venv/bin/python \
        -m tests.golden.regenerate_golden

Snapshots SHAPE not values, but writes a real value slice for the frontend
contract test. Review the diff before committing.
"""

from __future__ import annotations

import json

from tests.golden.shape import SNAPSHOT_PATH, build_snapshot, run_golden_backtest


def main() -> None:
    run = run_golden_backtest()
    if run.status != "completed":
        raise SystemExit(f"golden backtest did not complete: {run.error_message}")
    snapshot = build_snapshot(run)
    SNAPSHOT_PATH.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    print(f"wrote {SNAPSHOT_PATH} ({len(snapshot['metric_types'])} metrics, "
          f"{len(snapshot['trade_types'])} trade keys, "
          f"{len(snapshot['trades'])} sample trades)")


if __name__ == "__main__":
    main()
