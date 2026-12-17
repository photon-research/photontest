"""Auditable BYO-PIT equities example using redistributable synthetic data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.services.result_store import ResultStore
from photontest.data_sources.pit_contract import validate_pit_equities_dataset
from photontest.engine_advanced_fast import run_backtest_advanced_fast

EXAMPLE_DIR = Path(__file__).resolve().parent
DATASET = EXAMPLE_DIR / "data" / "pit_equities_membership" / "dataset.csv"
SIDECAR = DATASET.with_suffix(".pit.json")


def run_example(output_dir: str | Path) -> dict:
    report = validate_pit_equities_dataset(DATASET, SIDECAR)
    if report.status == "FAIL":
        raise RuntimeError(json.dumps(report.to_dict(), indent=2, default=str))
    identity = report.data_identity()
    frame = (
        pd.read_csv(DATASET, parse_dates=["date"])
        .set_index(["date", "symbol"])
        .sort_index()
    )
    strategy = AdvancedStrategy(
        name="ExplicitPITMembership",
        side="long",
        entry_setup="is_in_universe & C > 0",
        exit_rule="bars_held >= 2",
        max_positions=3,
        qty_type="percent",
        quantity=0.25,
    )
    result = run_backtest_advanced_fast(
        strategy,
        frame,
        initial_capital=100_000,
        # This dataset delists a symbol (no closes after removal). Under the RT
        # BarsHeld rule (2026-07-30) the position is held one bar longer than before
        # and would sit on a missing close, which strict held-close validation
        # correctly refuses. RealTest's behavior for delisted symbols is to exit on
        # the last available bar; liquidate_on_symbol_end is exactly that.
        options={"engine": "photon", "liquidate_on_symbol_end": True},
    )

    store = ResultStore(data_dir=Path(output_dir))
    spec = RunSpec(
        portfolio_name="BYO PIT membership example",
        data_source=str(DATASET),
        start_date="2020-01-01",
        end_date="2020-01-05",
        data_provenance=identity,
        notes="Structurally auditable synthetic example; not vendor-certified.",
    )
    record = store.create_run(spec)
    reopened = store.get_run(record.run_id)
    if reopened is None or reopened.spec.data_provenance != identity:
        raise RuntimeError("persisted PIT provenance did not reopen exactly")

    summary = {
        "run_id": record.run_id,
        "validation_status": report.status,
        "quality_label": identity["quality_label"],
        "identity_sha256": identity["identity_sha256"],
        "trade_count": len(result.get("trades", [])),
        "final_equity": float(result["final_equity"]),
        "artifact_path": record.artifact_path,
        "claim": "structurally_auditable_not_vendor_certified",
    }
    (Path(record.artifact_path) / "pit-example-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_example(args.output_dir), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
