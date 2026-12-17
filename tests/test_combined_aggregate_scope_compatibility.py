from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from photontest.realtest_artifacts import (
    FIXTURE_MANIFEST_SCHEMA_VERSION,
    file_identity,
    write_json_artifact,
)
from photontest.realtest_execution import (
    RealTestExecutionRequest,
    run_realtest_imported_case,
)


def test_noncanonical_library_alias_keeps_combined_aggregate_scope(
    tmp_path: Path,
) -> None:
    source = tmp_path / "combined_aggregate_alias.rts"
    source.write_text(
        "Library:\n"
        "    SourceNetExp: Combined(PositionSum(Side * FillFraction) + "
        "OrderSum(Side * FillFraction) + 0)\n"
        "\n"
        "Strategy: Leader\n"
        "    Side: Long\n"
        "    EntrySetup: C = 100\n"
        "    ExitRule: False\n"
        "    MaxPositions: 1\n"
        "    QtyType: Percent\n"
        "    Quantity: 10\n"
        "    QtyPrice: OrderPrice\n"
        "\n"
        "Strategy: Blocked\n"
        "    Side: Long\n"
        "    EntrySetup: C = 102\n"
        "    SetupSkip: SourceNetExp > 0.05\n"
        "    ExitRule: False\n"
        "    MaxPositions: 1\n"
        "    QtyType: Percent\n"
        "    Quantity: 10\n"
        "\n"
        "Strategy: Allowed\n"
        "    Side: Long\n"
        "    EntrySetup: C = 102\n"
        "    SetupSkip: SourceNetExp > 0.25\n"
        "    ExitRule: False\n"
        "    MaxPositions: 1\n"
        "    QtyType: Percent\n"
        "    Quantity: 10\n",
        encoding="utf-8",
    )
    data = tmp_path / "combined_aggregate_alias.csv"
    data.write_text(
        "Date,Symbol,Open,High,Low,Close,Volume\n"
        "2026-01-01,AAA,100,101,99,100,1000\n"
        "2026-01-02,AAA,101,102,100,101,1000\n"
        "2026-01-03,AAA,102,103,101,102,1000\n"
        "2026-01-04,AAA,103,104,102,103,1000\n"
        "2026-01-05,AAA,104,105,103,104,1000\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": FIXTURE_MANIFEST_SCHEMA_VERSION,
        "fixture_id": "combined-aggregate-alias",
        "source": file_identity(source, base_dir=tmp_path).to_dict(),
        "data": file_identity(data, base_dir=tmp_path).to_dict(),
        "symbols": ["AAA"],
        "initial_capital": "100000",
        "engine_options": {
            "engine": "photon",
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
            "entry_order_days": 1,
            "use_available_bars": True,
            "shared_cash": True,
            "use_combined_equity": True,
            "allow_multi_strategy_same_symbol": True,
            "allow_opposite_same_sym": True,
            "liquidate_on_end": True,
        },
    }
    manifest_path = write_json_artifact(tmp_path / "manifest.json", manifest)

    result = run_realtest_imported_case(
        RealTestExecutionRequest(
            source_path=source,
            fixture_manifest_path=manifest_path,
            output_dir=tmp_path / "out",
        )
    )

    assert result.status == "completed"
    imported = json.loads(
        (tmp_path / "out" / "source-import.json").read_text(encoding="utf-8")
    )["imported_config"]
    assert "SourceNetExp" in imported["library"]
    trades = pd.read_csv(tmp_path / "out" / "source-trades.csv")
    assert trades["strategy"].tolist() == ["Leader", "Allowed"]
