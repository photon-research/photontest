from __future__ import annotations

import json
from pathlib import Path

from photontest.realtest_artifacts import validate_reconciliation
from photontest.realtest_reconciliation import (
    RealTestReconciliationRequest,
    reconcile_realtest_exports,
)
from photontest.realtest_source_logic import source_logic_sha256_file


def _write_standard_artifacts(directory: Path, *, extra_trade: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    trades = [
        "strategy,symbol,side,entry_date,exit_date,pnl",
        "S,AAA,long,2026-01-02,2026-01-03,10",
    ]
    if extra_trade:
        trades.append("S,BBB,long,2026-01-04,2026-01-05,20")
    (directory / "source-trades.csv").write_text("\n".join(trades) + "\n", encoding="utf-8")
    (directory / "source-stats.csv").write_text(
        "date,strategy,equity\n2026-01-03,S,100010\n",
        encoding="utf-8",
    )
    (directory / "source-testlist.csv").write_text(
        "strategy,trades,net_profit\nS,1,10\n",
        encoding="utf-8",
    )


def _write_photontest_profile(directory: Path, *, source_logic_sha: str) -> None:
    (directory / "rt_profile_manifest.json").write_text(
        json.dumps(
            {
                "source": {"sha256": "photontest-raw-source-sha"},
                "data": {
                    "sha256": "photontest-data-sha",
                    "start_date": "2026-01-01",
                    "end_date": "2026-01-05",
                    "symbols": ["AAA", "BBB"],
                },
                "lineage": {
                    "effective_source_logic_sha256": source_logic_sha,
                    "data_coverage": {
                        "start_date": "2026-01-01",
                        "end_date": "2026-01-05",
                        "symbols": ["AAA", "BBB"],
                    },
                    "data_requirements": {
                        "status": "available",
                        "required_columns": [{"name": "MarketCap", "status": "present"}],
                        "present_columns": ["MarketCap"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )


def test_rt_reconcile_exposes_partial_source_logic_without_realtest_profile(
    tmp_path: Path,
) -> None:
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    source = tmp_path / "source.rts"
    source.write_text(
        "Strategy: S\n"
        "    Side: Long\n"
        "    EntrySetup: C > 0\n"
        "    SetupScore: C\n",
        encoding="utf-8",
    )
    source_logic_sha = source_logic_sha256_file(source)
    _write_standard_artifacts(pt_dir)
    _write_standard_artifacts(rt_dir, extra_trade=True)
    _write_photontest_profile(pt_dir, source_logic_sha=source_logic_sha)

    result = reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="partial-lineage-source-logic",
            source_path=source,
            photontest_dir=pt_dir,
            realtest_dir=rt_dir,
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    validate_reconciliation(payload)
    assert result.status == "blocked"
    assert payload["profile_lineage"]["status"] == "partial"
    assert payload["profile_lineage"]["source_logic_sha256_match"] is True
    assert payload["profile_lineage"]["realtest"]["source_logic_sha256_source"] == "source_path"
    assert payload["profile_lineage"]["data_identity_relation"] == "unverified"
    missing_manifest = next(
        item for item in payload["mismatches"] if item["field"] == "profile_lineage.realtest_manifest"
    )
    assert missing_manifest["bucket"] == "realtest_export_missing"
    trade_row_mismatch = next(
        item for item in payload["mismatches"] if item["field"] == "trades.row_count"
    )
    assert trade_row_mismatch["bucket"] == "data_profile_mismatch"
    assert payload["mismatch_buckets"]["realtest_export_missing"] == 1
    assert payload["mismatch_buckets"]["formula_or_runtime_mismatch"] == 0


def test_rt_reconcile_buckets_partial_source_logic_mismatch_without_realtest_profile(
    tmp_path: Path,
) -> None:
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    source = tmp_path / "source.rts"
    source.write_text("Strategy: S\n    EntrySetup: C > 0\n", encoding="utf-8")
    different_source = tmp_path / "different.rts"
    different_source.write_text("Strategy: S\n    EntrySetup: C > 1\n", encoding="utf-8")
    _write_standard_artifacts(pt_dir)
    _write_standard_artifacts(rt_dir)
    _write_photontest_profile(
        pt_dir,
        source_logic_sha=source_logic_sha256_file(different_source),
    )

    result = reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="partial-lineage-source-logic-mismatch",
            source_path=source,
            photontest_dir=pt_dir,
            realtest_dir=rt_dir,
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    validate_reconciliation(payload)
    assert result.status == "blocked"
    assert payload["profile_lineage"]["status"] == "partial"
    assert payload["profile_lineage"]["source_logic_sha256_match"] is False
    missing_manifest = next(
        item for item in payload["mismatches"] if item["field"] == "profile_lineage.realtest_manifest"
    )
    assert missing_manifest["bucket"] == "realtest_export_missing"
    logic_mismatch = next(
        item for item in payload["mismatches"] if item["field"] == "profile_lineage.source_logic_sha256"
    )
    assert logic_mismatch["bucket"] == "data_profile_mismatch"
