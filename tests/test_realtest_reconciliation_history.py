from __future__ import annotations

import json
from pathlib import Path

from photontest.realtest_artifacts import validate_reconciliation
from photontest.reconciliation_manifest import build_input_manifest
from photontest.realtest_reconciliation import (
    RealTestReconciliationRequest,
    reconcile_realtest_exports,
)


def _write_matching_artifacts(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "source-trades.csv").write_text(
        "strategy,symbol,side,entry_date,exit_date,pnl\n"
        "S,AAA,long,2026-01-02,2026-01-03,10\n",
        encoding="utf-8",
    )
    (directory / "source-stats.csv").write_text(
        "date,strategy,equity\n2026-01-03,S,100010\n",
        encoding="utf-8",
    )
    (directory / "source-testlist.csv").write_text(
        "strategy,trades,net_profit\nS,1,10\n",
        encoding="utf-8",
    )


def test_rt_reconcile_marks_missing_history_probe_not_run(tmp_path: Path) -> None:
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    _write_matching_artifacts(pt_dir)
    _write_matching_artifacts(rt_dir)

    result = reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="history-not-run",
            photontest_dir=pt_dir,
            realtest_dir=rt_dir,
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    validate_reconciliation(payload)
    assert result.status == "matched"
    assert payload["realtest_history"] == {
        "status": "not_run",
        "reason": "RealTest skipped/history export was not supplied.",
        "artifact": None,
    }
    assert payload["photontest_skip_trace"] == {
        "status": "not_run",
        "reason": "PhotonTest allocator trace artifact was not emitted.",
        "artifact": None,
    }
    assert payload["mismatch_buckets"]["realtest_export_missing"] == 0


def test_rt_reconcile_blocks_matched_artifacts_on_manifest_mismatch(tmp_path: Path) -> None:
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    _write_matching_artifacts(pt_dir)
    _write_matching_artifacts(rt_dir)
    data_file = tmp_path / "prices.csv"
    data_file.write_text("Symbol,Date,Close\nAAA,2026-01-02,10\n", encoding="utf-8")
    realtest_manifest = build_input_manifest(
        manifest_id="rt",
        engine="realtest",
        symbols=["AAA"],
        start_date="2026-01-02",
        end_date="2026-01-03",
        source_files={"ohlcv": data_file},
        base_dir=tmp_path,
        snapshot_policy="finalized_close",
    )
    photontest_manifest = build_input_manifest(
        manifest_id="pt",
        engine="photon",
        symbols=["AAA"],
        start_date="2026-01-02",
        end_date="2026-01-03",
        source_files={"ohlcv": data_file},
        base_dir=tmp_path,
        snapshot_policy="decision_time_latest",
    )
    rt_manifest_path = tmp_path / "rt_manifest.json"
    pt_manifest_path = tmp_path / "pt_manifest.json"
    rt_manifest_path.write_text(json.dumps(realtest_manifest), encoding="utf-8")
    pt_manifest_path.write_text(json.dumps(photontest_manifest), encoding="utf-8")

    result = reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="manifest-mismatch",
            photontest_dir=pt_dir,
            realtest_dir=rt_dir,
            realtest_input_manifest=rt_manifest_path,
            photontest_input_manifest=pt_manifest_path,
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    validate_reconciliation(payload)
    assert result.status == "blocked"
    assert payload["manifest_status"]["status"] == "refused"
    assert payload["mismatch_buckets"]["data_profile_mismatch"] == 1
    assert payload["mismatches"][0]["field"] == "input_manifest.snapshot_policy"


def test_rt_reconcile_summarizes_realtest_history_skip_reasons(tmp_path: Path) -> None:
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    _write_matching_artifacts(pt_dir)
    _write_matching_artifacts(rt_dir)
    history = rt_dir / "history.csv"
    history.write_text(
        "Strategy,Symbol,Side,DateIn,Reason\n"
        "S,AAA,Skip,2026-01-02,max same symbol\n"
        "S,BBB,Skip,2026-01-03,max positions\n"
        "S,CCC,Skip,2026-01-03,setup skip\n"
        "S,DDD,Long,2026-01-04,\n",
        encoding="utf-8",
    )

    result = reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="history-available",
            photontest_dir=pt_dir,
            realtest_dir=rt_dir,
            realtest_history=history,
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    validate_reconciliation(payload)
    history_summary = payload["realtest_history"]
    assert result.status == "matched"
    assert history_summary["status"] == "available"
    assert history_summary["row_count"] == 4
    assert history_summary["skip_row_count"] == 3
    assert history_summary["columns"] == {
        "reason": "Reason",
        "side": "Side",
        "date": "DateIn",
        "strategy": "Strategy",
        "symbol": "Symbol",
    }
    assert history_summary["blocker_reason_counts"] == {
        "max_positions": 1,
        "max_same_symbol": 1,
        "setup_skip": 1,
    }
    assert history_summary["date_coverage"] == {
        "start_date": "2026-01-02",
        "end_date": "2026-01-03",
        "date_count": 2,
    }
    assert history_summary["blocker_chronology_sample"] == [
        {"date": "2026-01-02", "reason": "max_same_symbol", "count": 1},
        {"date": "2026-01-03", "reason": "max_positions", "count": 1},
        {"date": "2026-01-03", "reason": "setup_skip", "count": 1},
    ]


def test_rt_reconcile_history_ignores_filled_trade_exit_reasons_when_side_exists(
    tmp_path: Path,
) -> None:
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    _write_matching_artifacts(pt_dir)
    _write_matching_artifacts(rt_dir)
    history = rt_dir / "trades-with-skips.csv"
    history.write_text(
        "Strategy,Symbol,Side,DateIn,Reason\n"
        "S,AAA,Skip Long,2026-01-02,max same symbol\n"
        "S,BBB,Long,2026-01-03,end of test\n"
        "S,CCC,Short,2026-01-04,profit target\n",
        encoding="utf-8",
    )

    reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="history-tradelist-skips",
            photontest_dir=pt_dir,
            realtest_dir=rt_dir,
            realtest_history=history,
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    history_summary = payload["realtest_history"]
    assert history_summary["row_count"] == 3
    assert history_summary["skip_row_count"] == 1
    assert history_summary["reason_counts"] == {"max_same_symbol": 1}


def test_rt_reconcile_summarizes_photontest_allocator_skip_trace(tmp_path: Path) -> None:
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    _write_matching_artifacts(pt_dir)
    _write_matching_artifacts(rt_dir)
    history = rt_dir / "history.csv"
    history.write_text(
        "Strategy,Symbol,Side,DateIn,Reason\n"
        "S,AAA,Skip Long,2026-01-02,max same symbol\n"
        "S,BBB,Skip Long,2026-01-02,max positions\n"
        "S,CCC,Skip Long,2026-01-03,setup skip\n",
        encoding="utf-8",
    )
    raw = json.dumps(
        {
            "decision_trace": [
                {"symbol": "AAA", "scheduled": False, "reason": "max_same_symbol"},
                {"symbol": "BBB", "scheduled": False, "reason": "max positions"},
                {"symbol": "CCC", "scheduled": True},
            ]
        }
    )
    (pt_dir / "source-allocator-trace.csv").write_text(
        "EventType,Outcome,Strategy,Symbol,BarDate,Raw\n"
        f'allocation,,S,,2026-01-02,"{raw.replace(chr(34), chr(34) + chr(34))}"\n',
        encoding="utf-8",
    )
    (pt_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "engine_options": {
                    "allocator_trace_start_date": "2026-01-02",
                    "allocator_trace_end_date": "2026-01-03",
                },
            }
        ),
        encoding="utf-8",
    )

    reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="photontest-skip-trace",
            photontest_dir=pt_dir,
            realtest_dir=rt_dir,
            realtest_history=history,
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    trace_summary = payload["photontest_skip_trace"]
    assert trace_summary["status"] == "available"
    assert trace_summary["row_count"] == 1
    assert trace_summary["allocation_row_count"] == 1
    assert trace_summary["allocation_rows_with_decisions"] == 1
    assert trace_summary["decision_count"] == 3
    assert trace_summary["scheduled_decision_count"] == 1
    assert trace_summary["rejected_decision_count"] == 2
    assert trace_summary["rejected_reason_counts"] == {
        "max_positions": 1,
        "max_same_symbol": 1,
    }
    assert trace_summary["blocker_reason_counts"] == {
        "max_positions": 1,
        "max_same_symbol": 1,
        "setup_skip": 0,
    }
    assert trace_summary["trace_window"] == {
        "start_date": "2026-01-02",
        "end_date": "2026-01-03",
        "observed_start_date": "2026-01-02",
        "observed_end_date": "2026-01-02",
        "observed_date_count": 1,
    }
    assert trace_summary["realtest_history_comparison"]["setup_skip"] == {
        "realtest_skip_rows": 1,
        "photontest_rejected_decisions": 0,
        "delta_photontest_minus_realtest": -1,
    }


def test_rt_reconcile_blocks_when_explicit_realtest_history_is_missing(tmp_path: Path) -> None:
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    _write_matching_artifacts(pt_dir)
    _write_matching_artifacts(rt_dir)

    result = reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="history-missing",
            photontest_dir=pt_dir,
            realtest_dir=rt_dir,
            realtest_history=rt_dir / "missing-history.csv",
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    validate_reconciliation(payload)
    assert result.status == "blocked"
    assert payload["realtest_history"]["status"] == "missing"
    assert payload["mismatch_buckets"]["realtest_export_missing"] == 1
    missing = next(item for item in payload["mismatches"] if item["field"] == "realtest_history.file")
    assert missing["bucket"] == "realtest_export_missing"
