from __future__ import annotations

import json
from pathlib import Path

import pytest

from photontest.cli import main
from photontest.realtest_reconciliation import (
    RealTestReconciliationRequest,
    reconcile_realtest_exports,
)


def _write_exports(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "source-trades.csv").write_text(
        "strategy,symbol,side,entry_date,exit_date,pnl\nS,AAA,long,2026-01-02,2026-01-03,10\n",
        encoding="utf-8",
    )
    (directory / "source-stats.csv").write_text(
        "date,strategy,equity\n2026-01-03,S,100010\n", encoding="utf-8"
    )
    (directory / "source-testlist.csv").write_text(
        "strategy,trades,net_profit\nS,1,10\n", encoding="utf-8"
    )


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_rt_reconcile_cli_propagates_saved_comparison_label(tmp_path, capsys):
    pt_dir = tmp_path / "pt"
    rt_dir = tmp_path / "rt"
    _write_exports(pt_dir)
    _write_exports(rt_dir)
    _write_json(
        pt_dir / "comparison_manifest.json",
        {"engine_options": {"rt_compare_native_lookahead": True}},
    )
    output_path = tmp_path / "reconciliation.json"

    code = main(
        [
            "rt-reconcile",
            "--case-id",
            "comparison-label",
            "--photontest-dir",
            str(pt_dir),
            "--realtest-dir",
            str(rt_dir),
            "--output",
            str(output_path),
            "--json",
        ]
    )

    summary = json.loads(capsys.readouterr().out)
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert code == 0
    assert summary["rt_compare_native_lookahead"] is True
    assert report["rt_compare_native_lookahead"] is True


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("comparison_manifest.json", {"rt_compare_native_lookahead": False}),
        ("run_summary.json", {"engine_options": {"rt_compare_native_lookahead": False}}),
        ("run_spec.json", {"engine_options": {"rt_compare_native_lookahead": False}}),
        ("result.json", {"rt_compare_native_lookahead": False}),
    ],
)
def test_rt_reconcile_reads_saved_false_label(tmp_path, capsys, filename, payload):
    pt_dir = tmp_path / "pt"
    _write_exports(pt_dir)
    _write_exports(tmp_path / "rt")
    _write_json(pt_dir / filename, payload)

    main(
        [
            "rt-reconcile",
            "--case-id",
            "comparison-label-off",
            "--photontest-dir",
            str(pt_dir),
            "--realtest-dir",
            str(tmp_path / "rt"),
            "--output",
            str(tmp_path / "reconciliation.json"),
        ]
    )

    output = capsys.readouterr().out
    report = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    assert "comparison rt_compare_native_lookahead: false" in output
    assert report["rt_compare_native_lookahead"] is False


def test_rt_reconcile_omits_absent_comparison_label(tmp_path):
    pt_dir = tmp_path / "pt"
    _write_exports(pt_dir)
    output_path = tmp_path / "reconciliation.json"

    reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="unlabelled-legacy-run",
            output_path=output_path,
            photontest_dir=pt_dir,
        )
    )

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert "rt_compare_native_lookahead" not in report
