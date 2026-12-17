from __future__ import annotations

import json
from pathlib import Path

import pytest

from photontest.reconciliation_status import (
    BLOCKING_MISMATCH_BUCKETS,
    mismatch_bucket_counts,
    status_from_mismatches,
)
from photontest.realtest_artifacts import MISMATCH_BUCKETS, validate_reconciliation
from photontest.realtest_reconciliation import (
    RealTestReconciliationRequest,
    reconcile_realtest_exports,
)


def _write_standard_artifacts(directory: Path, *, omit_stats: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "source-trades.csv").write_text(
        "strategy,symbol,side,entry_date,exit_date,pnl\n"
        "S,AAA,long,2026-01-02,2026-01-03,10\n",
        encoding="utf-8",
    )
    if not omit_stats:
        (directory / "source-stats.csv").write_text(
            "date,strategy,equity\n2026-01-03,S,100010\n",
            encoding="utf-8",
        )
    (directory / "source-testlist.csv").write_text(
        "strategy,trades,net_profit\nS,1,10\n",
        encoding="utf-8",
    )


def test_status_policy_classifies_empty_nonblocking_and_blocking_mismatches() -> None:
    assert status_from_mismatches([]) == "matched"
    assert (
        status_from_mismatches(
            [{"bucket": "formula_or_runtime_mismatch", "field": "trades.row_count"}]
        )
        == "mismatched"
    )

    for bucket in BLOCKING_MISMATCH_BUCKETS:
        assert status_from_mismatches([{"bucket": bucket}]) == "blocked"


def test_mismatch_bucket_counts_preserves_known_bucket_contract() -> None:
    counts = mismatch_bucket_counts(
        [
            {"bucket": "formula_or_runtime_mismatch"},
            {"bucket": "formula_or_runtime_mismatch"},
            {"bucket": "realtest_export_missing"},
        ],
        known_buckets=MISMATCH_BUCKETS,
    )

    assert list(counts) == sorted(MISMATCH_BUCKETS)
    assert counts["formula_or_runtime_mismatch"] == 2
    assert counts["realtest_export_missing"] == 1
    assert counts["manual_review_required"] == 0


def test_mismatch_bucket_counts_fails_closed_for_unknown_buckets() -> None:
    with pytest.raises(KeyError):
        mismatch_bucket_counts(
            [{"bucket": "new_unreviewed_bucket"}],
            known_buckets=MISMATCH_BUCKETS,
        )


def test_reconcile_public_interface_blocks_missing_realtest_export(tmp_path: Path) -> None:
    photontest_dir = tmp_path / "pt"
    realtest_dir = tmp_path / "rt"
    _write_standard_artifacts(photontest_dir)
    _write_standard_artifacts(realtest_dir, omit_stats=True)

    result = reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id="status-policy-missing-realtest-export",
            photontest_dir=photontest_dir,
            realtest_dir=realtest_dir,
            output_path=tmp_path / "reconciliation.json",
        )
    )

    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    validate_reconciliation(payload)
    assert result.status == "blocked"
    assert payload["status"] == "blocked"
    assert payload["mismatch_buckets"]["realtest_export_missing"] == 1


def test_reconcile_empty_exports_cannot_report_matched(tmp_path: Path) -> None:
    photontest_dir = tmp_path / "pt"
    realtest_dir = tmp_path / "rt"
    for directory in (photontest_dir, realtest_dir):
        directory.mkdir()
        (directory / "source-trades.csv").write_text(
            "strategy,symbol,side,entry_date,exit_date,pnl\n", encoding="utf-8"
        )
        (directory / "source-stats.csv").write_text(
            "date,strategy,equity\n", encoding="utf-8"
        )
        (directory / "source-testlist.csv").write_text(
            "strategy,trades,net_profit\n", encoding="utf-8"
        )

    result = reconcile_realtest_exports(RealTestReconciliationRequest(
        case_id="empty-evidence",
        photontest_dir=photontest_dir,
        realtest_dir=realtest_dir,
        output_path=tmp_path / "reconciliation.json",
    ))

    assert result.status == "not_comparable"
    payload = json.loads((tmp_path / "reconciliation.json").read_text(encoding="utf-8"))
    assert payload["mismatch_buckets"]["not_comparable_evidence"] == 3


def test_pure_not_comparable_evidence_is_its_own_status() -> None:
    """S13/B3: two empty exports that agree prove nothing — that is not a mismatch.

    Classifying empty evidence as "mismatched" made one word mean both "the numbers disagree"
    and "there is nothing to compare", and the CLI exit code could not distinguish them either.
    Promotion stays blocked (the status is not "matched"); the claim is just honest now.
    """
    rows = [{"bucket": "not_comparable_evidence"}]
    assert status_from_mismatches(rows) == "not_comparable"


def test_a_real_mismatch_dominates_not_comparable_evidence() -> None:
    """Mixed rows mean the comparable artifacts DID disagree — that is a mismatch."""
    rows = [
        {"bucket": "not_comparable_evidence"},
        {"bucket": "formula_or_runtime_mismatch"},
    ]
    assert status_from_mismatches(rows) == "mismatched"


def test_blocking_still_dominates_everything() -> None:
    rows = [
        {"bucket": "not_comparable_evidence"},
        {"bucket": "realtest_export_missing"},
    ]
    assert status_from_mismatches(rows) == "blocked"


def test_one_sided_empty_evidence_is_a_mismatch_not_not_comparable(tmp_path) -> None:
    """RealTest with zero trades versus Photon with trades is a disagreement about whether
    the strategy trades at all — automation must see exit 2, not exit 3."""
    rows = [{"bucket": "formula_or_runtime_mismatch"}]
    assert status_from_mismatches(rows) == "mismatched"
