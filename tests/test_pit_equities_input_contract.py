from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import (
    PortfolioConfig,
    StrategyConfig,
)
from photontest.app_services.services.result_store import ResultStore
from photontest.app_services.services.run_spec_builder import (
    build_run_spec_from_portfolio,
    build_sweep_run_specs,
    clone_run_spec_for_rerun,
)
from photontest.data_sources.pit_contract import (
    sha256_file,
    validate_pit_equities_dataset,
)
from photontest.engine_advanced_fast import run_backtest_advanced_fast

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests/fixtures/data/pit_equities_contract"
DATASET = FIXTURE_DIR / "membership_transition.csv"
SIDECAR = FIXTURE_DIR / "membership_transition.pit.json"


def _validated_identity() -> dict[str, object]:
    report = validate_pit_equities_dataset(DATASET, SIDECAR)
    assert report.status == "PASS"
    return report.data_identity()


def _portfolio(
    *,
    entry_setup: str = "is_in_universe & C > 0",
    strategy_type: str = "dsl",
    data_source: Path = DATASET,
    data_provenance: dict[str, object] | None = None,
) -> PortfolioConfig:
    return PortfolioConfig(
        name="pit-test",
        data_source=str(data_source),
        data_provenance=data_provenance or _validated_identity(),
        strategies=[
            StrategyConfig(
                name="membership-aware",
                strategy_type=strategy_type,
                python_class="Example" if strategy_type == "python" else None,
                entry_setup=entry_setup,
                exit_rule="bars_held >= 99",
            )
        ],
    )


def _copy_contract(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    dataset = tmp_path / "dataset.csv"
    dataset.write_bytes(DATASET.read_bytes())
    sidecar = tmp_path / "dataset.pit.json"
    metadata = json.loads(SIDECAR.read_text(encoding="utf-8"))
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    return dataset, sidecar, metadata


def test_fixture_passes_and_produces_compact_bound_identity() -> None:
    report = validate_pit_equities_dataset(DATASET, SIDECAR)

    assert report.status == "PASS"
    assert report.row_count == 13
    assert report.symbol_count == 3
    assert report.quality_summary["coverage_missing_row_count"] == 2
    assert report.quality_summary["split_or_corporate_action_suspicion_count"] == 0
    identity = report.data_identity()
    assert identity["quality_label"] == "validated_pit_membership"
    assert identity["dataset_sha256"] == sha256_file(DATASET)
    assert len(identity["sidecar_sha256"]) == 64
    assert len(identity["identity_sha256"]) == 64


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("duplicate", "duplicate_key"),
        ("non_boolean_membership", "invalid_membership"),
        ("hash_mismatch", "dataset_hash_mismatch"),
        ("double_actions", "double_corporate_actions"),
    ],
)
def test_validator_fails_closed_on_structural_and_adjustment_defects(
    tmp_path: Path, mutation: str, expected_code: str
) -> None:
    dataset, sidecar, metadata = _copy_contract(tmp_path)
    frame = pd.read_csv(dataset)
    if mutation == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        frame.to_csv(dataset, index=False)
        metadata["dataset_sha256"] = sha256_file(dataset)
    elif mutation == "non_boolean_membership":
        frame["is_in_universe"] = frame["is_in_universe"].map(
            {True: "yes", False: "no"}
        )
        frame.to_csv(dataset, index=False)
        metadata["dataset_sha256"] = sha256_file(dataset)
    elif mutation == "hash_mismatch":
        metadata["dataset_sha256"] = "0" * 64
    elif mutation == "double_actions":
        metadata["applies_separate_corporate_actions"] = True
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")

    report = validate_pit_equities_dataset(dataset, sidecar)

    assert report.status == "FAIL"
    assert expected_code in {issue.code for issue in report.issues}


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_adjustment_flag_requires_a_real_boolean(
    tmp_path: Path, value: object
) -> None:
    dataset, sidecar, metadata = _copy_contract(tmp_path)
    metadata["applies_separate_corporate_actions"] = value
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")

    report = validate_pit_equities_dataset(dataset, sidecar)

    assert report.status == "FAIL"
    assert "invalid_corporate_action_flag" in {
        issue.code for issue in report.issues
    }


def test_adjustment_flag_is_required_when_policy_depends_on_it(tmp_path: Path) -> None:
    dataset, sidecar, metadata = _copy_contract(tmp_path)
    metadata.pop("applies_separate_corporate_actions")
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")

    report = validate_pit_equities_dataset(dataset, sidecar)

    assert report.status == "FAIL"
    assert "missing_provenance" in {issue.code for issue in report.issues}


@pytest.mark.parametrize(
    ("policy", "separate_actions", "expected_status", "expected_code"),
    [
        ("adjusted_no_separate_actions", False, "PASS", None),
        (
            "adjusted_no_separate_actions",
            True,
            "FAIL",
            "double_corporate_actions",
        ),
        (
            "unadjusted_with_separate_actions",
            True,
            "FAIL",
            "unbound_corporate_action_artifact",
        ),
        (
            "unadjusted_with_separate_actions",
            False,
            "FAIL",
            "unbound_corporate_action_artifact",
        ),
    ],
)
def test_adjustment_policy_truth_matrix(
    tmp_path: Path,
    policy: str,
    separate_actions: bool,
    expected_status: str,
    expected_code: str | None,
) -> None:
    dataset, sidecar, metadata = _copy_contract(tmp_path)
    metadata["adjustment_policy"] = policy
    metadata["applies_separate_corporate_actions"] = separate_actions
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")

    report = validate_pit_equities_dataset(dataset, sidecar)

    assert report.status == expected_status
    if expected_code is not None:
        assert expected_code in {issue.code for issue in report.issues}


def test_validated_identity_records_complete_adjustment_contract() -> None:
    identity = _validated_identity()

    assert identity["adjustment_policy"] == "adjusted_no_separate_actions"
    assert identity["applies_separate_corporate_actions"] is False
    assert identity["price_revision"] == "v1"


def test_missing_delisted_coverage_is_warning_not_survivorship_certification(
    tmp_path: Path,
) -> None:
    dataset, sidecar, metadata = _copy_contract(tmp_path)
    metadata["delisted_history"] = "unknown"
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")

    report = validate_pit_equities_dataset(dataset, sidecar)

    assert report.status == "WARN"
    assert {issue.code for issue in report.issues} == {"delisted_coverage_unverified"}
    assert "survivorship" not in json.dumps(report.data_identity()).lower()


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("nonfinite", "nonfinite_ohlcv"),
        ("nonpositive", "nonpositive_price"),
        ("inconsistent", "ohlc_inconsistent"),
        ("negative_volume", "negative_volume"),
    ],
)
def test_validator_rejects_invalid_market_data_values(
    tmp_path: Path, mutation: str, expected_code: str
) -> None:
    dataset, sidecar, metadata = _copy_contract(tmp_path)
    frame = pd.read_csv(dataset)
    if mutation == "nonfinite":
        frame["C"] = frame["C"].astype(float)
        frame.loc[0, "C"] = float("inf")
    elif mutation == "nonpositive":
        frame.loc[0, "O"] = 0
    elif mutation == "inconsistent":
        frame.loc[0, "H"] = frame.loc[0, "L"] - 1
    else:
        frame.loc[0, "V"] = -1
    frame.to_csv(dataset, index=False)
    metadata["dataset_sha256"] = sha256_file(dataset)
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")

    report = validate_pit_equities_dataset(dataset, sidecar)
    assert report.status == "FAIL"
    assert expected_code in {issue.code for issue in report.issues}


def test_validator_reports_deterministic_quality_warnings(tmp_path: Path) -> None:
    dataset, sidecar, metadata = _copy_contract(tmp_path)
    frame = pd.read_csv(dataset)
    frame.loc[1, ["O", "H", "L", "C"]] = [110, 112, 109, 111]
    frame.loc[1, "V"] = 1_000_000_000
    frame.to_csv(dataset, index=False)
    metadata["dataset_sha256"] = sha256_file(dataset)
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")

    report = validate_pit_equities_dataset(dataset, sidecar)
    codes = {issue.code for issue in report.issues}
    assert report.status == "WARN"
    assert {
        "corporate_action_anomaly",
        "extreme_price_move",
        "extreme_volume_outlier",
    } <= codes


def test_maintained_byo_pit_example_persists_provenance(tmp_path: Path) -> None:
    from examples.pit_equities_membership_example import run_example

    summary = run_example(tmp_path / "workspace")
    assert summary["validation_status"] == "PASS"
    assert summary["trade_count"] > 0
    assert summary["claim"] == "structurally_auditable_not_vendor_certified"
    assert Path(summary["artifact_path"], "pit-example-summary.json").is_file()


def test_membership_controls_new_entries_without_forcing_removal_liquidation() -> None:
    frame = (
        pd.read_csv(DATASET, parse_dates=["date"])
        .query("symbol != 'DEAD'")
        .set_index(["date", "symbol"])
        .sort_index()
    )
    strategy = AdvancedStrategy(
        name="pit-membership",
        side="long",
        entry_setup="is_in_universe & C > 0",
        exit_rule="bars_held >= 99",
        max_positions=3,
        qty_type="percent",
        quantity=0.2,
    )

    result = run_backtest_advanced_fast(
        strategy,
        frame,
        100_000.0,
        {
            "engine": "photon",
            "timeframe": "1d",
            "time_index_guard": "strict",
            "liquidate_on_end": True,
        },
    )

    aaa = [trade for trade in result["trades"] if trade["symbol"] == "AAA"]
    assert len(aaa) == 1
    # Membership becomes visible on bar 1; canonical next-bar execution first
    # permits entry on bar 2, never on the earlier false-membership bar.
    assert aaa[0]["entry_date"] == 2
    # Removal on final bar affects entry eligibility only. The held position is
    # not silently liquidated before the normal end-of-data close.
    assert aaa[0]["exit_date"] == len(result["bar_dates"]) - 1


def test_builder_labels_only_explicit_dsl_gates_and_propagates_identity() -> None:
    portfolio = _portfolio()
    spec, warnings, errors = build_run_spec_from_portfolio(portfolio)

    assert errors == []
    assert warnings == []
    assert spec.data_provenance["pit_claim_status"] == "validated_pit_membership"
    assert spec.data_provenance["membership_review"] == [
        {"strategy": "membership-aware", "status": "explicit_entry_gate"}
    ]

    sweep, sweep_warnings, sweep_errors = build_sweep_run_specs(
        portfolio, {"slippage_bps": [0.0, 1.0]}
    )
    assert sweep_errors == []
    assert sweep_warnings == []
    assert len(sweep) == 2
    assert all(item.data_provenance == spec.data_provenance for item in sweep)

    rerun, rerun_warnings, rerun_errors = clone_run_spec_for_rerun(spec)
    assert rerun_errors == []
    assert rerun_warnings == []
    assert rerun.data_provenance == spec.data_provenance


def test_builder_recognizes_membership_gate_through_library_or_selector() -> None:
    library_portfolio = _portfolio(entry_setup="pit_gate & C > 0")
    library_portfolio.library = {"pit_gate": "is_in_universe"}
    library_spec, library_warnings, library_errors = build_run_spec_from_portfolio(
        library_portfolio
    )
    assert library_errors == []
    assert library_warnings == []
    assert (
        library_spec.data_provenance["pit_claim_status"] == "validated_pit_membership"
    )

    selector_portfolio = _portfolio(entry_setup="C > 0")
    selector_portfolio.strategies[0].selector = {"universe": "is_in_universe"}
    selector_spec, selector_warnings, selector_errors = build_run_spec_from_portfolio(
        selector_portfolio
    )
    assert selector_errors == []
    assert selector_warnings == []
    assert (
        selector_spec.data_provenance["pit_claim_status"] == "validated_pit_membership"
    )


@pytest.mark.parametrize(
    ("entry_setup", "strategy_type", "claim_status"),
    [
        ("C > 0", "dsl", "entry_gate_unverified"),
        ("is_in_universe & C > 0", "python", "manual_membership_review"),
    ],
)
def test_builder_downgrades_unverifiable_membership_claims(
    entry_setup: str, strategy_type: str, claim_status: str
) -> None:
    spec, warnings, errors = build_run_spec_from_portfolio(
        _portfolio(entry_setup=entry_setup, strategy_type=strategy_type)
    )

    assert errors == []
    assert len(warnings) == 1
    assert spec.data_provenance["quality_label"] == "provenance_only"
    assert spec.data_provenance["pit_claim_status"] == claim_status


def test_changed_dataset_downgrades_claim_but_does_not_block_ordinary_run(
    tmp_path: Path,
) -> None:
    changed = tmp_path / "changed.csv"
    changed.write_bytes(DATASET.read_bytes() + b"\n")

    spec, warnings, errors = build_run_spec_from_portfolio(
        _portfolio(data_source=changed)
    )

    assert errors == []
    assert len(warnings) == 1
    assert spec.data_provenance["pit_claim_status"] == "stale_dataset_identity"


def test_tampered_compact_identity_is_downgraded() -> None:
    identity = _validated_identity()
    identity["membership_column"] = "not_the_bound_column"

    spec, warnings, errors = build_run_spec_from_portfolio(
        _portfolio(data_provenance=identity)
    )

    assert errors == []
    assert len(warnings) == 1
    assert spec.data_provenance["pit_claim_status"] == "invalid_identity_binding"


@pytest.mark.parametrize(
    ("portfolio", "expected_status"),
    [
        (_portfolio(), "validated_pit_membership"),
        (_portfolio(entry_setup="C > 0"), "entry_gate_unverified"),
        (
            _portfolio(
                data_provenance={
                    **_validated_identity(),
                    "membership_column": "tampered",
                }
            ),
            "invalid_identity_binding",
        ),
    ],
)
def test_photondesk_shared_entry_check_revalidates_and_mutates_snapshot(
    portfolio: PortfolioConfig,
    expected_status: str,
) -> None:
    from photontest.app_services.services.run_spec_builder import (
        check_portfolio_data_provenance,
    )

    checked, warnings = check_portfolio_data_provenance(portfolio)

    assert checked is portfolio.data_provenance
    assert checked["pit_claim_status"] == expected_status
    assert bool(warnings) is (expected_status != "validated_pit_membership")


def test_photondesk_shared_entry_check_downgrades_changed_dataset(
    tmp_path: Path,
) -> None:
    from photontest.app_services.services.run_spec_builder import (
        check_portfolio_data_provenance,
    )

    changed = tmp_path / "changed.csv"
    changed.write_bytes(DATASET.read_bytes() + b"\n")
    portfolio = _portfolio(data_source=changed)

    checked, warnings = check_portfolio_data_provenance(portfolio)

    assert checked["quality_label"] == "provenance_only"
    assert checked["pit_claim_status"] == "stale_dataset_identity"
    assert len(warnings) == 1


def test_identity_changes_fingerprint_and_persists_in_run_artifact(
    tmp_path: Path,
) -> None:
    identity = _validated_identity()
    spec = RunSpec(
        "pit-test",
        str(DATASET),
        "2020-01-01",
        "2020-01-05",
        data_provenance=identity,
    )
    changed = spec.clone(data_provenance={**identity, "dataset_sha256": "0" * 64})
    assert changed.fingerprint() != spec.fingerprint()

    store = ResultStore(tmp_path / "runs")
    record = store.create_run(spec)
    restored = store.get_run(record.run_id)
    assert restored is not None
    assert restored.spec.data_provenance == identity
    artifact = json.loads(
        (Path(record.artifact_path) / "run_spec.json").read_text(encoding="utf-8")
    )
    assert artifact["data_provenance"] == identity


def test_photondesk_run_spec_reconstructions_preserve_data_identity() -> None:
    """Every RunSpec constructed in a PhotonDesk service must carry data_provenance.

    Checked by AST rather than by comparing textual counts of "RunSpec(" and
    "data_provenance=". The count comparison failed on optimizer_service.py, which has one
    RunSpec and a second, perfectly legitimate `data_provenance=` inside a receipt namespace —
    a brittle test defect the suite baseline had misclassified as an R9/R10 product failure
    (audit F-08). The AST form asserts the actual intent: no RunSpec construction without the
    provenance keyword.
    """
    import ast as ast_mod

    service_files = [
        "walk_forward.py",
        "sweep_worker.py",
        "run_manager.py",
        "probe_service.py",
        "bars_service.py",
        "optimizer_service.py",
    ]
    service_root = ROOT / "photondesk/backend/photondesk/services"
    for filename in service_files:
        source = (service_root / filename).read_text(encoding="utf-8")
        tree = ast_mod.parse(source)
        runspec_calls = [
            node
            for node in ast_mod.walk(tree)
            if isinstance(node, ast_mod.Call)
            and (
                (isinstance(node.func, ast_mod.Name) and node.func.id == "RunSpec")
                or (isinstance(node.func, ast_mod.Attribute) and node.func.attr == "RunSpec")
            )
        ]
        assert runspec_calls, (
            f"{filename}: no RunSpec construction found; update this test's roster"
        )
        for call in runspec_calls:
            keyword_names = {kw.arg for kw in call.keywords}
            # `None` covers a **splat, whose contents are validated at runtime by
            # check_portfolio_data_provenance below.
            assert "data_provenance" in keyword_names or None in keyword_names, (
                f"{filename}:{call.lineno}: RunSpec constructed without data_provenance"
            )
        assert "data_provenance=getattr" not in source
        assert "check_portfolio_data_provenance" in source
