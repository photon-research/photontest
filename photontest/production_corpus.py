"""Production corpus manifest and runner for bounded release gates."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

from photontest.realtest_artifacts import write_json_artifact
from photontest.realtest_production_subset import (
    REQUIRED_FEATURE_FAMILIES,
    ProductionSubsetProbeSpec,
    default_public_probe_specs,
    run_public_production_subset_probe_pack,
)


ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_CORPUS_MANIFEST_SCHEMA = "photontest.production.corpus-manifest.v1"
PRODUCTION_CORPUS_REPORT_SCHEMA = "photontest.production.corpus-report.v1"

TINY_TIER = "tiny"
STANDARD_TIER = "standard"
PRIVATE_OWNER_TIER = "private_owner"
STRESS_TIER = "stress"
DEFAULT_RELEASE_TIERS = (TINY_TIER, STANDARD_TIER)


@dataclass(frozen=True)
class CorpusItem:
    item_id: str
    tier: str
    path: str
    feature_families: tuple[str, ...]
    data_requirement: str
    expected_outputs: tuple[str, ...]
    realtest_comparability: str
    runtime_budget_seconds: float
    release_gate: str
    runner: str
    availability: str = "public"
    privacy_class: str = "public"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "tier": self.tier,
            "path": self.path,
            "feature_families": list(self.feature_families),
            "data_requirement": self.data_requirement,
            "expected_outputs": list(self.expected_outputs),
            "realtest_comparability": self.realtest_comparability,
            "runtime_budget_seconds": self.runtime_budget_seconds,
            "release_gate": self.release_gate,
            "runner": self.runner,
            "availability": self.availability,
            "privacy_class": self.privacy_class,
            "metadata": dict(self.metadata),
        }


def default_corpus_items() -> tuple[CorpusItem, ...]:
    probe_items = tuple(_corpus_item_from_probe_spec(spec) for spec in default_public_probe_specs())
    docs_item = CorpusItem(
        item_id="docs_dsl_corpus_gate",
        tier=TINY_TIER,
        path="docs/dev/DSL_CORPUS_MANIFEST.json",
        feature_families=("parser_import", "setup_order_generation", "warmup_readiness"),
        data_requirement="checked-in public RTS fixtures and expression-validator examples",
        expected_outputs=("no_surprise_import_notes", "all_validator_expressions_valid"),
        realtest_comparability="docs_smoke_internal",
        runtime_budget_seconds=20.0,
        release_gate="G4 corpus/golden",
        runner="dsl_corpus_gate",
        metadata={"command": "scripts/dsl_corpus_gate.py"},
    )
    stress_item = CorpusItem(
        item_id="deterministic_fuzz_and_money_stress_hook",
        tier=STRESS_TIER,
        path="generated:deterministic-production-subset-fuzz",
        feature_families=tuple(REQUIRED_FEATURE_FAMILIES),
        data_requirement="deterministically generated synthetic OHLCV/profile fixtures",
        expected_outputs=("minimized_case_packet", "classification", "regression_or_blocker"),
        realtest_comparability="internal_invariants_and_native_where_available",
        runtime_budget_seconds=900.0,
        release_gate="opt-in stress",
        runner="deterministic_fuzz_stress",
        availability="opt_in_stress",
        privacy_class="public_generated",
        metadata={
            "fuzz_cases": [case["case_id"] for case in deterministic_fuzz_case_specs()],
            "metamorphic_cases": [case["case_id"] for case in metamorphic_case_specs()],
        },
    )
    return probe_items + (docs_item, stress_item)


def build_corpus_manifest(
    items: Sequence[CorpusItem] | None = None,
) -> dict[str, Any]:
    corpus_items = default_corpus_items() if items is None else tuple(items)
    coverage = build_feature_family_coverage(corpus_items)
    return {
        "schema_version": PRODUCTION_CORPUS_MANIFEST_SCHEMA,
        "item_count": len(corpus_items),
        "tiers": _tier_counts(corpus_items),
        "default_release_tiers": list(DEFAULT_RELEASE_TIERS),
        "feature_family_coverage": [coverage[family] for family in REQUIRED_FEATURE_FAMILIES],
        "missing_public_feature_families": [
            family
            for family, row in coverage.items()
            if not row["public_item_ids"]
        ],
        "update_policy": {
            "expected_outputs": "Update only with an intentional behavior change, minimized diff, and release-gate note.",
            "private_items": "Private confidence cannot become public claim evidence without a public or redacted-public twin.",
            "fuzz_failures": "Store minimized expected/actual/classification before any runtime patch.",
        },
        "deterministic_fuzz_cases": deterministic_fuzz_case_specs(),
        "metamorphic_cases": metamorphic_case_specs(),
        "items": [item.to_dict() for item in corpus_items],
    }


def run_production_corpus(
    *,
    output_root: str | Path,
    tiers: Sequence[str] = DEFAULT_RELEASE_TIERS,
    items: Sequence[CorpusItem] | None = None,
) -> dict[str, Any]:
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    corpus_items = default_corpus_items() if items is None else tuple(items)
    selected_tiers = tuple(tiers)
    selected_items = [item for item in corpus_items if item.tier in selected_tiers]
    manifest = build_corpus_manifest(corpus_items)
    write_json_artifact(root / "production-corpus-manifest.json", manifest)

    results: list[dict[str, Any]] = []
    probe_results = _run_selected_production_subset_probes(selected_items, output_root=root)
    results.extend(probe_results)
    for item in selected_items:
        if item.runner == "production_subset_probe":
            continue
        if item.runner == "dsl_corpus_gate":
            results.append(_run_dsl_corpus_gate(item, output_root=root))
        else:
            results.append(_skipped_item_result(item))

    status = _report_status(results)
    coverage = _report_feature_coverage(corpus_items, results)
    report = {
        "schema_version": PRODUCTION_CORPUS_REPORT_SCHEMA,
        "status": status,
        "selected_tiers": list(selected_tiers),
        "item_count": len(selected_items),
        "passed_item_count": sum(1 for item in results if item["status"] == "passed"),
        "skipped_item_count": sum(1 for item in results if item["status"] == "skipped"),
        "failed_item_count": sum(1 for item in results if item["status"] == "failed"),
        "feature_family_coverage": [coverage[family] for family in REQUIRED_FEATURE_FAMILIES],
        "item_results": results,
    }
    write_json_artifact(root / "production-corpus-report.json", report)
    return report


def build_feature_family_coverage(
    items: Sequence[CorpusItem],
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for family in REQUIRED_FEATURE_FAMILIES:
        family_items = [item for item in items if family in item.feature_families]
        rows[family] = {
            "family": family,
            "item_ids": [item.item_id for item in family_items],
            "public_item_ids": [
                item.item_id
                for item in family_items
                if item.availability == "public"
            ],
            "release_tiers": sorted({item.tier for item in family_items}),
        }
    return rows


def deterministic_fuzz_case_specs() -> list[dict[str, Any]]:
    return [
        _fuzz_case("setup_order_truth_table", "setup/order cases", "setup_order_generation", 7101),
        _fuzz_case("warmup_window_edges", "warmup-sensitive indicators", "warmup_readiness", 7102),
        _fuzz_case("rank_allocation_ties", "rank/allocation ties", "allocation_rank_state", 7103),
        _fuzz_case("missing_symbol_days", "missing data and calendar gaps", "symbol_availability", 7104),
        _fuzz_case("pyramiding_bounds", "pyramiding-disabled and pyramiding-limited cases", "setup_order_generation", 7105),
        _fuzz_case("cash_cost_position_edges", "cash/cost/position edge cases", "sizing_cost_pnl", 7106),
        _fuzz_case("source_round_trip", "source import/export round trips", "parser_import", 7107),
    ]


def metamorphic_case_specs() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "independent_strategy_reorder",
            "status": "executable_public_regression",
            "feature_family": "allocation_rank_state",
            "invariant": "Reordering an inactive independent strategy must not change the active strategy result.",
        },
        {
            "case_id": "inactive_symbol_addition",
            "status": "executable_public_regression",
            "feature_family": "symbol_availability",
            "invariant": "Adding a symbol that never enters must not change active-symbol trades.",
        },
        {
            "case_id": "dimensionless_price_scaling",
            "status": "registered_stress_hook",
            "feature_family": "setup_order_generation",
            "invariant": "Scale-invariant signals should preserve dimensionless setup truth where sizing precision permits.",
        },
        {
            "case_id": "zero_cost_identity",
            "status": "registered_phase8_hook",
            "feature_family": "sizing_cost_pnl",
            "invariant": "Zero-cost and zero-slippage variants must match accounting identities.",
        },
        {
            "case_id": "warmup_extension_stability",
            "status": "registered_stress_hook",
            "feature_family": "warmup_readiness",
            "invariant": "Adding pre-window warmup data must not alter the post-warmup match window.",
        },
        {
            "case_id": "calendar_slicing_inclusivity",
            "status": "covered_by_manifest_contract",
            "feature_family": "date_range_inclusivity",
            "invariant": "Start/end date slicing remains inclusive where the manifest declares it.",
        },
    ]


def _corpus_item_from_probe_spec(spec: ProductionSubsetProbeSpec) -> CorpusItem:
    tier = TINY_TIER if spec.probe_id in {"simple_synthetic", "no_trade"} else STANDARD_TIER
    return CorpusItem(
        item_id=f"public_{spec.probe_id}",
        tier=tier,
        path=_repo_path(spec.fixture_manifest_path),
        feature_families=spec.feature_families,
        data_requirement="checked-in public synthetic OHLCV/profile fixture",
        expected_outputs=spec.required_artifacts
        + ("realtest-input-manifest.json", "photon-input-manifest.json"),
        realtest_comparability="public_photon_probe_plus_phase3_native_export_surface",
        runtime_budget_seconds=30.0 if tier == TINY_TIER else 60.0,
        release_gate="G4 corpus/golden",
        runner="production_subset_probe",
        metadata={"probe_id": spec.probe_id, "source_path": _repo_path(spec.source_path)},
    )


def _run_selected_production_subset_probes(
    selected_items: Sequence[CorpusItem],
    *,
    output_root: Path,
) -> list[dict[str, Any]]:
    probe_items = [item for item in selected_items if item.runner == "production_subset_probe"]
    if not probe_items:
        return []
    specs_by_id = {spec.probe_id: spec for spec in default_public_probe_specs()}
    selected_specs = [specs_by_id[str(item.metadata["probe_id"])] for item in probe_items]
    packet = run_public_production_subset_probe_pack(
        output_root=output_root / "production-subset-probes",
        specs=selected_specs,
    )
    probes = {probe["probe_id"]: probe for probe in packet["probes"]}
    results = []
    for item in probe_items:
        probe_id = str(item.metadata["probe_id"])
        probe = probes[probe_id]
        results.append(
            {
                "item_id": item.item_id,
                "tier": item.tier,
                "runner": item.runner,
                "status": "passed" if probe["status"] == "completed" else "failed",
                "feature_families": list(item.feature_families),
                "artifact": f"production-subset-probes/{probe_id}/photon/run_metadata.json",
                "detail": {
                    "probe_id": probe_id,
                    "probe_status": probe["status"],
                    "input_manifest_status": probe["input_manifest_status"]["status"],
                    "missing_required_artifacts": probe["missing_required_artifacts"],
                },
            }
        )
    return results


def _run_dsl_corpus_gate(item: CorpusItem, *, output_root: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "dsl_corpus_gate.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    detail: dict[str, Any] = {
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
    }
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, Mapping):
        detail["rts_result_count"] = len(payload.get("rts_results") or [])
        detail["validator_result_count"] = len(payload.get("validator_results") or [])
    write_json_artifact(output_root / "dsl-corpus-gate-result.json", detail)
    return {
        "item_id": item.item_id,
        "tier": item.tier,
        "runner": item.runner,
        "status": "passed" if completed.returncode == 0 else "failed",
        "feature_families": list(item.feature_families),
        "artifact": "dsl-corpus-gate-result.json",
        "detail": {
            key: value
            for key, value in detail.items()
            if key not in {"stdout_tail", "stderr_tail"}
        },
    }


def _skipped_item_result(item: CorpusItem) -> dict[str, Any]:
    return {
        "item_id": item.item_id,
        "tier": item.tier,
        "runner": item.runner,
        "status": "skipped",
        "feature_families": list(item.feature_families),
        "artifact": None,
        "detail": {
            "availability": item.availability,
            "privacy_class": item.privacy_class,
            "reason": "opt-in corpus item is not part of the public release gate",
        },
    }


def _report_status(results: Sequence[Mapping[str, Any]]) -> str:
    if any(result.get("status") == "failed" for result in results):
        return "failed"
    if results and all(result.get("status") == "skipped" for result in results):
        return "completed_with_opt_in_skips"
    if any(result.get("status") == "skipped" for result in results):
        return "completed_with_skips"
    return "passed"


def _report_feature_coverage(
    items: Sequence[CorpusItem],
    results: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    base = build_feature_family_coverage(items)
    passed_by_item = {
        str(result["item_id"]): result
        for result in results
        if result.get("status") == "passed"
    }
    for family, row in base.items():
        passed_ids = [
            item_id
            for item_id in row["item_ids"]
            if item_id in passed_by_item
        ]
        row["passed_item_ids"] = passed_ids
        row["selected_passed"] = bool(passed_ids)
    return base


def _tier_counts(items: Sequence[CorpusItem]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item.tier] = counts.get(item.tier, 0) + 1
    return dict(sorted(counts.items()))


def _fuzz_case(
    case_id: str,
    category: str,
    feature_family: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "category": category,
        "feature_family": feature_family,
        "seed": seed,
        "status": "registered_deterministic_case",
    }


def _repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
