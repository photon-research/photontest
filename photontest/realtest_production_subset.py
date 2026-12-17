"""Production-subset probes for bounded RealTest compatibility claims."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from photontest.realtest_artifacts import file_identity, write_json_artifact
from photontest.realtest_execution import (
    RealTestExecutionRequest,
    run_realtest_imported_case,
)
from photontest.reconciliation_manifest import (
    INPUT_MANIFEST_SCHEMA_VERSION,
    build_input_manifest,
    compare_input_manifests,
)


ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_SUBSET_PROBE_SCHEMA_VERSION = (
    "photontest.realtest.production-subset-probe.v1"
)

COMMON_REQUIRED_ARTIFACTS = (
    "run_metadata.json",
    "rt_profile_manifest.json",
    "source-import.json",
    "source-ir.json",
    "source-stats.csv",
    "source-testlist.csv",
    "source-trades.csv",
    "warnings.json",
)
TRACE_REQUIRED_ARTIFACTS = COMMON_REQUIRED_ARTIFACTS + ("source-allocator-trace.csv",)

REQUIRED_FEATURE_FAMILIES = (
    "datafile_identity",
    "date_range_inclusivity",
    "symbol_availability",
    "bar_size_daily",
    "parser_import",
    "warmup_readiness",
    "setup_order_generation",
    "exits",
    "allocation_rank_state",
    "sizing_cost_pnl",
    "reports_exports",
)


@dataclass(frozen=True)
class ProductionSubsetProbeSpec:
    probe_id: str
    source_path: Path
    fixture_manifest_path: Path
    feature_families: tuple[str, ...]
    required_artifacts: tuple[str, ...] = COMMON_REQUIRED_ARTIFACTS
    description: str = ""


@dataclass(frozen=True)
class FeatureFamilyDecision:
    family: str
    matrix_row: str
    final_status: str
    native_realtest_status: str
    evidence_basis: str
    blocker: str | None = None


FEATURE_FAMILY_DECISIONS: Mapping[str, FeatureFamilyDecision] = {
    "datafile_identity": FeatureFamilyDecision(
        family="datafile_identity",
        matrix_row="Data/calendar/PIT contract",
        final_status="internal_invariant_only",
        native_realtest_status="not_directly_exported",
        evidence_basis="Input manifests and profile lineage identities compare source/data files before runtime claims.",
        blocker="Native RealTest does not export a complete PIT data-identity packet; Photon refuses incompatible manifests instead.",
    ),
    "date_range_inclusivity": FeatureFamilyDecision(
        family="date_range_inclusivity",
        matrix_row="Data/calendar/PIT contract",
        final_status="internal_invariant_only",
        native_realtest_status="not_directly_exported",
        evidence_basis="Manifest start/end fields and public date-slice fixtures prove inclusive-window handling on Photon artifacts.",
        blocker="Native RealTest does not expose a richer machine-readable date-window contract than configured exports.",
    ),
    "symbol_availability": FeatureFamilyDecision(
        family="symbol_availability",
        matrix_row="Data/calendar/PIT contract",
        final_status="internal_invariant_only",
        native_realtest_status="not_directly_exported",
        evidence_basis="Manifest symbols, data requirements, and multi-symbol profile fixture record the bounded public universe.",
        blocker="Native RealTest does not expose all symbol availability decisions as a complete exportable state table.",
    ),
    "bar_size_daily": FeatureFamilyDecision(
        family="bar_size_daily",
        matrix_row="RealTest importer/exporter behavior",
        final_status="final_supported",
        native_realtest_status="covered_by_capability_pack",
        evidence_basis="Phase 3 native pack accepted a daily CSV import/test route; public spine fixtures are daily-only.",
    ),
    "parser_import": FeatureFamilyDecision(
        family="parser_import",
        matrix_row="DSL parser and public syntax",
        final_status="final_supported",
        native_realtest_status="covered_by_capability_pack",
        evidence_basis="Phase 3 native parse/import routes passed; public spine probes compile through Photon import and audit.",
    ),
    "warmup_readiness": FeatureFamilyDecision(
        family="warmup_readiness",
        matrix_row="Engine runtime semantics",
        final_status="internal_invariant_only",
        native_realtest_status="not_directly_exported",
        evidence_basis="Public fixtures exercise available-bars and profile-backed readiness through Photon source artifacts.",
        blocker="Native RealTest does not export complete per-term warmup/readiness state for all supported formulas.",
    ),
    "setup_order_generation": FeatureFamilyDecision(
        family="setup_order_generation",
        matrix_row="RealTest source/setup semantics",
        final_status="blocked_realtest_surface",
        native_realtest_status="blocked_realtest_surface",
        evidence_basis="Public spine probes exercise setup/order generation; owner exact-term lane exists for future native state.",
        blocker="Exact native setup/order state is only partially observable through TestScan/log routes and cannot yet prove family-wide parity.",
    ),
    "exits": FeatureFamilyDecision(
        family="exits",
        matrix_row="Engine runtime semantics",
        final_status="blocked_realtest_surface",
        native_realtest_status="blocked_realtest_surface",
        evidence_basis="Public spine probes exercise exit rules and liquidation artifacts.",
        blocker="Native exports expose resulting trades/stats, not a complete exit-decision state surface for family-wide parity.",
    ),
    "allocation_rank_state": FeatureFamilyDecision(
        family="allocation_rank_state",
        matrix_row="Engine runtime semantics",
        final_status="blocked_realtest_surface",
        native_realtest_status="blocked_realtest_surface",
        evidence_basis="Shared-cash and multi-symbol public probes exercise Photon allocator/rank state and allocator trace artifacts.",
        blocker="Native RealTest does not expose exact candidate queue, cap, and allocator state needed for family-wide parity.",
    ),
    "sizing_cost_pnl": FeatureFamilyDecision(
        family="sizing_cost_pnl",
        matrix_row="Money-path accounting",
        final_status="blocked_realtest_surface",
        native_realtest_status="blocked_realtest_surface",
        evidence_basis=(
            "Public probes emit trades/stats/testlist and allocator sizing traces for "
            "bounded cash/percent sizing; current Photon financial identity gates close "
            "only the documented local money path."
        ),
        blocker=(
            "Exact native RealTest sizing, cost attribution, and PnL decomposition are "
            "not available as current candidate-bound machine evidence."
        ),
    ),
    "reports_exports": FeatureFamilyDecision(
        family="reports_exports",
        matrix_row="RealTest importer/exporter behavior",
        final_status="final_supported",
        native_realtest_status="covered_by_capability_pack",
        evidence_basis="Phase 3 native pack accepted SaveTestListAs, SaveTradesAs, SaveStatsAs, SavePositionsAs, and SaveScanAs.",
    ),
}


def default_public_probe_specs() -> tuple[ProductionSubsetProbeSpec, ...]:
    spine = ROOT / "tests" / "fixtures" / "realtest_spine"
    return (
        ProductionSubsetProbeSpec(
            probe_id="simple_synthetic",
            source_path=ROOT / "tests" / "fixtures" / "simple.rts",
            fixture_manifest_path=spine / "simple_fixture_manifest.json",
            feature_families=(
                "datafile_identity",
                "date_range_inclusivity",
                "bar_size_daily",
                "parser_import",
                "warmup_readiness",
                "setup_order_generation",
                "exits",
                "sizing_cost_pnl",
                "reports_exports",
            ),
            description="Single-symbol long strategy over public synthetic OHLCV.",
        ),
        ProductionSubsetProbeSpec(
            probe_id="no_trade",
            source_path=spine / "no_trade.rts",
            fixture_manifest_path=spine / "no_trade_fixture_manifest.json",
            feature_families=(
                "date_range_inclusivity",
                "setup_order_generation",
                "reports_exports",
            ),
            description="Header-only trade/stats path for a false setup.",
        ),
        ProductionSubsetProbeSpec(
            probe_id="next_close_entry",
            source_path=spine / "next_close_entry.rts",
            fixture_manifest_path=spine / "next_close_entry_fixture_manifest.json",
            feature_families=(
                "setup_order_generation",
                "exits",
                "sizing_cost_pnl",
                "reports_exports",
            ),
            required_artifacts=TRACE_REQUIRED_ARTIFACTS,
            description="Next-close entry timing plus allocator sizing trace.",
        ),
        ProductionSubsetProbeSpec(
            probe_id="shared_cash_dual_entry",
            source_path=spine / "shared_cash_dual_entry.rts",
            fixture_manifest_path=spine / "shared_cash_dual_entry_fixture_manifest.json",
            feature_families=(
                "setup_order_generation",
                "allocation_rank_state",
                "sizing_cost_pnl",
                "reports_exports",
            ),
            required_artifacts=TRACE_REQUIRED_ARTIFACTS,
            description="Two strategies competing for shared cash.",
        ),
        ProductionSubsetProbeSpec(
            probe_id="multi_symbol_rank",
            source_path=spine / "multi_symbol_rank.rts",
            fixture_manifest_path=spine / "multi_symbol_rank_fixture_manifest.json",
            feature_families=(
                "datafile_identity",
                "symbol_availability",
                "parser_import",
                "warmup_readiness",
                "allocation_rank_state",
                "setup_order_generation",
                "reports_exports",
            ),
            description="Profile-backed rank/can-trade fields across a multi-symbol fixture.",
        ),
    )


def run_public_production_subset_probe_pack(
    *,
    output_root: str | Path,
    specs: Sequence[ProductionSubsetProbeSpec] | None = None,
) -> dict[str, Any]:
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    probe_specs = default_public_probe_specs() if specs is None else tuple(specs)
    _validate_probe_specs(probe_specs)
    probe_results = [
        run_public_production_subset_probe(spec, output_root=root)
        for spec in probe_specs
    ]
    feature_families = build_feature_family_statuses(probe_results)
    missing = [
        family
        for family in REQUIRED_FEATURE_FAMILIES
        if feature_families[family]["public_regression_status"] != "available"
    ]
    failed = [
        result["probe_id"]
        for result in probe_results
        if result["status"] != "completed"
    ]
    status = (
        "blocked"
        if missing or failed
        else "completed_with_blockers"
        if any(
            row["final_status"] == "blocked_realtest_surface"
            for row in feature_families.values()
        )
        else "completed"
    )
    packet = {
        "schema_version": PRODUCTION_SUBSET_PROBE_SCHEMA_VERSION,
        "status": status,
        "claim_boundary": (
            "Public production-subset probe evidence only. This is not blanket "
            "RealTest parity, owner RTS reconciliation, money realism, performance, "
            "PhotonDesk, or live-trading readiness."
        ),
        "required_feature_families": list(REQUIRED_FEATURE_FAMILIES),
        "probe_count": len(probe_results),
        "probes": probe_results,
        "feature_families": [
            feature_families[family] for family in REQUIRED_FEATURE_FAMILIES
        ],
        "blocked_feature_families": [
            family
            for family, row in feature_families.items()
            if row["final_status"] == "blocked_realtest_surface"
        ],
        "missing_feature_families": missing,
        "failed_probe_ids": failed,
    }
    write_json_artifact(root / "production-subset-probe-packet.json", packet)
    return packet


def run_public_production_subset_probe(
    spec: ProductionSubsetProbeSpec,
    *,
    output_root: str | Path,
) -> dict[str, Any]:
    root = Path(output_root).expanduser().resolve()
    output_dir = root / spec.probe_id / "photon"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _read_fixture_manifest(spec.fixture_manifest_path)
    result = run_realtest_imported_case(
        RealTestExecutionRequest(
            source_path=spec.source_path,
            fixture_manifest_path=spec.fixture_manifest_path,
            output_dir=output_dir,
            run_metadata={
                "production_subset_probe_id": spec.probe_id,
                "feature_families": list(spec.feature_families),
            },
        )
    )
    realtest_manifest = _build_probe_input_manifest(
        spec=spec,
        fixture_manifest=manifest,
        engine="realtest",
    )
    photon_manifest = _build_probe_input_manifest(
        spec=spec,
        fixture_manifest=manifest,
        engine="photon",
    )
    write_json_artifact(output_dir / "realtest-input-manifest.json", realtest_manifest)
    write_json_artifact(output_dir / "photon-input-manifest.json", photon_manifest)
    manifest_comparison = compare_input_manifests(realtest_manifest, photon_manifest)
    artifact_rows = [
        {
            "name": name,
            "status": "present" if (output_dir / name).exists() else "missing",
        }
        for name in spec.required_artifacts
    ]
    missing_artifacts = [
        row["name"] for row in artifact_rows if row["status"] != "present"
    ]
    status = (
        "completed"
        if result.status == "completed"
        and not missing_artifacts
        and manifest_comparison.compatible
        else "blocked"
    )
    return {
        "probe_id": spec.probe_id,
        "description": spec.description,
        "status": status,
        "photon_status": result.status,
        "fixture_id": manifest.get("fixture_id"),
        "source": file_identity(spec.source_path, base_dir=ROOT).to_dict(),
        "fixture_manifest": file_identity(spec.fixture_manifest_path, base_dir=ROOT).to_dict(),
        "photon_output": file_identity(output_dir / "run_metadata.json", base_dir=root).to_dict()
        if (output_dir / "run_metadata.json").exists()
        else None,
        "feature_families": list(spec.feature_families),
        "required_artifacts": artifact_rows,
        "missing_required_artifacts": missing_artifacts,
        "input_manifest_schema": INPUT_MANIFEST_SCHEMA_VERSION,
        "input_manifest_status": {
            "status": "compatible" if manifest_comparison.compatible else "refused",
            "comparison": manifest_comparison.to_dict(),
            "realtest_manifest_sha256": realtest_manifest["manifest_sha256"],
            "photon_manifest_sha256": photon_manifest["manifest_sha256"],
        },
    }


def build_feature_family_statuses(
    probe_results: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    statuses: dict[str, dict[str, Any]] = {}
    for family in REQUIRED_FEATURE_FAMILIES:
        decision = FEATURE_FAMILY_DECISIONS[family]
        public_probe_ids = [
            str(result["probe_id"])
            for result in probe_results
            if family in set(result.get("feature_families") or [])
        ]
        completed_probe_ids = [
            str(result["probe_id"])
            for result in probe_results
            if family in set(result.get("feature_families") or [])
            and result.get("status") == "completed"
        ]
        public_status = "available" if completed_probe_ids else "missing"
        statuses[family] = {
            "family": family,
            "matrix_row": decision.matrix_row,
            "public_probe_ids": public_probe_ids,
            "completed_public_probe_ids": completed_probe_ids,
            "public_regression_status": public_status,
            "native_realtest_status": decision.native_realtest_status,
            "final_status": (
                decision.final_status
                if public_status == "available"
                else "evidence_pending"
            ),
            "evidence_basis": decision.evidence_basis,
            "blocker": decision.blocker,
        }
    return statuses


def _validate_probe_specs(specs: Sequence[ProductionSubsetProbeSpec]) -> None:
    probe_ids = [spec.probe_id for spec in specs]
    duplicate_ids = sorted(
        probe_id for probe_id in set(probe_ids) if probe_ids.count(probe_id) > 1
    )
    if duplicate_ids:
        raise ValueError(f"duplicate production-subset probe ids: {duplicate_ids}")
    known = set(REQUIRED_FEATURE_FAMILIES)
    unknown = sorted(
        family
        for spec in specs
        for family in spec.feature_families
        if family not in known
    )
    if unknown:
        raise ValueError(f"unknown production-subset feature families: {unknown}")
    missing_decisions = sorted(known - set(FEATURE_FAMILY_DECISIONS))
    if missing_decisions:
        raise ValueError(f"missing feature-family decisions: {missing_decisions}")


def _build_probe_input_manifest(
    *,
    spec: ProductionSubsetProbeSpec,
    fixture_manifest: Mapping[str, Any],
    engine: str,
) -> dict[str, Any]:
    source_identity = fixture_manifest.get("source")
    data_identity = fixture_manifest.get("data")
    if not isinstance(source_identity, Mapping) or not isinstance(data_identity, Mapping):
        raise ValueError(f"fixture manifest lacks source/data identity: {spec.probe_id}")
    source_path = _resolve_repo_path(source_identity["path"])
    data_path = _resolve_repo_path(data_identity["path"])
    return build_input_manifest(
        manifest_id=f"{spec.probe_id}:{engine}",
        engine=engine,
        symbols=tuple(str(symbol) for symbol in fixture_manifest["symbols"]),
        start_date=str(fixture_manifest["start_date"]),
        end_date=str(fixture_manifest["end_date"]),
        source_files={"source": source_path, "data": data_path},
        base_dir=ROOT,
        timeframe=str(fixture_manifest.get("bar_size") or "daily").lower(),
        metadata={
            "probe_id": spec.probe_id,
            "fixture_id": fixture_manifest.get("fixture_id"),
            "feature_families": list(spec.feature_families),
            "basis": "public_synthetic_production_subset_spine",
        },
    )


def _read_fixture_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"fixture manifest must be a JSON object: {path}")
    return payload


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return ROOT / candidate
