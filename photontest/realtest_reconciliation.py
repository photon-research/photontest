"""Reconcile RealTest exports with PhotonTest RTS-run artifacts.

This module compares artifact contracts, not RealTest internals. It is built to
record what evidence exists, what can be compared mechanically, and which
runbook bucket owns each mismatch or blocker.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import warnings

import pandas as pd

from photontest.realtest_artifacts import (
    MISMATCH_BUCKETS,
    RECONCILIATION_SCHEMA_VERSION,
    file_identity,
    validate_reconciliation,
    write_json_artifact,
)
from photontest.reconciliation_manifest import attach_manifest_status, load_input_manifest
from photontest.reconciliation_status import mismatch_bucket_counts, status_from_mismatches
from photontest.realtest_source_logic import source_logic_sha256_file


STANDARD_ARTIFACTS = {
    "trades": "source-trades.csv",
    "stats": "source-stats.csv",
    "testlist": "source-testlist.csv",
}


@dataclass(frozen=True)
class RealTestReconciliationRequest:
    case_id: str
    output_path: str | Path
    photontest_dir: str | Path
    realtest_dir: str | Path | None = None
    source_path: str | Path | None = None
    realtest_trades: str | Path | None = None
    realtest_stats: str | Path | None = None
    realtest_testlist: str | Path | None = None
    realtest_history: str | Path | None = None
    photontest_trades: str | Path | None = None
    photontest_stats: str | Path | None = None
    photontest_testlist: str | Path | None = None
    realtest_input_manifest: str | Path | None = None
    photontest_input_manifest: str | Path | None = None


@dataclass(frozen=True)
class RealTestReconciliationResult:
    status: str
    output_path: Path
    mismatch_buckets: dict[str, int]
    mismatch_count: int


def reconcile_realtest_exports(
    request: RealTestReconciliationRequest,
) -> RealTestReconciliationResult:
    output_path = Path(request.output_path)
    base_dir = output_path.parent
    photontest_dir = Path(request.photontest_dir)
    realtest_dir = Path(request.realtest_dir) if request.realtest_dir else None
    source_path, source_resolution = _resolve_reconciliation_source_path(
        request.source_path,
        realtest_dir=realtest_dir,
    )

    source_identity = (
        _safe_identity(source_path, base_dir=base_dir)
        if source_path
        else None
    )
    realtest_source_logic_sha256 = (
        _safe_source_logic_sha256(source_path)
        if source_path
        else None
    )
    photontest_artifacts = _artifact_identities(
        {
            "trades": request.photontest_trades,
            "stats": request.photontest_stats,
            "testlist": request.photontest_testlist,
        },
        default_dir=photontest_dir,
        base_dir=base_dir,
    )
    realtest_exports = _artifact_identities(
        {
            "trades": request.realtest_trades,
            "stats": request.realtest_stats,
            "testlist": request.realtest_testlist,
        },
        default_dir=realtest_dir,
        base_dir=base_dir,
    )
    mismatches: list[dict[str, Any]] = []
    realtest_history = _realtest_history_summary(
        Path(request.realtest_history) if request.realtest_history else None,
        base_dir=base_dir,
        mismatches=mismatches,
    )
    photontest_skip_trace = _photontest_skip_trace_summary(
        photontest_dir / "source-allocator-trace.csv",
        base_dir=base_dir,
        realtest_history=realtest_history,
        mismatches=mismatches,
    )

    metadata = _read_json_if_exists(photontest_dir / "run_metadata.json")
    comparison_label = _saved_native_lookahead_label(photontest_dir)
    source_ir = _read_json_if_exists(photontest_dir / "source-ir.json")
    expected_strategy_names = _source_ir_strategy_names(source_ir)
    source_trace = _source_trace_summary(
        source_ir,
        photontest_dir=photontest_dir,
        base_dir=base_dir,
    )
    profile_lineage = _compare_profile_lineage(
        photontest_dir=photontest_dir,
        realtest_dir=realtest_dir,
        realtest_source_logic_sha256=realtest_source_logic_sha256,
        mismatches=mismatches,
    )
    runtime_attribution_ready = _runtime_attribution_ready(profile_lineage)
    if metadata and metadata.get("status") != "completed":
        _add_mismatch(
            mismatches,
            bucket="photontest_execution_not_run",
            field="photontest.run_status",
            realtest_value=None,
            photontest_value=metadata.get("status"),
            evidence="photontest:run_metadata.json",
            hypothesis="PhotonTest did not produce an executable artifact set for this source.",
            next_action="fix" if metadata.get("status") == "failed" else "probe",
        )

    summaries: dict[str, Any] = {}
    data_profile_context = any(
        mismatch.get("bucket") == "data_profile_mismatch" for mismatch in mismatches
    )
    for artifact_name in ("trades", "stats", "testlist"):
        rt_path = _resolve_artifact_path(
            explicit=getattr(request, f"realtest_{artifact_name}"),
            default_dir=realtest_dir,
            default_name=STANDARD_ARTIFACTS[artifact_name],
        )
        pt_path = _resolve_artifact_path(
            explicit=getattr(request, f"photontest_{artifact_name}"),
            default_dir=photontest_dir,
            default_name=STANDARD_ARTIFACTS[artifact_name],
        )
        summaries[artifact_name] = _compare_csv_artifact(
            artifact_name,
            realtest_path=rt_path,
            photontest_path=pt_path,
            mismatches=mismatches,
            expected_strategy_names=expected_strategy_names,
            data_profile_context=data_profile_context,
            runtime_attribution_ready=runtime_attribution_ready,
        )
        data_profile_context = any(
            mismatch.get("bucket") == "data_profile_mismatch" for mismatch in mismatches
        )

    bucket_counts = mismatch_bucket_counts(mismatches)
    status = status_from_mismatches(mismatches)
    realtest_input_manifest = (
        load_input_manifest(request.realtest_input_manifest)
        if request.realtest_input_manifest
        else None
    )
    photontest_input_manifest = (
        load_input_manifest(request.photontest_input_manifest)
        if request.photontest_input_manifest
        else None
    )
    payload = {
        "schema_version": RECONCILIATION_SCHEMA_VERSION,
        "status": status,
        "case_id": request.case_id,
        "source": source_identity,
        "source_resolution": source_resolution,
        "realtest_exports": realtest_exports,
        "realtest_history": realtest_history,
        "photontest_skip_trace": photontest_skip_trace,
        "photontest_artifacts": photontest_artifacts,
        **(
            {"rt_compare_native_lookahead": comparison_label}
            if comparison_label is not None
            else {}
        ),
        "source_trace": source_trace,
        "profile_lineage": profile_lineage,
        "artifact_summaries": summaries,
        "mismatch_buckets": bucket_counts,
        "mismatches": mismatches,
    }
    payload = attach_manifest_status(
        payload,
        realtest_manifest=realtest_input_manifest,
        photon_manifest=photontest_input_manifest,
    )
    validate_reconciliation(payload)
    write_json_artifact(output_path, payload)
    return RealTestReconciliationResult(
        status=payload["status"],
        output_path=output_path,
        mismatch_buckets=dict(payload["mismatch_buckets"]),
        mismatch_count=len(payload["mismatches"]),
    )

def _runtime_attribution_ready(profile_lineage: Mapping[str, Any]) -> bool:
    if profile_lineage.get("status") != "available":
        return False
    coverage = profile_lineage.get("coverage_match")
    if not isinstance(coverage, Mapping):
        return False
    derivation = profile_lineage.get("data_derivation_comparison")
    derivation_issues = []
    if isinstance(derivation, Mapping):
        raw_issues = derivation.get("issue_statuses")
        derivation_issues = list(raw_issues) if isinstance(raw_issues, (list, tuple)) else []
    effective_start_match = coverage.get("effective_start_date", coverage.get("start_date"))
    effective_end_match = coverage.get("effective_end_date", coverage.get("end_date"))
    return (
        profile_lineage.get("source_logic_sha256_match") is True
        and profile_lineage.get("data_identity_relation") in {"byte_identical", "validated_transform_output"}
        and effective_start_match is True
        and effective_end_match is True
        and coverage.get("symbols") == "matched"
        and not derivation_issues
    )


def _resolve_reconciliation_source_path(
    explicit_source: str | Path | None,
    *,
    realtest_dir: Path | None,
) -> tuple[Path | None, dict[str, Any]]:
    if explicit_source:
        path = Path(explicit_source)
        return path, {"status": "explicit", "candidate_count": 1}
    if realtest_dir is None or not realtest_dir.exists():
        return None, {"status": "not_available", "candidate_count": 0}
    candidates = sorted(
        path
        for path in realtest_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".rts"
    )
    if len(candidates) == 1:
        return candidates[0], {"status": "auto_discovered", "candidate_count": 1}
    if not candidates:
        return None, {"status": "not_available", "candidate_count": 0}
    return None, {"status": "ambiguous", "candidate_count": len(candidates)}


def _artifact_identities(
    explicit_paths: Mapping[str, str | Path | None],
    *,
    default_dir: Path | None,
    base_dir: Path,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for artifact_name, explicit in explicit_paths.items():
        path = _resolve_artifact_path(
            explicit=explicit,
            default_dir=default_dir,
            default_name=STANDARD_ARTIFACTS[artifact_name],
        )
        out[artifact_name] = _safe_identity(path, base_dir=base_dir) if path else None
    return out


def _resolve_artifact_path(
    *,
    explicit: str | Path | None,
    default_dir: Path | None,
    default_name: str,
) -> Path | None:
    if explicit:
        return Path(explicit)
    if default_dir is None:
        return None
    return default_dir / default_name


def _safe_identity(path: Path | None, *, base_dir: Path) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        return file_identity(path, base_dir=base_dir).to_dict()
    except ValueError:
        identity = file_identity(path).to_dict()
        identity["path"] = path.name
        return identity


def _safe_source_logic_sha256(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    try:
        return source_logic_sha256_file(path)
    except Exception:
        return None


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _saved_native_lookahead_label(artifact_dir: Path) -> bool | None:
    """Return the comparison-only option label saved with a run, if present."""
    for filename in (
        "comparison_manifest.json",
        "run_summary.json",
        "run_spec.json",
        "result.json",
    ):
        payload = _read_json_if_exists(artifact_dir / filename)
        if not payload:
            continue
        candidates = [payload]
        for key in ("engine_options", "options"):
            options = payload.get(key)
            if isinstance(options, Mapping):
                candidates.append(options)
        for candidate in candidates:
            value = candidate.get("rt_compare_native_lookahead")
            if isinstance(value, bool):
                return value
    return None


def _source_ir_strategy_names(source_ir: Mapping[str, Any] | None) -> list[str]:
    if not source_ir:
        return []
    names: list[str] = []
    for item in source_ir.get("strategies") or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        if name:
            names.append(name)
    return sorted(set(names))


def _source_trace_summary(
    source_ir: Mapping[str, Any] | None,
    *,
    photontest_dir: Path,
    base_dir: Path,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "status": "not_available",
        "source_ir": _safe_identity(photontest_dir / "source-ir.json", base_dir=base_dir),
    }
    if not source_ir:
        summary["reason"] = "photontest source-ir.json is unavailable"
        return summary

    strategies: list[dict[str, Any]] = []
    field_ref_count = 0
    for item in source_ir.get("strategies") or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        source_map = item.get("source_map")
        if not name:
            continue
        fields = {}
        section_line = None
        if isinstance(source_map, Mapping):
            section_line = source_map.get("section_line")
            raw_fields = source_map.get("fields")
            if isinstance(raw_fields, Mapping):
                fields = {
                    str(field): dict(ref)
                    for field, ref in sorted(raw_fields.items())
                    if isinstance(ref, Mapping)
                }
                field_ref_count += len(fields)
        strategies.append(
            {
                "name": name,
                "section_line": section_line,
                "fields": fields,
            }
        )

    summary.update(
        {
            "status": "available",
            "source": source_ir.get("source"),
            "source_logic_sha256": source_ir.get("source_logic_sha256"),
            "strategy_count": len(strategies),
            "field_source_ref_count": field_ref_count,
            "strategies": strategies,
            "portfolio_library_keys": list(source_ir.get("portfolio_library_keys") or []),
        }
    )
    return summary


def _compare_profile_lineage(
    *,
    photontest_dir: Path,
    realtest_dir: Path | None,
    realtest_source_logic_sha256: str | None,
    mismatches: list[dict[str, Any]],
) -> dict[str, Any]:
    pt_profile = _read_json_if_exists(photontest_dir / "rt_profile_manifest.json")
    rt_profile = _read_json_if_exists(realtest_dir / "rt_profile_manifest.json") if realtest_dir else None
    summary: dict[str, Any] = {
        "status": "not_available",
        "photontest_manifest": "rt_profile_manifest.json" if pt_profile else None,
        "realtest_manifest": "rt_profile_manifest.json" if rt_profile else None,
    }
    if not pt_profile:
        summary["reason"] = "one or both profile manifests are unavailable"
        return summary
    if not rt_profile:
        return _partial_profile_lineage_from_photontest_profile(
            summary=summary,
            photontest_profile=pt_profile,
            realtest_source_logic_sha256=realtest_source_logic_sha256,
            mismatches=mismatches,
        )

    pt_source_sha = _profile_sha(pt_profile, "source")
    rt_source_sha = _profile_sha(rt_profile, "source")
    pt_source_logic_sha = _profile_source_logic_sha(pt_profile)
    rt_profile_source_logic_sha = _profile_source_logic_sha(rt_profile)
    rt_source_logic_sha = rt_profile_source_logic_sha or realtest_source_logic_sha256
    pt_data_sha = _profile_sha(pt_profile, "data")
    rt_data_sha = _profile_sha(rt_profile, "data")
    pt_coverage = _profile_coverage(pt_profile)
    rt_coverage = _profile_coverage(rt_profile)
    data_derivation = _profile_data_derivation(pt_profile)
    data_requirements = _compare_profile_data_requirements(
        photontest_profile=pt_profile,
        realtest_profile=rt_profile,
        mismatches=mismatches,
    )
    data_derivation_comparison = _compare_profile_data_derivation(
        data_derivation=data_derivation,
        photontest_data_sha256=pt_data_sha,
        realtest_data_sha256=rt_data_sha,
        realtest_coverage=rt_coverage,
        mismatches=mismatches,
    )
    derived_from_rt_data = data_derivation_comparison["source_data_sha256_match"]
    data_identity_relation = _profile_data_identity_relation(
        photontest_data_sha256=pt_data_sha,
        realtest_data_sha256=rt_data_sha,
        data_derivation_comparison=data_derivation_comparison,
    )
    symbol_overlap = _symbol_overlap(
        set(pt_coverage.get("symbols") or []),
        set(rt_coverage.get("symbols") or []),
    )
    coverage_comparison = _profile_coverage_comparison(
        photontest_coverage=pt_coverage,
        realtest_coverage=rt_coverage,
        data_derivation=data_derivation,
        symbol_overlap_status=symbol_overlap["status"],
    )
    summary.update(
        {
            "status": "available",
            "source_sha256_match": _equal_known(pt_source_sha, rt_source_sha),
            "source_logic_sha256_match": _equal_known(pt_source_logic_sha, rt_source_logic_sha),
            "data_sha256_match": _equal_known(pt_data_sha, rt_data_sha),
            "photontest": {
                "source_sha256": pt_source_sha,
                "source_logic_sha256": pt_source_logic_sha,
                "data_sha256": pt_data_sha,
                "coverage": _coverage_summary(pt_coverage),
            },
            "realtest": {
                "source_sha256": rt_source_sha,
                "source_logic_sha256": rt_source_logic_sha,
                "source_logic_sha256_source": (
                    "profile_manifest"
                    if rt_profile_source_logic_sha
                    else "source_path"
                    if realtest_source_logic_sha256
                    else None
                ),
                "data_sha256": rt_data_sha,
                "coverage": _coverage_summary(rt_coverage),
            },
            "coverage_match": coverage_comparison["match"],
            "warmup_alignment": coverage_comparison["warmup_alignment"],
            "data_identity_relation": data_identity_relation,
            "data_derivation": data_derivation or None,
            "data_derivation_comparison": data_derivation_comparison,
            "data_requirements": data_requirements,
            "photontest_data_derives_from_realtest_data": derived_from_rt_data,
            "symbol_overlap": symbol_overlap,
        }
    )

    source_logic_matches = (
        pt_source_logic_sha
        and rt_source_logic_sha
        and pt_source_logic_sha == rt_source_logic_sha
    )
    if pt_source_sha and rt_source_sha and pt_source_sha != rt_source_sha and not source_logic_matches:
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field="profile_lineage.source_sha256",
            realtest_value=rt_source_sha,
            photontest_value=pt_source_sha,
            evidence="rt_profile_manifest.json",
            hypothesis="The compared runs do not point at the same imported RTS source identity.",
            next_action="probe",
        )
    if (
        pt_source_logic_sha
        and rt_source_logic_sha
        and pt_source_logic_sha != rt_source_logic_sha
    ):
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field="profile_lineage.source_logic_sha256",
            realtest_value=rt_source_logic_sha,
            photontest_value=pt_source_logic_sha,
            evidence="rt_profile_manifest.json",
            hypothesis="The compared runs do not compile from the same normalized RTS strategy logic.",
            next_action="probe",
        )
    if pt_data_sha and rt_data_sha and pt_data_sha != rt_data_sha:
        data_sha_bucket = (
            "artifact_workflow_only"
            if data_identity_relation == "validated_transform_output"
            else "data_profile_mismatch"
        )
        _add_mismatch(
            mismatches,
            bucket=data_sha_bucket,
            field="profile_lineage.data_sha256",
            realtest_value=rt_data_sha,
            photontest_value=pt_data_sha,
            evidence="rt_profile_manifest.json",
            hypothesis=(
                "PhotonTest profile data is the declared transform output of the RealTest data identity; raw hashes differ because the compared data artifacts use different representations."
                if data_identity_relation == "validated_transform_output"
                else "PhotonTest input is derived from the RealTest data profile but is not byte-identical to the RealTest RTD identity."
                if derived_from_rt_data
                else "The compared runs do not prove identical data-profile input identity."
            ),
            next_action="document" if data_sha_bucket == "artifact_workflow_only" else "probe",
        )
    for field in ("start_date", "end_date"):
        pt_value = pt_coverage.get(field)
        rt_value = rt_coverage.get(field)
        if pt_value and rt_value and pt_value != rt_value:
            effective_key = f"effective_{field}"
            if coverage_comparison["match"].get(effective_key) is True:
                continue
            _add_mismatch(
                mismatches,
                bucket="data_profile_mismatch",
                field=f"profile_lineage.coverage.{field}",
                realtest_value=rt_value,
                photontest_value=pt_value,
                evidence="rt_profile_manifest.json",
                hypothesis="The compared profile manifests cover different date windows.",
                next_action="probe",
            )
    if symbol_overlap["status"] == "mismatched":
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field="profile_lineage.coverage.symbols",
            realtest_value=symbol_overlap["realtest_only_count"],
            photontest_value=symbol_overlap["photontest_only_count"],
            evidence="rt_profile_manifest.json",
            hypothesis="The compared profile manifests cover different symbol universes.",
            next_action="probe",
        )
    return summary


def _partial_profile_lineage_from_photontest_profile(
    *,
    summary: dict[str, Any],
    photontest_profile: Mapping[str, Any],
    realtest_source_logic_sha256: str | None,
    mismatches: list[dict[str, Any]],
) -> dict[str, Any]:
    pt_source_sha = _profile_sha(photontest_profile, "source")
    pt_source_logic_sha = _profile_source_logic_sha(photontest_profile)
    pt_data_sha = _profile_sha(photontest_profile, "data")
    pt_coverage = _profile_coverage(photontest_profile)
    source_logic_match = _equal_known(pt_source_logic_sha, realtest_source_logic_sha256)
    data_derivation = _profile_data_derivation(photontest_profile)
    data_requirements = _partial_profile_data_requirements(photontest_profile)
    summary.update(
        {
            "status": "partial",
            "reason": (
                "RealTest profile manifest is unavailable; source logic was derived from the supplied RTS source path."
                if realtest_source_logic_sha256
                else "RealTest profile manifest is unavailable and no unambiguous RTS source path was supplied."
            ),
            "source_sha256_match": None,
            "source_logic_sha256_match": source_logic_match,
            "data_sha256_match": None,
            "photontest": {
                "source_sha256": pt_source_sha,
                "source_logic_sha256": pt_source_logic_sha,
                "data_sha256": pt_data_sha,
                "coverage": _coverage_summary(pt_coverage),
            },
            "realtest": {
                "source_sha256": None,
                "source_logic_sha256": realtest_source_logic_sha256,
                "source_logic_sha256_source": "source_path" if realtest_source_logic_sha256 else None,
                "data_sha256": None,
                "coverage": _coverage_summary({}),
            },
            "coverage_match": {
                "start_date": None,
                "end_date": None,
                "symbols": "not_available",
            },
            "data_identity_relation": "unverified",
            "data_derivation": data_derivation or None,
            "data_derivation_comparison": {
                "status": "not_available",
                "reason": "RealTest profile manifest is unavailable.",
                "source_data_sha256_match": None,
                "output_data_sha256_match": None,
                "issue_statuses": [],
                "filter_coverage_match": {
                    "start_date": None,
                    "end_date": None,
                    "symbol_count": None,
                },
            },
            "data_requirements": data_requirements,
            "photontest_data_derives_from_realtest_data": None,
            "symbol_overlap": {
                "status": "not_available",
                "matched_count": None,
                "realtest_only_count": None,
                "photontest_only_count": None,
                "realtest_only_sample": [],
                "photontest_only_sample": [],
            },
        }
    )
    _add_mismatch(
        mismatches,
        bucket="realtest_export_missing",
        field="profile_lineage.realtest_manifest",
        realtest_value=None,
        photontest_value="rt_profile_manifest.json",
        evidence="realtest:rt_profile_manifest.json",
        hypothesis=(
            "The RealTest-side profile manifest is required to verify data identity, "
            "symbol/date coverage, and data-derivation lineage before attributing "
            "remaining mismatches to runtime behavior."
        ),
        next_action="supply",
    )
    if (
        pt_source_logic_sha
        and realtest_source_logic_sha256
        and pt_source_logic_sha != realtest_source_logic_sha256
    ):
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field="profile_lineage.source_logic_sha256",
            realtest_value=realtest_source_logic_sha256,
            photontest_value=pt_source_logic_sha,
            evidence="source_path",
            hypothesis="The supplied RealTest source path does not compile to the same normalized RTS strategy logic as the PhotonTest artifact.",
            next_action="probe",
        )
    return summary


def _partial_profile_data_requirements(profile: Mapping[str, Any]) -> dict[str, Any]:
    requirements = _profile_data_requirements(profile)
    return {
        "status": "partial" if requirements else "not_available",
        "photontest": _data_requirements_summary(requirements),
        "realtest": {"status": "not_available"},
        "comparison": None,
        "reason": "RealTest profile manifest is unavailable.",
    }


def _profile_data_identity_relation(
    *,
    photontest_data_sha256: str | None,
    realtest_data_sha256: str | None,
    data_derivation_comparison: Mapping[str, Any],
) -> str:
    if _equal_known(photontest_data_sha256, realtest_data_sha256) is True:
        return "byte_identical"
    execution_scope = data_derivation_comparison.get("execution_coverage_match")
    execution_scope_matches = (
        isinstance(execution_scope, Mapping)
        and execution_scope.get("start_date") is True
        and execution_scope.get("end_date") is True
        and execution_scope.get("symbol_count") is True
    )
    if (
        data_derivation_comparison.get("source_data_sha256_match") is True
        and data_derivation_comparison.get("output_data_sha256_match") is True
        and execution_scope_matches
    ):
        return "validated_transform_output"
    return "unverified"


def _compare_profile_data_derivation(
    *,
    data_derivation: Mapping[str, Any],
    photontest_data_sha256: str | None,
    realtest_data_sha256: str | None,
    realtest_coverage: Mapping[str, Any],
    mismatches: list[dict[str, Any]],
) -> dict[str, Any]:
    source_data_sha = data_derivation.get("source_data_sha256")
    upstream_realtest_data_sha = data_derivation.get("upstream_realtest_data_sha256")
    realtest_source_data_sha = upstream_realtest_data_sha or source_data_sha
    source_data_field = (
        "profile_lineage.data_derivation.upstream_realtest_data_sha256"
        if upstream_realtest_data_sha
        else "profile_lineage.data_derivation.source_data_sha256"
    )
    output_data_sha = data_derivation.get("output_data_sha256")
    source_data_match = _equal_known(realtest_source_data_sha, realtest_data_sha256)
    output_data_match = _equal_known(output_data_sha, photontest_data_sha256)
    filter_start_match = _equal_known(
        data_derivation.get("filter_start_date"),
        realtest_coverage.get("start_date"),
    )
    filter_end_match = _equal_known(
        data_derivation.get("filter_end_date"),
        realtest_coverage.get("end_date"),
    )
    filter_symbol_count_match = _equal_known(
        data_derivation.get("filter_symbol_count"),
        len(realtest_coverage.get("symbols") or []),
    )
    execution_start_match = _date_matches_any(
        realtest_coverage.get("start_date"),
        [
            data_derivation.get("match_start_date"),
            data_derivation.get("filter_start_date"),
            data_derivation.get("data_start_date"),
        ],
    )
    execution_end_match = _date_matches_any(
        realtest_coverage.get("end_date"),
        [
            data_derivation.get("match_end_date"),
            data_derivation.get("filter_end_date"),
            data_derivation.get("data_end_date"),
        ],
    )
    execution_symbol_count_match = filter_symbol_count_match
    summary: dict[str, Any] = {
        "status": "not_available",
        "source_data_sha256_match": source_data_match,
        "source_data_identity_basis": (
            "upstream_realtest_data_identity"
            if upstream_realtest_data_sha
            else "source_data_identity"
            if source_data_sha
            else None
        ),
        "compared_source_data_sha256": realtest_source_data_sha,
        "output_data_sha256_match": output_data_match,
        "issue_statuses": [],
        "filter_coverage_match": {
            "start_date": filter_start_match,
            "end_date": filter_end_match,
            "symbol_count": filter_symbol_count_match,
        },
        "execution_coverage_match": {
            "start_date": execution_start_match,
            "end_date": execution_end_match,
            "symbol_count": execution_symbol_count_match,
        },
    }
    if not data_derivation:
        summary["reason"] = "photontest profile manifest does not expose data_derivation"
        return summary
    issue_statuses: list[str] = []
    if source_data_match is True:
        summary["status"] = "derived_from_realtest_data"
        summary["reason"] = (
            "PhotonTest data derivation identifies the RealTest data identity as its source; "
            "output bytes may still differ after export/filter/normalization transforms."
        )
    elif source_data_match is False:
        issue_statuses.append("source_data_mismatch")
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field=source_data_field,
            realtest_value=realtest_data_sha256,
            photontest_value=realtest_source_data_sha,
            evidence="rt_profile_manifest.json",
            hypothesis="The PhotonTest profile fixture is derived from a different data identity than the RealTest profile.",
            next_action="probe",
        )
    else:
        summary["status"] = "unverifiable"
        summary["reason"] = "data_derivation or RealTest profile is missing a source data identity hash."
    if output_data_match is False:
        issue_statuses.append("output_data_mismatch")
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field="profile_lineage.data_derivation.output_data_sha256",
            realtest_value=photontest_data_sha256,
            photontest_value=output_data_sha,
            evidence="rt_profile_manifest.json",
            hypothesis="The PhotonTest profile data identity does not match the declared data-derivation output identity.",
            next_action="fix",
        )
    if False in {execution_start_match, execution_end_match, execution_symbol_count_match}:
        issue_statuses.append("execution_scope_mismatch")
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field="profile_lineage.data_derivation.execution_scope",
            realtest_value={
                "start_date": realtest_coverage.get("start_date"),
                "end_date": realtest_coverage.get("end_date"),
                "symbol_count": len(realtest_coverage.get("symbols") or []),
            },
            photontest_value={
                "start_date_candidates": [
                    value
                    for value in [
                        data_derivation.get("match_start_date"),
                        data_derivation.get("filter_start_date"),
                        data_derivation.get("data_start_date"),
                    ]
                    if value
                ],
                "end_date_candidates": [
                    value
                    for value in [
                        data_derivation.get("match_end_date"),
                        data_derivation.get("filter_end_date"),
                        data_derivation.get("data_end_date"),
                    ]
                    if value
                ],
                "symbol_count": data_derivation.get("filter_symbol_count"),
            },
            evidence="rt_profile_manifest.json",
            hypothesis="The PhotonTest data derivation execution scope does not match the RealTest profile scope.",
            next_action="probe",
        )
    if issue_statuses:
        priority = ("source_data_mismatch", "output_data_mismatch", "execution_scope_mismatch")
        summary["status"] = next(status for status in priority if status in issue_statuses)
        summary["issue_statuses"] = issue_statuses
        reasons = {
            "source_data_mismatch": "PhotonTest data derivation points at a different source data identity than RealTest.",
            "output_data_mismatch": "PhotonTest profile data identity does not match the declared derivation output identity.",
            "execution_scope_mismatch": "PhotonTest data derivation execution scope does not match the RealTest profile scope.",
        }
        summary["reason"] = " ".join(reasons[status] for status in issue_statuses)
    return summary


def _compare_profile_data_requirements(
    *,
    photontest_profile: Mapping[str, Any],
    realtest_profile: Mapping[str, Any],
    mismatches: list[dict[str, Any]],
) -> dict[str, Any]:
    pt_requirements = _profile_data_requirements(photontest_profile)
    rt_requirements = _profile_data_requirements(realtest_profile)
    summary = {
        "status": "not_available",
        "photontest": _data_requirements_summary(pt_requirements),
        "realtest": _data_requirements_summary(rt_requirements),
        "comparison": None,
    }
    if not pt_requirements and not rt_requirements:
        summary["reason"] = "neither profile manifest exposes data_requirements"
        return summary
    if not pt_requirements or not rt_requirements:
        summary["status"] = "partial"
        summary["reason"] = "one profile manifest does not expose data_requirements"
        return summary

    pt_columns = _required_column_statuses(pt_requirements)
    rt_columns = _required_column_statuses(rt_requirements)
    pt_names = set(pt_columns)
    rt_names = set(rt_columns)
    photontest_only = sorted(pt_names - rt_names)
    realtest_only = sorted(rt_names - pt_names)
    status_differences = [
        {
            "name": name,
            "realtest_status": rt_columns[name],
            "photontest_status": pt_columns[name],
        }
        for name in sorted(pt_names & rt_names)
        if pt_columns[name] != rt_columns[name]
    ]
    comparison = {
        "status": "matched" if not photontest_only and not realtest_only and not status_differences else "mismatched",
        "matched_count": len(pt_names & rt_names),
        "photontest_only_count": len(photontest_only),
        "realtest_only_count": len(realtest_only),
        "photontest_only_sample": _sample_values(photontest_only),
        "realtest_only_sample": _sample_values(realtest_only),
        "status_difference_count": len(status_differences),
        "status_differences_sample": status_differences[:25],
    }
    summary["status"] = comparison["status"]
    summary["comparison"] = comparison

    if photontest_only or realtest_only:
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field="profile_lineage.data_requirements.required_columns",
            realtest_value=_sample_values(realtest_only),
            photontest_value=_sample_values(photontest_only),
            evidence="rt_profile_manifest.json",
            hypothesis="The compared profile manifests require different non-OHLCV input columns.",
            next_action="probe",
        )
    if status_differences:
        _add_mismatch(
            mismatches,
            bucket="data_profile_mismatch",
            field="profile_lineage.data_requirements.column_status",
            realtest_value=[
                {"name": item["name"], "status": item["realtest_status"]}
                for item in status_differences[:25]
            ],
            photontest_value=[
                {"name": item["name"], "status": item["photontest_status"]}
                for item in status_differences[:25]
            ],
            evidence="rt_profile_manifest.json",
            hypothesis="A required profile input is present on one side but missing on the other.",
            next_action="probe",
        )
    return summary


def _profile_data_requirements(profile: Mapping[str, Any]) -> Mapping[str, Any] | None:
    lineage = profile.get("lineage")
    if not isinstance(lineage, Mapping):
        return None
    requirements = lineage.get("data_requirements")
    return requirements if isinstance(requirements, Mapping) else None


def _data_requirements_summary(requirements: Mapping[str, Any] | None) -> dict[str, Any]:
    if not requirements:
        return {"status": "not_available"}
    required = _required_column_statuses(requirements)
    missing_columns = sorted(str(item) for item in requirements.get("missing_columns") or [])
    present_columns = sorted(str(item) for item in requirements.get("present_columns") or [])
    return {
        "status": str(requirements.get("status") or "unknown"),
        "required_column_count": len(required),
        "present_column_count": len(present_columns),
        "missing_column_count": len(missing_columns),
        "required_columns_sample": _sample_values(sorted(required)),
        "present_columns_sample": _sample_values(present_columns),
        "missing_columns_sample": _sample_values(missing_columns),
    }


def _required_column_statuses(requirements: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in requirements.get("required_columns") or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or item.get("matched_data_column") or "").strip()
        if not name:
            continue
        out[name] = str(item.get("status") or "unknown")
    for name in requirements.get("present_columns") or []:
        out.setdefault(str(name), "present")
    for name in requirements.get("missing_columns") or []:
        out.setdefault(str(name), "missing")
    return out


def _profile_sha(profile: Mapping[str, Any], section: str) -> str | None:
    value = profile.get(section)
    if isinstance(value, Mapping):
        raw = value.get("sha256")
        if raw:
            return str(raw)
    lineage = profile.get("lineage")
    if isinstance(lineage, Mapping):
        key = f"effective_{section}_sha256"
        raw = lineage.get(key)
        if raw:
            return str(raw)
    return None


def _profile_source_logic_sha(profile: Mapping[str, Any]) -> str | None:
    raw = profile.get("source_logic_sha256")
    if raw:
        return str(raw)
    lineage = profile.get("lineage")
    if isinstance(lineage, Mapping):
        raw = lineage.get("effective_source_logic_sha256")
        if raw:
            return str(raw)
    return None


def _profile_coverage(profile: Mapping[str, Any]) -> dict[str, Any]:
    lineage = profile.get("lineage")
    if isinstance(lineage, Mapping):
        coverage = lineage.get("data_coverage")
        if isinstance(coverage, Mapping):
            return _normalize_coverage(coverage)
    data = profile.get("data")
    if isinstance(data, Mapping):
        return _normalize_coverage(data)
    return {}


def _profile_data_derivation(profile: Mapping[str, Any]) -> dict[str, Any]:
    lineage = profile.get("lineage")
    if not isinstance(lineage, Mapping):
        return {}
    derivation = lineage.get("data_derivation")
    if not isinstance(derivation, Mapping):
        return {}
    source_identity = derivation.get("source_data_identity")
    source_data_sha = None
    if isinstance(source_identity, Mapping):
        raw_sha = source_identity.get("sha256")
        source_data_sha = str(raw_sha) if raw_sha else None
    upstream_realtest_identity = derivation.get("upstream_realtest_data_identity")
    upstream_realtest_data_sha = None
    if isinstance(upstream_realtest_identity, Mapping):
        raw_sha = upstream_realtest_identity.get("sha256")
        upstream_realtest_data_sha = str(raw_sha) if raw_sha else None
    transform = derivation.get("transform")
    output_data_sha = None
    output_data_size = None
    source_csv_sha = None
    transform_name = None
    if isinstance(transform, Mapping):
        transform_name = transform.get("name")
        output_identity = transform.get("output_csv_identity")
        if not isinstance(output_identity, Mapping):
            output_identity = transform.get("data_overlay_identity")
        if isinstance(output_identity, Mapping):
            raw_output_sha = output_identity.get("sha256")
            output_data_sha = str(raw_output_sha) if raw_output_sha else None
            output_data_size = output_identity.get("size_bytes")
        source_csv_identity = transform.get("source_csv_identity")
        if isinstance(source_csv_identity, Mapping):
            raw_source_csv_sha = source_csv_identity.get("sha256")
            source_csv_sha = str(raw_source_csv_sha) if raw_source_csv_sha else None
    row_counts = derivation.get("row_counts")
    return {
        "derived_from": derivation.get("derived_from"),
        "realtest_profile_id": derivation.get("realtest_profile_id"),
        "source_data_sha256": source_data_sha,
        "upstream_realtest_data_sha256": upstream_realtest_data_sha,
        "source_csv_sha256": source_csv_sha,
        "output_data_sha256": output_data_sha,
        "output_data_size_bytes": output_data_size,
        "transform_name": transform_name,
        "filter_start_date": _normalize_single_date(derivation.get("filter_start_date")),
        "filter_end_date": _normalize_single_date(derivation.get("filter_end_date")),
        "data_start_date": _normalize_single_date(derivation.get("data_start_date")),
        "data_end_date": _normalize_single_date(derivation.get("data_end_date")),
        "match_start_date": _normalize_single_date(derivation.get("match_start_date")),
        "match_end_date": _normalize_single_date(derivation.get("match_end_date")),
        "warmup_start_date": _normalize_single_date(derivation.get("warmup_start_date")),
        "warmup_end_date": _normalize_single_date(derivation.get("warmup_end_date")),
        "filter_symbol_count": derivation.get("filter_symbol_count"),
        "dropped_duplicate_date_symbol_rows": derivation.get("dropped_duplicate_date_symbol_rows"),
        "row_counts": dict(row_counts) if isinstance(row_counts, Mapping) else None,
    }


def _normalize_coverage(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "start_date": _normalize_single_date(raw.get("start_date")),
        "end_date": _normalize_single_date(raw.get("end_date")),
        "symbols": sorted(str(symbol) for symbol in (raw.get("symbols") or [])),
    }


def _normalize_single_date(value: Any) -> str | None:
    if value in (None, ""):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(pd.Series([value]), errors="coerce")
    if parsed.notna().iloc[0]:
        return parsed.dt.strftime("%Y-%m-%d").iloc[0]
    return str(value)


def _coverage_summary(coverage: Mapping[str, Any]) -> dict[str, Any]:
    symbols = list(coverage.get("symbols") or [])
    return {
        "start_date": coverage.get("start_date"),
        "end_date": coverage.get("end_date"),
        "symbol_count": len(symbols),
        "symbols_sample": _sample_values(symbols),
    }


def _profile_coverage_comparison(
    *,
    photontest_coverage: Mapping[str, Any],
    realtest_coverage: Mapping[str, Any],
    data_derivation: Mapping[str, Any],
    symbol_overlap_status: str,
) -> dict[str, Any]:
    raw_start_match = _equal_known(
        photontest_coverage.get("start_date"),
        realtest_coverage.get("start_date"),
    )
    raw_end_match = _equal_known(
        photontest_coverage.get("end_date"),
        realtest_coverage.get("end_date"),
    )
    warmup_alignment = _pre_match_warmup_alignment(
        photontest_coverage=photontest_coverage,
        realtest_coverage=realtest_coverage,
        data_derivation=data_derivation,
    )
    effective_start_match = raw_start_match
    if raw_start_match is False and warmup_alignment["status"] == "pre_match_warmup_aligned":
        effective_start_match = True
    effective_end_match = raw_end_match
    if raw_end_match is False and _date_matches_any(
        realtest_coverage.get("end_date"),
        [
            data_derivation.get("match_end_date"),
            data_derivation.get("filter_end_date"),
            data_derivation.get("data_end_date"),
        ],
    ):
        effective_end_match = True
    return {
        "match": {
            "start_date": raw_start_match,
            "end_date": raw_end_match,
            "effective_start_date": effective_start_match,
            "effective_end_date": effective_end_match,
            "symbols": symbol_overlap_status,
        },
        "warmup_alignment": warmup_alignment,
    }


def _pre_match_warmup_alignment(
    *,
    photontest_coverage: Mapping[str, Any],
    realtest_coverage: Mapping[str, Any],
    data_derivation: Mapping[str, Any],
) -> dict[str, Any]:
    pt_start = photontest_coverage.get("start_date")
    rt_start = realtest_coverage.get("start_date")
    match_start = data_derivation.get("match_start_date")
    data_start = data_derivation.get("data_start_date") or data_derivation.get("filter_start_date")
    warmup_start = data_derivation.get("warmup_start_date")
    warmup_end = data_derivation.get("warmup_end_date")
    base = {
        "photontest_data_start_date": pt_start,
        "realtest_output_start_date": rt_start,
        "declared_data_start_date": data_start,
        "declared_match_start_date": match_start,
        "declared_warmup_start_date": warmup_start,
        "declared_warmup_end_date": warmup_end,
    }
    if _equal_known(pt_start, rt_start) is True:
        return {**base, "status": "not_needed"}
    if not (pt_start and rt_start and match_start):
        return {**base, "status": "not_available"}
    if (
        match_start == rt_start
        and _date_on_or_before(pt_start, rt_start)
        and (data_start is None or _date_on_or_before(data_start, rt_start))
        and (warmup_end is None or _date_before(warmup_end, match_start))
    ):
        return {**base, "status": "pre_match_warmup_aligned"}
    return {**base, "status": "mismatched"}


def _date_matches_any(value: Any, candidates: Sequence[Any]) -> bool | None:
    if value in (None, ""):
        return None
    normalized = _normalize_single_date(value)
    known_candidates = [
        _normalize_single_date(candidate)
        for candidate in candidates
        if candidate not in (None, "")
    ]
    if not known_candidates:
        return None
    return normalized in set(known_candidates)


def _date_on_or_before(left: Any, right: Any) -> bool:
    left_date = _normalize_single_date(left)
    right_date = _normalize_single_date(right)
    if not left_date or not right_date:
        return False
    return left_date <= right_date


def _date_before(left: Any, right: Any) -> bool:
    left_date = _normalize_single_date(left)
    right_date = _normalize_single_date(right)
    if not left_date or not right_date:
        return False
    return left_date < right_date


def _symbol_overlap(photontest_symbols: set[str], realtest_symbols: set[str]) -> dict[str, Any]:
    photontest_only = sorted(photontest_symbols - realtest_symbols)
    realtest_only = sorted(realtest_symbols - photontest_symbols)
    return {
        "status": "matched" if not photontest_only and not realtest_only else "mismatched",
        "matched_count": len(photontest_symbols & realtest_symbols),
        "photontest_only_count": len(photontest_only),
        "realtest_only_count": len(realtest_only),
        "photontest_only_sample": _sample_values(photontest_only),
        "realtest_only_sample": _sample_values(realtest_only),
    }


def _equal_known(left: Any, right: Any) -> bool | None:
    if left in (None, "") or right in (None, ""):
        return None
    return left == right


def _compare_csv_artifact(
    artifact_name: str,
    *,
    realtest_path: Path | None,
    photontest_path: Path | None,
    mismatches: list[dict[str, Any]],
    expected_strategy_names: Sequence[str],
    data_profile_context: bool,
    runtime_attribution_ready: bool,
) -> dict[str, Any]:
    rt_frame = _read_csv_artifact(realtest_path)
    pt_frame = _read_csv_artifact(photontest_path)
    summary = {
        "realtest": _frame_summary(rt_frame),
        "photontest": _frame_summary(pt_frame),
    }

    if realtest_path is None or not realtest_path.exists():
        _add_mismatch(
            mismatches,
            bucket="realtest_export_missing",
            field=f"{artifact_name}.export",
            realtest_value=None,
            photontest_value=_evidence_path(photontest_path),
            evidence=f"realtest:{STANDARD_ARTIFACTS[artifact_name]}",
            hypothesis="The RealTest export needed for this comparison is not available.",
            next_action="probe",
        )
        return summary
    if photontest_path is None or not photontest_path.exists():
        _add_mismatch(
            mismatches,
            bucket="photontest_execution_not_run",
            field=f"{artifact_name}.artifact",
            realtest_value=_evidence_path(realtest_path),
            photontest_value=None,
            evidence=f"photontest:{STANDARD_ARTIFACTS[artifact_name]}",
            hypothesis="PhotonTest did not emit the artifact required for this comparison.",
            next_action="fix",
        )
        return summary
    if rt_frame is None or pt_frame is None:
        _add_mismatch(
            mismatches,
            bucket="manual_review_required",
            field=f"{artifact_name}.read_csv",
            realtest_value=_evidence_path(realtest_path),
            photontest_value=_evidence_path(photontest_path),
            evidence=artifact_name,
            hypothesis="At least one CSV artifact could not be parsed by pandas.",
            next_action="probe",
        )
        return summary

    if rt_frame.empty and pt_frame.empty:
        _add_mismatch(
            mismatches,
            bucket="not_comparable_evidence",
            field=f"{artifact_name}.empty_evidence",
            realtest_value=len(rt_frame),
            photontest_value=len(pt_frame),
            evidence=artifact_name,
            hypothesis="Empty exports cannot establish semantic or numeric equivalence.",
            next_action="probe",
        )
        return summary
    if rt_frame.empty or pt_frame.empty:
        # One side traded and the other did not: that is a real disagreement, not missing
        # evidence — not_comparable is reserved for agree-but-empty (final review, finding 7).
        _add_mismatch(
            mismatches,
            bucket="formula_or_runtime_mismatch",
            field=f"{artifact_name}.one_sided_empty",
            realtest_value=len(rt_frame),
            photontest_value=len(pt_frame),
            evidence=artifact_name,
            hypothesis=(
                "One side produced trades and the other produced none; the runs disagree "
                "about whether the strategy trades at all."
            ),
            next_action="fix",
        )
        return summary

    rt_frame, rt_filter = _prepare_comparison_frame(artifact_name, rt_frame, source="realtest")
    pt_frame, pt_filter = _prepare_comparison_frame(artifact_name, pt_frame, source="photontest")
    aggregate_testlist_scope = False
    source_strategy_stats_scope = False
    if artifact_name == "stats":
        rt_frame, pt_frame, rt_scope_filter, pt_scope_filter = _prepare_stats_source_strategy_scope(
            rt_frame,
            pt_frame,
            expected_strategy_names=expected_strategy_names,
        )
        source_strategy_stats_scope = bool(rt_scope_filter or pt_scope_filter)
        rt_filter = _merge_filter_metadata(rt_filter, rt_scope_filter)
        pt_filter = _merge_filter_metadata(pt_filter, pt_scope_filter)
    if artifact_name == "testlist":
        rt_frame, pt_frame, rt_scope_filter, pt_scope_filter = _prepare_testlist_aggregate_scope(
            rt_frame,
            pt_frame,
        )
        aggregate_testlist_scope = bool(rt_scope_filter or pt_scope_filter)
        rt_filter = _merge_filter_metadata(rt_filter, rt_scope_filter)
        pt_filter = _merge_filter_metadata(pt_filter, pt_scope_filter)
    if rt_filter and summary["realtest"] is not None:
        summary["realtest"]["comparison_filter"] = rt_filter
    if pt_filter and summary["photontest"] is not None:
        summary["photontest"]["comparison_filter"] = pt_filter

    allocator_trace_path = (
        photontest_path.parent / "source-allocator-trace.csv"
        if artifact_name == "trades" and photontest_path is not None
        else None
    )
    overlap_summary = _row_overlap_summary(
        artifact_name,
        rt_frame,
        pt_frame,
        photontest_allocator_trace_path=allocator_trace_path,
    )
    if overlap_summary is not None:
        summary["row_overlap"] = overlap_summary
        if (
            overlap_summary.get("status") != "available"
            or overlap_summary.get("realtest_only_key_rows", 0)
            or overlap_summary.get("photontest_only_key_rows", 0)
            or overlap_summary.get("matched_key_rows", 0) == 0
        ):
            _add_mismatch(
                mismatches,
                bucket="formula_or_runtime_mismatch" if runtime_attribution_ready else "data_profile_mismatch",
                field=f"{artifact_name}.row_alignment",
                realtest_value={
                    "rows": overlap_summary.get("realtest_key_rows"),
                    "unmatched": overlap_summary.get("realtest_only_key_rows"),
                },
                photontest_value={
                    "rows": overlap_summary.get("photontest_key_rows"),
                    "unmatched": overlap_summary.get("photontest_only_key_rows"),
                },
                evidence=artifact_name,
                hypothesis="Trade evidence is not a complete non-empty semantic-key match.",
                next_action="probe",
            )

    profile_mismatch = False
    semantic_mismatch_bucket = (
        "formula_or_runtime_mismatch" if runtime_attribution_ready else "data_profile_mismatch"
    )
    if len(rt_frame) != len(pt_frame):
        profile_mismatch = True
        _add_mismatch(
            mismatches,
            bucket=semantic_mismatch_bucket,
            field=f"{artifact_name}.row_count",
            realtest_value=len(rt_frame),
            photontest_value=len(pt_frame),
            evidence=artifact_name,
            hypothesis=(
                "Source/data lineage is aligned; differing row populations are attributed to formula/runtime behavior until a narrower probe isolates the cause."
                if runtime_attribution_ready
                else "The compared exports cover different row populations or execution windows."
            ),
            next_action="probe",
        )

    _compare_set(
        mismatches,
        artifact_name,
        "columns",
        set(map(str, rt_frame.columns)),
        set(map(str, pt_frame.columns)),
        bucket="artifact_workflow_only",
        hypothesis="The two artifact producers expose different column schemas.",
    )
    for field, column_names in _semantic_columns().items():
        rt_values = _column_values(rt_frame, column_names, field=field)
        pt_values = _column_values(pt_frame, column_names, field=field)
        if rt_values is None and pt_values is None:
            continue
        if rt_values != pt_values:
            profile_mismatch = True
            _add_mismatch(
                mismatches,
                bucket=semantic_mismatch_bucket,
                field=f"{artifact_name}.{field}",
                realtest_value=_sample_values(rt_values),
                photontest_value=_sample_values(pt_values),
                evidence=artifact_name,
                hypothesis=(
                    "Source/data lineage is aligned; semantic keys differ, so this is runtime/formula evidence until isolated by a narrower probe."
                    if runtime_attribution_ready
                    else "Semantic keys differ before numeric totals can be treated as runtime evidence."
                ),
                next_action="probe",
            )
    for field, column_names in _numeric_summary_columns().items():
        rt_value = _numeric_summary_value(artifact_name, field, rt_frame, column_names)
        pt_value = _numeric_summary_value(artifact_name, field, pt_frame, column_names)
        if rt_value is None and pt_value is None:
            continue
        if rt_value is None or pt_value is None:
            _add_mismatch(
                mismatches,
                bucket="artifact_workflow_only",
                field=f"{artifact_name}.{field}_sum",
                realtest_value=rt_value,
                photontest_value=pt_value,
                evidence=artifact_name,
                hypothesis="Only one side exposes this numeric summary column.",
                next_action="document",
            )
        elif not _numeric_close(rt_value, pt_value):
            bucket = (
                semantic_mismatch_bucket
                if profile_mismatch
                else "data_profile_mismatch"
                if data_profile_context
                else "formula_or_runtime_mismatch"
                if runtime_attribution_ready and (aggregate_testlist_scope or source_strategy_stats_scope)
                else "data_profile_mismatch"
                if aggregate_testlist_scope or source_strategy_stats_scope
                else "formula_or_runtime_mismatch"
            )
            _add_mismatch(
                mismatches,
                bucket=bucket,
                field=f"{artifact_name}.{field}_sum",
                realtest_value=rt_value,
                photontest_value=pt_value,
                evidence=artifact_name,
                hypothesis=(
                    "Source/data lineage is aligned; numeric totals differ while row populations or semantic keys already differ."
                    if profile_mismatch and runtime_attribution_ready
                    else "Numeric totals differ while row populations or semantic keys already differ."
                    if profile_mismatch
                    else "A source/profile alignment mismatch is already present, so numeric totals cannot yet be attributed to runtime behavior."
                    if data_profile_context
                    else "Source/data lineage is aligned; aggregate-vs-portfolio testlist totals differ and require runtime/formula investigation."
                    if aggregate_testlist_scope and runtime_attribution_ready
                    else "Aggregate-vs-portfolio testlist totals differ; trade/profile alignment must be proven before runtime attribution."
                    if aggregate_testlist_scope
                    else "Source/data lineage is aligned; source-strategy scoped stats differ and require runtime/formula investigation."
                    if source_strategy_stats_scope and runtime_attribution_ready
                    else "Stats are compared on imported source-strategy scope; numeric totals still require trade/profile alignment before runtime attribution."
                    if source_strategy_stats_scope
                    else "Data/profile keys match sufficiently to compare this numeric total mechanically."
                ),
                next_action="probe",
            )
    return summary


def _read_csv_artifact(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _realtest_history_summary(
    path: Path | None,
    *,
    base_dir: Path,
    mismatches: list[dict[str, Any]],
) -> dict[str, Any]:
    if path is None:
        return {
            "status": "not_run",
            "reason": "RealTest skipped/history export was not supplied.",
            "artifact": None,
        }
    if not path.exists():
        _add_mismatch(
            mismatches,
            bucket="realtest_export_missing",
            field="realtest_history.file",
            realtest_value=_evidence_path(path),
            photontest_value=None,
            evidence="realtest_history",
            hypothesis="An explicit RealTest skipped/history export path was supplied but the file does not exist.",
            next_action="probe",
        )
        return {
            "status": "missing",
            "reason": "Explicit RealTest skipped/history export does not exist.",
            "artifact": _safe_identity(path, base_dir=base_dir),
        }
    artifact = _safe_identity(path, base_dir=base_dir)
    frame = _read_csv_artifact(path)
    if frame is None:
        _add_mismatch(
            mismatches,
            bucket="manual_review_required",
            field="realtest_history.read_csv",
            realtest_value=_evidence_path(path),
            photontest_value=None,
            evidence="realtest_history",
            hypothesis="The RealTest skipped/history export could not be parsed by pandas.",
            next_action="probe",
        )
        return {
            "status": "unreadable",
            "reason": "RealTest skipped/history export could not be parsed.",
            "artifact": artifact,
        }
    return _realtest_history_frame_summary(frame, artifact=artifact)


def _realtest_history_frame_summary(
    frame: pd.DataFrame,
    *,
    artifact: dict[str, Any] | None,
) -> dict[str, Any]:
    reason_column = _first_existing_column(
        frame,
        ("Reason", "reason", "SkipReason", "Skip Reason", "skip_reason", "Status", "status"),
    )
    side_column = _first_existing_column(frame, ("Side", "side", "Action", "action", "Type", "type", "Event", "event"))
    date_column = _first_existing_column(
        frame,
        ("DateIn", "EntryDate", "Entry Date", "SignalDate", "Signal Date", "Date", "date", "entry_date"),
    )
    strategy_column = _first_existing_column(frame, ("Strategy", "strategy", "System", "system"))
    symbol_column = _first_existing_column(frame, ("Symbol", "symbol", "Ticker", "ticker"))
    reason_norm = _normalized_history_reasons(frame[reason_column]) if reason_column else pd.Series("", index=frame.index)
    skip_mask = pd.Series(False, index=frame.index)
    if side_column:
        skip_mask |= frame[side_column].fillna("").astype(str).str.strip().str.lower().str.startswith("skip")
    elif reason_column:
        skip_mask |= reason_norm.ne("")
    skipped = frame[skip_mask].copy()
    skipped_reason_norm = reason_norm.loc[skipped.index] if not skipped.empty else pd.Series(dtype=str)
    reason_counts = {
        str(reason): int(count)
        for reason, count in skipped_reason_norm[skipped_reason_norm.ne("")].value_counts().sort_index().items()
    }
    blocker_reasons = {"max_same_symbol", "max_positions", "setup_skip"}
    blocker_counts = {
        reason: int(reason_counts.get(reason, 0))
        for reason in sorted(blocker_reasons)
    }
    date_keys = _history_date_keys(frame[date_column]) if date_column else pd.Series("", index=frame.index)
    skipped_dates = date_keys.loc[skipped.index] if not skipped.empty else pd.Series(dtype=str)
    chronology = _history_chronology_sample(
        dates=skipped_dates,
        reasons=skipped_reason_norm,
        blocker_reasons=blocker_reasons,
    )
    return {
        "status": "available",
        "artifact": artifact,
        "row_count": int(len(frame)),
        "skip_row_count": int(len(skipped)),
        "columns": {
            "reason": reason_column,
            "side": side_column,
            "date": date_column,
            "strategy": strategy_column,
            "symbol": symbol_column,
        },
        "reason_counts": reason_counts,
        "blocker_reason_counts": blocker_counts,
        "date_coverage": _history_date_coverage(skipped_dates),
        "strategy_sample": _history_value_sample(skipped[strategy_column]) if strategy_column and not skipped.empty else [],
        "symbol_sample": _history_value_sample(skipped[symbol_column]) if symbol_column and not skipped.empty else [],
        "blocker_chronology_sample": chronology,
    }


def _normalized_history_reasons(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str).map(_normalize_history_reason)


def _normalize_history_reason(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    collapsed = " ".join(text.replace("_", " ").replace("-", " ").split())
    squashed = collapsed.replace(" ", "")
    if "max same symbol" in collapsed or "max same sym" in collapsed or squashed in {"maxsamesym", "maxsamesymbol"}:
        return "max_same_symbol"
    if "max positions" in collapsed or "max position" in collapsed:
        return "max_positions"
    if "setup skip" in collapsed or "setupskip" in collapsed:
        return "setup_skip"
    if "limit not hit" in collapsed:
        return "limit_not_hit"
    if "stop not hit" in collapsed:
        return "stop_not_hit"
    return collapsed.replace(" ", "_")


def _history_date_keys(values: pd.Series) -> pd.Series:
    return values.fillna("").map(_normalize_single_date).fillna("")


def _history_date_coverage(values: pd.Series) -> dict[str, Any]:
    dates = sorted(str(value) for value in values.dropna().unique() if str(value))
    return {
        "start_date": dates[0] if dates else None,
        "end_date": dates[-1] if dates else None,
        "date_count": len(dates),
    }


def _history_value_sample(values: pd.Series, *, limit: int = 25) -> list[str]:
    unique = sorted(str(value) for value in values.dropna().astype(str).unique() if str(value))
    if len(unique) <= limit:
        return unique
    return unique[:limit] + [f"<{len(unique) - limit} more>"]


def _history_chronology_sample(
    *,
    dates: pd.Series,
    reasons: pd.Series,
    blocker_reasons: set[str],
) -> list[dict[str, Any]]:
    if dates.empty or reasons.empty:
        return []
    rows = pd.DataFrame({"date": dates.astype(str), "reason": reasons.astype(str)})
    rows = rows[rows["date"].ne("") & rows["reason"].isin(blocker_reasons)]
    if rows.empty:
        return []
    grouped = (
        rows.groupby(["date", "reason"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["date", "reason"])
        .head(50)
    )
    return [
        {
            "date": str(row["date"]),
            "reason": str(row["reason"]),
            "count": int(row["count"]),
        }
        for row in grouped.to_dict(orient="records")
    ]


def _photontest_skip_trace_summary(
    path: Path,
    *,
    base_dir: Path,
    realtest_history: Mapping[str, Any],
    mismatches: list[dict[str, Any]],
) -> dict[str, Any]:
    if not path.exists():
        return {
            "status": "not_run",
            "reason": "PhotonTest allocator trace artifact was not emitted.",
            "artifact": None,
        }
    artifact = _safe_identity(path, base_dir=base_dir)
    frame = _read_csv_artifact(path)
    if frame is None:
        _add_mismatch(
            mismatches,
            bucket="manual_review_required",
            field="photontest_skip_trace.read_csv",
            realtest_value=None,
            photontest_value=_evidence_path(path),
            evidence="photontest_skip_trace",
            hypothesis="The PhotonTest allocator trace artifact exists but could not be parsed.",
            next_action="probe",
        )
        return {
            "status": "unreadable",
            "reason": "PhotonTest allocator trace artifact could not be parsed.",
            "artifact": artifact,
        }

    event_column = _first_existing_column(frame, ("EventType", "event_type"))
    outcome_column = _first_existing_column(frame, ("Outcome", "outcome"))
    raw_column = _first_existing_column(frame, ("Raw", "raw"))
    date_column = _first_existing_column(frame, ("BarDate", "bar_date", "FillEvaluationDate", "fill_evaluation_date"))
    event_values = (
        frame[event_column].fillna("").astype(str).str.strip()
        if event_column
        else pd.Series("", index=frame.index)
    )
    allocation_mask = event_values.str.lower().eq("allocation")
    rejected_reason_counts: Counter[str] = Counter()
    decision_count = 0
    scheduled_decision_count = 0
    allocation_rows_with_decisions = 0
    if raw_column:
        for index in frame.index[allocation_mask]:
            summary = _trace_decision_summary(_trace_raw_mapping(frame.at[index, raw_column]))
            if not summary:
                continue
            allocation_rows_with_decisions += 1
            decision_count += int(summary.get("decision_count") or 0)
            scheduled_decision_count += int(summary.get("scheduled_decision_count") or 0)
            for reason, count in (summary.get("rejected_reason_counts") or {}).items():
                normalized = _normalize_history_reason(reason)
                if normalized:
                    rejected_reason_counts[normalized] += int(count)
    blocker_reasons = {"max_same_symbol", "max_positions", "setup_skip"}
    blocker_counts = {
        reason: int(rejected_reason_counts.get(reason, 0))
        for reason in sorted(blocker_reasons)
    }
    date_values = _history_date_keys(frame[date_column]) if date_column else pd.Series("", index=frame.index)
    run_metadata = _read_json_if_exists(path.parent / "run_metadata.json")
    engine_options = (
        run_metadata.get("engine_options")
        if isinstance(run_metadata, Mapping)
        else None
    )
    trace_window: dict[str, Any] | None = None
    if isinstance(engine_options, Mapping):
        configured_start = engine_options.get("allocator_trace_start_date")
        configured_end = engine_options.get("allocator_trace_end_date")
        if configured_start is not None or configured_end is not None:
            observed_coverage = _history_date_coverage(date_values)
            trace_window = {
                "start_date": str(configured_start) if configured_start is not None else None,
                "end_date": str(configured_end) if configured_end is not None else None,
                "observed_start_date": observed_coverage.get("start_date"),
                "observed_end_date": observed_coverage.get("end_date"),
                "observed_date_count": observed_coverage.get("date_count"),
            }
    payload: dict[str, Any] = {
        "status": "available",
        "artifact": artifact,
        "row_count": int(len(frame)),
        "allocation_row_count": int(allocation_mask.sum()),
        "allocation_rows_with_decisions": int(allocation_rows_with_decisions),
        "decision_count": int(decision_count),
        "scheduled_decision_count": int(scheduled_decision_count),
        "rejected_decision_count": int(max(0, decision_count - scheduled_decision_count)),
        "columns": {
            "event": event_column,
            "outcome": outcome_column,
            "raw": raw_column,
            "date": date_column,
        },
        "event_counts": _series_counter_dict(event_values),
        "outcome_counts": _series_counter_dict(frame[outcome_column]) if outcome_column else {},
        "rejected_reason_counts": {
            reason: int(rejected_reason_counts[reason])
            for reason in sorted(rejected_reason_counts)
        },
        "blocker_reason_counts": blocker_counts,
        "date_coverage": _history_date_coverage(date_values),
        "comparison_scope": "diagnostic_trace_only",
    }
    if trace_window is not None:
        payload["trace_window"] = trace_window
    rt_blockers = realtest_history.get("blocker_reason_counts")
    if isinstance(rt_blockers, Mapping):
        payload["realtest_history_comparison"] = {
            reason: {
                "realtest_skip_rows": int(rt_blockers.get(reason, 0) or 0),
                "photontest_rejected_decisions": int(blocker_counts.get(reason, 0)),
                "delta_photontest_minus_realtest": int(blocker_counts.get(reason, 0))
                - int(rt_blockers.get(reason, 0) or 0),
            }
            for reason in sorted(blocker_reasons)
        }
    return payload


def _prepare_comparison_frame(
    artifact_name: str,
    frame: pd.DataFrame,
    *,
    source: str,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    if artifact_name != "trades" or source != "realtest":
        return frame, None

    keep = pd.Series(True, index=frame.index)
    side_column = _first_existing_column(frame, ("Side", "side"))
    dateout_column = _first_existing_column(frame, ("DateOut", "ExitDate", "Exit Date", "exit_date"))
    metadata: dict[str, Any] = {
        "name": "realtest_closed_material_trades",
        "raw_rows": int(len(frame)),
        "side_column": side_column,
        "dateout_column": dateout_column,
    }

    if side_column is not None:
        side_values = frame[side_column].fillna("").astype(str).str.strip().str.lower()
        skip_side = side_values.str.startswith("skip")
        metadata["filtered_skip_side_rows"] = int(skip_side.sum())
        keep &= ~skip_side
    else:
        metadata["filtered_skip_side_rows"] = 0

    if dateout_column is not None:
        dateout_values = frame[dateout_column].fillna("").astype(str).str.strip().str.lower()
        missing_dateout = dateout_values.isin({"", "n/a", "na", "nan", "none"})
        filtered_missing = missing_dateout & keep
        metadata["filtered_missing_dateout_rows"] = int(filtered_missing.sum())
        keep &= ~missing_dateout
    else:
        metadata["filtered_missing_dateout_rows"] = 0

    comparable = frame.loc[keep].copy()
    metadata["comparable_rows"] = int(len(comparable))
    metadata["filtered_rows"] = int(len(frame) - len(comparable))
    return comparable, metadata


def _prepare_testlist_aggregate_scope(
    rt_frame: pd.DataFrame,
    pt_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any] | None, dict[str, Any] | None]:
    if len(rt_frame) != 1 or len(pt_frame) <= 1:
        return rt_frame, pt_frame, None, None

    pt_strategy_column = _first_existing_column(pt_frame, ("Strategy", "strategy", "Name", "System", "Test"))
    if pt_strategy_column is None:
        return rt_frame, pt_frame, None, None
    strategy_values = pt_frame[pt_strategy_column].fillna("").astype(str).str.strip()
    portfolio_mask = strategy_values.str.lower().eq("portfolio")
    if int(portfolio_mask.sum()) != 1:
        return rt_frame, pt_frame, None, None

    rt_out = rt_frame.copy()
    pt_out = pt_frame.loc[portfolio_mask].copy()
    rt_strategy_column = _first_existing_column(rt_out, ("Strategy", "strategy", "Name", "System", "Test"))
    if rt_strategy_column is not None:
        rt_out[rt_strategy_column] = "PORTFOLIO"
    pt_out[pt_strategy_column] = "PORTFOLIO"
    return (
        rt_out,
        pt_out,
        {
            "name": "testlist_portfolio_aggregate",
            "raw_rows": int(len(rt_frame)),
            "comparable_rows": int(len(rt_out)),
            "normalized_strategy_label": "PORTFOLIO",
        },
        {
            "name": "testlist_portfolio_aggregate",
            "raw_rows": int(len(pt_frame)),
            "comparable_rows": int(len(pt_out)),
            "filtered_rows": int(len(pt_frame) - len(pt_out)),
            "strategy_column": pt_strategy_column,
            "selected_strategy": "PORTFOLIO",
        },
    )


def _prepare_stats_source_strategy_scope(
    rt_frame: pd.DataFrame,
    pt_frame: pd.DataFrame,
    *,
    expected_strategy_names: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any] | None, dict[str, Any] | None]:
    expected = {str(name).strip() for name in expected_strategy_names if str(name).strip()}
    if not expected:
        return rt_frame, pt_frame, None, None

    rt_strategy_column = _first_existing_column(rt_frame, ("Strategy", "strategy", "Name", "System", "Test"))
    pt_strategy_column = _first_existing_column(pt_frame, ("Strategy", "strategy", "Name", "System", "Test"))
    if rt_strategy_column is None or pt_strategy_column is None:
        return rt_frame, pt_frame, None, None

    rt_values = set(rt_frame[rt_strategy_column].dropna().astype(str).str.strip())
    pt_values = set(pt_frame[pt_strategy_column].dropna().astype(str).str.strip())
    if not expected.issubset(rt_values) or not expected.issubset(pt_values):
        return rt_frame, pt_frame, None, None

    rt_mask = rt_frame[rt_strategy_column].astype(str).str.strip().isin(expected)
    pt_mask = pt_frame[pt_strategy_column].astype(str).str.strip().isin(expected)
    rt_out = rt_frame.loc[rt_mask].copy()
    pt_out = pt_frame.loc[pt_mask].copy()
    if len(rt_out) == len(rt_frame) and len(pt_out) == len(pt_frame):
        return rt_frame, pt_frame, None, None
    return (
        rt_out,
        pt_out,
        _stats_scope_filter_metadata(
            rt_frame,
            rt_out,
            strategy_column=rt_strategy_column,
            expected=expected,
        ),
        _stats_scope_filter_metadata(
            pt_frame,
            pt_out,
            strategy_column=pt_strategy_column,
            expected=expected,
        ),
    )


def _stats_scope_filter_metadata(
    raw: pd.DataFrame,
    comparable: pd.DataFrame,
    *,
    strategy_column: str,
    expected: set[str],
) -> dict[str, Any]:
    raw_strategies = set(raw[strategy_column].dropna().astype(str).str.strip())
    excluded = sorted(raw_strategies - expected)
    return {
        "name": "stats_source_strategy_scope",
        "raw_rows": int(len(raw)),
        "comparable_rows": int(len(comparable)),
        "filtered_rows": int(len(raw) - len(comparable)),
        "strategy_column": strategy_column,
        "expected_strategy_count": len(expected),
        "excluded_strategy_count": len(excluded),
        "excluded_strategies": _sample_values(excluded),
    }


def _merge_filter_metadata(
    existing: dict[str, Any] | None,
    update: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not existing:
        return update
    if not update:
        return existing
    merged = dict(existing)
    merged["next_filter"] = dict(update)
    return merged


def _frame_summary(frame: pd.DataFrame | None) -> dict[str, Any] | None:
    if frame is None:
        return None
    out: dict[str, Any] = {
        "rows": int(len(frame)),
        "columns": [str(c) for c in frame.columns],
    }
    for field, column_names in _semantic_columns().items():
        values = _column_values(frame, column_names, field=field)
        if values is not None:
            out[field] = _sample_values(values)
            out[f"{field}_count"] = len(values)
    return out


def _row_overlap_summary(
    artifact_name: str,
    rt_frame: pd.DataFrame,
    pt_frame: pd.DataFrame,
    *,
    photontest_allocator_trace_path: Path | None = None,
) -> dict[str, Any] | None:
    if artifact_name != "trades":
        return None

    key_spec = {
        "strategy": ("Strategy", "strategy", "Name", "System", "Test"),
        "symbol": ("Symbol", "symbol", "Ticker", "ticker"),
        "side": ("Side", "side"),
        "entry_date": ("DateIn", "EntryDate", "Entry Date", "entry_date", "Date", "date"),
        "exit_date": ("DateOut", "ExitDate", "Exit Date", "exit_date"),
    }
    rt_keys, rt_missing = _normalized_key_counter(rt_frame, key_spec)
    pt_keys, pt_missing = _normalized_key_counter(pt_frame, key_spec)
    missing = {
        "realtest": rt_missing,
        "photontest": pt_missing,
    }
    if rt_missing or pt_missing:
        return {
            "status": "not_available",
            "reason": "required key columns are missing",
            "key_fields": list(key_spec),
            "missing_columns": missing,
        }

    matched_rows = 0
    realtest_only_rows = 0
    photontest_only_rows = 0
    realtest_only_by_strategy: Counter[str] = Counter()
    photontest_only_by_strategy: Counter[str] = Counter()
    all_keys = sorted(set(rt_keys) | set(pt_keys))
    for key in all_keys:
        rt_count = rt_keys.get(key, 0)
        pt_count = pt_keys.get(key, 0)
        matched_rows += min(rt_count, pt_count)
        if rt_count > pt_count:
            delta = rt_count - pt_count
            realtest_only_rows += delta
            realtest_only_by_strategy[key[0]] += delta
        elif pt_count > rt_count:
            delta = pt_count - rt_count
            photontest_only_rows += delta
            photontest_only_by_strategy[key[0]] += delta

    top_photontest_only_strategy_entry_dates = _top_key_field_deltas(
        rt_keys,
        pt_keys,
        key_fields=list(key_spec),
        fields=("strategy", "entry_date"),
        side="right",
    )
    top_realtest_only_strategy_entry_dates = _top_key_field_deltas(
        rt_keys,
        pt_keys,
        key_fields=list(key_spec),
        fields=("strategy", "entry_date"),
        side="left",
    )
    out = {
        "status": "available",
        "key_fields": list(key_spec),
        "realtest_key_rows": int(sum(rt_keys.values())),
        "photontest_key_rows": int(sum(pt_keys.values())),
        "matched_key_rows": int(matched_rows),
        "realtest_only_key_rows": int(realtest_only_rows),
        "photontest_only_key_rows": int(photontest_only_rows),
        "realtest_unique_keys": int(len(rt_keys)),
        "photontest_unique_keys": int(len(pt_keys)),
        "matched_unique_keys": int(len(set(rt_keys) & set(pt_keys))),
        "realtest_duplicated_key_rows": _duplicated_key_rows(rt_keys),
        "photontest_duplicated_key_rows": _duplicated_key_rows(pt_keys),
        "top_realtest_only_strategies": _top_counter_items(realtest_only_by_strategy),
        "top_photontest_only_strategies": _top_counter_items(photontest_only_by_strategy),
        "top_realtest_only_entry_dates": _top_key_field_deltas(
            rt_keys,
            pt_keys,
            key_fields=list(key_spec),
            fields=("entry_date",),
            side="left",
        ),
        "top_photontest_only_entry_dates": _top_key_field_deltas(
            rt_keys,
            pt_keys,
            key_fields=list(key_spec),
            fields=("entry_date",),
            side="right",
        ),
        "top_realtest_only_strategy_entry_dates": top_realtest_only_strategy_entry_dates,
        "top_photontest_only_strategy_entry_dates": top_photontest_only_strategy_entry_dates,
        "largest_strategy_count_deltas": _largest_strategy_count_deltas(rt_frame, pt_frame),
        "sample_realtest_only_keys": _sample_key_differences(
            rt_keys,
            pt_keys,
            key_fields=list(key_spec),
            side="left",
        ),
        "sample_photontest_only_keys": _sample_key_differences(
            rt_keys,
            pt_keys,
            key_fields=list(key_spec),
            side="right",
        ),
    }
    trace_context = _allocator_trace_overlap_context(
        photontest_allocator_trace_path,
        top_photontest_only_strategy_entry_dates,
        cluster_side="photontest_only",
        cluster_rows_field="unmatched_photontest_rows",
    )
    if trace_context is not None:
        out["photontest_allocator_trace_context"] = trace_context
    realtest_only_trace_context = _allocator_trace_overlap_context(
        photontest_allocator_trace_path,
        top_realtest_only_strategy_entry_dates,
        cluster_side="realtest_only",
        cluster_rows_field="unmatched_realtest_rows",
    )
    if realtest_only_trace_context is not None:
        out["realtest_only_photontest_allocator_trace_context"] = realtest_only_trace_context
    return out


def _normalized_key_counter(
    frame: pd.DataFrame,
    key_spec: Mapping[str, Sequence[str]],
) -> tuple[Counter[tuple[str, ...]], list[str]]:
    columns: dict[str, str] = {}
    missing: list[str] = []
    for field, names in key_spec.items():
        column = _first_existing_column(frame, names)
        if column is None:
            missing.append(field)
        else:
            columns[field] = column
    if missing:
        return Counter(), missing

    normalized = pd.DataFrame(index=frame.index)
    for field, column in columns.items():
        values = frame[column].fillna("").astype(str).str.strip()
        if field.endswith("date"):
            values = _normalize_date_values(values)
        elif field == "side":
            values = values.str.lower().str.replace(r"\s+", "_", regex=True)
        normalized[field] = values

    counter: Counter[tuple[str, ...]] = Counter()
    for row in normalized[list(key_spec)].itertuples(index=False, name=None):
        counter[tuple(str(value) for value in row)] += 1
    return counter, []


def _duplicated_key_rows(counter: Counter[tuple[str, ...]]) -> int:
    return int(sum(count - 1 for count in counter.values() if count > 1))


def _top_counter_items(counter: Counter[str], *, limit: int = 10) -> list[dict[str, Any]]:
    return [
        {"value": key, "rows": int(count)}
        for key, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def _top_key_field_deltas(
    left: Counter[tuple[str, ...]],
    right: Counter[tuple[str, ...]],
    *,
    key_fields: Sequence[str],
    fields: Sequence[str],
    side: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    if side not in {"left", "right"}:
        raise ValueError(f"unsupported key-delta side: {side}")
    key_fields_list = list(key_fields)
    try:
        indexes = [key_fields_list.index(field) for field in fields]
    except ValueError:
        return []

    counts: Counter[tuple[str, ...]] = Counter()
    for key in sorted(set(left) | set(right)):
        left_count = left.get(key, 0)
        right_count = right.get(key, 0)
        delta = left_count - right_count if side == "left" else right_count - left_count
        if delta <= 0:
            continue
        group_key = tuple(key[index] for index in indexes)
        counts[group_key] += delta

    rows: list[dict[str, Any]] = []
    for group_key, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]:
        row = {field: value for field, value in zip(fields, group_key)}
        row["rows"] = int(count)
        rows.append(row)
    return rows


def _largest_strategy_count_deltas(
    rt_frame: pd.DataFrame,
    pt_frame: pd.DataFrame,
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    rt_column = _first_existing_column(rt_frame, ("Strategy", "strategy", "Name", "System", "Test"))
    pt_column = _first_existing_column(pt_frame, ("Strategy", "strategy", "Name", "System", "Test"))
    if rt_column is None or pt_column is None:
        return []
    rt_metrics = _strategy_trade_metrics(rt_frame, rt_column)
    pt_metrics = _strategy_trade_metrics(pt_frame, pt_column)
    rows = []
    for strategy in sorted(set(rt_metrics) | set(pt_metrics)):
        rt_item = rt_metrics.get(strategy, {})
        pt_item = pt_metrics.get(strategy, {})
        realtest_rows = int(rt_item.get("rows") or 0)
        photontest_rows = int(pt_item.get("rows") or 0)
        realtest_pnl = rt_item.get("pnl_sum")
        photontest_pnl = pt_item.get("pnl_sum")
        rows.append(
            {
                "strategy": strategy,
                "realtest_rows": realtest_rows,
                "photontest_rows": photontest_rows,
                "delta_photontest_minus_realtest": photontest_rows - realtest_rows,
                "realtest_pnl_sum": realtest_pnl,
                "photontest_pnl_sum": photontest_pnl,
                "pnl_delta_photontest_minus_realtest": (
                    round(float(photontest_pnl) - float(realtest_pnl), 6)
                    if realtest_pnl is not None and photontest_pnl is not None
                    else None
                ),
                "realtest_first_entry_date": rt_item.get("first_entry_date"),
                "photontest_first_entry_date": pt_item.get("first_entry_date"),
                "realtest_last_entry_date": rt_item.get("last_entry_date"),
                "photontest_last_entry_date": pt_item.get("last_entry_date"),
            }
        )
    rows.sort(key=lambda item: (-abs(item["delta_photontest_minus_realtest"]), item["strategy"]))
    return rows[:limit]


def _strategy_trade_metrics(frame: pd.DataFrame, strategy_column: str) -> dict[str, dict[str, Any]]:
    strategy_values = frame[strategy_column].fillna("").astype(str).str.strip()
    pnl_column = _first_existing_column(frame, _numeric_summary_columns()["pnl"])
    date_column = _first_existing_column(
        frame,
        ("DateIn", "EntryDate", "Entry Date", "entry_date", "Date", "date"),
    )
    working = pd.DataFrame({"_strategy": strategy_values}, index=frame.index)
    if pnl_column is not None:
        working["_pnl"] = pd.to_numeric(_normalize_numeric_values(frame[pnl_column]), errors="coerce")
    if date_column is not None:
        working["_entry_date"] = _normalize_date_values(frame[date_column].fillna("").astype(str))

    out: dict[str, dict[str, Any]] = {}
    for strategy, group in working.groupby("_strategy", dropna=False):
        item: dict[str, Any] = {"rows": int(len(group))}
        if "_pnl" in group:
            pnl = group["_pnl"].dropna()
            item["pnl_sum"] = round(float(pnl.sum()), 6) if not pnl.empty else None
        else:
            item["pnl_sum"] = None
        if "_entry_date" in group:
            dates = sorted(
                value
                for value in group["_entry_date"].dropna().astype(str)
                if value and value.lower() not in {"nan", "nat"}
            )
            item["first_entry_date"] = dates[0] if dates else None
            item["last_entry_date"] = dates[-1] if dates else None
        else:
            item["first_entry_date"] = None
            item["last_entry_date"] = None
        out[str(strategy)] = item
    return out


def _sample_key_differences(
    left: Counter[tuple[str, ...]],
    right: Counter[tuple[str, ...]],
    *,
    key_fields: Sequence[str],
    side: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in sorted(set(left) | set(right)):
        left_count = left.get(key, 0)
        right_count = right.get(key, 0)
        if side == "left" and left_count <= right_count:
            continue
        if side == "right" and right_count <= left_count:
            continue
        row = {field: value for field, value in zip(key_fields, key)}
        row["realtest_count"] = int(left_count)
        row["photontest_count"] = int(right_count)
        out.append(row)
        if len(out) >= limit:
            break
    return out


def _allocator_trace_overlap_context(
    trace_path: Path | None,
    clusters: Sequence[Mapping[str, Any]],
    *,
    cluster_side: str,
    cluster_rows_field: str,
    limit: int = 10,
) -> dict[str, Any] | None:
    if trace_path is None or not trace_path.exists() or not clusters:
        return None

    frame = _read_csv_artifact(trace_path)
    if frame is None:
        return {
            "status": "not_available",
            "reason": "photontest allocator trace could not be parsed",
            "path": _evidence_path(trace_path),
        }

    strategy_column = _first_existing_column(frame, ("Strategy", "strategy"))
    event_column = _first_existing_column(frame, ("EventType", "event_type"))
    outcome_column = _first_existing_column(frame, ("Outcome", "outcome"))
    symbol_column = _first_existing_column(frame, ("Symbol", "symbol"))
    raw_column = _first_existing_column(frame, ("Raw", "raw"))
    match_date_columns = [
        column
        for column in (
            _first_existing_column(frame, ("BarDate", "bar_date")),
            _first_existing_column(frame, ("FillEvaluationDate", "fill_evaluation_date")),
        )
        if column is not None
    ]
    if not match_date_columns:
        source_setup_column = _first_existing_column(frame, ("SourceSetupDate", "source_setup_date"))
        if source_setup_column is not None:
            match_date_columns = [source_setup_column]
    if strategy_column is None or event_column is None or not match_date_columns:
        return {
            "status": "not_available",
            "reason": "photontest allocator trace is missing strategy, event, or date columns",
            "path": _evidence_path(trace_path),
            "rows": int(len(frame)),
        }

    working = pd.DataFrame(index=frame.index)
    working["_strategy"] = frame[strategy_column].fillna("").astype(str).str.strip()
    working["_event_type"] = frame[event_column].fillna("").astype(str).str.strip()
    working["_outcome"] = (
        frame[outcome_column].fillna("").astype(str).str.strip()
        if outcome_column is not None
        else ""
    )
    if symbol_column is not None:
        working["_symbol"] = frame[symbol_column].fillna("").astype(str).str.strip()
    for column in match_date_columns:
        working[f"_date_{column}"] = _normalize_date_values(
            frame[column].fillna("").astype(str).str.strip()
        )

    contexts: list[dict[str, Any]] = []
    for cluster in clusters[:limit]:
        strategy = str(cluster.get("strategy") or "").strip()
        entry_date = _normalize_single_date(cluster.get("entry_date"))
        if not strategy or not entry_date:
            continue
        date_mask = pd.Series(False, index=working.index)
        for column in match_date_columns:
            date_mask = date_mask | working[f"_date_{column}"].eq(entry_date)
        mask = working["_strategy"].eq(strategy) & date_mask
        subset = working.loc[mask].copy()
        cluster_rows = int(cluster.get("rows") or 0)
        context: dict[str, Any] = {
            "strategy": strategy,
            "entry_date": entry_date,
            "cluster_side": cluster_side,
            "unmatched_rows": cluster_rows,
            cluster_rows_field: cluster_rows,
            "trace_rows": int(len(subset)),
        }
        if subset.empty:
            context["status"] = "not_available"
            context["reason"] = "no traced PhotonTest allocator rows matched this strategy/date cluster"
            contexts.append(context)
            continue

        phases_by_index = _trace_phases_by_index(frame, subset.index, raw_column)
        subset["_phase"] = [phases_by_index.get(index, "") for index in subset.index]
        fill_mask = subset["_event_type"].str.lower().eq("fill")
        filled_mask = fill_mask & subset["_outcome"].str.lower().eq("filled")
        reentry_mask = subset["_phase"].str.lower().eq("reentry")
        guard_mask = fill_mask & subset["_outcome"].str.lower().eq("reentry_guard_blocked")
        context.update(
            {
                "status": "available",
                "event_counts": _series_counter_dict(subset["_event_type"]),
                "outcome_counts": _series_counter_dict(subset["_outcome"]),
                "phase_counts": _series_counter_dict(subset["_phase"]),
                "fill_rows": int(fill_mask.sum()),
                "filled_rows": int(filled_mask.sum()),
                "filled_rows_by_phase": _series_counter_dict(subset.loc[filled_mask, "_phase"]),
                "reentry_filled_rows": int((filled_mask & reentry_mask).sum()),
                "reentry_guard_blocked_rows": int((guard_mask & reentry_mask).sum()),
                "filled_symbols_sample": _trace_symbol_sample(subset, filled_mask),
                "reentry_filled_symbols_sample": _trace_symbol_sample(
                    subset,
                    filled_mask & reentry_mask,
                ),
                "reentry_guard_blocked_symbols_sample": _trace_symbol_sample(
                    subset,
                    guard_mask & reentry_mask,
                ),
                "allocation_summaries": _trace_allocation_summaries(
                    frame,
                    subset.loc[subset["_event_type"].str.lower().eq("allocation")].index,
                    raw_column,
                ),
            }
        )
        contexts.append(context)

    return {
        "status": "available",
        "path": _evidence_path(trace_path),
        "rows": int(len(frame)),
        "cluster_contexts": contexts,
    }


def _trace_phases_by_index(
    frame: pd.DataFrame,
    indexes: pd.Index,
    raw_column: str | None,
) -> dict[Any, str]:
    phases: dict[Any, str] = {}
    for index in indexes:
        raw = _trace_raw_mapping(frame.at[index, raw_column]) if raw_column is not None else {}
        phase = raw.get("phase")
        phases[index] = str(phase).strip() if phase not in (None, "") else ""
    return phases


def _trace_allocation_summaries(
    frame: pd.DataFrame,
    indexes: pd.Index,
    raw_column: str | None,
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    if raw_column is None:
        return []
    rows: list[dict[str, Any]] = []
    fields = (
        "phase",
        "bar",
        "setup_date_key",
        "source_setup_date_key",
        "fill_evaluation_date_key",
        "candidate_count",
        "signal_count",
        "scheduled_count",
        "active_count",
        "pending_count",
        "evaluated_working_order_count",
        "selector_mode",
    )
    for index in list(indexes)[:limit]:
        raw = _trace_raw_mapping(frame.at[index, raw_column])
        row = {field: raw.get(field) for field in fields if raw.get(field) not in (None, "")}
        decision_summary = _trace_decision_summary(raw)
        if decision_summary:
            row["decision_summary"] = decision_summary
        if row:
            rows.append(row)
    return rows


def _trace_decision_summary(raw: Mapping[str, Any]) -> dict[str, Any]:
    decision_trace = raw.get("decision_trace")
    if not isinstance(decision_trace, list):
        return {}
    decisions = [item for item in decision_trace if isinstance(item, Mapping)]
    if not decisions:
        return {}

    scheduled_symbols = sorted(
        str(item.get("symbol"))
        for item in decisions
        if bool(item.get("scheduled")) and item.get("symbol") not in (None, "")
    )
    rejected_reasons: Counter[str] = Counter()
    max_positions_values: set[int] = set()
    for item in decisions:
        if not bool(item.get("scheduled")):
            reason = item.get("reason")
            if reason not in (None, ""):
                rejected_reasons[str(reason)] += 1
        max_positions = item.get("max_positions")
        try:
            if max_positions not in (None, ""):
                max_positions_values.add(int(max_positions))
        except (TypeError, ValueError):
            continue

    out: dict[str, Any] = {
        "decision_count": int(len(decisions)),
        "scheduled_decision_count": int(sum(1 for item in decisions if bool(item.get("scheduled")))),
        "scheduled_symbols_sample": _sample_values(scheduled_symbols),
    }
    if max_positions_values:
        out["max_positions_values"] = sorted(max_positions_values)
    if rejected_reasons:
        out["rejected_reason_counts"] = {
            key: int(rejected_reasons[key]) for key in sorted(rejected_reasons)
        }
    return out


def _trace_raw_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    try:
        if pd.isna(value):
            return {}
    except (TypeError, ValueError):
        pass
    if isinstance(value, Mapping):
        return dict(value)
    text = str(value).strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


def _series_counter_dict(values: pd.Series) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for value in values.fillna("").astype(str).str.strip():
        key = str(value)
        if key:
            counter[key] += 1
    return {key: int(counter[key]) for key in sorted(counter)}


def _trace_symbol_sample(subset: pd.DataFrame, mask: pd.Series) -> list[str] | None:
    if "_symbol" not in subset:
        return None
    values = sorted(
        value
        for value in subset.loc[mask, "_symbol"].fillna("").astype(str).str.strip().unique()
        if value
    )
    return _sample_values(values)


def _semantic_columns() -> dict[str, tuple[str, ...]]:
    return {
        "strategies": ("Strategy", "strategy", "Name", "System", "Test"),
        "symbols": ("Symbol", "symbol", "Ticker", "ticker"),
        "dates": ("Date", "date", "DateIn", "EntryDate", "Entry Date", "entry_date"),
    }


def _numeric_summary_columns() -> dict[str, tuple[str, ...]]:
    return {
        "pnl": ("pnl", "PnL", "Profit", "NetProfit", "Net Profit"),
        "final_equity": ("FinalEquity", "Final Equity", "Equity"),
        "trades": ("Trades", "TradeCount", "Trade Count"),
    }


def _column_values(frame: pd.DataFrame, names: Sequence[str], *, field: str | None = None) -> list[str] | None:
    column = _first_existing_column(frame, names)
    if column is None:
        return None
    values = frame[column].dropna().astype(str)
    if field == "dates":
        values = _normalize_date_values(values)
    return sorted(set(values))


def _numeric_sum(frame: pd.DataFrame, names: Sequence[str]) -> float | None:
    column = _first_existing_column(frame, names)
    if column is None:
        return None
    series = pd.to_numeric(_normalize_numeric_values(frame[column]), errors="coerce").dropna()
    if series.empty:
        return None
    return round(float(series.sum()), 6)


def _numeric_summary_value(
    artifact_name: str,
    field: str,
    frame: pd.DataFrame,
    names: Sequence[str],
) -> float | None:
    if artifact_name == "stats" and field == "final_equity":
        stats_value = _stats_final_equity_sum(frame, names)
        if stats_value is not None:
            return stats_value
    return _numeric_sum(frame, names)


def _stats_final_equity_sum(frame: pd.DataFrame, names: Sequence[str]) -> float | None:
    equity_column = _first_existing_column(frame, names)
    date_column = _first_existing_column(frame, ("Date", "date"))
    if equity_column is None or date_column is None:
        return None
    working = frame.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        working["_comparison_date"] = pd.to_datetime(working[date_column], errors="coerce")
    working = working.loc[working["_comparison_date"].notna()].copy()
    if working.empty:
        return None
    strategy_column = _first_existing_column(working, ("Strategy", "strategy", "Name", "System", "Test"))
    if strategy_column is not None:
        latest_idx = working.groupby(working[strategy_column].astype(str).str.strip())["_comparison_date"].idxmax()
        working = working.loc[latest_idx]
    else:
        latest_date = working["_comparison_date"].max()
        working = working.loc[working["_comparison_date"].eq(latest_date)]
    series = pd.to_numeric(_normalize_numeric_values(working[equity_column]), errors="coerce").dropna()
    if series.empty:
        return None
    return round(float(series.sum()), 6)


def _normalize_date_values(values: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(values, errors="coerce")
    out = values.copy()
    ok = parsed.notna()
    if ok.any():
        out.loc[ok] = parsed.loc[ok].dt.strftime("%Y-%m-%d")
    return out


def _normalize_numeric_values(values: pd.Series) -> pd.Series:
    normalized = (
        values.astype(str)
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("%", "", regex=False)
    )
    return normalized.str.replace(r"^\((.*)\)$", r"-\1", regex=True)


def _first_existing_column(frame: pd.DataFrame, names: Sequence[str]) -> str | None:
    lowered = {str(column).lower(): str(column) for column in frame.columns}
    for name in names:
        if name in frame.columns:
            return name
        lowered_match = lowered.get(name.lower())
        if lowered_match is not None:
            return lowered_match
    return None


def _numeric_close(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) <= 1e-6


def _compare_set(
    mismatches: list[dict[str, Any]],
    artifact_name: str,
    field: str,
    realtest_values: set[str],
    photontest_values: set[str],
    *,
    bucket: str,
    hypothesis: str,
) -> None:
    if realtest_values == photontest_values:
        return
    _add_mismatch(
        mismatches,
        bucket=bucket,
        field=f"{artifact_name}.{field}",
        realtest_value=sorted(realtest_values),
        photontest_value=sorted(photontest_values),
        evidence=artifact_name,
        hypothesis=hypothesis,
        next_action="document" if bucket == "artifact_workflow_only" else "probe",
    )


def _add_mismatch(
    mismatches: list[dict[str, Any]],
    *,
    bucket: str,
    field: str,
    realtest_value: Any,
    photontest_value: Any,
    evidence: str,
    hypothesis: str,
    next_action: str,
) -> None:
    if bucket not in MISMATCH_BUCKETS:
        raise ValueError(f"unknown mismatch bucket: {bucket}")
    mismatches.append(
        {
            "bucket": bucket,
            "field": field,
            "realtest_value": realtest_value,
            "photontest_value": photontest_value,
            "tolerance": None,
            "evidence": evidence,
            "hypothesis": hypothesis,
            "next_action": next_action,
        }
    )


def _sample_values(values: Sequence[str] | None) -> list[str] | None:
    if values is None:
        return None
    values_list = list(values)
    if len(values_list) <= 25:
        return values_list
    return values_list[:25] + [f"<{len(values_list) - 25} more>"]


def _evidence_path(path: Path | None) -> str | None:
    return path.name if path is not None else None
