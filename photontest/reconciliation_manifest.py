"""Input manifests and compatibility checks for RealTest/Photon reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.capital_sizing import resolve_capital_sizing
from photontest.offset_bars import validate_bar_offset
from photontest.realtest_artifacts import file_identity, stable_json_sha256


INPUT_MANIFEST_SCHEMA_VERSION = "photontest.reconciliation.input-manifest.v1"
RUN_INPUT_MANIFEST_SCHEMA_VERSION = "photontest.run-input-manifest.v2"
MANIFEST_STATUS_SCHEMA_VERSION = "photontest.reconciliation.manifest-status.v1"

COMPARED_FIELDS = (
    "symbols",
    "start_date",
    "end_date",
    "timezone",
    "calendar",
    "session",
    "include_lists",
    "timeframe",
    "bar_offset_minutes",
    "capital_factor",
    "fixed_sizing_capital",
    "bar_label",
    "adjustment_policy",
    "missing_data_policy",
    "snapshot_policy",
    "rank_tie_policy",
    "date_slice_policy",
    "lookback_warmup_policy",
    "continuous_futures_policy",
    "account_model",
    "instrument_metadata_identity",
    "source_files",
    "data_identity",
    "data_contract",
    "data_trust",
    "semantic_field_provenance",
)


@dataclass(frozen=True)
class ManifestCompatibility:
    status: str
    mismatches: tuple[dict[str, Any], ...]

    @property
    def compatible(self) -> bool:
        return self.status == "compatible"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "mismatch_count": len(self.mismatches),
            "mismatches": list(self.mismatches),
        }


def build_input_manifest(
    *,
    manifest_id: str,
    engine: str,
    symbols: Sequence[str],
    start_date: str,
    end_date: str,
    source_files: Mapping[str, str | Path],
    base_dir: str | Path | None = None,
    timezone: str = "America/New_York",
    calendar: str = "XNYS",
    session: str = "rth",
    include_lists: Mapping[str, Sequence[str]] | None = None,
    timeframe: str = "daily",
    bar_label: str = "close",
    adjustment_policy: str = "split_adjusted",
    missing_data_policy: str = "explicit_nan_grid",
    snapshot_policy: str = "finalized_close",
    rank_tie_policy: str = "stable_symbol_ascending",
    date_slice_policy: str = "inclusive_start_inclusive_end",
    lookback_warmup_policy: str = "full_required_history_or_refuse",
    continuous_futures_policy: str = "not_applicable",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    files = {
        role: file_identity(path, base_dir=base_dir).to_dict()
        for role, path in sorted(source_files.items())
    }
    payload = {
        "schema_version": INPUT_MANIFEST_SCHEMA_VERSION,
        "manifest_id": manifest_id,
        "engine": engine,
        "symbols": [str(symbol).upper() for symbol in symbols],
        "start_date": str(start_date),
        "end_date": str(end_date),
        "timezone": timezone,
        "calendar": calendar,
        "session": session,
        "timeframe": timeframe,
        "bar_label": bar_label,
        "adjustment_policy": adjustment_policy,
        "missing_data_policy": missing_data_policy,
        "snapshot_policy": snapshot_policy,
        "rank_tie_policy": rank_tie_policy,
        "date_slice_policy": date_slice_policy,
        "lookback_warmup_policy": lookback_warmup_policy,
        "continuous_futures_policy": continuous_futures_policy,
        "source_files": files,
        "metadata": dict(metadata or {}),
    }
    if include_lists is not None:
        payload["include_lists"] = {
            str(name): [str(symbol) for symbol in symbols]
            for name, symbols in include_lists.items()
        }
    payload["manifest_sha256"] = manifest_sha256(payload)
    return payload


#: Manifest fields describing what the bars *mean* rather than what they contain.
#: The content digest proves which bytes reached the engine; it says nothing about whether
#: they are really New York equity RTH closes. Each of these is filled from a default when
#: the caller stays silent, so each needs a provenance mark to stay honest.
SEMANTIC_MANIFEST_FIELDS: tuple[str, ...] = (
    "timezone",
    "calendar",
    "session",
    "include_lists",
    "timeframe",
    "bar_label",
    "adjustment_policy",
    "missing_data_policy",
    "snapshot_policy",
    "continuous_futures_policy",
)


#: Semantic manifest field -> the option keys that would supply it, in lookup order.
#: Mirrors the `options.get(...)` chains at every `build_run_input_manifest` call site. Kept here
#: rather than beside one caller because three products build manifests and all three were
#: filling these from defaults; a per-caller copy is how they drifted apart in the first place.
SEMANTIC_FIELD_OPTION_KEYS: dict[str, tuple[str, ...]] = {
    "timezone": ("timezone",),
    "calendar": ("calendar",),
    "session": ("session", "flexdata_session"),
    "include_lists": ("include_lists",),
    "timeframe": ("flexdata_timeframe", "timeframe"),
    "bar_label": ("bar_label",),
    "adjustment_policy": ("adjustment_policy",),
    "missing_data_policy": ("missing_data_policy",),
    "snapshot_policy": ("snapshot_policy",),
    "continuous_futures_policy": ("continuous_futures_policy",),
}


def resolve_session_option(options: Mapping[str, Any]) -> str | None:
    """The one authoritative session value across every spelling a caller can use.

    Top-level `session`/`flexdata_session` first, then the nested
    `flexdata_kwargs["session"]` channel — which is the one the loader actually consumes, and
    which the manifest previously could not see: a run could load Globex bars while its
    receipt confidently said `rth`, assumed (S6 / Bug 32).
    """
    supplied: dict[str, str] = {}
    for key in ("session", "flexdata_session"):
        value = options.get(key)
        if value is not None:
            supplied[key] = str(value)
    nested = options.get("flexdata_kwargs")
    if isinstance(nested, Mapping) and nested.get("session") is not None:
        supplied["flexdata_kwargs.session"] = str(nested["session"])
    if not supplied:
        return None
    distinct = sorted(set(supplied.values()))
    if len(distinct) > 1:
        # Refuse, never rank. The loader consumes only the nested channel, so ranking the
        # top-level spelling first meant a spec carrying session="rth" plus a nested "globex"
        # loaded Globex bars while the manifest recorded RTH — the exact disagreement this
        # resolver exists to make impossible (final review, finding 5).
        detail = ", ".join(f"{key}={value!r}" for key, value in sorted(supplied.items()))
        raise ValueError(
            f"conflicting session spellings: {detail}. Supply exactly one session value; "
            "the loader honours flexdata_kwargs['session'] and the manifest must record "
            "the same thing."
        )
    return distinct[0]


def declared_semantic_fields(options: Mapping[str, Any]) -> tuple[str, ...]:
    """Which data semantics the caller configured explicitly, rather than inheriting a default.

    Fields a caller derives from the data itself are not "configuration" and do not belong here;
    they are loader facts and get their own provenance state.
    """
    declared = [
        field
        for field, keys in SEMANTIC_FIELD_OPTION_KEYS.items()
        if any(options.get(key) is not None for key in keys)
    ]
    if "session" not in declared and resolve_session_option(options) is not None:
        declared.insert(0, "session")
    return tuple(declared)


#: R9: the typed finding named by the completion spec. Present whenever point-in-time proof
#: is unavailable — which today is every run: the strongest claim any current source supports
#: is *structurally validated membership* (`pit_contract.py` validates structure, provenance
#: and membership; its own docstring says it cannot certify provider historical truth or
#: survivorship freedom). A passing validation upgrades `pit_status`, never clears the finding.
DATA_NOT_POINT_IN_TIME = "data_not_point_in_time"
MEMBERSHIP_UNKNOWN = "membership_unknown"
MEMBERSHIP_STATES = {"known", "unknown", "not_applicable"}


def build_data_trust(data_provenance: Mapping[str, Any] | None) -> dict[str, Any]:
    """R9 minimum data-trust block for the run input manifest.

    Reads the managed pipeline's existing PIT claim labels (`resolve_run_data_provenance`
    verifies identity binding, dataset hash and membership gating) and states the trust level
    without ever manufacturing confidence: structural validation is labelled structural, and
    the `data_not_point_in_time` finding is emitted when PIT proof is *unavailable*, not
    merely when validation fails — otherwise a passing structural check would upgrade a
    dataset to a truth level the validator explicitly cannot certify.
    """
    provenance = dict(data_provenance or {})
    quality_label = str(provenance.get("quality_label") or "")
    if quality_label == "validated_pit_membership":
        pit_status = "structurally_validated_membership"
        statement = (
            "Membership structure, provenance and dataset identity validated; provider "
            "historical truth and survivorship freedom are not certifiable by this validator."
        )
    elif provenance:
        pit_status = "provenance_only"
        statement = (
            "Data provenance recorded without validated point-in-time membership."
        )
    else:
        pit_status = "unvalidated"
        statement = "No data provenance was supplied; point-in-time status is unknown."
    block: dict[str, Any] = {
        "pit_status": pit_status,
        "findings": [DATA_NOT_POINT_IN_TIME],
        "statement": statement,
    }
    for key in ("pit_claim_status", "dataset_sha256", "identity_sha256"):
        if provenance.get(key) is not None:
            block[key] = str(provenance[key])
    return block


def _build_run_data_contract(
    *,
    identity: Mapping[str, Any],
    timezone: str | None,
    calendar: str | None,
    session: str,
    timeframe: str,
    adjustment_policy: str,
    supplied: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Normalize the data and instrument facts needed to interpret a run.

    Unknown is a first-class state. This block records what the run knows; it
    does not turn defaults or package presence into provider/data assurances.
    """
    raw = dict(supplied or {})
    membership_state = str(raw.get("membership_state") or "unknown").strip().lower()
    if membership_state not in MEMBERSHIP_STATES:
        raise ValueError(
            "data_contract membership_state must be known, unknown, or not_applicable"
        )
    economics = raw.get("instrument_economics")
    if economics is None:
        economics = {
            "status": (
                "identity_only"
                if raw.get("instrument_metadata_identity")
                else "unknown"
            )
        }
    if not isinstance(economics, Mapping):
        raise ValueError("data_contract instrument_economics must be an object")
    economics_out = dict(economics)
    identity_columns = {str(item).lower() for item in identity.get("columns") or []}
    if "contract" in identity_columns and "contract_identity" not in economics_out:
        economics_out["contract_identity"] = "present_in_run_data"
    cache_policy = dict(identity.get("cache_policy") or {})
    findings = [str(item) for item in raw.get("findings") or []]
    if membership_state == "unknown" and MEMBERSHIP_UNKNOWN not in findings:
        findings.append(MEMBERSHIP_UNKNOWN)
    source = {
        "provider": str(identity.get("provider") or "unknown"),
        "provider_version": identity.get("provider_version"),
        "settings_sha256": str(identity.get("query_sha256") or ""),
    }
    contract = {
        "symbol_lifecycle_policy": str(raw.get("symbol_lifecycle_policy") or "unknown"),
        "timezone": timezone,
        "calendar": calendar,
        "session": str(session),
        "frequency": str(timeframe),
        "price_basis": str(adjustment_policy),
        "dividend_policy": str(raw.get("dividend_policy") or "unknown"),
        "split_policy": str(raw.get("split_policy") or "unknown"),
        "instrument_economics": economics_out,
        "source": source,
        "span": {
            "first": str(dict(identity.get("coverage") or {}).get("first") or ""),
            "last": str(dict(identity.get("coverage") or {}).get("last") or ""),
        },
        "coverage": dict(raw.get("coverage") or identity.get("coverage") or {}),
        "realtime": bool(cache_policy.get("realtime", False)),
        "selection_method": str(raw.get("selection_method") or "unknown"),
        "membership_state": membership_state,
        "strategy_quality_eligible": membership_state in {"known", "not_applicable"},
        "findings": sorted(set(findings)),
    }
    return contract


def derive_run_data_contract(
    *,
    options: Mapping[str, Any] | None,
    data_provenance: Mapping[str, Any] | None = None,
    instrument_metadata_by_symbol: Mapping[str, Any] | None = None,
    instrument_metadata_identity: str | None = None,
) -> dict[str, Any]:
    """Project existing run inputs into the canonical data-contract vocabulary."""
    opts = dict(options or {})
    raw = dict(opts.get("data_contract") or {})
    provenance = dict(data_provenance or {})
    feature_tables = opts.get("feature_tables")
    has_bound_actions = bool(
        isinstance(feature_tables, Mapping)
        and feature_tables.get("corporate_actions") is not None
    )
    if "membership_state" not in raw:
        raw["membership_state"] = (
            "known"
            if str(provenance.get("quality_label") or "") == "validated_pit_membership"
            else "unknown"
        )
    raw.setdefault(
        "selection_method",
        opts.get("selection_method")
        or opts.get("universe_selection_method")
        or "unknown",
    )
    raw.setdefault(
        "symbol_lifecycle_policy", opts.get("symbol_lifecycle_policy") or "unknown"
    )
    raw.setdefault(
        "dividend_policy",
        opts.get("dividend_policy")
        or opts.get("corporate_action_policy")
        or ("separate_actions" if has_bound_actions else None)
        or "unknown",
    )
    raw.setdefault(
        "split_policy",
        opts.get("split_policy")
        or opts.get("corporate_action_policy")
        or ("separate_actions" if has_bound_actions else None)
        or "unknown",
    )
    metadata = dict(instrument_metadata_by_symbol or {})
    if metadata:
        point_value: dict[str, Any] = {}
        tick_size: dict[str, Any] = {}
        currency: dict[str, Any] = {}
        contract: dict[str, Any] = {}
        for symbol, item in sorted(metadata.items()):
            canonical = (
                item.canonical_dict()
                if callable(getattr(item, "canonical_dict", None))
                else dict(item) if isinstance(item, Mapping)
                else {}
            )
            key = str(symbol)
            if canonical.get("point_value") is not None:
                point_value[key] = str(canonical["point_value"])
            if canonical.get("price_increment") is not None:
                tick_size[key] = str(canonical["price_increment"])
            if canonical.get("price_currency") is not None:
                currency[key] = str(canonical["price_currency"])
            observed = canonical.get("contract") or canonical.get("contract_identity")
            if observed is not None:
                contract[key] = str(observed)
        raw["instrument_economics"] = {
            "status": "bound",
            "identity_sha256": instrument_metadata_identity,
            "point_value": point_value,
            "tick_size": tick_size,
            "currency": currency,
            "contract": contract,
        }
    elif instrument_metadata_identity:
        raw["instrument_economics"] = {
            "status": "identity_only",
            "identity_sha256": str(instrument_metadata_identity),
        }
    return raw


def align_semantic_provenance(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Make two manifests comparable when only one carries provenance.

    `semantic_field_provenance` is additive: manifests written before it existed do not have the
    information. A whole-mapping comparison rejects unequal key sets, so pairing a stored legacy
    artifact against a fresh one reported a mismatch that said nothing about the data.

    Two things are needed, and the first version of this only did half of one.

    The missing side is filled with `unavailable` rather than dropped from both. Dropping erased
    real evidence: a legacy `America/New_York` of unknown origin compared equal to a fresh one
    backed by explicit configuration. `unavailable` is the honest reading of a record that never
    stated a source, and it never promotes unknown evidence to declared.

    `manifest_sha256` is removed from both. It seals the payload as originally written, so a
    legacy digest was computed *without* provenance and a fresh one *with* it -- after any
    normalisation the digest describes a document that no longer exists, and comparing it
    reintroduces exactly the false mismatch this function removes. The fields it covers are all
    compared directly anyway, so nothing is lost. This is the half that was missing, and a test
    fixture that kept the fresh digest on a legacy manifest hid it.
    """
    left_out, right_out = dict(left), dict(right)
    normalised = False
    key = "semantic_field_provenance"
    if (key in left_out) != (key in right_out):
        absent = {field: "unavailable" for field in SEMANTIC_MANIFEST_FIELDS}
        left_out.setdefault(key, absent)
        right_out.setdefault(key, dict(absent))
        normalised = True
    elif key in left_out:
        # New semantic fields are additive.  A manifest written before this
        # field existed may already carry the provenance mapping introduced by
        # R14, so fill only the newly-known names on that side.
        for manifest in (left_out, right_out):
            provenance = manifest.get(key)
            if not isinstance(provenance, Mapping):
                continue
            for field in SEMANTIC_MANIFEST_FIELDS:
                if field not in provenance:
                    provenance[field] = "unavailable"
                    normalised = True
    # `data_trust` (R9) is additive in exactly the same way; a manifest written before it
    # existed gets the honest unvalidated reading, never the fresh side's claim.
    trust_key = "data_trust"
    if (trust_key in left_out) != (trust_key in right_out):
        left_out.setdefault(trust_key, build_data_trust(None))
        right_out.setdefault(trust_key, build_data_trust(None))
        normalised = True
    contract_key = "data_contract"
    if (contract_key in left_out) != (contract_key in right_out):
        for manifest in (left_out, right_out):
            manifest.setdefault(
                contract_key,
                _build_run_data_contract(
                    identity=dict(manifest.get("data_identity") or {}),
                    timezone=str(manifest.get("timezone") or "unknown"),
                    calendar=str(manifest.get("calendar") or "unknown"),
                    session=str(manifest.get("session") or "unknown"),
                    timeframe=str(manifest.get("timeframe") or "unknown"),
                    adjustment_policy=str(
                        manifest.get("adjustment_policy") or "unknown"
                    ),
                    supplied=None,
                ),
            )
        normalised = True
    if normalised:
        left_out.pop("manifest_sha256", None)
        right_out.pop("manifest_sha256", None)
    return left_out, right_out


#: The provenance states the spec defines for a semantic field. "unavailable" is a legal,
#: visible value -- the whole point is that a default masquerading as a fact is not.
SEMANTIC_PROVENANCE_STATES: tuple[str, ...] = (
    "loader_fact",
    "provider_assertion",
    "frame_metadata",
    "explicit_configuration",
    "unavailable",
)


def _semantic_field_provenance(
    declared: Sequence[str], loader_facts: Sequence[str] = ()
) -> dict[str, str]:
    """Record where each data-semantic field's value came from.

    Deliberately does not *verify* anything: confirming a frame really is XNYS RTH needs an
    exchange calendar and belongs with the point-in-time work. What this fixes is the manifest
    presenting `America/New_York` as fact when nobody said so and nothing checked -- the
    surrounding digest is what made that claim look authoritative.

    A field nobody supplied is `unavailable`, not a guess dressed as an assertion. Only three of
    the five states are produced today; `provider_assertion` and `frame_metadata` wait on loaders
    that can actually assert, and exist here so those loaders have somewhere truthful to land
    rather than being forced to pick between "configured" and "unknown".
    """
    known = set(SEMANTIC_MANIFEST_FIELDS)
    for name, group in (("declared", declared), ("loader_facts", loader_facts)):
        unknown = sorted(set(group) - known)
        if unknown:
            raise ValueError(
                f"{unknown[0]!r} is not a semantic field; a typo here would silently mark a "
                f"real field unavailable. Known fields: {', '.join(SEMANTIC_MANIFEST_FIELDS)}"
            )
    facts, declared_set = set(loader_facts), set(declared)
    return {
        field: (
            "loader_fact" if field in facts
            else "explicit_configuration" if field in declared_set
            else "unavailable"
        )
        for field in SEMANTIC_MANIFEST_FIELDS
    }


def build_run_input_manifest(
    *,
    manifest_id: str,
    engine: str,
    requested_start_date: str,
    requested_end_date: str,
    loaded_data_identity: Mapping[str, Any],
    timezone: str | None = None,
    calendar: str | None = None,
    session: str = "rth",
    include_lists: Mapping[str, Sequence[str]] | None = None,
    timeframe: str = "1d",
    bar_offset_minutes: int | None = None,
    capital_factor: float | None = None,
    fixed_sizing_capital: float | None = None,
    bar_label: str = "close",
    adjustment_policy: str = "split_adjusted",
    missing_data_policy: str = "explicit_nan_grid",
    snapshot_policy: str = "finalized_close",
    rank_tie_policy: str = "stable_symbol_ascending",
    date_slice_policy: str = "inclusive_start_inclusive_end",
    lookback_warmup_policy: str = "full_required_history_or_refuse",
    continuous_futures_policy: str = "not_applicable",
    account_model: str = "unspecified",
    instrument_metadata_identity: str | None = None,
    data_provenance: Mapping[str, Any] | None = None,
    data_contract: Mapping[str, Any] | None = None,
    declared_semantic_fields: Sequence[str] = (),
    loader_fact_fields: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the canonical identity for the exact data consumed by a run.

    Provider queries may contain credentials or other private values, so the run
    manifest persists their digest rather than copying the raw query. The returned
    content digest binds the manifest to the normalized frame that reached the engine.
    """
    identity = dict(loaded_data_identity or {})
    required = {
        "provider": identity.get("provider"),
        "query_sha256": identity.get("query_sha256"),
        "content_sha256": identity.get("content_sha256"),
        "row_count": identity.get("row_count"),
        "symbols": identity.get("symbols"),
        "coverage": identity.get("coverage"),
    }
    for field, value in required.items():
        if field == "row_count":
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError("loaded data row_count must be a positive integer")
        elif field == "symbols":
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
                raise ValueError("loaded data symbols must be a non-empty sequence")
        elif field == "coverage":
            if not isinstance(value, Mapping) or not value.get("first") or not value.get("last"):
                raise ValueError("loaded data coverage must include first and last")
        elif value in (None, ""):
            raise ValueError(f"loaded data {field} is unresolved")

    data_identity = {
        "provider": str(identity["provider"]),
        "provider_version": identity.get("provider_version"),
        "query_sha256": str(identity["query_sha256"]),
        "content_sha256": str(identity["content_sha256"]),
        "row_count": int(identity["row_count"]),
        "columns": [str(value) for value in identity.get("columns") or []],
        "coverage": {
            "first": str(identity["coverage"]["first"]),
            "last": str(identity["coverage"]["last"]),
        },
        "symbol_mapping": identity.get("symbol_mapping"),
        "cache_policy": dict(identity.get("cache_policy") or {}),
    }
    payload = {
        "schema_version": RUN_INPUT_MANIFEST_SCHEMA_VERSION,
        "manifest_id": str(manifest_id),
        "engine": str(engine),
        "symbols": sorted({str(symbol).upper() for symbol in identity["symbols"]}),
        "start_date": str(requested_start_date),
        "end_date": str(requested_end_date),
        "timezone": timezone,
        "calendar": calendar,
        "session": str(session),
        "timeframe": str(timeframe),
        "bar_label": str(bar_label),
        "adjustment_policy": str(adjustment_policy),
        "missing_data_policy": str(missing_data_policy),
        "snapshot_policy": str(snapshot_policy),
        "rank_tie_policy": str(rank_tie_policy),
        "date_slice_policy": str(date_slice_policy),
        "lookback_warmup_policy": str(lookback_warmup_policy),
        "continuous_futures_policy": str(continuous_futures_policy),
        "account_model": str(account_model),
        "instrument_metadata_identity": instrument_metadata_identity,
        "data_trust": build_data_trust(data_provenance),
        "data_contract": _build_run_data_contract(
            identity=identity,
            timezone=timezone,
            calendar=calendar,
            session=str(session),
            timeframe=str(timeframe),
            adjustment_policy=str(adjustment_policy),
            supplied=data_contract,
        ),
        "semantic_field_provenance": _semantic_field_provenance(
            declared_semantic_fields, loader_fact_fields
        ),
        "source_files": {},
        "data_identity": data_identity,
        "metadata": dict(metadata or {}),
    }
    if include_lists is not None:
        payload["include_lists"] = {
            str(name): [str(symbol) for symbol in symbols]
            for name, symbols in include_lists.items()
        }
    if bar_offset_minutes is not None:
        offset = validate_bar_offset(bar_offset_minutes)
        if offset != 0:
            payload["bar_offset_minutes"] = offset
    factor, fixed = resolve_capital_sizing(
        {
            "capital_factor": 1.0 if capital_factor is None else capital_factor,
            "fixed_sizing_capital": fixed_sizing_capital,
        }
    )
    if factor != 1.0:
        payload["capital_factor"] = factor
    if fixed is not None:
        payload["fixed_sizing_capital"] = fixed
    payload["manifest_sha256"] = manifest_sha256(payload)
    return payload


def _matrix_sha256(raw: Any) -> tuple[dict[str, Any], str]:
    """One matrix's schema entry and the SHA-256 of its canonical bytes (JSON for object dtypes)."""
    chunk_reader = getattr(raw, "iter_dense_chunks", None)
    array = None if callable(chunk_reader) else np.asarray(raw)
    dtype = np.dtype(raw.dtype) if array is None else array.dtype
    shape = tuple(raw.shape) if array is None else array.shape
    schema = {"dtype": str(dtype), "shape": list(shape)}
    digest = hashlib.sha256()
    if dtype.hasobject:
        if array is None:
            raise TypeError("chunked matrix identity requires a numeric dtype")
        digest.update(
            json.dumps(
                array.tolist(),
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        )
        return schema, digest.hexdigest()
    if array is None and len(shape) != 2:
        raise ValueError("chunked matrix identity requires a two-dimensional shape")
    chunks = chunk_reader() if array is None else (array,)
    rows_seen = 0
    for chunk in chunks:
        canonical = np.ascontiguousarray(chunk)
        if canonical.dtype != dtype:
            raise TypeError("chunked matrix dtype changed during identity hashing")
        if array is None:
            if canonical.ndim != 2 or canonical.shape[1] != shape[1]:
                raise ValueError("chunked matrix identity has an invalid row shape")
            rows_seen += canonical.shape[0]
        if canonical.dtype.byteorder == ">":
            canonical = canonical.astype(canonical.dtype.newbyteorder("<"), copy=False)
        # The C-contiguous buffer holds exactly tobytes(order="C"); no copy.
        digest.update(canonical.reshape(-1).view(np.uint8))
    if array is None and rows_seen != shape[0]:
        raise ValueError("chunked matrix identity did not cover every row")
    return schema, digest.hexdigest()


def build_matrix_data_identity(
    *,
    matrices: Mapping[str, Any],
    dates: Sequence[Any],
    symbols: Sequence[str],
    provider: str = "in_memory",
    provider_version: str | None = None,
    query: Mapping[str, Any] | None = None,
    symbol_mapping: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Hash the normalized matrix boundary used by direct engine callers.

    ``content_sha256`` (schema v2) is the SHA-256 over, per matrix in name order, its schema's
    SHA-256 and the SHA-256 of its bytes, then the dates and symbols. The matrices are hashed on the
    active setup scheduler's threads (v1 streamed every matrix through one SHA-256)."""
    from photontest.engine.setup_scheduler import SetupTask, run_tasks

    normalized_symbols = [str(symbol) for symbol in symbols]
    normalized_dates = [str(value) for value in dates]
    if not normalized_dates:
        raise ValueError("loaded data row_count must be a positive integer")
    if not normalized_symbols:
        raise ValueError("loaded data symbols must be a non-empty sequence")
    names = sorted(matrices)
    hashed = run_tasks([
        SetupTask(lambda raw=matrices[name]: _matrix_sha256(raw),
                  nbytes=0 if getattr(matrices[name], "flags", None) is not None
                  and matrices[name].flags.c_contiguous else int(getattr(matrices[name], "nbytes", 0)))
        for name in names
    ])
    digest = hashlib.sha256()
    matrix_schema: list[dict[str, Any]] = []
    for name, (schema, matrix_sha256) in zip(names, hashed):
        matrix_schema.append({"name": str(name), **schema})
        digest.update(stable_json_sha256(matrix_schema[-1]).encode("ascii"))
        digest.update(matrix_sha256.encode("ascii"))
    digest.update(
        json.dumps(
            {"dates": normalized_dates, "symbols": normalized_symbols},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    query_payload = json.loads(json.dumps(dict(query or {}), default=str))
    return {
        "schema": "photontest.loaded-data-provenance.v2",
        "provider": str(provider),
        "provider_version": provider_version,
        "query_sha256": stable_json_sha256(query_payload),
        "content_sha256": digest.hexdigest(),
        "row_count": int(len(normalized_dates) * len(normalized_symbols)),
        "columns": [item["name"] for item in matrix_schema],
        "symbols": normalized_symbols,
        "symbol_mapping": dict(symbol_mapping or {}) or None,
        "coverage": {"first": normalized_dates[0], "last": normalized_dates[-1]},
        "cache_policy": {
            "sync": None,
            "realtime": False,
            "returned_content_hashed": True,
        },
    }



def build_timeframe_source_metadata(options: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize caller-supplied timeframe frames without embedding their data."""
    raw = options.get("tf_data")
    if not isinstance(raw, Mapping):
        return {}
    retained_attrs = {
        "timeframe",
        "source",
        "provider",
        "source_identity",
        "adjustment",
        "adjustment_policy",
        "adjusted",
        "adjustment_mode",
        "session",
        "session_identity",
        "calendar",
        "timezone",
        "bar_label",
    }
    metadata: dict[str, Any] = {}
    for timeframe, value in raw.items():
        if not isinstance(value, pd.DataFrame):
            continue
        dates = pd.DatetimeIndex(value.index.get_level_values("date")).unique()
        symbols = [
            str(symbol)
            for symbol in value.index.get_level_values("symbol").unique()
        ]
        attrs = {
            str(key): attr_value
            for key, attr_value in value.attrs.items()
            if str(key) in retained_attrs
            and isinstance(attr_value, (str, int, float, bool, type(None)))
        }
        ordered = value.sort_index()
        identity_dates = ordered.index.get_level_values("date").unique()
        identity_symbols = sorted(ordered.index.get_level_values("symbol").unique())
        source_identity = build_matrix_data_identity(
            matrices={
                str(column): ordered[column].unstack("symbol").reindex(
                    index=identity_dates, columns=identity_symbols
                ).to_numpy()
                for column in ordered.columns
            },
            dates=identity_dates,
            symbols=identity_symbols,
            provider=str(attrs.get("provider") or attrs.get("source") or "in_memory"),
            query=attrs,
        )
        metadata[str(timeframe)] = {
            "timeframe": str(value.attrs.get("timeframe") or timeframe),
            "rows": int(len(value)),
            "symbols": symbols,
            "symbol_count": len(symbols),
            "date_start": dates.min().isoformat() if len(dates) else None,
            "date_end": dates.max().isoformat() if len(dates) else None,
            "date_count": int(len(dates)),
            "attrs": attrs,
            "data_identity": source_identity,
        }
    return metadata


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    excluded = {"manifest_sha256", "manifest_id"}
    if manifest.get("schema_version") == INPUT_MANIFEST_SCHEMA_VERSION:
        # Reconciliation v1 intentionally compares different engines over the
        # same inputs. Run manifests bind engine identity from v2 onward.
        excluded.add("engine")
    payload = {
        key: value
        for key, value in manifest.items()
        if key not in excluded
    }
    return stable_json_sha256(payload)


def compare_input_manifests(
    realtest_manifest: Mapping[str, Any],
    photon_manifest: Mapping[str, Any],
) -> ManifestCompatibility:
    mismatches: list[dict[str, Any]] = []
    for field in COMPARED_FIELDS:
        realtest_value = realtest_manifest.get(field)
        photon_value = photon_manifest.get(field)
        if realtest_value == photon_value:
            continue
        mismatches.append(
            {
                "field": field,
                "bucket": _bucket_for_field(field),
                "realtest_value": realtest_value,
                "photon_value": photon_value,
                "severity": "blocking",
            }
        )
    return ManifestCompatibility(
        status="compatible" if not mismatches else "incompatible",
        mismatches=tuple(mismatches),
    )


def build_manifest_status(
    *,
    realtest_manifest: Mapping[str, Any] | None,
    photon_manifest: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if realtest_manifest is None or photon_manifest is None:
        return {
            "schema_version": MANIFEST_STATUS_SCHEMA_VERSION,
            "status": "not_provided",
            "comparison": None,
            "realtest_manifest_sha256": None,
            "photon_manifest_sha256": None,
        }
    comparison = compare_input_manifests(realtest_manifest, photon_manifest)
    return {
        "schema_version": MANIFEST_STATUS_SCHEMA_VERSION,
        "status": "compatible" if comparison.compatible else "refused",
        "comparison": comparison.to_dict(),
        "realtest_manifest_sha256": realtest_manifest.get("manifest_sha256")
        or manifest_sha256(realtest_manifest),
        "photon_manifest_sha256": photon_manifest.get("manifest_sha256")
        or manifest_sha256(photon_manifest),
    }


def attach_manifest_status(
    packet: Mapping[str, Any],
    *,
    realtest_manifest: Mapping[str, Any] | None,
    photon_manifest: Mapping[str, Any] | None,
) -> dict[str, Any]:
    out = dict(packet)
    status = build_manifest_status(
        realtest_manifest=realtest_manifest,
        photon_manifest=photon_manifest,
    )
    out["manifest_status"] = status
    if status["status"] == "refused":
        out["status"] = "blocked"
        buckets = dict(out.get("mismatch_buckets") or {})
        buckets["data_profile_mismatch"] = int(buckets.get("data_profile_mismatch", 0)) + len(
            status["comparison"]["mismatches"]
        )
        out["mismatch_buckets"] = buckets
        out.setdefault("mismatches", [])
        out["mismatches"] = list(out["mismatches"]) + [
            _manifest_mismatch_to_reconciliation_mismatch(item)
            for item in status["comparison"]["mismatches"]
        ]
    return out


def load_input_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("input manifest must be a JSON object")
    if payload.get("schema_version") not in {
        INPUT_MANIFEST_SCHEMA_VERSION,
        RUN_INPUT_MANIFEST_SCHEMA_VERSION,
    }:
        raise ValueError("unsupported input manifest schema_version")
    claimed_hash = payload.get("manifest_sha256")
    if not isinstance(claimed_hash, str) or claimed_hash != manifest_sha256(payload):
        raise ValueError("input manifest manifest_sha256 does not match its payload")
    return payload


def _manifest_mismatch_to_reconciliation_mismatch(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "bucket": "data_profile_mismatch",
        "field": f"input_manifest.{item['field']}",
        "realtest_value": item.get("realtest_value"),
        "photontest_value": item.get("photon_value"),
        "tolerance": None,
        "evidence": "input_manifest",
        "hypothesis": "RealTest and Photon inputs differ before runtime comparison.",
        "next_action": "align_input_manifest_before_runtime_reconciliation",
    }


def _bucket_for_field(field: str) -> str:
    if field == "symbols":
        return "symbol_universe_mismatch"
    if field in {"start_date", "end_date"}:
        return "date_range_mismatch"
    if field in {
        "timezone",
        "calendar",
        "session",
        "timeframe",
        "bar_offset_minutes",
        "bar_label",
    }:
        return "calendar_session_mismatch"
    if field in {"capital_factor", "fixed_sizing_capital"}:
        return "capital_sizing_mismatch"
    if field in {"adjustment_policy", "source_files", "missing_data_policy"}:
        return "data_identity_mismatch"
    if field == "snapshot_policy":
        return "snapshot_policy_mismatch"
    if field == "rank_tie_policy":
        return "ranking_policy_mismatch"
    if field == "date_slice_policy":
        return "date_slice_policy_mismatch"
    if field == "lookback_warmup_policy":
        return "warmup_policy_mismatch"
    if field == "continuous_futures_policy":
        return "continuous_futures_policy_mismatch"
    if field in {"account_model", "instrument_metadata_identity"}:
        return "account_model_mismatch"
    return "input_manifest_mismatch"
