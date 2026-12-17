"""R10: execution-assumption preview, in two honest stages.

Render the resolved execution assumptions *before* the run: when the signal is decided, when
the order is placed, what it costs, what the data semantics are, and what is unsupported.

Two stages, because the single-stage version originally specified was not honest:
`resolve_run_portfolio` is a pure function over spec/config, but exact run identity is
computed from the loaded, normalized frame — a preview can skip *simulation* but cannot skip
*data loading*. So:

- **Stage 1 — static configuration preview** (`build_static_preview`): pure, no data access.
  Every field is labelled ``"stage": "configuration"`` or, where only loaded data can answer,
  ``"stage": "data_bound_pending"`` with a null value. Nothing here guesses.
- **Stage 2 — data-bound preview** (`build_data_bound_preview`): a projection of the run
  input manifest built after load and before simulation. Because it is a *projection* rather
  than a re-derivation, ``preview == manifest`` holds by construction — the acceptance the
  spec demands — and it inherits the manifest's semantic-field provenance and R9 data-trust
  block verbatim.
"""
from __future__ import annotations

from typing import Any, Mapping

from photontest.reconciliation_manifest import (
    SEMANTIC_MANIFEST_FIELDS,
    build_data_trust,
    declared_semantic_fields,
    resolve_session_option,
)

PREVIEW_SCHEMA_VERSION = "photontest.run-preview.v1"

#: Manifest fields the data-bound preview projects, in display order. The projection is the
#: contract: adding a derived or renamed field here would let preview and manifest drift.
_PROJECTED_FIELDS: tuple[str, ...] = (
    "engine",
    "start_date",
    "end_date",
    *SEMANTIC_MANIFEST_FIELDS,
    "rank_tie_policy",
    "date_slice_policy",
    "lookback_warmup_policy",
    "account_model",
)

#: Cost-relevant engine options surfaced in the static stage. Deliberately the caller's own
#: values — absence stays visible as absence, never a guessed default.
_COST_OPTION_KEYS: tuple[str, ...] = (
    "fee_model",
    "commission_fixed",
    "commission_rate",
    "entry_fee_rate",
    "exit_fee_rate",
    "fee_bps",
    "slippage_bps",
    "point_value",
)

_TIMING_OPTION_KEYS: tuple[str, ...] = (
    "use_prev_bar_for_entries",
    "entry_time",
    "session_boundary_time",
    "bars_per_session",
)


def build_static_preview(
    resolved: Any, engine_options: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Stage 1: what can be said from configuration alone, labelled as such."""
    options: Mapping[str, Any] = dict(engine_options or {})
    declared = set(declared_semantic_fields(options))
    session_value = resolve_session_option(options)

    semantics: dict[str, Any] = {}
    for field in SEMANTIC_MANIFEST_FIELDS:
        if field == "session":
            value = session_value
        else:
            value = options.get(field)
            if field == "timeframe" and value is None:
                value = options.get("flexdata_timeframe")
        if field in declared and value is not None:
            semantics[field] = {"value": str(value), "stage": "configuration"}
        else:
            # Only loaded data (or a loader fact) can answer; a static preview that guessed
            # a default here would be the R14 overstatement again, one artifact earlier.
            semantics[field] = {"value": None, "stage": "data_bound_pending"}

    costs = {
        key: {"value": options[key], "stage": "configuration"}
        for key in _COST_OPTION_KEYS
        if options.get(key) is not None
    }
    timing = {
        key: {"value": options[key], "stage": "configuration"}
        for key in _TIMING_OPTION_KEYS
        if options.get(key) is not None
    }

    return {
        "schema_version": PREVIEW_SCHEMA_VERSION,
        "stage": "static_configuration",
        "portfolio": {
            "config_hash": getattr(resolved, "config_hash", None),
            "source": getattr(resolved, "source", None),
            "warnings": list(getattr(resolved, "warnings", ()) or ()),
        },
        "data_semantics": semantics,
        "costs": costs,
        "order_timing": timing,
        "data_trust": build_data_trust(None) | {
            "stage": "data_bound_pending",
            "statement": "Data trust is resolved when data loads; nothing is claimed before.",
        },
    }


def build_data_bound_preview(input_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Stage 2: a projection of the run input manifest — equal by construction."""
    manifest = dict(input_manifest)
    fields = {
        field: manifest.get(field)
        for field in _PROJECTED_FIELDS
        if field in manifest
    }
    return {
        "schema_version": PREVIEW_SCHEMA_VERSION,
        "stage": "data_bound",
        "manifest_id": manifest.get("manifest_id"),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "fields": fields,
        "semantic_field_provenance": dict(manifest.get("semantic_field_provenance") or {}),
        "data_trust": dict(manifest.get("data_trust") or {}),
        "data_identity": {
            "provider": (manifest.get("data_identity") or {}).get("provider"),
            "content_sha256": (manifest.get("data_identity") or {}).get("content_sha256"),
            "row_count": (manifest.get("data_identity") or {}).get("row_count"),
            "coverage": (manifest.get("data_identity") or {}).get("coverage"),
        },
    }
