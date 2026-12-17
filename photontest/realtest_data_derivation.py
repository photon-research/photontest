"""Public-safe data-derivation metadata for RealTest fixture manifests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import re


DATA_DERIVATION_SCHEMA_VERSION = "photontest.realtest.data-derivation.v1"

_LEGACY_NOTE_KEYS = (
    "derived_from",
    "realtest_profile_id",
    "filter_start_date",
    "filter_end_date",
    "filter_symbol_count",
    "input_rows_after_filter_before_date_symbol_dedup",
    "dropped_duplicate_date_symbol_rows",
)
_WINDOW_KEYS = (
    "data_start_date",
    "data_end_date",
    "match_start_date",
    "match_end_date",
    "warmup_start_date",
    "warmup_end_date",
)
_DIRECT_TOP_LEVEL_KEYS = {
    "schema_version",
    "derived_from",
    "realtest_profile_id",
    "filter_start_date",
    "filter_end_date",
    "data_start_date",
    "data_end_date",
    "match_start_date",
    "match_end_date",
    "warmup_start_date",
    "warmup_end_date",
    "filter_symbol_count",
    "input_rows_after_filter_before_date_symbol_dedup",
    "dropped_duplicate_date_symbol_rows",
    "source_data_identity",
    "upstream_realtest_data_identity",
    "transform",
    "row_counts",
    "notes",
}
_SOURCE_IDENTITY_KEYS = {
    "sha256",
    "size_bytes",
    "bytes",
    "start_date",
    "end_date",
    "symbol_count",
}
_PRIVATE_PATH_KEY_RE = re.compile(r"(^|_)(path|paths|file|files|dir|directory|uri|url)s?$", re.I)
_PRIVATE_PATH_VALUE_RE = re.compile(
    r"([A-Za-z]:[\\/]|\\\\|/Users/|\\Users\\|/Dropbox/|\\Dropbox\\|\.rtd\b)",
    re.I,
)


class DataDerivationError(ValueError):
    """Raised when data-derivation metadata is not public-safe."""


def data_derivation_from_fixture_manifest(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return sanitized data-derivation metadata from a fixture manifest.

    New manifests should use the explicit ``data_derivation`` contract. The
    legacy ``private_fixture_notes`` shape is still read for old private
    evidence, but path-bearing fields are intentionally not copied.
    """

    explicit = manifest.get("data_derivation")
    if explicit is not None:
        if not isinstance(explicit, Mapping):
            raise DataDerivationError("fixture manifest data_derivation must be an object")
        return _sanitize_explicit_derivation(explicit)
    return _legacy_private_fixture_notes(manifest.get("private_fixture_notes"))


def _sanitize_explicit_derivation(payload: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(payload) - _DIRECT_TOP_LEVEL_KEYS)
    if unknown:
        raise DataDerivationError(
            "fixture manifest data_derivation contains unsupported keys: "
            + ", ".join(str(key) for key in unknown)
        )
    schema_version = payload.get("schema_version")
    if schema_version != DATA_DERIVATION_SCHEMA_VERSION:
        raise DataDerivationError("unsupported fixture manifest data_derivation schema_version")
    _reject_private_path_metadata(payload)

    out: dict[str, Any] = {"schema_version": DATA_DERIVATION_SCHEMA_VERSION}
    for key in (*_LEGACY_NOTE_KEYS, *_WINDOW_KEYS):
        if key in payload:
            out[key] = _safe_json_value(payload[key], path=f"data_derivation.{key}")

    identity = payload.get("source_data_identity")
    if isinstance(identity, Mapping):
        out["source_data_identity"] = _sanitize_source_data_identity(identity)
    upstream_identity = payload.get("upstream_realtest_data_identity")
    if isinstance(upstream_identity, Mapping):
        out["upstream_realtest_data_identity"] = _sanitize_source_data_identity(upstream_identity)

    for key in ("transform", "row_counts", "notes"):
        if key in payload:
            out[key] = _safe_json_value(payload[key], path=f"data_derivation.{key}")
    return out


def _legacy_private_fixture_notes(notes: Any) -> dict[str, Any] | None:
    if not isinstance(notes, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in _LEGACY_NOTE_KEYS:
        if key in notes:
            out[key] = _safe_json_value(notes[key], path=f"private_fixture_notes.{key}")
    identity = notes.get("realtest_rtd_identity")
    if isinstance(identity, Mapping):
        out["source_data_identity"] = _sanitize_source_data_identity(identity)
    return out or None


def _sanitize_source_data_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if identity.get("sha256") is not None:
        out["sha256"] = str(identity.get("sha256"))
    size = identity.get("size_bytes", identity.get("bytes"))
    if size is not None:
        out["size_bytes"] = size
    for key in ("start_date", "end_date"):
        if identity.get(key) is not None:
            out[key] = str(identity.get(key))
    if identity.get("symbol_count") is not None:
        out["symbol_count"] = identity.get("symbol_count")
    else:
        symbols = identity.get("symbols")
        if isinstance(symbols, Sequence) and not isinstance(symbols, (str, bytes, bytearray)):
            out["symbol_count"] = len(symbols)
    return out


def _reject_private_path_metadata(value: Any, *, path: str = "data_derivation") -> None:
    if isinstance(value, Mapping):
        for raw_key, raw_value in value.items():
            key = str(raw_key)
            child_path = f"{path}.{key}"
            if _PRIVATE_PATH_KEY_RE.search(key):
                raise DataDerivationError(
                    f"fixture manifest data_derivation contains private path metadata at {child_path}"
                )
            _reject_private_path_metadata(raw_value, path=child_path)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            _reject_private_path_metadata(item, path=f"{path}[{index}]")
        return
    if isinstance(value, str) and _PRIVATE_PATH_VALUE_RE.search(value):
        raise DataDerivationError(
            f"fixture manifest data_derivation contains a path-like private value at {path}"
        )


def _safe_json_value(value: Any, *, path: str) -> Any:
    _reject_private_path_metadata(value, path=path)
    if isinstance(value, Mapping):
        return {str(key): _safe_json_value(item, path=f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_safe_json_value(item, path=f"{path}[]") for item in value]
    return value
