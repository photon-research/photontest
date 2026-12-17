"""Portable, versioned canonical identity primitives for datasets and live inputs."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePath
from typing import Any, Callable, Mapping


PORTABLE_PATH_MARKER = "<portable-path>"


def normalize_identity_value(value: Any) -> Any:
    """Normalize common Python/numpy/pandas scalars without importing optional deps."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, PurePath):
        return {"path_name": value.name, "path_root": PORTABLE_PATH_MARKER}
    if isinstance(value, Mapping):
        return {
            str(key): normalize_identity_value(val)
            for key, val in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [normalize_identity_value(item) for item in value]
    if isinstance(value, set):
        return [normalize_identity_value(item) for item in sorted(value, key=lambda item: str(item))]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            scalar = item()
            if scalar is not value:
                return normalize_identity_value(scalar)
        except (TypeError, ValueError):
            pass
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        try:
            return isoformat()
        except Exception:
            pass
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, (str, int, float, bool)):
        return enum_value
    return str(value)


def normalize_live_input_v6(value: Any) -> Any:
    """Preserve the historical live_input_contract_v6 scalar byte semantics."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            str(key): normalize_live_input_v6(val)
            for key, val in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [normalize_live_input_v6(item) for item in value]
    if isinstance(value, set):
        return [normalize_live_input_v6(item) for item in sorted(value, key=lambda item: str(item))]
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        try:
            return isoformat()
        except Exception:
            pass
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, (str, int, float, bool)):
        return enum_value
    return str(value)


def normalize_set_semantics_sequence(values: Any) -> list[Any]:
    if values is None:
        return []
    raw_items = sorted(values, key=lambda item: str(item)) if isinstance(values, set) else (
        list(values) if isinstance(values, (list, tuple)) else [values]
    )
    normalized = [normalize_identity_value(item) for item in raw_items]
    return sorted(normalized, key=lambda item: canonical_json_bytes(item))


def normalize_live_input_v6_set(values: Any) -> list[Any]:
    if values is None:
        return []
    raw_items = sorted(values, key=lambda item: str(item)) if isinstance(values, set) else (
        list(values) if isinstance(values, (list, tuple)) else [values]
    )
    normalized = [normalize_live_input_v6(item) for item in raw_items]
    return sorted(
        normalized,
        key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=True),
    )


def canonical_timestamp(
    value: Any,
    *,
    on_fallback: Callable[[str, Any, Exception], None] | None = None,
) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except Exception as exc:
            if on_fallback is not None:
                on_fallback("string_parse", value, exc)
            return value
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        try:
            return canonical_timestamp(isoformat(), on_fallback=on_fallback)
        except Exception as exc:
            if on_fallback is not None:
                on_fallback("isoformat", value, exc)
            return str(value)
    return str(value)


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        normalize_identity_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")


def content_identity(*, digest: str, algorithm: str = "sha256", object_id: str | None = None) -> dict[str, str]:
    if not digest or any(ch not in "0123456789abcdefABCDEF" for ch in digest):
        raise ValueError("digest must be non-empty hexadecimal")
    result = {"algorithm": algorithm, "digest": digest.lower()}
    if object_id:
        result["object_id"] = object_id
    return result


def bind_identity_hash(payload: Mapping[str, Any], *, hash_field: str = "input_contract_hash") -> dict[str, Any]:
    bound = dict(payload)
    bound.pop(hash_field, None)
    bound[hash_field] = hashlib.sha256(canonical_json_bytes(bound)).hexdigest()
    return bound
