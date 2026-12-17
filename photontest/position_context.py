"""Helpers for DSL position-context names and trailing watermark expansion.

Invariants:
- Canonical trailing watermark names are the `*_since_entry` identifiers. Alias
    forms stay additive for compatibility but collapse onto one canonical runtime
    state shape.
- Array-derived trailing context is a compatibility bridge for legacy engines and
    adapters. Photon should prefer maintained per-position state instead of
    recomputing extrema from history.

Gotchas:
- If an expression references a trailing watermark name without corresponding
    exit-state context, this module raises rather than fabricating values.
- `bars_held`-only reconstruction is a fallback heuristic for legacy paths. When
    an entry-bar index is available it should be provided so sparse-history cases
    do not drift.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np

TRAILING_WATERMARK_ALIAS_TO_CANONICAL: dict[str, str] = {
    "highest_since_entry": "high_since_entry",
    "trailing_high": "high_since_entry",
    "trail_high": "high_since_entry",
    "lowest_since_entry": "low_since_entry",
    "trailing_low": "low_since_entry",
    "trail_low": "low_since_entry",
}

TRAILING_WATERMARK_CANONICAL_NAMES: tuple[str, ...] = (
    "high_since_entry",
    "low_since_entry",
    "close_high_since_entry",
    "close_low_since_entry",
)

TRAILING_WATERMARK_NAMES: frozenset[str] = frozenset(
    set(TRAILING_WATERMARK_CANONICAL_NAMES) | set(TRAILING_WATERMARK_ALIAS_TO_CANONICAL)
)

_TRAILING_NAME_TO_CANONICAL: dict[str, str] = {
    name.lower(): name for name in TRAILING_WATERMARK_CANONICAL_NAMES
}
_TRAILING_NAME_TO_CANONICAL.update(
    {alias.lower(): canonical for alias, canonical in TRAILING_WATERMARK_ALIAS_TO_CANONICAL.items()}
)
_TRAILING_RX = re.compile(
    r"\b(?:" + "|".join(re.escape(name) for name in sorted(TRAILING_WATERMARK_NAMES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def referenced_trailing_watermark_vars(expression: str) -> set[str]:
    if not expression:
        return set()
    return {match.group(0) for match in _TRAILING_RX.finditer(expression)}


def expand_trailing_watermark_context(
    trailing_context: Mapping[str, float] | None,
    *,
    expression: str | None = None,
) -> dict[str, float]:
    normalized: dict[str, float] = {}
    if trailing_context:
        for raw_name, raw_value in trailing_context.items():
            canonical = _TRAILING_NAME_TO_CANONICAL.get(str(raw_name).lower())
            if canonical is None:
                continue
            normalized[canonical] = float(raw_value)

    if expression:
        missing = sorted(
            name
            for name in referenced_trailing_watermark_vars(expression)
            if _TRAILING_NAME_TO_CANONICAL[name.lower()] not in normalized
        )
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                "Trailing watermark variable(s) require exit-state context: "
                f"{joined}. Use the Photon engine for built-in support, or pass trailing_context explicitly."
            )

    expanded: dict[str, float] = {}
    for canonical, value in normalized.items():
        expanded[canonical] = value
        if canonical == "high_since_entry":
            expanded["highest_since_entry"] = value
            expanded["trailing_high"] = value
            expanded["trail_high"] = value
        elif canonical == "low_since_entry":
            expanded["lowest_since_entry"] = value
            expanded["trailing_low"] = value
            expanded["trail_low"] = value
    return expanded


def _as_float_array(values: object) -> np.ndarray | None:
    if values is None:
        return None
    try:
        arr = np.asarray(values, dtype=np.float64)
    except Exception:
        return None
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr


def _finite_extreme(values: np.ndarray | None, reducer: str) -> float:
    if values is None or values.size == 0:
        return float("nan")
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    if reducer == "max":
        return float(np.max(finite))
    return float(np.min(finite))


def build_trailing_context_from_arrays(
    data_arrays: Mapping[str, object],
    bar_index: int,
    *,
    bars_held: int,
    entry_bar_index: int | None = None,
) -> dict[str, float]:
    if bar_index < 0:
        return {}
    if entry_bar_index is not None and entry_bar_index >= 0:
        start = min(entry_bar_index, bar_index)
    else:
        held = int(bars_held)
        if held <= 0:
            return {}
        start = max(0, bar_index - held)

    end = bar_index + 1
    close_arr = _as_float_array(data_arrays.get("C"))
    high_arr = _as_float_array(data_arrays.get("H"))
    low_arr = _as_float_array(data_arrays.get("L"))

    close_window = close_arr[start:end] if close_arr is not None and start < len(close_arr) else None
    high_window = high_arr[start:end] if high_arr is not None and start < len(high_arr) else close_window
    low_window = low_arr[start:end] if low_arr is not None and start < len(low_arr) else close_window

    return {
        "high_since_entry": _finite_extreme(high_window, "max"),
        "low_since_entry": _finite_extreme(low_window, "min"),
        "close_high_since_entry": _finite_extreme(close_window, "max"),
        "close_low_since_entry": _finite_extreme(close_window, "min"),
    }