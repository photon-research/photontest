"""Helpers for opt-in Photon allocator diagnostics."""

from __future__ import annotations

import re
from typing import Any, Mapping

TRACE_EXPR_PREFIX = "__allocator_trace_expr__"


def normalize_allocator_trace_fields(value: Any) -> list[str]:
    """Return user-requested trace field names in stable order."""
    if value is None or value is False:
        return []
    if isinstance(value, str):
        raw_items = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple, set)):
        raw_items = [str(part).strip() for part in value]
    else:
        raw_items = []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_items:
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def normalize_allocator_trace_expressions(value: Any) -> dict[str, str]:
    """Normalize label -> static-expression diagnostics requested for allocator trace."""
    if value is None or value is False:
        return {}
    items: list[tuple[str, Any]]
    if isinstance(value, Mapping):
        items = [(str(label), expr) for label, expr in value.items()]
    elif isinstance(value, (list, tuple, set)):
        items = []
        for idx, expr in enumerate(value):
            items.append((f"expr_{idx + 1}", expr))
    else:
        return {}
    out: dict[str, str] = {}
    used_keys: set[str] = set()
    for raw_label, raw_expr in items:
        label = str(raw_label).strip()
        expr = str(raw_expr).strip()
        if not label or not expr:
            continue
        key = label.lower()
        if key in used_keys:
            continue
        used_keys.add(key)
        out[label] = expr
    return out


def allocator_trace_expression_matrix_key(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(label).strip()).strip("_")
    if not cleaned:
        cleaned = "expr"
    return f"{TRACE_EXPR_PREFIX}{cleaned}"


def allocator_trace_expression_library(value: Any) -> dict[str, str]:
    return {
        allocator_trace_expression_matrix_key(label): expr
        for label, expr in normalize_allocator_trace_expressions(value).items()
    }
