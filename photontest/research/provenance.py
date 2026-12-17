"""Shared provenance contract for optimization and robustness research."""

from __future__ import annotations

import hashlib
import json
from typing import Any


SCHEMA_VERSION = "photontest.research-provenance.v1"


def _safe(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def identity(value: Any) -> str:
    payload = json.dumps(
        _safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_research_provenance(
    *,
    kind: str,
    source: Any,
    controls: dict[str, Any],
    candidates: Any = None,
    selected: Any = None,
    result: Any = None,
) -> dict[str, Any]:
    """Build one JSON-safe identity envelope across API, GUI and MCP surfaces."""
    if not kind.strip():
        raise ValueError("research provenance kind is required")
    controls = _safe(controls)
    required = {"method", "seed"}
    missing = sorted(key for key in required if key not in controls)
    if missing:
        raise ValueError(f"research provenance controls missing: {', '.join(missing)}")
    candidate_list = _safe(candidates) if candidates is not None else None
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "source_identity_sha256": identity(source),
        "controls": controls,
        "candidate_count": len(candidate_list) if isinstance(candidate_list, list) else None,
        "candidate_identity_sha256": identity(candidate_list) if candidate_list is not None else None,
        "selected": _safe(selected) if selected is not None else None,
        "result_identity_sha256": identity(result) if result is not None else None,
    }
    envelope["provenance_sha256"] = identity(envelope)
    return envelope


def finalize_research_provenance(
    provenance: dict[str, Any], result: Any, *, selected: Any = None, candidates: Any = None,
) -> dict[str, Any]:
    """Add completion identities without changing the original controls/source."""
    out = _safe(provenance)
    out.pop("provenance_sha256", None)
    out["result_identity_sha256"] = identity(result)
    if selected is not None:
        out["selected"] = _safe(selected)
    if candidates is not None:
        values = _safe(candidates)
        out["candidate_count"] = len(values) if isinstance(values, list) else None
        out["candidate_identity_sha256"] = identity(values)
    out["provenance_sha256"] = identity(out)
    return out
