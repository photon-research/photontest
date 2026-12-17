"""Normalized RealTest source logic fingerprints.

The raw RTS file used by RealTest often differs from the owner-authored script
because automation injects Settings/exports/DataFile paths.  These helpers hash
only the strategy logic surfaces that PhotonTest imports and reconciles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from photontest.realtest_artifacts import stable_json_sha256
from photontest.rts_import import parse_rts_file


def source_logic_sha256_file(path: str | Path) -> str:
    return source_logic_sha256(parse_rts_file(Path(path)))


def source_logic_sha256(script: Any) -> str:
    return stable_json_sha256(source_logic_summary(script))


def source_logic_summary(script: Any) -> dict[str, Any]:
    return {
        "data_items": list(getattr(script, "data_items", [])),
        "data": dict(getattr(script, "data", {}) or {}),
        "library": dict(getattr(script, "library", {}) or {}),
        "parameters": dict(getattr(script, "parameters", {}) or {}),
        "template": dict(getattr(script, "template", {}) or {}),
        "strategies": [
            {
                "name": strategy.name,
                "fields": dict(strategy.fields),
            }
            for strategy in getattr(script, "strategies", []) or []
        ],
        "stats_groups": [
            {
                "name": group.name,
                "members": list(group.members),
                "max_same_symbol": group.max_same_symbol,
            }
            for group in getattr(script, "stats_groups", []) or []
        ],
    }
