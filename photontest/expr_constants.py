"""Shared constants for the PhotonTest expression system.

High-level properties:
- This module is deliberately dependency-light so it can be imported from the
  parser, evaluator, and library resolver without creating circular imports.
- Only compile-time/shared naming constants belong here. Runtime evaluator
  state, such as the value-mapping dict used by expr_eval, stays in the owning
  module because that is behavior, not shared schema.
- Keep these containers immutable. Downstream code should treat them as schema,
  not configuration.
"""

from __future__ import annotations

from types import MappingProxyType


OHLCV_BASES: frozenset[str] = frozenset({"O", "H", "L", "C", "V"})

# Invariant: OHLCV_MAP.keys() == {name.lower() for name in OHLCV_BASES}
OHLCV_MAP = MappingProxyType({
    "o": "O",
    "h": "H",
    "l": "L",
    "c": "C",
    "v": "V",
})

SPECIAL_NAME_SET: frozenset[str] = frozenset({"nan", "inf", "true", "false"})
