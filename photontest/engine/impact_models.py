"""WS3.3.c: pluggable market-impact models — pure functions returning EXTRA slippage in bps.

participation = |shares| / bar_volume. Models:
  "none"   -> 0 (default; byte-identical)
  "linear" -> coef * participation * 1e4 bps
  "sqrt"   -> coef * sqrt(participation) * 1e4 bps (square-root market impact)
Inert (0.0) when bar_volume is non-finite/<=0 or shares unknown — impact must never inject NaN.
"""
from __future__ import annotations

import numpy as np

IMPACT_MODELS: tuple[str, ...] = ("none", "linear", "sqrt")


def impact_bps(model: str, *, shares: float, bar_volume: float, coef: float) -> float:
    m = str(model or "none").strip().lower()
    if m == "none" or m not in IMPACT_MODELS:
        return 0.0
    v = float(bar_volume)
    if not np.isfinite(v) or v <= 0.0:
        return 0.0
    sh = abs(float(shares))
    if not np.isfinite(sh) or sh <= 0.0:
        return 0.0
    c = float(coef)
    if not np.isfinite(c) or c <= 0.0:
        return 0.0
    part = sh / v
    if m == "linear":
        out = c * part * 1e4
    else:  # "sqrt"
        out = c * float(np.sqrt(part)) * 1e4
    return float(out) if np.isfinite(out) else 0.0


__all__ = ["impact_bps", "IMPACT_MODELS"]
