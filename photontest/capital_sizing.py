"""Pure validation and transforms for effective sizing capital."""

from __future__ import annotations

import math
from numbers import Real
from typing import Mapping


def _finite_float(value: object, *, option: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{option} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{option} must be a finite number")
    return result


def validate_capital_factor(value: object = None) -> float:
    """Normalize ``capital_factor`` and enforce its public bounds."""
    if value is None:
        return 1.0
    factor = _finite_float(value, option="capital_factor")
    if factor <= 0.0 or factor > 10.0:
        raise ValueError("capital_factor must be greater than 0 and at most 10")
    return factor


def validate_fixed_sizing_capital(value: object = None) -> float | None:
    """Normalize optional ``fixed_sizing_capital`` to a positive float."""
    if value is None:
        return None
    fixed = _finite_float(value, option="fixed_sizing_capital")
    if fixed <= 0.0:
        raise ValueError("fixed_sizing_capital must be greater than 0")
    return fixed


def resolve_capital_sizing(options: Mapping) -> tuple[float, float | None]:
    """Resolve and jointly validate the two mutually exclusive sizing modes."""
    factor = validate_capital_factor(options.get("capital_factor", 1.0))
    fixed = validate_fixed_sizing_capital(options.get("fixed_sizing_capital"))
    if factor != 1.0 and fixed is not None:
        raise ValueError(
            "capital_factor and fixed_sizing_capital are mutually exclusive"
        )
    return factor, fixed


def capital_sizing_active(factor: float, fixed: float | None) -> bool:
    return factor != 1.0 or fixed is not None


def effective_capital(ref: float, factor: float, fixed: float | None) -> float:
    return float(fixed) if fixed is not None else float(ref) * float(factor)
