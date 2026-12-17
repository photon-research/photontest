"""Typed finite-number validation for live mutation seams."""

from __future__ import annotations

import math
from numbers import Real


class FiniteNumberError(ValueError):
    """Raised when a live numeric input is not a valid finite number."""


def require_finite_number(
    value: object,
    field: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """Return a finite float or fail before live state can be mutated."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise FiniteNumberError(f"{field} must be a number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise FiniteNumberError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise FiniteNumberError(f"{field} must be finite")
    if positive and number <= 0:
        raise FiniteNumberError(f"{field} must be positive")
    if nonnegative and number < 0:
        raise FiniteNumberError(f"{field} cannot be negative")
    if minimum is not None:
        bound = require_finite_number(minimum, f"{field} minimum")
        if number < bound:
            raise FiniteNumberError(f"{field} is below minimum")
    if maximum is not None:
        bound = require_finite_number(maximum, f"{field} maximum", nonnegative=True)
        if number > bound:
            raise FiniteNumberError(f"{field} exceeds maximum")
    return number


def validate_order_numeric_metadata(metadata: object, *, field: str = "metadata") -> None:
    """Validate known economic/risk numbers carried in broker-neutral metadata."""
    if metadata is None:
        return
    if not isinstance(metadata, dict):
        raise FiniteNumberError(f"{field} must be an object")
    positive = {
        "notional",
        "fx_rate",
        "multiplier",
        "contract_multiplier",
        "point_value",
        "leverage",
        "margin",
        "margin_required",
        "margin_per_contract",
        "maximum_quantity",
        "maximum_notional",
        "reference_price",
    }
    nonnegative = {
        "fee", "fees", "commission", "risk_threshold", "max_notional",
        "max_quantity", "max_leverage", "tick_size",
    }
    visited: set[int] = set()

    def _walk(value: object, path: str, depth: int) -> None:
        if depth > 16:
            raise FiniteNumberError(f"{path} exceeds maximum nesting depth")
        if isinstance(value, dict):
            identity = id(value)
            if identity in visited:
                raise FiniteNumberError(f"{path} contains a recursive object")
            visited.add(identity)
            try:
                for key, nested in value.items():
                    child_path = f"{path}.{key}"
                    if key in positive and nested is not None:
                        require_finite_number(nested, child_path, positive=True)
                    elif key in nonnegative and nested is not None:
                        require_finite_number(nested, child_path, nonnegative=True)
                    elif isinstance(nested, (dict, list, tuple)):
                        _walk(nested, child_path, depth + 1)
            finally:
                visited.remove(identity)
        elif isinstance(value, (list, tuple)):
            identity = id(value)
            if identity in visited:
                raise FiniteNumberError(f"{path} contains a recursive object")
            visited.add(identity)
            try:
                for index, nested in enumerate(value):
                    if isinstance(nested, (dict, list, tuple)):
                        _walk(nested, f"{path}[{index}]", depth + 1)
            finally:
                visited.remove(identity)

    _walk(metadata, field, 0)


def validate_submission_numbers(
    *,
    quantity: object,
    limit_price: object | None,
    stop_price: object | None,
    extra_params: object | None = None,
) -> tuple[float, float | None, float | None]:
    normalized_quantity = require_finite_number(quantity, "quantity", positive=True)
    normalized_limit = (
        require_finite_number(limit_price, "limit_price", positive=True)
        if limit_price is not None else None
    )
    normalized_stop = (
        require_finite_number(stop_price, "stop_price", positive=True)
        if stop_price is not None else None
    )
    validate_order_numeric_metadata(extra_params, field="extra_params")
    return normalized_quantity, normalized_limit, normalized_stop
