"""Validation for the Boolean or dollar-valued Reduce strategy setting."""
import math
from numbers import Real

import numpy as np

from .expr_ast import Expr, Number
from .expr_parser import parse_expression


def validate_reduce(value: object) -> bool | float:
    """Return the Boolean or dollar floor; True means a $1 floor, as in RealTest."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError("reduce must be a bool or a finite non-negative number")
    return float(value)


def validate_strategy_reduce(value: object) -> bool | float | str | Expr:
    """Strategies can supply a formula. Engine-wide overrides are scalar floors."""
    if isinstance(value, Expr):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text and not isinstance(parse_expression(text), Number):
            return text
    return validate_reduce(value)
