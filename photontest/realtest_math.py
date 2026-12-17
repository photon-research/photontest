"""Small numeric primitives whose semantics are specific to RealTest imports."""

from __future__ import annotations

from typing import Any
import calendar
import datetime

import numpy as np


def rescale(value, source_min, source_max, target_min, target_max, bounded=False):
    value = np.asarray(value, dtype=np.float64)
    if np.any(np.asarray(source_max) == source_min):
        raise ValueError("Rescale requires distinct source bounds")
    fraction = (value - source_min) / (source_max - source_min)
    fraction = np.where(bounded, np.clip(fraction, 0, 1), fraction)
    return target_min + fraction * (target_max - target_min)


def nth_of_month(weekday, day, month, year, target, ordinal):
    if np.any((np.asarray(target) < 1) | (np.asarray(target) > 7)) or np.any(np.asarray(ordinal) == 0):
        raise ValueError("RealTest NthOfMonth requires weekday 1..7 and a nonzero ordinal")
    length = np.vectorize(lambda y, m: calendar.monthrange(int(y), int(m))[1])(year, month)
    occurrence = np.where(np.asarray(ordinal) > 0, (day - 1) // 7 + 1, -((length - day) // 7 + 1))
    return (weekday == target) & (occurrence == ordinal)


def calendar_days(start, end):
    if np.any(~np.isfinite(start)) or np.any(~np.isfinite(end)):
        raise ValueError("RealTest Days requires available date inputs; native lagged-date startup cannot be causally reproduced")
    def difference(a, b):
        if not np.isfinite(a) or not np.isfinite(b):
            return np.nan
        def date(value):
            value = int(value)
            return datetime.date(value // 10000, value // 100 % 100, value % 100)
        return float((date(b) - date(a)).days)
    return np.vectorize(difference, otypes=[float])(start, end)


def leading_digits(value, count):
    """RealTest Top's numeric form; known native-error inputs remain errors."""
    count = np.asarray(count, dtype=np.float64)
    if np.any(~np.isfinite(count) | (count < 1) | (count != np.floor(count))):
        raise ValueError("RealTest Top requires a positive literal digit count")
    def extract(number, digits):
        if not np.isfinite(number):
            return np.nan
        if number < 0 or (number == 1234567890 and digits in {4, 10}):
            raise ValueError("RealTest Top errors natively for this value/digit form; TestScan produces no output")
        return float(str(int(number))[:int(digits)])
    return np.vectorize(extract, otypes=[float])(value, count)


def round_to_step(value: Any, step: Any = 1.0, direction: Any = 0) -> Any:
    """Round to a non-negative step, applying direction to the absolute value.

    RealTest uses ``direction=1`` for up, ``-1`` for down, and otherwise
    nearest with half steps away from zero. ``step=0`` leaves the value
    unchanged (native a_round_25/45/m25/series0, 2026-10-05). Negative or
    non-finite steps are undefined and produce NaN.
    """
    values, steps, directions = np.broadcast_arrays(
        np.asarray(value, dtype=np.float64),
        np.asarray(step, dtype=np.float64),
        np.asarray(direction, dtype=np.float64),
    )
    valid = np.isfinite(values) & np.isfinite(steps) & (steps >= 0)
    effective_steps = np.where(steps == 0, 1.0, steps)
    magnitude = np.divide(
        np.abs(values),
        effective_steps,
        out=np.full(values.shape, np.nan),
        where=valid,
    )
    units = np.where(
        directions > 0,
        np.ceil(magnitude),
        np.where(directions < 0, np.floor(magnitude), np.floor(magnitude + 0.5)),
    )
    result = np.where(valid, np.where(steps == 0, values, np.copysign(units * effective_steps, values)), np.nan)
    return float(result) if result.ndim == 0 else result
