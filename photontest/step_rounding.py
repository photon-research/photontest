"""Decimal-grid quantity rounding shared by engine and live execution."""

from decimal import Decimal
import numpy as np
from numba import objmode
from numba.extending import register_jitable


def _round_exact(value, step, mode, offset, factor):
    vn, vd = Decimal(str(value)).as_integer_ratio()
    if offset != 0.0:
        on, od = Decimal(str(offset)).as_integer_ratio()
        vn, vd = vn * od - on * vd, vd * od
    if factor != 1.0:
        fn, fd = Decimal(str(factor)).as_integer_ratio()
        vn, vd = vn * fn, vd * fd
    if step == 0.0:
        return vn / vd
    sn, sd = Decimal(str(step)).as_integer_ratio()
    sign = -1 if vn < 0 else 1
    count, remainder = divmod(abs(vn) * sd, vd * sn)
    denominator = vd * sn
    if ((mode == 1 and remainder)
            or (mode == 2 and (2 * remainder > denominator
                              or (2 * remainder == denominator and count % 2)))):
        count += 1
    rounded = (count * sn) / sd
    if mode != 2:
        # A decimal multiple may itself need rounding to binary64. Compare its
        # canonical float to the cap, including when the same size is rounded again.
        cap = abs(vn) / vd
        following = ((count + 1) * sn) / sd
        if following <= cap:
            rounded = following
            count += 1
        if mode == 1 and rounded < cap:
            rounded = ((count + 1) * sn) / sd
    return sign * rounded


@register_jitable
def round_to_step(value, step, mode=0, offset=0.0, factor=1.0):
    """Round ``(value - offset) * factor`` to a decimal quantity step.

    Modes are toward zero (0), away from zero (1), and nearest, ties to even (2).
    Nonnegative mode 0 never exceeds its input cap. Decimal-grid subtraction
    preserves target adjustments such as 0.3 - 0.2 before rounding. A zero
    step returns the exact decimal expression without quantization.
    """
    if not np.isfinite(value):
        return value
    # Whole-number coefficients/products within 2**53 are exact in binary64.
    # Keep ordinary lot rounding native; larger coefficients and subtraction
    # use exact integer ratios in Python, including from the compiled engine.
    if step > 0.0 and mode != 2 and offset == 0.0 and factor == 1.0 and value >= 0.0:
        scale = 1.0
        coefficient = np.rint(step)
        while coefficient / scale != step and scale < 1e15:
            scale *= 10.0
            coefficient = np.rint(step * scale)
        units = value / step
        if (coefficient > 0.0 and coefficient / scale == step
                and np.isfinite(units) and units + 2.0 <= 2.0**53 / coefficient):
            count = np.floor(units)
            rounded = (count * coefficient) / scale
            if rounded > value:
                count -= 1.0
                rounded = (count * coefficient) / scale
            following = ((count + 1.0) * coefficient) / scale
            if following <= value:
                rounded = following
                count += 1.0
            if mode == 1 and rounded < value:
                return ((count + 1.0) * coefficient) / scale
            return rounded
    with objmode(result="float64"):
        result = _round_exact(value, step, mode, offset, factor)
    return result


@register_jitable
def part_lots(total, fraction, step):
    """W2-0b M5: the shares a part exit leg (``fraction`` below 1 of ``total``) sells: the product rounded to 1e-9
    (``rint``, ties to even), then floored to whole lots of ``step``. One rule on both cores (Rust
    ``part_leg_shares``), their exported order rows and live (``scheduled_exits``); without a step the product
    stays as it is."""
    value = total * fraction
    if step <= 0.0 or not np.isfinite(value):
        return value
    return round_to_step(np.rint(value * 1e9) / 1e9, step)


# A share amount below this fraction of its order (or of the position it is cut from) is a float
# artifact, e.g. the cash left over after a fill that spent all of it, not a trade.
DUST_FRACTION = 1e-9


@register_jitable
def drop_dust(quantity, reference):
    """``quantity``, or zero when it is below ``DUST_FRACTION`` of ``reference`` in size."""
    return 0.0 if abs(quantity) < DUST_FRACTION * abs(reference) else quantity


@register_jitable
def round_approved_delta(projected, delta, step):
    """Round an existing target delta without rebuilding and subtracting a target.

    A full closing leg may be off-grid; only its reversal's opening leg rounds.
    """
    if projected * delta < 0.0 and abs(delta) >= abs(projected):
        opening = round_to_step(delta, step, 0, -projected)
        return float(round_to_step(opening, 0.0, 0, projected))
    return float(round_to_step(delta, step))
