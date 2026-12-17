"""Cash affordability of a commission-bearing entry at its execution price."""

import numpy as np
from numba.extending import register_jitable

from photontest.step_rounding import drop_dust, round_to_step


@register_jitable
def cash_clip_with_fee(shares, cash, price, point_value, step, minimum, quote, context):
    """Return an affordable quantity and the commission quoted for that quantity.

    The requested size has already failed. Check the nearest smaller lots
    first, then bracket the boundary. A discontinuous formula can make the
    search conservative, but every returned fill has passed its own cash check.
    """
    high = shares
    for _ in range(8 if step > 0.0 else 0):
        candidate = round_to_step(np.nextafter(high, 0.0), step)
        if candidate <= 0.0 or candidate < minimum:
            return 0.0, 0.0
        fee = quote(candidate, context)
        if cash - candidate * price * point_value >= fee:
            return candidate, fee
        high = candidate

    low, fee_at_low = 0.0, 0.0
    for _ in range(54):
        candidate = low + (high - low) * 0.5
        if step > 0.0:
            candidate = round_to_step(candidate, step)
        if candidate <= low or candidate >= high:
            break
        fee = quote(candidate, context)
        if cash - candidate * price * point_value >= fee:
            low, fee_at_low = candidate, fee
        else:
            high = candidate
    if low < minimum or drop_dust(low, shares) == 0.0:
        return 0.0, 0.0
    return low, fee_at_low
