"""Quantity and account math shared by loop and compiled target execution."""
import math
import numpy as np
from numba import types
from numba.extending import overload
from photontest.step_rounding import round_to_step


def symbol_point_value(point_value, symbol_index):
    if isinstance(point_value, tuple):
        scalar, values = point_value
        return float(values[symbol_index]) if values is not None else float(scalar)
    return float(point_value[symbol_index]) if isinstance(point_value, np.ndarray) else float(point_value)


def point_value_term(term, point_values, symbol_index):
    return term if point_values is None else term * point_values[symbol_index]


@overload(point_value_term)
def _point_value_term_overload(term, point_values, symbol_index):
    if isinstance(point_values, types.NoneType):
        return lambda term, point_values, symbol_index: term
    return lambda term, point_values, symbol_index: term * point_values[symbol_index]


def point_value_is_vector(point_value):
    return isinstance(point_value, np.ndarray)


@overload(point_value_is_vector)
def _point_value_is_vector_overload(point_value):
    if isinstance(point_value, types.Array):
        return lambda point_value: True
    return lambda point_value: False


@overload(symbol_point_value)
def _symbol_point_value_overload(point_value, symbol_index):
    if isinstance(point_value, types.BaseTuple):
        if isinstance(point_value.types[1], types.NoneType):
            return lambda point_value, symbol_index: point_value[0]
        return lambda point_value, symbol_index: point_value[1][symbol_index]
    if isinstance(point_value, types.Array):
        return lambda point_value, symbol_index: point_value[symbol_index]
    return lambda point_value, symbol_index: point_value



def scaled_target_increase(held, requested, factor, lot):
    """Keep the closing leg; scale and floor only the increasing leg."""
    if factor == 1.0:
        return requested
    closing = min(abs(held), abs(requested)) if held * requested < 0.0 else 0.0
    opening = round_to_step(abs(requested), lot, 0, closing, factor)
    return math.copysign(round_to_step(opening, 0.0, 0, -closing), requested)


def target_fill_fits(cash, held, net, valuation, execution, commission, point_value,
                     min_free_cash, leverage):
    """Check the whole boundary at its quoted prices, after all decreasing legs.

    Leverage grants the existing equity-based long buying power. Fees and
    adverse fills reduce that equity and therefore the available borrowing.
    """
    marks = 0.0
    long_value = 0.0
    for j in range(len(net)):
        pv = symbol_point_value(point_value, j)
        if net[j] != 0.0:
            cash -= (net[j] * execution[j]) * pv + commission[j]
        value = ((held[j] + net[j]) * valuation[j]) * pv
        if math.isfinite(value):
            marks += value
            long_value += max(value, 0.0)
    equity = cash + marks
    floor = min_free_cash - max(equity, 0.0) * (leverage - 1.0)
    return cash >= floor and (leverage == 1.0 or long_value <= max(equity, 0.0) * leverage)


def target_fill_cash(cash, net, execution, commission, point_value):
    """Cash after the quoted fills and their costs (a StatsGroup MinFreeCash floor reads it)."""
    for j in range(len(net)):
        if net[j] != 0.0:
            cash -= (net[j] * execution[j]) * symbol_point_value(point_value, j) + commission[j]
    return cash


def target_fill_equity(cash, held, net, valuation, execution, commission, point_value):
    """Equity at carried boundary marks after the quoted fills and their costs."""
    for j in range(len(net)):
        pv = symbol_point_value(point_value, j)
        if net[j] != 0.0:
            cash -= (net[j] * execution[j]) * pv + commission[j]
        value = ((held[j] + net[j]) * valuation[j]) * pv
        if math.isfinite(value):
            cash += value
    return cash


def target_value_cap_reason(long_value, short_value, before_long, before_short,
                            equity, before_equity, caps, weight):
    """Upper value limits; an inherited breach may hold or improve, never grow.

    caps: long/short/gross/net exposure, then total/long/short invested dollars.
    The returned index is shared by loop/core audit mappings.
    """
    after = (long_value, short_value, long_value + short_value,
             long_value - short_value, long_value + short_value, long_value, short_value)
    before = (before_long, before_short, before_long + before_short,
              before_long - before_short, before_long + before_short, before_long, before_short)
    reasons = (7, 8, 9, 10, 2, 3, 4)
    for k in range(7):
        limit = caps[k]
        prior_limit = limit
        if k < 4 and weight:
            limit *= max(equity, 0.0)
            prior_limit *= max(before_equity, 0.0)
        if math.isfinite(limit):
            # Compare excess, so fees cannot grant extra capacity to a carried breach.
            permitted = limit + max(0.0, before[k] - prior_limit)
            if after[k] > permitted + 1e-8:
                return reasons[k]
    return 0


def target_net_floor_breached(net_value, equity, before_net, before_equity,
                             minimum, weight, require_floor):
    """A floor can bound short adds above, or require sufficient long adds below.

    During upper search, an inherited deficit may improve but may not grow.
    The final candidate must meet the floor when it retains an opening portion.
    """
    if not math.isfinite(minimum):
        return False
    limit = minimum * max(equity, 0.0) if weight else minimum
    prior_limit = minimum * max(before_equity, 0.0) if weight else minimum
    floor = 0.0 if require_floor else min(0.0, before_net - prior_limit)
    return net_value - limit < floor - 1e-8
