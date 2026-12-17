"""Pure per-call sizing for the static Percent subset of RealTest allocation.

The caller supplies candidate-local raw values and a cash/equity snapshot. It
must admit only strategies whose sizing inputs stay fixed throughout this
allocator call. The allocator still owns ordering, caps, and state mutation.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from .target_execution import symbol_point_value, point_value_is_vector
from photontest.step_rounding import drop_dust, round_to_step

_EMPTY_FLOAT = np.empty((0, 0), dtype=np.float64)
_EMPTY_BOOL = np.empty((0, 0), dtype=np.bool_)


@njit(cache=True)
def _size_candidates(
    strategy_indices: np.ndarray,
    symbol_indices: np.ndarray,
    exec_prices: np.ndarray,
    stop_prices: np.ndarray,
    limit_prices: np.ndarray,
    order_bar_prices: np.ndarray,
    price_round_steps: np.ndarray,
    quantities: np.ndarray,
    qty_round_steps: np.ndarray,
    qty_round_explicit: np.ndarray,
    eligible_strategies: np.ndarray,
    equity_base: np.ndarray,
    cash_base: np.ndarray,
    sides: np.ndarray,
    global_round_mode: int,
    lot_size: float,
    qty_min: float,
    point_value: float,
    symbol_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = (eligible_strategies.size, symbol_count)
    anchors = np.full(shape, np.nan, dtype=np.float64)
    shares = np.full(shape, np.nan, dtype=np.float64)
    supported = np.zeros(shape, dtype=np.bool_)
    if not point_value_is_vector(point_value):
        pv = symbol_point_value(point_value, 0)
        if not (np.isfinite(pv) and pv > 0.0):
            return anchors, shares, supported
    if not (np.isfinite(lot_size) and lot_size >= 0.0 and np.isfinite(qty_min)):
        return anchors, shares, supported

    for k in range(strategy_indices.size):
        si = strategy_indices[k]
        j = symbol_indices[k]
        pv = symbol_point_value(point_value, j)
        if point_value_is_vector(point_value) and not (np.isfinite(pv) and pv > 0.0):
            continue
        if not eligible_strategies[si]:
            continue
        execution_price = exec_prices[j]
        step_price = price_round_steps[k]
        step_qty = qty_round_steps[k]
        eq = equity_base[si]
        cash = cash_base[si]
        if (
            not np.isfinite(execution_price)
            or execution_price <= 0.0
            or not np.isfinite(step_price)
            or step_price != 0.0
            or not np.isfinite(step_qty)
            or step_qty < 0.0
            or not np.isfinite(eq)
            or np.isnan(cash)
        ):
            continue

        # Zero PriceRound and zero directional rounding leave these raw prices
        # unchanged. The caller must reject nonzero directional rounding.
        anchor = limit_prices[k]
        if not np.isfinite(anchor):
            anchor = stop_prices[k]
        if not np.isfinite(anchor):
            anchor = order_bar_prices[k]
            if not (np.isfinite(anchor) and anchor > 0.0):
                anchor = execution_price
        if not (np.isfinite(anchor) and anchor > 0.0):
            continue

        q = quantities[k]
        if not np.isfinite(q):  # A3c: the caller's own sizing reports a NaN or infinite Quantity
            continue
        dollars = max(0.0, eq * q)
        sh = dollars / (anchor * pv)
        notional_exec = execution_price * pv
        if sides[si] > 0 and np.isfinite(cash):
            sh = drop_dust(min(sh, cash / notional_exec), sh)  # a cash leftover's float artifact is no trade

        step = lot_size if lot_size > 0.0 else step_qty
        if step > 0.0:
            before_round = sh
            mode = 0 if qty_round_explicit[k] else global_round_mode
            if mode == 1:
                sh = round_to_step(before_round, step, True)
            elif mode == 2:
                sh = round_to_step(before_round, step, 2)
            else:
                sh = round_to_step(before_round, step)
            if (
                mode in (1, 2)
                and sides[si] > 0
                and np.isfinite(cash)
                and sh * notional_exec > cash
            ):
                sh = round_to_step(before_round, step)
        if qty_min > 0.0 and sh < qty_min:
            sh = 0.0
        if not np.isfinite(sh):
            continue
        anchors[si, j] = anchor
        shares[si, j] = sh
        supported[si, j] = True
    return anchors, shares, supported


def size_static_percent_candidates(
    *,
    strategy_indices: np.ndarray,
    symbol_indices: np.ndarray,
    execution_prices: np.ndarray,
    stop_prices: np.ndarray,
    limit_prices: np.ndarray,
    order_bar_prices: np.ndarray,
    price_round_steps: np.ndarray,
    quantities: np.ndarray,
    qty_round_steps: np.ndarray,
    qty_round_explicit: np.ndarray,
    eligible_strategies: np.ndarray,
    equity_base: np.ndarray,
    cash_base: np.ndarray,
    sides: np.ndarray,
    global_round_mode: int,
    lot_size: float,
    qty_min: float,
    point_value: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(anchor, shares, supported)`` arrays indexed by ``[si, j]``.

    Each candidate input is a one-dimensional array in the same order as the
    candidate indices. ``qty_round_steps`` contains the strategy scalar step
    ahead of its matrix, or the matrix step, or the global step. Set the matching
    ``qty_round_explicit`` bit when a strategy scalar or matrix is configured;
    that forces floor mode even when the global mode is ceil or nearest. Invalid
    rounding inputs and nonzero PriceRound stay unsupported for scalar handling.

    ``cash_base`` is the effective scalar clip budget: the account cash copied
    to each strategy (separate-account sleeves included, CASH-9), or infinity
    when negative free cash is allowed. It must remain fixed until each candidate's
    sizing call; this helper is ineligible if fills or callbacks can change it.
    """
    if len(strategy_indices) == 0:
        return _EMPTY_FLOAT, _EMPTY_FLOAT, _EMPTY_BOOL
    symbol_count = int(np.asarray(execution_prices).size)
    return _size_candidates(
        np.asarray(strategy_indices, dtype=np.int32),
        np.asarray(symbol_indices, dtype=np.int32),
        np.asarray(execution_prices, dtype=np.float64),
        np.asarray(stop_prices, dtype=np.float64),
        np.asarray(limit_prices, dtype=np.float64),
        np.asarray(order_bar_prices, dtype=np.float64),
        np.asarray(price_round_steps, dtype=np.float64),
        np.asarray(quantities, dtype=np.float64),
        np.asarray(qty_round_steps, dtype=np.float64),
        np.asarray(qty_round_explicit, dtype=np.bool_),
        np.asarray(eligible_strategies, dtype=np.bool_),
        np.asarray(equity_base, dtype=np.float64),
        np.asarray(cash_base, dtype=np.float64),
        np.asarray(sides, dtype=np.int32),
        int(global_round_mode),
        float(lot_size),
        float(qty_min),
        point_value,
        symbol_count,
    )
