from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from photontest.engine.types import SimulationState

ComputeFillPriceFn = Callable[..., float]


def finite_trace_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _symbol_name(symbols: Sequence[str], symbol_index: int) -> str:
    if 0 <= int(symbol_index) < len(symbols):
        return symbols[int(symbol_index)]
    return f"SYM{int(symbol_index)}"


def build_position_trace_detail(
    *,
    strategy_names: Sequence[str],
    symbols: Sequence[str],
    sides: np.ndarray,
    state: SimulationState,
    strategy_index: int,
    symbol_index: int,
) -> dict[str, Any]:
    return {
        "strategy": strategy_names[int(strategy_index)],
        "strategy_index": int(strategy_index),
        "symbol": _symbol_name(symbols, int(symbol_index)),
        "symbol_index": int(symbol_index),
        "side": int(sides[int(strategy_index)]),
        "entry_bar_index": int(state.entry_bar_idx[int(strategy_index), int(symbol_index)]),
        "bars_held": int(state.bars_held[int(strategy_index), int(symbol_index)]),
        "shares": finite_trace_float(state.shares[int(strategy_index), int(symbol_index)]),
        "fill_price": finite_trace_float(state.fill_price[int(strategy_index), int(symbol_index)]),
    }


def build_pending_entry_price_trace_basis(
    *,
    state: SimulationState,
    sides: np.ndarray,
    strategy_index: int,
    symbol_index: int,
    compute_fill_price: ComputeFillPriceFn,
) -> dict[str, Any]:
    limit_px = finite_trace_float(state.pend_entry_limit_px[int(strategy_index), int(symbol_index)])
    stop_px = finite_trace_float(state.pend_entry_stop_px[int(strategy_index), int(symbol_index)])
    if limit_px is not None:
        order_type = "stop_limit" if stop_px is not None else "limit"
        raw_px = float(limit_px)
    elif stop_px is not None:
        order_type = "stop"
        raw_px = float(stop_px)
    else:
        return {}
    side = int(sides[int(strategy_index)])
    exec_px = compute_fill_price(
        raw_px,
        side,
        True,
        int(strategy_index),
        int(symbol_index),
        fill_price_context_=raw_px,
        fill_type_="limit" if limit_px is not None else "stop",
        shares_context_=abs(float(state.pend_entry_shares[int(strategy_index), int(symbol_index)])),
    )
    out: dict[str, Any] = {
        "pending_entry_order_type": order_type,
        "pending_raw_entry_price": finite_trace_float(raw_px),
        "pending_entry_pricein_basis": finite_trace_float(exec_px),
    }
    if np.isfinite(exec_px):
        out["pending_entry_slippage_delta"] = finite_trace_float(float(exec_px) - float(raw_px))
        if raw_px != 0.0:
            out["pending_entry_slippage_bps"] = finite_trace_float(
                (float(exec_px) - float(raw_px)) / float(raw_px) * 10000.0
            )
    return out


def build_pending_trace_detail(
    *,
    strategy_names: Sequence[str],
    symbols: Sequence[str],
    sides: np.ndarray,
    state: SimulationState,
    pend_entry_priority: np.ndarray,
    bar_dates: Sequence[Any] | None,
    compute_fill_price: ComputeFillPriceFn,
    strategy_index: int,
    symbol_index: int,
) -> dict[str, Any]:
    priority = int(pend_entry_priority[int(strategy_index), int(symbol_index)])
    created_bar_index = int(priority // 1_000_000) if priority >= 0 else -1
    creation_sequence = int(priority % 1_000_000) if priority >= 0 else -1
    created_date_key = None
    bar_dates_len: int | None = None
    if bar_dates is not None and hasattr(bar_dates, "__len__"):
        try:
            bar_dates_len = int(len(bar_dates))
        except TypeError:
            bar_dates_len = None
    if bar_dates_len is not None and created_bar_index >= 0 and created_bar_index < bar_dates_len:
        created_date_key = str(bar_dates[created_bar_index])
    detail = {
        "strategy": strategy_names[int(strategy_index)],
        "strategy_index": int(strategy_index),
        "symbol": _symbol_name(symbols, int(symbol_index)),
        "symbol_index": int(symbol_index),
        "side": int(sides[int(strategy_index)]),
        "pending_age": int(state.pend_entry_age[int(strategy_index), int(symbol_index)]),
        "pending_creation_priority": priority,
        "pending_created_bar_index": created_bar_index,
        "pending_creation_sequence": creation_sequence,
        "pending_created_date_key": created_date_key,
        "pending_stop_price": finite_trace_float(state.pend_entry_stop_px[int(strategy_index), int(symbol_index)]),
        "pending_limit_price": finite_trace_float(state.pend_entry_limit_px[int(strategy_index), int(symbol_index)]),
        "pending_limit_extra": finite_trace_float(state.pend_entry_limit_extra[int(strategy_index), int(symbol_index)]),
        "pending_shares": finite_trace_float(state.pend_entry_shares[int(strategy_index), int(symbol_index)]),
    }
    detail.update(
        build_pending_entry_price_trace_basis(
            state=state,
            sides=sides,
            strategy_index=int(strategy_index),
            symbol_index=int(symbol_index),
            compute_fill_price=compute_fill_price,
        )
    )
    return detail
