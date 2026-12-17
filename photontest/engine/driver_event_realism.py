"""Pure event-realism helpers for the Photon driver.

The driver still owns when event-realism is consulted. This module only
normalizes required matrices and applies the existing fill block/cost rules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from photontest.engine.exits import truthy


def resolve_event_realism_matrix(
    matrices: Mapping[str, object],
    name: str,
    *,
    expected_shape: tuple[int, int],
    required: bool,
) -> tuple[np.ndarray | None, str | None]:
    """Return an aligned float matrix or the driver's existing error text."""
    raw = matrices.get(name)
    if raw is None:
        return None, f"{name} missing" if bool(required) else None
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != tuple(expected_shape):
        return (
            None,
            (
                f"{name} shape {arr.shape} != {tuple(expected_shape)}"
                if bool(required)
                else None
            ),
        )
    return arr, None


def _runtime_symbol_name(runtime_symbols: Sequence[str], symbol_index: int) -> str:
    symbol_index = int(symbol_index)
    if 0 <= symbol_index < len(runtime_symbols):
        return str(runtime_symbols[symbol_index])
    return f"SYM{symbol_index}"


def event_realism_matrix_value(
    matrix: np.ndarray | None,
    name: str,
    *,
    bar_index: int,
    symbol_index: int,
    runtime_symbols: Sequence[str],
) -> float:
    if matrix is None:
        return 0.0
    value = float(matrix[int(bar_index), int(symbol_index)])
    if np.isfinite(value):
        return value
    symbol_name = _runtime_symbol_name(runtime_symbols, int(symbol_index))
    raise ValueError(
        f"event_realism requires finite {name} at bar {int(bar_index)} for symbol {symbol_name}"
    )


def event_realism_fill_block_reason(
    *,
    enabled: bool,
    halt_state: np.ndarray | None,
    luld_state: np.ndarray | None,
    can_short: np.ndarray | None,
    ssr_active: np.ndarray | None,
    bar_index: int,
    symbol_index: int,
    side: int,
    is_entry: bool,
    runtime_symbols: Sequence[str],
    volume_matrix: np.ndarray | None = None,
    participation_bps: float = 0.0,
) -> str | None:
    if not bool(enabled):
        return None
    if truthy(
        event_realism_matrix_value(
            halt_state,
            "HaltState",
            bar_index=int(bar_index),
            symbol_index=int(symbol_index),
            runtime_symbols=runtime_symbols,
        )
    ):
        return "halt_state_active"
    if truthy(
        event_realism_matrix_value(
            luld_state,
            "LuldState",
            bar_index=int(bar_index),
            symbol_index=int(symbol_index),
            runtime_symbols=runtime_symbols,
        )
    ):
        return "luld_state_active"
    if bool(is_entry) and int(side) < 0:
        if not truthy(
            event_realism_matrix_value(
                can_short,
                "CanShort",
                bar_index=int(bar_index),
                symbol_index=int(symbol_index),
                runtime_symbols=runtime_symbols,
            )
        ):
            return "cannot_short"
        if truthy(
            event_realism_matrix_value(
                ssr_active,
                "SsrActive",
                bar_index=int(bar_index),
                symbol_index=int(symbol_index),
                runtime_symbols=runtime_symbols,
            )
        ):
            return "ssr_active"
    # EVT-1: the participation cost needs the bar's volume; like RealTest, a zero or
    # NaN volume bar takes no fill (the order waits) instead of raising
    if float(participation_bps) > 0.0 and volume_matrix is not None:
        volume = float(volume_matrix[int(bar_index), int(symbol_index)])
        if not np.isfinite(volume) or volume <= 0.0:
            return "zero_volume"
    return None


def event_realism_extra_cost_bps(
    *,
    enabled: bool,
    spread_bps: np.ndarray | None,
    borrow_fee: np.ndarray | None,
    volume_matrix: np.ndarray,
    bar_index: int,
    symbol_index: int,
    side: int,
    is_entry: bool,
    shares_context: float,
    spread_slippage_factor: float,
    participation_bps: float,
    runtime_symbols: Sequence[str],
) -> float:
    if not bool(enabled):
        return 0.0

    extra_bps = 0.0
    spread_bps_value = max(
        0.0,
        event_realism_matrix_value(
            spread_bps,
            "SpreadBps",
            bar_index=int(bar_index),
            symbol_index=int(symbol_index),
            runtime_symbols=runtime_symbols,
        ),
    )
    if spread_bps_value > 0.0 and float(spread_slippage_factor) > 0.0:
        extra_bps += float(spread_bps_value * float(spread_slippage_factor))

    if float(participation_bps) > 0.0 and float(shares_context) > 0.0:
        # EVT-1: gated fills never reach here on a zero-volume bar (the fill block);
        # the forced closes and target fills that do pay no participation cost
        volume = float(volume_matrix[int(bar_index), int(symbol_index)])
        if np.isfinite(volume) and volume > 0.0:
            extra_bps += float(
                float(participation_bps) * (abs(float(shares_context)) / volume)
            )

    if bool(is_entry) and int(side) < 0:
        extra_bps += max(
            0.0,
            event_realism_matrix_value(
                borrow_fee,
                "BorrowFee",
                bar_index=int(bar_index),
                symbol_index=int(symbol_index),
                runtime_symbols=runtime_symbols,
            ),
        )
    return float(extra_bps)


__all__ = [
    "event_realism_extra_cost_bps",
    "event_realism_fill_block_reason",
    "event_realism_matrix_value",
    "resolve_event_realism_matrix",
]
