"""Adaptive breakout strategy — single-instrument, exercises P4 features.

Uses on_entry(ctx) for adaptive per-bar entry decisions:
  - Only enters when 5-bar window shows an uptrend (each close > prev close).
  - Uses ctx.prev(), ctx.window(), ctx.positions.
Exit via on_exit(ctx): exit when price drops below entry by 3% or after 15 bars.
Single position at a time.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
import numpy as np
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


class AdaptiveBreakoutPython(PythonStrategy):
    """Single-instrument breakout using on_entry/on_exit context callbacks."""
    name = "adaptive_breakout"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.95

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        """Charge the 1 bp per-fill equity discovery assumption."""
        return fill_price * 0.0001

    def indicator_requests(self) -> list[str]:
        return ["atr_14"]

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def on_entry(self, ctx) -> bool:
        """Enter when 5-bar window of closes is monotonically rising (breakout)."""
        if ctx.bar < 5:
            return False
        if ctx.num_active_positions >= 1:
            return False
        window = ctx.window("C", 5)
        if len(window) < 5:
            return False
        # monotonically rising = each close > previous close
        return bool(np.all(np.diff(window) > 0))

    def on_exit(self, ctx) -> bool:
        """Exit on 3% drawdown from entry or after 15 bars."""
        if ctx.bars_held >= 15:
            return True
        if ctx.fill_price > 0 and ctx.arrays["C"][ctx.bar] < ctx.fill_price * 0.97:
            return True
        return False

    def on_exit_stop(self, ctx) -> float | None:
        """Trailing stop at 2x ATR below current close."""
        atr = ctx.arrays.get("atr_14")
        if atr is None:
            return None
        atr_val = atr[ctx.bar]
        if not np.isfinite(atr_val) or atr_val <= 0:
            return None
        return float(ctx.arrays["C"][ctx.bar] - 2.0 * atr_val)
