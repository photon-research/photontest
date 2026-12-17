"""Short mean-reversion strategy — multi-instrument, exercises P2 context hooks.

Short side: sell when RSI > 75 (overbought), cover when RSI drops below 45
or after 5 bars. Uses on_exit(ctx) and on_exit_stop(ctx) context hooks.
Uses ctx.positions to limit total exposure.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
import numpy as np
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


class ShortMeanRevPython(PythonStrategy):
    """Short mean-reversion: sell overbought, cover on RSI drop or timeout."""
    name = "short_meanrev"
    side = "short"
    max_positions = 3
    qty_type = "percent"
    quantity = 0.2

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        """Charge the 1 bp per-fill equity discovery assumption."""
        return fill_price * 0.0001

    def indicator_requests(self) -> list[str]:
        return ["rsi_14", "ma_20"]

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        C = cache.C
        rsi_14 = cache.extra_matrices["rsi_14"]
        ma_20 = cache.extra_matrices["ma_20"]
        D, N = C.shape
        signals = np.zeros((D, N), dtype=bool)
        for r in range(1, D):
            # short entry: overbought AND above MA (extended move)
            signals[r] = (rsi_14[r - 1] > 75) & (C[r - 1] > ma_20[r - 1])
        return signals

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        rsi_14 = cache.extra_matrices["rsi_14"]
        D, N = cache.C.shape
        scores = np.full((D, N), -np.inf, dtype=np.float32)
        for r in range(1, D):
            scores[r] = rsi_14[r - 1]  # higher RSI = more overbought = higher priority
        return scores

    def on_exit(self, ctx) -> bool:
        """Cover when RSI drops below 45 or after 5 bars."""
        if ctx.bars_held >= 5:
            return True
        rsi = ctx.arrays.get("rsi_14")
        if rsi is not None and rsi[ctx.bar] < 45:
            return True
        return False

    def on_exit_stop(self, ctx) -> float | None:
        """5% stop loss above entry (short side)."""
        return ctx.fill_price * 1.05
