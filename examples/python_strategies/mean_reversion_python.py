"""Mean reversion strategy — buy when RSI < 30 and C < MA(20).

Multi-instrument. Uses indicator_requests() for auto-computation.
Exit when RSI > 60 or after 5 bars. 8% stop loss.
Score by inverse RSI (lower RSI = more oversold = higher priority).

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
import numpy as np
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


class MeanReversionPython(PythonStrategy):
    """Mean reversion: buy oversold (RSI < 30), exit on RSI recovery or timeout."""
    name = "mean_reversion_python"
    side = "long"
    max_positions = 3
    qty_type = "percent"
    quantity = 0.25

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
            signals[r] = (rsi_14[r - 1] < 30) & (C[r - 1] < ma_20[r - 1])
        return signals

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        rsi_14 = cache.extra_matrices["rsi_14"]
        D, N = cache.C.shape
        scores = np.full((D, N), -np.inf, dtype=np.float32)
        for r in range(1, D):
            scores[r] = -rsi_14[r - 1]
        return scores

    def evaluate_exit(self, bar: int, symbol_idx: int, fill_price: float,
                      bars_held: int, arrays: dict[str, np.ndarray]) -> bool:
        if bars_held >= 5:
            return True
        rsi = arrays.get("rsi_14")
        if rsi is not None and rsi[bar] > 60:
            return True
        return False

    def evaluate_exit_stop(self, bar: int, symbol_idx: int, fill_price: float,
                           bars_held: int, arrays: dict[str, np.ndarray]) -> float | None:
        return fill_price * 0.92
