"""Momentum strategy — long when C > MA(20) and ROC(5) > 0.

Multi-instrument. Uses indicator_requests() for auto-computation.
Exit after 10 bars or when close drops below MA.
Score entries by ROC (higher momentum = higher priority).

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
import numpy as np
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


class MomentumPython(PythonStrategy):
    """Long momentum: buy above MA with positive ROC, exit on MA cross or timeout."""
    name = "momentum_python"
    side = "long"
    max_positions = 5
    qty_type = "percent"
    quantity = 0.2

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        """Charge the 1 bp per-fill equity discovery assumption."""
        return fill_price * 0.0001

    def indicator_requests(self) -> list[str]:
        return ["ma_20", "roc_5"]

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        C = cache.C
        ma_20 = cache.extra_matrices["ma_20"]
        roc_5 = cache.extra_matrices["roc_5"]
        D, N = C.shape
        signals = np.zeros((D, N), dtype=bool)
        # prev-bar semantics: signal on bar r uses data from bar r-1
        for r in range(1, D):
            signals[r] = (C[r - 1] > ma_20[r - 1]) & (roc_5[r - 1] > 0)
        return signals

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        roc_5 = cache.extra_matrices["roc_5"]
        D, N = cache.C.shape
        scores = np.full((D, N), -np.inf, dtype=np.float32)
        for r in range(1, D):
            scores[r] = roc_5[r - 1]
        return scores

    def evaluate_exit(self, bar: int, symbol_idx: int, fill_price: float,
                      bars_held: int, arrays: dict[str, np.ndarray]) -> bool:
        if bars_held >= 10:
            return True
        c = arrays["C"][bar]
        ma = arrays.get("ma_20")
        if ma is not None and c < ma[bar]:
            return True
        return False
