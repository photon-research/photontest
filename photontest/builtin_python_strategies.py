"""Small installed examples for the explicit trusted-local Python registry."""
from __future__ import annotations

import numpy as np

from .python_strategy import PythonParameter, PythonStrategy


class MovingAveragePythonStrategy(PythonStrategy):
    """Deterministic example: enter above an MA and exit below it."""

    strategy_id = "photontest.example.moving_average"
    strategy_version = "1"
    warmup_bars = 20
    checkpoint_safe = True
    parameter_schema = {
        "lookback": PythonParameter(int, 20, minimum=2, maximum=500, description="MA bars"),
    }

    def __init__(self, **parameters) -> None:
        super().__init__(**parameters)
        self.warmup_bars = self.lookback

    def indicator_requests(self) -> list[str]:
        return [f"ma_{self.lookback}"]

    def compile_entries(self, cache) -> np.ndarray:
        return cache.C > cache.extra_matrices[f"ma_{self.lookback}"]

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays) -> bool:
        return bool(arrays["C"][bar] < arrays[f"ma_{self.lookback}"][bar])
