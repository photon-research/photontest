"""Live-adapter leftovers of the retired legacy DSL compiler.

``CompiledStrategyFast`` is the dense-matrix strategy record the Python
protocol loops and the scheduled live allocator consume.
Backtests compile through Photon V3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd


@dataclass
class CompiledStrategyFast:
    name: str
    side: str
    max_positions: int
    max_setups: int | str | None
    qty_type: str
    quantity: float
    matrices: Dict[str, np.ndarray]
    symbols: list
    date_to_row: Dict[pd.Timestamp, int]
    symbol_to_col: Dict[str, int]
    all_dates: np.ndarray
    extern_deps: list | None = None
    qty_price: str | None = None
    qty_round: float | str | None = None
    price_round: float | str | None = None
    # Target-mode fields are inert defaults for the ordinary live allocator.
    position_mode: str = "orders"
    quantity_matrix: np.ndarray | None = None
    quantity_ast: Any | None = None
    allocation: float = 0.0
    strategy_score: float = 0.0
    max_per_turn: int | None = None
    entry_time: str | None = None
    # Entry formulas read the bar before the current row (the compiler's
    # shift_entry_context); the live allocator evaluates its runtime entry fields there.
    entry_context_shifted: bool = False
    # Per-row setup source of a carried entry (allow_missing_bar); None otherwise.
    entry_source_rows: np.ndarray | None = None
