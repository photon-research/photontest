"""Strategy Protocol — the contract between any strategy and the engine.

Python strategies (PythonStrategy subclasses) satisfy this protocol through
structural subtyping and run on the engine (``engine.python_portfolio``): their
``compile_*`` matrices feed the compiled strategy and the per-bar hooks are called
by the engine's Python loop. DSL strategies wrapped in DSLStrategyAdapter do not
implement it: the protocol entry point unwraps them and runs them on the engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from photontest.shared_cache import SharedDataCache


@dataclass(frozen=True)
class PositionInfo:
    """Position snapshot exposed to callback context (P4, optional)."""

    symbol: str
    symbol_idx: int
    fill_price: float
    bars_held: int
    unrealized_pnl: float
    side: str


@dataclass(frozen=True)
class ProtocolBarContext:
    """Per-bar callback context for Python strategy hooks.

    Entry-phase callbacks (`on_quantity`, `on_entry`) use sentinel
    position fields when no position exists yet:
      - fill_price = 0.0
      - bars_held = 0
      - unrealized_pnl = 0.0
    """

    bar: int
    date: pd.Timestamp
    symbol_idx: int
    symbol: str
    side: str
    arrays: dict[str, np.ndarray]
    fill_price: float
    bars_held: int
    unrealized_pnl: float
    equity: float
    cash: float
    num_active_positions: int
    positions: list[PositionInfo] | None = None

    def prev(self, name: str, n: int = 1) -> float | None:
        """Return arrays[name][bar - n] as float, else None.

        Safe for missing keys, out-of-range indices, and non-numeric values.
        """
        if n <= 0:
            return None
        arr = self.arrays.get(name)
        if arr is None:
            return None
        idx = self.bar - n
        if idx < 0:
            return None
        try:
            v = arr[idx]
            f = float(v)
        except Exception:
            return None
        return f if np.isfinite(f) else None

    def window(self, name: str, n: int) -> np.ndarray:
        """Return last *n* values of arrays[name] up to and including current bar.

        May return fewer than *n* values at the start of the series.
        Returns empty array if *name* is missing.
        """
        if n <= 0:
            return np.array([], dtype=np.float64)
        arr = self.arrays.get(name)
        if arr is None:
            return np.array([], dtype=np.float64)
        start = max(0, self.bar - n + 1)
        return arr[start:self.bar + 1]


@runtime_checkable
class StrategyProtocol(Protocol):
    """The formal interface every strategy must satisfy.

    Split into two method families:

    **Vectorised compilation** (``compile_*``)
        Produce dense D x N matrices from a SharedDataCache.  Called once
        before the bar loop.

    **Per-bar evaluation** (``evaluate_*``)
        Called inside the bar loop with position context.  Receive
        per-symbol 1-D arrays (shape ``(D,)``) so the implementer
        indexes by ``arrays["C"][bar]``, not ``arrays["C"][bar, col]``.
    """

    # --- Identity -----------------------------------------------------------
    @property
    def name(self) -> str: ...

    @property
    def side(self) -> str: ...

    @property
    def group(self) -> str | None: ...

    # --- Portfolio parameters -----------------------------------------------
    @property
    def max_positions(self) -> int: ...

    @property
    def max_setups(self) -> int | str | None: ...

    @property
    def qty_type(self) -> str: ...

    @property
    def quantity(self) -> float: ...

    # --- Vectorised compilation (D x N matrices) ----------------------------
    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        """Return D x N boolean matrix of entry signals."""
        ...

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        """Return D x N float matrix of setup scores (-inf = no score)."""
        ...

    def compile_entry_limits(self, cache: SharedDataCache) -> np.ndarray | None:
        """Return D x N float matrix of entry limit prices, or None."""
        ...

    def compile_entry_stops(self, cache: SharedDataCache) -> np.ndarray | None:
        """Return D x N float matrix of entry stop prices, or None."""
        ...

    # --- Per-bar evaluation (position context) ------------------------------
    def evaluate_exit(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> bool:
        """Should we exit this position on this bar?"""
        ...

    def evaluate_exit_stop(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> float | None:
        """Stop loss price for this bar, or None."""
        ...

    def evaluate_exit_limit(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> float | None:
        """Profit target price for this bar, or None."""
        ...

    def evaluate_quantity(
        self,
        bar: int,
        symbol_idx: int,
        arrays: dict[str, np.ndarray],
    ) -> float | None:
        """Dynamic quantity for this entry, or None for static quantity."""
        ...

    def evaluate_slippage(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> float | None:
        """Slippage amount for this fill, or None."""
        ...
