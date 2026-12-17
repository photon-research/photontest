"""Neutral shared strategy base for modern ranking and indicator semantics.

This module isolates the portfolio-style ranking fields and indicator surface
that are still required by Photon and AdvancedStrategy without depending on the
legacy portfolio engine wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Union


from .enhanced_strategy import EnhancedStrategy
from .order_timing import normalize_order_exec, normalize_order_tif
from .reduce import validate_strategy_reduce

ALLOCATION_BASES = ("combined", "own", "start")


@dataclass
class StrategyBase(EnhancedStrategy):
    """Shared modern strategy fields used by Photon-style compiled strategies."""

    position_mode: str = "orders"
    max_positions: int = 5
    # RealTest-style MaxSetups: maximum number of entry orders ("setups") that can be staged.
    # When None, engines may treat this as equal to max_positions (RT default).
    max_setups: Optional[Union[int, str]] = None
    setup_score: Optional[str] = None
    setup_skip: Optional[str] = None
    entry_skip: Optional[str] = None
    # PhotonTest extension: a resting entry of a coarser-clock strategy re-checks EntrySkip on every
    # test-clock bar (values at the previous bar's close) and is cancelled when it holds.
    entry_skip_each_bar: bool = field(default=False, kw_only=True)
    entry_trade_value: Optional[str] = field(default=None, kw_only=True)
    exit_trade_value: Optional[str] = field(default=None, kw_only=True)
    exclude_from_core_pnl: bool = False
    # Declared alongside their sibling above because the compiler reads all four the same
    # way, with getattr on the strategy handed to it. `run_backtest` reconstructs strategies
    # and the reconstruction carries only declared fields, so while these were merely
    # assignable attributes, setting one succeeded and was then silently discarded -- a
    # tracker ran as an ordinary strategy, a non-default allocation was ignored, or a symbol
    # scope widened, with nothing reported to the caller.
    is_tracker: bool = False
    allocation: float = 0.0
    symbols: Optional[List[str]] = None
    strategy_score: float = 0.0
    max_per_turn: Optional[int] = None
    reduce: bool | float | str = False
    # Photon-native pure category matrix and per-strategy occupancy cap. None is
    # unlimited; zero is an explicit cap that rejects every nonzero category.
    category: Optional[str] = None
    max_same_cat: Optional[int] = None
    allow_pyramid: bool = False
    max_pyramid: int = 0
    # Named-session selection is transport-only until the P6 resolver is wired
    # into clock preparation. Keep it keyword-only to preserve constructors.
    session: Optional[str] = field(default=None, kw_only=True)
    # RealTest Allocation formulas: S.Alloc is the account (``combined``), the strategy's
    # own equity (``own``) or its fixed start (``start``) times ``allocation_scale``. None
    # keeps RealTest's default (the account, or the sleeve with an allocation).
    allocation_basis: Optional[str] = field(default=None, kw_only=True)
    allocation_scale: float = field(default=1.0, kw_only=True)
    realtest_compounded: Optional[bool] = field(default=None, kw_only=True)
    realtest_drawdown_compounded: Optional[bool] = field(default=None, kw_only=True)
    # Explicit order lifetimes are authoring/runtime metadata.  Keep these
    # keyword-only so adding them does not change positional constructors.
    entry_order_tif: Optional[str] = field(default=None, kw_only=True)
    exit_limit_tif: Optional[str] = field(default=None, kw_only=True)
    exit_stop_tif: Optional[str] = field(default=None, kw_only=True)
    # DECISIONS 196: an IBKR execution algo for the market and limit entries, {"algo", "params"}.
    # Live only (PhotonOMS); the backtest fills those entries as their base type. Unset, it is left
    # out of state_digest, so a strategy without exec digests as before (checkpoint identity).
    exec: Optional[dict] = field(default=None, kw_only=True, metadata={"digest_omit_none": True})

    def __post_init__(self):
        super().__post_init__()
        self.exec = normalize_order_exec(self.exec, entry_stop=self.entry_stop, entry_time=self.entry_time)
        self.reduce = validate_strategy_reduce(self.reduce)
        self.position_mode = str(self.position_mode or "orders").strip().lower()
        if self.position_mode not in {"orders", "target"}:
            raise ValueError("position_mode must be 'orders' or 'target'")
        if self.symbols is not None:
            raw_symbols = (
                [self.symbols]
                if isinstance(self.symbols, str)
                else list(self.symbols)
            )
            self.symbols = [str(symbol) for symbol in raw_symbols] or None
        if self.session is not None:
            self.session = str(self.session).strip()
            if not self.session:
                raise ValueError("session must be a non-empty named-session reference")
        self.entry_order_tif = normalize_order_tif(
            self.entry_order_tif, field_name="entry_order_tif"
        )
        self.exit_limit_tif = normalize_order_tif(
            self.exit_limit_tif, field_name="exit_limit_tif"
        )
        self.exit_stop_tif = normalize_order_tif(
            self.exit_stop_tif, field_name="exit_stop_tif"
        )
        if self.allocation_basis is not None:
            self.allocation_basis = str(self.allocation_basis).strip().lower()
            if self.allocation_basis not in ALLOCATION_BASES:
                raise ValueError(
                    "allocation_basis must be None, 'combined', 'own' or 'start'"
                )
        self.allocation_scale = float(self.allocation_scale)
        if not math.isfinite(self.allocation_scale) or self.allocation_scale <= 0.0:
            raise ValueError("allocation_scale must be finite and positive")
        if self.max_positions < 0:
            raise ValueError("max_positions must be nonnegative")
        if self.setup_score is None:
            self.setup_score = "1"
