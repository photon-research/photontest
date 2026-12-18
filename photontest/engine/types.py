"""Photon engine shared types — dataclasses for compiled strategies, portfolios, and simulation state.

Invariants / gotchas:
- Exit slots are mutually exclusive: strategy provides *either* a precomputed matrix
  *or* a compiled AST (`FlatExpr`) for each exit type (XOR).
- `entry_time` is stored as the normalized runtime mode on `CompiledStrategy`.
    In RealTest-compatible modes the compiler resolves omitted values to the
    canonical defaults (`next_open` for market-only entries, `intraday` for
    stop/limit entries) so the driver sees one authoritative timing contract.
- Per-family exit timing is stored as normalized strings on `CompiledStrategy` so
    the driver can apply market-data bar context separately from runtime exit
    state (`bars_held`, `exit_num`, `fill_qty`, cash/equity).
- Entry-side `limit_extra` is a precomputed matrix in price points per share and
    only affects intraday limit-touch inference; it does not alter stored limit prices.
- `FlatExpr` arrays are immutable runtime inputs; keep dtypes stable for Numba kernels.
- `SimulationState` is intentionally mutable: arrays are allocated once and reused per bar.
- Python hooks may gate entry signals per bar via `SimulationState.hook_entry_enable` (S,N) bool.
- E.1: `exit_qty_ast` returns fraction 0..1 — partial exit when < 1.0.
- E.4: `is_tracker=True` means no cash/equity impact — positions are tracked for analytics only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from photontest.expr_ast import Expr

from . import codes
from .strategy_clock import ClockRows
RT_GROUP_CAP_FIELDS = (
    "max_positions",
    "max_new_positions",
    "max_invested",
    "max_long_invested",
    "max_short_invested",
    "max_long_exposure",
    "max_short_exposure",
    "min_net_exposure",
    "max_net_exposure",
    "max_gross_exposure",
)
# StatsGroup caps that may be formulas evaluated once per bar (a PhotonTest extension).
FORMULA_GROUP_CAPS = frozenset({"max_positions", "max_gross_exposure", "max_net_exposure", "min_net_exposure"})
RT_GROUP_CAP_INDEX = {
    name: index for index, name in enumerate(RT_GROUP_CAP_FIELDS)
}

RT_BOUNDED_GROUP_CAP_FIELDS = (
    "max_net_invested", "min_net_invested", "max_new_exposure", "max_new_invested",
    "min_free_cash", "max_symbol_exposure", "max_category_exposure", "max_category_invested",
)
RT_BOUNDED_GROUP_CAP_INDEX = {
    name: index for index, name in enumerate(RT_BOUNDED_GROUP_CAP_FIELDS)
}


SETUP_SKIP_EVAL_MODE_NONE = 0
SETUP_SKIP_EVAL_MODE_SYMBOL_INVARIANT = 1
SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT = 2


@dataclass(frozen=True, slots=True)
class CoarseExecutionBindings:
    """Known coarse-source events aligned to the primary execution rows.

    Price arrays are D x K, where K contains only symbols without primary-source
    observations. They are execution bindings, not formula matrices.
    """

    symbol_indices: np.ndarray  # (K,) columns in the compiled portfolio
    open_prices: np.ndarray  # (D,K), finite only at known session opens
    high_prices: np.ndarray  # (D,K), finite only at modeled range events
    low_prices: np.ndarray  # (D,K), finite only at modeled range events
    close_prices: np.ndarray  # (D,K), finite only at known session closes
    open_eligible: np.ndarray  # (D,K) bool
    range_eligible: np.ndarray  # (D,K) bool
    close_eligible: np.ndarray  # (D,K) bool
    period_complete: np.ndarray  # (D,K) bool
    source_lifetime: np.ndarray  # (D,K) bool
    initial_marks: np.ndarray  # (K,) previous completed close, NaN when unavailable
    event_only_rows: np.ndarray  # (D,) phase markers inserted inside source gaps
    tracker_only_event_rows: np.ndarray  # (D,) event rows only tracker-owned symbols need
    volumes: np.ndarray | None = None  # (D,K) the Daily bar's volume on its session's rows (volume gate)


@dataclass(frozen=True, slots=True)
class FlatExpr:
    node_ops: np.ndarray
    node_values: np.ndarray
    node_children: np.ndarray
    node_matrix_ids: np.ndarray
    n_nodes: int

    def __post_init__(self) -> None:
        n = int(self.n_nodes)
        if self.node_ops.dtype != np.int8:
            raise TypeError(f"FlatExpr.node_ops must be np.int8, got {self.node_ops.dtype}")
        if self.node_values.dtype != np.float64:
            raise TypeError(f"FlatExpr.node_values must be np.float64, got {self.node_values.dtype}")
        if self.node_children.dtype != np.int32:
            raise TypeError(f"FlatExpr.node_children must be np.int32, got {self.node_children.dtype}")
        if self.node_matrix_ids.dtype != np.int32:
            raise TypeError(f"FlatExpr.node_matrix_ids must be np.int32, got {self.node_matrix_ids.dtype}")
        if self.node_children.ndim != 2 or self.node_children.shape[1] != 2:
            raise ValueError(f"FlatExpr.node_children must have shape (n,2), got {self.node_children.shape}")
        if len(self.node_ops) != n:
            raise ValueError(f"FlatExpr.node_ops length {len(self.node_ops)} != n_nodes {n}")
        if len(self.node_values) != n:
            raise ValueError(f"FlatExpr.node_values length {len(self.node_values)} != n_nodes {n}")
        if len(self.node_children) != n:
            raise ValueError(f"FlatExpr.node_children length {len(self.node_children)} != n_nodes {n}")
        if len(self.node_matrix_ids) != n:
            raise ValueError(f"FlatExpr.node_matrix_ids length {len(self.node_matrix_ids)} != n_nodes {n}")

    def has_symbol_lookups(self) -> bool:
        """Return True when the expression reads symbol-indexed matrix data."""
        for op in self.node_ops:
            op_i = int(op)
            if op_i == codes.OP_LOOKUP or op_i == codes.OP_LOOKUP_OFFSET:
                return True
        return False

    def is_symbol_invariant(self) -> bool:
        """Return True when evaluation does not depend on the current symbol index."""
        return not self.has_symbol_lookups()


def validate_exit_slots(matrix: Any, ast: Any) -> bool:
    """Return True iff exactly one of (matrix, ast) is provided."""
    return (matrix is None) ^ (ast is None)


@dataclass(slots=True)
class PackedSignalRows:
    """One bit per strategy/bar/symbol, with explicit mutable row access."""

    bits: np.ndarray  # (S,D,ceil(N/8)) uint8, big-endian bit order
    n_symbols: int

    @classmethod
    def empty(cls, strategies: int, bars: int, symbols: int) -> PackedSignalRows:
        return cls(np.zeros((strategies, bars, (symbols + 7) // 8), np.uint8), symbols)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.bits.shape[0], self.bits.shape[1], self.n_symbols)

    @property
    def nbytes(self) -> int:
        return self.bits.nbytes

    def at(self, si: int, t: int, j: int) -> bool:
        if not 0 <= j < self.n_symbols:
            raise IndexError("signal symbol index out of bounds")
        return bool(self.bits[si, t, j >> 3] & (1 << (7 - (j & 7))))

    def row(self, si: int, t: int) -> np.ndarray:
        return np.unpackbits(
            self.bits[si, t], count=self.n_symbols, bitorder="big"
        ).view(np.bool_)

    def bar(self, t: int) -> np.ndarray:
        return np.unpackbits(
            self.bits[:, t], axis=-1, count=self.n_symbols, bitorder="big"
        ).view(np.bool_)

    def strategy(self, si: int) -> np.ndarray:
        return np.unpackbits(
            self.bits[si], axis=-1, count=self.n_symbols, bitorder="big"
        ).view(np.bool_)

    def set_at(self, si: int, t: int, j: int, value: bool) -> None:
        if not 0 <= j < self.n_symbols:
            raise IndexError("signal symbol index out of bounds")
        mask = np.uint8(1 << (7 - (j & 7)))
        if value:
            self.bits[si, t, j >> 3] |= mask
        else:
            self.bits[si, t, j >> 3] &= np.bitwise_not(mask)

    def set_row(self, si: int, t: int, value: np.ndarray | bool) -> None:
        if np.isscalar(value):
            self.bits[si, t].fill(0xFF if bool(value) else 0)
            if value and self.n_symbols % 8:
                self.bits[si, t, -1] &= np.uint8(
                    (0xFF << (8 - self.n_symbols % 8)) & 0xFF
                )
            return
        row = np.asarray(value, dtype=np.bool_)
        if row.shape != (self.n_symbols,):
            raise ValueError("signal row has wrong symbol count")
        self.bits[si, t] = np.packbits(row, bitorder="big")

    def set_strategy(self, si: int, value: np.ndarray) -> None:
        matrix = np.asarray(value, dtype=np.bool_)
        if matrix.shape != self.shape[1:]:
            raise ValueError("strategy signals have wrong shape")
        self.bits[si] = np.packbits(matrix, axis=-1, bitorder="big")

    def copy(self) -> PackedSignalRows:
        return PackedSignalRows(self.bits.copy(), self.n_symbols)

    def dense(self) -> np.ndarray:
        return np.unpackbits(
            self.bits, axis=-1, count=self.n_symbols, bitorder="big"
        ).view(np.bool_)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        dense = self.dense()
        return np.asarray(dense, dtype=dtype) if dtype is not None else dense

    def __getitem__(self, si: int) -> np.ndarray:
        """Materialize one strategy for inspection outside the simulation loop."""
        return self.strategy(si)


@dataclass(slots=True)
class PackedSignalStrategyView:
    """Inspection view for CompiledStrategy.entry_signals."""

    owner: PackedSignalRows
    strategy_index: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.owner.shape[1:]

    @property
    def ndim(self) -> int:
        return 2

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.bool_)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        dense = self.owner.strategy(self.strategy_index)
        return np.asarray(dense, dtype=dtype) if dtype is not None else dense

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and len(key) == 2 and all(
            isinstance(index, (int, np.integer)) and index >= 0 for index in key
        ):
            return self.owner.at(self.strategy_index, int(key[0]), int(key[1]))
        return self.owner.strategy(self.strategy_index)[key]


@dataclass(slots=True)
class ScoreRows:
    """Float64 score rows with an execution-bar index for each strategy."""

    rows: list[np.ndarray]  # each (stored rows,N) float64
    bar_to_row: np.ndarray  # (S,D) int32; -1 means an absent score row
    n_symbols: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.rows), self.bar_to_row.shape[1], self.n_symbols)

    @property
    def nbytes(self) -> int:
        return self.bar_to_row.nbytes + sum(row.nbytes for row in self.rows)

    def at(self, si: int, t: int, j: int) -> float:
        row = int(self.bar_to_row[si, t])
        return float(self.rows[si][row, j]) if row >= 0 else -np.inf

    def bar(self, t: int, out: np.ndarray | None = None) -> np.ndarray:
        if out is None:
            out = np.empty((len(self.rows), 1, self.n_symbols), dtype=np.float64)
        out.fill(-np.inf)
        for si, rows in enumerate(self.rows):
            row = int(self.bar_to_row[si, t])
            if row >= 0:
                out[si, 0] = rows[row]
        return out

    def set_at(self, si: int, t: int, j: int, value: float) -> None:
        row = int(self.bar_to_row[si, t])
        if row >= 0:
            self.rows[si][row, j] = value
        elif value != -np.inf:
            raise ValueError("cannot write a score to an absent row")

    def set_row(self, si: int, t: int, value: np.ndarray | float) -> None:
        row = int(self.bar_to_row[si, t])
        if row >= 0:
            self.rows[si][row] = value
        elif not bool(np.all(np.asarray(value) == -np.inf)):
            raise ValueError("cannot write scores to an absent row")

    def copy(self) -> ScoreRows:
        return ScoreRows(
            [row.copy() for row in self.rows], self.bar_to_row.copy(), self.n_symbols
        )

    def dense(self) -> np.ndarray:
        """Explicitly reconstruct the full score plane for inspection/tests."""
        dense = np.full(self.shape, -np.inf, dtype=np.float64)
        for si, rows in enumerate(self.rows):
            present = self.bar_to_row[si] >= 0
            dense[si, present] = rows[self.bar_to_row[si, present]]
        return dense


@dataclass(slots=True)
class ScheduledRows:
    """Scheduled values retained only at execution rows."""

    rows: np.ndarray  # (stored rows,N) float64
    bar_to_row: np.ndarray  # (D,) int32; -1 means no stored row
    missing_row: np.ndarray  # (N,) read-only NaNs

    @property
    def shape(self) -> tuple[int, int]:
        return (self.bar_to_row.size, self.rows.shape[1])

    @property
    def dtype(self) -> np.dtype:
        return self.rows.dtype

    @property
    def nbytes(self) -> int:
        return self.rows.nbytes + self.bar_to_row.nbytes + self.missing_row.nbytes

    def bar(self, t: int) -> np.ndarray:
        row = int(self.bar_to_row[t])
        return self.rows[row] if row >= 0 else self.missing_row

    def at(self, t: int, j: int) -> float:
        return float(self.bar(t)[j])

    def __getitem__(self, key: int | tuple[int, int]) -> np.ndarray | float:
        if isinstance(key, tuple):
            t, j = key
            return self.at(t, j)
        return self.bar(key)

    def dense(self) -> np.ndarray:
        """Explicitly reconstruct the full value plane for inspection/tests."""
        dense = np.full(self.shape, np.nan, dtype=np.float64)
        present = self.bar_to_row >= 0
        dense[present] = self.rows[self.bar_to_row[present]]
        return dense


PriceRows = ScheduledRows


@dataclass(slots=True)
class CompiledStrategy:
    name: str
    side: int  # 1=long, -1=short
    max_positions: int
    max_setups: int | None  # RT MaxSetups staging cap (int or computed via max_setups_ast)
    max_setups_ast: FlatExpr | None
    max_setups_fallback_ast: Any | None
    qty_type: str
    quantity: float
    qty_price: str | None
    qty_round: float | None
    qty_round_matrix: np.ndarray | ScheduledRows | None
    price_round: float | None
    price_round_matrix: np.ndarray | None
    allow_missing_bar: bool | None
    allow_no_volume: bool | None
    quantity_matrix: np.ndarray | ScheduledRows | None  # logical (D,N) float
    quantity_ast: FlatExpr | None
    quantity_fallback_ast: Any | None
    entry_setup_fallback_ast: Any | None
    entry_setup_static_gate: np.ndarray | ClockRows | None
    setup_score_fallback_ast: Any | None
    entry_signals: np.ndarray | PackedSignalStrategyView  # logical (D,N) bool
    setup_scores: np.ndarray  # (stored rows,N) float64; use setup_score_bar_to_row for execution bars
    setup_skip_matrix: np.ndarray | None  # (D,N) bool (True => skip candidate)
    setup_skip_ast: FlatExpr | None
    setup_skip_fallback_ast: Any | None
    entry_limit: np.ndarray | ScheduledRows | None  # logical (D,N) float
    entry_stop: np.ndarray | ScheduledRows | None  # logical (D,N) float
    limit_extra: np.ndarray | None  # (D,N) float; intraday limit excursion in price points
    exit_limit_matrix: np.ndarray | None  # (D,N) float
    exit_limit_ast: FlatExpr | None
    exit_limit_fallback_ast: Any | None
    exit_stop_matrix: np.ndarray | None  # (D,N) float
    exit_stop_ast: FlatExpr | None
    exit_stop_fallback_ast: Any | None
    exit_rule_matrix: np.ndarray | None  # (D,N) bool
    exit_rule_ast: FlatExpr | None
    exit_rule_fallback_ast: Any | None
    entry_time: str | None = None
    execution_symbol_mask: np.ndarray | None = None  # (N,) trade scope; formulas retain the full panel
    has_entry_price_order: bool = False
    # 8b B: an intrabar (limit/stop) entry whose resting ExitStop/ExitLimit/ExitQty reads more than bar data and its
    # own position: its attached exit reads the opening account with its own fill (driver _set_intrabar_levels)
    attached_levels_read_account: bool = False
    exit_time: str | None = None
    exit_limit_time: str | None = None
    exit_stop_time: str | None = None
    extern_deps: list[int] = field(default_factory=list)  # strategy indices required for Extern() gating
    # A.1b: per-strategy slippage AST + mode
    slippage_ast: FlatExpr | None = None
    slippage_mode: str = "price"  # "bps" or "price"
    route_slip_asts: tuple = ()  # Open, close, limit, stop; empty when unused.
    ignore_dividends: bool = False
    owner_fees_in_out: np.ndarray | None = None
    # CashList: dated deposits (+) and withdrawals (-) of the owner's equity; cash, not P&L.
    owner_cash_in_out: np.ndarray | None = None
    # R-a commission formula: signed account-currency amount for one fill; negative values
    # are credits. The AST is compiled once and evaluated at the _commission_for chokepoint.
    futures_margin_ast: FlatExpr | Expr | None = None
    roll_cost_ast: FlatExpr | Expr | None = None
    commission_ast: FlatExpr | None = None
    commission_lifetime_sum_ast: FlatExpr | None = None
    # R2/S-D.1: per-strategy commission scalars. `None` means "inherit the global option",
    # which is deliberately distinct from `0.0` meaning "override the global to zero" — a
    # strategy that sets only the fixed charge must not silently lose the global rate.
    commission_fixed: float | None = None  # account currency per fill
    commission_rate: float | None = None  # bps of notional, both sides
    entry_commission_rate: float | None = None  # bps, overrides commission_rate on entry
    exit_commission_rate: float | None = None  # bps, overrides commission_rate on exit
    # A.6: entry skip AST (gate at fill time, distinct from setup_skip)
    entry_trade_value_ast: Any | None = None
    exit_trade_value_ast: Any | None = None
    entry_skip_ast: FlatExpr | None = None
    entry_skip_fallback_ast: Any | None = None
    # EntrySkipEachBar: re-check EntrySkip (test clock) on every bar a resting entry waits.
    entry_skip_each_bar: bool = False
    # E.1: partial exit quantity AST (fraction 0..1, evaluated when exit rule fires)
    exit_qty_ast: FlatExpr | Expr | None = None
    # E.2: per-exit-type partial qty ASTs (override exit_qty_ast for stop/limit)
    exit_stop_qty_ast: FlatExpr | Expr | None = None
    exit_limit_qty_ast: FlatExpr | Expr | None = None
    # E.3: allow pyramiding (add to existing positions)
    allow_pyramid: bool = False
    max_pyramid: int = 0
    # E.4: tracker strategy (no fills, just signals/analytics)
    is_tracker: bool = False
    # D.1: per-strategy allocation weight (0.0 = auto equal split)
    allocation: float = 0.0
    # RealTest Allocation formula: S.Alloc basis (None default, combined, own, start) x scale
    allocation_basis: str | None = None
    allocation_scale: float = 1.0
    realtest_compounded: bool | None = None
    realtest_drawdown_compounded: bool | None = None
    # C.2: StrategyScore for cross-strategy priority ordering (higher = first pick)
    strategy_score: float = 0.0
    strategy_score_ast: FlatExpr | None = None
    # C.4: MaxPerTurn — max entries per strategy per allocation turn
    max_per_turn: int = 1_000_000
    # R-b: Reduce is a per-strategy integrated allocator control.
    reduce: bool | float = False
    reduce_ast: FlatExpr | Expr | None = None
    # H.1: EntryScore — post-allocation fill ordering (higher fills first)
    entry_score_matrix: np.ndarray | None = None  # (D,N) float
    entry_score_ast: FlatExpr | None = None
    # H.2: QtyFinal — post-allocation absolute share count replacement
    qty_final_ast: FlatExpr | None = None
    # FF-2: a QtyFinal form FlatExpr cannot hold (qty_final_ast is then a placeholder)
    qty_final_fallback_ast: Any | None = None
    exclude_from_core_pnl: bool = False
    setup_skip_eval_mode: int = SETUP_SKIP_EVAL_MODE_NONE
    setup_skip_allocator_guards: tuple[str, ...] = ()
    bar_size: str = "daily"
    decision_mask: np.ndarray | None = None  # (D,) or heterogeneous (D,N) bool
    daily_setup_matrix: np.ndarray | None = None  # (D,N) destination-session entry gate
    execution_source_rows: np.ndarray | None = None  # (D,) or (D,N) source decision rows
    entry_source_rows: np.ndarray | None = None  # legacy entry routing without changing the strategy clock
    # The compiler's shift_entry_context: entry formulas read the bar before the entry
    # bar. None (hand-built portfolios): derived from entry_time and the run options.
    entry_context_shifted: bool | None = None
    next_open_source_rows: np.ndarray | None = None  # (D,) or (D,N) NextOpen source rows
    next_close_source_rows: np.ndarray | None = None  # (D,) or (D,N) NextClose source rows
    # (D,) a coarse clock's decision rows -> their period's first row, -1 elsewhere
    period_close_start_rows: np.ndarray | None = None
    owner_period_index: np.ndarray | None = None  # heterogeneous (D,N) owner periods
    order_expiry_rows: np.ndarray | None = None  # heterogeneous (D,N) owner expiry rows
    day_session_index: np.ndarray | None = None  # (D,) or (D,N) logical session owner
    day_order_expiry_rows: np.ndarray | None = None  # (D,) or (D,N) Day expiry rows
    entry_order_tif: str | None = None
    exit_stop_tif: str | None = None
    exit_limit_tif: str | None = None
    bars_per_year: float | None = None
    bars_per_quarter: float | None = None
    bars_per_month: float | None = None
    bars_per_week: float | None = None
    category_values: np.ndarray | None = None  # (D,N) int64; None disables category caps
    max_same_category: int | None = None  # None is unlimited; zero is a real cap
    position_mode: str = "orders"
    setup_score_bar_to_row: np.ndarray | None = None  # (D,) index into setup_scores; -1 is absent
    # Decision-time fields that read the book (strategy_numbers.reads_book): evaluated on the book at the
    # formula bar's close, on the loop path.
    book_read_fields: frozenset = frozenset()


@dataclass(slots=True)
class CompiledPortfolio:
    strategies: list[CompiledStrategy]
    matrices: dict[str, np.ndarray]  # includes OHLCV, indicators, library, is_in_universe, and reserved internal selector matrices
    initial_capital: float
    start_idx: int
    entry_signals_packed: PackedSignalRows  # logical (S,D,N) bool
    setup_scores_packed: ScoreRows  # logical (S,D,N) float64
    setup_skip_packed: np.ndarray  # (S,D,N) bool
    limit_extra_packed: np.ndarray  # (S,D,N) float (NaN where none)
    sides: np.ndarray  # (S,) int
    stats_group_members: np.ndarray | None = None  # (G,S) bool
    stats_group_names: tuple[str, ...] = ()
    stats_group_max_entries: tuple[Any, ...] = ()
    # Per group: (member index, runtime AST) of a MaxNewPos formula, or None.
    stats_group_max_new_rules: tuple[Any, ...] = ()
    # (group index, cap name, owner strategy, rule): caps given as formulas (FORMULA_GROUP_CAPS), per bar
    stats_group_cap_rules: tuple[Any, ...] = ()
    stats_group_max_same_symbol: np.ndarray | None = None  # (G,) int32
    extern_deps_ids: np.ndarray | None = None  # (S,K) int32; -1 padded
    extern_deps_counts: np.ndarray | None = None  # (S,) int32
    bar_dates: Any | None = None
    session_ids: np.ndarray | None = None  # (D,) int64 calendar SessionId per row (F2: Day entry orders)
    execution_bar_starts: Any | None = None
    execution_bar_ends: Any | None = None
    execution_source_timeframe: str | None = None
    symbols: Any | None = None
    matrix_metadata: dict[str, Any] | None = None
    strategy_objs: list[Any] = field(default_factory=list)  # original (duck-typed) strategy objects
    # R-c integrated StatsGroup caps. The cap columns are defined by the compiler and are
    # deliberately separate from the legacy MaxSameSym arrays above.
    stats_group_cap_members: np.ndarray | None = None  # (G,S) bool
    stats_group_cap_values: np.ndarray | None = None  # (G,len(RT_GROUP_CAP_FIELDS)) float64
    stats_group_bounded_cap_values: np.ndarray | None = None  # optional (G,8); absent for existing caps
    strategy_clock_plans: tuple[Any, ...] | None = None
    category_values_packed: np.ndarray | None = None  # (U,D,N) float64 unique matrices
    category_matrix_ids: np.ndarray | None = None  # (S,) int32; -1 uncategorized
    category_caps: np.ndarray | None = None  # (S,) int64; -1 means unlimited
    stats_group_max_same_category: np.ndarray | None = None  # (G,) int64; -1 unlimited
    beta_calculation: Any | None = None
    test_clock_plan: Any | None = None
    coarse_execution_bindings: CoarseExecutionBindings | None = None
    rt_source_settlement_rows: np.ndarray | None = None  # (S,N) int32; -1 means global end
    bar_label: str | None = None  # the bars' edge: the bar_label option, else the data's attrs


@dataclass(slots=True)
class SimulationState:
    active: np.ndarray  # (S,N) bool
    pend_next_open_exits: np.ndarray  # (S,N) bool
    pend_next_open_exit_qty_pct: np.ndarray  # (S,N) float
    pend_entry: np.ndarray  # (S,N) bool
    pend_entry_age: np.ndarray  # (S,N) int32
    pend_entry_stop_px: np.ndarray  # (S,N) float (NaN if none)
    pend_entry_limit_px: np.ndarray  # (S,N) float (NaN if none)
    pend_entry_limit_extra: np.ndarray  # (S,N) float (NaN if none)
    pend_entry_shares: np.ndarray  # (S,N) float – pre-computed shares for pending orders
    pend_entry_unfilled_qty: np.ndarray  # (S,N) float – P1-C1b signed remainder carried across bars (0 unless spill)
    pend_exit_drain: np.ndarray  # (S,N) fraction of the remaining position still owed on a volume-capped exit
    hook_entry_enable: np.ndarray  # (S,N) bool (per-bar gate; reset True at bar start)
    shares: np.ndarray  # (S,N) float
    fill_price: np.ndarray  # (S,N) float (formula-visible)
    fill_price_exec: np.ndarray  # (S,N) float (accounting)
    bars_held: np.ndarray  # (S,N) int
    high_since_entry: np.ndarray  # (S,N) float
    low_since_entry: np.ndarray  # (S,N) float
    close_high_since_entry: np.ndarray  # (S,N) float
    close_low_since_entry: np.ndarray  # (S,N) float
    entry_bar_idx: np.ndarray  # (S,N) int
    exited_this_bar: np.ndarray  # (S,N) bool
    exited_any_this_bar: np.ndarray  # (N,) bool
    was_active_prev_close: np.ndarray  # (S,N) bool
    entry_fill_qty: np.ndarray  # (S,N) float — original shares at entry time
    exit_num: np.ndarray  # (S,N) int32 — count of partial exits for current position
    trade_mae: np.ndarray | None  # (S,N) float — running worst PnL % during trade (None when disabled)
    trade_mfe: np.ndarray | None  # (S,N) float — running best PnL % during trade (None when disabled)
    cash: np.ndarray  # (1,) float
    cash_strat: np.ndarray | None  # (S,) float (per-strategy buckets when shared_cash=False)
    equity_curves: np.ndarray  # (D,S+1) float
    strategy_net_equity_curves: np.ndarray  # (D,S) float, reporting attribution net of direct costs
    trades: list[list[dict[str, Any]]]
    exposure_notional: np.ndarray | None = None  # (D,S,2) closing long/short dollars
    prev_exit_stop: np.ndarray | None = None
    prev_exit_limit: np.ndarray | None = None
    prev_exit_stop_row: np.ndarray | None = None
    prev_exit_limit_row: np.ndarray | None = None
    strategy_initial_capital: np.ndarray | None = None  # (S,) before any first-bar economics
    allocator_trace: list[dict[str, Any]] | None = None
    # P2-C3 fill latency: dedicated deferred-market-entry queue (separate from pend_entry). Defaulted
    # (None) so the single state-factory passes them while no other construction breaks; only read
    # when fill_latency_bars > 0.
    latent_entry: np.ndarray | None = None        # (S,N) bool — slot holds a deferred market order
    latent_entry_age: np.ndarray | None = None     # (S,N) int32 — bars since creation (init 1, +1/bar)
    latent_entry_shares: np.ndarray | None = None  # (S,N) float — frozen shares at signal bar
    latent_signal_bar: np.ndarray | None = None    # (S,N) int32 — signal bar (trace/recon)
    latent_entry_qref: np.ndarray | None = None    # (S,N) float — QtyPrice order-price reference at signal
    latent_entry_missed: np.ndarray | None = None  # (S,N) bool — the slot waits for an open that is not a
    # named missed_open row (missed_entry_window_rows), not for a fill-latency window
    # P5 Slice A pyramiding: per-position add tracking (always allocated + zero-init by the driver;
    # only ever MUTATED when has_pyramid, so byte-inert when off). pyramid_level = count of adds beyond
    # the base position (0 = base only); pyramid_best_px = the ratcheting best entry across all levels
    # (highest fill for long, lowest for short) used as the pyramid trailing-stop reference.
    pyramid_level: np.ndarray | None = None        # (S,N) int32
    pyramid_best_px: np.ndarray | None = None      # (S,N) float64
    # interest components only (financing or balances_v1); None without an interest model (FUND-10)
    ledger_component_totals: dict[str, float] | None = None
    maintenance_decisions: list[Any] | None = None
    maintenance_exit_pending: np.ndarray | None = None
    maintenance_exit_attempts: np.ndarray | None = None
    maintenance_terminal_status: str | None = None
    entry_category: np.ndarray | None = None  # (S,N) frozen category for pending/open occupant
    account_ledger_events: tuple[Any, ...] | None = None
    account_ledger_evidence_hash: str | None = None
    target_state: Any | None = None
    beta_exposure_series: list[dict[str, Any]] | None = None
    beta_constraint_counts: dict[str, int] | None = None
    # Runtime warning payloads emitted by the bar loop and the post-loop block,
    # in order, so a resumed run can re-emit those of the bars it skips.
    runtime_warnings: list[dict[str, Any]] | None = None
    symbol_data_endings: list[dict[str, Any]] | None = None
    core_path: str | None = None  # "core" when the compiled core ran the bars, else why not
    # A3c: (bar, strategy, symbol) of each entry refused for a NaN or infinite Quantity
    nonfinite_quantity_events: list[tuple[int, int, int]] | None = None


__all__ = [
    "FlatExpr",
    "validate_exit_slots",
    "CompiledStrategy",
    "CompiledPortfolio",
    "PackedSignalRows",
    "PackedSignalStrategyView",
    "ScoreRows",
    "CoarseExecutionBindings",
    "SimulationState",
]
