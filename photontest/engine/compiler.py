"""Photon compiler (Task 6/6b/6c: compiler + types-facing outputs).

This module provides two compilation modes for expression ASTs:

- Static compilation ("matrix"): precompute an expression over all bars/symbols
  into a 2D ndarray (D × N). This is appropriate when the expression depends
  only on time-series inputs (OHLCV, indicators, library matrices, etc.).

- Dynamic compilation ("ast"): lower an expression into a compact `FlatExpr`
  opcode tree that can be evaluated per-position/per-bar using runtime state
  (e.g. `bars_held`, `fill_price`, exposure/cash/equity runtime variables).

Invariants:
- `CompiledExpr.kind` is either "matrix" or "ast" and is consistent with which
  payload field is present (matrix XOR ast).
- `build_matrix_index()` uses stable ordering (sorted by name) for 2D matrices,
  so `FlatExpr` lookup IDs are deterministic across runs.
- `lower_indicator_calls()` rewrites a subset of indicator function calls into
  canonical variable names matching indicators_v2 naming (e.g. MA(C,20) → ma_20).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import contextvars
import dataclasses
import difflib
import logging
import re
import warnings
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Literal, Mapping

from functools import partial

import numpy as np
from numba import njit

from photontest.data_validation import ohlc_in_range_mask
from photontest.expr_ast import BinOp, Compare, CrossAgg, Expr, FuncCall, Number, Offset, String, UnaryOp, Variable, ast_to_string, walk
from photontest.engine.strategy_numbers import netpct_stddev_bars, reads_book
from photontest.expr_eval import ExpressionError, RowContext, eval_row, rust_core_only_message, scalar_unsupported_functions
from photontest.own_bars import own_rows_of
from photontest.expr_parser import parse_expression
from photontest.dsl_field_contract import REALTEST_RUNTIME_STATISTICS, REALTEST_RUNTIME_NAMES, REALTEST_STATISTIC_SERIES_NAMES, REALTEST_MULTI_GROUP_STATISTICS, REALTEST_GROUP_EQUITY_STATISTICS, STRATEGY_EXPRESSION_FIELDS, canonical_runtime_identifier, find_unsupported_runtime_identifiers, unsettled_current_period_message
from photontest.dsl_special_forms import special_form_issues
from photontest.normalize import normalize_expression
from photontest.reduce import validate_reduce
from photontest.order_timing import (
    build_next_close_source_rows,
    build_next_open_source_rows,
    decision_period_rows,
    build_missing_bar_source_rows,
    build_scheduled_entry_source_rows,
    build_scheduled_order_expiry_rows,
    build_scheduled_window_maps,
    normalize_exit_order_time,
    normalize_exit_rule_time,
    resolve_entry_time,
)
from photontest.realtest_trade_aliases import FORMULA_TRADE_ALIASES
from photontest.vars_substitute import apply_strategy_vars
from photontest.engine import codes
from photontest.engine.indicator_registry import INDICATOR_REGISTRY, ast_to_indicator_name
from photontest.engine.options import realtest_allocator_enforces_setup_skip_exposure_guards, realtest_bundle_active
from photontest.engine.session_risk import exits_at_an_open
from photontest.engine.setup_scheduler import SetupTask, current_scheduler, take_rows
from photontest.engine.strategy_clock import CALENDAR_BAR_SIZES, ClockRows, daily_grid_plans
from photontest.engine.types import (
    CoarseExecutionBindings,
    CompiledPortfolio,
    RT_GROUP_CAP_FIELDS,
    RT_GROUP_CAP_INDEX,
    FORMULA_GROUP_CAPS,
    RT_BOUNDED_GROUP_CAP_FIELDS,
    RT_BOUNDED_GROUP_CAP_INDEX,
    CompiledStrategy,
    FlatExpr,
    PackedSignalRows,
    PackedSignalStrategyView,
    ScheduledRows,
    ScoreRows,
    SETUP_SKIP_EVAL_MODE_NONE,
    SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT,
    SETUP_SKIP_EVAL_MODE_SYMBOL_INVARIANT,
    validate_exit_slots,
)

CompiledKind = Literal["matrix", "ast"]


def _expression_error_with_context(
    exc: ExpressionError,
    *,
    strategy_name: str,
    field_name: str,
    matrices: dict[str, Any],
) -> ExpressionError:
    original = str(exc)
    suffix = ""
    unknown = re.search(r"Unknown (?:function|variable) ['\"]([^'\"]+)['\"]", original)
    if unknown:
        known = {
            **{str(name).lower(): str(name).upper() for name in INDICATOR_REGISTRY},
            **{str(name).lower(): str(name) for name in matrices},
            **{str(name).lower(): str(name) for name in _RUNTIME_VAR_TO_OPCODE},
        }
        matches = difflib.get_close_matches(unknown.group(1).lower(), known, n=1)
        if matches:
            suffix = f" Did you mean '{known[matches[0]]}'?"
    return ExpressionError(
        f"In strategy '{strategy_name}', field '{field_name}': {original}{suffix}"
    )


@dataclass(frozen=True, slots=True)
class CompiledExpr:
    kind: CompiledKind
    matrix: np.ndarray | None = None
    ast: FlatExpr | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("matrix", "ast"):
            raise ValueError(f"Invalid kind: {self.kind!r}")
        if self.kind == "matrix":
            if self.matrix is None or self.ast is not None:
                raise ValueError("CompiledExpr(kind='matrix') requires matrix and forbids ast")
        if self.kind == "ast":
            if self.ast is None or self.matrix is not None:
                raise ValueError("CompiledExpr(kind='ast') requires ast and forbids matrix")


def build_matrix_index(matrices: dict[str, Any]) -> dict[str, int]:
    """Stable (name-sorted) index for numeric and boolean 2D matrices."""
    names = _sorted_2d_matrix_names(matrices)
    idx = {name: i for i, name in enumerate(names)}
    # Case-insensitive fallback: imported matrix keys can use mixed case while
    # the expression parser normalizes names to lowercase.
    # Spellings holding one array are one matrix. Spellings holding different arrays are
    # ambiguous, as in core: -1 makes flatten_expr refuse a reference to them.
    first: dict[str, str] = {}
    ambiguous: set[str] = set()
    for name, i in list(idx.items()):
        low = name.lower()
        if matrices[first.setdefault(low, name)] is not matrices[name]:
            ambiguous.add(low)
        idx.setdefault(low, i)
    for low in ambiguous:
        idx[low] = -1
    return idx


def _infer_dn(matrices: dict[str, Any]) -> tuple[int, int]:
    for v in (matrices or {}).values():
        if isinstance(v, np.ndarray) and v.ndim == 2:
            d, n = v.shape
            return int(d), int(n)
    raise ValueError("No 2D matrices available to infer (D,N)")


def _gather_scheduled_rows(
    values: np.ndarray | ClockRows,
    source_rows: np.ndarray,
    *,
    fill_value: Any,
) -> np.ndarray:
    """Place decision-row values on their scheduled execution rows.

    Row blocks are setup tasks; each writes only its own rows of the output."""
    if source_rows.ndim not in (1, 2) or (source_rows.ndim == 2 and source_rows.shape != values.shape):
        raise ValueError("scheduled source rows must be (D,) or match the (D,N) values")
    out = (np.empty(values.shape, dtype=values.dtype)
           if isinstance(values, ClockRows) else np.empty_like(values))
    scheduler = current_scheduler()
    scheduler.run([
        SetupTask(
            partial(_gather_scheduled_row_block, values, source_rows, fill_value, out, block),
            nbytes=2 * out[block].nbytes,
        )
        for block in scheduler.column_blocks(values.shape[0])
    ])
    return out


def _gather_scheduled_row_block(
    values: np.ndarray | ClockRows, source_rows: np.ndarray, fill_value: Any, out: np.ndarray, block: slice,
) -> None:
    if source_rows.ndim == 2:
        if isinstance(values, ClockRows):
            start, stop, step = block.indices(len(source_rows))
            if (step == 1 and out.dtype == np.float64
                    and isinstance(fill_value, (float, int, np.floating, np.integer))):
                _gather_clock_rows_per_symbol(
                    values.values, values.bar_to_row, source_rows, np.float64(fill_value), out, start, stop,
                )
                return
            rows = source_rows[block]
            target = out[block]
            np.copyto(target, fill_value, casting="unsafe")
            valid = rows >= 0
            columns = np.broadcast_to(np.arange(rows.shape[1]), rows.shape)
            target[valid] = values[rows[valid], columns[valid]]
            return
        _gather_scheduled_rows_per_symbol(values, source_rows, fill_value, out, block.start, block.stop)
        return
    target = out[block]
    np.copyto(target, fill_value, casting="unsafe")  # as np.full_like fills
    sources = source_rows[block]
    execution_rows = np.flatnonzero(sources >= 0)
    if execution_rows.size:
        target[execution_rows] = values[sources[execution_rows]]


def _rows_float64(matrix: Any, rows: np.ndarray) -> np.ndarray:
    """``np.array(matrix[rows], dtype=np.float64, copy=True)`` for a 1-D row index,
    gathered in row blocks (setup tasks)."""
    if not isinstance(matrix, np.ndarray):
        return np.array(matrix[rows], dtype=np.float64, copy=True)
    gathered = take_rows(matrix, rows)
    return gathered if gathered.dtype == np.float64 else gathered.astype(np.float64)


def _gather_symbol_rows(matrix: Any, sources: np.ndarray, out: np.ndarray, block: slice) -> None:
    """``out`` rows ``block``: each symbol's value at its own source row, NaN without one."""
    start, stop, step = block.indices(len(sources))
    if step == 1 and out.dtype == np.float64 and isinstance(matrix, ClockRows):
        _gather_clock_rows_per_symbol(matrix.values, matrix.bar_to_row, sources, np.nan, out, start, stop)
        return
    if step == 1 and out.dtype == np.float64 and isinstance(matrix, np.ndarray) and matrix.dtype.kind in "biuf":
        _gather_scheduled_rows_per_symbol(matrix, sources, np.nan, out, start, stop)
        return
    rows = sources[block]
    target = out[block]
    target[...] = np.nan
    valid = rows >= 0
    if bool(np.any(valid)):
        columns = np.broadcast_to(np.arange(rows.shape[1]), rows.shape)
        target[valid] = matrix[rows[valid], columns[valid]]


def _clock_variable(ast: Expr, matrices: dict[str, Any], runtime_vars: Iterable[str]) -> ClockRows | None:
    """A bare clock variable can stay compact until a pure row gather.

    Operators still go through compile_static on their full dense inputs.
    Match the vector evaluator's exact-name then case-insensitive lookup.
    """
    if not isinstance(ast, Variable) or ast.name.lower() in {"nan", "inf", "true", "false"}:
        return None
    if classify_expression(ast, runtime_vars) != "matrix":
        return None
    names = {name: value for name, value in matrices.items() if _is_runtime_matrix(value)}
    value = names.get(ast.name)
    if value is None:
        value = {name.lower(): value for name, value in names.items()}.get(ast.name.lower())
    return value if isinstance(value, ClockRows) else None


@njit(cache=True, nogil=True)
def _gather_scheduled_rows_per_symbol(
    values: np.ndarray, source_rows: np.ndarray, fill_value: Any, out: np.ndarray, start: int, stop: int,
) -> None:
    """Fuse per-symbol source lookup and missing-row fill into one pass over rows start..stop."""
    d, n = values.shape
    for t in range(start, stop):
        for j in range(n):
            source = source_rows[t, j]
            if source >= d:
                raise IndexError("scheduled source row is out of bounds")
            out[t, j] = values[source, j] if source >= 0 else fill_value


@njit(cache=True, nogil=True)
def _gather_clock_rows_per_symbol(
    values: np.ndarray, bar_to_row: np.ndarray, source_rows: np.ndarray, fill_value: float, out: np.ndarray,
    start: int, stop: int,
) -> None:
    """``_gather_scheduled_rows_per_symbol`` reading a compact ClockRows (values, bar_to_row) as float64."""
    d = bar_to_row.shape[0]
    for t in range(start, stop):
        for j in range(out.shape[1]):
            source = source_rows[t, j]
            if source >= d:
                raise IndexError("scheduled source row is out of bounds")
            out[t, j] = np.float64(values[bar_to_row[source], j]) if source >= 0 else fill_value


@njit(cache=True, nogil=True)
def _nonzero_finite(values: np.ndarray, out: np.ndarray) -> None:
    for i in range(values.shape[0]):
        value = np.float64(values[i])
        out[i] = np.isfinite(value) and value != 0.0


def _is_runtime_matrix(value: Any) -> bool:
    return bool(
        isinstance(value, (np.ndarray, ClockRows))
        and len(value.shape) == 2
        and (
            np.issubdtype(value.dtype, np.number)
            or np.issubdtype(value.dtype, np.bool_)
        )
    )


def _sorted_2d_matrix_names(matrices: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for key, value in (matrices or {}).items():
        if _is_runtime_matrix(value):
            names.append(str(key))
    names.sort()
    return names


def _matrix_is_row_broadcast(arr: np.ndarray) -> bool:
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        return False
    if arr.shape[1] <= 1:
        return True
    first_col = arr[:, :1]
    if np.issubdtype(arr.dtype, np.floating):
        return bool(np.all((arr == first_col) | (np.isnan(arr) & np.isnan(first_col))))
    return bool(np.all(arr == first_col))


def classify_setup_skip_eval_mode(flat: FlatExpr | None, matrices: dict[str, Any]) -> int:
    """Classify a compiled SetupSkip AST as symbol-invariant or symbol-dependent."""

    if flat is None:
        return SETUP_SKIP_EVAL_MODE_NONE
    matrix_names = _sorted_2d_matrix_names(matrices)
    row_broadcast_cache: dict[int, bool] = {}
    for op, matrix_id in zip(flat.node_ops, flat.node_matrix_ids):
        if int(op) not in {codes.OP_LOOKUP, codes.OP_LOOKUP_OFFSET}:
            continue
        mid = int(matrix_id)
        if mid < 0 or mid >= len(matrix_names):
            return SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT
        cached = row_broadcast_cache.get(mid)
        if cached is None:
            arr = matrices.get(matrix_names[mid])
            if isinstance(arr, np.ndarray):
                cached = _matrix_is_row_broadcast(arr)
            else:
                cached = isinstance(arr, ClockRows) and _matrix_is_row_broadcast(arr.values)
            row_broadcast_cache[mid] = cached
        if not cached:
            return SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT
    return SETUP_SKIP_EVAL_MODE_SYMBOL_INVARIANT


def classify_expression(ast: Expr, runtime_var_names: Iterable[str]) -> CompiledKind:
    """Return 'ast' if the expression depends on runtime vars, else 'matrix'."""
    runtime = {str(x).lower() for x in (runtime_var_names or [])}
    for node in walk(ast):
        if isinstance(node, Variable) and node.name.lower() in runtime:
            return "ast"
    return "matrix"


# Names the run defines itself (data columns, Library items) during compile_portfolio. ROC30-style
# shorthand is read as the indicator only when no such name exists (L2, 2026-11-16).
_DEFINED_NAMES: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar("_DEFINED_NAMES", default=frozenset())
# The run's Learn outputs and the Library items that read one (``learn_reading_names``), while compile_portfolio and
# the run's other formula preparation lower calls (``keep_learn_calls``). No indicator is prepared over such a name,
# so a call that reads one keeps its call form: Highest(Pred, 3) runs over Pred, as on the Rust core, instead of
# reading a highest_PRED_3 matrix that never exists. Empty without Learn, so nothing else changes.
_LEARN_NAMES: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar("_LEARN_NAMES", default=frozenset())
_NAME_WORD = re.compile(r"[A-Za-z_][\w.]*")


def learn_reading_names(aliases: Iterable[str], library: Mapping[str, Any] | None = None) -> frozenset[str]:
    """``aliases`` (a run's Learn outputs) and every Library item that reads one, directly or through other items,
    lower case, with the second name Library-data mode gives an item (``CanTrade_like``). Empty without an alias. A
    name scan: an item that only mentions a name counts too. That only keeps more calls in call form, and the
    lowering never names a prepared matrix for a call over such a name (it prepares price fields only)."""
    names = {str(alias).lower() for alias in aliases if alias}
    if not names:
        return frozenset()
    from photontest.engine.run import LIBRARY_DATA_ALIASES

    words = {str(name).lower(): {word.lower() for word in _NAME_WORD.findall(str(text))}
             for name, text in dict(library or {}).items()}
    for name, second in LIBRARY_DATA_ALIASES.items():
        words.setdefault(second.lower(), set()).add(name.lower())
    grown = True
    while grown:   # a fixed point (sets only grow)
        grown = False
        for name, used in words.items():
            if name not in names and used & names:
                names.add(name)
                grown = True
    return frozenset(names)


@contextmanager
def keep_learn_calls(names: Iterable[str]):
    """Within: ``lower_indicator_calls`` keeps every call that reads one of ``names`` in call form."""
    token = _LEARN_NAMES.set(frozenset(str(name).lower() for name in names))
    try:
        yield
    finally:
        _LEARN_NAMES.reset(token)


def lower_indicator_calls(ast: Expr, *, preserve_names: set[str] | None = None) -> Expr:
    """Rewrite certain indicator FuncCall nodes to canonical Variable names.

    Supported:
    - MA(C,n) or MA(n) → ma_n
    - RSI(n) or RSI(C,n) → rsi_n
    - Highest(X,n) or Highest(n) → highest_X_n (default X=H)
    - Lowest(X,n) or Lowest(n) → lowest_X_n (default X=L)
    """

    protected = {name.lower() for name in (preserve_names or ())} | _LEARN_NAMES.get()
    defined = _DEFINED_NAMES.get()

    def _canonical_indicator_variable_name(name: str) -> str | None:
        match = re.match(r"^(ma|ema|rsi|roc|cci|atr|adx)(\d+)$", str(name), flags=re.IGNORECASE)
        if not match:
            return None
        return f"{match.group(1).lower()}_{int(match.group(2))}"

    def _lower(node: Expr) -> Expr:
        match node:
            case Variable(name):
                if str(name).lower() in protected or str(name).lower() in defined:
                    return node
                canonical = _canonical_indicator_variable_name(str(name))
                if canonical is not None:
                    return Variable(canonical)
                return node
            case FuncCall(name, args):
                low = str(name).lower()
                lowered_args = tuple(_lower(a) for a in args)
                if protected and any(
                    isinstance(item, Variable) and item.name.lower() in protected
                    for arg in lowered_args for item in walk(arg)
                ):
                    return FuncCall(name, lowered_args)
                indicator_name = ast_to_indicator_name(low, list(lowered_args))
                if indicator_name is not None:
                    return Variable(indicator_name)
                if low in ("ma", "rsi"):
                    if len(lowered_args) == 2 and isinstance(lowered_args[1], Number):
                        period = int(lowered_args[1].value)
                        if low == "ma":
                            src = lowered_args[0]
                            prefix = (
                                "ma" if isinstance(src, Variable) and str(src.name).upper() == "C"
                                else None
                            )
                            if isinstance(src, Variable) and str(src.name).upper() == "V":
                                prefix = "ma_volume"
                            elif isinstance(src, BinOp) and src.op == "*":
                                a, b = src.left, src.right
                                if isinstance(a, Variable) and isinstance(b, Variable):
                                    s0 = str(a.name).upper()
                                    s1 = str(b.name).upper()
                                    if {s0, s1} == {"V", "C"}:
                                        prefix = "ma_dollar"
                            if prefix is not None:
                                return Variable(f"{prefix}_{period}")
                            return FuncCall(name, lowered_args)
                        if isinstance(lowered_args[0], Variable) and str(lowered_args[0].name).upper() == "C":
                            return Variable(f"{low}_{period}")
                        return FuncCall(name, lowered_args)
                    if len(lowered_args) == 1 and isinstance(lowered_args[0], Number):
                        period = int(lowered_args[0].value)
                        return Variable(f"{low}_{period}")
                if low in ("highest", "lowest", "hhv", "llv"):
                    canonical = "highest" if low in ("highest", "hhv") else "lowest"
                    if len(lowered_args) == 2 and isinstance(lowered_args[0], Variable) and isinstance(lowered_args[1], Number):
                        src = str(lowered_args[0].name).upper()
                        period = int(lowered_args[1].value)
                        return Variable(f"{canonical}_{src}_{period}")
                    if len(lowered_args) == 1 and isinstance(lowered_args[0], Number):
                        src = "H" if canonical == "highest" else "L"
                        period = int(lowered_args[0].value)
                        return Variable(f"{canonical}_{src}_{period}")
                    return FuncCall(canonical, lowered_args)
                if low in ("percentrank", "percentrankn"):
                    if len(lowered_args) == 2 and isinstance(lowered_args[0], Variable) and isinstance(lowered_args[1], Number):
                        src = str(lowered_args[0].name).upper()
                        period = int(lowered_args[1].value)
                        return Variable(f"percentrank_{src}_{period}")
                    if len(lowered_args) == 1 and isinstance(lowered_args[0], Number):
                        period = int(lowered_args[0].value)
                        return Variable(f"percentrank_C_{period}")
                if low == "beta":
                    if (
                        len(lowered_args) == 3
                        and isinstance(lowered_args[0], Variable)
                        and isinstance(lowered_args[1], Variable)
                        and isinstance(lowered_args[2], Number)
                    ):
                        left = str(lowered_args[0].name).upper()
                        right = str(lowered_args[1].name).upper()
                        period = int(lowered_args[2].value)
                        return Variable(f"beta_{left}_{right}_{period}")
                if low in ("bbtop", "bbmid", "bbbot"):
                    # Default BB k=2.0 unless provided.
                    if len(lowered_args) == 1 and isinstance(lowered_args[0], Number):
                        period = int(lowered_args[0].value)
                        return Variable(f"{low}_{period}_2.0")
                    if len(lowered_args) == 2 and isinstance(lowered_args[0], Number) and isinstance(lowered_args[1], Number):
                        period = int(lowered_args[0].value)
                        k = float(lowered_args[1].value)
                        return Variable(f"{low}_{period}_{k}")
                return FuncCall(str(name), lowered_args)
            case BinOp(op, left, right):
                return BinOp(op, _lower(left), _lower(right))
            case Compare(op, left, right):
                return Compare(op, _lower(left), _lower(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _lower(operand))
            case Offset(inner, n):
                return Offset(_lower(inner), _lower(n))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_lower(a) for a in args))
            case String() | Number() | Variable():
                return node
        raise TypeError(f"Unexpected AST node: {node!r}")

    return _lower(ast)


_ORDER_LOOKBACK_SOURCE_ALIASES = {
    "OPEN": "O",
    "O": "O",
    "HIGH": "H",
    "H": "H",
    "LOW": "L",
    "L": "L",
    "CLOSE": "C",
    "C": "C",
    "VOLUME": "V",
    "V": "V",
}


_UNOPENED_BAR_NAMES = frozenset({"h", "l", "c", "v", "high", "low", "close", "volume", "vol",
                                 # session-to-date values that fold in the bar's own high, low, close, volume
                                 "sessionhigh", "sessionlow", "sessionvwap"})
# Runtime account/position reads and scoped evaluation: they read bar data only through their arguments.
_STATE_FUNCTIONS = frozenset({"extern", "combined", "positionsum", "ordersum", "setupsum", "this", "tradestatavg",
                              "tradestatmin", "tradestatmax", "tradestatsum", "tradestatstddev"})


# Rolling functions that read only their explicit series, by the argument count of that form, so their inputs decide.
# Shorter forms (Highest(5), PercentRank(5)) and ATR-style indicators read hidden prices and are absent.
_EXPLICIT_SERIES_FUNCTIONS = {
    **dict.fromkeys(("avg", "ma", "rt_ma", "sma", "ema", "rtema", "rt_inline_ema", "sum", "rt_sum", "highest", "hhv",
                     "lowest", "llv", "stddev", "stderr", "percentrank"), 2),
    **dict.fromkeys(("correl", "beta", "spearman", "percentrankn", "rankn"), 3),
}


def reads_unopened_bar(expr: Any, options: dict[str, Any] | None = None,
                       generated: dict[str, Any] | None = None, *, bound_only: bool = False) -> bool:
    """Whether a formula (PriceRound, a same-bar entry field) may read the bar's own High/Low/Close/Volume, which an opening or
    intrabar execution of that bar cannot know (Wave Q3). Library and Data definitions and ``generated`` (analysis
    aliases such as a hoisted ``#rank``, by name) are followed; an element-wise function, a cross-sectional
    ``#`` aggregate (same row, every symbol), Extern, Combined and the PositionSum family keep their arguments'
    availability, as does a rolling function with an explicit series; any other function (indicator), canonical
    indicator name (``ma_2``) or generated alias without a definition counts as unopened unless it sits under a
    completed-bar offset ``[n]``, n >= 1. ``bound_only``: only the close-only values (the bound StoreValue columns,
    option ``dataset_columns``, Learn forecasts and script Column outputs) count, read on the bar itself, directly,
    through a definition or under any function."""
    from photontest.engine.analysis import GENERATED_ALIAS_RE
    from photontest.engine.expression_preparation import _late_names
    from photontest.engine.indicator_registry import indicator_name_to_request
    from photontest.expr_analysis import _canonical_indicator_variable_name
    from photontest.expr_eval import _SCALAR_FUNCTIONS

    opts = options or {}
    # The bound StoreValue columns (option dataset_columns, data_sources.datasets) are known only at the close, like C,
    # and so are Learn forecasts and script Column outputs: a bar's value may read that bar's close.
    close_only = {str(column).lower() for column in opts.get("dataset_columns") or ()} | set(_late_names(opts))
    definitions: dict[str, Any] = {}
    for key, value in dict(opts.get("library") or {}).items():
        definitions[str(key).lower()] = value.get("expression") if isinstance(value, dict) else value
    for key, value in dict(opts.get("data_definitions") or {}).items():
        if isinstance(value, dict) and "value_file" in value:
            continue  # a DataValueFile column: its text is directives, and the file's values are opaque
        definitions[str(key).lower()] = value.get("expression") if isinstance(value, dict) else value
    for key, value in dict(generated or {}).items():
        definitions[str(key).lower()] = value

    def visit(node: Any, seen: frozenset[str]) -> bool:
        if isinstance(node, str):
            # Authored fields arrive before analysis normalizes them (BarNum = 1 is an equality).
            node = parse_expression(normalize_expression(node))
        if isinstance(node, Offset):
            if isinstance(node.n, Number) and np.isfinite(node.n.value) and node.n.value >= 1:
                return False
            return visit(node.expr, seen) or visit(node.n, seen)
        if isinstance(node, Variable):
            name = str(node.name).lower()
            if name in close_only or (name in _UNOPENED_BAR_NAMES and not bound_only):
                return True
            if name in definitions and name not in seen and isinstance(definitions[name], (str, Expr)):
                return visit(definitions[name], seen | {name})
            if bound_only:
                return False
            return bool(GENERATED_ALIAS_RE.match(name)
                        or indicator_name_to_request(_canonical_indicator_variable_name(name)) is not None)
        if isinstance(node, FuncCall):
            if str(node.name).lower() == "extern":
                # The first argument names a symbol, strategy or clock (Visa's V is not Volume).
                return any(visit(a, seen) for a in node.args[1:])
            if len(node.args) >= _EXPLICIT_SERIES_FUNCTIONS.get(str(node.name).lower(), len(node.args) + 1):
                return any(visit(a, seen) for a in node.args)
            transparent = str(node.name).lower() in _SCALAR_FUNCTIONS or str(node.name).lower() in _STATE_FUNCTIONS
            return (not transparent and not bound_only) or any(visit(a, seen) for a in node.args)
        if isinstance(node, (BinOp, Compare)):
            return visit(node.left, seen) or visit(node.right, seen)
        if isinstance(node, UnaryOp):
            return visit(node.operand, seen)
        if isinstance(node, CrossAgg):
            return any(visit(a, seen) for a in node.args)
        return False

    if expr is None or isinstance(expr, (int, float)):
        return False
    return visit(expr, frozenset())


SAME_BAR_ENTRY_FIELDS = ("entry_setup", "setup_score", "setup_skip", "entry_skip", "entry_limit", "entry_stop",
                         "limit_extra", "quantity_expr", "qty_round", "reduce", "qty_final", "strategy_score",
                         "entry_score", "category")
# Fields whose fill-time availability checks read the authored formula (run.py keeps it through clock preparation).
AUTHORED_TIMING_FIELDS = SAME_BAR_ENTRY_FIELDS + ("price_round", "slippage", "open_slip", "close_slip", "limit_slip",
                                                  "stop_slip")


def same_bar_entry_unopened_fields(strategy: Any, options: dict[str, Any] | None = None,
                                   generated: dict[str, Any] | None = None) -> list[str]:
    """The entry fields that would read the bar's own H/L/C/V when the entry context is not shifted and the order
    fills at that bar's open or intrabar (use_prev_bar_for_entries=False without an entry time; Wave Q4)."""
    out = []
    authored = getattr(strategy, "_authored_same_bar_fields", {})
    for field_name in SAME_BAR_ENTRY_FIELDS:
        value = authored.get(field_name, getattr(strategy, field_name, None))
        if isinstance(value, (str, Expr)) and str(value).strip() and reads_unopened_bar(value, options, generated):
            out.append(field_name)
    return out


def _entry_order_full_lookback_requirements(expr: str | Expr | None) -> list[tuple[str, int]]:
    if expr is None:
        return []
    try:
        ast = parse_expression(expr) if isinstance(expr, str) else expr
    except Exception:
        return []

    requirements: list[tuple[str, int]] = []
    for node in walk(ast):
        if not isinstance(node, FuncCall):
            continue
        func = str(node.name).strip().lower()
        if func not in {"highest", "hhv", "lowest", "llv"}:
            continue
        args = list(node.args)
        source = "H" if func in {"highest", "hhv"} else "L"
        window_node: Expr | None = None
        if len(args) == 1:
            window_node = args[0]
        elif len(args) >= 2:
            if isinstance(args[0], Variable):
                source = _ORDER_LOOKBACK_SOURCE_ALIASES.get(str(args[0].name).upper(), str(args[0].name).upper())
            window_node = args[1]
        if not isinstance(window_node, Number):
            continue
        window = int(float(window_node.value))
        if window > 0:
            requirements.append((source, window))
    return requirements


def _resolve_entry_order_price_min_lookback(min_lookback: object) -> str | int:
    """Validate `entry_order_price_min_lookback`: 'full' (default) or a non-negative int.

    'full' keeps each lookback function's authored window; an integer `n`
    arms the order once `n` prior bars exist (n=0 ⇒ no masking, arm from the first bar).
    """
    if isinstance(min_lookback, str):
        if min_lookback.strip().lower() == "full":
            return "full"
        raise ValueError(
            f"entry_order_price_min_lookback must be a non-negative int or 'full', got {min_lookback!r}"
        )
    if isinstance(min_lookback, bool):  # bool is an int subclass; reject to avoid silent True==1
        raise ValueError(
            f"entry_order_price_min_lookback must be a non-negative int or 'full', got {min_lookback!r}"
        )
    n = int(min_lookback)
    if n < 0:
        raise ValueError(
            f"entry_order_price_min_lookback must be >= 0 or 'full', got {min_lookback!r}"
        )
    return n


def _mask_entry_order_prices_for_full_lookback(
    order_prices: np.ndarray | None,
    expr: str | Expr | None,
    matrices: dict[str, Any],
    min_lookback: str | int = "full",
    include_row: bool = False,
    authored: str | Expr | None = None,
    rows: np.ndarray | None = None,
) -> np.ndarray | None:
    """Mask order prices whose inputs lack the lookback. A row counts the bars before
    its fill row; ``include_row`` counts the row itself (live decision-bar rows, whose
    order fills on the next bar). ``authored`` is the price as it entered clock
    preparation, whose Highest/Lowest calls ``expr`` may hold as generated names.
    ``rows``: the fill row of each price row (retained scheduled event rows), else every row."""
    if order_prices is None:
        return None
    requirements = (_entry_order_full_lookback_requirements(expr)
                    + _entry_order_full_lookback_requirements(authored))
    if not requirements:
        return order_prices

    resolved = _resolve_entry_order_price_min_lookback(min_lookback)

    insufficient = np.zeros(order_prices.shape, dtype=bool)
    for source, window in requirements:
        # "full" ⇒ require the authored window; an int n ⇒ require only n prior bars (arm earlier).
        # Multiple requirements on the same source OR together, so a cell is masked until the
        # largest effective requirement is met (the "max effective requirement" rule).
        effective = int(window) if resolved == "full" else int(resolved)
        if effective <= 0:
            continue  # n=0 ⇒ no masking for this requirement (arm from the first bar)
        source_arr = matrices.get(source)
        expected = order_prices.shape if rows is None else (source_arr.shape[0] if isinstance(source_arr, np.ndarray) else -1, order_prices.shape[1])
        if not (isinstance(source_arr, np.ndarray) and source_arr.ndim == 2 and source_arr.shape == expected):
            continue
        finite = np.isfinite(np.asarray(source_arr, dtype=np.float64))
        prior_counts = np.zeros(source_arr.shape, dtype=np.int32)
        if include_row:
            prior_counts = np.cumsum(finite, axis=0)
        elif source_arr.shape[0] > 1:
            prior_counts[1:] = np.cumsum(finite, axis=0)[:-1]
        insufficient |= (prior_counts if rows is None else prior_counts[rows]) < effective

    if not insufficient.any():
        return order_prices
    out = np.array(order_prices, dtype=np.float64, copy=True)
    out[insufficient] = np.nan
    return out


def extract_extern_deps(expr: str | Expr | None) -> list[str]:
    """Detect Extern(VAR) dependencies; returns VAR names (unique, stable)."""
    if expr is None:
        return []
    ast = parse_expression(expr) if isinstance(expr, str) else expr
    deps: set[str] = set()
    for node in walk(ast):
        if isinstance(node, FuncCall) and str(node.name).lower() == "extern" and len(node.args) == 1:
            a0 = node.args[0]
            if isinstance(a0, Variable) and not str(a0.name).startswith("@"):
                deps.add(a0.name)
    return sorted(deps)


def _is_extern_group_ref(node: Expr) -> bool:
    return isinstance(node, Variable) and str(node.name).startswith("@") and len(str(node.name)) > 1


def _is_extern_shares_zero_gate(node: Expr) -> bool:
    if not isinstance(node, Compare) or node.op != "==":
        return False
    return (
        (_is_named_var(node.left, "shares") and _is_zero_number(node.right))
        or (_is_zero_number(node.left) and _is_named_var(node.right, "shares"))
    )


def _is_runtime_scope_extern(node: Expr) -> bool:
    return (
        isinstance(node, FuncCall)
        and str(node.name).lower() == "extern"
        and len(node.args) == 2
        and _is_extern_group_ref(node.args[0])
        and not _is_extern_shares_zero_gate(node.args[1])
    )


def _is_runtime_flat_scope_extern(node: Expr) -> bool:
    return (
        isinstance(node, FuncCall)
        and str(node.name).lower() == "extern"
        and len(node.args) == 2
        and _is_extern_group_ref(node.args[0])
        and _is_extern_shares_zero_gate(node.args[1])
    )


def _has_runtime_scope_extern(ast: Expr) -> bool:
    """A runtime-scope Extern evaluates its PositionSum/OrderSum items per position, so the
    field keeps them (their predicate and symbol filter) instead of collapsing to counts."""
    return any(
        _is_runtime_scope_extern(node) or _is_runtime_flat_scope_extern(node)
        for node in walk(ast)
    )


def _assert_supported_extern_contract(
    ast: Expr,
    field_name: str,
    *,
    allow_legacy_combined_identity: bool = False,
) -> None:
    """Enforce core Extern semantics and the remaining special-form contract."""
    extern_calls = [
        node
        for node in walk(ast)
        if isinstance(node, FuncCall) and str(node.name).lower() == "extern"
    ]
    if extern_calls:
        allowed_fields = {
            "entry_setup",
            "setup_score",
            "setup_skip",
            "max_setups",
            "quantity_expr",
            "futures_margin",
            "roll_cost",
            "exit_rule",
            "exit_limit",
            "exit_stop",
        }
        if field_name not in allowed_fields:
            raise ValueError(
                f"Extern() is not supported in {field_name}. "
                "Photon core only supports one-argument Extern(strategy_name) dependency "
                f"markers in {', '.join(sorted(allowed_fields))}."
            )
        for call in extern_calls:
            if (
                len(call.args) == 1
                and isinstance(call.args[0], Variable)
                and not str(call.args[0].name).startswith("@")
            ):
                continue
            if _is_runtime_scope_extern(call):
                if any(
                    isinstance(inner, FuncCall)
                    and str(inner.name).lower() == "extern"
                    for inner in walk(call.args[1])
                ):
                    raise ValueError("Nested runtime Extern() is not supported")
                continue
            if (
                field_name == "entry_setup"
                and len(call.args) == 2
                and _is_extern_group_ref(call.args[0])
                and _is_extern_shares_zero_gate(call.args[1])
            ):
                continue
            raise ValueError(
                f"{field_name} only supports Extern(strategy_name) as a dependency marker. "
                "Use the promoted live Extern surface or precomputed matrices for wider forms."
            )

    issues = [
        issue
        for issue in special_form_issues(ast, field_name)
        if issue.form != "Extern"
        and not (allow_legacy_combined_identity and issue.form == "Combined")
    ]
    if issues:
        raise ValueError("; ".join(issue.message for issue in issues))


def _strip_extern_calls(
    ast: Expr,
    *,
    default_true: bool = True,
    preserve_flat_scope: bool = True,
) -> Expr:
    """Rewrite Extern(...) to Variable('true') (default) or Variable('false')."""
    rep = Variable("true") if default_true else Variable("false")

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args):
                if str(name).lower() == "extern":
                    call = FuncCall(str(name), tuple(args))
                    if _is_runtime_scope_extern(call) or (
                        preserve_flat_scope and _is_runtime_flat_scope_extern(call)
                    ):
                        return FuncCall(str(name), tuple(_rw(arg) for arg in args))
                    return rep
                return FuncCall(str(name), tuple(_rw(a) for a in args))
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(a) for a in args))
            case String() | Number() | Variable():
                return node
        raise TypeError(f"Unexpected AST node: {node!r}")

    return _rw(ast)


_AGGREGATE_ARITHMETIC_OPS = {"+", "-", "*", "/", "%", "MOD", "**", "//"}


def _is_value_aggregate_arg(node: Expr) -> bool:
    """True if an OrderSum/PositionSum argument sums a per-order VALUE (e.g. `Shares`, `Shares*Price`)
    rather than being a count (a number) or a filter predicate (a comparison / boolean).

    Conservative on purpose: only the unambiguous value forms (a bare value Variable, or an
    arithmetic expression) are flagged, so recognized count/filter forms — `OrderSum(1)`,
    `OrderSum(side<0, symbol)`, boolean filters — are never falsely rejected.
    """
    if isinstance(node, Variable):
        return True
    if isinstance(node, BinOp) and str(node.op) in _AGGREGATE_ARITHMETIC_OPS:
        return True
    return False


def _reject_value_aggregate_arg(func_name: str, args: tuple[Expr, ...]) -> None:
    """Raise unless an OrderSum/PositionSum call is the bare total count, in a context that can
    only return that count: a value aggregate, filter or symbol argument never silently
    collapses to it (I3, no silent wrong answer).
    """
    if not args or (len(args) == 1 and isinstance(args[0], Number) and float(args[0].value) == 1.0):
        return  # bare count form: OrderSum() / PositionSum() / PositionSum(1)
    if _is_value_aggregate_arg(args[0]):
        # Raise ValueError (a hard compile error), NOT NotImplementedError — the latter is used
        # elsewhere as a "fall back to runtime AST eval" signal and would be silently swallowed,
        # re-introducing the silent wrong answer this guard exists to prevent.
        raise ValueError(
            f"{func_name}(expr) value aggregate is not supported in this context — it would silently "
            f"collapse to a count. Use the count form ({func_name}() or {func_name}(1)); evaluate "
            f"value aggregates in an allocator field "
            f"(setup_skip / quantity / max_setups), where PositionSum(expr) is computed per position."
        )
    raise ValueError(
        f"{func_name} filter and symbol arguments are not supported in this context; only the "
        f"total count ({func_name}() or {func_name}(1)) exists here. Use them in an allocator "
        f"field (setup_skip / quantity / max_setups)."
    )


# The account values a scope's Extern reads from its own book (driver.py _eval_scope_extern): positions, orders,
# cash and equity, not completed-period statistics.
_SCOPE_ACCOUNT_IDENTIFIERS = frozenset({"Cash", "Equity", "StrategyM2M", "PosCount", "PendingCount", "NetExp",
                                        "LongExp", "ShortExp", "GrossExp"})


def reads_scope_account(text: Any) -> bool:
    """An ``Extern(@scope, x)`` whose ``x`` reads the scope's account (Cash, Equity, S.M2M, PosCount, PendingCount,
    NetExp and its parts)."""
    if text is None or (isinstance(text, str) and not text.strip()):
        return False
    try:
        ast = parse_expression(text) if isinstance(text, str) else text
    except Exception:
        return False
    return any(_is_runtime_scope_extern(node) and any(
        isinstance(inner, Variable) and canonical_runtime_identifier(inner.name) in _SCOPE_ACCOUNT_IDENTIFIERS
        for inner in walk(node.args[1])) for node in walk(ast))


# A resting exit level's reads of its own position (the cell's fill, size, age and trade watermarks); anything else
# it reads besides bar data is account or book state (8b B).
_OWN_POSITION_IDENTIFIERS = frozenset({
    "EntryDate", "RTBarDate", "PrevExitStop", "PrevExitLimit", "bars_held", "fill_price", "is_exit", "position_shares",
    "unrealized_pnl", "unrealized_pct", "high_since_entry", "low_since_entry", "close_high_since_entry",
    "close_low_since_entry", "t_profit", "t_bars_held", "exit_num", "fill_qty", "mae", "mfe", "side", "fill_shares"})
_BOOK_FUNCTIONS = frozenset({"extern", "positionsum", "ordersum", "setupsum", "combined", "tradestatavg",
                             "tradestatmin", "tradestatmax", "tradestatsum", "tradestatstddev"})


def reads_account_state(text: Any) -> bool:
    """A formula that reads more than bar data and its own position: an account, strategy or scope value (Cash,
    PosCount, S.Equity, a RealTest statistic, ...) or the book (Extern(@...), PositionSum, OrderSum, Combined)."""
    if text is None or (isinstance(text, str) and not text.strip()):
        return False
    try:
        ast = parse_expression(normalize_expression(text)) if isinstance(text, str) else text
    except Exception:
        return True  # unreadable here: treat it as reading the account (the conservative side)
    for node in walk(ast):
        if isinstance(node, FuncCall) and str(node.name).lower() in _BOOK_FUNCTIONS and (
                str(node.name).lower() != "extern" or (node.args and isinstance(node.args[0], Variable)
                                                       and str(node.args[0].name).startswith("@"))):
            return True
        if isinstance(node, Variable):
            canonical = canonical_runtime_identifier(node.name)
            if canonical is not None and canonical not in _OWN_POSITION_IDENTIFIERS:
                return True
    return False


_PRICE_LEVEL_FIELDS = ("exit_stop", "exit_limit", "entry_limit", "entry_stop", "limit_extra")
# the position values in share or price units (BarsHeld, MAE/MFE, TradeProfit and the like are unit-free)
_SHARE_UNIT_IDENTIFIERS = frozenset({"PrevExitStop", "PrevExitLimit", "fill_price", "position_shares", "fill_shares",
                                     "fill_qty", "unrealized_pnl", "unrealized_pct", "high_since_entry",
                                     "low_since_entry", "close_high_since_entry", "close_low_since_entry"})


def reads_split_units(strategy: Any) -> bool:
    """A strategy whose formulas read position or account values or set price levels (8b C): with separate split
    processing they are converted between share units, which the Python loop does and the compiled and Rust cores
    do not yet."""
    if any(getattr(strategy, name, None) not in (None, "") for name in _PRICE_LEVEL_FIELDS):
        return True
    for name in STRATEGY_EXPRESSION_FIELDS:
        value = getattr(strategy, name, None)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            ast = parse_expression(normalize_expression(value)) if isinstance(value, str) else value
        except Exception:
            return True
        if reads_account_state(ast) or any(isinstance(node, Variable) and canonical_runtime_identifier(node.name)
                                           in _SHARE_UNIT_IDENTIFIERS for node in walk(ast)):
            return True
    return False


def _book_read_fields(name: str, entry_setup: Any, exit_rule: Any, entry_time: Any,
                      shifted_entry: bool = False, setup_score: Any = None) -> frozenset:
    """The decision-time fields that read the book (strategy_numbers.reads_book). An EntrySetup or SetupScore decided
    at the prior close (NextOpen, intraday) that reads a scope's account through Extern reads it there too (8b A)."""
    fields = frozenset(field for field, text in (("entry_setup", entry_setup), ("exit_rule", exit_rule))
                       if reads_book(text, field))
    if "entry_setup" in fields and str(entry_time or "") in {"this_close", "next_close"}:
        raise ValueError(f"strategy {name!r}: a book-reading EntrySetup with close entries is not supported yet")
    if shifted_entry and str(entry_time or "") not in {"this_close", "next_close"}:
        fields |= {field for field, text in (("entry_setup", entry_setup), ("setup_score", setup_score))
                   if reads_scope_account(text)}
    return fields


def _rewrite_portfolio_intrinsics(
    ast: Expr, *, preserve_aggregate_funcs: bool = False, bind_combined_scope: bool = True,
) -> Expr:
    """Rewrite a small set of portfolio-level intrinsics to simpler nodes.

    Notes:
    - `Combined(x)` is treated as identity for static compilation. In audited
      aggregate fallback contexts it reuses the existing runtime
      `Extern(@combined, x)` scope binding.
    - `PositionSum()` / `SetupSum()` can be preserved for audited runtime fallback evaluation.
    - `OrderSum()` is preserved in audited runtime fallback contexts and otherwise maps to the
      existing pending-count runtime scalar.
    - A narrow audited `S.*` alias subset is mapped to the existing allocator/runtime names.
    """

    s_aliases = {
        "s.equity": "Equity",
        "s.alloc": "Equity",  # Photon's Equity is RealTest's S.Alloc
        "s.cash": "Cash",
        "s.futuresmargin": "RTFuturesMargin",
        "s.rollcosts": "RTRollCosts",
        "s.positions": "PosCount",
        "s.pending": "PendingCount",
        "s.netexp": "NetExp",
        "s.longexp": "LongExp",
        "s.shortexp": "ShortExp",
        "s.grossexp": "GrossExp",
        "s.m2m": "StrategyM2M",
        "s.mae": "StrategyMAE",
        "s.mfe": "StrategyMFE",
        "s.ddpct": "StrategyDrawdownPct",
        "s.dddlr": "StrategyDrawdownDlr",
        "s.ddbars": "StrategyDrawdownBars",
        "s.bpy": "StrategyBarsPerYear",
        "s.bpq": "StrategyBarsPerQuarter",
        "s.bpm": "StrategyBarsPerMonth",
        "s.bpw": "StrategyBarsPerWeek",
        "s.entries": "StrategyEntries",
        "s.exits": "StrategyExits",
        "s.wins": "StrategyWins",
        "s.losses": "StrategyLosses",
        "s.winpct": "StrategyWinPct",
        "s.losspct": "StrategyLossPct",
        "s.winpctalloc": "StrategyWinPctAlloc",
        "s.losspctalloc": "StrategyLossPctAlloc",
    }

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args):
                low = str(name).lower()
                if low == "combined" and len(args) == 1:
                    inner = _rw(args[0])
                    if preserve_aggregate_funcs and _contains_runtime_aggregate_func(inner):
                        if not bind_combined_scope:  # typed guards read the Combined node
                            return FuncCall(str(name), (inner,))
                        return FuncCall(
                            "Extern",
                            (Variable("@combined"), inner),
                        )
                    return inner
                if low == "positionsum":
                    if preserve_aggregate_funcs:
                        return FuncCall(str(name), tuple(_rw(a) for a in args))
                    # Unsupported-context collapse: PositionSum has a real per-position aggregate path
                    # only in allocator fields (preserve_aggregate_funcs=True). Elsewhere only a count
                    # is available — keep it for count/filter forms, but reject a value aggregate
                    # rather than silently returning a count (I3).
                    _reject_value_aggregate_arg("PositionSum", tuple(args))
                    return Variable("PosCount")
                if low == "setupsum" and preserve_aggregate_funcs:
                    return FuncCall(str(name), tuple(_rw(a) for a in args))
                if low == "ordersum":
                    if preserve_aggregate_funcs:
                        # SetupSkip/allocator runtime fallback has an audited ordersum_callback
                        # that evaluates pending order contexts directly. Keep value aggregates
                        # here; only reject them when the compiler would otherwise collapse
                        # OrderSum(expr) to PendingCount.
                        return FuncCall(str(name), tuple(_rw(a) for a in args))
                    # Unsupported contexts still use PendingCount after value aggregates are
                    # rejected below.
                    _reject_value_aggregate_arg("OrderSum", tuple(args))
                    return Variable("PendingCount")
                return FuncCall(str(name), tuple(_rw(a) for a in args))
            case Variable(name):
                replacement = s_aliases.get(str(name).lower())
                if replacement is not None:
                    return Variable(replacement)
                return node
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(a) for a in args))
            case String() | Number():
                return node
        raise TypeError(f"Unexpected AST node: {node!r}")

    return _rw(ast)


def _rewrite_ergonomic_helpers(ast: Expr) -> Expr:
    """Lower small additive helpers to already-supported core primitives."""

    opening_wrapper_targets = {
        "openingreturn": {
            5: "open_5m_return",
            15: "open_15m_return",
        },
        "sameclockrvol": {
            5: "same_clock_rvol_5m",
            15: "same_clock_rvol_15m",
        },
        "openingrangeatr": {
            5: "or5_range_atr",
            15: "or15_range_atr",
        },
    }
    zero_arg_wrapper_targets = {
        "premarketopen": "premarket_open",
        "premarkethigh": "premarket_high",
        "premarketlow": "premarket_low",
        "premarketclose": "premarket_close",
        "premarketvolume": "premarket_volume",
        "premarketdollarvol": "premarket_dollar_vol",
        "premarketvwap": "premarket_vwap",
        "premarketgap": "premarket_gap_pct",
        "premarketdollarvolvsadv": "premarket_dollar_vol_vs_adv",
        "premarketrangeatr": "premarket_range_atr",
        "premarketvwapdistance": "premarket_vwap_distance",
        "premarketcloselocation": "premarket_close_location",
    }

    def _opening_wrapper_variable(name: str, args: tuple[Expr, ...]) -> Variable | None:
        targets = opening_wrapper_targets.get(str(name).lower())
        if targets is None:
            return None
        if len(args) != 1 or not isinstance(args[0], Number):
            return None
        minutes = int(np.rint(float(args[0].value)))
        matrix_name = targets.get(minutes)
        if matrix_name is None:
            supported = ", ".join(str(v) for v in sorted(targets))
            raise ValueError(f"{name}() currently supports {supported}-minute windows")
        return Variable(matrix_name)

    def _zero_arg_wrapper_variable(name: str, args: tuple[Expr, ...]) -> Variable | None:
        matrix_name = zero_arg_wrapper_targets.get(str(name).lower())
        if matrix_name is None:
            return None
        if len(args) != 0:
            return None
        return Variable(matrix_name)

    def _rw(node: Expr) -> Expr:
        match node:
            case FuncCall(name, args):
                low = str(name).lower()
                lowered_args = tuple(_rw(arg) for arg in args)
                opening_var = _opening_wrapper_variable(str(name), lowered_args)
                if opening_var is not None:
                    return opening_var
                zero_arg_var = _zero_arg_wrapper_variable(str(name), lowered_args)
                if zero_arg_var is not None:
                    return zero_arg_var
                if low == "clamp" and len(lowered_args) == 3:
                    # rt_min/rt_max: a missing operand gives missing (DSL reference), as eval_scalar's clamp
                    value, low_bound, high_bound = lowered_args
                    return FuncCall("rt_min", (FuncCall("rt_max", (value, low_bound)), high_bound))
                return FuncCall(str(name), lowered_args)
            case BinOp(op, left, right):
                return BinOp(op, _rw(left), _rw(right))
            case Compare(op, left, right):
                return Compare(op, _rw(left), _rw(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, _rw(operand))
            case Offset(inner, n):
                return Offset(_rw(inner), _rw(n))
            case CrossAgg(func, args):
                return CrossAgg(str(func), tuple(_rw(a) for a in args))
            case String() | Number() | Variable():
                return node
        raise TypeError(f"Unexpected AST node: {node!r}")

    return _rw(ast)


def _constant_value(node: Expr) -> float | None:
    """The finite value of a formula made only of numbers, arithmetic, comparisons and logic."""
    match node:
        case Number(value):
            v = float(value)
        case UnaryOp(op, operand):
            x = _constant_value(operand)
            if x is None or op not in {"-", "+", "~"}:
                return None
            v = -x if op == "-" else x if op == "+" else float(x == 0.0)
        case BinOp(op, left, right) | Compare(op, left, right):
            a, b = _constant_value(left), _constant_value(right)
            ops = {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                   "/": lambda: a / b if b != 0.0 else None,
                   "&": lambda: float(a != 0.0 and b != 0.0), "|": lambda: float(a != 0.0 or b != 0.0),
                   ">": lambda: float(a > b), "<": lambda: float(a < b), ">=": lambda: float(a >= b),
                   "<=": lambda: float(a <= b), "==": lambda: float(a == b), "!=": lambda: float(a != b)}
            if a is None or b is None or op not in ops:
                return None
            v = ops[op]()
        case _:
            return None
    return v if v is not None and np.isfinite(v) else None


def fold_constant_iifs(ast: Expr) -> Expr:
    """Wave E E2: an IIF whose condition is a constant is its chosen branch (a StrategyScore such
    as ``IIF(1 > 0, 5, 6)`` is the number 5, not a formula evaluated on a symbol's missing bar)."""
    match ast:
        case FuncCall(name, args):
            args = tuple(fold_constant_iifs(arg) for arg in args)
            if str(name).lower() in {"if", "iif"} and len(args) == 3:
                cond = _constant_value(args[0])
                if cond is not None:
                    return args[1] if cond != 0.0 else args[2]
            return FuncCall(name, args, ast.span)
        case BinOp(op, left, right):
            return BinOp(op, fold_constant_iifs(left), fold_constant_iifs(right))
        case Compare(op, left, right):
            return Compare(op, fold_constant_iifs(left), fold_constant_iifs(right))
        case UnaryOp(op, operand):
            return UnaryOp(op, fold_constant_iifs(operand))
        case Offset(inner, n):
            return Offset(fold_constant_iifs(inner), fold_constant_iifs(n))
        case CrossAgg(func, args):
            return CrossAgg(func, tuple(fold_constant_iifs(a) for a in args))
    return ast


def normalize_compile_ast(ast: Expr) -> Expr:
    return _rewrite_ergonomic_helpers(lower_indicator_calls(ast))


def _is_named_var(node: Expr, name: str) -> bool:
    return isinstance(node, Variable) and str(node.name).lower() == str(name).lower()


def _is_zero_number(node: Expr) -> bool:
    return isinstance(node, Number) and float(node.value) == 0.0


def _canonical_side_compare(node: Expr) -> str | None:
    if not isinstance(node, Compare):
        return None
    if _is_named_var(node.left, "side") and _is_zero_number(node.right):
        return node.op
    if _is_zero_number(node.left) and _is_named_var(node.right, "side"):
        reverse = {">": "<", "<": ">", ">=": "<=", "<=": ">="}
        return reverse.get(node.op)
    return None


def _matches_opposite_side_filter(node: Expr, strategy_side: int) -> bool:
    want = "<" if int(strategy_side) > 0 else ">"
    return _canonical_side_compare(node) == want


def _matches_portfolio_intrinsic_call(
    node: Expr,
    func_name: str,
    *,
    strategy_side: int,
) -> bool:
    if not isinstance(node, FuncCall):
        return False
    if str(node.name).lower() != func_name or len(node.args) != 2:
        return False
    return _matches_opposite_side_filter(node.args[0], strategy_side) and _is_named_var(node.args[1], "symbol")


def _working_orders_enabled(options: dict[str, Any] | None) -> bool:
    opts = options or {}
    raw_entry_order_days = opts.get("entry_order_days", 1)
    try:
        entry_order_days = int(1 if raw_entry_order_days is None else raw_entry_order_days)
    except Exception:
        entry_order_days = 1
    if entry_order_days < 0:
        entry_order_days = 0
    raw_entry_order_calendar_days = opts.get("entry_order_calendar_days", 0)
    try:
        entry_order_calendar_days = int(0 if raw_entry_order_calendar_days is None else raw_entry_order_calendar_days)
    except Exception:
        entry_order_calendar_days = 0
    if entry_order_calendar_days < 0:
        entry_order_calendar_days = 0
    return entry_order_days > 0 or entry_order_calendar_days > 0


def _opposite_same_symbol_allocator_covered(options: dict[str, Any] | None) -> bool:
    opts = options or {}
    return not bool(opts.get("allow_opposite_same_sym", False))


def _combined_inner(node: Expr) -> Expr | None:
    if isinstance(node, FuncCall) and str(node.name).lower() == "combined" and len(node.args) == 1:
        return node.args[0]
    return None


def _matches_opposite_pending_sum(
    node: Expr,
    *,
    strategy_side: int,
) -> bool:
    if not isinstance(node, BinOp) or node.op != "+":
        return False
    left_pos = _matches_portfolio_intrinsic_call(node.left, "positionsum", strategy_side=strategy_side)
    right_pos = _matches_portfolio_intrinsic_call(node.right, "positionsum", strategy_side=strategy_side)
    left_ord = _matches_portfolio_intrinsic_call(node.left, "ordersum", strategy_side=strategy_side)
    right_ord = _matches_portfolio_intrinsic_call(node.right, "ordersum", strategy_side=strategy_side)
    return (left_pos and right_ord) or (right_pos and left_ord)


def _matches_combined_opposite_clause(
    node: Expr,
    *,
    strategy_side: int,
    working_orders_enabled: bool,
) -> bool:
    inner = _combined_inner(node)
    if inner is None:
        return False
    if _matches_portfolio_intrinsic_call(inner, "positionsum", strategy_side=strategy_side):
        return True
    if _matches_portfolio_intrinsic_call(inner, "ordersum", strategy_side=strategy_side):
        return not working_orders_enabled
    if _matches_opposite_pending_sum(inner, strategy_side=strategy_side):
        return True  # the allocator counts working orders
    return False


def _matches_bare_allocator_covered_opposite_clause(
    node: Expr,
    *,
    strategy_side: int,
    working_orders_enabled: bool,
) -> bool:
    inner = _combined_inner(node) or node
    if _matches_portfolio_intrinsic_call(inner, "positionsum", strategy_side=strategy_side):
        return True
    if _matches_opposite_pending_sum(inner, strategy_side=strategy_side):
        return True  # the allocator counts working orders
    return False


def _matches_working_order_position_clause(
    node: Expr,
    *,
    strategy_side: int,
) -> bool:
    inner = _combined_inner(node)
    if inner is None:
        return False
    if _matches_portfolio_intrinsic_call(inner, "positionsum", strategy_side=strategy_side):
        return True
    if not isinstance(inner, BinOp) or inner.op != "+":
        return False
    left_pos = _matches_portfolio_intrinsic_call(inner.left, "positionsum", strategy_side=strategy_side)
    right_pos = _matches_portfolio_intrinsic_call(inner.right, "positionsum", strategy_side=strategy_side)
    left_ord = _matches_portfolio_intrinsic_call(inner.left, "ordersum", strategy_side=strategy_side) or _is_named_var(inner.left, "pendingcount")
    right_ord = _matches_portfolio_intrinsic_call(inner.right, "ordersum", strategy_side=strategy_side) or _is_named_var(inner.right, "pendingcount")
    return (left_pos and right_ord) or (right_pos and left_ord)


def _matches_working_order_opposite_gate(
    node: Expr,
    *,
    strategy_side: int,
    working_orders_enabled: bool,
) -> bool:
    if not working_orders_enabled or not isinstance(node, BinOp) or node.op != "&":
        return False
    return (
        _matches_allow_opposite_disabled(node.left)
        and _matches_working_order_position_clause(node.right, strategy_side=strategy_side)
    ) or (
        _matches_allow_opposite_disabled(node.right)
        and _matches_working_order_position_clause(node.left, strategy_side=strategy_side)
    )


def _matches_allow_opposite_disabled(node: Expr) -> bool:
    if not isinstance(node, Compare) or node.op != "==":
        return False
    return (
        (_is_named_var(node.left, "allow_opposite_same_sym") and _is_zero_number(node.right))
        or (_is_zero_number(node.left) and _is_named_var(node.right, "allow_opposite_same_sym"))
    )


def _has_symbol_invariant_cap_matrix(matrices: dict[str, Any], name: str) -> bool:
    arr = matrices.get(name)
    return isinstance(arr, np.ndarray) and arr.ndim == 2 and _matrix_is_row_broadcast(arr)


def _is_negative_named_var(node: Expr, name: str) -> bool:
    return isinstance(node, UnaryOp) and node.op == "-" and _is_named_var(node.operand, name)


def _canonical_exposure_cap_guard(node: Expr, matrices: dict[str, Any]) -> str | None:
    if not isinstance(node, Compare):
        return None
    if node.op == ">" and _is_named_var(node.left, "netexp") and _is_named_var(node.right, "maxlongnetexposure"):
        if _has_symbol_invariant_cap_matrix(matrices, "maxlongnetexposure"):
            return "maxlongnetexposure"
        return None
    if node.op == "<" and _is_named_var(node.left, "netexp") and _is_negative_named_var(node.right, "maxshortnetexposure"):
        if _has_symbol_invariant_cap_matrix(matrices, "maxshortnetexposure"):
            return "maxshortnetexposure"
        return None
    return None


def _is_canonical_opposite_gate(
    node: Expr,
    *,
    strategy_side: int,
    working_orders_enabled: bool,
) -> bool:
    if not isinstance(node, BinOp) or node.op != "&":
        return False
    left_allow = _matches_allow_opposite_disabled(node.left)
    right_allow = _matches_allow_opposite_disabled(node.right)
    left_clause = _matches_combined_opposite_clause(
        node.left,
        strategy_side=strategy_side,
        working_orders_enabled=working_orders_enabled,
    )
    right_clause = _matches_combined_opposite_clause(
        node.right,
        strategy_side=strategy_side,
        working_orders_enabled=working_orders_enabled,
    )
    return (left_allow and right_clause) or (right_allow and left_clause)


def _extract_canonical_setupskip(
    ast: Expr,
    *,
    strategy_side: int,
    options: dict[str, Any] | None,
    matrices: dict[str, Any],
) -> tuple[Expr | None, tuple[str, ...]]:
    """Strip only the allocator-equivalent opposite-side gate, leaving all other logic intact."""

    working_orders = _working_orders_enabled(options)
    opposite_same_symbol_allocator_covered = _opposite_same_symbol_allocator_covered(options)
    # An exposure-cap clause is stripped only when the RealTest allocator enforces it;
    # otherwise it stays in the runtime SetupSkip, which evaluates it.
    exposure_guards_allocator_enforced = (
        realtest_allocator_enforces_setup_skip_exposure_guards(options)
    )
    stripped_allocator_guards: set[str] = set()

    def _strip(node: Expr) -> tuple[Expr | None, bool]:
        if _matches_working_order_opposite_gate(
            node,
            strategy_side=strategy_side,
            working_orders_enabled=working_orders,
        ):
            return None, True
        if (
            opposite_same_symbol_allocator_covered
            and _matches_bare_allocator_covered_opposite_clause(
                node,
                strategy_side=strategy_side,
                working_orders_enabled=working_orders,
            )
        ):
            return None, True
        if _is_canonical_opposite_gate(
            node,
            strategy_side=strategy_side,
            working_orders_enabled=working_orders,
        ):
            return None, True
        exposure_guard = (
            _canonical_exposure_cap_guard(node, matrices)
            if exposure_guards_allocator_enforced
            else None
        )
        if exposure_guard is not None:
            stripped_allocator_guards.add(exposure_guard)
            return None, True
        # Only OR branches of the whole SetupSkip can move to the allocator: a clause
        # stripped from inside an AND would block on its own (AND turned into OR).
        if isinstance(node, BinOp) and node.op == "|":
            left_new, left_changed = _strip(node.left)
            right_new, right_changed = _strip(node.right)
            if not (left_changed or right_changed):
                return node, False
            if left_new is None and right_new is None:
                return None, True
            if left_new is None:
                return right_new, True
            if right_new is None:
                return left_new, True
            return BinOp(node.op, left_new, right_new), True
        return node, False

    stripped, _ = _strip(ast)
    return stripped, tuple(sorted(stripped_allocator_guards))


logger = logging.getLogger(__name__)
_PER_BAR_LOGGED: set[str] = set()


def compile_static(ast: Expr, matrices: dict[str, Any], *, use_available_bars: bool = False,
                   roc_use_available_bars: bool = False) -> np.ndarray:
    """Compile to a 2D matrix by evaluating the AST row-by-row."""
    referenced = {
        node.name.lower() for node in walk(ast) if isinstance(node, Variable)
    }
    if referenced:
        # Static fields still have dense output semantics. Expand only clock
        # inputs actually read by this field; compact producer storage remains
        # intact for the other fields and for runtime lookups.
        matrices = {
            name: value.dense()
            if isinstance(value, ClockRows) and name.lower() in referenced else value
            for name, value in matrices.items()
        }
    d, n = _infer_dn(matrices)
    if d == 0:
        return np.zeros((0, n), dtype=np.float64)
    try:
        from photontest.engine.library import eval_vectorized_static_ast

        vectorized = eval_vectorized_static_ast(ast, matrices, dtype=np.float64,
                                                use_available_bars=use_available_bars)
    except ExpressionError:
        # The vector path refuses a shape it cannot evaluate; the per-bar loop
        # below handles it. Any other exception is a bug and propagates.
        vectorized = None
    if vectorized is not None:
        out = np.asarray(vectorized)
        if out.shape != (d, n):
            out = out.reshape((d, n))
        return out
    from photontest.engine.library import indicator_source_problem

    for node in walk(ast):
        problem = indicator_source_problem(node.name, node.args) if isinstance(node, FuncCall) else None
        if problem is not None:
            raise ExpressionError(problem)  # the per-bar loop cannot run it either
    text = ast_to_string(ast)
    if text not in _PER_BAR_LOGGED:
        _PER_BAR_LOGGED.add(text)
        logger.warning("static formula %r runs the per-bar loop (slow on long histories)", text)
    out = None
    # Hoist the row-invariant ndarray classification out of the per-bar loop (the dominant
    # per-row Python overhead), but PRESERVE matrices iteration order when building row_data:
    # RowContext._shape() infers the scalar broadcast shape from the FIRST ndarray in `data`,
    # so a 1-D per-bar array (e.g. cash_in_out, length D) must not jump ahead of the 2-D
    # per-symbol matrices (length N). Earlier hoisting inserted all 1-D entries first via
    # dict(_one_d), which flipped that shape to (D,) and broke scalar SetupScore/Number eval
    # whenever a per-bar 1-D array was present. This ordering is byte-identical to main.
    _ordered = [(k, v.ndim == 2, v) for k, v in matrices.items() if isinstance(v, np.ndarray)]
    _nd = {k: v for k, _is2d, v in _ordered}
    _f64 = np.dtype("float64")
    full_series_cache: dict[Expr, np.ndarray] = {}
    own = own_rows_of(_nd.get("C"))
    for r in range(d):
        row_data: dict[str, np.ndarray] = {k: (v[r] if is2d else v) for k, is2d, v in _ordered}
        ctx = RowContext(data=row_data, bar=r, all_data=_nd, dtype=_f64,
                         use_available_bars=use_available_bars,
                         roc_use_available_bars=roc_use_available_bars,
                         full_series_cache=full_series_cache, own_rows=own)
        val = np.asarray(eval_row(ast, ctx))
        if val.shape != (n,):
            val = val.reshape((n,))
        if out is None:
            out = np.empty((d, n), dtype=val.dtype)
        elif out.dtype == bool and val.dtype != bool:
            widened = np.empty((d, n), dtype=val.dtype)
            widened[:r] = out[:r]
            out = widened
        out[r] = val
    assert out is not None
    return out


_RUNTIME_VAR_TO_OPCODE: dict[str, int] = {
    "__commission_lifetime_sum__": codes.OP_RUNTIME_COMMISSION_LIFETIME_SUM,
    "bars_held": codes.OP_RUNTIME_BARS_HELD,
    "barsheld": codes.OP_RUNTIME_BARS_HELD,
    "fill_price": codes.OP_RUNTIME_FILL_PRICE,
    "fillprice": codes.OP_RUNTIME_FILL_PRICE,
    "fill_shares": codes.OP_RUNTIME_FILL_SHARES,
    "fillshares": codes.OP_RUNTIME_FILL_SHARES,
    "shares": codes.OP_RUNTIME_FILL_SHARES,
    "fill_value": codes.OP_RUNTIME_FILL_VALUE,
    "fillvalue": codes.OP_RUNTIME_FILL_VALUE,
    "side": codes.OP_RUNTIME_POSITION_SIDE,
    "netexp": codes.OP_RUNTIME_NET_EXP,
    "ordernetexp": codes.OP_RUNTIME_ORDER_NET_EXP,
    "order_net_exp": codes.OP_RUNTIME_ORDER_NET_EXP,
    "longexp": codes.OP_RUNTIME_LONG_EXP,
    "shortexp": codes.OP_RUNTIME_SHORT_EXP,
    "grossexp": codes.OP_RUNTIME_GROSS_EXP,
    "poscount": codes.OP_RUNTIME_POS_COUNT,
    "pendingcount": codes.OP_RUNTIME_PENDING_COUNT,
    "equity": codes.OP_RUNTIME_EQUITY,
    "cash": codes.OP_RUNTIME_CASH,
    "core_pnl": codes.OP_RUNTIME_CORE_PNL,
    "corepnl": codes.OP_RUNTIME_CORE_PNL,
    "isexit": codes.OP_RUNTIME_IS_EXIT,
    "is_exit": codes.OP_RUNTIME_IS_EXIT,
    "isstoplimitfill": codes.OP_RUNTIME_STOP_LIMIT_FILL,
    "is_stop_limit_fill": codes.OP_RUNTIME_STOP_LIMIT_FILL,
    "strategyequity": codes.OP_RUNTIME_STRATEGY_EQUITY,
    "strategy_equity": codes.OP_RUNTIME_STRATEGY_EQUITY,
    "strat_equity": codes.OP_RUNTIME_STRATEGY_EQUITY,
    "ownequity": codes.OP_RUNTIME_OWN_EQUITY,
    "own_equity": codes.OP_RUNTIME_OWN_EQUITY,
    "accountequity": codes.OP_RUNTIME_ACCOUNT_EQUITY,
    "account_equity": codes.OP_RUNTIME_ACCOUNT_EQUITY,
    "strategydrawdown": codes.OP_RUNTIME_STRATEGY_DRAWDOWN,
    "strategy_drawdown": codes.OP_RUNTIME_STRATEGY_DRAWDOWN,
    "strat_drawdown": codes.OP_RUNTIME_STRATEGY_DRAWDOWN,
    "strategydrawdownpct": codes.OP_RUNTIME_STRATEGY_DRAWDOWN,
    "strategy_drawdown_pct": codes.OP_RUNTIME_STRATEGY_DRAWDOWN,
    "strat_drawdown_pct": codes.OP_RUNTIME_STRATEGY_DRAWDOWN,
    "strategym2m": codes.OP_RUNTIME_STRATEGY_M2M,
    "strategy_m2m": codes.OP_RUNTIME_STRATEGY_M2M,
    "strat_m2m": codes.OP_RUNTIME_STRATEGY_M2M,
    "strategymae": codes.OP_RUNTIME_STRATEGY_MAE,
    "strategy_mae": codes.OP_RUNTIME_STRATEGY_MAE,
    "strat_mae": codes.OP_RUNTIME_STRATEGY_MAE,
    "strategymfe": codes.OP_RUNTIME_STRATEGY_MFE,
    "strategy_mfe": codes.OP_RUNTIME_STRATEGY_MFE,
    "strat_mfe": codes.OP_RUNTIME_STRATEGY_MFE,
    "strategydrawdowndlr": codes.OP_RUNTIME_STRATEGY_DRAWDOWN_DLR,
    "strategy_drawdown_dlr": codes.OP_RUNTIME_STRATEGY_DRAWDOWN_DLR,
    "strat_drawdown_dlr": codes.OP_RUNTIME_STRATEGY_DRAWDOWN_DLR,
    "strategydrawdownbars": codes.OP_RUNTIME_STRATEGY_DRAWDOWN_BARS,
    "strategy_drawdown_bars": codes.OP_RUNTIME_STRATEGY_DRAWDOWN_BARS,
    "strat_drawdown_bars": codes.OP_RUNTIME_STRATEGY_DRAWDOWN_BARS,
    "strategybarsperyear": codes.OP_RUNTIME_STRATEGY_BARS_PER_YEAR,
    "strategy_bars_per_year": codes.OP_RUNTIME_STRATEGY_BARS_PER_YEAR,
    "strat_bars_per_year": codes.OP_RUNTIME_STRATEGY_BARS_PER_YEAR,
    "strategybarsperquarter": codes.OP_RUNTIME_STRATEGY_BARS_PER_QUARTER,
    "strategy_bars_per_quarter": codes.OP_RUNTIME_STRATEGY_BARS_PER_QUARTER,
    "strat_bars_per_quarter": codes.OP_RUNTIME_STRATEGY_BARS_PER_QUARTER,
    "strategybarspermonth": codes.OP_RUNTIME_STRATEGY_BARS_PER_MONTH,
    "strategy_bars_per_month": codes.OP_RUNTIME_STRATEGY_BARS_PER_MONTH,
    "strat_bars_per_month": codes.OP_RUNTIME_STRATEGY_BARS_PER_MONTH,
    "strategybarsperweek": codes.OP_RUNTIME_STRATEGY_BARS_PER_WEEK,
    "strategy_bars_per_week": codes.OP_RUNTIME_STRATEGY_BARS_PER_WEEK,
    "strat_bars_per_week": codes.OP_RUNTIME_STRATEGY_BARS_PER_WEEK,
    "strategyentries": codes.OP_RUNTIME_STRATEGY_ENTRIES,
    "strategy_entries": codes.OP_RUNTIME_STRATEGY_ENTRIES,
    "strat_entries": codes.OP_RUNTIME_STRATEGY_ENTRIES,
    "strategyexits": codes.OP_RUNTIME_STRATEGY_EXITS,
    "strategy_exits": codes.OP_RUNTIME_STRATEGY_EXITS,
    "strat_exits": codes.OP_RUNTIME_STRATEGY_EXITS,
    "strategywins": codes.OP_RUNTIME_STRATEGY_WINS,
    "strategy_wins": codes.OP_RUNTIME_STRATEGY_WINS,
    "strat_wins": codes.OP_RUNTIME_STRATEGY_WINS,
    "strategylosses": codes.OP_RUNTIME_STRATEGY_LOSSES,
    "strategy_losses": codes.OP_RUNTIME_STRATEGY_LOSSES,
    "strat_losses": codes.OP_RUNTIME_STRATEGY_LOSSES,
    "strategywinpct": codes.OP_RUNTIME_STRATEGY_WIN_PCT,
    "strategy_win_pct": codes.OP_RUNTIME_STRATEGY_WIN_PCT,
    "strat_win_pct": codes.OP_RUNTIME_STRATEGY_WIN_PCT,
    "strategylosspct": codes.OP_RUNTIME_STRATEGY_LOSS_PCT,
    "strategy_loss_pct": codes.OP_RUNTIME_STRATEGY_LOSS_PCT,
    "strat_loss_pct": codes.OP_RUNTIME_STRATEGY_LOSS_PCT,
    "strategywinpctalloc": codes.OP_RUNTIME_STRATEGY_WIN_PCT_ALLOC,
    "strategy_win_pct_alloc": codes.OP_RUNTIME_STRATEGY_WIN_PCT_ALLOC,
    "strat_win_pct_alloc": codes.OP_RUNTIME_STRATEGY_WIN_PCT_ALLOC,
    "strategylosspctalloc": codes.OP_RUNTIME_STRATEGY_LOSS_PCT_ALLOC,
    "strategy_loss_pct_alloc": codes.OP_RUNTIME_STRATEGY_LOSS_PCT_ALLOC,
    "strat_loss_pct_alloc": codes.OP_RUNTIME_STRATEGY_LOSS_PCT_ALLOC,
    # G.1: trade history
    "t_profit": codes.OP_RUNTIME_T_PROFIT,
    "tprofit": codes.OP_RUNTIME_T_PROFIT,
    "last_trade_profit": codes.OP_RUNTIME_T_PROFIT,
    "t_bars_held": codes.OP_RUNTIME_T_BARS_HELD,
    "tbarsheld": codes.OP_RUNTIME_T_BARS_HELD,
    "last_trade_bars_held": codes.OP_RUNTIME_T_BARS_HELD,
    # H.3: position lifecycle
    "exitnum": codes.OP_RUNTIME_EXIT_NUM,
    "exit_num": codes.OP_RUNTIME_EXIT_NUM,
    "fillqty": codes.OP_RUNTIME_FILL_QTY,
    "fill_qty": codes.OP_RUNTIME_FILL_QTY,
    "position_shares": codes.OP_RUNTIME_POSITION_SHARES,
    "positionshares": codes.OP_RUNTIME_POSITION_SHARES,
    "unrealized_pnl": codes.OP_RUNTIME_UNREALIZED_PNL,
    "unrealizedpnl": codes.OP_RUNTIME_UNREALIZED_PNL,
    "unrealized_pct": codes.OP_RUNTIME_UNREALIZED_PCT,
    "unrealizedpct": codes.OP_RUNTIME_UNREALIZED_PCT,
    # H.4: trade excursions
    "mae": codes.OP_RUNTIME_MAE,
    "mfe": codes.OP_RUNTIME_MFE,
    # DSL phase 1: trailing watermark vars
    "high_since_entry": codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    "highsinceentry": codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    "highest_since_entry": codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    "highestsinceentry": codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    "trailing_high": codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    "trailinghigh": codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    "trail_high": codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    "trailhigh": codes.OP_RUNTIME_HIGH_SINCE_ENTRY,
    "low_since_entry": codes.OP_RUNTIME_LOW_SINCE_ENTRY,
    "lowsinceentry": codes.OP_RUNTIME_LOW_SINCE_ENTRY,
    "lowest_since_entry": codes.OP_RUNTIME_LOW_SINCE_ENTRY,
    "lowestsinceentry": codes.OP_RUNTIME_LOW_SINCE_ENTRY,
    "trailing_low": codes.OP_RUNTIME_LOW_SINCE_ENTRY,
    "trailinglow": codes.OP_RUNTIME_LOW_SINCE_ENTRY,
    "trail_low": codes.OP_RUNTIME_LOW_SINCE_ENTRY,
    "traillow": codes.OP_RUNTIME_LOW_SINCE_ENTRY,
    "close_high_since_entry": codes.OP_RUNTIME_CLOSE_HIGH_SINCE_ENTRY,
    "closehighsinceentry": codes.OP_RUNTIME_CLOSE_HIGH_SINCE_ENTRY,
    "close_low_since_entry": codes.OP_RUNTIME_CLOSE_LOW_SINCE_ENTRY,
    "closelowsinceentry": codes.OP_RUNTIME_CLOSE_LOW_SINCE_ENTRY,
}


_RUNTIME_AST_NAMES = {name.lower() for name in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES} | {'entrydate', 'rtbardate'}

_RUNTIME_TRADE_ALIAS_NAMES = {
    str(name).lower()
    for alias in FORMULA_TRADE_ALIASES
    for name in alias.aliases
}


def _float32_matrix_ids(matrices: dict[str, Any], matrix_index: dict[str, int]) -> frozenset[int]:
    return frozenset(
        matrix_index[name] for name, value in (matrices or {}).items()
        if name in matrix_index and isinstance(value, np.ndarray) and value.dtype == np.float32
    )


def flatten_expr(
    ast: Expr, matrix_index: dict[str, int], float32_matrix_ids: frozenset[int] = frozenset(),
) -> FlatExpr:
    """Lower a subset of AST nodes to `FlatExpr` opcodes.

    Supports: Number, Variable, UnaryOp, BinOp, Compare.
    Optional: Offset(Variable, Number>=0) via OP_LOOKUP_OFFSET.

    The runtime evaluates in float64, while ``compile_static`` keeps NumPy's
    float32 result for arithmetic between two float32 matrix values. Inside a
    comparison, nodes whose operands are both such values
    (``float32_matrix_ids`` lookups at the current bar, or results derived from
    them) carry ``node_values == 1.0`` and are rounded to float32, so
    ``V*C > MA(V*C, 5)`` decides a tie the same way in both evaluators.
    Constants, runtime values and shifted lookups (float64 in
    ``compile_static``) keep float64, and so do numeric results that are not
    compared (quantities, prices, fees, scores).
    """
    node_ops: list[int] = []
    node_values: list[float] = []
    node_children: list[tuple[int, int]] = []
    node_matrix_ids: list[int] = []
    float32_nodes: set[int] = set()
    compare_depth = 0

    def _emit(op: int, *, value: float = 0.0, left: int = -1, right: int = -1, matrix_id: int = -1) -> int:
        idx = len(node_ops)
        if (
            compare_depth and op in _FLOAT32_ROUNDED_OPS
            and left in float32_nodes and right in float32_nodes
        ):
            value = 1.0
            float32_nodes.add(idx)
        elif (
            (op == codes.OP_LOOKUP and matrix_id in float32_matrix_ids)
            or (op == codes.OP_NEG and left in float32_nodes)
            or (op == codes.OP_IF_ELSE and right in float32_nodes and matrix_id in float32_nodes)
        ):
            float32_nodes.add(idx)
        node_ops.append(int(op))
        node_values.append(float(value))
        node_children.append((int(left), int(right)))
        node_matrix_ids.append(int(matrix_id))
        return idx

    def _compile(node: Expr) -> int:
        nonlocal compare_depth
        match node:
            case Number(v):
                return _emit(codes.OP_CONST, value=float(v))
            case Variable(name):
                low = str(name).lower()
                if low == "true":
                    return _emit(codes.OP_CONST, value=1.0)
                if low == "false":
                    return _emit(codes.OP_CONST, value=0.0)
                if low == "nan":
                    return _emit(codes.OP_CONST, value=np.nan)
                rt = _RUNTIME_VAR_TO_OPCODE.get(low)
                if rt is not None:
                    return _emit(rt)
                mid = matrix_index.get(str(name))
                if mid is None:
                    raise KeyError(f"Unknown variable '{name}' for FlatExpr (not in matrix_index and not runtime var)")
                if mid < 0:
                    raise ValueError(f"variable '{name}' is ambiguous: matrix names differ only by case")
                return _emit(codes.OP_LOOKUP, matrix_id=int(mid))
            case Offset(inner, n_expr):
                if isinstance(inner, Variable) and isinstance(n_expr, Number):
                    off = int(n_expr.value)
                    if off < 0:
                        raise ValueError("Offset must be >= 0 for FlatExpr lowering")
                    mid = matrix_index.get(inner.name)
                    if mid is None:
                        raise KeyError(f"Unknown variable '{inner.name}' for FlatExpr offset lookup")
                    if mid < 0:
                        raise ValueError(f"variable '{inner.name}' is ambiguous: matrix names differ only by case")
                    return _emit(codes.OP_LOOKUP_OFFSET, matrix_id=int(mid), value=float(off))
                raise NotImplementedError("FlatExpr only supports Offset(Variable, literal_int>=0) currently")
            case UnaryOp(op, operand):
                c0 = _compile(operand)
                if op == "~":
                    return _emit(codes.OP_NOT, left=c0)
                if op == "-":
                    return _emit(codes.OP_NEG, left=c0)
                if op == "+":
                    return c0  # unary plus is identity
                raise ValueError(f"Unsupported unary op: {op!r}")
            case BinOp(op, left, right):
                l = _compile(left)
                r = _compile(right)
                if op == "+":
                    return _emit(codes.OP_ADD, left=l, right=r)
                if op == "-":
                    return _emit(codes.OP_SUB, left=l, right=r)
                if op == "*":
                    return _emit(codes.OP_MUL, left=l, right=r)
                if op == "/":
                    return _emit(codes.OP_DIV, left=l, right=r)
                if op == "//":
                    return _emit(codes.OP_FLOORDIV, left=l, right=r)
                if op == "%":
                    return _emit(codes.OP_MOD, left=l, right=r)
                if op == "MOD":
                    return _emit(codes.OP_RT_MOD, left=l, right=r)
                if op == "&":
                    return _emit(codes.OP_AND, left=l, right=r)
                if op == "|":
                    return _emit(codes.OP_OR, left=l, right=r)
                raise ValueError(f"Unsupported binary op: {op!r}")
            case Compare(op, left, right):
                compare_depth += 1
                l = _compile(left)
                r = _compile(right)
                compare_depth -= 1
                if op == ">":
                    return _emit(codes.OP_GT, left=l, right=r)
                if op == "<":
                    return _emit(codes.OP_LT, left=l, right=r)
                if op == ">=":
                    return _emit(codes.OP_GE, left=l, right=r)
                if op == "<=":
                    return _emit(codes.OP_LE, left=l, right=r)
                if op == "==":
                    return _emit(codes.OP_EQ, left=l, right=r)
                if op == "!=":
                    return _emit(codes.OP_NE, left=l, right=r)
                raise ValueError(f"Unsupported compare op: {op!r}")
            case FuncCall(name, args):
                fn = str(name).strip().lower()
                if fn == "combined":
                    if len(args) != 1:
                        raise ValueError("combined(x) requires exactly 1 argument")
                    return _compile(args[0])
                if fn == "extern":
                    # Extern is a dependency marker, stripped before flattening.
                    raise ValueError("Extern() cannot be evaluated as a FlatExpr value")
                if fn in {"if", "iif", "iff"}:
                    if len(args) != 3:
                        raise ValueError("if(cond,a,b) requires exactly 3 arguments")
                    cond = _compile(args[0])
                    a = _compile(args[1])
                    b = _compile(args[2])
                    return _emit(codes.OP_IF_ELSE, left=cond, right=a, matrix_id=b)
                if fn in {"max", "min", "rt_max", "rt_min"}:
                    if len(args) < 2:
                        raise ValueError(f"{fn}() requires at least 2 arguments")
                    # Comparisons carry NaN. RTS calls keep that missing If
                    # result; Python/PTS calls add explicit missing-value tests.
                    cur = _compile(args[0])
                    for nxt in args[1:]:
                        b = _compile(nxt)
                        cond_ab = _emit(codes.OP_GE if fn in {"max", "rt_max"} else codes.OP_LE, left=cur, right=b)
                        normal = _emit(codes.OP_IF_ELSE, left=cond_ab, right=cur, matrix_id=b)
                        if fn in {"rt_min", "rt_max"}:
                            # A missing comparison produces a missing If result.
                            cur = normal
                            continue
                        with_b = _emit(codes.OP_IF_ELSE, value=1.0, left=b, right=normal, matrix_id=cur)
                        cur = _emit(codes.OP_IF_ELSE, value=1.0, left=cur, right=with_b, matrix_id=b)
                    return cur
                if fn == "nz" and len(args) in {1, 2}:
                    x = _compile(args[0])
                    replacement = _compile(args[1]) if len(args) == 2 else _emit(codes.OP_CONST, value=0.0)
                    return _emit(codes.OP_IF_ELSE, value=1.0, left=x, right=x, matrix_id=replacement)
                if fn == "pow":
                    if len(args) != 2:
                        raise ValueError("pow(x, y) requires exactly 2 arguments")
                    x = _compile(args[0])
                    y = _compile(args[1])
                    return _emit(codes.OP_POW, left=x, right=y)
                if fn == "abs":
                    if len(args) != 1:
                        raise ValueError("abs(x) requires exactly 1 argument")
                    x = _compile(args[0])
                    zero = _emit(codes.OP_CONST, value=0.0)
                    cond = _emit(codes.OP_GE, left=x, right=zero)
                    neg = _emit(codes.OP_NEG, left=x)
                    return _emit(codes.OP_IF_ELSE, left=cond, right=x, matrix_id=neg)
                raise NotImplementedError(f"Unsupported function call in FlatExpr: {fn}()")
            case CrossAgg():
                raise NotImplementedError("CrossAgg must be hoisted/handled before flattening")
        raise TypeError(f"Unexpected AST node: {node!r}")

    root = _compile(ast)
    _ = root
    n_nodes = len(node_ops)
    return FlatExpr(
        node_ops=np.asarray(node_ops, dtype=np.int8),
        node_values=np.asarray(node_values, dtype=np.float64),
        node_children=np.asarray(node_children, dtype=np.int32),
        node_matrix_ids=np.asarray(node_matrix_ids, dtype=np.int32),
        n_nodes=int(n_nodes),
    )


def _assert_field_runtime_contract(ast: Expr, field_name: str | None) -> None:
    if field_name == "setup_score":
        from photontest.engine.library import _UNIVERSE_CORREL_FUNCS

        for node in walk(ast):
            if (isinstance(node, FuncCall)
                    and node.name.lower() in _UNIVERSE_CORREL_FUNCS and node.args
                    and any(isinstance(child, Variable) and (
                        child.name.lower() == "isorder"
                        or canonical_runtime_identifier(child.name) is not None
                    ) for child in walk(node.args[0]))):
                raise ValueError(
                    f"{node.name} runtime filters are not supported in setup_score; "
                    "use a static Data/Library filter"
                )
    for node in walk(ast):
        if isinstance(node, FuncCall) and node.name.lower() == 'extern' and any(
            isinstance(child, Variable) and child.name.lower() in {'prevexitstop', 'prevexitlimit'}
            for child in walk(node)
        ):
            raise ValueError('PrevExitStop/PrevExitLimit in Extern are refused: scoped evaluation order is not supported')
    # The inner Shares value belongs to the referenced strategy scope, not to
    # the outer entry field.  The Extern contract validates this narrow form;
    # mask it only while applying the outer field's runtime-identifier rules.
    unsettled = unsettled_current_period_message(ast, field_name)
    if unsettled:
        raise ValueError(unsettled)
    for node in walk(ast):
        netpct_stddev_bars(node)  # refuses an n that is not a constant from 2 to 2000
    if field_name != "setup_skip" and any(isinstance(node, Variable) and node.name.lower() in {"ordernetexp", "order_net_exp"}
                                          for node in walk(ast)):
        # OrderNetExp is the exposure of the orders a SetupSkip's allocation pass schedules; no other field is
        # evaluated in that pass, and both engines read 0 there
        raise ValueError(f"{field_name or 'expression'} does not support runtime identifiers: OrderNetExp")
    contract_ast = _strip_extern_calls(ast, preserve_flat_scope=False)
    unsupported = find_unsupported_runtime_identifiers(contract_ast, field_name)
    if unsupported:
        joined = ", ".join(unsupported)
        raise ValueError(f"{field_name} does not support runtime identifiers: {joined}")




def _contains_runtime_aggregate_func(ast: Expr) -> bool:
    for node in walk(ast):
        if isinstance(node, Variable) and node.name.lower() in {'prevexitstop', 'prevexitlimit'}:
            return True
        if isinstance(node, FuncCall) and str(node.name).lower() in {
            "rt_assert",
            "positionsum",
            "ordersum",
            "setupsum",
            "tradestatavg",
            "tradestatmin",
            "tradestatmax",
            "tradestatsum",
            "tradestatstddev",
        }:
            return True
        if _is_runtime_scope_extern(node) or _is_runtime_flat_scope_extern(node):
            return True
    return False


def _entry_setup_static_gate(ast: Expr, matrices: dict[str, Any]) -> np.ndarray | ClockRows | None:
    """Reuse the most selective static conjunct before runtime setup reads."""
    names = {str(name).lower(): value for name, value in matrices.items()}

    def conjuncts(node: Expr) -> Iterable[Expr]:
        if isinstance(node, BinOp) and node.op == "&":
            yield from conjuncts(node.left)
            yield from conjuncts(node.right)
        else:
            yield node

    selected: np.ndarray | ClockRows | None = None
    fewest_true: int | None = None
    for node in conjuncts(ast):
        if not isinstance(node, Variable):
            continue
        if node.name.lower() == "__strategy_clock_decision_1d":
            continue  # Already checked by the scheduled strategy clock.
        value = names.get(node.name.lower())
        if not _is_runtime_matrix(value):
            continue
        if isinstance(value, ClockRows):
            row_counts = np.bincount(value.bar_to_row, minlength=len(value.values))
            true_count = int(np.dot(row_counts, np.count_nonzero(value.values, axis=1)))
        else:
            true_count = int(np.count_nonzero(value))
        if fewest_true is None or true_count < fewest_true:
            selected = value
            fewest_true = true_count
            if true_count == 0:
                break
    # a NaN cell is no signal, as in the static entry matrix (_boolify_matrix)
    if isinstance(selected, ClockRows):
        return ClockRows(values=_boolify_matrix(np.asarray(selected.values)), bar_to_row=selected.bar_to_row)
    if selected is not None:
        return _boolify_matrix(np.asarray(selected))
    return selected


def _reduce_uniform_true_entry_or(ast: Expr, matrices: dict[str, Any]) -> Expr:
    """Remove a flat-position check when its alternative is true on every row."""
    names = {str(name).lower(): value for name, value in matrices.items()}

    def rewrite(node: Expr) -> Expr:
        if not isinstance(node, BinOp):
            return node
        if node.op == "&":
            return BinOp("&", rewrite(node.left), rewrite(node.right))
        if node.op == "|":
            for dynamic, static in ((node.left, node.right), (node.right, node.left)):
                if not (_is_runtime_flat_scope_extern(dynamic) and isinstance(static, Variable)):
                    continue
                value = names.get(static.name.lower())
                # Missing cells are not true (CMP-05): only finite nonzero rows remove the check.
                if isinstance(value, ClockRows):
                    present = np.unique(value.bar_to_row)
                    rows = np.asarray(value.values[present], dtype=np.float64)
                    all_true = bool(np.all(np.isfinite(rows) & (rows != 0.0)))
                else:
                    rows = np.asarray(value, dtype=np.float64) if _is_runtime_matrix(value) else None
                    all_true = bool(rows is not None and np.all(np.isfinite(rows) & (rows != 0.0)))
                if all_true:
                    return Number(1.0)
        return node

    return rewrite(ast)


def _can_compile_reduced_entry_static(ast: Expr, runtime_vars: Iterable[str]) -> bool:
    if classify_expression(ast, runtime_vars) != "matrix" or _contains_runtime_aggregate_func(ast):
        return False
    return not any(
        isinstance(node, Offset) and not isinstance(node.n, Number)
        for node in walk(ast)
    )


def compile_expression(
    expr: str | Expr | None,
    runtime_vars: Iterable[str],
    matrices: dict[str, Any],
    *,
    field_name: str | None = None,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
) -> CompiledExpr:
    if expr is None:
        raise ValueError("compile_expression() requires a non-empty expression (got None)")
    ast = parse_expression(expr) if isinstance(expr, str) else expr
    if any(isinstance(node, Variable) and node.name.lower() in {'prevexitstop', 'prevexitlimit'}
           for node in walk(ast)):
        _assert_field_runtime_contract(ast, field_name)
    issues = special_form_issues(ast, field_name)
    if issues:
        raise ValueError("; ".join(issue.message for issue in issues))
    ast = normalize_compile_ast(ast)
    ast = _rewrite_portfolio_intrinsics(ast)
    for node in walk(ast):
        if isinstance(node, FuncCall) and str(node.name).lower() == "sum":
            if any(classify_expression(arg, runtime_vars) == "ast" for arg in node.args):
                raise ValueError(
                    f"dynamic Sum(..., BarsHeld) is supported only in commission; got {field_name or 'unscoped expression'}"
                )
    _assert_field_runtime_contract(ast, field_name)
    if _contains_runtime_aggregate_func(ast):
        raise NotImplementedError("Runtime aggregate helper requires fallback evaluation")
    if any(
        isinstance(node, Variable)
        and str(node.name).lower() in _RUNTIME_TRADE_ALIAS_NAMES
        and str(node.name).lower() not in _RUNTIME_VAR_TO_OPCODE
        for node in walk(ast)
    ):
        raise NotImplementedError("Trade-record aliases require fallback evaluation")
    if any(isinstance(node, Variable) and node.name.lower() in _RUNTIME_AST_NAMES for node in walk(ast)):
        raise NotImplementedError("Source statistic and calendar runtime reads require AST evaluation")
    kind = classify_expression(ast, runtime_vars)
    if kind == "matrix":
        matrix = compile_static(ast, matrices, use_available_bars=use_available_bars,
                                roc_use_available_bars=roc_use_available_bars)
        return CompiledExpr(kind="matrix", matrix=matrix)
    for node in walk(ast):
        if isinstance(node, CrossAgg):
            raise NotImplementedError("Dynamic compilation does not support CrossAgg after lowering")
    m_index = build_matrix_index(matrices)
    return CompiledExpr(kind="ast", ast=flatten_expr(ast, m_index, _float32_matrix_ids(matrices, m_index)))


def _compile_commission_lifetime_sum(
    expression: str | Expr,
    runtime_vars: Iterable[str],
    matrices: dict[str, Any],
) -> tuple[FlatExpr, FlatExpr] | None:
    """Compile the single supported runtime rolling sum in a commission formula."""
    ast = parse_expression(expression) if isinstance(expression, str) else expression
    ast = normalize_compile_ast(ast)
    ast = _rewrite_portfolio_intrinsics(ast)
    sum_calls = [node for node in walk(ast)
                 if isinstance(node, FuncCall) and str(node.name).lower() == "sum"]
    if not sum_calls:
        return None
    runtime = tuple(runtime_vars)
    dynamic = [node for node in sum_calls if
               len(node.args) != 2 or classify_expression(node, runtime) == "ast"]
    if not dynamic:
        return None
    if (len(sum_calls) != 1 or len(dynamic) != 1 or len(dynamic[0].args) != 2
            or not isinstance(dynamic[0].args[1], Variable)
            or str(dynamic[0].args[1].name).lower() not in {"barsheld", "bars_held"}):
        raise ValueError(
            "commission dynamic Sum supports exactly one non-nested Sum(expr, BarsHeld)"
        )
    if any(isinstance(node, Variable) and str(node.name).lower() == "__commission_lifetime_sum__"
           for node in walk(ast)):
        raise ValueError("commission uses reserved internal identifier")
    issues = special_form_issues(ast, "commission")
    if issues:
        raise ValueError("; ".join(issue.message for issue in issues))
    _assert_field_runtime_contract(ast, "commission")
    inner = dynamic[0].args[0]

    def replace(node: Expr) -> Expr:
        if node is dynamic[0]:
            return Variable("__commission_lifetime_sum__")
        match node:
            case BinOp(op, left, right):
                return BinOp(op, replace(left), replace(right))
            case Compare(op, left, right):
                return Compare(op, replace(left), replace(right))
            case UnaryOp(op, operand):
                return UnaryOp(op, replace(operand))
            case FuncCall(name, args):
                return FuncCall(name, tuple(replace(arg) for arg in args))
            case Offset(operand, amount):
                return Offset(replace(operand), replace(amount))
            case _:
                return node

    matrix_index = build_matrix_index(matrices)
    float32_ids = _float32_matrix_ids(matrices, matrix_index)
    return (flatten_expr(replace(ast), matrix_index, float32_ids),
            flatten_expr(inner, matrix_index, float32_ids))


def _boolify_matrix(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == bool:
        return arr
    base = np.asarray(arr)
    if ((base.dtype.kind in "iu" or base.dtype in (np.float32, np.float64))
            and (base.flags.c_contiguous or base.flags.f_contiguous)):
        # One pass: finite and nonzero, in the input's memory order (as the ufunc chain below).
        order = "C" if base.flags.c_contiguous else "F"
        out = np.empty(base.shape, dtype=np.bool_, order=order)
        _nonzero_finite(base.ravel(order=order), out.ravel(order=order))
        return out
    a = np.asarray(arr, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        a = np.where(np.isfinite(a), a, 0.0)
    return np.asarray(a, dtype=bool)



def _runtime_score_ast(expr: str | Expr, field_name: str) -> Expr:
    """543 P1-b6 (row 12/27): a StrategyScore or EntryScore reading the source statistics (S.TWEQ, S.NetPct[1], ...)
    or a calendar runtime name runs on the AST evaluator, as an ExitQty reading them does (_compile_optional_expr).
    A runtime aggregate helper this path would meet (Extern(@scope, ...), PositionSum, SetupSum, TradeStat*) keeps
    its refusal: RealTest re-scores at each turn (realtest_guide.txt 20346-20349), both cores once per bar (row 12
    step 2, NATIVE-PENDING), so a book read that moves between turns has no proven value."""
    node = normalize_compile_ast(parse_expression(expr) if isinstance(expr, str) else expr)
    node = _rewrite_portfolio_intrinsics(node)
    if _contains_runtime_aggregate_func(node):
        raise NotImplementedError(f"Runtime aggregate helper in {field_name} requires per-turn evaluation")
    _assert_field_runtime_contract(node, field_name)
    return node


def _compile_optional_expr(strat: Any, attr_name: str,
                           runtime_vars: Iterable[str],
                           matrices: dict[str, Any], *,
                           use_available_bars: bool = False,
                           roc_use_available_bars: bool = False) -> "FlatExpr | Expr | None":
    """Compile optional expressions; source-statistic exit quantities retain their AST."""
    expr = getattr(strat, attr_name, None)
    if expr is None or not str(expr).strip():
        return None
    node = normalize_compile_ast(parse_expression(expr) if isinstance(expr, str) else expr)
    node = _rewrite_portfolio_intrinsics(node)
    # A name the field contract forbids (e.g. Shares in ExitQty) has no value on this
    # field's evaluation path and would silently read 0: refuse it on every path.
    _assert_field_runtime_contract(node, attr_name)
    if attr_name in {'exit_qty', 'exit_stop_qty', 'exit_limit_qty'}:
        if any(isinstance(item, Variable) and item.name.lower() in _RUNTIME_AST_NAMES for item in walk(node)):
            return node
    comp = compile_expression(expr, runtime_vars, matrices, use_available_bars=use_available_bars,
                              roc_use_available_bars=roc_use_available_bars)
    if comp.kind == "ast" and comp.ast is not None:
        return comp.ast
    ast_node = parse_expression(str(expr)) if isinstance(expr, str) else expr
    ast_node = normalize_compile_ast(ast_node)
    ast_node = _rewrite_portfolio_intrinsics(ast_node)
    m_index = build_matrix_index(matrices)
    return flatten_expr(ast_node, m_index, _float32_matrix_ids(matrices, m_index))


_FLOAT32_ROUNDED_OPS = frozenset({codes.OP_ADD, codes.OP_SUB, codes.OP_MUL, codes.OP_DIV})


def _flatten_static_expr(ast: Expr, matrices: dict[str, Any]) -> FlatExpr:
    """Flatten a static formula for runtime evaluation, lowering indicator calls.

    Names that indicator lowering would rewrite (e.g. a library item ``atr14``) are
    preserved, so they keep reading their own matrix instead of the ``atr_14`` indicator.
    """
    shorthand_names = {
        node.name for node in walk(ast)
        if isinstance(node, Variable) and lower_indicator_calls(node) is not node
    }
    lowered = lower_indicator_calls(ast, preserve_names=shorthand_names)
    m_index = build_matrix_index(matrices)
    return flatten_expr(lowered, m_index, _float32_matrix_ids(matrices, m_index))


def _use_realtest_entry_time_defaults(options: dict[str, Any] | None) -> bool:
    return realtest_bundle_active(options)


def _fill_latency_bars_option(options: dict[str, Any] | None) -> int:
    """fill_latency_bars as the driver reads it (an unreadable value is 0, off)."""
    try:
        return int((options or {}).get("fill_latency_bars", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _entry_quantity_expr_uses_fill_bar(options: dict[str, Any] | None) -> bool:
    raw = (options or {}).get("entry_quantity_expr_timing") or "setup_bar"
    return str(raw).strip().lower() == "fill_bar"


def _timeframe_code(value: Any) -> str | None:
    """A bar size's canonical code ('hourly' and '1h' are one clock), None when it has none."""
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    try:
        return _normalize_timeframe_code(str(value), field_name="timeframe")
    except ValueError:
        return None


def owner_dated_values(strat: Any, field: str, label: str, dates: Any, d: int, start: int) -> np.ndarray | None:
    """Dated owner amounts (FeesList, CashList) on each test day's first bar, a (d,) row; None without the list.
    The Rust lowering (spec.py) reads the same rows."""
    authored = getattr(strat, field, None)
    if authored is None:
        return None
    name = str(getattr(strat, "name", getattr(strat, "strategy_name", "strategy")))
    if bool(getattr(strat, "is_tracker", False)):
        raise ValueError(f"{name}: {label} does not support Benchmark/tracker ownership")
    import pandas as pd
    if dates is None:
        raise ValueError(f"{name}: {label} requires dated execution bars")
    calendar = pd.DatetimeIndex(dates).normalize()
    first_rows = np.flatnonzero(np.r_[True, calendar[1:] != calendar[:-1]])
    first_rows = first_rows[first_rows >= start]
    if 0 <= start < d and (first_rows.size == 0 or first_rows[0] != start):
        # A mid-session analysis start is still the first actual test
        # day; its omitted hourly startup fee must not shift to tomorrow.
        first_rows = np.r_[start, first_rows]
    active_days = calendar[first_rows]
    values = np.zeros(d, np.float64)
    for date_value, amount in authored:
        day = pd.Timestamp(date_value).normalize()
        if day.tz is None:  # a plain date is the bars' own local day
            day = day.tz_localize(calendar.tz, ambiguous=True, nonexistent="shift_forward")
        value = float(amount)
        if not np.isfinite(value):
            raise ValueError(f"{name}: {label} requires finite amounts")
        if len(active_days) == 0 or day < active_days[0] or day > active_days[-1]:
            continue
        index = int(active_days.searchsorted(day))
        # Native hourly startup discards fees on the first test day; PhotonTest books them (Wave Q10).
        values[int(first_rows[index])] += value
    return values


def compile_portfolio(strategies: list[Any], matrices: dict[str, Any], *args: Any,
                      learn_names: Iterable[str] = (), **kwargs: Any) -> CompiledPortfolio:
    token = _DEFINED_NAMES.set(frozenset(str(name).lower() for name in matrices))
    try:
        with keep_learn_calls(learn_names):
            return _compile_portfolio(strategies, matrices, *args, **kwargs)
    finally:
        _DEFINED_NAMES.reset(token)


def _compile_portfolio(
    strategies: list[Any],
    matrices: dict[str, Any],
    options: dict[str, Any] | None,
    initial_capital: float,
    dates: Any | None = None,
    symbols: Any | None = None,
    warning_sink: Callable[[dict[str, Any]], None] | None = None,
    strategy_clock_plans: tuple[Any, ...] | None = None,
    strategy_symbol_clock_plans: tuple[tuple[Any, ...] | None, ...] | None = None,
    execution_bar_starts: Any | None = None,
    strategy_clock_windows: tuple[Any, ...] | None = None,
    strategy_symbol_clock_windows: tuple[tuple[Any, ...] | None, ...] | None = None,
    default_execution_symbol_mask: np.ndarray | None = None,
    coarse_execution_bindings: CoarseExecutionBindings | None = None,
    generated_definitions: dict[str, Any] | None = None,
) -> CompiledPortfolio:
    _ = dates
    # Run paths apply vars before preparation; this covers direct callers and is
    # a no-op once applied.
    strategies = apply_strategy_vars(list(strategies))
    # Public run paths have already inlined parameters. Validate every history
    # count here before either loop fallback or core can truncate it to an int.
    for strategy in strategies:
        for field in STRATEGY_EXPRESSION_FIELDS:
            expression = getattr(strategy, field, None)
            if (not isinstance(expression, (str, Expr))
                or 'futuresmargin' not in str(expression).lower()):
                continue
            ast = _rewrite_portfolio_intrinsics(parse_expression(expression)
                                               if isinstance(expression, str) else expression)
            for node in walk(ast):
                if (isinstance(node, Offset) and isinstance(node.expr, Variable)
                    and node.expr.name.lower() == 'rtfuturesmargin'):
                    count = node.n.value if isinstance(node.n, Number) else None
                    if count is None or not np.isfinite(count) or count < 0 or not float(count).is_integer():
                        raise ValueError('FuturesMargin history offset requires a finite nonnegative integer literal or resolved parameter')
    opts = dict(options or {})
    permissive_data = str(opts.get("data_validation_mode", "strict")).strip().lower() in {"warn", "off"}
    window_options = {
        "use_available_bars": bool(opts.get("rt_library_use_available_bars",
                                            opts.get("use_available_bars", False))),
        "roc_use_available_bars": bool(opts.get("_roc_use_available_bars", False)),
    }
    use_prev = bool(opts.get("use_prev_bar_for_entries", True))
    # Live only: the last row is the completed decision bar and the entry fills on
    # the next bar, so every order-mode entry field keeps its own row whatever the
    # entry time. Target strategies keep their existing rows.
    live_entry_row_is_decision_bar = bool(
        opts.get("live_entry_row_is_decision_bar", False)
    )
    use_realtest_entry_time_defaults = _use_realtest_entry_time_defaults(opts)
    entry_quantity_expr_uses_fill_bar = _entry_quantity_expr_uses_fill_bar(opts)
    strict_exceptions = bool(opts.get("strict_exceptions", False))
    allow_legacy_combined_identity = bool(
        opts.get("allow_legacy_combined_identity", False)
    )

    def _emit_compile_warning(
        *,
        handler: str,
        exc: Exception,
        fallback_action: str,
        strategy: str | None = None,
        expression: str | None = None,
    ) -> None:
        payload = {
            "stage": "compile",
            "handler": handler,
            "strategy": strategy,
            "symbol": None,
            "bar": None,
            "expression": expression,
            "exception_type": type(exc).__name__,
            "fallback_action": fallback_action,
            "message": str(exc),
        }
        if warning_sink is not None:
            warning_sink(payload)
            return
        if strict_exceptions:
            detail = f"compile/{handler} failed"
            if strategy:
                detail += f" for strategy={strategy}"
            if expression:
                detail += f" expression={expression!r}"
            raise RuntimeError(f"{detail}: {type(exc).__name__}: {exc}") from exc

        warnings.warn(
            f'compile/{handler} failed: {type(exc).__name__}: {exc}; {fallback_action}',
            UserWarning,
            stacklevel=3,
        )

    def _coerce_compile_int_option(
        *,
        key: str,
        default: int,
        handler: str,
        fallback_action: str,
        minimum: int | None = None,
    ) -> int:
        raw_value = opts.get(key, default)
        try:
            value = int(default if raw_value is None else raw_value)
        except Exception as exc:
            _emit_compile_warning(
                handler=handler,
                exc=exc,
                fallback_action=fallback_action,
                expression=key,
            )
            return int(default)
        if minimum is not None and value < minimum:
            _emit_compile_warning(
                handler=handler,
                exc=ValueError(f"{key} resolved below minimum {minimum} ({value!r})"),
                fallback_action=fallback_action,
                expression=key,
            )
            return int(default)
        return int(value)

    def _apply_strategy_symbol_scope(
        *,
        strategy: Any,
        strategy_name: str,
        entry_signals: np.ndarray,
        setup_scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Apply the normal compiled-route trade-eligibility scope.

        Formula and ranking matrices have already been evaluated over the full cache.
        This does not restrict that universe; it only prevents out-of-scope execution on
        normal compiled routes. Hand-built CompiledPortfolio runs and Python hooks are
        outside this contract.
        """
        strategy_symbols = getattr(strategy, "symbols", None)
        if not strategy_symbols and default_execution_symbol_mask is None:
            return entry_signals, setup_scores, None
        if symbols is None:
            raise ValueError(
                f"Strategy '{strategy_name}' declares symbols but compile_portfolio "
                "received no symbol column names"
            )
        if strategy_symbols:
            allowed = set(strategy_symbols)
            eligible = np.asarray(
                [symbol in allowed for symbol in symbols],
                dtype=bool,
            )
        else:
            eligible = np.asarray(default_execution_symbol_mask, dtype=bool)
            if eligible.shape != (len(symbols),):
                raise ValueError(
                    "default execution symbol mask must match symbol columns"
                )
        return (
            np.where(eligible[np.newaxis, :], entry_signals, False),
            np.where(eligible[np.newaxis, :], setup_scores, -np.inf),
            eligible,
        )

    start_idx = _coerce_compile_int_option(
        key="start_idx",
        default=0,
        handler="start_idx_option",
        fallback_action="fallback_to_zero_start_idx",
        minimum=0,
    )
    opts["start_idx"] = int(start_idx)

    entry_order_days = _coerce_compile_int_option(
        key="entry_order_days",
        default=1,
        handler="entry_order_days_option",
        fallback_action="fallback_to_default_entry_order_days",
        minimum=0,
    )
    opts["entry_order_days"] = int(entry_order_days)

    entry_order_calendar_days = _coerce_compile_int_option(
        key="entry_order_calendar_days",
        default=0,
        handler="entry_order_calendar_days_option",
        fallback_action="disable_calendar_working_orders_in_compiler",
        minimum=0,
    )
    opts["entry_order_calendar_days"] = int(entry_order_calendar_days)

    d, n = _infer_dn(matrices)

    compiled_strats: list[CompiledStrategy] = []
    reduced_entry_strategies: list[CompiledStrategy] = []
    entry_signals_packed = PackedSignalRows.empty(len(strategies), d, n)
    score_rows: list[np.ndarray] = []
    score_bar_to_row = np.full((len(strategies), d), -1, dtype=np.int32)
    skip_packed: list[np.ndarray | None] = []
    lex_packed: list[np.ndarray | None] = []
    category_packed: list[np.ndarray | None] = []
    category_caps: list[int] = []
    has_category_expression = False
    sides: list[int] = []
    extern_dep_names: list[list[str]] = []

    runtime_vars = set(_RUNTIME_VAR_TO_OPCODE.keys()) | _RUNTIME_TRADE_ALIAS_NAMES | _RUNTIME_AST_NAMES
    static_exit_stops: dict[Expr, CompiledExpr] = {}
    static_lookups: dict[str, str] = {}

    def _flatten_static_or_lookup(node: Expr, matrix: np.ndarray | None = None) -> FlatExpr:
        """A static formula beyond FlatExpr's few functions (Avg, Sqrt, clamp...) reads its
        precomputed matrix through one lookup."""
        try:
            return _flatten_static_expr(node, matrices)
        except NotImplementedError:
            pass
        return flatten_expr(Variable(_static_lookup_name(node, matrix)), build_matrix_index(matrices))

    def _static_lookup_name(node: Expr, matrix: np.ndarray | None = None) -> str:
        nonlocal matrices
        text = ast_to_string(node)
        name = static_lookups.get(text)
        if name is None:
            if matrix is None:
                matrix = compile_static(_rewrite_portfolio_intrinsics(normalize_compile_ast(node)),
                                        matrices, **window_options)
            names = _sorted_2d_matrix_names(matrices)
            # Sorts after every existing name, so matrix ids already compiled stay valid.
            name = f"{names[-1] if names else ''}~static{len(static_lookups)}"
            matrices = {**matrices, name: np.asarray(matrix, dtype=np.float64)}
            static_lookups[text] = name
        return name

    if strategy_clock_plans is not None and len(strategy_clock_plans) != len(strategies):
        raise ValueError("strategy clock plan count must match strategy count")
    # The daily grid's own plans (a clock binding alone): "no bar means no setup" (P7-L M2) holds as without a plan.
    # Beside a Weekly or Monthly strategy the old path stays (the Rust core refuses that case).
    grid_plans_only = daily_grid_plans(strategy_clock_plans)
    if strategy_symbol_clock_plans and len(strategy_symbol_clock_plans) != len(strategies):
        raise ValueError("strategy symbol clock plan count must match strategy count")

    rt_source_settlement_rows: np.ndarray | None = None
    source_last_rows: np.ndarray | None = None
    if bool(opts.get("rt_source_lifecycle", False)) and strategy_clock_plans is not None:
        rt_source_settlement_rows = np.full(
            (len(strategies), n), -1, dtype=np.int32
        )
        source_ohlc = tuple(np.asarray(matrices[field_name]) for field_name in "OHLC")
        coarse_columns = np.empty(0, dtype=np.int32)
        coarse_lifetime = None
        if coarse_execution_bindings is not None:
            coarse_columns = np.asarray(
                coarse_execution_bindings.symbol_indices, dtype=np.int32
            )
            coarse_lifetime = np.asarray(
                coarse_execution_bindings.source_lifetime, dtype=np.bool_
            )
        source_last_rows = np.full(n, -1, dtype=np.int32)
        for source_row in range(d):
            source_present = np.logical_or.reduce(
                tuple(~np.isnan(values[source_row]) for values in source_ohlc)
            )
            if coarse_lifetime is not None:
                source_present[coarse_columns] = coarse_lifetime[source_row]
            source_last_rows[source_present] = int(source_row)

    has_category_feature = any(
        getattr(strategy, "category", None) is not None
        or getattr(strategy, "max_same_cat", None) is not None
        for strategy in strategies
    )
    if has_category_feature and (
        opts.get("max_same_cat", 0) not in (None, 0) or "symbol_categories" in opts
    ):
        raise ValueError(
            "strategy Category/MaxSameCat cannot be combined with legacy max_same_cat "
            "or symbol_categories options"
        )
    # Tracker and real rows never share category counts or pyramid adds (E.4),
    # so each side is checked on its own.
    for tracker_side in (False, True):
        side = [
            strategy for strategy in strategies
            if bool(getattr(strategy, "is_tracker", False)) is tracker_side
        ]
        if any(
            getattr(strategy, "category", None) is not None
            or getattr(strategy, "max_same_cat", None) is not None
            for strategy in side
        ) and any(
            bool(getattr(strategy, "allow_pyramid", False))
            or int(getattr(strategy, "max_pyramid", 0) or 0) > 0
            for strategy in side
        ):
            raise ValueError("strategy category caps cannot be combined with pyramiding")

    category_cache: dict[str, np.ndarray | ClockRows] = {}
    round_step_matrix_cache: dict[tuple[str, str], np.ndarray] = {}
    prepared_category_cache: dict[tuple[str, bool], np.ndarray] = {}
    normalized_category_cache: dict[tuple[str, bool, int], np.ndarray] = {}
    carried_entry_rows: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    scheduled_source_rows_cache: dict[tuple[int, tuple[int, ...], str, bool, bool], np.ndarray] = {}
    gathered_entry_score_cache: dict[tuple[str, int], np.ndarray] = {}
    retained_rows_by_sample: dict[tuple[Any, ...], list[np.ndarray]] = {}
    entry_bar_available = None
    supplied_positive_close = None

    def _entry_bar_availability() -> np.ndarray:
        nonlocal entry_bar_available
        if entry_bar_available is None:
            prices = tuple(matrices[field] for field in "OHLC")
            entry_bar_available = np.logical_and.reduce([
                np.isfinite(price) & (price > 0.0) for price in prices
            ])
            if permissive_data:
                entry_bar_available &= ohlc_in_range_mask(*prices)
        return entry_bar_available

    def _supplied_positive_close() -> np.ndarray:
        nonlocal supplied_positive_close
        if supplied_positive_close is None:
            close = np.asarray(matrices["C"])
            supplied_positive_close = np.isfinite(close) & (close > 0.0)
        return supplied_positive_close

    def share_identical_rows(values: np.ndarray) -> np.ndarray:
        """Return an earlier bit-identical retained float64 block, else keep this one.

        Retained compiled rows are never written in place; the simulation copies
        score rows before any runtime write. Strategy variants that share a
        quantity, price or score formula can therefore hold one read-only array.
        """
        if values.dtype != np.float64 or not values.flags.c_contiguous or values.ndim != 2:
            return values
        sample = values[:: max(1, values.shape[0] // 16)]
        key = (values.shape, hash(sample.tobytes()))
        bits = values.view(np.uint64)
        for candidate in retained_rows_by_sample.get(key, ()):
            if np.array_equal(candidate.view(np.uint64), bits):
                return candidate
        values.setflags(write=False)
        retained_rows_by_sample.setdefault(key, []).append(values)
        return values

    for strategy_index, s in enumerate(strategies):
        strat = s
        name = str(getattr(strat, "name", getattr(strat, "strategy_name", "strategy")))
        from photontest.engine.strategy_clock import normalize_strategy_bar_size
        # Compiled clock: "daily" is the test grid (no weekly/monthly calendar path); a Daily clock
        # arrives as decision_timeframe "1d" (normalize_strategy_clock).
        bar_size = normalize_strategy_bar_size(getattr(strat, "bar_size", None)) or "daily"
        clock_plan = (
            strategy_clock_plans[strategy_index]
            if strategy_clock_plans is not None
            else None
        )
        symbol_clock_plans = (
            strategy_symbol_clock_plans[strategy_index]
            if strategy_symbol_clock_plans
            else None
        )
        if symbol_clock_plans is not None:
            if len(symbol_clock_plans) != n:
                raise ValueError(
                    f"strategy {name!r}: symbol clock plan count must match symbol count"
                )
            if clock_plan is None:
                raise ValueError(
                    f"strategy {name!r}: symbol clock plans require a representative clock plan"
                )
        if (bar_size != "daily" or getattr(strat, "decision_timeframe", None) is not None) and clock_plan is None:
            raise ValueError(
                f"strategy {name!r} with an explicit clock requires expression preparation and a clock plan"
            )
        scheduled_clock = bool(
            clock_plan is not None and clock_plan.scheduled_period_ends is not None
        )
        # On a coarse calendar clock (a Daily, Weekly or Monthly period spanning several
        # base rows) a close-time rule exit fills at the period's end at the symbol's last close
        # there (RealTest jobs 1cd7de82, a222bfd8, e4c462a0); each decision row (a complete
        # period's end) maps to its period's first row
        period_close_start_rows = None
        if clock_plan is not None and symbol_clock_plans is None and (
            clock_plan.bar_size in CALENDAR_BAR_SIZES
        ) and bool(np.any(
            np.asarray(clock_plan.period_end_base_row) > np.asarray(clock_plan.period_start_base_row)
        )):
            period_close_start_rows = np.where(
                np.asarray(clock_plan.decision_mask, dtype=np.bool_),
                np.asarray(clock_plan.period_start_base_row, dtype=np.int32),
                np.int32(-1),
            ).astype(np.int32)
            period_close_start_rows.setflags(write=False)
        compiled_decision_mask = (
            np.asarray(clock_plan.decision_mask, dtype=np.bool_)
            if clock_plan is not None
            else None
        )
        owner_period_index = None
        order_expiry_rows = None
        day_session_index = None
        day_order_expiry_rows = None
        next_open_source_rows = None
        next_close_source_rows = None
        entry_order_tif = getattr(strat, "entry_order_tif", None)
        exit_stop_tif = getattr(strat, "exit_stop_tif", None)
        exit_limit_tif = getattr(strat, "exit_limit_tif", None)
        needs_day_tif = "day" in {
            entry_order_tif,
            exit_stop_tif,
            exit_limit_tif,
        }
        if symbol_clock_plans is not None:
            scheduled_clock = all(
                getattr(plan, "scheduled_period_ends", None) is not None
                for plan in symbol_clock_plans
            )
            if not scheduled_clock:
                raise ValueError(
                    f"strategy {name!r}: heterogeneous symbol clocks require scheduled period ends"
                )
            if execution_bar_starts is None:
                raise ValueError(
                    f"strategy {name!r}: heterogeneous symbol clocks require physical source starts"
                )
            compiled_decision_mask = np.stack(
                [np.asarray(plan.decision_mask, dtype=np.bool_) for plan in symbol_clock_plans],
                axis=1,
            )
            owner_period_index = np.stack(
                [
                    np.asarray(plan.higher_timeframe_row_index, dtype=np.int32)
                    for plan in symbol_clock_plans
                ],
                axis=1,
            )
            next_open_source_rows = np.stack(
                [
                    build_next_open_source_rows(
                        plan.decision_mask, plan.next_execution_row
                    )
                    for plan in symbol_clock_plans
                ],
                axis=1,
            )
            next_close_source_rows = np.stack(
                [
                    build_next_close_source_rows(
                        plan.decision_mask, plan.higher_timeframe_row_index,
                        plan.available_period_index, exits=True,
                    )
                    for plan in symbol_clock_plans
                ],
                axis=1,
            )
            order_expiry_rows = np.stack(
                [
                    build_scheduled_order_expiry_rows(
                        execution_bar_starts,
                        plan.scheduled_period_ends,
                        plan.higher_timeframe_row_index,
                    )
                    for plan in symbol_clock_plans
                ],
                axis=1,
            )
            if needs_day_tif:
                symbol_windows = (
                    strategy_symbol_clock_windows[strategy_index]
                    if strategy_symbol_clock_windows
                    else None
                )
                if symbol_windows is None:
                    common_windows = (
                        strategy_clock_windows[strategy_index]
                        if strategy_clock_windows
                        else None
                    )
                    if common_windows is None:
                        raise ValueError(
                            f"strategy {name!r}: Day TIF requires strategy trading windows"
                        )
                    symbol_windows = tuple(common_windows for _ in range(n))
                if len(symbol_windows) != n:
                    raise ValueError(
                        f"strategy {name!r}: symbol trading-window count must match symbol count"
                    )
                window_maps = [
                    build_scheduled_window_maps(execution_bar_starts, windows)
                    for windows in symbol_windows
                ]
                day_session_index = np.stack([item[0] for item in window_maps], axis=1)
                day_order_expiry_rows = np.stack(
                    [item[1] for item in window_maps], axis=1
                )
            for matrix, label in (
                (compiled_decision_mask, "decision"),
                (owner_period_index, "owner-period"),
                (next_open_source_rows, "NextOpen source"),
                (next_close_source_rows, "NextClose source"),
                (order_expiry_rows, "expiry"),
                (day_session_index, "Day session"),
                (day_order_expiry_rows, "Day expiry"),
            ):
                if matrix is None:
                    continue
                if matrix.shape != (d, n):
                    raise ValueError(
                        f"strategy {name!r}: heterogeneous {label} map must be (D,N)"
                    )
        elif scheduled_clock:
            next_open_source_rows = build_next_open_source_rows(
                clock_plan.decision_mask,
                clock_plan.next_execution_row,
            )
            next_close_source_rows = build_next_close_source_rows(
                clock_plan.decision_mask,
                clock_plan.higher_timeframe_row_index,
                clock_plan.available_period_index,
                exits=True,
            )
            if needs_day_tif:
                common_windows = (
                    strategy_clock_windows[strategy_index]
                    if strategy_clock_windows
                    else None
                )
                if common_windows is None or execution_bar_starts is None:
                    raise ValueError(
                        f"strategy {name!r}: Day TIF requires strategy trading windows and physical source starts"
                    )
                day_session_index, day_order_expiry_rows = build_scheduled_window_maps(
                    execution_bar_starts, common_windows
                )

        # Native held controls: Weekly NextClose rules use the preceding
        # week's decision at the following week's close on the legacy grid too.
        if not scheduled_clock and clock_plan is not None and bar_size == "weekly":
            next_close_source_rows = build_next_close_source_rows(
                clock_plan.decision_mask, clock_plan.higher_timeframe_row_index, exits=True,
            )

        if rt_source_settlement_rows is not None:
            assert source_last_rows is not None
            plans_for_symbols = (
                symbol_clock_plans
                if symbol_clock_plans is not None
                else tuple(clock_plan for _ in range(n))
            )
            for symbol_index, symbol_plan in enumerate(plans_for_symbols):
                source_last_row = int(source_last_rows[symbol_index])
                if (
                    source_last_row < 0
                    or symbol_plan is None
                    or not bool(getattr(symbol_plan, "is_daily", False))
                ):
                    continue
                source_periods = np.asarray(
                    symbol_plan.higher_timeframe_row_index, dtype=np.int64
                )
                period_end_rows = np.asarray(
                    symbol_plan.period_end_base_row, dtype=np.int64
                )
                period_complete_raw = getattr(symbol_plan, "period_complete", None)
                period_complete = (
                    np.asarray(period_complete_raw, dtype=np.bool_).reshape(-1)
                    if period_complete_raw is not None
                    else np.empty(0, dtype=np.bool_)
                )
                source_period = int(source_periods[source_last_row])
                if not (
                    0 <= source_period < len(period_complete)
                    and bool(period_complete[source_period])
                    and source_last_row < len(period_end_rows)
                ):
                    continue
                settlement_row = int(period_end_rows[source_last_row])
                if source_last_row <= settlement_row < d - 1:
                    rt_source_settlement_rows[
                        strategy_index, symbol_index
                    ] = settlement_row
        scheduled_source_rows = None
        # Strategy vars were already substituted into every field (apply_strategy_vars).
        def _strategy_expr(field: str):
            return getattr(strat, field, None)
        # The formulas as authored, before clock preparation hid their inputs behind generated names.
        authored_timing = getattr(strat, "_authored_same_bar_fields", {})

        side_raw = getattr(strat, "side", "long")
        position_mode = str(getattr(strat, "position_mode", "orders") or "orders").strip().lower()
        if position_mode not in {"orders", "target"}:
            raise ValueError(f"strategy {name!r} position_mode must be 'orders' or 'target'")
        if position_mode == "target" or bool(getattr(strat, "allow_pyramid", False)):
            for field_name in STRATEGY_EXPRESSION_FIELDS:
                expression = _strategy_expr(field_name)
                if expression is None or not any(alias in str(expression).casefold()
                                                for alias in ("t.reason", "t.valuein", "t.valueout")):
                    continue
                root = parse_expression(normalize_expression(expression)) if isinstance(expression, str) else expression
                for node in walk(root):
                    if isinstance(node, Variable) and node.name.casefold() in {"t.reason", "t.valuein", "t.valueout"}:
                        raise ValueError(f"{node.name} does not support target or pyramid lot identity")
        side = 1
        if isinstance(side_raw, str):
            side = 1 if side_raw.lower() == "long" else -1
        else:
            side = 1 if float(side_raw) >= 0 else -1
        max_positions = int(getattr(strat, "max_positions", 1))
        max_setups_raw = _strategy_expr("max_setups")
        max_setups_int: int | None = None
        max_setups_ast: FlatExpr | None = None
        max_setups_fallback_ast = None
        if max_setups_raw is not None and str(max_setups_raw).strip() != "":
            if isinstance(max_setups_raw, (int, np.integer)):
                max_setups_int = int(max_setups_raw)
            else:
                s_raw = str(max_setups_raw)
                try:
                    max_setups_int = int(np.floor(float(s_raw) + 0.5))
                except Exception:
                    try:
                        expr = normalize_expression(s_raw, source="photontest", resolve_functions=True)
                        ast_max = _rewrite_portfolio_intrinsics(
                            _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(expr))),
                            preserve_aggregate_funcs=True,
                        )
                        _assert_supported_extern_contract(ast_max, "max_setups")
                        _assert_field_runtime_contract(ast_max, "max_setups")
                        if _contains_runtime_aggregate_func(ast_max):
                            raise NotImplementedError("max_setups aggregate runtime fallback")
                        comp = compile_expression(ast_max, runtime_vars, matrices, field_name="max_setups", **window_options)
                        if comp.kind == "ast" and comp.ast is not None and int(np.max(comp.ast.node_matrix_ids)) < 0:
                            max_setups_ast = comp.ast
                        else:
                            # reads bar data: evaluated on the runtime path at the setup row
                            max_setups_fallback_ast = ast_max
                    except NotImplementedError:
                        max_setups_fallback_ast = ast_max
                    except Exception as exc:
                        raise ValueError(f"strategy {name!r}: invalid max_setups {s_raw!r}: {exc}") from exc
        qty_type = str(getattr(strat, "qty_type", "percent"))
        quantity = float(getattr(strat, "quantity", 0.0))
        qty_price = getattr(strat, "qty_price", None)
        if qty_price not in (None, "order_price", "fill_price"):
            raise ValueError(f"qty_price must be 'order_price', 'fill_price' or None, got {qty_price!r}")
        allow_missing_bar = getattr(strat, "allow_missing_bar", None)
        allow_no_volume = getattr(strat, "allow_no_volume", None)
        for field_name, value in (
            ("allow_missing_bar", allow_missing_bar),
            ("allow_no_volume", allow_no_volume),
        ):
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{field_name} must be True, False, or None")

        def _compile_round_step(field_name: str) -> tuple[float | None, np.ndarray | None]:
            raw_value = _strategy_expr(field_name)
            if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
                return None, None
            try:
                scalar = float(raw_value)
            except (TypeError, ValueError):
                scalar = None
            if scalar is not None:
                if not np.isfinite(scalar) or scalar < 0.0:
                    raise ValueError(
                        f"strategy {name!r}: {field_name} must be finite and non-negative"
                    )
                return float(scalar), None

            cache_key = (field_name, raw_value) if isinstance(raw_value, str) else None
            if cache_key is not None and cache_key in round_step_matrix_cache:
                return None, round_step_matrix_cache[cache_key]

            ast = (
                parse_expression(raw_value)
                if isinstance(raw_value, str)
                else raw_value
            )
            _assert_supported_extern_contract(ast, field_name)
            compiled_round = compile_expression(
                ast, runtime_vars, matrices, field_name=field_name,
                **window_options,
            )
            if compiled_round.kind != "matrix" or compiled_round.matrix is None:
                raise ValueError(
                    f"strategy {name!r}: {field_name} supports static data and "
                    "parameter expressions only"
                )
            round_matrix = np.asarray(compiled_round.matrix, dtype=np.float64)
            if np.any(np.isfinite(round_matrix) & (round_matrix < 0.0)):
                raise ValueError(
                    f"strategy {name!r}: {field_name} must be non-negative"
                )
            if field_name == "price_round" and reads_unopened_bar(authored_timing.get(field_name, ast), opts):
                # The step rounds opening and intrabar fills and order levels too, so a formula that may read
                # the bar's own H/L/C/V takes its last completed value (Wave Q3): the step of the symbol's
                # previous observed bar, NaN included; rows where the symbol has no bar are skipped, not filled.
                observed = np.logical_and.reduce([
                    np.isfinite(matrices[field]) & (matrices[field] > 0)
                    for field in ("O", "H", "L", "C") if field in matrices
                ] or [np.ones(round_matrix.shape, dtype=bool)])
                rows = np.broadcast_to(np.arange(round_matrix.shape[0]).reshape(-1, *([1] * (round_matrix.ndim - 1))),
                                       round_matrix.shape)
                last_observed = np.full(round_matrix.shape, -1)
                last_observed[1:] = np.maximum.accumulate(np.where(observed, rows, -1), axis=0)[:-1]
                round_matrix = np.where(
                    last_observed >= 0,
                    np.take_along_axis(round_matrix, np.maximum(last_observed, 0), axis=0),
                    np.nan,
                )
            if cache_key is not None:
                round_matrix = round_matrix.view()
                round_matrix.setflags(write=False)
                round_step_matrix_cache[cache_key] = round_matrix
            return None, round_matrix

        qty_round, qty_round_matrix = _compile_round_step("qty_round")
        price_round, price_round_matrix = _compile_round_step("price_round")
        quantity_expr = _strategy_expr("quantity_expr")
        if (entry_quantity_expr_uses_fill_bar and position_mode != "target"
                and isinstance(quantity_expr, (str, Expr)) and str(quantity_expr).strip()
                and reads_unopened_bar(authored_timing.get("quantity_expr", quantity_expr), opts)):
            # Wave D5: the fill bar's open is known when the entry is sized there; its high, low, close
            # and volume are not (the shared look-ahead detector, as for same-bar entries).
            raise ValueError(
                f"strategy {name!r}: entry_quantity_expr_timing='fill_bar' sizes the entry on the fill bar, "
                "but its quantity formula reads that bar's high, low, close or volume (look-ahead); read only "
                "the fill bar's open and earlier bars ([1] or more), or use 'setup_bar'"
            )
        if position_mode == "target" and isinstance(quantity_expr, str):
            from photontest.engine.driver_runtime import validate_target_runtime_identifiers
            validate_target_runtime_identifiers(quantity_expr)
            quantity_expr = re.sub(
                r"\bShares\b", "position_shares", quantity_expr, flags=re.IGNORECASE
            )
        category_expr = _strategy_expr("category")
        daily_setup_expr = _strategy_expr("daily_setup")
        max_same_category_raw = getattr(strat, "max_same_cat", None)
        if max_same_category_raw is None:
            max_same_category = None
        else:
            try:
                max_same_category = int(max_same_category_raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"strategy {name!r} MaxSameCat must be a nonnegative integer"
                ) from exc
            if max_same_category < 0 or float(max_same_category_raw) != float(max_same_category):
                raise ValueError(
                    f"strategy {name!r} MaxSameCat must be a nonnegative integer"
                )
        if max_same_category is not None and (
            category_expr is None or not str(category_expr).strip()
        ):
            raise ValueError(f"strategy {name!r} MaxSameCat requires Category")

        daily_setup_matrix = None
        if daily_setup_expr is not None and str(daily_setup_expr).strip():
            daily_setup_ast = parse_expression(daily_setup_expr)
            if not (
                scheduled_clock
                and isinstance(daily_setup_ast, Variable)
                and daily_setup_ast.name.startswith("__strategy_clock_1d_")
                and daily_setup_ast.name.endswith("_prior_session")
            ):
                raise ValueError(
                    f"strategy {name!r}: DailySetup requires prepared prior-session context"
                )
            daily_setup_matrix = _boolify_matrix(
                compile_static(daily_setup_ast, matrices, **window_options)
            )
            daily_setup_matrix.setflags(write=False)

        entry_setup = _strategy_expr("entry_setup")
        setup_score = _strategy_expr("setup_score")
        setup_skip = _strategy_expr("setup_skip")
        entry_limit_expr = _strategy_expr("entry_limit")
        entry_stop_expr = _strategy_expr("entry_stop")
        limit_extra_expr = _strategy_expr("limit_extra")
        exit_limit_expr = _strategy_expr("exit_limit")
        exit_stop_expr = _strategy_expr("exit_stop")
        exit_rule_expr = _strategy_expr("exit_rule")
        if (normalize_exit_rule_time(getattr(strat, "exit_time", None) or opts.get("exit_time")) == "session_close"
                and str(opts.get("timeframe") or "1d").strip().lower() not in {"1d", "d1", "daily"}
                and str(getattr(strat, "exit_qty", None) or "").strip()):
            raise ValueError(f"{name}: exit_time 'session_close' closes the whole position at the session close; a partial exit quantity (exit_qty) is not supported with it")
        if position_mode == "target":
            if normalize_exit_rule_time(getattr(strat, "exit_time", None) or opts.get("exit_time")) == "session_close":
                raise ValueError(f"{name}: exit_time 'session_close' is not supported in target mode")
            for skip_field in ("setup_skip", "entry_skip"):
                skip_value = _strategy_expr(skip_field)
                if skip_value is not None and str(skip_value).strip():
                    # target decisions have no setup or entry step to skip
                    raise ValueError(f"target strategy {name!r} does not support {skip_field}")
            entry_setup = None
            entry_limit_expr = None
            entry_stop_expr = None
            limit_extra_expr = None
            exit_limit_expr = None
            exit_stop_expr = None
            exit_rule_expr = None
        has_price_order = entry_limit_expr is not None or entry_stop_expr is not None
        entry_time = resolve_entry_time(
            getattr(strat, "entry_time", None),
            has_price_order=has_price_order,
            apply_realtest_defaults=use_realtest_entry_time_defaults or scheduled_clock,
            default=None,
        )
        if entry_time == "next_close" and _fill_latency_bars_option(opts) > 0:
            # NC-7 (owner 2026-10-02): a latent NextClose entry filled at a later bar's open
            raise ValueError(
                f"strategy {name!r}: fill_latency_bars is not supported with "
                "entry_time='next_close'"
            )
        exit_time = normalize_exit_rule_time(getattr(strat, "exit_time", None), default=None)
        exit_limit_time = normalize_exit_order_time(
            getattr(strat, "exit_limit_time", None),
            default=None,
            field_name="exit_limit_time",
        )
        exit_stop_time = normalize_exit_order_time(
            getattr(strat, "exit_stop_time", None),
            default=None,
            field_name="exit_stop_time",
        )
        if getattr(strat, "target_events", None) is not None:
            raise ValueError(
                f"strategy {name!r}: target_events runs on the Rust core only "
                "(core='rust_only'; the Python engine has no event-timed targets)"
            )
        if position_mode == "target":
            if quantity_expr is None or not str(quantity_expr).strip():
                raise ValueError(
                    f"target strategy {name!r} requires explicit quantity_expr"
                )
            target_entry_time = entry_time or "next_open"
            target_exit_time = exit_time or "next_open"
            if target_entry_time != target_exit_time:
                raise ValueError(
                    f"target strategy {name!r} entry_time and exit_time must match"
                )
            entry_time = target_entry_time
            exit_time = target_exit_time
        if scheduled_clock:
            scheduled_market_entry = bool(
                entry_time in {"next_open", "this_close", "next_close"}
                and not has_price_order
                and qty_type in {"shares", "percent", "pct"}
            )
            scheduled_price_entry = bool(
                entry_time == "intraday"
                and has_price_order
                and qty_type in {"shares", "percent", "pct"}
            )
            scheduled_target = bool(
                position_mode == "target"
                and entry_time in {"next_open", "this_close", "next_close"}
                and not has_price_order
                and limit_extra_expr is None
            )
            if not (scheduled_target or scheduled_market_entry or scheduled_price_entry):
                raise ValueError(
                    f"strategy {name!r}: scheduled clock execution currently supports "
                    "fixed-share/percent market entries, fixed-share/percent Intraday "
                    "price entries, or common-clock target strategies"
                )
            source_route = (
                id(clock_plan),
                tuple(id(plan) for plan in symbol_clock_plans or ()),
                str(entry_time),
                getattr(strat, "allow_missing_bar", None) is not False,
                position_mode == "target",
            )
            scheduled_source_rows = scheduled_source_rows_cache.get(source_route)
            if scheduled_source_rows is None:
                if symbol_clock_plans is None:
                    scheduled_source_rows = build_scheduled_entry_source_rows(
                        clock_plan.decision_mask,
                        clock_plan.next_execution_row,
                        entry_time=str(entry_time),
                        higher_timeframe_row_index=clock_plan.higher_timeframe_row_index,
                        available_period_index=clock_plan.available_period_index,
                    )
                else:
                    scheduled_source_rows = np.stack(
                        [
                            build_scheduled_entry_source_rows(
                                plan.decision_mask,
                                plan.next_execution_row,
                                entry_time=str(entry_time),
                                higher_timeframe_row_index=plan.higher_timeframe_row_index,
                                available_period_index=plan.available_period_index,
                            )
                            for plan in symbol_clock_plans
                        ],
                        axis=1,
                    )
                scheduled_source_rows.setflags(write=False)
                if (
                    scheduled_market_entry
                    and position_mode != "target"
                    and entry_time in {"next_open", "next_close"}
                ):
                    # f7a: a symbol lacking some base bars fills where RealTest fills it
                    # (build_missing_bar_source_rows); the common rows stay when no fill moves.
                    # Target strategies (DynamicSizing) keep the common rows: not settled.
                    # Only a coarse clock (a period spanning several base rows, e.g. Daily on
                    # hourly bars): on its native clock a strategy keeps its own
                    # allow_missing_bar policy (carry_missing below). Per-symbol Session plans
                    # route each symbol on its own plan (8c: they dropped such an order).
                    available = _entry_bar_availability()
                    column_plans = symbol_clock_plans or (clock_plan,)
                    if not bool(available.all()) and any(bool(np.any(
                        np.asarray(plan.period_end_base_row) > np.asarray(plan.period_start_base_row)
                    )) for plan in column_plans):
                        def _missing_bar_rows(plan, available):
                            return build_missing_bar_source_rows(
                                plan.decision_mask,
                                plan.next_execution_row,
                                plan.higher_timeframe_row_index,
                                plan.period_start_base_row,
                                plan.period_end_base_row,
                                available,
                                entry_time=str(entry_time),
                                carry_periods=source_route[3],
                                available_period_index=plan.available_period_index,
                            )
                        if symbol_clock_plans is None:
                            per_symbol_rows = _missing_bar_rows(clock_plan, available)
                            common_rows = scheduled_source_rows[:, None]
                        else:
                            per_symbol_rows = np.column_stack([
                                _missing_bar_rows(plan, available[:, column:column + 1])[:, 0]
                                for column, plan in enumerate(symbol_clock_plans)
                            ]).astype(np.int32)
                            common_rows = scheduled_source_rows
                        if not bool(np.all(per_symbol_rows == common_rows)):
                            per_symbol_rows.setflags(write=False)
                            scheduled_source_rows = per_symbol_rows
                scheduled_source_rows_cache[source_route] = scheduled_source_rows
            if int(opts.get("fill_latency_bars", 0) or 0) != 0:
                raise ValueError(
                    f"strategy {name!r}: scheduled fill latency is not yet implemented"
                )
        deps_s: set[str] = set()
        for expr in (entry_setup, setup_score, setup_skip, quantity_expr):
            if expr is None:
                continue
            if isinstance(expr, str) and not expr.strip():
                continue
            for dep in extract_extern_deps(expr):
                deps_s.add(dep)
        extern_dep_names.append(sorted(deps_s))

        quantity_matrix = None
        quantity_ast = None
        quantity_fallback_ast = None
        if quantity_expr is not None and str(quantity_expr).strip():
            ast_qty = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(quantity_expr) if isinstance(quantity_expr, str) else quantity_expr))
            _assert_supported_extern_contract(
                ast_qty,
                "quantity_expr",
                allow_legacy_combined_identity=allow_legacy_combined_identity,
            )
            ast_qty = _rewrite_portfolio_intrinsics(_strip_extern_calls(ast_qty), preserve_aggregate_funcs=True)
            _assert_field_runtime_contract(
                ast_qty, None if position_mode == "target" else "quantity_expr"
            )
            try:
                if _contains_runtime_aggregate_func(ast_qty):
                    raise NotImplementedError("quantity_expr aggregate runtime fallback")
                if scheduled_source_rows is not None and position_mode != "target" and not entry_quantity_expr_uses_fill_bar:
                    quantity_matrix = _clock_variable(ast_qty, matrices, runtime_vars)
                if quantity_matrix is None:
                    qty_comp = compile_expression(
                        ast_qty,
                        runtime_vars,
                        matrices,
                        field_name=None if position_mode == "target" else "quantity_expr",
                        **window_options,
                    )
                    if qty_comp.kind == "matrix":
                        quantity_matrix = np.asarray(qty_comp.matrix, dtype=np.float64)
                        quantity_ast = None
                    else:
                        quantity_matrix = None
                        quantity_ast = qty_comp.ast
            except NotImplementedError:
                quantity_fallback_ast = ast_qty

        shift_entry_context = bool(use_prev)
        if entry_time is not None:
            shift_entry_context = entry_time != "this_close"
        live_decision_row = live_entry_row_is_decision_bar and position_mode != "target"
        if live_decision_row:
            shift_entry_context = False
        if (not shift_entry_context and entry_time is None and not live_decision_row
                and (has_price_order or str(opts.get("price_on_market") or "open").lower() != "close")):
            same_bar_reads = same_bar_entry_unopened_fields(strat, opts, generated_definitions)
            if same_bar_reads:
                # Wave Q4: the signal bar's own H/L/C/V would decide an order filled at that bar's open or intrabar.
                raise ValueError(
                    f"strategy {name!r}: use_prev_bar_for_entries=False without an explicit entry_time fills at "
                    f"the signal bar's open or intrabar, but {', '.join(same_bar_reads)} read that bar's high, "
                    "low, close or volume (look-ahead); set entry_time ('this_close', 'next_open', "
                    "'next_close'), read the value with a [1] lag, or keep use_prev_bar_for_entries=True"
                )

        entry_source_rows = scheduled_source_rows
        carry_from_malformed_setup = False
        missing_policy = getattr(strat, "allow_missing_bar", None)
        # Weekly NextOpen fills at the first available symbol bar
        # of the next week under both AllowMissingBar policies. The legacy
        # daily-grid clock uses the same source-row routing as scheduled clocks.
        if (
            not scheduled_clock
            and clock_plan is not None
            and bar_size == "weekly"
            and entry_time == "next_open"
            and not has_price_order
            and not live_decision_row
        ):
            entry_source_rows = build_missing_bar_source_rows(
                clock_plan.decision_mask,
                clock_plan.next_execution_row,
                clock_plan.higher_timeframe_row_index,
                clock_plan.period_start_base_row,
                clock_plan.period_end_base_row,
                _entry_bar_availability(),
                entry_time="next_open",
                carry_periods=missing_policy is not False,
                available_period_index=clock_plan.available_period_index,
            )
            if position_mode == "target":
                scheduled_source_rows = entry_source_rows
        resolved_clock = str(clock_plan.bar_size if clock_plan is not None else opts.get("timeframe", "1d")).lower()
        # A written AllowMissingBar (True or False) carries a NextOpen/Intraday order of the test's
        # bar size to the symbol's next bar on every intraday bar size, as RealTest does (native
        # bar_policy 1h controls; 8c 30m controls, tt_rules/amb_test_clock); unset keeps PhotonTest's
        # default (no carry). A Daily clock carries for True (False: the coarse route above). On a
        # coarser intraday clock (4h, or 1h over 30m bars) a market order takes the coarse
        # missing-bar route above, and a price order carries here for True.
        # (8c: only 1h bars carried; other bar sizes never.)
        carry_missing = missing_policy is not None and (
            (resolved_clock in {"1d", "daily"} or has_price_order) and missing_policy is True
            or resolved_clock not in {"1d", "daily"}
            and _timeframe_code(resolved_clock) == _timeframe_code(opts.get("timeframe", "1d"))
        )
        # An entry without a written time that is decided on the bar before fills on the next bar too.
        carry_missing = carry_missing and position_mode != "target" and (
            entry_time in {"next_open", "intraday"} or entry_time is None and bool(use_prev))
        if carry_missing and not live_decision_row:
            available = _entry_bar_availability()
            carry_from_malformed_setup = permissive_data and not scheduled_clock and symbol_clock_plans is None
            route_key = (id(clock_plan), tuple(id(plan) for plan in symbol_clock_plans or ()))
            entry_source_rows = carried_entry_rows.get(route_key)
            if entry_source_rows is None:
                # A coarse decision needs a bar of the symbol in the period it decides (its period bar is
                # built from the bars it has), not on its last or publication row (1e, Q6).
                if symbol_clock_plans is None:
                    decisions = clock_plan.decision_mask if scheduled_clock else np.ones(d, dtype=bool)
                    destinations = clock_plan.next_execution_row if scheduled_clock else np.r_[np.arange(1, d), -1]
                    entry_source_rows = build_next_open_source_rows(
                        decisions, destinations, bar_available=available, carry_missing=True,
                        decision_period_rows=decision_period_rows(
                            clock_plan.decision_mask, clock_plan.higher_timeframe_row_index,
                            clock_plan.available_period_index,
                        ) if scheduled_clock else None,
                    )
                else:
                    entry_source_rows = np.column_stack([
                        build_next_open_source_rows(
                            plan.decision_mask, plan.next_execution_row,
                            bar_available=available[:, column:column + 1], carry_missing=True,
                            decision_period_rows=decision_period_rows(
                                plan.decision_mask, plan.higher_timeframe_row_index, plan.available_period_index,
                            ),
                        )[:, 0]
                        for column, plan in enumerate(symbol_clock_plans)
                    ])
                entry_source_rows.setflags(write=False)
                carried_entry_rows[route_key] = entry_source_rows
            if scheduled_clock:
                scheduled_source_rows = entry_source_rows
        elif carry_missing:
            # Live decides at the last row and fills on the next session, which the frame
            # does not hold yet. Map each row to the setup the backtest carries to the
            # following (virtual, always available) bar, so a symbol missing at the
            # decision row reads the setup it carried there.
            extended = build_next_open_source_rows(
                np.ones(d + 1, dtype=bool),
                np.r_[np.arange(1, d + 1), -1],
                bar_available=np.vstack([_entry_bar_availability(), np.ones((1, n), dtype=bool)]),
                carry_missing=True,
            )
            entry_source_rows = np.ascontiguousarray(extended[1:])
            entry_source_rows.setflags(write=False)

        category_values = None
        category_key: str | None = None
        if category_expr is not None and str(category_expr).strip():
            has_category_expression = True
            category_ast = _rewrite_ergonomic_helpers(
                lower_indicator_calls(
                    parse_expression(category_expr)
                    if isinstance(category_expr, str)
                    else category_expr
                )
            )
            _assert_supported_extern_contract(category_ast, "category")
            category_ast = _rewrite_portfolio_intrinsics(
                _strip_extern_calls(category_ast)
            )
            _assert_field_runtime_contract(category_ast, "category")
            category_key = repr(category_ast)
            cached_category = category_cache.get(category_key)
            if cached_category is None:
                cached_category = _clock_variable(category_ast, matrices, runtime_vars) if entry_source_rows is not None else None
                if cached_category is None:
                    cached_category = np.asarray(
                        compile_static(category_ast, matrices, **window_options), dtype=np.float64
                    )
                    cached_category.setflags(write=False)
                category_cache[category_key] = cached_category
            if entry_source_rows is None:
                if isinstance(cached_category, ClockRows):
                    cached_category = cached_category.dense()
                prepared_category_key = (category_key, bool(shift_entry_context))
                category_values = prepared_category_cache.get(prepared_category_key)
                if category_values is None:
                    category_values = cached_category
                    if shift_entry_context and d > 0:
                        shifted_category = np.zeros_like(category_values, dtype=np.float64)
                        if d > 1:
                            shifted_category[1:] = category_values[:-1]
                        category_values = shifted_category
                    category_values.setflags(write=False)
                    prepared_category_cache[prepared_category_key] = category_values

        entry_setup_fallback_ast = None
        entry_setup_static_gate = None
        reduced_entry_or = False
        try:
            if position_mode == "target":
                entry_mat = np.zeros((d, n), dtype=bool)
            elif isinstance(entry_setup, str):
                ast_entry_src = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(entry_setup)))
                _assert_supported_extern_contract(ast_entry_src, "entry_setup")
                ast_entry = _rewrite_portfolio_intrinsics(
                    _strip_extern_calls(ast_entry_src),
                    preserve_aggregate_funcs=any(
                        _is_runtime_scope_extern(node)
                        or _is_runtime_flat_scope_extern(node)
                        for node in walk(ast_entry_src)
                    ) or reads_book(ast_entry_src, "entry_setup"),
                )
                _assert_field_runtime_contract(ast_entry, "entry_setup")
                reduced_entry = _reduce_uniform_true_entry_or(ast_entry, matrices)
                if reduced_entry != ast_entry and _can_compile_reduced_entry_static(reduced_entry, runtime_vars):
                    entry_setup_fallback_ast = ast_entry  # Retain until scope validation.
                    reduced_entry_or = True
                    entry_setup_static_gate = _boolify_matrix(compile_static(reduced_entry, matrices, **window_options))
                    entry_mat = np.zeros((d, n), dtype=bool)
                elif _contains_runtime_aggregate_func(ast_entry):
                    entry_setup_fallback_ast = ast_entry
                    entry_setup_static_gate = _entry_setup_static_gate(ast_entry, matrices)
                    entry_mat = np.zeros((d, n), dtype=bool)
                else:
                    entry_mat = _boolify_matrix(compile_static(ast_entry, matrices, **window_options))
            elif isinstance(entry_setup, Expr):
                ast_entry_src = _rewrite_ergonomic_helpers(lower_indicator_calls(entry_setup))
                _assert_supported_extern_contract(ast_entry_src, "entry_setup")
                ast_entry = _rewrite_portfolio_intrinsics(
                    _strip_extern_calls(ast_entry_src),
                    preserve_aggregate_funcs=any(
                        _is_runtime_scope_extern(node)
                        or _is_runtime_flat_scope_extern(node)
                        for node in walk(ast_entry_src)
                    ) or reads_book(ast_entry_src, "entry_setup"),
                )
                _assert_field_runtime_contract(ast_entry, "entry_setup")
                reduced_entry = _reduce_uniform_true_entry_or(ast_entry, matrices)
                if reduced_entry != ast_entry and _can_compile_reduced_entry_static(reduced_entry, runtime_vars):
                    entry_setup_fallback_ast = ast_entry  # Retain until scope validation.
                    reduced_entry_or = True
                    entry_setup_static_gate = _boolify_matrix(compile_static(reduced_entry, matrices, **window_options))
                    entry_mat = np.zeros((d, n), dtype=bool)
                elif _contains_runtime_aggregate_func(ast_entry):
                    entry_setup_fallback_ast = ast_entry
                    entry_setup_static_gate = _entry_setup_static_gate(ast_entry, matrices)
                    entry_mat = np.zeros((d, n), dtype=bool)
                else:
                    entry_mat = _boolify_matrix(compile_static(ast_entry, matrices, **window_options))
            else:
                entry_mat = np.zeros((d, n), dtype=bool)
        except ExpressionError as exc:
            raise _expression_error_with_context(
                exc,
                strategy_name=name,
                field_name="entry_setup",
                matrices=matrices,
            ) from exc

        if (clock_plan is None or grid_plans_only) and position_mode != "target" and "C" in matrices:
            # P7-L M2: no bar on a row means no setup on that row (RealTest evaluates a symbol only on its
            # bars); calendar values and carried-forward reads such as C[1] stay false there.
            if permissive_data:
                # A later order may read the supplied positive close on a
                # malformed observation. A same-row order needs executable OHLC.
                has_bar = (_supplied_positive_close() if shift_entry_context or live_decision_row
                           else _entry_bar_availability())
            else:
                has_bar = np.isfinite(np.asarray(matrices["C"], dtype=np.float64))
            entry_mat = entry_mat & has_bar
            if entry_setup_fallback_ast is not None or entry_setup_static_gate is not None:
                gate = entry_setup_static_gate
                if isinstance(gate, ClockRows):
                    gate = np.asarray(gate.values)[np.asarray(gate.bar_to_row, dtype=np.int64)]
                entry_setup_static_gate = has_bar if gate is None else np.asarray(gate, dtype=bool) & has_bar

        if carry_from_malformed_setup:
            # A malformed row may supersede a carried order only if it can
            # supply a setup of its own. Keep the normal route for valid rows.
            available = _entry_bar_availability()
            extra_decisions = _supplied_positive_close() & ~available
            if extra_decisions.any():
                gate = entry_mat if entry_setup_fallback_ast is None else entry_setup_static_gate
                if isinstance(gate, ClockRows):
                    gate = gate.dense()
                if gate is not None:
                    extra_decisions &= np.asarray(gate, dtype=np.bool_)
                if extra_decisions.any():
                    entry_source_rows = build_next_open_source_rows(
                        np.ones(d, dtype=bool), np.r_[np.arange(1, d), -1],
                        bar_available=available, carry_missing=True,
                        decision_bar_available=available | extra_decisions,
                    )
        if entry_source_rows is not None:
            if category_key is not None:
                category_values = _gather_scheduled_rows(
                    category_cache[category_key], entry_source_rows, fill_value=0.0,
                )
                category_values.setflags(write=False)
            entry_mat = _gather_scheduled_rows(
                entry_mat,
                entry_source_rows,
                fill_value=False,
            )
        elif shift_entry_context and d > 0 and position_mode != "target":
            shifted = np.zeros_like(entry_mat, dtype=bool)
            if d > 1:
                shifted[1:] = entry_mat[:-1]
            entry_mat = shifted

        setup_score_fallback_ast = None
        try:
            if isinstance(setup_score, str):
                ast_score_src = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(setup_score)))
                _assert_supported_extern_contract(ast_score_src, "setup_score")
                ast_score = _rewrite_portfolio_intrinsics(
                    _strip_extern_calls(ast_score_src),
                    preserve_aggregate_funcs=_has_runtime_scope_extern(ast_score_src),
                )
                _assert_field_runtime_contract(ast_score, "setup_score")
                if _contains_runtime_aggregate_func(ast_score):
                    setup_score_fallback_ast = ast_score
                    score_mat = np.full((d, n), -np.inf, dtype=np.float64)
                else:
                    score_mat = _clock_variable(ast_score, matrices, runtime_vars) if entry_source_rows is not None and position_mode != "target" else None
                    if score_mat is None:
                        score_mat = np.asarray(compile_static(ast_score, matrices, **window_options), dtype=np.float64)
            elif isinstance(setup_score, Expr):
                ast_score_src = _rewrite_ergonomic_helpers(lower_indicator_calls(setup_score))
                _assert_supported_extern_contract(ast_score_src, "setup_score")
                ast_score = _rewrite_portfolio_intrinsics(
                    _strip_extern_calls(ast_score_src),
                    preserve_aggregate_funcs=_has_runtime_scope_extern(ast_score_src),
                )
                _assert_field_runtime_contract(ast_score, "setup_score")
                if _contains_runtime_aggregate_func(ast_score):
                    setup_score_fallback_ast = ast_score
                    score_mat = np.full((d, n), -np.inf, dtype=np.float64)
                else:
                    score_mat = _clock_variable(ast_score, matrices, runtime_vars) if entry_source_rows is not None and position_mode != "target" else None
                    if score_mat is None:
                        score_mat = np.asarray(compile_static(ast_score, matrices, **window_options), dtype=np.float64)
            else:
                score_mat = np.full((d, n), -np.inf, dtype=np.float64)
        except ExpressionError as exc:
            raise _expression_error_with_context(
                exc,
                strategy_name=name,
                field_name="setup_score",
                matrices=matrices,
            ) from exc
        # SetupScore ranking direction is user-controlled (do not flip by side).
        # The allocator always treats higher score as better; short strategies should
        # express "prefer lower" by negating their SetupScore expression themselves.

        setup_skip_mat = None
        setup_skip_ast = None
        setup_skip_fallback_ast = None
        setup_skip_eval_mode = SETUP_SKIP_EVAL_MODE_NONE
        setup_skip_allocator_guards: tuple[str, ...] = ()
        ast_skip_src = None
        if isinstance(setup_skip, str) and setup_skip.strip():
            ast_skip_src_raw = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(setup_skip)))
            _assert_supported_extern_contract(ast_skip_src_raw, "setup_skip")
            ast_skip_src = _strip_extern_calls(ast_skip_src_raw, default_true=False)
        elif isinstance(setup_skip, Expr):
            ast_skip_src_raw = _rewrite_ergonomic_helpers(lower_indicator_calls(setup_skip))
            _assert_supported_extern_contract(ast_skip_src_raw, "setup_skip")
            ast_skip_src = _strip_extern_calls(ast_skip_src_raw, default_true=False)
        if ast_skip_src is not None:
            ast_skip_src, setup_skip_allocator_guards = _extract_canonical_setupskip(
                ast_skip_src,
                strategy_side=side,
                options=opts,
                matrices=matrices,
            )
            if ast_skip_src is not None:
                ast_skip = _rewrite_portfolio_intrinsics(ast_skip_src, preserve_aggregate_funcs=True)
                _assert_field_runtime_contract(ast_skip, "setup_skip")
                try:
                    if _contains_runtime_aggregate_func(ast_skip):
                        raise NotImplementedError("setup_skip aggregate runtime fallback")
                    skip_comp = compile_expression(ast_skip, runtime_vars, matrices, field_name="setup_skip", **window_options)
                    if skip_comp.kind == "matrix":
                        # Native RealTest skips missing results as well as nonzero results.
                        setup_skip_mat = np.asarray(skip_comp.matrix, dtype=bool)
                    else:
                        setup_skip_ast = skip_comp.ast
                        setup_skip_eval_mode = classify_setup_skip_eval_mode(setup_skip_ast, matrices)
                except NotImplementedError:
                    setup_skip_fallback_ast = ast_skip
                    setup_skip_eval_mode = SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT
        entry_limit = None
        if entry_limit_expr is not None:
            ast_lim_src = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(entry_limit_expr) if isinstance(entry_limit_expr, str) else entry_limit_expr))
            _assert_supported_extern_contract(ast_lim_src, "entry_limit")
            ast_lim = _rewrite_portfolio_intrinsics(_strip_extern_calls(ast_lim_src))
            _assert_field_runtime_contract(ast_lim, "entry_limit")
            entry_limit = _clock_variable(ast_lim, matrices, runtime_vars) if entry_source_rows is not None and position_mode != "target" else None
            if entry_limit is None:
                lim_comp = compile_expression(ast_lim, runtime_vars, matrices, field_name="entry_limit", **window_options)
                if lim_comp.kind != "matrix":
                    raise ValueError("entry_limit must be statically compilable to a matrix")
                entry_limit = np.asarray(lim_comp.matrix, dtype=np.float64)

        entry_stop = None
        if entry_stop_expr is not None:
            ast_stp_src = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(entry_stop_expr) if isinstance(entry_stop_expr, str) else entry_stop_expr))
            _assert_supported_extern_contract(ast_stp_src, "entry_stop")
            ast_stp = _rewrite_portfolio_intrinsics(_strip_extern_calls(ast_stp_src))
            _assert_field_runtime_contract(ast_stp, "entry_stop")
            entry_stop = _clock_variable(ast_stp, matrices, runtime_vars) if entry_source_rows is not None and position_mode != "target" else None
            if entry_stop is None:
                stp_comp = compile_expression(ast_stp, runtime_vars, matrices, field_name="entry_stop", **window_options)
                if stp_comp.kind != "matrix":
                    raise ValueError("entry_stop must be statically compilable to a matrix")
                entry_stop = np.asarray(stp_comp.matrix, dtype=np.float64)

        limit_extra = None
        if limit_extra_expr is not None:
            ast_lex_src = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(limit_extra_expr) if isinstance(limit_extra_expr, str) else limit_extra_expr))
            _assert_supported_extern_contract(ast_lex_src, "limit_extra")
            ast_lex = _rewrite_portfolio_intrinsics(_strip_extern_calls(ast_lex_src))
            _assert_field_runtime_contract(ast_lex, "limit_extra")
            limit_extra = _clock_variable(ast_lex, matrices, runtime_vars) if entry_source_rows is not None and position_mode != "target" else None
            if limit_extra is None:
                lex_comp = compile_expression(ast_lex, runtime_vars, matrices, field_name="limit_extra", **window_options)
                if lex_comp.kind != "matrix":
                    raise ValueError("limit_extra must be statically compilable to a matrix")
                limit_extra = np.asarray(lex_comp.matrix, dtype=np.float64)

        scheduled_bar_to_row = None
        scheduled_present = None
        if (
            scheduled_clock
            and entry_source_rows is not None
            and (
                entry_limit is not None
                or entry_stop is not None
                or (
                    quantity_matrix is not None
                    and position_mode != "target"
                    and not entry_quantity_expr_uses_fill_bar
                )
                or (qty_round_matrix is not None and position_mode != "target")
            )
        ):
            scheduled_present = (
                entry_source_rows >= 0
                if entry_source_rows.ndim == 1
                else np.any(entry_source_rows >= 0, axis=1)
            )
            if not bool(np.all(scheduled_present)):
                scheduled_bar_to_row = np.full(d, -1, dtype=np.int32)
                scheduled_bar_to_row[scheduled_present] = np.arange(
                    int(np.count_nonzero(scheduled_present)), dtype=np.int32
                )
        direct_limit_price = (
            scheduled_bar_to_row is not None
            and not _entry_order_full_lookback_requirements(entry_limit_expr)
        )
        direct_stop_price = (
            scheduled_bar_to_row is not None
            and not _entry_order_full_lookback_requirements(entry_stop_expr)
        )
        direct_quantity = (
            scheduled_bar_to_row is not None
            and quantity_matrix is not None
            and position_mode != "target"
            and not entry_quantity_expr_uses_fill_bar
        )
        direct_qty_round = (
            scheduled_bar_to_row is not None
            and qty_round_matrix is not None
            and position_mode != "target"
        )

        # Target strategies read their score, like their quantity, at the decision
        # row the driver passes, so it keeps the raw rows.
        if entry_source_rows is not None and position_mode != "target":
            score_mat = _gather_scheduled_rows(
                score_mat,
                entry_source_rows,
                fill_value=-np.inf,
            )
            if setup_skip_mat is not None:
                setup_skip_mat = _gather_scheduled_rows(
                    setup_skip_mat,
                    entry_source_rows,
                    fill_value=False,
                )
            if entry_limit is not None and not direct_limit_price:
                entry_limit = _gather_scheduled_rows(
                    entry_limit,
                    entry_source_rows,
                    fill_value=np.nan,
                )
            if entry_stop is not None and not direct_stop_price:
                entry_stop = _gather_scheduled_rows(
                    entry_stop,
                    entry_source_rows,
                    fill_value=np.nan,
                )
            if limit_extra is not None:
                limit_extra = _gather_scheduled_rows(
                    limit_extra,
                    entry_source_rows,
                    fill_value=np.nan,
                )
            if (
                quantity_matrix is not None
                and position_mode != "target"
                and not entry_quantity_expr_uses_fill_bar
                and not direct_quantity
            ):
                quantity_matrix = _gather_scheduled_rows(
                    quantity_matrix,
                    entry_source_rows,
                    fill_value=np.nan,
                )
            if qty_round_matrix is not None and not direct_qty_round:
                qty_round_matrix = _gather_scheduled_rows(
                    qty_round_matrix,
                    entry_source_rows,
                    fill_value=np.nan,
                )
        elif shift_entry_context and d > 0:
            if d > 1:
                if position_mode != "target":
                    score_shift = np.full_like(score_mat, -np.inf, dtype=np.float64)
                    score_shift[1:] = score_mat[:-1]
                    score_mat = score_shift
                if setup_skip_mat is not None:
                    skip_shift = np.zeros_like(setup_skip_mat, dtype=bool)
                    skip_shift[1:] = setup_skip_mat[:-1]
                    setup_skip_mat = skip_shift
                if entry_limit is not None:
                    lim_shift = np.full_like(entry_limit, np.nan, dtype=np.float64)
                    lim_shift[1:] = entry_limit[:-1]
                    entry_limit = lim_shift
                if entry_stop is not None:
                    stp_shift = np.full_like(entry_stop, np.nan, dtype=np.float64)
                    stp_shift[1:] = entry_stop[:-1]
                    entry_stop = stp_shift
                if limit_extra is not None:
                    lex_shift = np.full_like(limit_extra, np.nan, dtype=np.float64)
                    lex_shift[1:] = limit_extra[:-1]
                    limit_extra = lex_shift
                if (
                    quantity_matrix is not None
                    and position_mode != "target"
                    and not entry_quantity_expr_uses_fill_bar
                ):
                    qty_shift = np.full_like(quantity_matrix, np.nan, dtype=np.float64)
                    qty_shift[1:] = quantity_matrix[:-1]
                    quantity_matrix = qty_shift
                if qty_round_matrix is not None:
                    qty_round_shift = np.full_like(
                        qty_round_matrix, np.nan, dtype=np.float64
                    )
                    qty_round_shift[1:] = qty_round_matrix[:-1]
                    qty_round_matrix = qty_round_shift
            else:
                if position_mode != "target":
                    score_mat = np.full_like(score_mat, -np.inf, dtype=np.float64)
                if setup_skip_mat is not None:
                    setup_skip_mat = np.zeros_like(setup_skip_mat, dtype=bool)
                if entry_limit is not None:
                    entry_limit = np.full_like(entry_limit, np.nan, dtype=np.float64)
                if entry_stop is not None:
                    entry_stop = np.full_like(entry_stop, np.nan, dtype=np.float64)
                if limit_extra is not None:
                    limit_extra = np.full_like(limit_extra, np.nan, dtype=np.float64)
                if (
                    quantity_matrix is not None
                    and position_mode != "target"
                    and not entry_quantity_expr_uses_fill_bar
                ):
                    quantity_matrix = np.full_like(quantity_matrix, np.nan, dtype=np.float64)
                if qty_round_matrix is not None:
                    qty_round_matrix = np.full_like(
                        qty_round_matrix, np.nan, dtype=np.float64
                    )

        # 1h (native wave_d/h1_mask_clock*): RealTest holds no entry order price beyond the formula's own value (an
        # unavailable Highest/Lowest is NaN until its window is full on its own clock), so the mask is an opt-in
        # Photon extension; it counts the symbol's base bars. 1g: clock preparation may hold an authored
        # Highest/Lowest as a generated name; a direct scheduled price is masked on its event rows when retained
        authored_limit, authored_stop = getattr(strat, "_authored_entry_prices", (None, None))
        mask_entry_order_prices = use_realtest_entry_time_defaults and bool(
            opts.get("entry_order_price_requires_full_lookback", False))
        _order_px_min_lb = opts.get("entry_order_price_min_lookback", "full")
        if mask_entry_order_prices:
            if not direct_limit_price:
                entry_limit = _mask_entry_order_prices_for_full_lookback(
                    entry_limit, entry_limit_expr, matrices, min_lookback=_order_px_min_lb,
                    include_row=live_decision_row, authored=authored_limit,
                )
            if not direct_stop_price:
                entry_stop = _mask_entry_order_prices_for_full_lookback(
                    entry_stop, entry_stop_expr, matrices, min_lookback=_order_px_min_lb,
                    include_row=live_decision_row, authored=authored_stop,
                )

        exit_limit_matrix = None
        exit_limit_ast = None
        exit_limit_fallback_ast = None
        if exit_limit_expr is not None:
            exit_limit_source = lower_indicator_calls(
                parse_expression(exit_limit_expr)
                if isinstance(exit_limit_expr, str)
                else exit_limit_expr
            )
            _assert_supported_extern_contract(exit_limit_source, "exit_limit")
            exit_limit_source = _rewrite_portfolio_intrinsics(exit_limit_source)
            try:
                lim_comp = compile_expression(exit_limit_source, runtime_vars, matrices, field_name="exit_limit", **window_options)
                if lim_comp.kind == "matrix":
                    exit_limit_matrix = np.asarray(lim_comp.matrix, dtype=np.float64)
                    exit_limit_ast = None
                else:
                    exit_limit_matrix = None
                    exit_limit_ast = lim_comp.ast
            except NotImplementedError:
                exit_limit_fallback_ast = exit_limit_source
                _assert_field_runtime_contract(exit_limit_fallback_ast, "exit_limit")
            if exit_limit_fallback_ast is None and not validate_exit_slots(exit_limit_matrix, exit_limit_ast):
                raise ValueError("exit_limit must compile to exactly one of (matrix, ast)")

        exit_stop_matrix = None
        exit_stop_ast = None
        exit_stop_fallback_ast = None
        if exit_stop_expr is not None:
            exit_stop_source = lower_indicator_calls(
                parse_expression(exit_stop_expr)
                if isinstance(exit_stop_expr, str)
                else exit_stop_expr
            )
            _assert_supported_extern_contract(exit_stop_source, "exit_stop")
            exit_stop_source = _rewrite_portfolio_intrinsics(exit_stop_source)
            try:
                stp_comp = static_exit_stops.get(exit_stop_source)
                if stp_comp is None:
                    stp_comp = compile_expression(
                        exit_stop_source, runtime_vars, matrices, field_name="exit_stop",
                        **window_options,
                    )
                    if stp_comp.kind == "matrix":
                        static_exit_stops[exit_stop_source] = stp_comp
                if stp_comp.kind == "matrix":
                    exit_stop_matrix = np.asarray(stp_comp.matrix, dtype=np.float64)
                    exit_stop_ast = None
                else:
                    exit_stop_matrix = None
                    exit_stop_ast = stp_comp.ast
            except NotImplementedError:
                exit_stop_fallback_ast = exit_stop_source
                _assert_field_runtime_contract(exit_stop_fallback_ast, "exit_stop")
            if exit_stop_fallback_ast is None and not validate_exit_slots(exit_stop_matrix, exit_stop_ast):
                raise ValueError("exit_stop must compile to exactly one of (matrix, ast)")

        if exit_rule_expr is None:
            exit_matrix = np.zeros((d, n), dtype=bool)
            exit_ast = None
            exit_rule_fallback_ast = None
        else:
            ast_exit_source = lower_indicator_calls(
                parse_expression(exit_rule_expr)
                if isinstance(exit_rule_expr, str)
                else exit_rule_expr
            )
            _assert_supported_extern_contract(ast_exit_source, "exit_rule")
            ast_exit = _rewrite_portfolio_intrinsics(
                ast_exit_source, preserve_aggregate_funcs=reads_book(ast_exit_source, "exit_rule"))
            _assert_field_runtime_contract(ast_exit, "exit_rule")
            exit_rule_fallback_ast = None
            try:
                if reads_book(ast_exit_source, "exit_rule"):  # preserved aggregates: runtime evaluation on the book
                    raise NotImplementedError("exit_rule aggregate runtime fallback")
                comp_exit = compile_expression(ast_exit, runtime_vars, matrices, field_name="exit_rule", **window_options)
                if comp_exit.kind == "matrix":
                    exit_matrix = _boolify_matrix(comp_exit.matrix)
                    exit_ast = None
                else:
                    exit_matrix = None
                    exit_ast = comp_exit.ast
            except NotImplementedError:
                exit_matrix = None
                exit_ast = None
                exit_rule_fallback_ast = ast_exit

        roll_cost_ast = None
        roll_expr = _strategy_expr("roll_cost")
        if roll_expr is not None:
            if str(getattr(strat, "position_mode", "orders")).lower() == "target":
                raise ValueError(f"{name}: authored RollCost does not support target strategies")
            roll_node = normalize_compile_ast(parse_expression(str(roll_expr))
                if not isinstance(roll_expr, Expr) else roll_expr)
            roll_node = _rewrite_portfolio_intrinsics(roll_node)
            _assert_field_runtime_contract(roll_node, "roll_cost")
            _assert_supported_extern_contract(roll_node, "roll_cost")
            if any(isinstance(node, Variable) and node.name.lower() in (_RUNTIME_AST_NAMES | (_RUNTIME_TRADE_ALIAS_NAMES - set(_RUNTIME_VAR_TO_OPCODE)))
                   for node in walk(roll_node)) or _contains_runtime_aggregate_func(roll_node):
                roll_cost_ast = roll_node
            else:
                roll_cost_ast = _flatten_static_or_lookup(roll_node)
        futures_margin_ast = None
        margin_expr = _strategy_expr("futures_margin")
        if margin_expr is not None:
            margin_node = normalize_compile_ast(parse_expression(str(margin_expr))
                if not isinstance(margin_expr, Expr) else margin_expr)
            margin_node = _rewrite_portfolio_intrinsics(margin_node)
            _assert_field_runtime_contract(margin_node, "futures_margin")
            _assert_supported_extern_contract(margin_node, "futures_margin")
            if any(isinstance(node, Variable) and node.name.lower() in _RUNTIME_AST_NAMES
                   for node in walk(margin_node)) or _contains_runtime_aggregate_func(margin_node):
                futures_margin_ast = margin_node
            else:
                futures_margin_ast = _flatten_static_or_lookup(margin_node)

        reduce_value = getattr(strat, "reduce", False)
        reduce_ast = None
        if isinstance(reduce_value, (str, Expr)):
            if position_mode != "target" and opts.get("reduce") is None:
                reduce_node = normalize_compile_ast(
                    parse_expression(reduce_value) if isinstance(reduce_value, str) else reduce_value
                )

                def lift_static_parts(node: Expr) -> Expr:
                    if isinstance(node, (FuncCall, Offset)) and classify_expression(node, runtime_vars) == "matrix":
                        return Variable(_static_lookup_name(node))
                    if isinstance(node, FuncCall):
                        return dataclasses.replace(node, args=tuple(lift_static_parts(arg) for arg in node.args))
                    if isinstance(node, (BinOp, Compare)):
                        return dataclasses.replace(node, left=lift_static_parts(node.left), right=lift_static_parts(node.right))
                    if isinstance(node, UnaryOp):
                        return dataclasses.replace(node, operand=lift_static_parts(node.operand))
                    return node

                try:
                    compiled_reduce = compile_expression(
                        reduce_node, runtime_vars, matrices, field_name="reduce", **window_options
                    )
                except NotImplementedError:
                    # An indicator beside a runtime value (Avg(C, 3) * S.Alloc) reads its precomputed matrix.
                    compiled_reduce = compile_expression(
                        lift_static_parts(_rewrite_portfolio_intrinsics(reduce_node)), runtime_vars, matrices, field_name="reduce", **window_options
                    )
                if compiled_reduce.kind == "ast":
                    reduce_ast = compiled_reduce.ast
                else:
                    reduce_ast = _flatten_static_or_lookup(_rewrite_portfolio_intrinsics(reduce_node),
                                                           compiled_reduce.matrix)
            reduce_value = False

        # A.1b: per-strategy slippage AST (always compile to AST for runtime eval)
        slippage_expr = _strategy_expr("slippage")
        slippage_ast = None
        slippage_mode = str(getattr(strat, "slippage_mode", "price") or "price").strip().lower()
        if slippage_mode not in {"bps", "price"}:
            slippage_mode = "price"
        if slippage_expr is not None and str(slippage_expr).strip():
            slip_comp = compile_expression(slippage_expr, runtime_vars, matrices, field_name="slippage", **window_options)
            if slip_comp.kind == "ast" and slip_comp.ast is not None:
                slippage_ast = slip_comp.ast
            else:
                ast_node = parse_expression(str(slippage_expr)) if isinstance(slippage_expr, str) else slippage_expr
                slippage_ast = _flatten_static_or_lookup(ast_node, slip_comp.matrix)
            if reads_unopened_bar(authored_timing.get("slippage", slippage_expr), opts, generated_definitions):
                # P7-L M1: the formula is read on the fill bar, so it may read that bar's high, low, close or
                # volume only when every fill is at a bar's close. Any other entry or exit timing, a price order
                # (unless close-timed), fill latency or a maintenance liquidation can fill at an open or intrabar.
                close_times = {"this_close", "next_close"}
                default_exit_time = normalize_exit_rule_time(opts.get("exit_time"), default="next_open")
                close_only = (
                    entry_time in close_times and not has_price_order
                    and (exit_time or default_exit_time) in {*close_times, "session_close"}
                    and (exit_stop_expr is None or (exit_stop_time or normalize_exit_order_time(
                        opts.get("exit_stop_time"), default="intraday", field_name="exit_stop_time")) in close_times)
                    and (exit_limit_expr is None or (exit_limit_time or normalize_exit_order_time(
                        opts.get("exit_limit_time"), default="intraday", field_name="exit_limit_time")) in close_times)
                    and _fill_latency_bars_option(opts) == 0
                    and str(opts.get("maintenance_action_mode") or "warn_only").strip().lower() == "warn_only"
                    and not exits_at_an_open(strat, exit_time or default_exit_time, opts)
                )
                if not close_only:
                    raise ValueError(
                        f"strategy {name!r}: the Slippage formula is read on the fill bar and reads that bar's high, "
                        "low, close or volume, unknown at an opening or intrabar fill (look-ahead); read only the "
                        "fill bar's open and earlier bars ([1] or more), or fill only at the close"
                    )

        route_slip_asts = ()
        route_fields = ("open_slip", "close_slip", "limit_slip", "stop_slip")
        if any(getattr(strat, field, None) is not None for field in route_fields):
            route_asts = []
            for field in route_fields:
                expr = _strategy_expr(field)
                if expr is None:
                    route_asts.append(None)
                    continue
                if field != "close_slip" and reads_unopened_bar(authored_timing.get(field, expr), opts,
                                                                generated_definitions, bound_only=True):
                    # A route other than the close can fill at the open or intrabar, before a close-only value is known.
                    raise ValueError(
                        f"strategy {name!r}: {field} is read on the fill bar and reads StoreValue, a Learn forecast "
                        "or a script column on that bar, known only at its close (look-ahead); read it at [1] or more")
                comp = compile_expression(expr, runtime_vars, matrices, field_name=field, **window_options)
                if comp.kind == "ast" and comp.ast is not None:
                    route_asts.append(comp.ast)
                else:
                    node = parse_expression(str(expr)) if isinstance(expr, str) else expr
                    route_asts.append(_flatten_static_or_lookup(node, comp.matrix))
            route_slip_asts = tuple(route_asts)

        owner_fee_values = owner_dated_values(strat, "owner_fees_in_out", "FeesList", dates, d,
                                              int(opts.get("start_idx", 0)))
        owner_cash_values = owner_dated_values(strat, "owner_cash_in_out", "CashList", dates, d,
                                               int(opts.get("start_idx", 0)))

        # R-a: per-strategy commission formula. Compile once, just like slippage; runtime
        # evaluation is centralized in the driver's _commission_for fill chokepoint.
        # The expression returns a signed account-currency amount for one fill. No implicit
        # per-order, per-share, or per-notional conversion is applied; authors express those
        # units with constants, Shares, or FillValue. Negative values are credits and are valid.
        commission_expr = _strategy_expr("commission")
        commission_ast = None
        commission_lifetime_sum_ast = None
        if commission_expr is not None and str(commission_expr).strip():
            lifetime_sum = _compile_commission_lifetime_sum(
                commission_expr, runtime_vars, matrices
            )
            if lifetime_sum is not None:
                commission_ast, commission_lifetime_sum_ast = lifetime_sum
            else:
                comm_comp = compile_expression(commission_expr, runtime_vars, matrices, field_name="commission", **window_options)
                if comm_comp.kind == "ast" and comm_comp.ast is not None:
                    commission_ast = comm_comp.ast
                else:
                    ast_node = parse_expression(str(commission_expr)) if isinstance(commission_expr, str) else commission_expr
                    commission_ast = _flatten_static_or_lookup(ast_node, comm_comp.matrix)

        # R2/S-D.1: per-strategy commission scalars.
        #
        # `None` must survive compilation as `None`. Coercing an unset field to 0.0 here
        # would turn "inherit the global rate" into "this strategy trades free", which no
        # economic gate would catch: the portfolio total would simply be lower and look
        # like a modelling choice.
        def _opt_nonneg(field_name: str) -> float | None:
            raw = getattr(strat, field_name, None)
            if raw is None:
                return None
            if isinstance(raw, bool):
                # `bool` is an `int` subclass, so `float(True)` is 1.0 and a caller who wrote
                # `commission_rate=True` meaning "enable commission" would be charged 1 bp
                # silently. Verified: it produced exactly the same total as `1.0`.
                _emit_compile_warning(
                    handler=f"commission/{field_name}",
                    exc=TypeError(
                        f"{field_name}={raw!r} is a bool, not a rate; ignoring. Set a number "
                        "in bps, or leave the field unset to inherit the engine option"
                    ),
                    fallback_action="inherit_global_commission",
                    strategy=getattr(strat, "name", None),
                )
                return None
            try:
                val = float(raw)
            except (TypeError, ValueError):
                _emit_compile_warning(
                    handler=f"commission/{field_name}",
                    exc=TypeError(f"{field_name}={raw!r} is not a number; ignoring"),
                    fallback_action="inherit_global_commission",
                    strategy=getattr(strat, "name", None),
                )
                return None
            if not np.isfinite(val) or val < 0.0:
                # Scalar commission fields retain their legacy nonnegative contract. Signed
                # credits are supported by the R-a `commission` formula field, whose value is
                # evaluated per fill and is intentionally separate from these scalar options.
                _emit_compile_warning(
                    handler=f"commission/{field_name}",
                    exc=ValueError(
                        f"{field_name}={val!r} must be finite and >= 0; ignoring. Use the "
                        "signed `commission` formula field for credits"
                    ),
                    fallback_action="inherit_global_commission",
                    strategy=getattr(strat, "name", None),
                )
                return None
            return val

        commission_fixed = _opt_nonneg("commission_fixed")
        commission_rate = _opt_nonneg("commission_rate")
        entry_commission_rate = _opt_nonneg("entry_commission_rate")
        exit_commission_rate = _opt_nonneg("exit_commission_rate")

        trade_value_asts = []
        for value_field in ("entry_trade_value", "exit_trade_value"):
            value_expression = getattr(strat, value_field, None)
            value_ast = None
            if value_expression is not None and str(value_expression).strip():
                if position_mode == "target" or bool(getattr(strat, "allow_pyramid", False)):
                    raise ValueError(f"{value_field} does not support target or pyramid lot identity")
                if (value_field == "entry_trade_value" and entry_limit_expr is not None
                        and entry_stop_expr is not None and qty_price == "order_price"):
                    raise ValueError("entry_trade_value: dual entry_stop/entry_limit with QtyPrice OrderPrice has a native-unsettled producer anchor")
                value_ast = _rewrite_ergonomic_helpers(lower_indicator_calls(
                    parse_expression(value_expression) if isinstance(value_expression, str) else value_expression))
                if any(
                    isinstance(node, FuncCall)
                    and (node.name.casefold() in {"extern", "combined", "positionsum", "ordersum", "setupsum"}
                         or node.name.casefold().startswith("tradestat"))
                    and any(isinstance(item, Variable) and item.name.casefold() == "category"
                            for arg in node.args for item in walk(arg))
                    for node in walk(value_ast)
                ):
                    raise ValueError(f"{value_field}: Category in aggregate or scoped producer context is native-unsettled")
                _assert_supported_extern_contract(value_ast, value_field)
                trade_item_nodes = {id(item) for node in walk(value_ast)
                    if isinstance(node, FuncCall) and node.name.casefold().startswith("tradestat") and node.args
                    for item in walk(node.args[0])}
                unsettled_trade_fields = sorted({node.name for node in walk(value_ast)
                    if isinstance(node, Variable) and id(node) not in trade_item_nodes
                    and node.name.casefold().startswith("t.")
                    and node.name.casefold() not in {"t.reason", "t.valuein", "t.valueout"}})
                if unsettled_trade_fields:
                    raise ValueError(f"{value_field}: native producer context is unsettled for {', '.join(unsettled_trade_fields)}")
                unsupported = scalar_unsupported_functions(value_ast)
                if unsupported:
                    raise ValueError(f"{value_field} cannot evaluate {', '.join(unsupported)}")
            trade_value_asts.append(value_ast)

        # A.6: entry skip AST
        entry_skip_expr = getattr(strat, "entry_skip", None)
        entry_skip_ast = None
        entry_skip_fallback_ast = None
        if entry_skip_expr is not None and str(entry_skip_expr).strip():
            _assert_supported_extern_contract(entry_skip_expr, field_name="entry_skip")
            entry_skip_node = (
                parse_expression(str(entry_skip_expr))
                if isinstance(entry_skip_expr, str)
                else entry_skip_expr
            )
            # A plain name the field contract forbids (BarsHeld, FillValue, Shares, Side) has no value before the
            # entry fills and would read 0; a scoped Extern(@Strategy, Shares) read is the scope's position.
            _assert_field_runtime_contract(
                _rewrite_portfolio_intrinsics(normalize_compile_ast(entry_skip_node), preserve_aggregate_funcs=True),
                "entry_skip")
            if _contains_runtime_aggregate_func(entry_skip_node):
                entry_skip_fallback_ast = entry_skip_node
            else:
                try:
                    es_comp = compile_expression(entry_skip_expr, runtime_vars, matrices, **window_options)
                    if es_comp.kind == "ast" and es_comp.ast is not None:
                        entry_skip_ast = es_comp.ast
                    else:
                        entry_skip_ast = _flatten_static_expr(entry_skip_node, matrices)
                except NotImplementedError:
                    # FF-2: a form FlatExpr cannot hold (a dynamic window) runs on the AST
                    # evaluator, as for SetupSkip, ExitRule and Quantity
                    entry_skip_ast = None
                    entry_skip_fallback_ast = entry_skip_node

        # E.1: exit quantity AST (partial exits)
        exit_qty_ast = _compile_optional_expr(strat, "exit_qty", runtime_vars, matrices, **window_options)
        # E.2: per-exit-type partial qty ASTs
        exit_stop_qty_ast = _compile_optional_expr(strat, "exit_stop_qty", runtime_vars, matrices, **window_options)
        exit_limit_qty_ast = _compile_optional_expr(strat, "exit_limit_qty", runtime_vars, matrices, **window_options)
        # E.3/E.4: pyramiding and tracker
        allow_pyramid = bool(getattr(strat, "allow_pyramid", False))
        max_pyramid = int(getattr(strat, "max_pyramid", 0))
        is_tracker = bool(getattr(strat, "is_tracker", False))
        exclude_from_core_pnl = bool(getattr(strat, "exclude_from_core_pnl", False))
        # D.1: per-strategy allocation weight
        allocation = float(getattr(strat, "allocation", 0.0) or 0.0)
        # C.2: StrategyScore for cross-strategy priority (static float or dynamic AST)
        _ss_raw = getattr(strat, "strategy_score", 0.0)
        strategy_score_ast = None
        if isinstance(_ss_raw, str) and _ss_raw.strip():
            try:
                strategy_score = float(_ss_raw)
            except (ValueError, TypeError):
                strategy_score = 0.0
                _ss_parsed = parse_expression(_ss_raw)
                _ss_folded = fold_constant_iifs(_ss_parsed)
                _ss_constant = _constant_value(_ss_folded) if _ss_folded != _ss_parsed else None
                if _ss_constant is not None:
                    strategy_score = _ss_constant
                else:
                    _ss_holder = strat if _ss_folded == _ss_parsed else SimpleNamespace(strategy_score=_ss_folded)
                    try:
                        strategy_score_ast = _compile_optional_expr(
                            _ss_holder, "strategy_score", runtime_vars, matrices, **window_options)
                    except NotImplementedError:
                        strategy_score_ast = _runtime_score_ast(_ss_holder.strategy_score, "strategy_score")
        else:
            strategy_score = float(_ss_raw or 0.0)
        # C.4: MaxPerTurn
        _mpt = getattr(strat, "max_per_turn", None)
        if _mpt is not None:
            max_per_turn = int(_mpt)
        else:
            _opt_mpt = opts.get("rt_max_per_turn", None)
            max_per_turn = int(_opt_mpt) if _opt_mpt is not None else 1_000_000
        # H.1: EntryScore — post-allocation fill ordering
        entry_score_matrix = None
        entry_score_ast_val = None
        _es_raw = getattr(strat, "entry_score", None)
        gathered_score_key = (
            (_es_raw, id(entry_source_rows))
            if isinstance(_es_raw, str) and _es_raw.strip() and entry_source_rows is not None
            else None
        )
        if gathered_score_key is not None:
            entry_score_matrix = gathered_entry_score_cache.get(gathered_score_key)
        gathered_score_cached = entry_score_matrix is not None
        if entry_score_matrix is None and _es_raw is not None:
            if isinstance(_es_raw, np.ndarray):
                entry_score_matrix = np.asarray(_es_raw, dtype=np.float64)
            elif isinstance(_es_raw, str) and _es_raw.strip():
                _es_ast_src = _rewrite_ergonomic_helpers(lower_indicator_calls(parse_expression(_es_raw)))
                _assert_supported_extern_contract(_es_ast_src, "entry_score")
                _es_ast_node = _rewrite_portfolio_intrinsics(_strip_extern_calls(_es_ast_src))
                _assert_field_runtime_contract(_es_ast_node, "entry_score")  # as entry_skip: no fill or position yet
                entry_score_matrix = _clock_variable(_es_ast_node, matrices, runtime_vars) if entry_source_rows is not None else None
                if entry_score_matrix is None:
                    try:
                        _es_comp = compile_expression(_es_ast_node, runtime_vars, matrices, **window_options)
                    except NotImplementedError:
                        entry_score_ast_val = _runtime_score_ast(_es_ast_node, "entry_score")
                    else:
                        if _es_comp.kind == "matrix":
                            entry_score_matrix = np.asarray(_es_comp.matrix, dtype=np.float64)
                        else:
                            entry_score_ast_val = _es_comp.ast
        # H.2: QtyFinal — post-allocation absolute share count replacement
        qty_final_fallback_ast = None
        try:
            qty_final_ast = _compile_optional_expr(strat, "qty_final", runtime_vars, matrices, **window_options)
        except NotImplementedError:
            # FF-2: a form FlatExpr cannot hold (a dynamic window) runs on the AST evaluator;
            # qty_final_ast stays a placeholder so every QtyFinal path still applies it
            qty_final_fallback_ast = _rewrite_ergonomic_helpers(lower_indicator_calls(
                parse_expression(str(strat.qty_final)) if isinstance(strat.qty_final, str) else strat.qty_final))
            qty_final_ast = flatten_expr(Number(0.0), {})

        if entry_score_matrix is not None and not gathered_score_cached:
            if entry_source_rows is not None:
                entry_score_matrix = _gather_scheduled_rows(
                    entry_score_matrix,
                    entry_source_rows,
                    fill_value=0.0,
                )
                if gathered_score_key is not None:
                    entry_score_matrix.setflags(write=False)
                    gathered_entry_score_cache[gathered_score_key] = entry_score_matrix
            elif shift_entry_context and d > 1:
                _es_shift = np.full_like(entry_score_matrix, 0.0, dtype=np.float64)
                _es_shift[1:] = entry_score_matrix[:-1]
                entry_score_matrix = _es_shift

        entry_mat, score_mat, execution_symbol_mask = _apply_strategy_symbol_scope(
            strategy=strat,
            strategy_name=name,
            entry_signals=entry_mat,
            setup_scores=score_mat,
        )

        if category_values is not None:
            # A missing category (e.g. a comparison over warmup values) is 0, uncategorized,
            # as in the previous engine; no native truth exists. Infinity stays an error.
            if np.isnan(category_values).any():
                category_values = np.where(np.isnan(category_values), 0.0, category_values)
            rounded_category = np.rint(category_values)
            with np.errstate(invalid="ignore"):
                valid_category = np.isfinite(category_values) & (
                    np.abs(category_values - rounded_category) <= 1e-9
                )
            if not bool(np.all(valid_category[entry_mat])):
                raise ValueError(
                    f"strategy {name!r} category must resolve to finite integer values "
                    "for every eligible setup"
                )
            normalized_key = (str(category_key), bool(shift_entry_context), id(entry_source_rows))
            normalized_category = normalized_category_cache.get(normalized_key)
            if normalized_category is None:
                normalized_category = np.rint(category_values)
                normalized_category.setflags(write=False)
                normalized_category_cache[normalized_key] = normalized_category
            category_values = normalized_category

        def retain_scheduled_rows(
            matrix: np.ndarray | None, *, direct: bool, authored: str | Expr | None = None
        ) -> np.ndarray | ScheduledRows | None:
            if matrix is None:
                return None
            if scheduled_bar_to_row is None:
                return np.array(matrix, dtype=np.float64, copy=True)
            missing_row = np.full(n, np.nan, dtype=np.float64)
            missing_row.setflags(write=False)
            if direct:
                assert scheduled_present is not None and entry_source_rows is not None
                event_sources = entry_source_rows[scheduled_present]
                if event_sources.ndim == 1:
                    values = _rows_float64(matrix, event_sources)
                else:
                    values = np.empty(event_sources.shape, dtype=np.float64)
                    if bool(np.any(event_sources >= d)):
                        raise IndexError("scheduled source row is out of bounds")
                    scheduler = current_scheduler()
                    scheduler.run([
                        SetupTask(
                            partial(_gather_symbol_rows, matrix, event_sources, values, block),
                            nbytes=3 * values[block].nbytes,
                        )
                        for block in scheduler.column_blocks(len(values))
                    ])
                if mask_entry_order_prices and authored is not None:
                    values = _mask_entry_order_prices_for_full_lookback(
                        values, None, matrices, min_lookback=_order_px_min_lb,
                        include_row=live_decision_row, authored=authored,
                        rows=np.flatnonzero(scheduled_present),
                    )
                return ScheduledRows(
                    share_identical_rows(values), scheduled_bar_to_row.copy(), missing_row
                )
            return ScheduledRows(
                share_identical_rows(_rows_float64(matrix, np.flatnonzero(scheduled_present))),
                scheduled_bar_to_row.copy(),
                missing_row,
            )

        # FF-1 (owner 2026-10-02): a runtime (AST) formula the scalar evaluator cannot run
        # used to raise "Unknown function" at its first evaluation, or never, if no bar reached it
        for field_name, fallback_ast in (
            ("entry_setup", entry_setup_fallback_ast), ("setup_score", setup_score_fallback_ast),
            ("setup_skip", setup_skip_fallback_ast), ("entry_skip", entry_skip_fallback_ast),
            ("max_setups", max_setups_fallback_ast), ("quantity", quantity_fallback_ast),
            ("qty_final", qty_final_fallback_ast), ("exit_rule", exit_rule_fallback_ast),
            ("exit_stop", exit_stop_fallback_ast), ("exit_limit", exit_limit_fallback_ast),
        ):
            unsupported_calls = (
                scalar_unsupported_functions(fallback_ast) if fallback_ast is not None else []
            )
            rust_only = [m for m in map(rust_core_only_message, unsupported_calls) if m]
            if rust_only:
                raise ValueError(f"strategy {name!r}: {field_name}: {rust_only[0]}")
            if unsupported_calls:
                raise ValueError(
                    f"strategy {name!r}: {field_name} uses "
                    + ", ".join(f"{call}()" for call in unsupported_calls)
                    + ", which a runtime formula cannot evaluate (select and inlist are not "
                    "supported; an indicator needs a literal period)"
                )
        compiled = CompiledStrategy(
            name=name,
            side=int(side),
            max_positions=max_positions,
            max_setups=max_setups_int,
            max_setups_ast=max_setups_ast,
            max_setups_fallback_ast=max_setups_fallback_ast,
            qty_type=qty_type,
            quantity=quantity,
            qty_price=qty_price,
            qty_round=qty_round,
            qty_round_matrix=(
                retain_scheduled_rows(qty_round_matrix, direct=True)
                if direct_qty_round else qty_round_matrix
            ),
            price_round=price_round,
            price_round_matrix=price_round_matrix,
            allow_missing_bar=allow_missing_bar,
            allow_no_volume=allow_no_volume,
            quantity_matrix=(
                retain_scheduled_rows(quantity_matrix, direct=True)
                if direct_quantity else quantity_matrix
            ),
            quantity_ast=quantity_ast,
            quantity_fallback_ast=quantity_fallback_ast,
            entry_setup_fallback_ast=entry_setup_fallback_ast,
            entry_setup_static_gate=entry_setup_static_gate,
            execution_symbol_mask=execution_symbol_mask,
            setup_score_fallback_ast=setup_score_fallback_ast,
            entry_signals=entry_mat,
            setup_scores=score_mat,
            setup_skip_matrix=setup_skip_mat,
            setup_skip_ast=setup_skip_ast,
            setup_skip_fallback_ast=setup_skip_fallback_ast,
            setup_skip_eval_mode=setup_skip_eval_mode,
            setup_skip_allocator_guards=setup_skip_allocator_guards,
            entry_limit=retain_scheduled_rows(entry_limit, direct=direct_limit_price, authored=authored_limit),
            entry_stop=retain_scheduled_rows(entry_stop, direct=direct_stop_price, authored=authored_stop),
            limit_extra=limit_extra,
            exit_limit_matrix=exit_limit_matrix,
            exit_limit_ast=exit_limit_ast,
            exit_limit_fallback_ast=exit_limit_fallback_ast,
            exit_stop_matrix=exit_stop_matrix,
            exit_stop_ast=exit_stop_ast,
            exit_stop_fallback_ast=exit_stop_fallback_ast,
            exit_rule_matrix=exit_matrix,
            exit_rule_ast=exit_ast,
            exit_rule_fallback_ast=exit_rule_fallback_ast,
            book_read_fields=_book_read_fields(name, entry_setup, exit_rule_expr, entry_time,
                                              bool(shift_entry_context),
                                              setup_score if position_mode != "target" else None),
            entry_time=entry_time,
            has_entry_price_order=bool(has_price_order),
            attached_levels_read_account=bool(has_price_order) and any(
                reads_account_state(value) for value in (
                    exit_stop_expr, exit_limit_expr, *(getattr(strat, field_, None) for field_ in (
                        "exit_qty", "exit_stop_qty", "exit_limit_qty")))),
            exit_time=exit_time,
            exit_limit_time=exit_limit_time,
            exit_stop_time=exit_stop_time,
            extern_deps=[],
            slippage_ast=slippage_ast,
            slippage_mode=slippage_mode,
            route_slip_asts=route_slip_asts,
            ignore_dividends=bool(getattr(strat, "ignore_dividends", False)),
            owner_fees_in_out=owner_fee_values,
            owner_cash_in_out=owner_cash_values,
            futures_margin_ast=futures_margin_ast,
            roll_cost_ast=roll_cost_ast,
            commission_ast=commission_ast,
            commission_lifetime_sum_ast=commission_lifetime_sum_ast,
            commission_fixed=commission_fixed,
            commission_rate=commission_rate,
            entry_commission_rate=entry_commission_rate,
            exit_commission_rate=exit_commission_rate,
            entry_trade_value_ast=trade_value_asts[0],
            exit_trade_value_ast=trade_value_asts[1],
            entry_skip_ast=entry_skip_ast,
            entry_skip_fallback_ast=entry_skip_fallback_ast,
            entry_skip_each_bar=bool(getattr(strat, "entry_skip_each_bar", False)),
            exit_qty_ast=exit_qty_ast,
            exit_stop_qty_ast=exit_stop_qty_ast,
            exit_limit_qty_ast=exit_limit_qty_ast,
            allow_pyramid=allow_pyramid,
            max_pyramid=max_pyramid,
            is_tracker=is_tracker,
            exclude_from_core_pnl=exclude_from_core_pnl,
            allocation=allocation,
            allocation_basis=getattr(strat, "allocation_basis", None),
            allocation_scale=float(getattr(strat, "allocation_scale", 1.0)),
            realtest_compounded=getattr(strat, "realtest_compounded", None),
            realtest_drawdown_compounded=getattr(strat, "realtest_drawdown_compounded", None),
            strategy_score=strategy_score,
            strategy_score_ast=strategy_score_ast,
            max_per_turn=max_per_turn,
            reduce=validate_reduce(reduce_value),
            reduce_ast=reduce_ast,
            entry_score_matrix=entry_score_matrix,
            entry_score_ast=entry_score_ast_val,
            qty_final_ast=qty_final_ast,
            qty_final_fallback_ast=qty_final_fallback_ast,
            bar_size=bar_size,
            decision_mask=compiled_decision_mask,
            daily_setup_matrix=daily_setup_matrix,
            execution_source_rows=scheduled_source_rows,
            entry_source_rows=entry_source_rows if not scheduled_clock else None,
            entry_context_shifted=bool(shift_entry_context),
            next_open_source_rows=next_open_source_rows,
            next_close_source_rows=next_close_source_rows,
            period_close_start_rows=period_close_start_rows,
            owner_period_index=owner_period_index,
            order_expiry_rows=order_expiry_rows,
            day_session_index=day_session_index,
            day_order_expiry_rows=day_order_expiry_rows,
            entry_order_tif=entry_order_tif,
            exit_stop_tif=exit_stop_tif,
            exit_limit_tif=exit_limit_tif,
            bars_per_year=(float(clock_plan.bars_per_year) if clock_plan is not None else None),
            bars_per_quarter=(float(clock_plan.bars_per_quarter) if clock_plan is not None else None),
            bars_per_month=(float(clock_plan.bars_per_month) if clock_plan is not None else None),
            bars_per_week=(float(clock_plan.bars_per_week) if clock_plan is not None else None),
            category_values=category_values,
            max_same_category=max_same_category,
            position_mode=position_mode,
        )
        compiled_strats.append(compiled)
        if reduced_entry_or:
            reduced_entry_strategies.append(compiled)

        entry_signals_packed.set_strategy(strategy_index, entry_mat)
        if (
            scheduled_clock
            and entry_source_rows is not None
            and setup_score_fallback_ast is None
            and position_mode != "target"
        ):
            present = (
                entry_source_rows >= 0
                if entry_source_rows.ndim == 1
                else np.any(entry_source_rows >= 0, axis=1)
            )
            score_rows.append(
                share_identical_rows(_rows_float64(score_mat, np.flatnonzero(present)))
            )
            score_bar_to_row[strategy_index, present] = np.arange(
                int(np.count_nonzero(present)), dtype=np.int32
            )
        else:
            score_rows.append(
                share_identical_rows(_rows_float64(score_mat, np.arange(len(score_mat))))
            )
            score_bar_to_row[strategy_index] = np.arange(d, dtype=np.int32)
        compiled.entry_signals = PackedSignalStrategyView(entry_signals_packed, strategy_index)
        compiled.setup_scores = score_rows[-1]
        compiled.setup_score_bar_to_row = score_bar_to_row[strategy_index]
        skip_packed.append(
            setup_skip_mat.astype(bool, copy=False)
            if setup_skip_mat is not None
            else None
        )
        lex_packed.append(limit_extra)
        category_packed.append(category_values)
        category_caps.append(-1 if max_same_category is None else int(max_same_category))
        sides.append(int(side))

    # Canonical groups: normalize legacy membership once and keep one row per group.
    # A cap-only group still gets a StatsGroup membership row; its max-same-symbol
    # value is zero and is ignored by the same-symbol gate.
    sg_members = None
    sg_names: tuple[str, ...] = ()
    sg_max = None
    stats_group_cap_members = None
    stats_group_cap_values = None
    stats_group_bounded_cap_values = None
    max_new_rules: dict[int, Any] = {}
    cap_rules: list[tuple[int, str, int, Any]] = []
    stats_group_max_same_category = None
    raw_cfg = opts.get("stats_groups", None)
    if isinstance(raw_cfg, list):
        raw_cfg = {
            str(raw_group.get("name", raw_group.get("id", index))): raw_group
            for index, raw_group in enumerate(raw_cfg)
            if isinstance(raw_group, dict)
        }
    normalized_cfg: dict[str, dict[str, Any]] = {}
    if isinstance(raw_cfg, dict):
        for group_name, raw_group in raw_cfg.items():
            if not isinstance(raw_group, dict):
                continue
            group_cfg = dict(raw_group)
            if "strategies" not in group_cfg and "members" in group_cfg:
                group_cfg["strategies"] = group_cfg["members"]
            group_cfg.pop("members", None)
            normalized_cfg[str(group_name)] = group_cfg
    cfg = normalized_cfg

    cap_aliases = {
        "maxpositions": "max_positions",
        "maxnewpos": "max_new_positions",
        "maxnewpositions": "max_new_positions",
        "maxinvested": "max_invested",
        "maxlonginv": "max_long_invested",
        "maxlonginvested": "max_long_invested",
        "maxshortinv": "max_short_invested",
        "maxshortinvested": "max_short_invested",
        "maxlongexp": "max_long_exposure",
        "maxlongexposure": "max_long_exposure",
        "maxshortexp": "max_short_exposure",
        "maxshortexposure": "max_short_exposure",
        "minnetexp": "min_net_exposure",
        "minnetexposure": "min_net_exposure",
        "maxnetexp": "max_net_exposure",
        "maxnetexposure": "max_net_exposure",
        "maxexposure": "max_gross_exposure",
        "maxgrossexp": "max_gross_exposure",
        "maxgrossexposure": "max_gross_exposure",
    }
    cap_aliases.update({key.replace("_", ""): key for key in RT_BOUNDED_GROUP_CAP_FIELDS})
    cap_aliases.update({
        "maxnetinv": "max_net_invested", "minnetinv": "min_net_invested",
        "maxnewexp": "max_new_exposure", "maxnewinv": "max_new_invested",
        "maxsymexp": "max_symbol_exposure", "maxcatexp": "max_category_exposure",
        "maxcatinv": "max_category_invested",
    })
    category_cap_aliases = {"maxsamecat", "maxsamecategory"}
    group_rows: list[tuple[str, Any, int, dict[str, Any]]] = []
    if isinstance(cfg, dict) and compiled_strats:
        for group_name, group_cfg in cfg.items():
            canonical_caps: dict[str, Any] = {}
            max_same_category: int | None = None
            for raw_key, raw_value in group_cfg.items():
                normalized_key = str(raw_key).lower().replace("_", "")
                if normalized_key in {"maxfillexp", "maxfillexposure", "fillshrink"} and raw_value is not None:
                    # checked at each entry fill by the Rust core only (engine.rs commit_entry)
                    raise ValueError(f"stats group {group_name!r}: MaxFillExp and FillShrink run on the Rust core only "
                                     "(core='rust'); the Python engine, live and paper trading refuse them")
                canonical_key = cap_aliases.get(normalized_key)
                if canonical_key is not None:
                    canonical_caps[canonical_key] = raw_value
                if normalized_key in category_cap_aliases:
                    try:
                        max_same_category = int(raw_value)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise ValueError(
                            f"stats group {group_name!r} MaxSameCat must be a nonnegative integer"
                        ) from exc
                    if max_same_category < 0 or float(raw_value) != float(max_same_category):
                        raise ValueError(
                            f"stats group {group_name!r} MaxSameCat must be a nonnegative integer"
                        )
            raw_same_symbol = group_cfg.get("max_same_symbol", 0) or 0
            try:
                max_same_symbol = int(raw_same_symbol)
                valid_same_symbol = max_same_symbol >= 0 and float(raw_same_symbol) == max_same_symbol
            except (TypeError, ValueError, OverflowError):
                valid_same_symbol = False
            if not valid_same_symbol:
                raise ValueError(
                    f"stats group {group_name!r} max_same_symbol must be a nonnegative integer"
                )
            group_rows.append(
                (str(group_name), group_cfg.get("strategies"), max_same_symbol, canonical_caps, max_same_category)
            )

    group_rows.sort(key=lambda row: row[0])
    sg_names = tuple(row[0] for row in group_rows)
    if group_rows:
        strategy_names = [strategy.name for strategy in compiled_strats]
        strategy_index = {name: index for index, name in enumerate(strategy_names)}
        group_count = len(group_rows)
        membership = np.zeros((group_count, len(strategy_names)), dtype=np.bool_)
        max_same_symbol_values = np.zeros(group_count, dtype=np.int32)
        cap_values = np.full(
            (group_count, len(RT_GROUP_CAP_FIELDS)), np.inf, dtype=np.float64
        )
        cap_values[:, RT_GROUP_CAP_INDEX["min_net_exposure"]] = -np.inf
        bounded_values = (
            np.full((group_count, len(RT_BOUNDED_GROUP_CAP_FIELDS)), np.nan, dtype=np.float64)
            if any(set(caps) & set(RT_BOUNDED_GROUP_CAP_FIELDS)
                   for _name, _members, _mss, caps, _msc in group_rows)
            else None
        )
        category_cap_values = np.full(group_count, -1, dtype=np.int64)
        for group_index, (_name, members, max_same_symbol, caps, max_same_category) in enumerate(group_rows):
            max_same_symbol_values[group_index] = int(max_same_symbol)
            category_cap_values[group_index] = (
                -1 if max_same_category is None else int(max_same_category)
            )
            collection_wildcards = (
                [
                    member
                    for member in members
                    if str(member).strip().upper() in {"ALL", "*"}
                ]
                if isinstance(members, (list, tuple, set))
                else []
            )
            if collection_wildcards and len(members) != 1:
                raise ValueError(
                    f"stats_groups unresolved member {collection_wildcards[0]!r} "
                    f"in group {_name!r}"
                )
            singleton_wildcard = bool(collection_wildcards)
            if (
                isinstance(members, str)
                and members.strip().upper() in {"ALL", "*"}
            ) or singleton_wildcard:
                # Wildcard groups describe the account; analytic trackers
                # retain their own strategy limits outside this shared book.
                membership[group_index, :] = [
                    not bool(strategy.is_tracker) for strategy in compiled_strats
                ]
            elif isinstance(members, (list, tuple, set)):
                for member in members:
                    member_index = strategy_index.get(str(member))
                    if member_index is None:
                        # A typo'd member silently escaping every group cap is the
                        # A3 silent-risk failure, so unresolved names are an ERROR
                        # by default. Subset runs (a strategy slice of a larger
                        # script, e.g. a crypto golden's first-5 slice) are the one
                        # legitimate case - they opt in explicitly and each skipped
                        # name is still surfaced as a compile warning.
                        if bool(opts.get("allow_unresolved_group_members", False)):
                            _emit_compile_warning(
                                handler="stats_group_membership",
                                exc=ValueError(
                                    f"stats_groups member {member!r} in group "
                                    f"{_name!r} matches no strategy in this run "
                                    "(allow_unresolved_group_members=True)"
                                ),
                                fallback_action="skip_unresolved_member",
                            )
                            continue
                        raise ValueError(
                            f'stats_groups unresolved member {member!r} in group {_name!r}'
                        )
                    membership[group_index, int(member_index)] = True
            for cap_name, raw_value in caps.items():
                if cap_name in RT_BOUNDED_GROUP_CAP_INDEX:
                    selector = str(opts.get("selector_mode") or opts.get("allocator_mode") or "sequential").lower()
                    if selector != "realtest":
                        raise ValueError(f"stats group {_name!r} {cap_name} requires the ordinary RealTest allocator")
                    try:
                        value = float(raw_value)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise ValueError(f"stats group {_name!r} {cap_name} must be finite and static") from exc
                    signed = cap_name in {"max_net_invested", "min_net_invested", "min_free_cash"}
                    if not np.isfinite(value) or (not signed and value < 0.0):
                        raise ValueError(f"stats group {_name!r} {cap_name} must be finite"
                                         + ("" if signed else " and nonnegative"))
                    target_members = [membership[group_index, si] and strategy.position_mode == "target"
                                      for si, strategy in enumerate(compiled_strats)]
                    if any(target_members):
                        # RealTest DynamicSizing takes the usual capacity constraints: the target fill check applies
                        # a group MaxSymbolExposure and MinFreeCash over a group of target members (shared cash).
                        if (cap_name not in {"max_symbol_exposure", "min_free_cash"}
                                or not all(target_members[si] for si in np.flatnonzero(membership[group_index]))
                                or (cap_name == "min_free_cash" and not bool(opts.get("shared_cash", True)))):
                            raise ValueError(f"stats group {_name!r} {cap_name} does not support target/DynamicSizing"
                                             + ("" if cap_name not in {"max_symbol_exposure", "min_free_cash"} else
                                                " beside ordinary members or with separate strategy cash"))
                    if any(membership[group_index, si] and strategy.allow_pyramid
                           and strategy.max_pyramid > 0 for si, strategy in enumerate(compiled_strats)):
                        raise ValueError(f"stats group {_name!r} {cap_name} does not support aggregate pyramiding")
                    if cap_name == "min_free_cash":
                        metadata = opts.get("instrument_metadata_by_symbol") or {}
                        imported_futures = bool((opts.get("realtest_data_bindings") or {}).get("economics")) and any(
                            str(item.get("asset_class", item.get("type", ""))).lower().startswith("fut")
                            for item in metadata.values())
                        authored_margin = any(strategy.futures_margin_ast is not None for strategy in compiled_strats)
                        generic_futures = (str(opts.get("asset_class") or opts.get("market") or "").lower() in {"future", "futures"}
                            or float(opts.get("futures_margin", opts.get("FuturesMargin", 0.0)) or 0.0) != 0.0
                            or any(str(item.get("asset_class", "")).lower() in {"future", "futures"} for item in metadata.values()))
                        if generic_futures and not (imported_futures or authored_margin):
                            raise ValueError(f"stats group {_name!r} min_free_cash does not support futures cash-margin reservation")
                        if any(target_members) and (generic_futures or imported_futures or authored_margin):
                            raise ValueError(f"stats group {_name!r} min_free_cash with a target member does not "
                                             "support futures")
                    bounded_values[group_index, RT_BOUNDED_GROUP_CAP_INDEX[cap_name]] = value
                    continue
                if raw_value is None:
                    continue
                if cap_name == "max_new_positions" and isinstance(raw_value, str):
                    try:
                        float(raw_value)
                    except ValueError:
                        owners = np.flatnonzero(membership[group_index])
                        if len(owners) == 0:
                            raise ValueError(f"stats group {_name!r} MaxNewPos formula requires a member") from None
                        from photontest.engine.strategy_numbers import (
                            MAX_NEW_EXTERN_MESSAGE, check_book_level_formula, has_inline_symbol_extern)
                        if has_inline_symbol_extern(raw_value):
                            raise ValueError(f"stats group {_name!r}: {MAX_NEW_EXTERN_MESSAGE}")
                        rule = _rewrite_portfolio_intrinsics(
                            lower_indicator_calls(parse_expression(raw_value)), preserve_aggregate_funcs=True)
                        _assert_field_runtime_contract(rule, "max_setups")
                        if str(opts.get("selector_mode") or opts.get("allocator_mode") or "sequential").lower() != "realtest":
                            # E0 review finding 4: the sequential selector reads no group cap values, so the formula
                            # would be ignored
                            raise ValueError(f"stats group {_name!r}: a MaxNewPos formula requires the RealTest selector "
                                             "(selector_mode='realtest')")
                        from photontest.engine.strategy_numbers import symbol_dependent_reads
                        if symbol_reads := symbol_dependent_reads(rule, matrices):
                            # E0 review finding 5: the formula is read once per bar at symbol 0, so a per-symbol value
                            # would depend on the panel's column order
                            raise ValueError(f"stats group {_name!r}: a MaxNewPos formula reads {', '.join(symbol_reads)}, "
                                             "which differs by symbol; read market data through a Library item that is "
                                             "the same on every symbol (e.g. #avg(...) or Extern($SYM, ...))")
                        if len(owners) > 1:
                            # A new-position budget shared by several members (PhotonTest extension): book-level
                            # values only, as a formula group cap; evaluated for the first member.
                            check_book_level_formula(rule, f"stats group {_name!r} MaxNewPos",
                                                     {n.lower() for n in _RUNTIME_VAR_TO_OPCODE}
                                                     | {n.lower() for n in REALTEST_RUNTIME_NAMES
                                                        + REALTEST_STATISTIC_SERIES_NAMES})
                            owner = compiled_strats[int(owners[0])] if int(owners[0]) < len(compiled_strats) else None
                            if owner is not None and str(getattr(owner, "entry_time", None) or "") in {"this_close", "next_close"}:
                                raise ValueError(f"stats group {_name!r} MaxNewPos formula with a close-entry first "
                                                 "member is not supported yet")
                        elif (int(owners[0]) < len(compiled_strats)
                              and compiled_strats[int(owners[0])].entry_context_shifted is False):
                            # E0: a this_close member decides and fills at one close; the formula would read that
                            # close's book before it is built
                            raise ValueError(f"stats group {_name!r} MaxNewPos formula with a this_close member is not "
                                             "supported yet")
                        max_new_rules[group_index] = (int(owners[0]), rule)
                        continue
                if cap_name in FORMULA_GROUP_CAPS and isinstance(raw_value, str):
                    try:
                        float(raw_value)
                    except ValueError:
                        # A PhotonTest extension: the cap is a formula evaluated once per bar on the book at the
                        # decision close (like MaxNewPos), reading book-level values only.
                        owners = np.flatnonzero(membership[group_index])
                        if len(owners) == 0:
                            raise ValueError(f"stats group {_name!r} {cap_name} formula needs a member") from None
                        from photontest.engine.strategy_numbers import (
                            MAX_NEW_EXTERN_MESSAGE, check_book_level_formula, has_inline_symbol_extern)
                        if has_inline_symbol_extern(raw_value):
                            raise ValueError(f"stats group {_name!r}: {MAX_NEW_EXTERN_MESSAGE}")
                        rule = _rewrite_portfolio_intrinsics(
                            lower_indicator_calls(parse_expression(raw_value)), preserve_aggregate_funcs=True)
                        _assert_field_runtime_contract(rule, "max_setups")
                        check_book_level_formula(rule, f"stats group {_name!r} {cap_name}",
                                                 {n.lower() for n in _RUNTIME_VAR_TO_OPCODE} | {n.lower() for n in REALTEST_RUNTIME_NAMES + REALTEST_STATISTIC_SERIES_NAMES})
                        owner = compiled_strats[int(owners[0])] if int(owners[0]) < len(compiled_strats) else None
                        if owner is not None and str(getattr(owner, "entry_time", None) or "") in {"this_close", "next_close"}:
                            raise ValueError(f"stats group {_name!r} {cap_name} formula with a close-entry first member "
                                             "is not supported yet")
                        target_members = [membership[group_index, si_] and getattr(st_, "position_mode", "orders") == "target"
                                          for si_, st_ in enumerate(compiled_strats)]
                        if any(target_members) and (cap_name == "max_positions" or not all(
                                target_members[si_] for si_ in owners)):
                            # RealTest DynamicSizing takes the value caps, not the position counts; a value formula
                            # over a group of target members is read by the target fill check
                            raise ValueError(f"stats group {_name!r} {cap_name} formula does not support target/DynamicSizing"
                                             + ("" if cap_name == "max_positions" else " beside ordinary members"))
                        cap_rules.append((group_index, cap_name, int(owners[0]), rule))
                        continue
                try:
                    value = float(raw_value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"stats group {_name!r} {cap_name} must be a number") from exc
                if np.isnan(value) or (cap_name not in {"min_net_exposure", "max_net_exposure"} and value < 0.0):
                    raise ValueError(f"stats group {_name!r} {cap_name} must be a nonnegative number")
                cap_values[group_index, RT_GROUP_CAP_INDEX[cap_name]] = value
            if bounded_values is not None:
                lower = bounded_values[group_index, RT_BOUNDED_GROUP_CAP_INDEX["min_net_invested"]]
                upper = bounded_values[group_index, RT_BOUNDED_GROUP_CAP_INDEX["max_net_invested"]]
                if np.isfinite(lower) and np.isfinite(upper) and lower > upper:
                    raise ValueError(f"stats group {_name!r} min_net_invested cannot exceed max_net_invested")
            if (
                cap_values[group_index, RT_GROUP_CAP_INDEX["min_net_exposure"]]
                > cap_values[group_index, RT_GROUP_CAP_INDEX["max_net_exposure"]]
            ):
                raise ValueError(
                    f"stats group {_name!r} min_net_exposure cannot exceed max_net_exposure"
                )
        sg_members = membership
        sg_max = max_same_symbol_values
        stats_group_max_same_category = category_cap_values
        # Compatibility field is an alias of the canonical membership matrix, not
        # a second membership system. Cap rows and MaxSameSym rows are aligned.
        if any(caps for _name, _members, _mss, caps, _msc in group_rows):
            stats_group_cap_members = sg_members
            stats_group_cap_values = cap_values
            stats_group_bounded_cap_values = bounded_values

    strategy_scope_names = {strategy.name.lower() for strategy in compiled_strats}
    stats_group_scope_names = {name.lower() for name in sg_names}
    multi_stat_groups = {name.lower() for gi, name in enumerate(sg_names)
                         if sg_members is not None and np.count_nonzero(sg_members[gi]) > 1}
    tracker_only_stat_groups = {name for gi, name in enumerate(sg_names) if name.lower() in multi_stat_groups
                                and all(compiled_strats[k].is_tracker for k in np.flatnonzero(sg_members[gi]))}
    tracker_only_stat_groups = {name.lower() for name in tracker_only_stat_groups}
    ambiguous_scope_names = strategy_scope_names & stats_group_scope_names
    if ambiguous_scope_names:
        name = sorted(ambiguous_scope_names)[0]
        raise ValueError(
            f"runtime Extern scope {name!r} is ambiguous between a strategy and StatsGroup"
        )
    for strategy in compiled_strats:
        runtime_nodes = (
            strategy.entry_setup_fallback_ast,
            strategy.setup_score_fallback_ast,
            strategy.setup_skip_fallback_ast,
            strategy.max_setups_fallback_ast,
            strategy.quantity_fallback_ast,
            strategy.entry_skip_fallback_ast,
            strategy.entry_trade_value_ast, strategy.exit_trade_value_ast,
            strategy.roll_cost_ast if isinstance(strategy.roll_cost_ast, Expr) else None,
            strategy.exit_rule_fallback_ast,
            strategy.exit_limit_fallback_ast,
            strategy.exit_stop_fallback_ast,
        )
        for root in runtime_nodes:
            if root is None:
                continue
            for node in walk(root):
                if not isinstance(node, FuncCall) or node.name.lower() != "extern" or len(node.args) != 2:
                    continue
                ref_node = node.args[0]
                ref = (
                    str(ref_node.name)
                    if isinstance(ref_node, Variable)
                    else str(ref_node.value)
                    if isinstance(ref_node, String)
                    else ""
                )
                clean = ref.lstrip("@").lower()
                if clean == "combined":
                    continue
                if clean not in strategy_scope_names and clean not in stats_group_scope_names:
                    raise ValueError(
                        f"strategy {strategy.name!r} references unknown runtime Extern scope {ref!r}"
                    )
    # RES-7: StrategyBarsPer* inside Extern over @combined or a StatsGroup has no single
    # value (the members can run on different clocks), so such a formula is rejected
    for strategy in compiled_strats:
        for field in dataclasses.fields(strategy):
            root = getattr(strategy, field.name)
            if not isinstance(root, Expr):
                continue
            for node in walk(root):
                if not (isinstance(node, FuncCall) and node.name.lower() == "extern"
                        and len(node.args) == 2 and _is_extern_group_ref(node.args[0])):
                    continue
                clean = str(node.args[0].name).lstrip("@").lower()
                group_reads = {inner.name.lower() for inner in walk(node.args[1]) if isinstance(inner, Variable)}
                if clean in multi_stat_groups and group_reads & {
                    name.lower() for name in REALTEST_RUNTIME_NAMES
                    if name not in REALTEST_MULTI_GROUP_STATISTICS | REALTEST_GROUP_EQUITY_STATISTICS
                }:
                    raise ValueError("RealTest statistic reads over a multi-strategy StatsGroup support only the equity statistics (TWEQ, NetPct, DD*, MaxDD*) and native-settled WinAmt/Exits/investment/dividends/FuturesMargin/RollCosts")
                if clean in tracker_only_stat_groups and group_reads & {
                        name.lower() for name in REALTEST_GROUP_EQUITY_STATISTICS}:
                    raise ValueError(f"Extern(@{clean}, ...): the equity statistics of a StatsGroup are its non-tracker "
                                     "members' summed P&L, and every member of this group is a tracker")
                if not field.name.endswith('_fallback_ast'):
                    continue
                if clean != "combined" and clean not in stats_group_scope_names:
                    continue
                for inner in walk(node.args[1]):
                    if isinstance(inner, Variable) and str(
                        canonical_runtime_identifier(str(inner.name)) or ""
                    ).startswith("StrategyBarsPer"):
                        raise ValueError(
                            f"strategy {strategy.name!r}: Extern({node.args[0].name}, {inner.name}) "
                            "has no single value: the members of a combined or StatsGroup scope "
                            "can have different bars per period; read it from one strategy's scope"
                        )

    for strategy in reduced_entry_strategies:
        # Gate without a fallback AST is the complete entry predicate. The
        # driver materializes it only on due rows; compiled signals stay zero.
        strategy.entry_setup_fallback_ast = None

    # Packed arrays are the canonical compiled storage. Required fields are
    # written as each strategy completes; optional fields are packed here.
    # Optional entry prices stay on their strategies.
    def _pack_optional_field(
        sources: list[np.ndarray | None],
        strategy_field: str,
        *,
        dtype: np.dtype,
        fill_value: float | bool,
        broadcast_when_all_absent: bool = False,
    ) -> np.ndarray:
        if not sources:
            return np.zeros((0, d, n), dtype=dtype)
        # A source that holds only the fill value reads exactly like an absent
        # one, so it is dropped instead of being copied into a full plane.
        for strategy_index, matrix in enumerate(sources):
            if matrix is None:
                continue
            if np.isnan(fill_value):
                fill_only = bool(np.isnan(matrix).all())
            else:
                fill_only = not np.any(matrix != fill_value)
            if fill_only:
                sources[strategy_index] = None
                setattr(compiled_strats[strategy_index], strategy_field, None)
        if broadcast_when_all_absent and all(matrix is None for matrix in sources):
            packed = np.broadcast_to(
                np.asarray(fill_value, dtype=dtype),
                (len(sources), d, n),
            )
        else:
            packed = np.full(
                (len(sources), d, n), fill_value, dtype=dtype
            )
            for strategy_index, matrix in enumerate(sources):
                if matrix is None:
                    continue
                packed[strategy_index] = matrix
                setattr(
                    compiled_strats[strategy_index],
                    strategy_field,
                    packed[strategy_index],
                )
        sources.clear()
        return packed

    setup_skip_packed = _pack_optional_field(
        skip_packed,
        "setup_skip_matrix",
        dtype=np.dtype(np.bool_),
        fill_value=False,
        broadcast_when_all_absent=True,
    )
    # Optional order prices remain on their strategies; dense packing adds
    # full NaN planes for strategies that never use that order type.
    limit_extra_packed = _pack_optional_field(
        lex_packed,
        "limit_extra",
        dtype=np.dtype(np.float64),
        fill_value=np.nan,
        broadcast_when_all_absent=True,
    )
    # The parser lowercases Extern(Name); live matches strategy names the same way.
    name_to_idx = {st.name.lower(): i for i, st in enumerate(compiled_strats)}
    dep_ids_per_s: list[list[int]] = []
    for si, dep_names in enumerate(extern_dep_names):
        ids: list[int] = []
        for dn in dep_names:
            di = name_to_idx.get(dn.lower())
            if di is None:
                raise ValueError(
                    f"strategy {compiled_strats[si].name!r}: Extern({dn}) matches no strategy in this run"
                )
            ids.append(int(di))
        ids = sorted(set(ids))
        dep_ids_per_s.append(ids)
        compiled_strats[si].extern_deps = ids
    kmax = 0
    for ids in dep_ids_per_s:
        if len(ids) > kmax:
            kmax = int(len(ids))
    if kmax <= 0:
        kmax = 1
    extern_deps_ids = np.full((len(compiled_strats), kmax), -1, dtype=np.int32)
    extern_deps_counts = np.zeros(len(compiled_strats), dtype=np.int32)
    for si, ids in enumerate(dep_ids_per_s):
        extern_deps_counts[si] = int(len(ids))
        for kk, di in enumerate(ids):
            extern_deps_ids[si, kk] = int(di)

    unique_category_matrices: list[np.ndarray] = []
    category_matrix_ids = np.full(len(category_packed), -1, dtype=np.int32)
    category_identity_to_id: dict[int, int] = {}
    for strategy_index, category_matrix in enumerate(category_packed):
        if category_matrix is None:
            continue
        identity = id(category_matrix)
        matrix_id = category_identity_to_id.get(identity)
        if matrix_id is None:
            matrix_id = len(unique_category_matrices)
            category_identity_to_id[identity] = matrix_id
            unique_category_matrices.append(category_matrix)
        category_matrix_ids[strategy_index] = int(matrix_id)

    return CompiledPortfolio(
        strategies=compiled_strats,
        strategy_objs=list(strategies),
        matrices=matrices,
        initial_capital=float(initial_capital),
        start_idx=int(start_idx),
        entry_signals_packed=entry_signals_packed,
        setup_scores_packed=ScoreRows(score_rows, score_bar_to_row, n),
        setup_skip_packed=setup_skip_packed,
        limit_extra_packed=limit_extra_packed,
        sides=np.asarray(sides, dtype=np.int32),
        stats_group_members=sg_members,
        stats_group_names=sg_names,
        stats_group_max_entries=(tuple(normalized_cfg[name].get("max_entries") for name in sg_names)
                                 if sg_members is not None else ()),
        stats_group_max_same_symbol=sg_max,
        stats_group_max_new_rules=(tuple(max_new_rules.get(index) for index in range(len(sg_names)))
                                   if max_new_rules else ()),
        stats_group_cap_rules=tuple(cap_rules),
        extern_deps_ids=extern_deps_ids,
        stats_group_cap_members=stats_group_cap_members,
        stats_group_cap_values=stats_group_cap_values,
        stats_group_bounded_cap_values=stats_group_bounded_cap_values,
        category_values_packed=(
            np.stack(unique_category_matrices, axis=0)
            if has_category_expression else None
        ),
        category_matrix_ids=(category_matrix_ids if has_category_expression else None),
        category_caps=(
            np.asarray(category_caps, dtype=np.int64)
            if has_category_expression else None
        ),
        stats_group_max_same_category=stats_group_max_same_category,
        beta_calculation=opts.get("_beta_calculation"),
        extern_deps_counts=extern_deps_counts,
        strategy_clock_plans=strategy_clock_plans,
        coarse_execution_bindings=coarse_execution_bindings,
        rt_source_settlement_rows=rt_source_settlement_rows,
        # The symbol order the caller named (run_backtest sets the same): a direct run_simulation applies
        # per-symbol values (declared point values) by it.
        symbols=list(symbols) if symbols is not None else None,
    )


__all__ = [
    "CompiledExpr",
    "build_matrix_index",
    "classify_expression",
    "lower_indicator_calls",
    "compile_static",
    "flatten_expr",
    "compile_expression",
    "extract_extern_deps",
    "compile_portfolio",
]
