"""AST-based expression evaluator for the PhotonTest expression language.

Two evaluation modes matching the engine's two paths:

1. **Row evaluation** (``eval_row``) — vectorised over N symbols for a given
    bar or range of bars. Used for library expressions, entry signals, setup
    scores, and any expression without position context.

2. **Scalar evaluation** (``eval_scalar``) — single float/bool per bar per
    position. Used for exit rules that reference ``bars_held``,
    ``fill_price``, etc.

Important gotchas:
- Function-to-indicator resolution is intentionally conservative. We only map
  supported raw OHLCV forms (plus ``V`` / ``V*C`` special cases) to prebuilt
  indicator matrices. Arbitrary library variables must fall through to normal
  evaluation.
- ``Extern(symbol, expr)`` is available in row evaluation and in scalar
    evaluation when callers provide full-universe arrays plus symbol order.
    Missing symbols resolve to ``NaN`` rather than raising.
"""
from __future__ import annotations

import math
import operator
from statistics import NormalDist
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np
from numba import njit
from numba.extending import register_jitable

from photontest.realtest_math import calendar_days, leading_digits, nth_of_month, rescale, round_to_step
from photontest.realtest_indicators import REALTEST_SERIES_FUNCTIONS
from photontest.own_bars import OwnColumn, OwnRows, own_rows_of

from photontest.expr_constants import OHLCV_BASES as _OHLCV_BASES
from photontest.expr_ast import (
    BinOp,
    Compare,
    CrossAgg,
    Expr,
    FuncCall,
    Number,
    Offset,
    String,
    UnaryOp,
    Variable,
    walk,
    ast_to_string,
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ExpressionError(Exception):
    """Base class for evaluation-time expression errors."""
    pass


class AssertFailure(ExpressionError):
    """A RealTest assertion chooses Stop in headless execution."""


def _assert_failure(node: Expr, ctx: Any, index: tuple[int, ...] | None = None) -> AssertFailure:
    text = node.args[1].value if len(node.args) == 2 else ""
    symbol = "unknown"
    symbols = getattr(ctx, "symbols", None)
    if index is not None and symbols and index[-1] < len(symbols):
        symbol = symbols[index[-1]]
    message = f"RealTest Assert failed: {ast_to_string(node.args[0])}; symbol={symbol}; bar={ctx.bar}"
    if text:
        message += f"; {text}"
    return AssertFailure(message)


def _unknown_variable_error(name: str) -> ExpressionError:
    if str(name).lower() in _FILL_MEMORY_NAMES:
        return ExpressionError(rust_core_only_message(name))
    msg = f"Unknown variable '{name}' — not in context"
    from photontest.engine.indicator_registry import indicator_name_to_request

    if indicator_name_to_request(str(name)) is not None:
        msg += (
            f". Hint: did you forget to pre-compute indicator '{name}'? "
            "Call preprocess_library() first, then compute_indicators()."
        )
    return ExpressionError(msg)


# ---------------------------------------------------------------------------
# Operator dispatch tables
# ---------------------------------------------------------------------------

def _is_bool_value(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_)) or getattr(value, "dtype", None) == np.bool_


# Comparisons are 1/0 numbers in arithmetic, as in the scalar evaluator: NumPy adds two bool
# arrays as a logical OR and refuses bool - bool and -bool.
def vec_add(a: Any, b: Any) -> Any:
    if _is_bool_value(a) and _is_bool_value(b):
        return np.add(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return np.add(a, b)


def vec_subtract(a: Any, b: Any) -> Any:
    if _is_bool_value(a) and _is_bool_value(b):
        return np.subtract(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    return np.subtract(a, b)


def vec_negate(a: Any) -> Any:
    return -np.asarray(a, dtype=np.float64) if _is_bool_value(a) else -a


@register_jitable
def logical_and(a: float, b: float) -> float | bool:
    """RealTest boolean values: missing on the left stops before the right."""
    if np.isnan(a):
        return np.nan
    if a == 0.0:
        return False
    if np.isnan(b):
        return np.nan
    return bool(b)


@register_jitable
def logical_or(a: float, b: float) -> float | bool:
    if np.isnan(a):
        return np.nan
    if a != 0.0:
        return True
    if np.isnan(b):
        return np.nan
    return bool(b)


@register_jitable
def logical_not(a: float) -> float | bool:
    return np.nan if np.isnan(a) else not bool(a)


def is_true(value: Any) -> bool:
    """A filter's Boolean read: a missing value counts as false."""
    return bool(value) and value == value


# Comparison codes in kernel order: FlatExpr and core bytecode pass ``op - OP_GT``.
CMP_GT, CMP_LT, CMP_GE, CMP_LE, CMP_EQ, CMP_NE = 0, 1, 2, 3, 4, 5


@register_jitable
def compare_values(code: int, a: float, b: float) -> float | bool:
    """RealTest comparison (native controls w3_expr/cmp_nan and cmp_inf): a missing side
    gives missing, and an infinite side compares equal to anything (``=``, ``>=``, ``<=``
    are true; ``<>``, ``>``, ``<`` are false)."""
    if np.isnan(a) or np.isnan(b):
        return np.nan
    if a == b or np.isinf(a) or np.isinf(b):
        return code == CMP_EQ or code == CMP_GE or code == CMP_LE
    if a < b:
        return code == CMP_LT or code == CMP_LE or code == CMP_NE
    return code == CMP_GT or code == CMP_GE or code == CMP_NE


@register_jitable
def divide_values(a: float, b: float) -> float:
    """RealTest division: any value divided by zero is zero (native control w3_expr/div_zero)."""
    return 0.0 if b == 0.0 else a / b


@register_jitable
def if_value(condition: float, a: float, b: float) -> float:
    """RealTest If(): a missing condition gives missing; any other nonzero value, infinity
    included, picks the first branch (native control w3_expr/if_nan)."""
    if np.isnan(condition):
        return np.nan
    return a if condition != 0.0 else b


def _matrix_op_order(a: Any, b: Any) -> str | None:
    """Fuse native bool/float matrices; retain NumPy's C/F output order."""
    if type(a) is not np.ndarray or type(b) is not np.ndarray:
        return None
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        return None
    for arr in (a, b):
        if not arr.dtype.isnative or arr.dtype not in (np.dtype('bool'), np.dtype('float32'), np.dtype('float64')):
            return None
        if not (arr.flags.c_contiguous or arr.flags.f_contiguous or arr.strides == (0, 0)):
            return None
    # For F-order plus a broadcast constant, NumPy's masks can change the
    # output order depending on missing/infinite cells. Leave that path intact.
    if any(arr.strides == (0, 0) for arr in (a, b)) and any(
        arr.flags.f_contiguous and not arr.flags.c_contiguous for arr in (a, b)
    ):
        return None
    if any(arr.flags.c_contiguous and not arr.flags.f_contiguous for arr in (a, b)):
        return 'C'
    return 'F' if any(arr.flags.f_contiguous and not arr.flags.c_contiguous for arr in (a, b)) else 'C'


# The nogil kernels below return only counts: boxing an array allocated in a nogil kernel while
# other threads run raised "NRT_adapt_ndarray_to_python: 'descr' is NULL" (2026-11-13).
@njit(cache=True, nogil=True)
def _matrix_expand_missing(result, values):
    codes = result.view(np.uint8)
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            values[i, j] = np.nan if codes[i, j] == 2 else codes[i, j]


def _matrix_predicate_values(result: np.ndarray, missing: int) -> np.ndarray:
    """Compact 0/1/2 predicate codes as bool, expanded to float64 only when 2 (missing) occurs."""
    if not missing:
        return result
    values = np.empty_like(result, dtype=np.float64)
    _matrix_expand_missing(result, values)
    return values


@njit(cache=True, nogil=True)
def _matrix_and(a, b, result):
    # An integer reduction lets LLVM vectorize without relaxing NaN semantics.
    codes = result.view(np.uint8)
    missing = 0
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            value = logical_and(a[i, j], b[i, j])
            is_missing = np.isnan(value)
            codes[i, j] = int(value != 0.0) + int(is_missing)
            missing += is_missing
    return missing


@njit(cache=True, nogil=True)
def _matrix_or(a, b, result):
    codes = result.view(np.uint8)
    missing = 0
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            value = logical_or(a[i, j], b[i, j])
            is_missing = np.isnan(value)
            codes[i, j] = int(value != 0.0) + int(is_missing)
            missing += is_missing
    return missing


@njit(cache=True, nogil=True, error_model="numpy")
def _matrix_divide(a, b, out):
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            # NumPy first promotes both operands to the division output dtype.
            if out.itemsize == 4:
                out[i, j] = divide_values(np.float32(a[i, j]), np.float32(b[i, j]))
            else:
                out[i, j] = divide_values(np.float64(a[i, j]), np.float64(b[i, j]))


def vec_and(a: Any, b: Any) -> Any:
    a, b = np.asarray(a), np.asarray(b)
    order = _matrix_op_order(a, b)
    if order is not None:
        result = np.empty(a.shape, dtype=np.bool_, order=order)
        return _matrix_predicate_values(result, _matrix_and(a, b, result))
    missing = np.isnan(a) | ((a != 0.0) & np.isnan(b))
    result = np.logical_and(a, b)
    return np.where(missing, np.nan, result) if np.any(missing) else result


def vec_or(a: Any, b: Any) -> Any:
    a, b = np.asarray(a), np.asarray(b)
    order = _matrix_op_order(a, b)
    if order is not None:
        result = np.empty(a.shape, dtype=np.bool_, order=order)
        return _matrix_predicate_values(result, _matrix_or(a, b, result))
    missing = np.isnan(a) | ((a == 0.0) & np.isnan(b))
    result = np.logical_or(a, b)
    return np.where(missing, np.nan, result) if np.any(missing) else result


def vec_not(a: Any) -> Any:
    missing = np.isnan(a)
    result = np.logical_not(a)
    return np.where(missing, np.nan, result) if np.any(missing) else result


def vec_divide(a: Any, b: Any) -> Any:
    """divide_values over arrays, keeping NumPy's result dtype."""
    order = _matrix_op_order(a, b)
    if order is not None:
        dtype = np.result_type(a, b)
        out = np.empty(a.shape, dtype=np.float64 if dtype == np.bool_ else dtype, order=order)
        _matrix_divide(a, b, out)
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.divide(a, b)
    zero = np.asarray(b) == 0
    return np.where(zero, np.zeros((), dtype=np.result_type(out)), out) if np.any(zero) else out


def _vec_compare(fn: Callable, code: int) -> Callable:
    """compare_values over arrays; plain NumPy where no side is missing or infinite."""
    infinite_result = code in (CMP_EQ, CMP_GE, CMP_LE)

    @njit(cache=True, nogil=True)
    def matrix_compare(a, b, result):
        # Closing over the code compiles one branch-free kernel per comparison.
        codes = result.view(np.uint8)
        missing = 0
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                value = compare_values(code, a[i, j], b[i, j])
                is_missing = np.isnan(value)
                codes[i, j] = int(value != 0.0) + int(is_missing)
                missing += is_missing
        return missing

    def compare(a: Any, b: Any) -> Any:
        order = _matrix_op_order(a, b)
        if order is not None:
            if a.dtype == b.dtype == np.bool_:
                return fn(a, b)  # already one NumPy pass, with no missing/inf masks
            result = np.empty(a.shape, dtype=np.bool_, order=order)
            return _matrix_predicate_values(result, matrix_compare(a, b, result))
        result = fn(a, b)
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf" or "f" not in a.dtype.kind + b.dtype.kind:
            return result
        infinite = np.isinf(a) | np.isinf(b)
        if np.any(infinite):
            result = np.where(infinite, infinite_result, result)
        missing = np.isnan(a) | np.isnan(b)
        return np.where(missing, np.nan, result) if np.any(missing) else result

    return compare


_VEC_BINOPS: dict[str, Callable] = {
    "+": vec_add,
    "-": vec_subtract,
    "*": np.multiply,
    "/": vec_divide,
    "//": lambda a, b: np.where(np.asarray(b, dtype=np.float64) == 0.0, np.nan, np.floor(np.divide(a, b))),
    "%": np.mod,
    "MOD": np.fmod,
    "&": vec_and,
    "|": vec_or,
}

_VEC_COMPOPS: dict[str, Callable] = {
    ">":  _vec_compare(np.greater, CMP_GT),
    "<":  _vec_compare(np.less, CMP_LT),
    ">=": _vec_compare(np.greater_equal, CMP_GE),
    "<=": _vec_compare(np.less_equal, CMP_LE),
    "==": _vec_compare(np.equal, CMP_EQ),
    "!=": _vec_compare(np.not_equal, CMP_NE),
}


def _safe_scalar_mod(a: float, b: float) -> float:
    if b == 0.0:
        return float("nan")
    return a % b


@njit(cache=True)
def remainder_values(a: float, b: float) -> float:
    """RealTest MOD: floating remainder with the dividend's sign."""
    return np.fmod(a, b) if b != 0.0 else np.nan


def _safe_scalar_floor_div(a: float, b: float) -> float:
    if b == 0.0:
        return float("nan")
    return math.floor(a / b)


def _scalar_like_numpy(fn: Callable, *args: Any) -> float:
    # Same NaN/inf results as the vector path, never a complex number or an exception.
    with np.errstate(all="ignore"):
        return float(fn(*(np.float64(a) for a in args)))


_SCALAR_BINOPS: dict[str, Callable] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": divide_values,
    "//": _safe_scalar_floor_div,
    "%": _safe_scalar_mod,
    "MOD": remainder_values,
    "&": logical_and,
    "|": logical_or,
}

def _scalar_compare(fn: Callable, code: int) -> Callable:
    def compare(a: Any, b: Any) -> Any:
        try:
            a_value, b_value = float(a), float(b)
        except (TypeError, ValueError):
            return fn(a, b)  # strings (Symbol == "X") and other non-numeric values
        return compare_values(code, a_value, b_value)

    return compare


_SCALAR_COMPOPS: dict[str, Callable] = {
    ">":  _scalar_compare(operator.gt, CMP_GT),
    "<":  _scalar_compare(operator.lt, CMP_LT),
    ">=": _scalar_compare(operator.ge, CMP_GE),
    "<=": _scalar_compare(operator.le, CMP_LE),
    "==": _scalar_compare(operator.eq, CMP_EQ),
    "!=": _scalar_compare(operator.ne, CMP_NE),
}

# ---------------------------------------------------------------------------
# Built-in functions (vectorised versions)
# ---------------------------------------------------------------------------

def _vec_if(cond: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dtype = np.result_type(np.asarray(a), np.asarray(b))
    if dtype.kind not in "biuf":  # text branches: no missing value to give
        return np.where(np.asarray(cond).astype(bool), a, b)
    return nan_if(cond, a, b, dtype if dtype.kind == "f" else np.float64)


def _vec_min(*args: np.ndarray) -> np.ndarray:
    result = args[0]
    for a in args[1:]:
        result = np.fmin(result, a)
    return result


def _vec_max(*args: np.ndarray) -> np.ndarray:
    result = args[0]
    for a in args[1:]:
        result = np.fmax(result, a)
    return result


def _vec_rt_min(*args: np.ndarray) -> np.ndarray:
    result = args[0]
    for value in args[1:]:
        result = np.minimum(result, value)
    return result


def _vec_rt_max(*args: np.ndarray) -> np.ndarray:
    result = args[0]
    for value in args[1:]:
        result = np.maximum(result, value)
    return result


def _vec_clamp(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(x, lo), hi)


def _scalar_min(*args: Any) -> float:
    """Match the vector/compiled evaluator's NaN-aware minimum."""
    values = tuple(float(value) for value in args)
    finite_or_inf = tuple(value for value in values if not math.isnan(value))
    return min(finite_or_inf) if finite_or_inf else float("nan")


def _scalar_max(*args: Any) -> float:
    """Match the vector/compiled evaluator's NaN-aware maximum."""
    values = tuple(float(value) for value in args)
    finite_or_inf = tuple(value for value in values if not math.isnan(value))
    return max(finite_or_inf) if finite_or_inf else float("nan")


def _scalar_rt_min(*args: Any) -> float:
    values = tuple(float(value) for value in args)
    return float("nan") if any(math.isnan(value) for value in values) else min(values)


def _scalar_rt_max(*args: Any) -> float:
    values = tuple(float(value) for value in args)
    return float("nan") if any(math.isnan(value) for value in values) else max(values)


def _scalar_clamp(x: Any, lo: Any, hi: Any) -> float:
    values = tuple(float(value) for value in (x, lo, hi))
    if any(math.isnan(value) for value in values):
        return float("nan")
    return min(max(values[0], values[1]), values[2])


def _safe_vec_sqrt(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.where(arr >= 0.0, arr, np.nan))


def _safe_vec_log(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(np.where(arr > 0.0, arr, np.nan))


def _safe_vec_logit(x: Any) -> np.ndarray:
    """Log-odds transform: logit(p) = log(p / (1 - p)).

    Values outside (0, 1) yield NaN; 0 yields -inf, 1 yields +inf.
    """
    arr = np.asarray(x, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        valid = (arr >= 0.0) & (arr <= 1.0)
        ratio = np.where(valid & (arr < 1.0), arr / (1.0 - arr), np.nan)
        # Handle endpoints explicitly.
        result = np.log(np.where(ratio > 0.0, ratio, np.nan))
        result = np.where(valid & (arr == 0.0), -np.inf, result)
        result = np.where(valid & (arr == 1.0), np.inf, result)
        return result


def _safe_scalar_logit(x: Any) -> float:
    v = float(x)
    if math.isnan(v) or v < 0.0 or v > 1.0:
        return float("nan")
    if v == 0.0:
        return float("-inf")
    if v == 1.0:
        return float("inf")
    return math.log(v / (1.0 - v))


def _vec_nonan(x: np.ndarray, replacement: Any = 0.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    repl = np.asarray(replacement, dtype=np.float64)
    return np.where(np.isnan(arr), repl, arr)


def _vec_cdf(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.vectorize(math.erf)(arr / math.sqrt(2.0)))


def _vec_icdf(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    normal = NormalDist()
    out = np.empty_like(arr, dtype=np.float64)
    flat_in = arr.ravel()
    flat_out = out.ravel()
    for idx, value in enumerate(flat_in):
        if np.isnan(value):
            flat_out[idx] = np.nan
            continue
        try:
            flat_out[idx] = float(normal.inv_cdf(float(value)))
        except Exception:
            flat_out[idx] = np.nan
    return out


def _vec_minn(rank: np.ndarray, *values: np.ndarray) -> np.ndarray:
    if not values:
        return np.asarray([], dtype=np.float64)
    ranks = np.asarray(rank, dtype=np.float64)
    stacked = np.stack([np.asarray(value, dtype=np.float64) for value in values], axis=0)
    out = np.full(stacked.shape[1:], np.nan, dtype=np.float64)
    n_vals = stacked.shape[0]
    for idx in np.ndindex(out.shape):
        rank_value = float(ranks[idx])
        if not np.isfinite(rank_value):
            continue
        col = stacked[(slice(None),) + idx]
        if np.any(np.isnan(col)):
            continue
        rank_int = int(np.rint(rank_value))
        if rank_int < 1:
            rank_int = 1
        if rank_int > n_vals:
            rank_int = n_vals
        out[idx] = float(np.partition(col, rank_int - 1)[rank_int - 1])
    return out


def _safe_scalar_sqrt(x: float) -> float:
    return math.sqrt(x) if x >= 0.0 else float("nan")


def _safe_scalar_log(x: float) -> float:
    return math.log(x) if x > 0.0 else float("nan")


def _scalar_cdf(x: float) -> float:
    return float(NormalDist().cdf(float(x)))


def _scalar_icdf(x: float) -> float:
    try:
        return float(NormalDist().inv_cdf(float(x)))
    except Exception:
        return float("nan")


def _scalar_minn(rank: float, *values: float) -> float:
    if not values:
        return float("nan")
    rank_value = float(rank)
    if not math.isfinite(rank_value):
        return float("nan")
    vals = [float(v) for v in values]
    if any(math.isnan(v) for v in vals):
        return float("nan")
    rank_int = int(round(rank_value))
    if rank_int < 1:
        rank_int = 1
    if rank_int > len(vals):
        rank_int = len(vals)
    return float(sorted(vals)[rank_int - 1])


def _lookup_data_array(name: str, data_arrays: dict[str, np.ndarray]) -> np.ndarray:
    if name in data_arrays:
        return data_arrays[name]
    ci_map = {k.lower(): k for k in data_arrays}
    actual = ci_map.get(name.lower())
    if actual is not None:
        return data_arrays[actual]
    raise _unknown_variable_error(name)


def _coerce_positive_int_scalar(value: Any, *, func_name: str, arg_name: str = "period") -> int:
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ExpressionError(f"{func_name}() {arg_name} must evaluate to a positive integer")
    numeric = float(value)
    if not math.isfinite(numeric) or int(numeric) != numeric or int(numeric) < 1:
        raise ExpressionError(f"{func_name}() {arg_name} must evaluate to a positive integer")
    return int(numeric)


def _coerce_nonnegative_int_scalar(value: Any, *, func_name: str, arg_name: str = "offset") -> int:
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ExpressionError(f"{func_name}() {arg_name} must evaluate to a non-negative integer")
    numeric = float(value)
    if not math.isfinite(numeric) or int(numeric) != numeric or int(numeric) < 0:
        raise ExpressionError(f"{func_name}() {arg_name} must evaluate to a non-negative integer")
    return int(numeric)


def _coerce_row_constant_positive_int(value: Any, *, func_name: str, arg_name: str = "period") -> int:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        raise ExpressionError(f"{func_name}() {arg_name} must evaluate to a positive integer")
    first = float(arr.flat[0])
    if not np.allclose(arr, first, equal_nan=True):
        raise ExpressionError(f"{func_name}() {arg_name} must be row-invariant")
    return _coerce_positive_int_scalar(first, func_name=func_name, arg_name=arg_name)


def window_count_is_runtime(count: Expr) -> bool:
    """A window count other than a plain number (BarsHeld, a Data item, 1+2). Such a count follows the native window
    rule below; a plain number keeps its prepared or row path."""
    return not isinstance(count, Number)


def _runtime_window_is_short(series: np.ndarray, count: Expr, ctx: "BarContext", period: int) -> bool:
    """RealTest without UseAvailableBars: a runtime window longer than the series' history has no value. History
    starts at the first finite row, so a late listing's missing prefix does not count. A gappy symbol's window
    counts its own bars."""
    if ctx.use_available_bars or not window_count_is_runtime(count):
        return False
    if ctx.own is not None:
        place = int(ctx.own.pos[int(ctx.bar)])
        return place + 1 < period or not np.isfinite(series[ctx.own.rows[:place + 2 - period]]).any()
    start = int(ctx.bar) + 1 - period
    return start < 0 or not np.isfinite(series[:start + 1]).any()


def _single_column_own(own: OwnRows | None, j: int) -> OwnRows | None:
    """The index of a one-column view of column ``j`` (an Extern's context)."""
    if own is None or own.slot[j] < 0:
        return None
    slot = int(own.slot[j])
    return OwnRows(np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int32), own.pos[:, [slot]],
                   own.rows[:, [slot]], own.counts[[slot]])


def _extern_no_bar(arrays: dict[str, Any] | None, j: int, bar: int) -> bool:
    """Whether symbol column ``j`` has no bar on row ``bar``: RealTest returns nan for a reference to a symbol on a
    date where it has no bar (realtest_guide.txt 13158, 9531-9532), whatever the Extern formula (a calendar value, a
    constant, NoNaN, a window); the static strategy-field path masks the same way (`_evaluate_extern_requests`)."""
    close = (arrays or {}).get("C")
    if not isinstance(close, np.ndarray) or close.ndim != 2 or not 0 <= bar < close.shape[0]:
        return False
    return not np.isfinite(close[bar, j])


def _extern_own(arrays: dict[str, Any] | None, j: int) -> OwnColumn | None:
    """The own bars of column ``j`` of the full-universe arrays."""
    own = own_rows_of((arrays or {}).get("C"))
    return None if own is None else own.column(j)


def _own_window(ctx: "BarContext", series: np.ndarray, period: int) -> np.ndarray:
    """The trailing window of a scalar series: its last ``period`` rows, or a gappy symbol's last
    ``period`` own bars (none on a row without a bar)."""
    if ctx.own is not None:
        return series[ctx.own.window_rows(int(ctx.bar), period)]
    end = int(ctx.bar) + 1
    return series[max(0, end - period):end]


def _own_window_is_empty(ctx: "BarContext", window: np.ndarray) -> bool:
    """A gappy symbol's window holding a real bar with an empty value has no value."""
    return ctx.own is not None and not np.isfinite(window).all()


def _own_row_window(matrix: np.ndarray, start: int, end: int, own: OwnRows | None) -> np.ndarray:
    """``matrix[start:end]`` with each gappy column holding its own bars, aligned to the last row."""
    window = matrix[start:end]
    if own is None:
        return window
    window = np.array(window, dtype=np.float64)
    size = window.shape[0]
    for slot, j in enumerate(own.columns):
        place = int(own.pos[end - 1, slot])
        taken = own.rows[max(0, place + 1 - size):place + 1, slot] if place >= 0 else own.rows[:0, slot]
        window[:, j] = np.nan
        if taken.size:
            window[size - taken.size:, j] = matrix[taken, j]
    return window


def _bars_since_extreme_1d(window: np.ndarray, *, kind: str) -> float:
    finite_mask = np.isfinite(window)
    if not np.any(finite_mask):
        return float("nan")
    finite = window[finite_mask]
    target = float(np.max(finite)) if kind == "highest" else float(np.min(finite))
    for idx in range(len(window) - 1, -1, -1):
        value = window[idx]
        if np.isfinite(value) and float(value) == target:
            return float(len(window) - 1 - idx)
    return float("nan")


def _row_extreme_bars(
    *,
    data_arrays: dict[str, np.ndarray],
    row_shape: tuple[int, ...],
    bar: int | None,
    func_name: str,
    series_name: str,
    period: int,
    kind: str,
    own: OwnRows | None = None,
) -> np.ndarray:
    if bar is None:
        raise ExpressionError(f"{func_name}() requires bar index in row context")

    series = np.asarray(_lookup_data_array(series_name, data_arrays), dtype=np.float64)
    end = int(bar) + 1
    start = max(0, end - period)

    if series.ndim == 2:
        window = series[start:end]
        out = np.full((window.shape[1],), np.nan, dtype=np.float64)
        for col in range(window.shape[1]):
            out[col] = _bars_since_extreme_1d(window[:, col], kind=kind)
        if own is not None:  # a gappy symbol's last ``period`` own bars; an empty value empties them
            for slot, col in enumerate(own.columns):
                place = int(own.pos[int(bar), slot])
                values = series[own.rows[max(0, place + 1 - period):place + 1, slot], col] if place >= 0 else series[:0, col]
                out[col] = np.nan if not np.isfinite(values).all() else _bars_since_extreme_1d(values, kind=kind)
        return out

    if series.ndim == 1:
        value = _bars_since_extreme_1d(series[start:end], kind=kind)
        return np.full(row_shape, value, dtype=np.float64)

    raise ExpressionError(f"{func_name}() does not support arrays with ndim={series.ndim}")


def _row_cross_values(
    left: np.ndarray,
    right: np.ndarray,
    *,
    ctx: "RowContext",
    left_node: Expr,
    right_node: Expr,
) -> np.ndarray:
    current_left = np.asarray(left, dtype=np.float64)
    current_right = np.asarray(right, dtype=np.float64)
    if current_left.shape != current_right.shape:
        raise ExpressionError("Cross() requires arguments with matching shapes")

    if current_left.ndim == 2:
        prev_left = np.vstack([np.full((1, current_left.shape[1]), np.nan, dtype=np.float64), current_left[:-1]])
        prev_right = np.vstack([np.full((1, current_right.shape[1]), np.nan, dtype=np.float64), current_right[:-1]])
    else:
        if ctx.all_data is None or ctx.bar is None:
            raise ExpressionError("Cross() requires all_data and bar index in row context when evaluating single-row data")
        prev_left = np.asarray(ctx.get_offset(left_node, 1), dtype=np.float64)
        prev_right = np.asarray(ctx.get_offset(right_node, 1), dtype=np.float64)

    return np.logical_and(current_left > current_right, prev_left <= prev_right)


def _scalar_cross_value(left: float | bool, right: float | bool, *, ctx: "BarContext", left_node: Expr, right_node: Expr) -> bool:
    if ctx.data_arrays is None or ctx.bar is None:
        raise ExpressionError("Cross() requires data_arrays and bar index in scalar context")

    prev_left = ctx.get_offset(left_node, 1)
    prev_right = ctx.get_offset(right_node, 1)
    return bool(left > right and prev_left <= prev_right)


def _scalar_isnan(x: Any) -> bool:
    return isinstance(x, (float, np.floating)) and math.isnan(float(x))


def _scalar_nonan(x: Any, replacement: Any = 0.0) -> Any:
    return replacement if _scalar_isnan(x) else x


def _eval_expr_over_all_bars(expr: Expr, ctx: "RowContext") -> np.ndarray:
    if ctx.all_data is None:
        raise ExpressionError("Rolling function requires all_data in row context")
    arrays = {k: v for k, v in ctx.all_data.items() if isinstance(v, np.ndarray)}
    if not arrays:
        raise ExpressionError("Rolling function requires array-backed data in row context")

    length = None
    for value in arrays.values():
        if value.ndim == 2:
            length = value.shape[0]
            break
        if value.ndim == 1:
            length = value.shape[0]
    if length is None:
        raise ExpressionError("Rolling function could not infer series length")

    out = []
    for bar in range(int(length)):
        row_data = {
            k: (v[bar] if getattr(v, "ndim", None) == 2 else v)  # an array or a compact clock column (ClockRows)
            for k, v in ctx.all_data.items()
        }
        bar_ctx = RowContext(
            data=row_data,
            bar=bar,
            all_data=ctx.all_data,
            cross_agg_handler=ctx.cross_agg_handler,
            dtype=ctx.dtype,
            functions=ctx.functions,
            symbols=ctx.symbols,
            use_available_bars=ctx.use_available_bars,
            roc_use_available_bars=ctx.roc_use_available_bars,
            realtest_nan_if_condition=ctx.realtest_nan_if_condition,
            own_rows=ctx.own_rows,
        )
        out.append(np.asarray(eval_row(expr, bar_ctx), dtype=np.float64))
    return np.asarray(out, dtype=np.float64)


def _eval_expr_over_scalar_bars(expr: Expr, ctx: "BarContext") -> np.ndarray:
    if ctx.data_arrays is None or ctx.bar is None:
        raise ExpressionError("Rolling function requires data_arrays and bar index in scalar context")

    from photontest.engine.strategy_clock import ClockColumn

    series_types = (np.ndarray, ClockColumn)
    arrays = {k: v for k, v in ctx.data_arrays.items() if isinstance(v, series_types)}
    if not arrays:
        raise ExpressionError("Rolling function requires array-backed data in scalar context")

    length = None
    for value in arrays.values():
        if value.ndim >= 1:
            length = value.shape[0]
            break
    if length is None:
        raise ExpressionError("Rolling function could not infer series length")
    if isinstance(expr, Variable) and expr.name.lower() not in _SPECIAL_NAMES:  # a plain column is read at once
        column = ctx.data_arrays.get(expr.name)
        if isinstance(column, np.ndarray) and column.shape == (length,):
            return column.astype(np.float64)[:, None]

    vals = np.empty((int(length), 1), dtype=np.float64)
    vals[:] = np.nan
    for bar in range(int(length)):
        shifted_data: dict[str, float | bool] = {}
        for key, arr in ctx.data_arrays.items():
            if isinstance(arr, series_types) and arr.ndim >= 1 and bar < len(arr):
                value = arr[bar]
                shifted_data[key] = float(value.item()) if hasattr(value, "item") else float(value)
        shifted_ctx = BarContext(
            data=shifted_data,
            functions=ctx.functions,
            data_arrays=ctx.data_arrays,
            bar=bar,
            use_available_bars=ctx.use_available_bars,
            roc_use_available_bars=ctx.roc_use_available_bars,
            own=ctx.own,
        )
        val = eval_scalar(expr, shifted_ctx)
        vals[bar, 0] = float(val) if not isinstance(val, bool) else float(bool(val))
    return vals


_VEC_FUNCTIONS: dict[str, Callable] = {
    "exp": np.exp,
    "sign": np.sign,
    "maxn": lambda n, *args: -_vec_minn(n, *[-np.asarray(a) for a in args]),
    "inset": lambda value, *args: np.logical_or.reduce([np.equal(value, a) for a in args]),
    "rescale": rescale,
    "rt_sin": lambda x: np.sin(np.radians(x)),
    "rt_cos": lambda x: np.cos(np.radians(x)),
    "rt_tan": lambda x: np.tan(np.radians(x)),
    "rt_nthofmonth": nth_of_month,
    "rt_days": calendar_days,
    "rt_top": leading_digits,
    "rt_date_day": lambda value: np.floor(np.asarray(value)) % 100,
    "rt_date_month": lambda value: np.floor(np.asarray(value) / 100) % 100,
    "if":    _vec_if,
    "not":   vec_not,
    "min":   _vec_min,
    "max":   _vec_max,
    "rt_min": _vec_rt_min,
    "rt_max": _vec_rt_max,
    "minn":  _vec_minn,
    "clamp": _vec_clamp,
    "abs":   lambda x: np.abs(x),
    "round": lambda x, n=0: np.round(x, int(n) if not isinstance(n, np.ndarray) else int(n.flat[0])),
    "rt_round": round_to_step,
    "sqrt":  _safe_vec_sqrt,
    "log":   _safe_vec_log,
    "cdf":   _vec_cdf,
    "icdf":  _vec_icdf,
    "pow":   lambda x, y: np.power(x, y),
    "nz":    _vec_nonan,
    "nonan": _vec_nonan,
    "isnan": lambda x: np.isnan(np.asarray(x, dtype=np.float64)),
    "sqr":   lambda x: np.asarray(x, dtype=np.float64) ** 2,
    "sin":   lambda x: np.sin(np.asarray(x, dtype=np.float64)),
    "cos":   lambda x: np.cos(np.asarray(x, dtype=np.float64)),
    "tan":   lambda x: np.tan(np.asarray(x, dtype=np.float64)),
    "asin":  lambda x: np.arcsin(np.asarray(x, dtype=np.float64)),
    "acos":  lambda x: np.arccos(np.asarray(x, dtype=np.float64)),
    "atan":  lambda x: np.arctan(np.asarray(x, dtype=np.float64)),
    "rt_asin": lambda x: np.degrees(np.arcsin(np.asarray(x, dtype=np.float64))),
    "rt_acos": lambda x: np.degrees(np.arccos(np.asarray(x, dtype=np.float64))),
    "rt_atan": lambda x: np.degrees(np.arctan(np.asarray(x, dtype=np.float64))),
    "arcsin": lambda x: np.arcsin(np.asarray(x, dtype=np.float64)),
    "arccos": lambda x: np.arccos(np.asarray(x, dtype=np.float64)),
    "arctan": lambda x: np.arctan(np.asarray(x, dtype=np.float64)),
    "tanh":  lambda x: np.tanh(np.asarray(x, dtype=np.float64)),
    "logit": lambda x: _safe_vec_logit(x),
}

_SCALAR_FUNCTIONS: dict[str, Callable] = {
    "exp": lambda x: _scalar_like_numpy(np.exp, x),
    "sign": np.sign,
    "maxn": lambda n, *args: -_scalar_minn(n, *[-a for a in args]),
    "inset": lambda value, *args: value in args,
    "rescale": rescale,
    "rt_sin": lambda x: math.sin(math.radians(x)),
    "rt_cos": lambda x: math.cos(math.radians(x)),
    "rt_tan": lambda x: math.tan(math.radians(x)),
    "rt_nthofmonth": nth_of_month,
    "rt_days": calendar_days,
    "rt_top": leading_digits,
    "rt_date_day": lambda value: np.floor(value) % 100,
    "rt_date_month": lambda value: np.floor(value / 100) % 100,
    "if":    lambda c, a, b: if_value(float(c), a, b),
    "not":   logical_not,
    "min":   _scalar_min,
    "max":   _scalar_max,
    "rt_min": _scalar_rt_min,
    "rt_max": _scalar_rt_max,
    "minn":  _scalar_minn,
    "clamp": _scalar_clamp,
    "abs":   abs,
    "round": lambda x, n=0: round(x, int(n)),
    "rt_round": round_to_step,
    "sqrt":  _safe_scalar_sqrt,
    "log":   _safe_scalar_log,
    "cdf":   _scalar_cdf,
    "icdf":  _scalar_icdf,
    "pow":   lambda x, y: _scalar_like_numpy(np.power, x, y),
    "nz":    _scalar_nonan,
    "nonan": _scalar_nonan,
    "isnan": _scalar_isnan,
    "sqr":   lambda x: x * x,
    "sin":   lambda x: math.sin(float(x)),
    "cos":   lambda x: math.cos(float(x)),
    "tan":   lambda x: math.tan(float(x)),
    "asin":  lambda x: math.asin(float(x)) if -1.0 <= float(x) <= 1.0 else float("nan"),
    "acos":  lambda x: math.acos(float(x)) if -1.0 <= float(x) <= 1.0 else float("nan"),
    "atan":  lambda x: math.atan(float(x)),
    "rt_asin": lambda x: math.degrees(math.asin(float(x))) if -1.0 <= float(x) <= 1.0 else float("nan"),
    "rt_acos": lambda x: math.degrees(math.acos(float(x))) if -1.0 <= float(x) <= 1.0 else float("nan"),
    "rt_atan": lambda x: math.degrees(math.atan(float(x))),
    "arcsin": lambda x: math.asin(float(x)) if -1.0 <= float(x) <= 1.0 else float("nan"),
    "arccos": lambda x: math.acos(float(x)) if -1.0 <= float(x) <= 1.0 else float("nan"),
    "arctan": lambda x: math.atan(float(x)),
    "tanh":  lambda x: math.tanh(float(x)),
    "logit": lambda x: _safe_scalar_logit(x),
}

# Special names resolved at eval time
_SPECIAL_NAMES = {
    "nan":   float("nan"),
    "inf":   float("inf"),
    "true":  True,
    "false": False,
}

# ---------------------------------------------------------------------------
# Function-to-indicator mapping
# ---------------------------------------------------------------------------


def _reads_book_total(node: Expr) -> bool:
    return any(isinstance(n, FuncCall) and n.name.lower() in {"positionsum", "ordersum"} for n in walk(node))


def _contains_extern(node: Expr) -> bool:
    match node:
        case FuncCall(name, args):
            if str(name).lower() == "extern":
                return True
            return any(_contains_extern(arg) for arg in args)
        case BinOp(_, left, right) | Compare(_, left, right):
            return _contains_extern(left) or _contains_extern(right)
        case UnaryOp(_, operand):
            return _contains_extern(operand)
        case Offset(inner, n):
            return _contains_extern(inner) or _contains_extern(n)
        case CrossAgg(_, args):
            return any(_contains_extern(arg) for arg in args)
        case String() | Number() | Variable():
            return False
    return False


def _contains_cross_agg(node: Expr) -> bool:
    match node:
        case CrossAgg():
            return True
        case FuncCall(_, args):
            return any(_contains_cross_agg(arg) for arg in args)
        case BinOp(_, left, right) | Compare(_, left, right):
            return _contains_cross_agg(left) or _contains_cross_agg(right)
        case UnaryOp(_, operand):
            return _contains_cross_agg(operand)
        case Offset(inner, n):
            return _contains_cross_agg(inner) or _contains_cross_agg(n)
        case String() | Number() | Variable():
            return False
    return False


# ---------------------------------------------------------------------------
# Row context (vectorised evaluation)
# ---------------------------------------------------------------------------

@dataclass
class RowContext:
    """Context for vectorised row evaluation.

    ``data`` maps names to arrays of the same shape.  For per-bar evaluation
    these are 1-D (N_symbols,).  For full-matrix compilation they may be 2-D
    (D × N) — the evaluator is shape-agnostic.

    ``all_data`` provides the full time-series when offset access is needed
    (e.g. ``C[1]``).  ``bar`` indicates the current bar index within
    ``all_data``.
    """
    data: dict[str, np.ndarray]
    bar: int | None = None
    all_data: dict[str, np.ndarray] | None = None
    functions: dict[str, Callable] | None = None
    cross_agg_handler: Callable | None = None
    symbols: list[str] | None = None
    dtype: np.dtype = field(default_factory=lambda: np.dtype("float32"))
    _ci_map: dict[str, str] | None = field(default=None, repr=False)
    _assert_mask: np.ndarray | None = field(default=None, repr=False)
    full_series_cache: dict[Expr, np.ndarray] | None = field(default=None, repr=False)
    use_available_bars: bool = False
    roc_use_available_bars: bool = False
    realtest_nan_if_condition: bool = False  # If() on a NaN condition is NaN (nan_if)
    own_rows: OwnRows | None = None  # the panel's gappy symbols: offsets count their own bars

    def get(self, name: str) -> np.ndarray:
        """Resolve a variable name to an array."""
        # Check special names first
        low = name.lower()
        if low in _SPECIAL_NAMES:
            val = _SPECIAL_NAMES[low]
            shape = self._shape()
            if isinstance(val, bool):
                return np.full(shape, val, dtype=bool)
            return np.full(shape, val, dtype=self.dtype)

        if name in self.data:
            return self.data[name]

        # Case-insensitive fallback (handles BarNum/barnum, DayOfWeek/dayofweek, etc.)
        if self._ci_map is None:
            self._ci_map = {k.lower(): k for k in self.data}
        actual = self._ci_map.get(low)
        if actual is not None:
            return self.data[actual]

        raise _unknown_variable_error(name)

    def get_offset(self, var_node: Expr, n: int) -> np.ndarray:
        """Get the value of an expression ``n`` bars ago.

        For Variable nodes: fast direct lookup in ``all_data``.
        For complex nodes (FuncCall, BinOp, etc.): evaluate the inner
        expression at ``bar - n`` by building a shifted context.
        """
        if self.all_data is None or self.bar is None:
            raise ExpressionError(
                "Offset access requires all_data and bar index in RowContext"
            )
        if int(n) < 0:
            raise ExpressionError("Offset access does not support negative lookahead")
        target_bar = self.bar - int(n)
        if target_bar < 0:
            return np.full(self._shape(), np.nan, dtype=self.dtype)
        values = self._value_at(var_node, target_bar)
        own = self.own_rows
        if own is None or int(n) == 0:
            return values
        targets = own.lag_rows(self.bar, int(n))
        moved = targets != target_bar
        if not moved.any():
            return values
        # A gappy symbol reads its own earlier bar; symbols with the same target row share one evaluation.
        out = np.array(values, dtype=np.float64 if np.asarray(values).dtype == bool else None)
        if out.ndim == 0:
            out = np.full(self._shape(), out)
        for row in np.unique(targets[moved]):
            columns = own.columns[moved & (targets == row)]
            out[columns] = np.nan if row < 0 else np.asarray(self._value_at(var_node, int(row)))[columns]
        return out

    def _value_at(self, var_node: Expr, target_bar: int) -> np.ndarray:
        """The expression's row at ``target_bar``."""
        # Fast path: Variable → direct array lookup (no re-evaluation needed)
        if isinstance(var_node, Variable):
            name = var_node.name
            if name not in self.all_data:
                ci_map = {k.lower(): k for k in self.all_data}
                actual = ci_map.get(name.lower())
                if actual is not None:
                    name = actual
                else:
                    raise _unknown_variable_error(name)
            arr = self.all_data[name]
            if arr.ndim == 2:
                return arr[target_bar]
            return np.full(self._shape(), arr[target_bar], dtype=self.dtype)

        # General path: evaluate inner expression at target_bar
        shifted_data = {
            k: (v[target_bar] if v.ndim == 2 else np.full(self._shape(), v[target_bar], dtype=self.dtype))
            for k, v in self.all_data.items()
        }
        shifted_ctx = RowContext(
            data=shifted_data, bar=target_bar, all_data=self.all_data,
            cross_agg_handler=self.cross_agg_handler, dtype=self.dtype,
            functions=self.functions, symbols=self.symbols,
            use_available_bars=self.use_available_bars, roc_use_available_bars=self.roc_use_available_bars,
            realtest_nan_if_condition=self.realtest_nan_if_condition,
            _assert_mask=self._assert_mask, own_rows=self.own_rows,
        )
        return eval_row(var_node, shifted_ctx)

    def eval_extern(self, symbol_name: str, inner_expr: Expr) -> np.ndarray:
        """Evaluate an expression in another symbol's single-column context.

        The inner expression is evaluated against one symbol only and then the
        scalar result is broadcast back to the current row shape.
        """
        if self.all_data is None or self.bar is None:
            raise ExpressionError("Extern requires all_data and bar index")
        if self.symbols is None:
            raise ExpressionError("Extern requires symbols list in RowContext")
        if _contains_extern(inner_expr):
            raise ExpressionError("Nested Extern() is not supported")
        if _contains_cross_agg(inner_expr):
            raise ExpressionError("Cross-aggregation inside Extern() is not supported")

        sym_map = {str(sym).upper(): idx for idx, sym in enumerate(self.symbols)}
        col_idx = sym_map.get(str(symbol_name).upper())
        if col_idx is None:
            return np.full(self._shape(), np.nan, dtype=self.dtype)
        if _extern_no_bar(self.all_data, col_idx, self.bar):
            return np.full(self._shape(), np.nan, dtype=self.dtype)

        single_all_data: dict[str, Any] = {}
        single_data: dict[str, Any] = {}
        for key, value in self.all_data.items():
            if isinstance(value, np.ndarray) and value.ndim == 2:
                single_all_data[key] = value[:, col_idx : col_idx + 1]
                single_data[key] = value[self.bar, col_idx : col_idx + 1]
            else:
                single_all_data[key] = value
                single_data[key] = value

        single_ctx = RowContext(
            data=single_data,
            bar=self.bar,
            all_data=single_all_data,
            functions=self.functions,
            cross_agg_handler=None,
            symbols=self.symbols,
            dtype=self.dtype,
            use_available_bars=self.use_available_bars, roc_use_available_bars=self.roc_use_available_bars,
            realtest_nan_if_condition=self.realtest_nan_if_condition,
            own_rows=_single_column_own(self.own_rows, col_idx),
        )
        scalar = eval_row(inner_expr, single_ctx)
        val = scalar.flat[0] if isinstance(scalar, np.ndarray) else scalar
        if isinstance(val, (bool, np.bool_)):
            return np.full(self._shape(), bool(val), dtype=bool)
        return np.full(self._shape(), val, dtype=self.dtype)

    def call_func(self, name: str, eval_args: list[np.ndarray]) -> np.ndarray:
        """Call a built-in or user-registered function."""
        # Check user-registered functions first
        if self.functions and name in self.functions:
            return self.functions[name](*eval_args)

        if name in _VEC_FUNCTIONS:
            return _VEC_FUNCTIONS[name](*eval_args)

        raise ExpressionError(rust_core_only_message(name) or f"Unknown function '{name}'")

    def call_cross_agg(self, func: str, eval_args: list[np.ndarray]) -> np.ndarray:
        """Delegate cross-symbol aggregation to the handler."""
        if self.cross_agg_handler is None:
            raise ExpressionError(
                f"Cross-aggregation #{func}() not available — no handler registered"
            )
        return self.cross_agg_handler(func, eval_args)

    def _shape(self) -> tuple[int, ...]:
        """Infer shape from existing data."""
        for v in self.data.values():
            if isinstance(v, np.ndarray):
                return v.shape
        return (1,)


# ---------------------------------------------------------------------------
# Bar context (scalar evaluation)
# ---------------------------------------------------------------------------

@dataclass
class BarContext:
    """Context for scalar per-bar evaluation.

    Used for exit rules where ``bars_held`` and ``fill_price`` are scalars.
    Supports offset access (e.g. ``C[1]``) when ``data_arrays`` and ``bar``
    are provided.
    """
    data: dict[str, float | bool]
    functions: dict[str, Callable] | None = None
    data_arrays: dict[str, np.ndarray] | None = None
    bar: int | None = None
    metadata: dict[str, Any] | None = None
    all_data_arrays: dict[str, Any] | None = None
    symbols: list[str] | None = None
    use_available_bars: bool = False
    roc_use_available_bars: bool = False
    own: OwnColumn | None = None  # this symbol's own bars when it has a gap: offsets and windows count them

    def get(self, name: str) -> float | bool:
        low = name.lower()
        if low in _SPECIAL_NAMES:
            return _SPECIAL_NAMES[low]
        if name in self.data:
            return self.data[name]
        # Case-insensitive fallback
        ci_map = {k.lower(): k for k in self.data}
        actual = ci_map.get(low)
        if actual is not None:
            return self.data[actual]
        raise _unknown_variable_error(name)

    def get_offset(self, var_node: Expr, n: int) -> float:
        """Get the value of an expression ``n`` bars ago (scalar)."""
        if self.data_arrays is None or self.bar is None:
            raise ExpressionError(
                "Offset access requires data_arrays and bar index in BarContext"
            )
        if int(n) < 0:
            raise ExpressionError("Offset access does not support negative lookahead")
        stat_offset = (self.metadata or {}).get("stat_offset_callback")
        from photontest.engine.strategy_numbers import LAGGED_STATISTICS
        if stat_offset is not None and isinstance(var_node, Variable) and int(n) > 0 and \
                var_node.name.lower() in LAGGED_STATISTICS:
            return stat_offset(var_node.name, int(n), self)  # an equity statistic periods back (PhotonTest)
        target_bar = self.bar - int(n)
        if self.own is not None and int(n) > 0 and not _reads_book_total(var_node):
            # a book total reads the book at a grid row (book_offset), the symbol's history its own bars
            target_bar = self.own.lag_row(self.bar, int(n))
        if target_bar < 0:
            return float("nan")
        # Fast path: Variable → direct array lookup
        if isinstance(var_node, Variable):
            name = var_node.name
            if name not in self.data_arrays:
                ci_map = {k.lower(): k for k in self.data_arrays}
                actual = ci_map.get(name.lower())
                if actual is not None:
                    name = actual
                else:
                    raise _unknown_variable_error(name)
            arr = self.data_arrays[name]
            if target_bar < len(arr):
                val = arr[target_bar]
                return float(val.item()) if hasattr(val, "item") else float(val)
            return float("nan")
        # General path: evaluate inner expression at target_bar
        book_offset = (self.metadata or {}).get("book_offset_callback")
        shifted_data: dict[str, float | bool] = {}
        for k, arr in self.data_arrays.items():
            if target_bar < len(arr):
                val = arr[target_bar]
                shifted_data[k] = float(val.item()) if hasattr(val, "item") else float(val)
            else:
                shifted_data[k] = float("nan")
        shifted_ctx = BarContext(
            data=shifted_data, functions=self.functions,
            data_arrays=self.data_arrays, bar=target_bar, metadata=self.metadata,
            use_available_bars=self.use_available_bars, roc_use_available_bars=self.roc_use_available_bars, own=self.own,
        )
        if int(n) > 0 and _reads_book_total(var_node):
            # a book total k bars back reads the book at that close (PhotonTest extension)
            if book_offset is None:
                raise ExpressionError("a book total read bars back is not available in this formula")
            return book_offset(var_node, int(n), shifted_ctx)
        return eval_scalar(var_node, shifted_ctx)

    def call_func(self, name: str, eval_args: list) -> float | bool:
        if self.functions and name in self.functions:
            return self.functions[name](*eval_args)
        if name in _SCALAR_FUNCTIONS:
            return _SCALAR_FUNCTIONS[name](*eval_args)
        raise ExpressionError(rust_core_only_message(name) or f"Unknown function '{name}'")

    def eval_extern(self, symbol_name: str, inner_expr: Expr) -> float | bool:
        """Evaluate against the referenced symbol's market-data snapshot.

        Position/runtime values in ``self.data`` belong to the outer symbol and
        must not leak into the referenced-symbol context.
        """
        if str(symbol_name).startswith("@"):
            callback = (self.metadata or {}).get("scope_extern_callback")
            if callback is None:
                raise ExpressionError("Runtime scope Extern is unavailable in this context")
            if _contains_extern(inner_expr):
                raise ExpressionError("Nested Extern() is not supported")
            return callback(str(symbol_name), inner_expr, self)
        if self.all_data_arrays is None or self.bar is None:
            raise ExpressionError("Extern requires full-universe arrays and bar index")
        if self.symbols is None:
            raise ExpressionError("Extern requires symbols list in BarContext")
        if _contains_extern(inner_expr):
            raise ExpressionError("Nested Extern() is not supported")
        if _contains_cross_agg(inner_expr):
            raise ExpressionError("Cross-aggregation inside Extern() is not supported")

        sym_map = {str(sym).upper(): idx for idx, sym in enumerate(self.symbols)}
        col_idx = sym_map.get(str(symbol_name).upper())
        if col_idx is None:
            return float("nan")
        if _extern_no_bar(self.all_data_arrays, col_idx, self.bar):
            return float("nan")

        single_arrays: dict[str, Any] = {}
        single_data: dict[str, float | bool] = {}
        for key, value in self.all_data_arrays.items():
            if isinstance(value, np.ndarray) and value.ndim == 2:
                sliced = value[:, col_idx]
                single_arrays[key] = sliced
                if self.bar < len(sliced):
                    scalar = sliced[self.bar]
                    single_data[key] = float(scalar.item()) if hasattr(scalar, "item") else float(scalar)
                else:
                    single_data[key] = float("nan")
            else:
                single_arrays[key] = value

        single_ctx = BarContext(
            data=single_data,
            functions=self.functions,
            data_arrays=single_arrays,
            bar=self.bar,
            metadata=self.metadata,
            all_data_arrays=self.all_data_arrays,
            symbols=self.symbols,
            use_available_bars=self.use_available_bars, roc_use_available_bars=self.roc_use_available_bars,
            own=_extern_own(self.all_data_arrays, col_idx),
        )
        return eval_scalar(inner_expr, single_ctx)


# ---------------------------------------------------------------------------
# Vectorised row evaluation
# ---------------------------------------------------------------------------

def nan_if_condition(node: Expr, evaluate: Callable[[Expr], Any]) -> Any:
    """An If() condition under the RealTest NaN rule: comparisons follow compare_values,
    and ``&``, ``|`` and ``~`` carry NaN like RealTest left to right (``NaN & False``
    stays NaN, ``True | NaN`` is true). ``evaluate`` evaluates the leaves, so the
    full-matrix and per-bar evaluators share this rule."""
    match node:
        case BinOp("&", left, right):
            return vec_and(nan_if_condition(left, evaluate), nan_if_condition(right, evaluate))
        case BinOp("|", left, right):
            return vec_or(nan_if_condition(left, evaluate), nan_if_condition(right, evaluate))
        case UnaryOp("~", operand):
            return vec_not(nan_if_condition(operand, evaluate))
    return evaluate(node)


def nan_if(condition: Any, then_values: Any, else_values: Any, dtype: Any) -> np.ndarray:
    """if_value over arrays: NaN where the condition is NaN, else nonzero picks the first branch."""
    cond = np.asarray(condition)
    if cond.dtype == bool:
        return np.where(cond, then_values, else_values)
    cond_f = cond.astype(np.float64, copy=False)
    nan_mask = np.isnan(cond_f)
    selected = np.where((cond_f != 0.0) & ~nan_mask, then_values, else_values)
    if np.any(nan_mask):
        selected = np.asarray(selected, dtype=dtype).copy()
        selected[nan_mask] = np.nan
    return selected


def eval_row(node: Expr, ctx: RowContext) -> np.ndarray:
    """Evaluate AST node in vectorised context.

    Returns an ndarray with the same shape as values in ``ctx.data``.
    """
    match node:
        case Number(v):
            return np.full(ctx._shape(), v, dtype=ctx.dtype)

        case String(v):
            return np.full(ctx._shape(), v, dtype=object)

        case Variable(name):
            return ctx.get(name)

        case Offset(inner, n_expr):
            # Each symbol reads its own count, truncated like int() on the scalar path and in the
            # compiled kernel; a missing count (C[Lookback] on a gap) reads NaN.
            steps = np.trunc(np.asarray(eval_row(n_expr, ctx), dtype=np.float64))
            known = np.isfinite(steps)
            if steps.size and known.all() and (steps == steps.flat[0]).all():
                return ctx.get_offset(inner, int(steps.flat[0]))
            shape = ctx._shape()
            steps, known = np.broadcast_to(steps, shape), np.broadcast_to(known, shape)
            out = np.full(shape, np.nan, dtype=ctx.dtype)
            for n_val in np.unique(steps[known]):
                mask = known & (steps == n_val)
                out[mask] = np.broadcast_to(ctx.get_offset(inner, int(n_val)), shape)[mask]
            return out

        case BinOp(op, left, right):
            l = eval_row(left, ctx)
            fn = _VEC_BINOPS.get(op)
            if fn is None:
                raise ExpressionError(f"Unknown binary operator '{op}'")
            if op in {"&", "|"}:
                selected = ~np.isnan(l) & ((l != 0.0) if op == "&" else (l == 0.0))
                if ctx._assert_mask is not None:
                    selected &= ctx._assert_mask
                r = eval_row(right, replace(ctx, _assert_mask=selected)) if np.any(selected) else np.zeros_like(l)
            else:
                r = eval_row(right, ctx)
            return fn(l, r)

        case Compare(op, left, right):
            l = eval_row(left, ctx)
            r = eval_row(right, ctx)
            fn = _VEC_COMPOPS.get(op)
            if fn is None:
                raise ExpressionError(f"Unknown comparison operator '{op}'")
            return fn(l, r)

        case UnaryOp("~", operand):
            return vec_not(eval_row(operand, ctx))

        case UnaryOp("-", operand):
            return vec_negate(eval_row(operand, ctx))

        case UnaryOp("+", operand):
            return eval_row(operand, ctx)

        case FuncCall(name, args):
            low = str(name).lower()
            if low == "if" and ctx.realtest_nan_if_condition:
                if len(args) < 3:
                    raise ExpressionError(f"if() requires 3 arguments, got {len(args)}")
                return nan_if(
                    nan_if_condition(args[0], lambda arg: eval_row(arg, ctx)),
                    eval_row(args[1], ctx), eval_row(args[2], ctx), ctx.dtype,
                )
            if low == "rt_assert_if":
                condition = np.asarray(eval_row(args[0], ctx)).astype(bool)
                active = ctx._assert_mask
                selected = condition if active is None else condition & active
                rejected = ~condition if active is None else ~condition & active
                yes = eval_row(args[1], replace(ctx, _assert_mask=selected)) if np.any(selected) else np.zeros(ctx._shape())
                no = eval_row(args[2], replace(ctx, _assert_mask=rejected)) if np.any(rejected) else np.zeros(ctx._shape())
                return np.where(condition, yes, no)
            if low == "rt_assert":
                value = np.asarray(eval_row(args[0], ctx))
                if value.dtype.kind not in "biuf":
                    raise AssertFailure("RealTest Assert requires a numeric condition; dynamic string conditions are unsupported")
                failed = (value == 0) | np.isnan(value)
                if ctx._assert_mask is not None:
                    failed &= ctx._assert_mask
                if np.any(failed):
                    index = tuple(np.argwhere(failed)[0])
                    raise _assert_failure(node, ctx, index)
                return value
            # RealTest parity alias: BarsSince(...) behaves identically to SinceTrue(...)
            if low == "barssince":
                low = "sincetrue"
            if low == "this":
                if len(args) != 1:
                    raise ExpressionError("This() requires exactly 1 argument")
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("this_ctx") is None:
                    raise ExpressionError("This() is only available inside PositionSum()/SetupSum() item evaluation")
                return eval_scalar(args[0], metadata["this_ctx"])
            if low == "positionsum":
                if len(args) not in {1, 2}:
                    raise ExpressionError("PositionSum() requires 1 expression argument plus an optional symbol filter")
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("positionsum_callback") is None:
                    raise ExpressionError("PositionSum() is not available in this scalar context")
                symbol_filter = args[1] if len(args) == 2 else None
                return float(metadata["positionsum_callback"](args[0], ctx, symbol_filter))
            if low == "ordersum":
                if len(args) not in {0, 1, 2}:
                    raise ExpressionError("OrderSum() requires an optional expression argument plus an optional symbol filter")
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("ordersum_callback") is None:
                    raise ExpressionError("OrderSum() is not available in this scalar context")
                expr = args[0] if args else Number(1.0)
                symbol_filter = args[1] if len(args) == 2 else None
                return float(metadata["ordersum_callback"](expr, ctx, symbol_filter))
            if low == "setupsum":
                if len(args) not in {1, 2}:
                    raise ExpressionError("SetupSum() requires 1 expression argument plus an optional symbol filter")
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("setupsum_callback") is None:
                    raise ExpressionError("SetupSum() is not available in this scalar context")
                symbol_filter = args[1] if len(args) == 2 else None
                return float(metadata["setupsum_callback"](args[0], ctx, symbol_filter))
            if low in {"tradestatavg", "tradestatmin", "tradestatmax", "tradestatsum", "tradestatstddev"}:
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("tradestat_callback") is None:
                    raise ExpressionError(f"{name}() is not available in this scalar context")
                return float(metadata["tradestat_callback"](low, args, ctx))
            if low == "nthofmonth":
                if len(args) != 1:
                    raise ExpressionError("NthOfMonth() requires exactly 1 argument")
                target = _coerce_row_constant_positive_int(eval_row(args[0], ctx), func_name=str(name), arg_name="n")
                current = np.asarray(ctx.get("TradingDayOfMonth"), dtype=np.float64)
                return current == float(target)
            if low == "extern":
                if len(args) != 2:
                    raise ExpressionError("Extern() requires exactly 2 arguments")
                symbol_node, inner_expr = args
                if not isinstance(symbol_node, Variable):
                    raise ExpressionError("Extern first arg must be a symbol name")
                return ctx.eval_extern(symbol_node.name, inner_expr)
            if low == "cross":
                if len(args) != 2:
                    raise ExpressionError("Cross() requires exactly 2 arguments")
                left = eval_row(args[0], ctx)
                right = eval_row(args[1], ctx)
                return _row_cross_values(left, right, ctx=ctx, left_node=args[0], right_node=args[1])
            from photontest.engine.indicator_registry import apply_post_process, ast_to_indicator_name, postprocess_signature

            # Prefer a precomputed indicator matrix when the call maps cleanly to one.
            available = set(ctx.data.keys())
            indicator = ast_to_indicator_name(low, list(args))
            if indicator in available:
                return ctx.get(indicator)

            sig = postprocess_signature(low, args)
            if sig is not None:
                if low in REALTEST_SERIES_FUNCTIONS | {"percentrank"} and ctx.bar is None:
                    inner_expr, params = sig
                    resolved_params = tuple(eval_row(p, ctx) if isinstance(p, Expr) else p for p in params)
                    try:
                        return apply_post_process(low, eval_row(inner_expr, ctx), *resolved_params, dtype=ctx.dtype, use_available_bars=ctx.use_available_bars)
                    except ValueError as exc:
                        raise ExpressionError(str(exc)) from exc
                if ctx.bar is None or ctx.all_data is None:
                    sig = None
                else:
                    # A row-bound cross-aggregate callback can change the
                    # full-series result with the outer row.
                    series_cache = (
                        ctx.full_series_cache
                        if ctx.functions is None
                        and not any(isinstance(item, CrossAgg) for item in walk(node))
                        else None
                    )
                    result = (
                        series_cache.get(node)
                        if series_cache is not None else None
                    )
                    if result is None:
                        inner_expr, params = sig
                        inner_matrix = _eval_expr_over_all_bars(inner_expr, ctx)
                        resolved_params = tuple(
                            _eval_expr_over_all_bars(param, ctx) if isinstance(param, Expr) else param
                            for param in params
                        )
                        try:
                            result = apply_post_process(low, inner_matrix, *resolved_params, dtype=ctx.dtype, use_available_bars=ctx.use_available_bars if low in {"rt_ma", "rt_sum"} else True,
                                                        roc_use_available_bars=ctx.roc_use_available_bars, own=ctx.own_rows)
                        except ValueError as exc:
                            raise ExpressionError(str(exc)) from exc
                        if series_cache is not None:
                            series_cache[node] = result
                    return np.asarray(result[ctx.bar], dtype=ctx.dtype)
            if low in {"counttrue", "trueinrow"}:
                # Bug 22: both are implemented in `eval_scalar` and were missing here, so every
                # row-context use raised "Unknown function" -- including a shipped strategy
                # template, which could never run. The library declines to vectorize them and
                # falls back to `eval_row`, so this is where they have to land.
                #
                # Handled before argument evaluation, like `highestbars` above: the operand is a
                # window over history, and eager evaluation would collapse it to the current row.
                if ctx.all_data is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires all_data and bar index in row context")
                if len(args) != 2:
                    raise ExpressionError(
                        f"{name}() in row context requires {name}(condition_or_series, integer_period_expr)"
                    )

                period = _coerce_row_constant_positive_int(
                    eval_row(args[1], ctx), func_name=str(name)
                )
                end = int(ctx.bar) + 1
                if isinstance(args[0], Variable):
                    matrix = np.asarray(
                        _lookup_data_array(args[0].name, ctx.all_data), dtype=np.float64
                    )
                    start = max(0, end - period)
                    window = _own_row_window(matrix, start, end, ctx.own_rows)
                else:
                    # Bug 33: the documented condition form, e.g. CountTrue(C < C[1], 5).
                    # Evaluate the condition through the same offset machinery the language
                    # uses for expr[n], so NaN handling, offsets, and nested functions cannot
                    # diverge from single-bar evaluation or from the fast-compile rewrite
                    # (`down_days_n`), which a differential test pins.
                    window = np.asarray(
                        [
                            ctx.get_offset(args[0], offset)
                            for offset in range(min(period, end) - 1, -1, -1)
                        ],
                        dtype=np.float64,
                    )
                cond = np.where(np.isfinite(window), window != 0.0, False)
                no_bar = (ctx.own_rows.columns[ctx.own_rows.pos[int(ctx.bar)] < 0]
                          if ctx.own_rows is not None else np.zeros(0, dtype=np.int64))

                if low == "counttrue":
                    if window.shape[0] < period:
                        return np.full(ctx._shape(), float("nan"), dtype=ctx.dtype)
                    counted = np.asarray(cond.sum(axis=0), dtype=ctx.dtype)
                    counted[no_bar] = np.nan
                    return counted

                # trueinrow: length of the run ending at the current bar, per symbol.
                run = np.zeros(cond.shape[1], dtype=np.float64)
                active = np.ones(cond.shape[1], dtype=bool)
                for offset in range(cond.shape[0] - 1, -1, -1):
                    active &= cond[offset]
                    if not active.any():
                        break
                    run += active
                run[no_bar] = np.nan
                return np.asarray(run, dtype=ctx.dtype)
            if low in {"highestbars", "lowestbars"}:
                if ctx.all_data is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires all_data and bar index in row context")

                default_series = "H" if low == "highestbars" else "L"
                if len(args) == 1:
                    series_name = default_series
                    period_node = args[0]
                elif len(args) == 2 and isinstance(args[0], Variable):
                    series_name = args[0].name
                    period_node = args[1]
                else:
                    raise ExpressionError(
                        f"{name}() in row context requires {name}(series, integer_period_expr) or {name}(integer_period_expr)"
                    )

                period = _coerce_row_constant_positive_int(eval_row(period_node, ctx), func_name=str(name))
                kind = "highest" if low == "highestbars" else "lowest"
                return _row_extreme_bars(
                    data_arrays=ctx.all_data,
                    row_shape=ctx._shape(),
                    bar=ctx.bar,
                    func_name=str(name),
                    series_name=series_name,
                    period=period,
                    kind=kind,
                    own=ctx.own_rows,
                )
            if low != str(name).lower() and low not in (ctx.functions or {}) and low not in _VEC_FUNCTIONS:
                # Name the function the author wrote, not its internal alias.
                raise ExpressionError(rust_core_only_message(name) or f"Unknown function '{str(name).lower()}'")
            # Evaluate arguments and call function
            eval_args = [eval_row(a, ctx) for a in args]
            return ctx.call_func(low, eval_args)

        case CrossAgg(func, args):
            eval_args = [eval_row(a, ctx) for a in args]
            return ctx.call_cross_agg(func, eval_args)

        case _:
            raise ExpressionError(f"Unexpected AST node: {node!r}")


# ---------------------------------------------------------------------------
# Scalar per-bar evaluation
# ---------------------------------------------------------------------------

FLOAT32_ROUND_FUNC = "__pt_float32"

# W18 script memory (docs/specs/RUST_CORE_SEMANTICS.md 5.1): call forms only the Rust core runs. The Python engine
# keeps the windowed BarsSince(cond, n), WhenTrue and SumSince in formulas that read the position (eval_scalar).
_RUST_CORE_ONLY = {"valuewhen": "ValueWhen", "atentry": "AtEntry", "highestsince": "HighestSince",
                   "lowestsince": "LowestSince", "barssince": "BarsSince", "sincetrue": "BarsSince",
                   "whentrue": "WhenTrue", "sumsince": "SumSince", "barssince(cond)": "BarsSince(cond)",
                   "barssinceentry": "BarsSinceEntry", "bars_since_entry": "BarsSinceEntry",
                   "barssinceexit": "BarsSinceExit", "bars_since_exit": "BarsSinceExit"}


# W18 per strategy-symbol fill memory (identifiers, Rust core only)
_FILL_MEMORY_NAMES = frozenset({"barssinceentry", "bars_since_entry", "barssinceexit", "bars_since_exit"})


def rust_core_only_message(name: object) -> str | None:
    """The Python engine's one reason for a Rust-only call, or None."""
    label = _RUST_CORE_ONLY.get(str(name).lower())
    if label is None:
        return None
    if label == "BarsSince(cond)":
        return "BarsSince needs the Rust core for BarsSince(cond) (core='rust_only')"
    if label in {"BarsSince", "WhenTrue", "SumSince"}:
        return (f"{label} needs the Rust core here (core='rust_only'); the Python engine runs {label}(cond, ..., n) "
                "only in a formula that reads the position")
    return f"{label} needs the Rust core (core='rust_only')"

# The functions eval_scalar handles itself (keep in step with its FuncCall branches);
# any other call must be in _SCALAR_FUNCTIONS (BarContext.call_func), else it raises.
_SCALAR_INLINE_FUNCTIONS = frozenset({
    FLOAT32_ROUND_FUNC, "barssince", "this", "positionsum", "ordersum", "setupsum",
    "tradestatavg", "tradestatmin", "tradestatmax", "tradestatsum", "tradestatstddev",
    "nthofmonth", "cross", "highest", "lowest", "hhv", "llv", "highestbars", "lowestbars",
    "sincehigh", "sincelow", "sincetrue", "top", "whentrue", "sumsince", "untiltrue",
    "peak", "peakbars", "trough", "troughbars", "counttrue", "trueinrow", "avg", "sma", "ma",
    "stddev", "ref", "extern", "rt_assert", "rt_assert_if",
}) | REALTEST_SERIES_FUNCTIONS


def scalar_unsupported_functions(node: Expr) -> list[str]:
    """The function names in ``node`` that eval_scalar (the runtime-formula evaluator)
    cannot call: ``select``, ``inlist``, or an indicator whose period is not a literal
    (a literal-period indicator is lowered to a precomputed matrix before this point)."""
    names: list[str] = []
    for item in walk(node):
        if isinstance(item, FuncCall):
            name = str(item.name)
            if name.lower() in {"barssince", "sincetrue"} and len(item.args) == 1:
                # W18 BarsSince(cond): Rust core only (eval_scalar raises only when a bar reaches it)
                if "barssince(cond)" not in names:
                    names.append("barssince(cond)")
                continue
            if (name not in _SCALAR_FUNCTIONS and name.lower() not in _SCALAR_INLINE_FUNCTIONS
                    and name not in names):
                names.append(name)
    return names


def eval_scalar(node: Expr, ctx: BarContext) -> float | bool:
    """Evaluate AST node in scalar per-bar context.

    Returns a Python float or bool.
    """
    match node:
        case FuncCall(name, (arg,)) if str(name).lower() == FLOAT32_ROUND_FUNC:
            # Internal float32 rounding of float32 bar-data arithmetic. Its only
            # inserter (ast_eval_bridge) was deleted 2026-11-16; nothing inserts it now.
            return float(np.float32(eval_scalar(arg, ctx)))
        case Number(v):
            return v

        case String(v):
            return v

        case Variable(name):
            return ctx.get(name)

        case BinOp(op, left, right):
            l = eval_scalar(left, ctx)
            fn = _SCALAR_BINOPS.get(op)
            if fn is None:
                raise ExpressionError(f"Unknown binary operator '{op}'")
            if op in {"&", "|"} and (np.isnan(l) or (l == 0.0 if op == "&" else l != 0.0)):
                return fn(l, 0.0)
            return fn(l, eval_scalar(right, ctx))

        case Compare(op, left, right):
            l = eval_scalar(left, ctx)
            r = eval_scalar(right, ctx)
            fn = _SCALAR_COMPOPS.get(op)
            if fn is None:
                raise ExpressionError(f"Unknown comparison operator '{op}'")
            return fn(l, r)

        case UnaryOp("~", operand):
            return logical_not(eval_scalar(operand, ctx))

        case UnaryOp("-", operand):
            return -eval_scalar(operand, ctx)

        case UnaryOp("+", operand):
            return eval_scalar(operand, ctx)

        case FuncCall(name, args):
            low = str(name).lower()
            if low == "rt_assert_if":
                chosen = args[1] if bool(eval_scalar(args[0], ctx)) else args[2]
                return eval_scalar(chosen, ctx)
            if low == "rt_assert":
                value = eval_scalar(args[0], ctx)
                if not isinstance(value, (bool, int, float, np.number)):
                    raise AssertFailure("RealTest Assert requires a numeric condition; dynamic string conditions are unsupported")
                if not bool(value) or math.isnan(float(value)):
                    raise _assert_failure(node, ctx)
                return value
            # RealTest parity alias: BarsSince(...) behaves identically to SinceTrue(...)
            if low == "barssince":
                low = "sincetrue"
            if low == "this":
                if len(args) != 1:
                    raise ExpressionError("This() requires exactly 1 argument")
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("this_ctx") is None:
                    raise ExpressionError("This() is only available inside PositionSum()/SetupSum() item evaluation")
                return eval_scalar(args[0], metadata["this_ctx"])
            if low == "positionsum":
                if len(args) not in {1, 2}:
                    raise ExpressionError("PositionSum() requires 1 expression argument plus an optional symbol filter")
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("positionsum_callback") is None:
                    raise ExpressionError("PositionSum() is not available in this scalar context")
                symbol_filter = args[1] if len(args) == 2 else None
                return float(metadata["positionsum_callback"](args[0], ctx, symbol_filter))
            if low == "ordersum":
                if len(args) not in {0, 1, 2}:
                    raise ExpressionError("OrderSum() requires an optional expression argument plus an optional symbol filter")
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("ordersum_callback") is None:
                    raise ExpressionError("OrderSum() is not available in this scalar context")
                expr = args[0] if args else Number(1.0)
                symbol_filter = args[1] if len(args) == 2 else None
                return float(metadata["ordersum_callback"](expr, ctx, symbol_filter))
            if low == "setupsum":
                if len(args) not in {1, 2}:
                    raise ExpressionError("SetupSum() requires 1 expression argument plus an optional symbol filter")
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("setupsum_callback") is None:
                    raise ExpressionError("SetupSum() is not available in this scalar context")
                symbol_filter = args[1] if len(args) == 2 else None
                return float(metadata["setupsum_callback"](args[0], ctx, symbol_filter))
            if low in {"tradestatavg", "tradestatmin", "tradestatmax", "tradestatsum", "tradestatstddev"}:
                metadata = getattr(ctx, "metadata", None)
                if metadata is None or metadata.get("tradestat_callback") is None:
                    raise ExpressionError(f"{name}() is not available in this scalar context")
                return float(metadata["tradestat_callback"](low, args, ctx))
            if low == "stddev" and len(args) == 2 and isinstance(args[0], Variable) \
                    and args[0].name.lower() == "rtnetpct":
                # StdDev(S.NetPct, n): the volatility of the scope's equity (strategy_numbers.netpct_stddev_bars)
                stddev_callback = (ctx.metadata or {}).get("stat_stddev_callback")
                if stddev_callback is None:
                    raise ExpressionError("StdDev(S.NetPct, n) needs the run's equity statistics")
                return float(stddev_callback(int(eval_scalar(args[1], ctx)), ctx))
            if low == "nthofmonth":
                if len(args) != 1:
                    raise ExpressionError("NthOfMonth() requires exactly 1 argument")
                target = _coerce_positive_int_scalar(eval_scalar(args[0], ctx), func_name=str(name), arg_name="n")
                current = ctx.get("TradingDayOfMonth")
                return bool(float(current) == float(target))
            if low == "cross":
                if len(args) != 2:
                    raise ExpressionError("Cross() requires exactly 2 arguments")
                left = eval_scalar(args[0], ctx)
                right = eval_scalar(args[1], ctx)
                return _scalar_cross_value(left, right, ctx=ctx, left_node=args[0], right_node=args[1])
            from photontest.engine.indicator_registry import apply_post_process, postprocess_signature

            sig = postprocess_signature(low, args)
            if sig is not None:
                inner_expr, params = sig
                inner_matrix = _eval_expr_over_scalar_bars(inner_expr, ctx)
                resolved_params = tuple(
                    _eval_expr_over_scalar_bars(param, ctx) if isinstance(param, Expr) else param
                    for param in params
                )
                try:
                    result = apply_post_process(low, inner_matrix, *resolved_params, dtype=np.float64, use_available_bars=ctx.use_available_bars if low in {"rt_ma", "rt_sum"} else True,
                                                roc_use_available_bars=ctx.roc_use_available_bars, own=None if ctx.own is None else ctx.own.as_rows())
                except ValueError as exc:
                    raise ExpressionError(str(exc)) from exc
                val = result[int(ctx.bar), 0]
                return float(val) if np.isfinite(val) else float("nan")
            if low in {"highest", "lowest", "hhv", "llv"}:
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")

                default_series = "H" if low in {"highest", "hhv"} else "L"
                if len(args) == 1:
                    series_name = default_series
                    period_node = args[0]
                elif len(args) == 2 and isinstance(args[0], Variable):
                    series_name = args[0].name
                    period_node = args[1]
                else:
                    raise ExpressionError(
                        f"{name}() in scalar context requires {name}(series, integer_period_expr)"
                    )

                period = _coerce_positive_int_scalar(eval_scalar(period_node, ctx), func_name=str(name))

                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                if _runtime_window_is_short(series, period_node, ctx, period):
                    return float("nan")
                window = _own_window(ctx, series, period)
                if _own_window_is_empty(ctx, window):
                    return float("nan")
                finite = window[np.isfinite(window)]
                if finite.size == 0:
                    return float("nan")
                if low in {"highest", "hhv"}:
                    return float(np.max(finite))
                return float(np.min(finite))

            if low in {"highestbars", "lowestbars"}:
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")

                default_series = "H" if low == "highestbars" else "L"
                if len(args) == 1:
                    series_name = default_series
                    period_node = args[0]
                elif len(args) == 2 and isinstance(args[0], Variable):
                    series_name = args[0].name
                    period_node = args[1]
                else:
                    raise ExpressionError(
                        f"{name}() in scalar context requires {name}(series, integer_period_expr) or {name}(integer_period_expr)"
                    )

                period = _coerce_positive_int_scalar(eval_scalar(period_node, ctx), func_name=str(name))
                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                if _runtime_window_is_short(series, period_node, ctx, period):
                    return float("nan")
                kind = "highest" if low == "highestbars" else "lowest"
                if ctx.own is not None:
                    window = _own_window(ctx, series, period)
                    if window.size == 0 or _own_window_is_empty(ctx, window):
                        return float("nan")
                    return float(_bars_since_extreme_1d(window, kind=kind))
                value = _row_extreme_bars(
                    data_arrays=ctx.data_arrays,
                    row_shape=(1,),
                    bar=ctx.bar,
                    func_name=str(name),
                    series_name=series_name,
                    period=period,
                    kind=kind,
                )
                return float(value.flat[0])

            if low in {"sincehigh", "sincelow"}:
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")

                default_series = "H" if low == "sincehigh" else "L"
                if len(args) == 1:
                    series_name = default_series
                    period_node = args[0]
                elif len(args) == 2 and isinstance(args[0], Variable):
                    series_name = args[0].name
                    period_node = args[1]
                else:
                    raise ExpressionError(
                        f"{name}() in scalar context requires {name}(series, integer_period_expr)"
                    )

                period = _coerce_positive_int_scalar(eval_scalar(period_node, ctx), func_name=str(name))

                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                if _runtime_window_is_short(series, period_node, ctx, period):
                    return float("nan")
                window = _own_window(ctx, series, period)
                if _own_window_is_empty(ctx, window):
                    return float("nan")
                finite_mask = np.isfinite(window)
                if not np.any(finite_mask):
                    return float("nan")
                finite = window[finite_mask]
                target = float(np.max(finite)) if low == "sincehigh" else float(np.min(finite))
                for idx in range(len(window) - 1, -1, -1):
                    value = window[idx]
                    if np.isfinite(value) and float(value) == target:
                        return float(len(window) - 1 - idx)
                return float("nan")

            if low == "sincetrue":
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")
                if len(args) == 1:
                    raise ExpressionError("BarsSince needs the Rust core for BarsSince(cond) (core='rust_only')")
                if len(args) != 2 or not isinstance(args[0], Variable):
                    raise ExpressionError(
                        f"{name}() in scalar context requires {name}(series, integer_period_expr)"
                    )

                series_name = args[0].name
                period = _coerce_positive_int_scalar(eval_scalar(args[1], ctx), func_name=str(name))

                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                window = _own_window(ctx, series, period)
                if window.size == 0:  # a gappy symbol's row without a bar
                    return float("nan")
                cond = np.where(np.isfinite(window), window != 0.0, False)
                if bool(cond[-1]):
                    return 0.0
                for idx in range(len(cond) - 2, -1, -1):
                    if bool(cond[idx]):
                        return float(len(cond) - 1 - idx)
                return -1.0

            if low == "top":
                # Top(series, n, period) -> n-th largest value in the trailing window.
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")
                if len(args) != 3 or not isinstance(args[0], Variable):
                    raise ExpressionError(
                        f"{name}() requires {name}(series, rank_expr, period_expr)"
                    )
                series_name = args[0].name
                rank = _coerce_positive_int_scalar(eval_scalar(args[1], ctx), func_name=str(name), arg_name="rank")
                period = _coerce_positive_int_scalar(eval_scalar(args[2], ctx), func_name=str(name))
                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                window = _own_window(ctx, series, period)
                if _own_window_is_empty(ctx, window):
                    return float("nan")
                finite = window[np.isfinite(window)]
                if finite.size == 0 or rank < 1 or rank > finite.size:
                    return float("nan")
                sorted_desc = np.sort(finite)[::-1]
                return float(sorted_desc[rank - 1])

            if low == "whentrue":
                # WhenTrue(cond_series, value_series, period) -> value_series value
                # at the bar where cond was last non-zero within the trailing window.
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")
                if len(args) != 3 or not isinstance(args[0], Variable) or not isinstance(args[1], Variable):
                    raise ExpressionError(
                        f"{name}() requires {name}(cond_series, value_series, period_expr)"
                    )
                cond_series = np.asarray(_lookup_data_array(args[0].name, ctx.data_arrays), dtype=np.float64)
                value_series = np.asarray(_lookup_data_array(args[1].name, ctx.data_arrays), dtype=np.float64)
                period = _coerce_positive_int_scalar(eval_scalar(args[2], ctx), func_name=str(name))
                cond_window = _own_window(ctx, cond_series, period)
                val_window = _own_window(ctx, value_series, period)
                cond_mask = np.where(np.isfinite(cond_window), cond_window != 0.0, False)
                for idx in range(len(cond_mask) - 1, -1, -1):
                    if bool(cond_mask[idx]) and np.isfinite(val_window[idx]):
                        return float(val_window[idx])
                return float("nan")

            if low == "sumsince":
                # SumSince(cond_series, value_series, period) -> cumulative sum of value
                # over the bars since cond_series was last non-zero (inclusive).
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")
                if len(args) != 3 or not isinstance(args[0], Variable) or not isinstance(args[1], Variable):
                    raise ExpressionError(
                        f"{name}() requires {name}(cond_series, value_series, period_expr)"
                    )
                cond_series = np.asarray(_lookup_data_array(args[0].name, ctx.data_arrays), dtype=np.float64)
                value_series = np.asarray(_lookup_data_array(args[1].name, ctx.data_arrays), dtype=np.float64)
                period = _coerce_positive_int_scalar(eval_scalar(args[2], ctx), func_name=str(name))
                cond_window = _own_window(ctx, cond_series, period)
                val_window = _own_window(ctx, value_series, period)
                cond_mask = np.where(np.isfinite(cond_window), cond_window != 0.0, False)
                last_true = -1
                for idx in range(len(cond_mask) - 1, -1, -1):
                    if bool(cond_mask[idx]):
                        last_true = idx
                        break
                if last_true < 0:
                    return float("nan")
                slice_ = val_window[last_true:]
                finite = slice_[np.isfinite(slice_)]
                if finite.size == 0:
                    return float("nan")
                return float(np.sum(finite))

            if low == "untiltrue":
                # UntilTrue(cond_series, period) -> forward-looking bars until cond fires.
                # Backtest-only per DSL_COMPLETE_PRODUCT_SPEC.md (Appendix A.2 / CP-IND-150).
                if ctx.metadata is not None and ctx.metadata.get("live_mode"):
                    raise ExpressionError(
                        f"{name}() is backtest-only; live/forward-looking context must reject it"
                    )
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")
                if len(args) != 2 or not isinstance(args[0], Variable):
                    raise ExpressionError(
                        f"{name}() requires {name}(cond_series, period_expr)"
                    )
                cond_series = np.asarray(_lookup_data_array(args[0].name, ctx.data_arrays), dtype=np.float64)
                period = _coerce_positive_int_scalar(eval_scalar(args[1], ctx), func_name=str(name))
                start = int(ctx.bar)
                end = min(len(cond_series), start + period + 1)
                forward = cond_series[start:end]
                mask = np.where(np.isfinite(forward), forward != 0.0, False)
                for offset in range(len(mask)):
                    if bool(mask[offset]):
                        return float(offset)
                return float("nan")

            if low in {"peak", "peakbars", "trough", "troughbars"}:
                # Causal zigzag confirmed by pct reversal. Confirms an extreme at
                # bar k only once a later bar j satisfies the % reversal rule.
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")
                if len(args) < 2 or len(args) > 3 or not isinstance(args[0], Variable):
                    raise ExpressionError(
                        f"{name}() requires {name}(series, pct[, n])"
                    )
                series_name = args[0].name
                pct = float(eval_scalar(args[1], ctx))
                if not math.isfinite(pct) or pct <= 0.0:
                    raise ExpressionError(f"{name}() pct argument must be positive, got {pct}")
                rank = 1
                if len(args) == 3:
                    rank = _coerce_positive_int_scalar(eval_scalar(args[2], ctx), func_name=str(name), arg_name="n")
                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                end = int(ctx.bar) + 1
                threshold = pct / 100.0
                peaks: list[tuple[int, float]] = []
                troughs: list[tuple[int, float]] = []
                direction = 0  # +1 = extending peak candidate, -1 = extending trough candidate
                ext_idx = -1
                ext_val = math.nan
                for i in range(end):
                    v = series[i]
                    if not math.isfinite(v):
                        continue
                    if ext_idx < 0:
                        ext_idx = i
                        ext_val = v
                        continue
                    if direction == 0:
                        if v > ext_val:
                            direction = 1
                            ext_val = v
                            ext_idx = i
                        elif v < ext_val:
                            direction = -1
                            ext_val = v
                            ext_idx = i
                    elif direction > 0:
                        # extending a peak candidate
                        if v > ext_val:
                            ext_val = v
                            ext_idx = i
                        elif ext_val > 0 and (ext_val - v) / ext_val >= threshold:
                            peaks.append((ext_idx, ext_val))
                            direction = -1
                            ext_val = v
                            ext_idx = i
                    else:
                        # extending a trough candidate
                        if v < ext_val:
                            ext_val = v
                            ext_idx = i
                        elif ext_val > 0 and (v - ext_val) / ext_val >= threshold:
                            troughs.append((ext_idx, ext_val))
                            direction = 1
                            ext_val = v
                            ext_idx = i
                want_peaks = low in {"peak", "peakbars"}
                confirmed = peaks if want_peaks else troughs
                if rank < 1 or rank > len(confirmed):
                    return float("nan")
                idx, value = confirmed[-rank]
                if low in {"peak", "trough"}:
                    return float(value)
                return float(end - 1 - idx)

            if low in {"counttrue", "trueinrow"}:
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")
                if len(args) != 2:
                    raise ExpressionError(
                        f"{name}() in scalar context requires {name}(condition_or_series, integer_period_expr)"
                    )

                period = _coerce_positive_int_scalar(eval_scalar(args[1], ctx), func_name=str(name))
                end = int(ctx.bar) + 1
                if isinstance(args[0], Variable):
                    series = np.asarray(
                        _lookup_data_array(args[0].name, ctx.data_arrays), dtype=np.float64
                    )
                    window = _own_window(ctx, series, period)
                else:
                    # Bug 33: the documented condition form. Mirrors the row branch; the
                    # offset machinery keeps semantics identical to expr[n] evaluation.
                    window = np.asarray(
                        [
                            ctx.get_offset(args[0], offset)
                            for offset in range(min(period, end) - 1, -1, -1)
                        ],
                        dtype=np.float64,
                    )
                cond = np.where(np.isfinite(window), window != 0.0, False)
                if ctx.own is not None and ctx.own.pos[int(ctx.bar)] < 0:
                    return float("nan")  # a gappy symbol's row without a bar

                if low == "counttrue":
                    if end < period:
                        return float("nan")
                    return float(np.count_nonzero(cond))

                # trueinrow
                count = 0
                for idx in range(len(cond) - 1, -1, -1):
                    if bool(cond[idx]):
                        count += 1
                        if count >= period:
                            break
                    else:
                        break
                return float(count)

            if low in {"avg", "sma", "ma"}:
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")

                if len(args) == 1:
                    series_name = "C"
                    period_node = args[0]
                elif len(args) == 2 and isinstance(args[0], Variable):
                    series_name = args[0].name
                    period_node = args[1]
                else:
                    raise ExpressionError(
                        f"{name}() in scalar context requires {name}(series, period_expr) or {name}(period_expr)"
                    )

                period = _coerce_positive_int_scalar(eval_scalar(period_node, ctx), func_name=str(name))

                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                if _runtime_window_is_short(series, period_node, ctx, period):
                    return float("nan")
                window = _own_window(ctx, series, period)
                if _own_window_is_empty(ctx, window):
                    return float("nan")
                finite = window[np.isfinite(window)]
                if finite.size == 0:
                    return float("nan")
                return float(np.mean(finite))

            if low == "stddev":
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")

                if len(args) == 1:
                    series_name = "C"
                    period_node = args[0]
                elif len(args) == 2 and isinstance(args[0], Variable):
                    series_name = args[0].name
                    period_node = args[1]
                else:
                    raise ExpressionError(
                        f"{name}() in scalar context requires {name}(series, period_expr) or {name}(period_expr)"
                    )

                period = _coerce_positive_int_scalar(eval_scalar(period_node, ctx), func_name=str(name))

                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                if _runtime_window_is_short(series, period_node, ctx, period):
                    return float("nan")
                window = _own_window(ctx, series, period)
                if _own_window_is_empty(ctx, window):
                    return float("nan")
                finite = window[np.isfinite(window)]
                if window_count_is_runtime(period_node):
                    # native RealTest: the population formula at every period (one value gives 0)
                    return float(np.std(finite)) if finite.size else float("nan")
                if finite.size < 2:
                    return float("nan")
                return float(np.std(finite, ddof=1))

            if low == "ref":
                if ctx.data_arrays is None or ctx.bar is None:
                    raise ExpressionError(f"{name}() requires data_arrays and bar index in scalar context")
                if len(args) != 2 or not isinstance(args[0], Variable):
                    raise ExpressionError(
                        f"{name}() in scalar context requires {name}(series, offset_expr)"
                    )

                series_name = args[0].name
                offset_num = _coerce_nonnegative_int_scalar(eval_scalar(args[1], ctx), func_name=str(name))

                series = np.asarray(_lookup_data_array(series_name, ctx.data_arrays), dtype=np.float64)
                target = int(ctx.bar) - offset_num
                if ctx.own is not None:
                    target = ctx.own.lag_row(int(ctx.bar), offset_num)
                if target < 0 or target >= len(series):
                    return float("nan")
                val = series[target]
                return float(val) if np.isfinite(val) else float("nan")

            if low == "extern":
                if len(args) != 2:
                    raise ExpressionError("Extern() requires exactly 2 arguments")
                symbol_node, inner_expr = args
                if not isinstance(symbol_node, Variable):
                    raise ExpressionError("Extern first arg must be a symbol name")
                return ctx.eval_extern(symbol_node.name, inner_expr)

            eval_args = [eval_scalar(a, ctx) for a in args]
            return ctx.call_func(name, eval_args)

        case Offset(inner, n_expr):
            n_val = eval_scalar(n_expr, ctx)
            if not math.isfinite(n_val):  # a missing count (C[Lookback] on a gap) reads NaN
                return float("nan")
            return ctx.get_offset(inner, int(n_val))

        case CrossAgg():
            raise ExpressionError(
                "Cross-aggregation (#rank, #sum) not supported in scalar context"
            )

        case _:
            raise ExpressionError(f"Unexpected AST node: {node!r}")
