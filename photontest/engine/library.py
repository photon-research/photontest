"""Photon engine library resolver + cross-sectional ops.

Invariants / gotchas:
- Library expressions are evaluated in dependency order. We support three
  evaluation strategies per item: plain, self-referential, and post-process.
  The strategy is selected per item; we do not do a coarse multi-pass split.
- Cross-sectional ops (``#rank/#pctrank/#avg/#sum/#count/#std/#median/``
  ``#percentile/#zscore``) run on **per-bar vectors** of shape ``(N_symbols,)``
  and always return a vector. Scalar aggregates are broadcast to a vector.
- Indicator-name collection is conservative and AST-based. Only signatures that
  actually map to materialized indicator matrices are pre-requested.
- Self-reference is allowed only through a positive offset (for example
  ``ATHC[1]``). Bare same-bar self-reference is rejected explicitly.
- The vectorized fast path is opt-in per expression: supported constant
  non-negative offsets are evaluated with matrix shifts; unsupported functions
  or non-constant percentile parameters force a fallback to the existing
  bar-loop evaluator so semantics win over speed.
"""

from __future__ import annotations

from bisect import insort
from collections import deque
import math
import statistics
import warnings
from typing import Any, Mapping

import numpy as np

from photontest.realtest_math import round_to_step
from photontest.own_bars import own_lag, own_lag_counts, own_rows_of
from photontest.realtest_indicators import REALTEST_WINDOW_FUNCTIONS

from photontest.engine.indicator_registry import (
    INDICATOR_REGISTRY,
    apply_post_process,
    ast_to_indicator_name,
    indicator_name_to_request,
    postprocess_signature,
)
from photontest.expr_constants import (
    OHLCV_BASES as _OHLCV_BASES,
    OHLCV_MAP as _OHLCV_MAP,
    SPECIAL_NAME_SET as _SPECIAL_NAMES,
)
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
    ast_to_string,
    walk,
)
from photontest.expr_eval import (
    ExpressionError, RowContext, _VEC_BINOPS, _VEC_COMPOPS, _VEC_FUNCTIONS, _scalar_max, _scalar_min,
    _scalar_rt_max, _scalar_rt_min,
    _vec_if, _vec_max, _vec_min,
    eval_row, nan_if, nan_if_condition,
    vec_not, vec_negate,
)
from photontest.expr_parser import normalize_name, parse_expression
from photontest.selectors.contracts import SELECTOR_INTERNAL_PREFIX

_CALL_VEC_FUNCS: frozenset[str] = frozenset(
    {
        "if",
        "min",
        "max",
        "rt_min",
        "rt_max",
        "abs",
        "round",
        "rt_round",
        "sqrt",
        "log",
        "pow",
        "sqr",
        "nonan",
        "isnan",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "rt_asin",
        "rt_acos",
        "rt_atan",
        "arcsin",
        "arccos",
        "arctan",
        "tanh",
        "logit",
    }
)

_NON_VECTORIZABLE_FUNCS: frozenset[str] = frozenset({"extern", "counttrue"})

_CALL_VEC_FUNCS |= {"exp", "sign", "maxn", "inset", "rescale", "minn",
                    "rt_sin", "rt_cos", "rt_tan", "rt_nthofmonth", "rt_days",
                    "rt_top", "rt_date_day", "rt_date_month"}

_KNOWN_INDICATOR_FUNCS: frozenset[str] = frozenset(INDICATOR_REGISTRY.keys())

_GROUP_CROSS_AGGS = frozenset({"bysect", "byindu", "bygroup", "bymkt", "byecon", "bycii", "bylistnum"})

_KNOWN_CROSS_AGGS: frozenset[str] = frozenset(
    {
        "rank",
        "denserank",
        "pctrank",
        "rtdenserank",
        "rtpctrank",
        "avg",
        "sum",
        "count",
        "std",
        "median",
        "highest",
        "lowest",
        "percentile",
        "zscore",
        "oneperdate",
        "onepersym",
        "bysect",
        "byindu",
        "bygroup", "bymkt", "byecon", "bycii", "bylistnum",
    }
)

_SPECIAL_VEC: dict[str, float] = {
    "nan": float("nan"),
    "inf": float("inf"),
}




def _canon_key(name: str, canon: dict[str, str]) -> str | None:
    return canon.get(str(name).lower())


def _unknown_variable_error(name: str) -> ExpressionError:
    from photontest.expr_eval import _FILL_MEMORY_NAMES, rust_core_only_message

    if str(name).lower() in _FILL_MEMORY_NAMES:
        return ExpressionError(rust_core_only_message(name))
    msg = f"Unknown variable '{name}' — not in context"
    if indicator_name_to_request(str(name)) is not None:
        msg += (
            f". Hint: did you forget to pre-compute indicator '{name}'? "
            "Call preprocess_library() first, then compute_indicators()."
        )
    return ExpressionError(msg)


def _is_ohlcv_user_name(name: str) -> bool:
    return str(name).lower() in _OHLCV_MAP


def _validate_library_keys(library: dict[str, Any]) -> None:
    for key in library or {}:
        if str(key).lower().startswith(str(SELECTOR_INTERNAL_PREFIX).lower()):
            raise ValueError(
                f"Library item {key!r} uses reserved selector internal prefix {SELECTOR_INTERNAL_PREFIX!r}"
            )
        if _is_ohlcv_user_name(str(key)):
            raise ValueError(
                f"Library item {key!r} shadows reserved OHLCV name {_OHLCV_MAP[str(key).lower()]!r}"
            )


def _register_parser_normalized_library_alias(
    matrices: dict[str, Any],
    name: str,
    value: Any,
) -> None:
    alias = normalize_name(str(name))
    if alias == str(name):
        return
    if alias.lower() in _SPECIAL_NAMES or _is_ohlcv_user_name(alias):
        return
    # Source-authored library variables must shadow generated helper matrices
    # after parsing normalizes identifiers, e.g. ATHC -> athc.
    matrices[alias] = value


def _variable_names(node: Expr, *, skip_extern_symbol: bool = False) -> set[str]:
    names: set[str] = set()
    match node:
        case Variable(name):
            names.add(str(name))
        case Offset(inner, n):
            names.update(_variable_names(inner, skip_extern_symbol=skip_extern_symbol))
            names.update(_variable_names(n, skip_extern_symbol=skip_extern_symbol))
        case BinOp(_, left, right) | Compare(_, left, right):
            names.update(_variable_names(left, skip_extern_symbol=skip_extern_symbol))
            names.update(_variable_names(right, skip_extern_symbol=skip_extern_symbol))
        case UnaryOp(_, operand):
            names.update(
                _variable_names(operand, skip_extern_symbol=skip_extern_symbol)
            )
        case FuncCall(name, args):
            low = str(name).lower()
            start = (
                1 if skip_extern_symbol and low == "extern" and len(args) >= 1 else 0
            )
            for arg in args[start:]:
                names.update(
                    _variable_names(arg, skip_extern_symbol=skip_extern_symbol)
                )
        case CrossAgg(_, args):
            for arg in args:
                names.update(
                    _variable_names(arg, skip_extern_symbol=skip_extern_symbol)
                )
        case String() | Number():
            pass
    return names


def _expr_contains_var(node: Expr, target: str) -> bool:
    low = str(target).lower()
    return any(
        str(name).lower() == low
        for name in _variable_names(node, skip_extern_symbol=True)
    )


def _literal_offset_int(node: Expr) -> int | None:
    match node:
        case Number(v):
            return int(v)
        case UnaryOp("+", inner):
            return _literal_offset_int(inner)
        case UnaryOp("-", Number(v)):
            return -int(v)
    return None


def _self_ref_state(node: Expr, target: str) -> tuple[bool, bool]:
    """Return ``(has_valid_offset_ref, has_invalid_same_bar_ref)``."""
    valid = False
    invalid = False
    low = str(target).lower()
    match node:
        case Variable(name):
            if str(name).lower() == low:
                invalid = True
        case Offset(inner, n):
            if _expr_contains_var(inner, target):
                n_val = _literal_offset_int(n)
                if n_val is None or n_val <= 0:
                    invalid = True
                else:
                    valid = True
            v2, i2 = _self_ref_state(n, target)
            valid |= v2
            invalid |= i2
        case BinOp(_, left, right) | Compare(_, left, right):
            v1, i1 = _self_ref_state(left, target)
            v2, i2 = _self_ref_state(right, target)
            valid |= v1 or v2
            invalid |= i1 or i2
        case UnaryOp(_, operand):
            valid, invalid = _self_ref_state(operand, target)
        case FuncCall(name, args):
            low_name = str(name).lower()
            start = 1 if low_name == "extern" and len(args) >= 1 else 0
            for arg in args[start:]:
                v, i = _self_ref_state(arg, target)
                valid |= v
                invalid |= i
        case CrossAgg(_, args):
            for arg in args:
                v, i = _self_ref_state(arg, target)
                valid |= v
                invalid |= i
        case String() | Number():
            pass
    return valid, invalid


def _dependency_names(ast: Expr) -> set[str]:
    return _variable_names(ast, skip_extern_symbol=True)


def _try_const_fold(node: Expr) -> Expr:
    """Fold constant arithmetic on Number literals so ``Number(20) + Number(5)`` → ``Number(25)``."""
    match node:
        case BinOp(op, Number(a), Number(b)):
            try:
                if op == "+":
                    return Number(a + b)
                if op == "-":
                    return Number(a - b)
                if op == "*":
                    return Number(a * b)
                if op == "/" and b != 0:
                    return Number(a / b)
                if op == "%" and b != 0:
                    return Number(a % b)
            except (OverflowError, ValueError, ZeroDivisionError):
                pass
        case UnaryOp("-", Number(v)):
            return Number(-v)
        case UnaryOp("+", Number(v)):
            return Number(v)
        case FuncCall(name, (Number(a),)) if str(name).lower() in {
            "abs",
            "sqrt",
            "log",
            "sqr",
            "round",
            "cdf",
            "icdf",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "rt_asin",
            "rt_acos",
            "rt_atan",
            "arcsin",
            "arccos",
            "arctan",
            "tanh",
            "logit",
        }:
            try:
                fn = {
                    "abs": abs,
                    "sqrt": math.sqrt,
                    "log": math.log,
                    "sqr": lambda x: x * x,
                    "round": round,
                    "cdf": lambda x: statistics.NormalDist().cdf(x),
                    "icdf": lambda x: statistics.NormalDist().inv_cdf(x),
                    "sin": math.sin,
                    "cos": math.cos,
                    "tan": math.tan,
                    "asin": math.asin,
                    "acos": math.acos,
                    "atan": math.atan,
                    "rt_asin": lambda x: math.degrees(math.asin(x)),
                    "rt_acos": lambda x: math.degrees(math.acos(x)),
                    "rt_atan": lambda x: math.degrees(math.atan(x)),
                    "arcsin": math.asin,
                    "arccos": math.acos,
                    "arctan": math.atan,
                    "tanh": math.tanh,
                    "logit": lambda x: math.log(x / (1.0 - x)),
                }
                return Number(fn[str(name).lower()](a))
            except (OverflowError, ValueError, ZeroDivisionError):
                pass
        case FuncCall(name, (Number(a), Number(b))) if str(name).lower() in {
            "pow",
            "min",
            "max",
            "rt_min",
            "rt_max",
            "round",
        }:
            try:
                fn = {
                    # A negative base with a fractional exponent is complex in Python; leave it unfolded
                    # so evaluation gives NaN like np.power.
                    "pow": lambda x, y: math.pow(x, y),
                    "min": _scalar_min,
                    "max": _scalar_max,
                    "rt_min": _scalar_rt_min,
                    "rt_max": _scalar_rt_max,
                    "round": lambda x, y: round(x, int(y)),
                }
                return Number(fn[str(name).lower()](a, b))
            except (OverflowError, ValueError, ZeroDivisionError):
                pass
        case FuncCall(name, args) if (
            str(name).lower() == "minn"
            and len(args) >= 3
            and all(isinstance(arg, Number) for arg in args)
        ):
            try:
                values = [float(arg.value) for arg in args]
                rank = int(round(values[0]))
                candidates = sorted(values[1:])
                rank = max(1, min(rank, len(candidates)))
                return Number(candidates[rank - 1])
            except (OverflowError, ValueError, ZeroDivisionError):
                pass
    return node


def substitute_scalars(ast: Expr, scalars: dict[str, float | int | bool]) -> Expr:
    """Replace compile-time scalar variable references with literal nodes.

    Also performs constant folding on arithmetic of Number literals so that
    ``MA(C, period + 5)`` with ``period=20`` becomes ``MA(C, 25)``.
    """
    match ast:
        case Variable(name):
            key = str(name).lower()
            if key in scalars:
                return Number(float(scalars[key]))
            return ast
        case Offset(inner, n):
            return Offset(
                substitute_scalars(inner, scalars), substitute_scalars(n, scalars)
            )
        case BinOp(op, left, right):
            result = BinOp(
                op,
                substitute_scalars(left, scalars),
                substitute_scalars(right, scalars),
            )
            return _try_const_fold(result)
        case Compare(op, left, right):
            return Compare(
                op,
                substitute_scalars(left, scalars),
                substitute_scalars(right, scalars),
            )
        case UnaryOp(op, operand):
            result = UnaryOp(op, substitute_scalars(operand, scalars))
            return _try_const_fold(result)
        case FuncCall(name, args):
            low = str(name).lower()
            if low == "extern" and len(args) >= 1:
                if len(args) == 1:
                    return FuncCall(str(name), (args[0],))
                rebuilt = [args[0]]
                rebuilt.extend(substitute_scalars(arg, scalars) for arg in args[1:])
                return FuncCall(str(name), tuple(rebuilt))
            rebuilt = FuncCall(
                str(name), tuple(substitute_scalars(arg, scalars) for arg in args)
            )
            return _try_const_fold(rebuilt)
        case CrossAgg(func, args):
            return CrossAgg(
                str(func), tuple(substitute_scalars(arg, scalars) for arg in args)
            )
        case String() | Number():
            return ast
    return ast


def collect_library_indicator_requests(ast: Expr) -> set[str]:
    """Collect flat indicator matrix names implied by the AST."""
    names: set[str] = set()

    def _walk(node: Expr) -> None:
        match node:
            case FuncCall(name, args):
                col = ast_to_indicator_name(str(name), list(args))
                if col is not None:
                    names.add(col)
                low = str(name).lower()
                start = 1 if low == "extern" and len(args) >= 1 else 0
                for arg in args[start:]:
                    _walk(arg)
            case Offset(inner, n):
                _walk(inner)
                _walk(n)
            case BinOp(_, left, right) | Compare(_, left, right):
                _walk(left)
                _walk(right)
            case UnaryOp(_, operand):
                _walk(operand)
            case CrossAgg(_, args):
                for arg in args:
                    _walk(arg)
            case Variable(name):
                if indicator_name_to_request(str(name)) is not None:
                    names.add(str(name))
            case String() | Number():
                return

    _walk(ast)
    return names


def indicator_names_to_requests(names: set[str]) -> dict[str, Any]:
    """Convert flat indicator names to the request shape used by compute_indicators."""
    req: dict[str, Any] = {}

    for name in sorted(names):
        single = indicator_name_to_request(name)
        if single is not None:
            req = merge_indicator_requests(req, single)
    return req


def merge_indicator_requests(
    left: dict[str, Any], right: dict[str, Any]
) -> dict[str, Any]:
    out: dict[str, Any] = dict(left or {})
    for key, value in (right or {}).items():
        if isinstance(value, set):
            out.setdefault(key, set()).update(value)
        elif isinstance(value, dict):
            cur = out.setdefault(key, {})
            for key2, value2 in value.items():
                if isinstance(value2, set):
                    cur.setdefault(key2, set()).update(value2)
                else:
                    cur[key2] = value2
        elif isinstance(value, bool):
            out[key] = bool(out.get(key, False)) or value
        else:
            out[key] = value
    return out


def _func_requires_post_process(name: str, args: tuple[Expr, ...]) -> bool:
    low = str(name).lower()
    sig = postprocess_signature(low, args)
    if sig is None:
        return False
    if low in {"sum", "avg"}:
        return True
    return ast_to_indicator_name(low, list(args)) is None


def _expr_requires_post_process(ast: Expr) -> bool:
    match ast:
        case FuncCall(name, args):
            low = str(name).lower()
            if _func_requires_post_process(low, args):
                return True
            start = 1 if low == "extern" and len(args) >= 1 else 0
            return any(_expr_requires_post_process(arg) for arg in args[start:])
        case Offset(inner, n):
            return _expr_requires_post_process(inner) or _expr_requires_post_process(n)
        case BinOp(_, left, right) | Compare(_, left, right):
            return _expr_requires_post_process(left) or _expr_requires_post_process(
                right
            )
        case UnaryOp(_, operand):
            return _expr_requires_post_process(operand)
        case CrossAgg(_, args):
            return any(_expr_requires_post_process(arg) for arg in args)
        case String() | Number() | Variable():
            return False
    return False


def _func_needs_strict_post_process(name: str, args: tuple[Expr, ...]) -> bool:
    low = str(name).lower()
    if postprocess_signature(low, args) is None:
        return False
    spec = INDICATOR_REGISTRY.get(low)
    return bool(
        spec is not None
        and spec.supports_available_bars
        and spec.supports_post_process
        and spec.compute is not None
    )


def _expr_needs_strict_post_process(ast: Expr) -> bool:
    match ast:
        case FuncCall(name, args):
            low = str(name).lower()
            if _func_needs_strict_post_process(low, args):
                return True
            start = 1 if low == "extern" and len(args) >= 1 else 0
            return any(_expr_needs_strict_post_process(arg) for arg in args[start:])
        case Offset(inner, n):
            return _expr_needs_strict_post_process(
                inner
            ) or _expr_needs_strict_post_process(n)
        case BinOp(_, left, right) | Compare(_, left, right):
            return _expr_needs_strict_post_process(
                left
            ) or _expr_needs_strict_post_process(right)
        case UnaryOp(_, operand):
            return _expr_needs_strict_post_process(operand)
        case CrossAgg(_, args):
            return any(_expr_needs_strict_post_process(arg) for arg in args)
        case String() | Number() | Variable():
            return False
    return False


def classify_library_item(ast: Expr, *, name: str) -> str:
    has_valid_self_ref, has_invalid_self_ref = _self_ref_state(ast, name)
    if has_invalid_self_ref:
        raise ValueError(
            f"Same-bar self-reference is not allowed for library item {name!r}"
        )
    has_post_process = _expr_requires_post_process(ast)
    if has_valid_self_ref and has_post_process:
        raise ValueError(
            f"Library item {name!r} mixes self-reference and rolling post-process semantics"
        )
    if has_valid_self_ref:
        return "self_ref"
    if has_post_process:
        return "post_process"
    return "plain"


def build_scalar_env(
    library: dict[str, Any],
    parameters: dict[str, Any] | None = None,
    referenced_asts: dict[str, Expr] | None = None,
) -> dict[str, float | int | bool]:
    scalars: dict[str, float | int | bool] = {}
    for key, value in (library or {}).items():
        if isinstance(value, (bool, int, float, np.number)) and not isinstance(
            value, str
        ):
            if isinstance(value, np.number):
                value = value.item()
            scalars[str(key).lower()] = value
            continue
        parsed_number = _numeric_string_scalar(value)
        if parsed_number is not None:
            scalars[str(key).lower()] = parsed_number

    if parameters:
        referenced_names: set[str] = set()
        for ast in (referenced_asts or {}).values():
            referenced_names.update(
                str(name).lower()
                for name in _variable_names(ast, skip_extern_symbol=True)
            )
        for key, value in parameters.items():
            low = str(key).lower()
            if low in _OHLCV_MAP:
                warnings.warn(
                    f"Ignoring parameter {key!r} because it shadows reserved OHLCV name {_OHLCV_MAP[low]!r}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            if low not in referenced_names:
                continue
            if not isinstance(value, (bool, int, float, np.number)):
                continue
            if isinstance(value, np.number):
                value = value.item()
            if low in scalars and scalars[low] != value:
                raise ValueError(
                    f"Conflicting scalar value for {key!r}: library={scalars[low]!r}, parameter={value!r}"
                )
            scalars[low] = value
    return scalars


def _numeric_string_scalar(value: Any) -> float | int | bool | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        number = float(text)
    except ValueError:
        return None
    if not np.isfinite(number):
        return None
    integer = int(number)
    return integer if number == integer else number


def expand_library_functions(
    node: Expr, library_asts: Mapping[str, Expr], *, stack: tuple[str, ...] = (),
) -> Expr:
    """Lower callable Library snippets without moving captured arguments across scopes."""
    definitions = {str(name).casefold(): (str(name), value)
                   for name, value in library_asts.items()}

    def argument(item):
        if isinstance(item, Variable):
            name = item.name.casefold()
            if len(name) == 4 and name.startswith("arg") and name[3] in "123456789":
                return int(name[3]) - 1
        return None

    def has_argument(item):
        return any(argument(child) is not None for child in walk(item))

    def captured_scalar(item):
        return all(not isinstance(child, (Offset, CrossAgg))
                   and (not isinstance(child, Variable) or argument(child) is not None)
                   and (not isinstance(child, FuncCall) or child.name.casefold() in _CALL_VEC_FUNCS)
                   for child in walk(item))

    def scope(item, scopes):
        if isinstance(item, (Number, String)):
            return item
        for kind, selector in reversed(scopes):
            item = Offset(item, selector) if kind == "offset" else FuncCall("extern", (selector, item))
        return item

    def call(name, args, active, scopes):
        key = name.casefold()
        original, body = definitions[key]
        if key in active:
            raise ValueError(f"Cyclic Library call: {' -> '.join((*active, original))}")
        if len(args) > 9:
            raise ValueError(f"Library {original!r} accepts at most nine (9) arguments")
        bindings = tuple(args) + (Number(float("nan")),) * (9 - len(args))

        def bind(item, current_scopes=scopes):
            index = argument(item)
            if index is not None:
                return bindings[index]
            if isinstance(item, FuncCall) and item.name.casefold() in definitions:
                return call(item.name, tuple(bind(arg, current_scopes) for arg in item.args),
                            (*active, key), current_scopes)
            if not has_argument(item):
                return scope(rewrite(item, (*active, key)), current_scopes)
            match item:
                case Offset(inner, count):
                    return bind(inner, (*current_scopes, ("offset", bind(count, ()))))
                case BinOp(op, left, right):
                    return BinOp(op, bind(left, current_scopes), bind(right, current_scopes))
                case Compare(op, left, right):
                    return Compare(op, bind(left, current_scopes), bind(right, current_scopes))
                case UnaryOp(op, inner):
                    return UnaryOp(op, bind(inner, current_scopes))
                case FuncCall(name, args) if name.casefold() == "extern" and len(args) == 2:
                    selector = bind(args[0], ())
                    return bind(args[1], (*current_scopes, ("extern", selector)))
                case FuncCall(name, args):
                    low = {"wavg": "wma", "pctchg": "roc"}.get(name.casefold(), name.casefold())
                    if (low in {"positionsum", "ordersum", "setupsum"} or low.startswith("tradestat")) and args and has_argument(args[0]):
                        raise ValueError(f"Library {original!r}: captured Arg values in {name} item context are unsupported")
                    if low in {"ma", "avg", "sum"} and len(args) == 2:
                        count = bind(args[1], ())

                        def rolling(source):
                            if isinstance(source, BinOp) and source.op in {"+", "-"}:
                                return BinOp(source.op, rolling(source.left), rolling(source.right))
                            if isinstance(source, BinOp) and source.op in {"*", "/"}:
                                if captured_scalar(source.right):
                                    return BinOp(source.op, rolling(source.left), bind(source.right, ()))
                                if source.op == "*" and captured_scalar(source.left):
                                    return BinOp("*", bind(source.left, ()), rolling(source.right))
                            if has_argument(source) and captured_scalar(source):
                                return BinOp("*", bind(source, ()), scope(FuncCall(name, (Number(1.), count)), current_scopes))
                            if has_argument(source):
                                raise ValueError(f"Library {original!r}: captured Arg values in nonlinear {name} are unsupported")
                            return scope(FuncCall(name, (source, count)), current_scopes)

                        result = rolling(args[0])
                        if low == "sum" and isinstance(count, Number):
                            # Native strict startup is zero even when a captured value is missing.
                            ready = scope(FuncCall(name, (Number(1.), count)), current_scopes)
                            result = FuncCall("if", (Compare("==", ready, Number(0.)), Number(0.), result))
                        return result
                    if low in {"highest", "lowest", "roc"} and len(args) == 2 and argument(args[0]) is not None:
                        count = bind(args[1], ())
                        if low == "roc":
                            count = BinOp("+", count, Number(1.))
                        ready = scope(FuncCall("ma", (Number(1.), count)), current_scopes)
                        value = bind(args[0], ())
                        if low == "roc":
                            value = BinOp("*", value, Number(0.))
                        return BinOp("*", value, ready)
                    if low in INDICATOR_REGISTRY or low.startswith("rt_") and low not in _CALL_VEC_FUNCS:
                        raise ValueError(
                            f"Library {original!r}: captured Arg values in multi-bar {name} "
                            "have no supported scalar lowering"
                        )
                    return FuncCall(name, tuple(bind(arg, current_scopes) for arg in args))
                case CrossAgg(name, args):
                    raise ValueError(f"Library {original!r}: captured Arg values in #{name} are unsupported")
            return item

        return bind(body)

    def rewrite(item, active):
        if isinstance(item, Variable) and item.name.casefold() in definitions:
            _, template = definitions[item.name.casefold()]
            if has_argument(template):
                return call(item.name, (), active, ())
        if isinstance(item, FuncCall) and item.name.casefold() in definitions:
            return call(item.name, tuple(rewrite(arg, active) for arg in item.args), active, ())
        match item:
            case BinOp(op, left, right):
                result = BinOp(op, rewrite(left, active), rewrite(right, active))
            case Compare(op, left, right):
                result = Compare(op, rewrite(left, active), rewrite(right, active))
            case UnaryOp(op, inner):
                result = UnaryOp(op, rewrite(inner, active))
            case Offset(inner, count):
                result = Offset(rewrite(inner, active), rewrite(count, active))
            case FuncCall(name, args):
                result = FuncCall(name, tuple(rewrite(arg, active) for arg in args))
            case CrossAgg(name, args):
                result = CrossAgg(name, tuple(rewrite(arg, active) for arg in args))
            case _:
                return item
        return item if result == item else result

    return rewrite(node, stack)


def preprocess_library(
    library: dict[str, Any],
    parameters: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Expr], dict[str, str]]:
    _validate_library_keys(library)
    raw_parsed: dict[str, Expr] = {}
    for name, value in (library or {}).items():
        if isinstance(value, str):
            raw_parsed[name] = parse_expression(value)

    scalars = build_scalar_env(library, parameters, referenced_asts=raw_parsed)

    parsed: dict[str, Expr] = {}
    indicator_names: set[str] = set()
    classifications: dict[str, str] = {}
    for name, ast0 in raw_parsed.items():
        ast = substitute_scalars(ast0, scalars)
        parsed[name] = ast
        indicator_names.update(collect_library_indicator_requests(ast))
        classifications[name] = classify_library_item(ast, name=name)
    return indicator_names_to_requests(indicator_names), parsed, classifications


def topo_sort_library(
    library: dict[str, str],
    parsed: dict[str, Expr] | None = None,
) -> tuple[list[str], set[str]]:
    keys = list(library.keys())
    canon = {k.lower(): k for k in keys}
    key_set = set(keys)
    self_ref_items: set[str] = set()

    graph: dict[str, set[str]] = {k: set() for k in keys}
    rdeps: dict[str, list[str]] = {k: [] for k in keys}
    for key, expr in library.items():
        ast = parsed[key] if parsed and key in parsed else parse_expression(expr)
        deps: set[str] = set()
        for dep in _dependency_names(ast):
            dep_str = str(dep)
            dep_low = dep_str.lower()
            if dep_low in _OHLCV_MAP or dep_low in _SPECIAL_NAMES:
                continue
            if dep_str in key_set:
                deps.add(dep_str)
                continue
            canon_key = _canon_key(dep_str, canon)
            if canon_key is not None:
                deps.add(canon_key)

        has_valid_self_ref, has_invalid_self_ref = _self_ref_state(ast, key)
        if has_invalid_self_ref:
            raise ValueError(
                f"Same-bar self-reference is not allowed for library item {key!r}"
            )
        if has_valid_self_ref:
            deps.discard(key)
            self_ref_items.add(key)
        graph[key] = deps
        for dep in deps:
            if dep in rdeps:
                rdeps[dep].append(key)

    indeg = {k: len(v) for k, v in graph.items()}
    q = deque(sorted([k for k, d in indeg.items() if d == 0]))
    out: list[str] = []

    def _enqueue(node: str) -> None:
        ready = list(q)
        insort(ready, node)
        q.clear()
        q.extend(ready)

    while q:
        node = q.popleft()
        out.append(node)
        for other in rdeps.get(node, []):
            if node not in graph[other]:
                continue
            graph[other].remove(node)
            indeg[other] -= 1
            if indeg[other] == 0:
                _enqueue(other)
    if len(out) != len(keys):
        cyc = sorted([k for k, d in indeg.items() if d > 0])
        raise ValueError(f"cycle detected in library dependencies: {cyc}")
    return out, self_ref_items


def rank_row(
    values: Any, *, mode: str = "default", symbols: list[str] | None = None
) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(x)
    if not valid.any():
        return out
    idx = np.where(valid)[0]
    if mode == "realtest":
        # ties: by symbol name, else by position (ALC-09: not by the position's string)
        names = [str(sym) for sym in symbols] if symbols is not None else None
        order = sorted(
            idx.tolist(), key=lambda i: (-float(x[i]), names[i] if names is not None else i)
        )
        for r, i in enumerate(order, start=1):
            out[i] = float(r)
        return out

    order = idx[np.argsort(-x[idx], kind="mergesort")]
    ranks = np.empty(len(order), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and x[order[j]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j
    out[order] = ranks
    return out


def _as_float_scalar(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    arr = np.asarray(x)
    if arr.size == 0:
        return None
    first = float(arr.flat[0])
    if not any(arr.strides):
        return first
    if not np.allclose(arr.astype(np.float64), first, equal_nan=True):
        raise ExpressionError("percentile p must be a constant")
    return first


def _get_matrix(name: str, matrices: dict[str, np.ndarray]) -> np.ndarray:
    if name in matrices:
        return matrices[name]
    ci_map = {key.lower(): key for key in matrices}
    actual = ci_map.get(str(name).lower())
    if actual is not None:
        return matrices[actual]
    raise _unknown_variable_error(name)


def _call_vec_func(
    name: str, args: list[np.ndarray], *, use_available_bars: bool = True
) -> np.ndarray:
    low = str(name).lower()
    if low == "if":
        if len(args) < 3:
            raise ExpressionError(f"if() requires 3 arguments, got {len(args)}")
        return _vec_if(args[0], args[1], args[2])
    if low == "min":
        return _vec_min(*args)
    if low == "max":
        return _vec_max(*args)
    if low == "abs":
        return np.abs(args[0])
    if low == "sum":
        if len(args) != 2:
            raise ExpressionError(f"sum() requires 2 arguments, got {len(args)}")
        window_value = _as_float_scalar(args[1])
        if (
            window_value is None
            or not np.isfinite(window_value)
            or window_value <= 0.0
            or float(window_value) != float(int(window_value))
        ):
            raise ExpressionError("sum() window must be a positive integer constant")
        from photontest.indicators_v2 import roll_sum_2d

        return roll_sum_2d(
            np.asarray(args[0], dtype=np.float64),
            int(window_value),
            use_available_bars=use_available_bars,
        )
    if low == "avg" and len(args) == 2:
        window_value = _as_float_scalar(args[1])
        if (
            window_value is None
            or not np.isfinite(window_value)
            or window_value <= 0.0
            or float(window_value) != float(int(window_value))
        ):
            raise ExpressionError("avg() window must be a positive integer constant")
        import bottleneck as bn

        # The per-bar Avg: mean of the finite values among the last `window` rows; with
        # UseAvailableBars off, of a full window only (ALC-03).
        values = np.asarray(args[0], dtype=np.float64)
        window = int(window_value)
        if values.shape[0] == 0:
            return values.copy()
        if not use_available_bars:
            if window > values.shape[0]:
                return np.full(values.shape, np.nan)
            return bn.move_mean(values, window=window, min_count=window, axis=0)
        return bn.move_mean(values, window=min(window, values.shape[0]), min_count=1, axis=0)
    if low == "round":
        if len(args) == 1:
            return np.round(args[0])
        return np.round(args[0], int(np.asarray(args[1]).flat[0]))
    if low == "rt_round":
        return np.asarray(round_to_step(*args), dtype=np.float64)
    if low == "sqrt":
        x = np.asarray(args[0], dtype=np.float64)
        return np.sqrt(np.where(x >= 0, x, np.nan))
    if low == "log":
        x = np.asarray(args[0], dtype=np.float64)
        return np.log(np.where(x > 0, x, np.nan))
    if low == "pow":
        if len(args) < 2:
            raise ExpressionError(f"pow() requires 2 arguments, got {len(args)}")
        return np.power(args[0], args[1])
    if low == "sqr":
        return np.square(np.asarray(args[0], dtype=np.float64))
    if low == "nonan":
        return _VEC_FUNCTIONS[low](*args)
    if low == "isnan":
        return np.isnan(np.asarray(args[0], dtype=np.float64))
    if low in _VEC_FUNCTIONS:
        return _VEC_FUNCTIONS[low](*args)
    if low in _KNOWN_INDICATOR_FUNCS:
        # a literal count resolves to a prepared indicator before this point (ALC-03)
        raise ExpressionError(f"{name}() count must be a constant")
    from photontest.expr_eval import rust_core_only_message
    raise ExpressionError(rust_core_only_message(name) or f"Unknown function '{name}'")


def _default_filter_matrix(matrices: dict[str, Any]) -> np.ndarray | None:
    uni = matrices.get("is_in_universe")
    return uni if isinstance(uni, np.ndarray) and uni.ndim == 2 else None


def _group_matrix_for_name(
    matrices: dict[str, Any], group_name: str
) -> np.ndarray | None:
    from photontest.realtest_normalize import CROSS_GROUP_COLUMNS
    candidates = CROSS_GROUP_COLUMNS.get(str(group_name).lower(), ())
    if not candidates:
        return None
    ci_map = {str(key).lower(): key for key in matrices}
    for candidate in candidates:
        actual = ci_map.get(candidate)
        if actual is not None:
            matrix = matrices[actual]
            if isinstance(matrix, np.ndarray) and matrix.ndim == 2:
                return matrix
    return None


_UNIVERSE_CORREL_FUNCS = {
    "correlavg",
    "correlmed",
    "correlmin",
    "correlmax",
    "corrminsym",
    "correlminsym",
    "correlmaxsym",
}


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return stable 1-based average ranks, including correct tie handling."""
    order = np.argsort(values, kind="mergesort")
    ranked = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranked[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    return ranked


def _eval_universe_correlation_2d(
    func: str,
    filter_2d: np.ndarray,
    expr_2d: np.ndarray,
    window: int,
    *,
    spearman: bool,
) -> np.ndarray:
    """Evaluate RealTest's correlation-to-current-symbol family.

    The filter is sampled on the evaluation bar. Correlations use the complete
    trailing window of ``expr`` for the current symbol and each selected symbol.
    Symbol-returning forms use Photon/RealTest's stable 1-based symbol number.
    """
    values = np.asarray(expr_2d, dtype=np.float64)
    filt_raw = np.asarray(filter_2d)
    if values.ndim != 2 or filt_raw.shape != values.shape:
        raise ExpressionError("universe correlation arguments must have matching (D,N) shape")
    if window < 2:
        raise ExpressionError("universe correlation count must be at least 2")

    if filt_raw.dtype == bool:
        selected = filt_raw
    else:
        filt_float = np.asarray(filt_raw, dtype=np.float64)
        selected = np.isfinite(filt_float) & (filt_float != 0.0)

    d, n = values.shape
    out = np.full((d, n), np.nan, dtype=np.float64)
    symbol_result = func in {"corrminsym", "correlminsym", "correlmaxsym"}
    take_min = func in {"correlmin", "corrminsym", "correlminsym"}

    for row in range(window - 1, d):
        member_ids = np.flatnonzero(selected[row])
        if member_ids.size == 0:
            continue
        history = values[row - window + 1 : row + 1]
        for focal in range(n):
            focal_values = history[:, focal]
            if not np.isfinite(focal_values).all():
                continue
            correlations: list[float] = []
            correlated_ids: list[int] = []
            left = _average_ranks(focal_values) if spearman else focal_values
            for candidate in member_ids:
                right_raw = history[:, int(candidate)]
                if not np.isfinite(right_raw).all():
                    continue
                right = _average_ranks(right_raw) if spearman else right_raw
                left_std = float(np.linalg.norm(left - float(np.mean(left))))
                right_std = float(np.linalg.norm(right - float(np.mean(right))))
                if left_std == 0.0 or right_std == 0.0:
                    correlation = 0.0
                else:
                    correlation = float(
                        np.dot(left - float(np.mean(left)), right - float(np.mean(right)))
                        / (left_std * right_std)
                    )
                correlations.append(correlation)
                correlated_ids.append(int(candidate))
            if not correlations:
                continue
            corr = np.asarray(correlations, dtype=np.float64)
            if func == "correlavg":
                out[row, focal] = float(np.mean(corr))
            elif func == "correlmed":
                out[row, focal] = float(np.median(corr))
            elif symbol_result:
                extremum = int(np.argmin(corr) if take_min else np.argmax(corr))
                out[row, focal] = float(correlated_ids[extremum] + 1)
            else:
                out[row, focal] = float(np.min(corr) if take_min else np.max(corr))
    return out


def _broadcast_first_finite_by_row(values: np.ndarray) -> np.ndarray:
    d, n = values.shape
    out = np.full((d, n), np.nan, dtype=np.float64)
    for row_idx in range(d):
        row = values[row_idx]
        finite = np.flatnonzero(np.isfinite(row))
        if finite.size:
            out[row_idx, :] = float(row[finite[0]])
    return out


def _broadcast_first_finite_by_col(values: np.ndarray) -> np.ndarray:
    d, n = values.shape
    out = np.full((d, n), np.nan, dtype=np.float64)
    for col_idx in range(n):
        col = values[:, col_idx]
        finite = np.flatnonzero(np.isfinite(col))
        if finite.size:
            out[:, col_idx] = float(col[finite[0]])
    return out


def _filter_mask(values: Any) -> np.ndarray:
    """A cross-sectional filter cell counts when true; a missing cell (a comparison with a
    missing side is missing, compare_values) is excluded."""
    values = np.asarray(values)
    if values.dtype == bool:
        return values
    values = values.astype(np.float64)
    return (values != 0.0) & ~np.isnan(values)


def _eval_grouped_cross_sectional_2d(
    op: str,
    inner_2d: np.ndarray,
    filter_2d: np.ndarray | None,
    group_2d: np.ndarray,
    *,
    mode: str,
    symbols: list[str] | None,
    p: float | None,
) -> np.ndarray:
    d, n = inner_2d.shape
    out = np.full((d, n), np.nan, dtype=np.float64)
    if filter_2d is not None:
        filt = _filter_mask(filter_2d)
    else:
        filt = np.isfinite(inner_2d)
    groups = np.asarray(group_2d, dtype=np.float64)
    for row_idx in range(d):
        valid_groups = groups[row_idx]
        valid_mask = (
            filt[row_idx] & np.isfinite(inner_2d[row_idx]) & np.isfinite(valid_groups)
        )
        if not np.any(valid_mask):
            continue
        for group_code in np.unique(valid_groups[valid_mask]):
            member_mask = valid_mask & (valid_groups == group_code)
            row_out = compute_cross_sectional(
                op,
                inner_2d[row_idx],
                filter_row=member_mask,
                mode=mode,
                symbols=symbols,
                p=p,
            )
            out[row_idx, member_mask] = row_out[member_mask]
    return out


def _eval_cross_sectional_2d(
    op: str,
    inner_2d: np.ndarray,
    filter_2d: np.ndarray | None,
    *,
    mode: str = "default",
    symbols: list[str] | None = None,
    p: float | None = None,
    group_2d: np.ndarray | None = None,
) -> np.ndarray:
    func = str(op).lstrip("#").lower()
    d, n = inner_2d.shape
    if func not in _KNOWN_CROSS_AGGS:
        raise ValueError(f"unsupported cross-sectional op: {op}")

    if filter_2d is not None:
        filt = _filter_mask(filter_2d) & np.isfinite(inner_2d)
    else:
        filt = np.isfinite(inner_2d)
    x = np.where(filt, inner_2d, np.nan)

    if func == "oneperdate":
        return _broadcast_first_finite_by_row(x)

    if func == "onepersym":
        return _broadcast_first_finite_by_col(x)

    if func in _GROUP_CROSS_AGGS:
        raise ValueError(f"{func} must wrap a primary cross-sectional function")

    if group_2d is not None:
        return _eval_grouped_cross_sectional_2d(
            func,
            inner_2d,
            filter_2d,
            group_2d,
            mode=mode,
            symbols=symbols,
            p=p,
        )

    if func in {"avg", "sum", "count", "std", "median", "highest", "lowest"}:
        valid_rows = np.isfinite(x).any(axis=1)
        raw = np.full((d, 1), np.nan, dtype=np.float64 if func == "count" else x.dtype)
        # Give all-missing rows harmless finite inputs, then restore their NaNs.
        # Keep x's layout: selecting rows changes summation order for F-order inputs.
        # An empty symbol axis retains nanmax/nanmin's existing ValueError.
        if valid_rows.any() or (n == 0 and func in {"highest", "lowest"}):
            x[~valid_rows] = 0.0
            if func == "avg":
                raw = np.nanmean(x, axis=1, keepdims=True)
            elif func == "sum":
                raw = np.nansum(x, axis=1, keepdims=True)
            elif func == "count":
                raw = np.isfinite(x).sum(axis=1, keepdims=True).astype(np.float64)
            elif func == "std":
                raw = np.nanstd(x, axis=1, keepdims=True)
            elif func == "highest":
                raw = np.nanmax(x, axis=1, keepdims=True)
            elif func == "lowest":
                raw = np.nanmin(x, axis=1, keepdims=True)
            else:
                raw = np.nanmedian(x, axis=1, keepdims=True)
            raw[~valid_rows] = np.nan
        return np.broadcast_to(raw, (d, n)).copy()

    if func == "percentile":
        out = np.full((d, n), np.nan, dtype=np.float64)
        for i in range(d):
            row = x[i]
            if np.isfinite(row).any():
                out[i] = float(np.nanpercentile(row, float(p)))
        return out

    if func == "zscore":
        if d == 0:
            return np.empty((0, n), dtype=np.float64)
        mu = np.nanmean(x, axis=1, keepdims=True)
        sd = np.nanstd(x, axis=1, keepdims=True)
        result = (inner_2d - mu) / np.where(sd > 0, sd, np.nan)
        zero_sd = (sd == 0) & np.isfinite(x).any(axis=1, keepdims=True)
        result = np.where(zero_sd & filt, 0.0, result)
        result = np.where(filt, result, np.nan)
        return result

    if func == "rank":
        out = np.full((d, n), np.nan, dtype=np.float64)
        for i in range(d):
            out[i] = rank_row(x[i], mode=mode, symbols=symbols)
        return out

    if func in {"denserank", "rtdenserank"}:
        out = np.full((d, n), np.nan, dtype=np.float64)
        for i in range(d):
            out[i] = compute_cross_sectional(func, x[i], None, mode, symbols)
        return out

    if func in {"pctrank", "rtpctrank"}:
        out = np.full((d, n), np.nan, dtype=np.float64)
        for i in range(d):
            out[i] = compute_cross_sectional(func, x[i], None, mode, symbols)
        return out

    raise ValueError(f"unsupported cross-sectional op: {op}")


def _resolve_func_to_indicator(
    func_name: str,
    args: list[Expr],
    available_keys: set[str],
) -> str | None:
    name = ast_to_indicator_name(func_name, args)
    return name if name in available_keys else None


def indicator_source_problem(func_name: str, args: tuple[Expr, ...] | list[Expr]) -> str | None:
    """Why ``Name(series, count)`` cannot run when the series is the problem, else None.

    The call is an indicator the run only reads from a prepared matrix: it has no
    prepared name for this series (``ast_to_indicator_name``), no single-series
    post-process (``postprocess_signature``) and no vectorized function, while the same
    call on C has a prepared name, so the count is fine and the series is not. Shared by
    ``photontest -check`` and the run so both refuse the same calls with the same words.
    """
    low = str(func_name).lower()
    if (len(args) != 2 or not isinstance(args[1], Number) or low not in _KNOWN_INDICATOR_FUNCS
            or low in _VEC_FUNCTIONS
            or low in {"sum", "avg"} or postprocess_signature(low, tuple(args)) is not None
            or ast_to_indicator_name(low, list(args)) is not None):
        return None
    fields = [base for base in ("C", "O", "H", "L", "V")
              if ast_to_indicator_name(low, [Variable(base), args[1]]) is not None]
    if not fields:
        return None  # a count problem, not a series problem
    series = ast_to_string(args[0])
    if isinstance(args[0], BinOp):
        series = series[1:-1]  # drop the outer parentheses ast_to_string adds
    message = (f"{low.capitalize()}() takes a bare price field ({', '.join(fields)}) as its series, "
               f"not {series}")
    if low == "median":
        message += "; PercentRankN(50, x, n) is the median of any series x"
    return message


def _ast_is_vectorizable(node: Expr) -> bool:
    """True if the expression can be evaluated without a bar-index loop."""
    match node:
        case Offset(inner, n):
            return _ast_is_vectorizable(inner) and _ast_is_vectorizable(n)
        case FuncCall(name, args):
            low = str(name).lower()
            if low in _NON_VECTORIZABLE_FUNCS:
                return False
            if low in _UNIVERSE_CORREL_FUNCS:
                return all(_ast_is_vectorizable(arg) for arg in args)
            if low == "round" and len(args) == 2 and not isinstance(args[1], Number):
                return False
            if low in _KNOWN_INDICATOR_FUNCS:
                return all(_ast_is_vectorizable(arg) for arg in args)
            if low not in _CALL_VEC_FUNCS:
                return False
            return all(_ast_is_vectorizable(arg) for arg in args)
        case CrossAgg(op, args):
            low = str(op).lstrip("#").lower()
            if low not in _KNOWN_CROSS_AGGS:
                return False
            return all(_ast_is_vectorizable(arg) for arg in args)
        case BinOp(_, left, right) | Compare(_, left, right):
            return _ast_is_vectorizable(left) and _ast_is_vectorizable(right)
        case UnaryOp(_, operand):
            return _ast_is_vectorizable(operand)
        case String() | Number() | Variable():
            return True
    return False


def _percentile_p_node(args: tuple[Expr, ...]) -> Expr | None:
    """Return the percentile parameter node from CrossAgg args.

    Convention: ``#percentile(expr, p)`` (2 args) or
    ``#percentile(expr, filter, p)`` (3 args).
    """
    if len(args) == 2:
        return args[1]
    if len(args) >= 3:
        return args[2]
    return None


def _iter_percentile_param_nodes(node: Expr) -> list[Expr]:
    out: list[Expr] = []

    def _walk(cur: Expr) -> None:
        match cur:
            case CrossAgg(op, args):
                if str(op).lstrip("#").lower() == "percentile":
                    p_node = _percentile_p_node(args)
                    if p_node is not None:
                        out.append(p_node)
                for arg in args:
                    _walk(arg)
            case FuncCall(_, args):
                for arg in args:
                    _walk(arg)
            case Offset(inner, n):
                _walk(inner)
                _walk(n)
            case BinOp(_, left, right) | Compare(_, left, right):
                _walk(left)
                _walk(right)
            case UnaryOp(_, operand):
                _walk(operand)
            case String() | Number() | Variable():
                return

    _walk(node)
    return out


def _constant_matrix_value(values: Any) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ExpressionError("percentile p must be a constant")
    first = float(arr.flat[0])
    if not np.isfinite(first):
        raise ExpressionError("percentile p must be a finite constant")
    if not any(arr.strides):
        return first
    if not np.allclose(arr, first, equal_nan=True):
        raise ExpressionError("percentile p must be a constant")
    return first


def _validate_percentile_constants(
    ast: Expr,
    matrices: dict[str, Any],
    *,
    symbols: list[str] | None,
    rank_mode: str,
    dtype: Any,
) -> None:
    for p_node in _iter_percentile_param_nodes(ast):
        if isinstance(p_node, Number):
            continue
        p_vals = _eval_library_expr(
            "",
            matrices,
            symbols=symbols,
            rank_mode=rank_mode,
            pre_parsed=p_node,
            dtype=np.float64,
        )
        _constant_matrix_value(p_vals)


def _eval_vectorized(
    ast: Expr,
    matrices: dict[str, Any],
    *,
    symbols: list[str] | None,
    rank_mode: str,
    dtype: Any,
    realtest_nan_if_condition: bool = False,
    use_available_bars: bool = False,
    library_item: bool = False,
) -> np.ndarray:
    """Full-matrix vectorized evaluation for offset-free expressions."""
    d, n = _infer_shape(matrices)
    np_dtype = np.dtype(dtype)
    all_data = {
        k: v for k, v in matrices.items() if isinstance(v, np.ndarray) and v.ndim == 2
    }
    default_filter = _default_filter_matrix(matrices)
    own = own_rows_of(all_data.get("C"))

    def _eval(node: Expr) -> np.ndarray:
        match node:
            case Number(v):
                return np.broadcast_to(np.asarray(v, dtype=np_dtype), (d, n))
            case Variable(name):
                low_name = str(name).lower()
                if low_name in _SPECIAL_VEC:
                    return np.broadcast_to(np.asarray(_SPECIAL_VEC[low_name], dtype=np_dtype), (d, n))
                if low_name == "true":
                    return np.broadcast_to(np.asarray(True, dtype=bool), (d, n))
                if low_name == "false":
                    return np.broadcast_to(np.asarray(False, dtype=bool), (d, n))
                return _get_matrix(str(name), all_data)
            case BinOp(op, left, right):
                return _VEC_BINOPS[op](_eval(left), _eval(right))
            case Compare(op, left, right):
                return _VEC_COMPOPS[op](_eval(left), _eval(right))
            case UnaryOp("-", operand):
                return vec_negate(_eval(operand))
            case UnaryOp("+", operand):
                return _eval(operand)
            case UnaryOp("~", operand):
                return vec_not(_eval(operand))
            case Offset(inner, n_expr):
                # Per-cell counts, truncated like int(); a NaN count reads missing.
                steps = np.trunc(np.asarray(_eval(n_expr), dtype=np.float64))
                known = np.isfinite(steps)
                if np.any(steps[known] < 0):
                    raise ExpressionError(
                        "Offset access does not support negative lookahead"
                    )
                inner_vals = np.asarray(_eval(inner))
                # History before the first bar is missing for Boolean values too
                # (as in eval_row/eval_scalar), so the result widens to float.
                out_dtype = np_dtype if np_dtype.kind == "f" else np.dtype(np.float64)
                if steps.size and known.all() and (steps == steps.flat[0]).all():
                    n_val = int(steps.flat[0])
                    if n_val == 0:
                        return inner_vals
                    out = np.full(inner_vals.shape, np.nan, dtype=out_dtype)
                    if n_val < inner_vals.shape[0]:
                        out[n_val:] = inner_vals[:-n_val]
                    return out if own is None else own_lag(out, inner_vals, own, n_val)
                shape = np.broadcast_shapes(inner_vals.shape, steps.shape)
                rows = np.arange(shape[0], dtype=np.float64).reshape((-1,) + (1,) * (len(shape) - 1))
                rows = rows - np.broadcast_to(steps, shape)
                valid = np.isfinite(rows) & (rows >= 0)
                picked = np.take_along_axis(
                    np.broadcast_to(inner_vals, shape), np.where(valid, rows, 0).astype(np.intp), axis=0
                )
                result = np.where(valid, picked, np.nan).astype(out_dtype, copy=False)
                if own is None:
                    return result
                return own_lag_counts(np.array(result), np.broadcast_to(inner_vals, shape), own,
                                      np.broadcast_to(steps, shape))
            case FuncCall(name, args):
                low = str(name).lower()
                ind = _resolve_func_to_indicator(low, list(args), set(all_data.keys()))
                if ind is not None:
                    return _get_matrix(ind, all_data)
                if low in REALTEST_WINDOW_FUNCTIONS:
                    inner, params = postprocess_signature(low, args)
                    return apply_post_process(
                        low, _eval(inner), *(_eval(p) if isinstance(p, Expr) else p for p in params),
                        dtype=np_dtype, use_available_bars=use_available_bars,
                    )
                if low in {"rt_ma", "rt_sum"} and len(args) == 2:
                    # Imported rolling functions use the referenced symbol's
                    # physical closes, just like prepared Data/strategy MA.
                    return apply_post_process(
                        low, _eval(args[0]), _constant_matrix_value(_eval(args[1])),
                        _get_matrix("C", all_data), dtype=np_dtype,
                        use_available_bars=use_available_bars,
                    )
                if low in _UNIVERSE_CORREL_FUNCS:
                    if not 3 <= len(args) <= 5:
                        raise ExpressionError(
                            f"{name}() requires filter, expr, count[, spearman[, log]]"
                        )
                    eval_args = [_eval(arg) for arg in args]
                    window = int(_constant_matrix_value(eval_args[2]))
                    use_spearman = (
                        bool(_constant_matrix_value(eval_args[3]))
                        if len(eval_args) >= 4
                        else False
                    )
                    log_individual = (
                        bool(_constant_matrix_value(eval_args[4]))
                        if len(eval_args) >= 5
                        else False
                    )
                    if log_individual:
                        raise ExpressionError(
                            f"{name}(..., log=1) is not supported because Photon has no "
                            "equivalent per-evaluation correlation log"
                        )
                    return _eval_universe_correlation_2d(
                        low,
                        eval_args[0],
                        eval_args[1],
                        window,
                        spearman=use_spearman,
                    )
                if realtest_nan_if_condition and low == "if":
                    if len(args) < 3:
                        raise ExpressionError(
                            f"if() requires 3 arguments, got {len(args)}"
                        )
                    return nan_if(
                        nan_if_condition(args[0], _eval), _eval(args[1]), _eval(args[2]),
                        np_dtype,
                    )
                problem = indicator_source_problem(name, args)
                if problem is not None:
                    raise ExpressionError(problem)
                eval_args = [_eval(arg) for arg in args]
                # ALC-03: in a Library item a computed Sum/Avg count follows UseAvailableBars,
                # as a literal count does there; elsewhere both keep the available-bars rule.
                computed_count = (
                    library_item and low in {"sum", "avg"} and len(args) == 2
                    and not isinstance(args[1], Number)
                )
                return _call_vec_func(
                    low, eval_args,
                    use_available_bars=use_available_bars if computed_count else True,
                )
            case CrossAgg(func, args):
                func_low = str(func).lstrip("#").lower()
                if func_low in _GROUP_CROSS_AGGS:
                    if len(args) != 1 or not isinstance(args[0], CrossAgg):
                        raise ExpressionError(
                            f"#{func_low}() requires a nested primary cross-sectional function"
                        )
                    nested = args[0]
                    nested_func = str(nested.func).lstrip("#").lower()
                    nested_eval_args = [_eval(arg) for arg in nested.args]
                    inner_2d = nested_eval_args[0]
                    is_pctile = nested_func == "percentile"
                    if is_pctile and len(nested_eval_args) == 2:
                        filter_2d = default_filter
                        p_val = _constant_matrix_value(nested_eval_args[1])
                    else:
                        filter_2d = (
                            nested_eval_args[1]
                            if len(nested_eval_args) > 1
                            else default_filter
                        )
                        p_val = None
                        if len(nested_eval_args) > 2:
                            p_val = _constant_matrix_value(nested_eval_args[2])
                    group_2d = _group_matrix_for_name(all_data, func_low)
                    if group_2d is None:
                        raise ExpressionError(
                            f"#{func_low}() requires a matching {func_low[2:]} grouping matrix in the base data"
                        )
                    return _eval_cross_sectional_2d(
                        nested_func,
                        inner_2d,
                        filter_2d,
                        mode=rank_mode,
                        symbols=symbols,
                        p=p_val,
                        group_2d=group_2d,
                    )
                eval_args = [_eval(arg) for arg in args]
                inner_2d = eval_args[0]
                is_pctile = func_low == "percentile"
                if is_pctile and len(eval_args) == 2:
                    # #percentile(expr, p) — no filter, second arg is percentile
                    filter_2d = default_filter
                    p_val = _constant_matrix_value(eval_args[1])
                else:
                    filter_2d = eval_args[1] if len(eval_args) > 1 else default_filter
                    p_val = None
                    if len(eval_args) > 2:
                        p_val = _constant_matrix_value(eval_args[2])
                return _eval_cross_sectional_2d(
                    func_low,
                    inner_2d,
                    filter_2d,
                    mode=rank_mode,
                    symbols=symbols,
                    p=p_val,
                )
        raise ExpressionError(f"Unexpected AST node: {node!r}")

    result = _eval(ast)
    if not any(result.strides) and not result.flags.writeable:
        result = result.copy()
    if result.dtype == bool:
        return result.astype(bool, copy=False)
    return np.asarray(result, dtype=np_dtype)


def eval_vectorized_static_ast(
    ast: Expr,
    matrices: dict[str, Any],
    *,
    symbols: list[str] | None = None,
    rank_mode: str = "default",
    dtype: Any = np.float64,
    use_available_bars: bool = False,
) -> np.ndarray | None:
    """Evaluate a static AST with the full-matrix vectorized path when supported."""

    if not _ast_is_vectorizable(ast):
        return None
    return _eval_vectorized(
        ast, matrices, symbols=symbols, rank_mode=rank_mode, dtype=dtype,
        use_available_bars=use_available_bars,
    )


def compute_cross_sectional(
    op: str,
    base_row: Any,
    filter_row: Any | None = None,
    mode: str = "default",
    symbols: list[str] | None = None,
    *,
    p: float | Any | None = None,
) -> np.ndarray:
    func = str(op).lstrip("#").lower()
    x0 = np.asarray(base_row, dtype=np.float64)
    if x0.ndim != 1:
        raise ValueError("cross-sectional ops expect per-bar vectors (N,)")

    if filter_row is None:
        filt = np.isfinite(x0)
    else:
        filt = _filter_mask(filter_row) & np.isfinite(x0)
    x = np.where(filt, x0, np.nan)
    n = x.shape[0]

    if func == "rank":
        return rank_row(x, mode=mode, symbols=symbols)

    if func in {"denserank", "rtdenserank"}:
        out = np.full(n, np.nan, dtype=np.float64)
        idx = np.where(np.isfinite(x))[0]
        if len(idx) == 0:
            return out
        direction = -1.0 if func == "rtdenserank" else 1.0
        sorted_idx = idx[np.argsort(direction * x[idx], kind="mergesort")]
        dense_rank = 1.0
        prev_value: float | None = None
        for col_idx in sorted_idx:
            value = float(x[col_idx])
            if prev_value is None or value != prev_value:
                if prev_value is not None:
                    dense_rank += 1.0
                prev_value = value
            out[col_idx] = dense_rank
        return out

    if func in {"pctrank", "rtpctrank"}:
        out = np.full(n, np.nan, dtype=np.float64)
        idx = np.where(np.isfinite(x))[0]
        if len(idx) == 0:
            return out
        if func == "rtpctrank":
            ranks = rank_row(x, mode="realtest", symbols=symbols)
            out[idx] = 100.0 if len(idx) == 1 else 100.0 * (len(idx) - ranks[idx]) / (len(idx) - 1)
            return out
        order = idx[np.argsort(x[idx], kind="mergesort")]
        k = len(order)
        ranks = np.empty(k, dtype=np.float64)
        i = 0
        while i < k:
            j = i + 1
            while j < k and x[order[j]] == x[order[i]]:
                j += 1
            avg_rank = 0.5 * ((i + 1) + j)
            ranks[i:j] = avg_rank
            i = j
        out[order] = (ranks / float(k)) * 100.0
        return out

    if func in {
        "avg",
        "sum",
        "count",
        "std",
        "median",
        "highest",
        "lowest",
        "percentile",
    }:
        if not np.isfinite(x).any():
            val = float("nan")
        elif func == "avg":
            val = float(np.nanmean(x))
        elif func == "sum":
            val = float(np.nansum(x))
        elif func == "count":
            val = float(np.isfinite(x).sum())
        elif func == "std":
            val = float(np.nanstd(x))
        elif func == "median":
            val = float(np.nanmedian(x))
        elif func == "highest":
            val = float(np.nanmax(x))
        elif func == "lowest":
            val = float(np.nanmin(x))
        else:
            pp = _as_float_scalar(p)
            if pp is None:
                raise ValueError("percentile requires p")
            val = float(np.nanpercentile(x, float(pp)))
        return np.full(n, val, dtype=np.float64)

    if func == "zscore":
        if not np.isfinite(x).any():
            return np.full(n, np.nan, dtype=np.float64)
        mu = float(np.nanmean(x))
        sd = float(np.nanstd(x))
        if not np.isfinite(sd) or sd == 0.0:
            out = np.full(n, np.nan, dtype=np.float64)
            out[filt] = 0.0
            return out
        out = (x0 - mu) / sd
        out[~filt] = np.nan
        return out.astype(np.float64, copy=False)

    raise ValueError(f"unsupported cross-sectional op: {op}")


def _default_filter(filter_row: Any | None, row_data: dict[str, Any]) -> Any | None:
    if filter_row is not None:
        return filter_row
    uni = row_data.get("is_in_universe")
    return uni if isinstance(uni, np.ndarray) else None


def _infer_shape(matrices: dict[str, Any]) -> tuple[int, int]:
    for value in matrices.values():
        if isinstance(value, np.ndarray) and value.ndim == 2:
            return int(value.shape[0]), int(value.shape[1])
    raise ValueError("base_matrices must contain at least one (D,N) ndarray")


def _cross_agg_dispatch(
    func: str,
    args: list,
    row_data: dict[str, Any],
    rank_mode: str,
    symbols: list[str] | None,
) -> np.ndarray:
    """Dispatch cross-sectional aggregation with correct arg layout.

    ``#percentile`` accepts both ``(expr, p)`` and ``(expr, filter, p)``.
    All other cross-aggs use ``(expr)`` or ``(expr, filter)``.
    """
    is_pctile = str(func).lstrip("#").lower() == "percentile"
    if is_pctile and len(args) == 2:
        # #percentile(expr, p) — second arg is percentile, not filter
        return compute_cross_sectional(
            func,
            args[0],
            filter_row=_default_filter(None, row_data),
            mode=rank_mode,
            symbols=symbols,
            p=args[1],
        )
    return compute_cross_sectional(
        func,
        args[0],
        filter_row=_default_filter(args[1] if len(args) > 1 else None, row_data),
        mode=rank_mode,
        symbols=symbols,
        p=(args[2] if len(args) > 2 else None),
    )


def _make_row_context(
    row_data: dict[str, Any],
    *,
    bar: int,
    all_data: dict[str, Any],
    symbols: list[str] | None,
    rank_mode: str,
    dtype: np.dtype,
    ci_map: dict[str, str] | None = None,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
    realtest_nan_if_condition: bool = False,
) -> RowContext:
    ctx = RowContext(
        data=row_data,
        bar=bar,
        all_data=all_data,
        cross_agg_handler=lambda func, args, _rd=row_data: _cross_agg_dispatch(
            func,
            args,
            _rd,
            rank_mode,
            symbols,
        ),
        symbols=symbols,
        dtype=dtype,
        use_available_bars=use_available_bars,
        roc_use_available_bars=roc_use_available_bars,
        realtest_nan_if_condition=realtest_nan_if_condition,
        own_rows=own_rows_of(all_data.get("C")),
    )
    if ci_map is not None:
        ctx._ci_map = ci_map
    return ctx


def _eval_library_expr(
    expr: str,
    matrices: dict[str, Any],
    *,
    symbols: list[str] | None,
    rank_mode: str,
    pre_parsed: Expr | None = None,
    allow_vectorized: bool = True,
    dtype: Any = np.float64,
    realtest_nan_if_condition: bool = False,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
    library_item: bool = False,
) -> np.ndarray:
    """Evaluate a library expression over matrices.

    Invariant: ``matrices`` must contain at least one 2D ``(D, N)`` array so
    shape inference succeeds. When the AST is offset-free and otherwise safe,
    a vectorized full-matrix path is used; otherwise evaluation falls back to
    the existing bar loop.
    """
    ast = pre_parsed if pre_parsed is not None else parse_expression(expr)
    matrices = _dense_referenced_clock_rows(ast, matrices)
    _validate_percentile_constants(
        ast, matrices, symbols=symbols, rank_mode=rank_mode, dtype=dtype
    )
    if allow_vectorized and _ast_is_vectorizable(ast):
        return _eval_vectorized(
            ast,
            matrices,
            symbols=symbols,
            rank_mode=rank_mode,
            dtype=dtype,
            realtest_nan_if_condition=realtest_nan_if_condition,
            use_available_bars=use_available_bars,
            library_item=library_item,
        )
    d, n = _infer_shape(matrices)
    np_dtype = np.dtype(dtype)
    out: np.ndarray | None = None
    all_data = {
        k: v for k, v in matrices.items() if isinstance(v, np.ndarray) and v.ndim == 2
    }
    ci_map = {k.lower(): k for k in matrices}
    for bar in range(d):
        row_data = {
            k: (v[bar] if (isinstance(v, np.ndarray) and v.ndim == 2) else v)
            for k, v in matrices.items()
        }
        ctx = _make_row_context(
            row_data,
            bar=bar,
            all_data=all_data,
            symbols=symbols,
            rank_mode=rank_mode,
            dtype=np_dtype,
            ci_map=ci_map,
            use_available_bars=use_available_bars,
            roc_use_available_bars=roc_use_available_bars,
            realtest_nan_if_condition=realtest_nan_if_condition,
        )
        row_result = np.asarray(eval_row(ast, ctx))
        if out is None:
            out_dtype = bool if row_result.dtype == bool else np_dtype
            out = np.empty((d, n), dtype=out_dtype)
        elif out.dtype == bool and row_result.dtype != bool:
            widened = np.empty((d, n), dtype=np_dtype)
            widened[:bar] = out[:bar].astype(np_dtype, copy=False)
            out = widened
        out[bar] = row_result.astype(out.dtype, copy=False)
    return out if out is not None else np.empty((d, n), dtype=np_dtype)


def _dense_referenced_clock_rows(
    ast: Expr, matrices: dict[str, Any]
) -> dict[str, Any]:
    """Expand only compact inputs used by a dense library expression."""
    from photontest.engine.strategy_clock import ClockRows

    referenced = {node.name.lower() for node in walk(ast) if isinstance(node, Variable)}
    if any(isinstance(node, CrossAgg) and str(node.func).lstrip("#").lower() == "bylistnum"
           for node in walk(ast)):
        from photontest.realtest_normalize import CROSS_GROUP_COLUMNS
        referenced.update(CROSS_GROUP_COLUMNS["bylistnum"])
    if not referenced or not any(
        isinstance(value, ClockRows) and name.lower() in referenced
        for name, value in matrices.items()
    ):
        return matrices
    return {
        name: value.dense()
        if isinstance(value, ClockRows) and name.lower() in referenced else value
        for name, value in matrices.items()
    }


def _eval_full_matrix(
    ast: Expr,
    matrices: dict[str, Any],
    *,
    symbols: list[str] | None,
    rank_mode: str,
    dtype: Any,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
) -> np.ndarray:
    return _eval_library_expr(
        "", matrices, symbols=symbols, rank_mode=rank_mode, pre_parsed=ast, dtype=dtype,
        use_available_bars=use_available_bars,
        roc_use_available_bars=roc_use_available_bars,
    )


def _resolve_postprocess_param(
    param: Any,
    *,
    matrices: dict[str, Any],
    symbols: list[str] | None,
    rank_mode: str,
    dtype: Any,
    roc_use_available_bars: bool = False,
) -> Any:
    if not isinstance(param, Expr):
        return param
    if isinstance(param, Variable):
        vname = str(param.name)
        matrix = matrices.get(vname)
        if matrix is None:
            matrix = matrices.get(vname.lower())
        if matrix is None:
            ci = {k.lower(): k for k in matrices}
            actual = ci.get(vname.lower())
            if actual is not None:
                matrix = matrices[actual]
        if matrix is not None:
            return matrix
    return _eval_full_matrix(
        param, matrices, symbols=symbols, rank_mode=rank_mode, dtype=dtype,
        roc_use_available_bars=roc_use_available_bars,
    )


def _rank_input_alias_needs_full_window(
    ast: Expr,
    classifications_by_lower: Mapping[str, str],
    sources_by_lower: Mapping[str, Expr],
) -> bool:
    def _source_needs_full_window(name_low: str, stack: tuple[str, ...]) -> bool:
        if classifications_by_lower.get(name_low) == "post_process":
            return True
        if name_low in stack:
            return False
        source = sources_by_lower.get(name_low)
        if source is None:
            return False
        return _expr_can_materialize_full_window(source, (*stack, name_low))

    def _expr_can_materialize_full_window(node: Expr, stack: tuple[str, ...]) -> bool:
        match node:
            case FuncCall(name, args):
                if postprocess_signature(str(name).lower(), args) is not None:
                    return True
                return any(
                    _expr_can_materialize_full_window(arg, stack) for arg in args
                )
            case CrossAgg(_, args):
                return any(
                    _expr_can_materialize_full_window(arg, stack) for arg in args
                )
            case Offset(inner, n):
                return _expr_can_materialize_full_window(
                    inner, stack
                ) or _expr_can_materialize_full_window(n, stack)
            case BinOp(_, left, right) | Compare(_, left, right):
                return _expr_can_materialize_full_window(
                    left, stack
                ) or _expr_can_materialize_full_window(right, stack)
            case UnaryOp(_, operand):
                return _expr_can_materialize_full_window(operand, stack)
            case Variable(name):
                return _source_needs_full_window(str(name).lower(), stack)
            case String() | Number():
                return False
        return False

    def _walk(node: Expr) -> bool:
        match node:
            case CrossAgg(func, args):
                func_low = str(func).lstrip("#").lower()
                if func_low in {
                    "rank", "denserank", "pctrank", "rtdenserank", "rtpctrank"
                } and args:
                    first = args[0]
                    if isinstance(first, Variable) and _source_needs_full_window(
                        str(first.name).lower(), ()
                    ):
                        return True
                return any(_walk(arg) for arg in args)
            case FuncCall(_, args):
                return any(_walk(arg) for arg in args)
            case Offset(inner, n):
                return _walk(inner) or _walk(n)
            case BinOp(_, left, right) | Compare(_, left, right):
                return _walk(left) or _walk(right)
            case UnaryOp(_, operand):
                return _walk(operand)
            case String() | Number() | Variable():
                return False
        return False

    return _walk(ast)


def _rewrite_post_process_ast(
    node: Expr,
    *,
    matrices: dict[str, Any],
    symbols: list[str] | None,
    rank_mode: str,
    use_available_bars: bool,
    roc_use_available_bars: bool = False,
    rank_inputs_require_full_window: bool,
    rank_input_sources: Mapping[str, Expr],
    rank_input_classifications: Mapping[str, str],
    rank_input_shadow_cache: dict[str, str],
    rank_input_context: bool,
    rank_input_stack: tuple[str, ...],
    dtype: Any,
    counter: list[int],
) -> Expr:
    match node:
        case FuncCall(name, args):
            low = str(name).lower()
            if low == "extern" and len(args) >= 1:
                rebuilt = [args[0]]
                rebuilt.extend(
                    _rewrite_post_process_ast(
                        arg,
                        matrices=matrices,
                        symbols=symbols,
                        rank_mode=rank_mode,
                        use_available_bars=use_available_bars,
                        roc_use_available_bars=roc_use_available_bars,
                        rank_inputs_require_full_window=rank_inputs_require_full_window,
                        rank_input_sources=rank_input_sources,
                        rank_input_classifications=rank_input_classifications,
                        rank_input_shadow_cache=rank_input_shadow_cache,
                        rank_input_context=rank_input_context,
                        rank_input_stack=rank_input_stack,
                        dtype=dtype,
                        counter=counter,
                    )
                    for arg in args[1:]
                )
                return FuncCall(str(name), tuple(rebuilt))

            rewritten_args = tuple(
                _rewrite_post_process_ast(
                    arg,
                    matrices=matrices,
                    symbols=symbols,
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=rank_inputs_require_full_window,
                    rank_input_sources=rank_input_sources,
                    rank_input_classifications=rank_input_classifications,
                    rank_input_shadow_cache=rank_input_shadow_cache,
                    rank_input_context=rank_input_context,
                    rank_input_stack=rank_input_stack,
                    dtype=dtype,
                    counter=counter,
                )
                for arg in args
            )

            force_full_window_post_process = (
                rank_input_context
                and not use_available_bars
                and postprocess_signature(low, rewritten_args) is not None
            )
            strict_window_post_process = (
                not use_available_bars
                and _func_needs_strict_post_process(low, rewritten_args)
            )
            if (
                force_full_window_post_process
                or strict_window_post_process
                or _func_requires_post_process(low, rewritten_args)
            ):
                sig = postprocess_signature(low, rewritten_args)
                if sig is None:
                    return FuncCall(str(name), rewritten_args)
                inner_expr, params = sig
                # Fast path: if inner expr is a simple variable already in
                # matrices, use it directly instead of re-evaluating bar-by-bar.
                inner_matrix = None
                if isinstance(inner_expr, Variable):
                    vname = str(inner_expr.name)
                    inner_matrix = matrices.get(vname)
                    if inner_matrix is None:
                        inner_matrix = matrices.get(vname.lower())
                    if inner_matrix is None:
                        ci = {k.lower(): k for k in matrices}
                        actual = ci.get(vname.lower())
                        if actual is not None:
                            inner_matrix = matrices[actual]
                if inner_matrix is None:
                    inner_matrix = _eval_full_matrix(
                        inner_expr,
                        matrices,
                        symbols=symbols,
                        rank_mode=rank_mode,
                        dtype=dtype,
                        roc_use_available_bars=roc_use_available_bars,
                    )
                resolved_params = tuple(
                    _resolve_postprocess_param(
                        param,
                        matrices=matrices,
                        symbols=symbols,
                        rank_mode=rank_mode,
                        dtype=dtype,
                        roc_use_available_bars=roc_use_available_bars,
                    )
                    for param in params
                )
                synth_name = f"__post_{counter[0]}"
                counter[0] += 1
                matrices[synth_name] = apply_post_process(
                    low,
                    inner_matrix,
                    *resolved_params,
                    dtype=dtype,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    own=own_rows_of(matrices.get("C")),
                )
                return Variable(synth_name)
            return FuncCall(str(name), rewritten_args)
        case Offset(inner, n):
            return Offset(
                _rewrite_post_process_ast(
                    inner,
                    matrices=matrices,
                    symbols=symbols,
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=rank_inputs_require_full_window,
                    rank_input_sources=rank_input_sources,
                    rank_input_classifications=rank_input_classifications,
                    rank_input_shadow_cache=rank_input_shadow_cache,
                    rank_input_context=rank_input_context,
                    rank_input_stack=rank_input_stack,
                    dtype=dtype,
                    counter=counter,
                ),
                _rewrite_post_process_ast(
                    n,
                    matrices=matrices,
                    symbols=symbols,
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=rank_inputs_require_full_window,
                    rank_input_sources=rank_input_sources,
                    rank_input_classifications=rank_input_classifications,
                    rank_input_shadow_cache=rank_input_shadow_cache,
                    rank_input_context=rank_input_context,
                    rank_input_stack=rank_input_stack,
                    dtype=dtype,
                    counter=counter,
                ),
            )
        case BinOp(op, left, right):
            return BinOp(
                op,
                _rewrite_post_process_ast(
                    left,
                    matrices=matrices,
                    symbols=symbols,
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=rank_inputs_require_full_window,
                    rank_input_sources=rank_input_sources,
                    rank_input_classifications=rank_input_classifications,
                    rank_input_shadow_cache=rank_input_shadow_cache,
                    rank_input_context=rank_input_context,
                    rank_input_stack=rank_input_stack,
                    dtype=dtype,
                    counter=counter,
                ),
                _rewrite_post_process_ast(
                    right,
                    matrices=matrices,
                    symbols=symbols,
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=rank_inputs_require_full_window,
                    rank_input_sources=rank_input_sources,
                    rank_input_classifications=rank_input_classifications,
                    rank_input_shadow_cache=rank_input_shadow_cache,
                    rank_input_context=rank_input_context,
                    rank_input_stack=rank_input_stack,
                    dtype=dtype,
                    counter=counter,
                ),
            )
        case Compare(op, left, right):
            return Compare(
                op,
                _rewrite_post_process_ast(
                    left,
                    matrices=matrices,
                    symbols=symbols,
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=rank_inputs_require_full_window,
                    rank_input_sources=rank_input_sources,
                    rank_input_classifications=rank_input_classifications,
                    rank_input_shadow_cache=rank_input_shadow_cache,
                    rank_input_context=rank_input_context,
                    rank_input_stack=rank_input_stack,
                    dtype=dtype,
                    counter=counter,
                ),
                _rewrite_post_process_ast(
                    right,
                    matrices=matrices,
                    symbols=symbols,
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=rank_inputs_require_full_window,
                    rank_input_sources=rank_input_sources,
                    rank_input_classifications=rank_input_classifications,
                    rank_input_shadow_cache=rank_input_shadow_cache,
                    rank_input_context=rank_input_context,
                    rank_input_stack=rank_input_stack,
                    dtype=dtype,
                    counter=counter,
                ),
            )
        case UnaryOp(op, operand):
            return UnaryOp(
                op,
                _rewrite_post_process_ast(
                    operand,
                    matrices=matrices,
                    symbols=symbols,
                    rank_mode=rank_mode,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=rank_inputs_require_full_window,
                    rank_input_sources=rank_input_sources,
                    rank_input_classifications=rank_input_classifications,
                    rank_input_shadow_cache=rank_input_shadow_cache,
                    rank_input_context=rank_input_context,
                    rank_input_stack=rank_input_stack,
                    dtype=dtype,
                    counter=counter,
                ),
            )
        case CrossAgg(func, args):
            func_low = str(func).lstrip("#").lower()
            rank_input_full_window = rank_inputs_require_full_window and func_low in {
                "rank",
                "denserank",
                "pctrank",
                "rtdenserank",
                "rtpctrank",
            }
            return CrossAgg(
                str(func),
                tuple(
                    _rewrite_post_process_ast(
                        arg,
                        matrices=matrices,
                        symbols=symbols,
                        rank_mode=rank_mode,
                        use_available_bars=(
                            False
                            if rank_input_full_window and idx == 0
                            else use_available_bars
                        ),
                        roc_use_available_bars=(
                            False
                            if rank_input_full_window and idx == 0
                            else roc_use_available_bars
                        ),
                        rank_inputs_require_full_window=rank_inputs_require_full_window,
                        rank_input_sources=rank_input_sources,
                        rank_input_classifications=rank_input_classifications,
                        rank_input_shadow_cache=rank_input_shadow_cache,
                        rank_input_context=rank_input_full_window and idx == 0,
                        rank_input_stack=rank_input_stack,
                        dtype=dtype,
                        counter=counter,
                    )
                    for idx, arg in enumerate(args)
                ),
            )
        case Variable(name):
            name_low = str(name).lower()
            if not rank_input_context:
                return node
            source_ast = rank_input_sources.get(name_low)
            if source_ast is None:
                return node
            cached = rank_input_shadow_cache.get(name_low)
            if cached is not None:
                return Variable(cached)
            if name_low in rank_input_stack:
                cycle = " -> ".join([*rank_input_stack, name_low])
                raise ValueError(f"Rank input alias cycle detected: {cycle}")
            synth_name = f"__rank_input_{counter[0]}"
            counter[0] += 1
            rank_input_shadow_cache[name_low] = synth_name
            rewritten = _rewrite_post_process_ast(
                source_ast,
                matrices=matrices,
                symbols=symbols,
                rank_mode=rank_mode,
                use_available_bars=False,
                roc_use_available_bars=False,
                rank_inputs_require_full_window=rank_inputs_require_full_window,
                rank_input_sources=rank_input_sources,
                rank_input_classifications=rank_input_classifications,
                rank_input_shadow_cache=rank_input_shadow_cache,
                rank_input_context=True,
                rank_input_stack=(*rank_input_stack, name_low),
                dtype=dtype,
                counter=counter,
            )
            matrices[synth_name] = _eval_library_expr(
                "",
                matrices,
                symbols=symbols,
                rank_mode=rank_mode,
                pre_parsed=rewritten,
                dtype=dtype,
                roc_use_available_bars=False,
            )
            return Variable(synth_name)
        case String() | Number():
            return node
    return node


def _eval_post_process_expr(
    ast: Expr,
    matrices: dict[str, Any],
    *,
    symbols: list[str] | None,
    rank_mode: str,
    use_available_bars: bool,
    roc_use_available_bars: bool = False,
    rank_inputs_require_full_window: bool,
    rank_input_sources: Mapping[str, Expr],
    rank_input_classifications: Mapping[str, str],
    dtype: Any,
    realtest_nan_if_condition: bool = False,
) -> np.ndarray:
    scratch = dict(matrices)
    rewritten = _rewrite_post_process_ast(
        ast,
        matrices=scratch,
        symbols=symbols,
        rank_mode=rank_mode,
        use_available_bars=use_available_bars,
        roc_use_available_bars=roc_use_available_bars,
        rank_inputs_require_full_window=rank_inputs_require_full_window,
        rank_input_sources=rank_input_sources,
        rank_input_classifications=rank_input_classifications,
        rank_input_shadow_cache={},
        rank_input_context=False,
        rank_input_stack=(),
        dtype=dtype,
        counter=[0],
    )
    return _eval_library_expr(
        "",
        scratch,
        symbols=symbols,
        rank_mode=rank_mode,
        pre_parsed=rewritten,
        dtype=dtype,
        use_available_bars=use_available_bars,
        roc_use_available_bars=roc_use_available_bars,
        realtest_nan_if_condition=realtest_nan_if_condition,
        library_item=True,
    )


def _eval_self_ref_expr(
    ast: Expr,
    name: str,
    matrices: dict[str, Any],
    *,
    symbols: list[str] | None,
    rank_mode: str,
    dtype: Any,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
    realtest_nan_if_condition: bool = False,
) -> np.ndarray:
    d, n = _infer_shape(matrices)
    np_dtype = np.dtype(dtype)
    out: np.ndarray | None = None
    placeholder = np.full((d, n), np.nan, dtype=np_dtype)
    matrices[name] = placeholder
    ci_map = {k.lower(): k for k in matrices}
    # Build all_data once; update the self-ref entry in-place when the
    # backing array is replaced (dtype widening).
    all_data = {
        k: v for k, v in matrices.items() if isinstance(v, np.ndarray) and v.ndim == 2
    }
    name_low = name.lower()
    for bar in range(d):
        row_data = {
            k: (v[bar] if (isinstance(v, np.ndarray) and v.ndim == 2) else v)
            for k, v in matrices.items()
        }
        ctx = _make_row_context(
            row_data,
            bar=bar,
            all_data=all_data,
            symbols=symbols,
            rank_mode=rank_mode,
            dtype=np_dtype,
            ci_map=ci_map,
            use_available_bars=use_available_bars,
            roc_use_available_bars=roc_use_available_bars,
            realtest_nan_if_condition=realtest_nan_if_condition,
        )
        row_result = np.asarray(eval_row(ast, ctx))
        if ctx.own_rows is not None:  # a gappy symbol's row without a bar produces no value
            no_bar = ctx.own_rows.columns[ctx.own_rows.pos[bar] < 0]
            if no_bar.size:
                row_result = np.array(row_result, dtype=np_dtype if row_result.dtype == bool else None)
                row_result[no_bar] = np.nan
        if out is None:
            out_dtype = bool if row_result.dtype == bool else np_dtype
            out = np.empty((d, n), dtype=out_dtype)
            if out.dtype == bool:
                out[:] = False
            else:
                out[:] = np.nan
            matrices[name] = out
            all_data[name] = out
            if name_low != name:
                all_data[name_low] = out
        elif out.dtype == bool and row_result.dtype != bool:
            widened = np.empty((d, n), dtype=np_dtype)
            widened[:bar] = out[:bar].astype(np_dtype, copy=False)
            widened[bar:] = np.nan
            out = widened
            matrices[name] = out
            all_data[name] = out
            if name_low != name:
                all_data[name_low] = out
        out[bar] = row_result.astype(out.dtype, copy=False)
    return out if out is not None else placeholder


def _constant_matrix_view(values: Any) -> Any:
    """Return a bitwise-constant 2D float64/bool matrix as a read-only zero-stride view.

    Library items that reduce to one value (for example a literal Data item) are
    otherwise retained as full matrices for the whole run. Consumers only read
    library matrices, so the view keeps every value and saves the storage.
    """
    if (
        not isinstance(values, np.ndarray)
        or values.ndim != 2
        or values.size == 0
        or values.dtype not in (np.dtype(np.float64), np.dtype(np.bool_))
        or not values.flags.c_contiguous
    ):
        return values
    bits = values.view(np.uint64 if values.dtype == np.float64 else np.uint8)
    first = bits[0, 0]
    if not (bits[0] == first).all() or not (bits[-1] == first).all() or not (bits == first).all():
        return values
    return np.broadcast_to(values[:1, :1].copy(), values.shape)


def resolve_library(
    library: dict[str, Any],
    base_matrices: dict[str, np.ndarray],
    symbols: list[str] | None = None,
    rank_mode: str = "default",
    *,
    parsed_asts: dict[str, Expr] | None = None,
    classifications: dict[str, str] | None = None,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
    rank_inputs_require_full_window: bool = False,
    realtest_nan_if_condition: bool = False,
    dtype: Any = np.float64,
) -> dict[str, np.ndarray]:
    _validate_library_keys(library)
    out: dict[str, Any] = dict(base_matrices)
    d, n = _infer_shape(out)
    exprs = {k: v for k, v in library.items() if isinstance(v, str)}
    for key, value in library.items():
        if isinstance(value, str):
            continue
        if isinstance(value, (bool, np.bool_)):
            out[key] = np.broadcast_to(np.asarray(bool(value)), (d, n))
        else:
            out[key] = np.broadcast_to(np.asarray(float(value), dtype=np.dtype(dtype)), (d, n))
        _register_parser_normalized_library_alias(out, str(key), out[key])
    preprocessed_parsed: dict[str, Expr] = {}
    preprocessed_classifications: dict[str, str] = {}
    if parsed_asts is None or classifications is None:
        _, preprocessed_parsed, preprocessed_classifications = preprocess_library(
            library
        )

    parsed = dict(preprocessed_parsed if parsed_asts is None else parsed_asts)
    for key, expr in exprs.items():
        parsed.setdefault(key, parse_expression(expr))
    class_map = dict(
        preprocessed_classifications if classifications is None else classifications
    )
    for key in exprs:
        class_map.setdefault(key, classify_library_item(parsed[key], name=key))
    class_by_lower = {str(key).lower(): value for key, value in class_map.items()}
    parsed_by_lower = {str(key).lower(): value for key, value in parsed.items()}

    order, self_ref_items = (
        topo_sort_library(exprs, parsed=parsed) if exprs else ([], set())
    )
    for name in order:
        ast = parsed[name]
        expression_matrices = _dense_referenced_clock_rows(ast, out)
        kind = "self_ref" if name in self_ref_items else class_map.get(name, "plain")
        if (
            kind == "plain"
            and rank_inputs_require_full_window
            and _rank_input_alias_needs_full_window(
                ast, class_by_lower, parsed_by_lower
            )
        ):
            kind = "post_process"
        if (
            kind == "plain"
            and not use_available_bars
            and _expr_needs_strict_post_process(ast)
        ):
            kind = "post_process"
        if kind == "self_ref":
            out[name] = _eval_self_ref_expr(
                ast, name, expression_matrices, symbols=symbols, rank_mode=rank_mode, dtype=dtype,
                use_available_bars=use_available_bars,
                roc_use_available_bars=roc_use_available_bars,
                realtest_nan_if_condition=realtest_nan_if_condition,
            )
            _register_parser_normalized_library_alias(out, name, out[name])
        elif kind == "post_process":
            out[name] = _constant_matrix_view(_eval_post_process_expr(
                ast,
                expression_matrices,
                symbols=symbols,
                rank_mode=rank_mode,
                use_available_bars=use_available_bars,
                roc_use_available_bars=roc_use_available_bars,
                rank_inputs_require_full_window=rank_inputs_require_full_window,
                rank_input_sources=parsed_by_lower,
                rank_input_classifications=class_by_lower,
                dtype=dtype,
                realtest_nan_if_condition=realtest_nan_if_condition,
            ))
            _register_parser_normalized_library_alias(out, name, out[name])
        else:
            out[name] = _constant_matrix_view(_eval_library_expr(
                exprs[name],
                expression_matrices,
                symbols=symbols,
                rank_mode=rank_mode,
                pre_parsed=ast,
                dtype=dtype,
                realtest_nan_if_condition=realtest_nan_if_condition,
                use_available_bars=use_available_bars,
                roc_use_available_bars=roc_use_available_bars,
                library_item=True,
            ))
            _register_parser_normalized_library_alias(out, name, out[name])
    return out


__all__ = [
    "classify_library_item",
    "collect_library_indicator_requests",
    "compute_cross_sectional",
    "indicator_names_to_requests",
    "merge_indicator_requests",
    "preprocess_library",
    "rank_row",
    "resolve_library",
    "substitute_scalars",
    "topo_sort_library",
]
