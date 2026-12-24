"""Shared expression preparation for engine and research callers."""

from __future__ import annotations

import copy
import hashlib
import mmap
import os
import shutil
import tempfile
from dataclasses import dataclass, is_dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import pandas as pd

from photontest.columns import script_column_aliases
from photontest.data_sources import datasets as _datasets
from photontest.dsl_field_contract import (
    RUNTIME_IDENTIFIER_DESCRIPTIONS,
    _RUNTIME_IDENTIFIER_ALIASES,
    get_preparable_expression_fields,
)
from photontest.engine.library import (
    _eval_full_matrix, _rewrite_post_process_ast,
    _try_const_fold,
    build_scalar_env,
    substitute_scalars,
    collect_library_indicator_requests,
    indicator_names_to_requests,
)
from photontest.engine.compiler import (_RUNTIME_TRADE_ALIAS_NAMES, _RUNTIME_VAR_TO_OPCODE, learn_reading_names,
                                       lower_indicator_calls)
from photontest.engine.indicators import compute_indicators
from photontest.engine.mtf import resolve_mtf
from photontest.engine.setup_scheduler import SetupTask, matrix_bytes, run_tasks
from photontest.engine.strategy_clock import (
    ClockRows,
    StrategyClockPlan,
    aggregate_daily_cache,
    broadcast_completed_period_values,
    build_strategy_clock_plan,
    own_period_values,
    normalize_strategy_bar_size,
    _normalize_timeframe_code,
    _validate_timeframe_step,
    period_end_validity,
)
from photontest.own_bars import bar_rows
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
from photontest.expr_parser import parse_expression
from photontest.expr_eval import ExpressionError
from photontest.order_timing import normalize_exit_order_time
from photontest.selectors.contracts import SELECTOR_EXPRESSION_KEYS


@dataclass(frozen=True, slots=True)
class PreparationDiagnostic:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class PreparationResourceStatistics:
    prepared_request_count: int
    generated_matrix_count: int
    generated_matrix_bytes: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class PreparedProgram:
    strategies: tuple[Any, ...]
    library: Mapping[str, Any]
    generated_matrices: Mapping[str, np.ndarray | ClockRows]
    diagnostics: tuple[PreparationDiagnostic, ...]
    resource_statistics: PreparationResourceStatistics
    strategy_clock_plan: Any | None = None


_TIMEFRAME_FORMS = {"daily", "hourly", "weekly", "monthly", "tf"}
_STATE_FORMS = {
    "combined",
    "symref",
    "setupsum",
    "positionsum",
    "ordersum",
    "tradestatavg",
    "tradestatmin",
    "tradestatmax",
    "tradestatsum",
    "tradestatstddev",
}
_RUNTIME_NAMES = {
    alias.lower()
    for canonical in RUNTIME_IDENTIFIER_DESCRIPTIONS
    for alias in _RUNTIME_IDENTIFIER_ALIASES[canonical]
} | set(_RUNTIME_VAR_TO_OPCODE) | set(_RUNTIME_TRADE_ALIAS_NAMES)  # T.* closed-trade names (FF-3)
# These post-selection fields keep runtime evaluation on the base clock unless
# they read a clock binding; the prepared evaluator lacks some runtime functions.
_BASE_CLOCK_RUNTIME_FIELDS = frozenset({"entry_skip", "strategy_score"})

_CLOCK_SPILL_THRESHOLD_BYTES = 8 * (1 << 30)


def _clock_scratch_dir(options: Mapping[str, Any], required_bytes: int) -> Path:
    candidates = []
    if options.get("phase_timing_path"):
        candidates.append(Path(options["phase_timing_path"]).resolve().parent)
    candidates.append(Path(tempfile.gettempdir()))
    if os.name == "posix":
        candidates.append(Path("/var/tmp"))
    for directory in dict.fromkeys(candidates):
        if directory.is_dir() and shutil.disk_usage(directory).free >= required_bytes + (1 << 30):
            return directory
    raise OSError(
        f"clock expression preparation needs about {required_bytes / (1 << 30):.1f} GiB "
        "of temporary disk space; no scratch directory has enough free space"
    )


def _clock_storage_dtype(node: Expr) -> np.dtype:
    """Narrow only values whose expression proves exact float32 storage, including NaN.

    Unknown numeric expressions keep float64 even when today's rows are integers.
    ClockRows promotes storage back to float64 before any expression arithmetic.
    """
    match node:
        case Compare() | BinOp("&" | "|", _, _) | UnaryOp("~", _):
            return np.dtype(np.float32)
        case Number(value) if float(value).is_integer() and abs(value) <= 2**24:
            return np.dtype(np.float32)
        case Variable(name) if name.lower() in {"true", "false"}:
            return np.dtype(np.float32)
        case Offset(inner, _) | UnaryOp("+" | "-", inner):
            return _clock_storage_dtype(inner)
        case FuncCall(name, (_, left, right)) if name.lower() == "if":
            if _clock_storage_dtype(left) == _clock_storage_dtype(right) == np.float32:
                return np.dtype(np.float32)
    return np.dtype(np.float64)


def _clock_output_matrix(
    shape: tuple[int, int], scratch_dir: Path | None, dtype: Any = np.float64,
) -> np.ndarray:
    if scratch_dir is None:
        return np.empty(shape, dtype=dtype)
    byte_count = int(shape[0]) * int(shape[1]) * np.dtype(dtype).itemsize
    with tempfile.TemporaryFile(dir=scratch_dir) as file:
        file.truncate(byte_count)
        backing = mmap.mmap(file.fileno(), byte_count, access=mmap.ACCESS_WRITE)
    return np.ndarray(shape, dtype=dtype, buffer=backing)


@dataclass(frozen=True, slots=True)
class _ExternRequest:
    symbol: str
    inner: Expr
    timing_identity: str
    strategy: str
    field: str
    source: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.symbol.upper(), ast_to_string(self.inner), self.timing_identity)


def _symbol_from_node(node: Expr) -> str:
    if isinstance(node, String):
        symbol = node.value
    elif isinstance(node, Variable):
        if node.name.startswith("@"):
            raise ValueError("strategy reference is not a static market symbol")
        symbol = node.name
    else:
        raise ValueError("dynamic symbol expressions are unsupported")
    symbol = str(symbol).strip()
    if not symbol:
        raise ValueError("empty external symbol is unsupported")
    return symbol


def _validate_inner(inner: Expr) -> None:
    for node in walk(inner):
        if isinstance(node, CrossAgg):
            raise ValueError(f"cross-sectional aggregate {ast_to_string(node)}")
        if isinstance(node, Variable) and node.name.lower() in _RUNTIME_NAMES:
            raise ValueError(f"runtime/state identifier {node.name}")
        if isinstance(node, FuncCall):
            name = node.name.lower()
            if name == "extern":
                raise ValueError(f"nested Extern {ast_to_string(node)}")
            if name in _TIMEFRAME_FORMS:
                raise ValueError(f"timeframe special form {ast_to_string(node)}")
            if name in _STATE_FORMS:
                raise ValueError(f"runtime/state form {ast_to_string(node)}")
        if isinstance(node, Offset):
            if (
                not isinstance(node.n, Number)
                or node.n.value < 0
                or not node.n.value.is_integer()
            ):
                raise ValueError(
                    f"offset must be a non-negative integer: {ast_to_string(node)}"
                )


def _expand_library_aliases(
    node: Expr, library_asts: Mapping[str, Expr], seen: frozenset[str] = frozenset()
) -> Expr:
    """Inline pure library aliases so direct and aliased foreign requests deduplicate."""

    by_lower = {name.lower(): (name, ast) for name, ast in library_asts.items()}
    if isinstance(node, Variable) and node.name.lower() in by_lower:
        name, replacement = by_lower[node.name.lower()]
        if name.lower() in seen:
            raise ValueError(f"cyclic library alias {name!r} inside Extern")
        return _expand_library_aliases(replacement, library_asts, seen | {name.lower()})
    if isinstance(node, BinOp):
        return BinOp(
            node.op,
            _expand_library_aliases(node.left, library_asts, seen),
            _expand_library_aliases(node.right, library_asts, seen),
        )
    if isinstance(node, Compare):
        return Compare(
            node.op,
            _expand_library_aliases(node.left, library_asts, seen),
            _expand_library_aliases(node.right, library_asts, seen),
        )
    if isinstance(node, UnaryOp):
        return UnaryOp(
            node.op, _expand_library_aliases(node.operand, library_asts, seen)
        )
    if isinstance(node, Offset):
        return Offset(
            _expand_library_aliases(node.expr, library_asts, seen),
            _expand_library_aliases(node.n, library_asts, seen),
        )
    if isinstance(node, FuncCall):
        return FuncCall(
            node.name,
            tuple(
                _expand_library_aliases(arg, library_asts, seen) for arg in node.args
            ),
        )
    if isinstance(node, CrossAgg):
        return CrossAgg(
            node.func,
            tuple(
                _expand_library_aliases(arg, library_asts, seen) for arg in node.args
            ),
        )
    return node


def _library_expression_asts(library: Mapping[str, Any]) -> dict[str, Expr]:
    """Return Data aliases that can be safely inlined into prepared expressions."""

    aliases: dict[str, Expr] = {}
    for name, value in library.items():
        if isinstance(value, str):
            aliases[str(name)] = parse_expression(value)
        elif isinstance(value, (bool, int, float, np.number)) and np.isfinite(value):
            aliases[str(name)] = Number(float(value))
    return aliases


def _rewrite_ast(
    node: Expr,
    *,
    strategy: str,
    field: str,
    symbols_by_upper: Mapping[str, str],
    library_asts: Mapping[str, Expr],
    timing_identity: str,
    requests: dict[tuple[str, str, str], _ExternRequest],
) -> Expr:
    if (isinstance(node, FuncCall) and node.name.lower() == "extern" and node.args
            and isinstance(node.args[0], Variable) and node.args[0].name.startswith("__rts_symref_")):
        from photontest.tf_resolve import resolve_realtest_static_symbols

        node = resolve_realtest_static_symbols(node, list(symbols_by_upper.values()))
        if isinstance(node, Variable):
            return node
    if (
        isinstance(node, FuncCall)
        and node.name.lower() == "extern"
        and len(node.args) == 2
    ):
        if isinstance(node.args[0], Variable) and node.args[0].name.startswith("@"):
            return node
        try:
            symbol = _symbol_from_node(node.args[0])
            inner = lower_indicator_calls(
                _expand_library_aliases(node.args[1], library_asts)
            )
            _validate_inner(inner)
            canonical_symbol = symbols_by_upper.get(symbol.upper())
            if canonical_symbol is None:
                raise ValueError(
                    f"symbol {symbol!r} is absent from the declared data snapshot"
                )
        except ValueError as exc:
            raise ValueError(
                f"strategy={strategy!r} field={field!r} Extern source={ast_to_string(node)!r}: {exc}"
            ) from exc
        request = _ExternRequest(
            canonical_symbol,
            inner,
            timing_identity,
            strategy,
            field,
            ast_to_string(node),
        )
        requests.setdefault(request.key, request)
        digest = hashlib.sha256("\0".join(request.key).encode()).hexdigest()[:12]
        return Variable(f"__extern_{digest}")

    def rewrite(child: Expr) -> Expr:
        return _rewrite_ast(
            child,
            strategy=strategy,
            field=field,
            symbols_by_upper=symbols_by_upper,
            library_asts=library_asts,
            timing_identity=timing_identity,
            requests=requests,
        )

    if isinstance(node, BinOp):
        return BinOp(node.op, rewrite(node.left), rewrite(node.right))
    if isinstance(node, Compare):
        return Compare(node.op, rewrite(node.left), rewrite(node.right))
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, rewrite(node.operand))
    if isinstance(node, Offset):
        return Offset(rewrite(node.expr), rewrite(node.n))
    if isinstance(node, FuncCall):
        return FuncCall(node.name, tuple(rewrite(arg) for arg in node.args))
    if isinstance(node, CrossAgg):
        return CrossAgg(node.func, tuple(rewrite(arg) for arg in node.args))
    return node


def _rewrite_text(text: Any, **context: Any) -> Any:
    if not isinstance(text, str) or "extern" not in text.lower():
        return text
    return ast_to_string(_rewrite_ast(parse_expression(text), **context))


def _selector_contract(strategy: Any) -> dict[str, Any] | None:
    contract = getattr(strategy, "_selector_contract", None)
    if hasattr(contract, "to_dict") and callable(contract.to_dict):
        contract = contract.to_dict()
    return dict(contract) if isinstance(contract, dict) else None


class _NamedSymbols(dict):
    """``symbols_by_upper`` for finding the symbols a program names: one the panel lacks is taken as
    written (upper case), not refused. Only that discovery uses it; the engine keeps the refusal."""

    def get(self, key, default=None):
        return super().get(key, key)


def _rewrite_extern_sources(
    strategies: list[Any],
    library: dict[str, Any],
    symbols: list[str],
    timing_identity: str,
    *,
    allow_unlisted: bool = False,
) -> tuple[list[Any], dict[str, Any], dict[tuple[str, str, str], _ExternRequest]]:
    """``allow_unlisted``: a fixed Extern symbol absent from ``symbols`` is requested as written
    instead of refused (live ``script_symbols``, which adds those symbols to the snapshot)."""
    requests: dict[tuple[str, str, str], _ExternRequest] = {}
    symbols_by_upper = (_NamedSymbols if allow_unlisted else dict)(
        (symbol.upper(), symbol) for symbol in symbols)
    library_asts = _library_expression_asts(library)
    rewritten_strategies: list[Any] = []
    for strategy in strategies:
        name = str(getattr(strategy, "name", "<unnamed>"))
        updates: dict[str, Any] = {}
        for field in get_preparable_expression_fields():
            value = getattr(strategy, field, None)
            rewritten = _rewrite_text(
                value,
                strategy=name,
                field=field,
                symbols_by_upper=symbols_by_upper,
                library_asts=library_asts,
                timing_identity=timing_identity,
                requests=requests,
            )
            if rewritten != value:
                updates[field] = rewritten
        selector = _selector_contract(strategy)
        if selector is not None:
            changed = False
            for key in SELECTOR_EXPRESSION_KEYS:
                value = selector.get(key)
                rewritten = _rewrite_text(
                    value,
                    strategy=name,
                    field=f"selector.{key}",
                    symbols_by_upper=symbols_by_upper,
                    library_asts=library_asts,
                    timing_identity=timing_identity,
                    requests=requests,
                )
                if rewritten != value:
                    selector[key] = rewritten
                    changed = True
            if changed:
                updates["_selector_contract"] = selector
        if not updates:
            rewritten_strategies.append(strategy)
        elif is_dataclass(strategy):
            rewritten_strategies.append(replace(strategy, **updates))
        else:
            clone = copy.copy(strategy)
            for key, value in updates.items():
                setattr(clone, key, value)
            rewritten_strategies.append(clone)

    rewritten_library = dict(library)
    for key, value in library.items():
        rewritten_library[key] = _rewrite_text(
            value,
            strategy="<library>",
            field=str(key),
            symbols_by_upper=symbols_by_upper,
            library_asts=library_asts,
            timing_identity=timing_identity,
            requests=requests,
        )
    return rewritten_strategies, rewritten_library, requests


def _cache_matrices(cache: Any) -> dict[str, np.ndarray]:
    matrices = {
        name: np.asarray(getattr(cache, name)) for name in ("O", "H", "L", "C", "V")
    }
    for name, value in dict(getattr(cache, "extra_matrices", {}) or {}).items():
        if isinstance(value, ClockRows) or isinstance(value, np.ndarray) and value.ndim == 2:
            matrices[str(name)] = value
    return matrices


def _evaluate_extern_requests(
    requests: Mapping[tuple[str, str, str], _ExternRequest], cache: Any,
    *, use_available_bars: bool = False, roc_use_available_bars: bool = False,
) -> tuple[dict[str, np.ndarray], list[PreparationDiagnostic], int]:
    if not requests:
        return {}, [], 0
    symbols = [str(symbol) for symbol in cache.symbols]
    all_matrices = _cache_matrices(cache)
    generated: dict[str, np.ndarray | ClockRows] = {}
    diagnostics: list[PreparationDiagnostic] = []
    retained_bytes = 0
    for request in requests.values():
        column = symbols.index(request.symbol)
        single = {
            name: matrix[:, column : column + 1]
            for name, matrix in all_matrices.items()
        }
        lowered_inner = lower_indicator_calls(request.inner)
        from photontest.tf_resolve import _bind_symbol_aliases
        _bind_symbol_aliases(single, [request.symbol], {request.field: lowered_inner},
                             dtype=np.dtype(np.float64), known_symbols=symbols)
        indicator_names = collect_library_indicator_requests(lowered_inner)
        if indicator_names:
            indicator_cache = SimpleNamespace(
                O=single["O"],
                H=single["H"],
                L=single["L"],
                C=single["C"],
                V=single["V"],
                extra_matrices={
                    name: matrix
                    for name, matrix in single.items()
                    if name not in {"O", "H", "L", "C", "V"}
                },
            )
            single.update(
                compute_indicators(
                    indicator_cache,
                    indicator_names_to_requests(indicator_names),
                    use_available_bars=True,
                    roc_use_available_bars=roc_use_available_bars,
                )
            )
        def evaluate_inner(inner: Expr) -> np.ndarray:
            return np.asarray(
                _eval_full_matrix(
                    inner,
                    single,
                    symbols=[request.symbol],
                    rank_mode="default",
                    dtype=np.float64,
                    use_available_bars=use_available_bars,
                    roc_use_available_bars=roc_use_available_bars,
                )
            )[:, 0].astype(np.float64, copy=False)

        try:
            try:
                vector = evaluate_inner(lowered_inner)
            except ExpressionError:
                # A function over a computed series (PercentRank of a formula) has no prepared column.
                vector = evaluate_inner(_rewrite_post_process_ast(
                    lowered_inner, matrices=single, symbols=[request.symbol], rank_mode="default",
                    use_available_bars=use_available_bars, roc_use_available_bars=roc_use_available_bars,
                    rank_inputs_require_full_window=False, rank_input_sources={}, rank_input_classifications={},
                    rank_input_shadow_cache={}, rank_input_context=False, rank_input_stack=(), dtype=np.float64,
                    counter=[0],
                ))
        except (ExpressionError, KeyError, ValueError) as exc:
            raise ValueError(
                f"strategy={request.strategy!r} field={request.field!r} symbol={request.symbol!r} "
                f"unsupported foreign subexpression {ast_to_string(request.inner)!r}: {exc}"
            ) from exc
        coverage = np.isfinite(single["C"][:, 0])
        if vector.dtype == bool or not np.all(coverage):
            vector = vector.astype(np.float64, copy=True)
        vector[~coverage] = np.nan
        vector.setflags(write=False)
        matrix = np.broadcast_to(vector[:, None], (len(vector), len(symbols)))
        digest = hashlib.sha256("\0".join(request.key).encode()).hexdigest()[:12]
        name = f"__extern_{digest}"
        generated[name] = matrix
        retained_bytes += vector.nbytes
        dates = np.asarray(getattr(cache, "all_dates", getattr(cache, "dates", [])))
        available = dates[coverage]
        first = str(available[0]) if len(available) else "none"
        last = str(available[-1]) if len(available) else "none"
        diagnostics.append(
            PreparationDiagnostic(
                code="extern_prepared",
                message=(
                    f"strategy={request.strategy} field={request.field} source={request.source} "
                    f"symbol={request.symbol} expression={ast_to_string(request.inner)} "
                    f"missing_dates={int((~coverage).sum())} first_available={first} last_available={last}"
                ),
            )
        )
    return generated, diagnostics, retained_bytes


def prepare_static_externs(
    strategies: Any,
    library: Mapping[str, Any] | None,
    cache: Any,
    *,
    timing_identity: str,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
) -> tuple[tuple[Any, ...], Mapping[str, Any], Mapping[str, np.ndarray]]:
    """Resolve only pure static-symbol Extern nodes before rolling-pair analysis."""
    strategy_list = (
        list(strategies) if isinstance(strategies, (list, tuple)) else [strategies]
    )
    requests: dict[tuple[str, str, str], _ExternRequest] = {}
    symbols = [str(symbol) for symbol in getattr(cache, "symbols", [])]
    symbols_by_upper = {symbol.upper(): symbol for symbol in symbols}
    raw_library = dict(library or {})
    library_asts = _library_expression_asts(raw_library)

    def rewrite_pair_nodes(node: Expr, *, strategy: str, field: str) -> Expr:
        if isinstance(node, FuncCall):
            if node.name.lower() in {"correl", "beta", "spearman"}:
                return FuncCall(
                    node.name,
                    tuple(
                        _rewrite_ast(
                            arg,
                            strategy=strategy,
                            field=field,
                            symbols_by_upper=symbols_by_upper,
                            library_asts=library_asts,
                            timing_identity=timing_identity,
                            requests=requests,
                        )
                        for arg in node.args
                    ),
                )
            if node.name.lower() == "extern":
                return node
            return FuncCall(
                node.name,
                tuple(
                    rewrite_pair_nodes(arg, strategy=strategy, field=field)
                    for arg in node.args
                ),
            )
        if isinstance(node, BinOp):
            return BinOp(
                node.op,
                rewrite_pair_nodes(node.left, strategy=strategy, field=field),
                rewrite_pair_nodes(node.right, strategy=strategy, field=field),
            )
        if isinstance(node, Compare):
            return Compare(
                node.op,
                rewrite_pair_nodes(node.left, strategy=strategy, field=field),
                rewrite_pair_nodes(node.right, strategy=strategy, field=field),
            )
        if isinstance(node, UnaryOp):
            return UnaryOp(
                node.op,
                rewrite_pair_nodes(node.operand, strategy=strategy, field=field),
            )
        if isinstance(node, Offset):
            return Offset(
                rewrite_pair_nodes(node.expr, strategy=strategy, field=field),
                rewrite_pair_nodes(node.n, strategy=strategy, field=field),
            )
        if isinstance(node, CrossAgg):
            return CrossAgg(
                node.func,
                tuple(
                    rewrite_pair_nodes(arg, strategy=strategy, field=field)
                    for arg in node.args
                ),
            )
        return node

    rewritten: list[Any] = []
    for strategy_object in strategy_list:
        strategy_name = str(getattr(strategy_object, "name", "<unnamed>"))
        updates: dict[str, Any] = {}
        for field in get_preparable_expression_fields():
            value = getattr(strategy_object, field, None)
            if not isinstance(value, str) or not value.strip():
                continue
            updated = ast_to_string(
                rewrite_pair_nodes(
                    parse_expression(value), strategy=strategy_name, field=field
                )
            )
            if updated != value:
                updates[field] = updated
        if not updates:
            rewritten.append(strategy_object)
        elif is_dataclass(strategy_object):
            rewritten.append(replace(strategy_object, **updates))
        else:
            clone = copy.copy(strategy_object)
            for key, value in updates.items():
                setattr(clone, key, value)
            rewritten.append(clone)
    rewritten_library = dict(raw_library)
    for name, value in raw_library.items():
        if isinstance(value, str) and value.strip():
            rewritten_library[name] = ast_to_string(
                rewrite_pair_nodes(
                    parse_expression(value), strategy="<library>", field=str(name)
                )
            )
    generated, _, _ = _evaluate_extern_requests(
        requests, cache, use_available_bars=use_available_bars, roc_use_available_bars=roc_use_available_bars,
    )
    return (
        tuple(rewritten),
        MappingProxyType(dict(rewritten_library)),
        MappingProxyType(dict(generated)),
    )


def _is_runtime_extern(node: Expr) -> bool:
    if not isinstance(node, FuncCall) or node.name.lower() != "extern":
        return False
    return (
        len(node.args) == 1 and isinstance(node.args[0], Variable)
        and not node.args[0].name.startswith("@")
    ) or (
        len(node.args) == 2 and isinstance(node.args[0], Variable)
        and node.args[0].name.startswith("@")
    )


def _clock_is_market_pure(node: Expr, runtime_names: Any = _RUNTIME_NAMES) -> bool:
    pure = partial(_clock_is_market_pure, runtime_names=runtime_names)
    if _is_runtime_extern(node):
        return False
    if isinstance(node, Variable):
        return node.name.lower() not in runtime_names
    if isinstance(node, (Number, String)):
        return True
    if isinstance(node, Offset):
        return pure(node.expr) and pure(node.n)
    if isinstance(node, (BinOp, Compare)):
        return pure(node.left) and pure(node.right)
    if isinstance(node, UnaryOp):
        return pure(node.operand)
    if isinstance(node, CrossAgg):
        return all(pure(arg) for arg in node.args)
    if isinstance(node, FuncCall):
        low = node.name.lower()
        if low in _TIMEFRAME_FORMS or low in _STATE_FORMS:
            return False
        return all(pure(arg) for arg in node.args)
    return False


def _clock_has_market_reference(node: Expr, runtime_names: Any = _RUNTIME_NAMES) -> bool:
    for item in walk(node):
        if isinstance(item, Variable) and item.name.lower() not in runtime_names:
            return True
        if isinstance(item, (CrossAgg, FuncCall)):
            low = item.name.lower() if isinstance(item, FuncCall) else "crossagg"
            if low not in _STATE_FORMS and low not in _TIMEFRAME_FORMS:
                return True
    return False


def _reject_explicit_clock_forms(node: Expr, *, strategy: str, field: str) -> None:
    for item in walk(node):
        if isinstance(item, FuncCall) and item.name.lower() in _TIMEFRAME_FORMS:
            raise ValueError(
                f"non-daily strategy {strategy!r} field {field!r} contains explicit "
                f"timeframe form {ast_to_string(item)!r}; nested/overridden clocks are unsupported"
            )


_SESSION_OHL_NAMES = {"sessionopen": "SessionOpen", "sessionhigh": "SessionHigh", "sessionlow": "SessionLow",
                      "sessionvwap": "SessionVWAP"}


def _clock_request_key(node: Expr, preferred_name: str | None, clock_read: bool) -> str:
    canonical = ast_to_string(node)
    # Explicit reads need the base-bar mask. A strategy's own clock can also
    # supply order levels on scheduled rows without a symbol bar.
    if clock_read:
        return "read\0" + canonical
    if preferred_name is not None:
        return f"{preferred_name}\0{canonical}"
    return canonical


def _rewrite_clock_market_nodes(
    node: Expr,
    *,
    bar_size: str,
    register: Any,
    runtime_names: Any = _RUNTIME_NAMES,
) -> Expr:
    rewrite = partial(_rewrite_clock_market_nodes, bar_size=bar_size, register=register,
                      runtime_names=runtime_names)
    # Dependency/scope references belong to runtime, including the inner scope
    # expression. Preparing their arguments would lose that binding.
    if _is_runtime_extern(node) or (
        isinstance(node, FuncCall) and node.name.lower() in {"positionsum", "ordersum"}
    ):
        return node
    if _clock_is_market_pure(node, runtime_names) and _clock_has_market_reference(node, runtime_names):
        return Variable(register(bar_size, node))
    if isinstance(node, BinOp):
        return BinOp(node.op, rewrite(node.left), rewrite(node.right))
    if isinstance(node, Compare):
        return Compare(node.op, rewrite(node.left), rewrite(node.right))
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, rewrite(node.operand))
    if isinstance(node, Offset):
        return Offset(rewrite(node.expr), rewrite(node.n))
    if isinstance(node, FuncCall):
        return FuncCall(node.name, tuple(rewrite(arg) for arg in node.args))
    if isinstance(node, CrossAgg):
        return CrossAgg(node.func, tuple(rewrite(arg) for arg in node.args))
    return node


def _late_names(options: Mapping[str, Any]) -> dict[str, str]:
    """Names whose values arrive after preparation (script columns and Learn forecasts), lowercased, with how a
    message names them."""
    names = {alias.lower(): f"script column {alias!r}"
             for alias in script_column_aliases(options.get("feature_providers"))}
    if options.get("learn"):
        from photontest.learn.spec import learn_aliases

        names.update((alias.lower(), f"Learn {alias!r}") for alias in learn_aliases(options) if alias)
    return names


def _rewrite_clock_extern_nodes(
    node: Expr,
    names: Mapping[tuple[str, str], str],
) -> Expr:
    if isinstance(node, FuncCall) and node.name.lower() == "extern" and len(node.args) == 2:
        symbol = _symbol_from_node(node.args[0]).upper()
        return Variable(names[(symbol, ast_to_string(node.args[1]))])
    if isinstance(node, BinOp):
        return BinOp(
            node.op,
            _rewrite_clock_extern_nodes(node.left, names),
            _rewrite_clock_extern_nodes(node.right, names),
        )
    if isinstance(node, Compare):
        return Compare(
            node.op,
            _rewrite_clock_extern_nodes(node.left, names),
            _rewrite_clock_extern_nodes(node.right, names),
        )
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, _rewrite_clock_extern_nodes(node.operand, names))
    if isinstance(node, Offset):
        return Offset(
            _rewrite_clock_extern_nodes(node.expr, names),
            _rewrite_clock_extern_nodes(node.n, names),
        )
    if isinstance(node, FuncCall):
        return FuncCall(
            node.name, tuple(_rewrite_clock_extern_nodes(arg, names) for arg in node.args)
        )
    if isinstance(node, CrossAgg):
        return CrossAgg(
            node.func, tuple(_rewrite_clock_extern_nodes(arg, names) for arg in node.args)
        )
    return node



_OBSERVED_SESSION_FORECASTS = {
    "barsleft", "datebars", "endofday", "endofweek", "endofmonth",
    "endofquarter", "endofyear", "tradingdaysleftinmonth",
}


def _first_observed_bar_context(plan: StrategyClockPlan, context: Any) -> dict[str, np.ndarray]:
    """Calendar fields knowable from the observed prefix, without a session forecast."""
    from photontest.bar_context import build_bar_context_vectors
    ends = plan.scheduled_period_ends
    if ends.tz is not None:
        ends = ends.tz_convert(context.calendar_timezone)
    calendar = build_bar_context_vectors(ends)
    # A period belongs to its closing session; an exact next-session open
    # still closes the preceding session.
    windows = context.trading_windows
    positions = pd.DatetimeIndex(windows["start"]).as_unit("ns").asi8.searchsorted(
        plan.scheduled_period_ends.asi8, side="left"
    ) - 1
    session_ids = windows["session_id"].to_numpy(dtype=np.int32)[positions]
    starts = np.flatnonzero(np.r_[True, session_ids[1:] != session_ids[:-1]])
    counts = np.diff(np.r_[starts, len(session_ids)])
    calendar["SessionId"] = session_ids
    calendar["SessionBarNum"] = np.arange(len(session_ids)) - np.repeat(starts, counts) + 1
    month_counts: dict[int, int] = {}
    ordinals = []
    for session_id in windows["session_id"]:
        month = int(session_id) // 100
        month_counts[month] = month_counts.get(month, 0) + 1
        ordinals.append(month_counts[month])
    calendar["TradingDayOfMonth"] = np.asarray(ordinals, dtype=np.int32)[positions]
    return {key: value for key, value in calendar.items()
            if key.lower() not in _OBSERVED_SESSION_FORECASTS}

def _reject_observed_forecasts(ast: Expr, label: str, columns: Any = ()) -> None:
    """``columns``: the run's data column names; a data column named TradingDaysLeftInMonth is read as that column
    (a computed matrix never replaces a data column), not as the session forecast."""
    own = {str(name).lower() for name in columns} & {"tradingdaysleftinmonth"}
    forecasts = sorted({node.name for node in walk(ast)
                        if isinstance(node, Variable) and node.name.lower() in _OBSERVED_SESSION_FORECASTS
                        and node.name.lower() not in own})
    if forecasts:
        raise ValueError(
            f"{label}: {', '.join(forecasts)} requires declared calendar boundaries; "
            "first-observed session forecasts are not yet implemented"
        )


def check_legacy_clock_slice(strategies: Any, bar_sizes: Any) -> None:
    """The market-order clock slice a Weekly/Monthly `bar_size` strategy on a Daily test supports (the legacy,
    unscheduled path); the Rust glue calls it too (one check, same errors)."""
    for strategy, bar_size in zip(strategies, bar_sizes):
        if bar_size == "daily":
            continue
        name = str(getattr(strategy, "name", "strategy"))
        blocked = [
            field for field in ("entry_limit", "entry_stop", "exit_limit", "exit_stop")
            if getattr(strategy, field, None) not in {None, ""}
            and not (
                bar_size == "weekly" and field in {"exit_limit", "exit_stop"}
                and getattr(strategy, field + "_time", None) in {"this_close", "next_close"}
            )
        ]
        if blocked:
            raise ValueError(
                f"non-daily strategy {name!r} does not support {', '.join(blocked)} in the "
                "market-order clock slice"
            )
        for timing_field in ("entry_time", "exit_time"):
            timing = getattr(strategy, timing_field, None)
            weekly_close_exit = (
                bar_size == "weekly" and timing_field == "exit_time"
                and getattr(strategy, "position_mode", "orders") != "target"
                and timing == "next_close"
            )
            if timing not in {None, "this_close", "next_open"} and not weekly_close_exit:
                raise ValueError(
                    f"non-daily strategy {name!r} {timing_field}={timing!r} is unsupported; "
                    "use this_close or next_open"
                )
        if getattr(strategy, "calendar_sym", None):
            raise ValueError(f"non-daily strategy {name!r} CalendarSym is unsupported")


def _supplied_daily_context(plan, windows, clock_context, options, symbols, view):
    """Use the existing tf_data input on its own history axis, with close availability."""
    config = options.get("tf_data") or {}
    source = config.get("1d")
    if source is None or not plan.is_daily:
        return None
    if not isinstance(source, pd.DataFrame) and not (isinstance(source, str) and source == "flexdata"):
        raise ValueError("tf_data['1d'] must be a DataFrame or 'flexdata'")
    source_view = source.attrs.get("session") if isinstance(source, pd.DataFrame) else None
    requested_view = view.split(":", 1)[0] if view else None
    if (str(source_view).casefold() if source_view else None) != (requested_view.casefold() if requested_view else None):
        return None
    from photontest.tf_resolve import resolve_tf_data
    from photontest.shared_cache import SharedDataCache
    from photontest.bar_context import build_bar_context_vectors
    source, _ = resolve_tf_data(
        "1d", symbols, clock_context.source_starts[0], clock_context.source_ends[-1],
        config, None, np.array([], dtype=np.int32), 1,
    )
    if source.attrs.get("timeframe") and _normalize_timeframe_code(source.attrs["timeframe"], field_name="tf_data[1d].timeframe") != "1d":
        raise ValueError("tf_data['1d'] must contain Daily data")
    daily = SharedDataCache.from_df(source, dtype="float64")
    labels = pd.DatetimeIndex(daily.all_dates)
    # Daily labels identify economic sessions, not midnight execution events.
    labels = labels.tz_localize(None).normalize() if labels.tz is not None else labels.normalize()
    if labels.has_duplicates:
        raise ValueError("tf_data['1d'] requires one bar per session and symbol")
    ends = pd.DatetimeIndex(plan.scheduled_period_ends)
    window_ends = pd.DatetimeIndex(windows["end"]).as_unit("ns").asi8
    owners = window_ends.searchsorted(ends.as_unit("ns").asi8, side="left")
    session_labels = pd.to_datetime(windows["session_id"].to_numpy()[owners].astype(str))
    history = labels[labels < session_labels[0]]
    all_labels = history.append(pd.DatetimeIndex(session_labels))
    # Only historical bars extend the calculation axis. Future supplied rows never
    # add execution periods or make a truncated current period complete.
    prefix = len(history)
    history_ends = history
    if ends.tz is not None:
        history_ends = history.tz_localize(
            clock_context.calendar_timezone or ends.tz
        ).tz_convert(ends.tz)
    evaluation_ends = history_ends.append(ends)
    def shifted(values):
        values = np.asarray(values).copy()
        values[values >= 0] += prefix
        return values
    available = shifted(plan.available_period_index)
    # Before the run's first day has closed, the day before it: a calendar's own clock begins some empty days earlier.
    owned = plan.higher_timeframe_row_index[plan.higher_timeframe_row_index >= 0]
    available[available < 0] = prefix + (int(owned.min()) if len(owned) else 0) - 1
    plan = replace(
        plan, period_identity=tuple(str(value.date()) for value in all_labels),
        higher_timeframe_row_index=shifted(plan.higher_timeframe_row_index),
        available_period_index=available,
        scheduled_period_starts=history_ends.append(plan.scheduled_period_starts),
        scheduled_period_ends=evaluation_ends,
        period_complete=np.r_[np.ones(prefix, dtype=bool), plan.period_complete],
    )
    source_rows = labels.get_indexer(all_labels)
    source_columns = np.asarray([daily.symbol_to_col.get(symbol, -1) for symbol in symbols])
    selected_rows, selected_columns = source_rows >= 0, source_columns >= 0
    matrices = {}
    inputs = {name: getattr(daily, name) for name in "OHLCV"}
    inputs.update(daily.extra_matrices or {})
    for name, source_values in inputs.items():
        values = np.full((len(all_labels), len(symbols)), np.nan)
        values[np.ix_(selected_rows, selected_columns)] = source_values[np.ix_(source_rows[selected_rows], source_columns[selected_columns])]
        matrices[name] = values.reshape(-1)
    frame = pd.DataFrame(matrices, index=pd.MultiIndex.from_product([evaluation_ends, symbols], names=["date", "symbol"]))
    frame.attrs.update(source.attrs)
    valid = np.isfinite(matrices["C"]).reshape(len(all_labels), len(symbols))
    calendar = build_bar_context_vectors(all_labels)
    return plan, frame, valid, calendar


def _prepare_strategy_clock_expressions(
    strategies: list[Any],
    library: Mapping[str, Any],
    cache: Any,
    options: Mapping[str, Any],
    clock_context: Any = None,
    unscheduled_strategies: tuple[bool, ...] | None = None,
    rolling_helpers: Any = None,
) -> tuple[
    list[Any],
    dict[str, np.ndarray],
    tuple[StrategyClockPlan, ...] | None,
    list[PreparationDiagnostic],
    int,
    int,
    dict[str, Any],
]:
    definitions = dict(options.get("data_definitions") or {})
    from photontest.engine.source_clock import (
        SESSION_CONTEXT_READS,
        expression_has_clock_context,
        has_expression_clock_bindings,
    )
    from photontest.timeframe import detect_intraday
    context_bindings = has_expression_clock_bindings(strategies, {**options, "library": library})
    # A tracker's own context use must not reroute real daily strategies (E.4).
    real_context_bindings = has_expression_clock_bindings(
        [strategy for strategy in strategies if not getattr(strategy, "is_tracker", False)],
        {**options, "library": library},
    )
    scheduled = clock_context is not None
    first_observed = scheduled and getattr(clock_context.metadata, "calendar", None) is None
    symbols = [str(symbol) for symbol in getattr(cache, "symbols", [])]
    # Strategies flagged unscheduled keep the single-clock path they take without
    # the strategies (trackers) that put the run on the scheduled path (E.4).
    unscheduled = tuple(unscheduled_strategies or (False,) * len(strategies))
    if len(unscheduled) != len(strategies):
        raise ValueError("unscheduled strategy flags must match strategy count")
    if scheduled:
        plans = tuple(clock_context.strategy_plans)
        if len(plans) != len(strategies):
            raise ValueError("scheduled clock count must match strategy count")
        bar_sizes = [plan.bar_size for plan in plans]
    else:
        if any(getattr(strategy, "decision_timeframe", None) is not None for strategy in strategies):
            raise ValueError(
                "explicit decision_timeframe requires scheduled clock preparation; "
                "this integration is not yet available"
            )
        # Clock keys on the daily input grid: "daily" is an unset clock (the grid itself).
        bar_sizes = [normalize_strategy_bar_size(getattr(strategy, "bar_size", None)) or "daily"
                     for strategy in strategies]
        if not context_bindings and not any(value != "daily" for value in bar_sizes):
            return strategies, {}, None, [], 0, 0, dict(library)
        base_timeframe = str(options.get("timeframe", "1d") or "1d").strip().lower()
        if base_timeframe not in {"1d", "daily", "d"}:
            raise ValueError("non-daily strategy clocks require one daily portfolio input grid")
        dates = getattr(cache, "all_dates", getattr(cache, "dates", None))
        if dates is None:
            raise ValueError("non-daily strategy clocks require explicit daily dates")
        several_a_day = detect_intraday(dates)
        plans = tuple(
            build_strategy_clock_plan(
                dates, bar_size,
                trading_days_per_year=int(options.get("trading_days_per_year", 252)),
            )
            for bar_size in bar_sizes
        )
    if not scheduled:
        check_legacy_clock_slice(strategies, bar_sizes)

    library_asts: dict[str, Expr] = {}
    for key, value in library.items():
        if isinstance(value, str) and value.strip():
            library_asts[str(key)] = parse_expression(value)
    uses_week = any("rtweek" in str(value).lower() for value in library.values()) or any(
        "rtweek" in str(getattr(strategy, field, "") or "").lower()
        for strategy in strategies for field in get_preparable_expression_fields()
    ) or any("rtweek" in str(definition).lower() for definition in definitions.values())
    uses_static_symref = any("__rts_symref_" in str(value) for value in library.values()) or any(
        "__rts_symref_" in str(getattr(strategy, field, "") or "")
        for strategy in strategies for field in get_preparable_expression_fields()
    ) or any("__rts_symref_" in str(definition) for definition in definitions.values())

    # A clocked Data item may be a scalar lookback used inside an indicator
    # call, e.g. ``Highest(H, lookback_bars)``. Resolve only definitions that
    # reduce to a literal after ordinary library/parameter substitution. Data
    # expressions that still reference market fields, runtime state, or a
    # recursive Data name remain clocked series values.
    static_data_scalars: dict[str, float | int | bool] = {}
    static_data_asts: dict[str, Expr] = {}
    for name, definition in definitions.items():
        # External files are runtime data, even when their tag text happens to
        # look scalar-like. Leave those on the existing producer-clock path.
        if (
            not isinstance(definition, Mapping)
            or "expression" not in definition
            or "value_file" in definition
        ):
            continue
        expression = _expand_library_aliases(
            parse_expression(definition["expression"]), library_asts,
        )
        static_data_asts[str(name)] = expression
    static_scalars = build_scalar_env(
        library,
        dict(options.get("parameters") or {}),
        referenced_asts={**library_asts, **static_data_asts},
    )
    pending_static = dict(static_data_asts)
    for _ in range(len(pending_static)):
        progressed = False
        for name, expression in list(pending_static.items()):
            candidate = _try_const_fold(
                substitute_scalars(expression, static_scalars)
            )
            if not isinstance(candidate, Number):
                continue
            raw_value = float(candidate.value)
            value = int(raw_value) if raw_value.is_integer() else raw_value
            static_data_scalars[str(name).lower()] = value
            static_scalars[str(name).lower()] = value
            pending_static.pop(name, None)
            progressed = True
        if not progressed:
            break

    def clock_key(size, view):
        return size if not view else size + "_session_" + hashlib.sha256(view.encode()).hexdigest()[:10]

    view_names = [getattr(strategy, "session", None) for strategy in strategies]
    view_windows = {None: clock_context.trading_windows} if scheduled else {}
    view_symbol_windows = {}
    context_symbol_plans = getattr(clock_context, "strategy_symbol_plans", ()) if scheduled else ()
    context_symbol_windows = getattr(clock_context, "strategy_symbol_windows", ()) if scheduled else ()
    if scheduled:
        for index, (view, windows) in enumerate(zip(view_names, getattr(clock_context, "strategy_windows", ()))):
            if view is not None:
                # One authored name can resolve differently for scoped symbols.
                symbol_windows = context_symbol_windows[index] if context_symbol_windows else None
                signature = b"".join(pd.util.hash_pandas_object(item, index=False).values.tobytes()
                                     for item in (symbol_windows or (windows,)))
                view = view + ":" + hashlib.sha256(signature).hexdigest()[:12]
                view_names[index] = view
                if symbol_windows:
                    view_symbol_windows[view] = symbol_windows
            view_windows[view] = windows
        bar_sizes = [clock_key(size, view) for size, view in zip(bar_sizes, view_names)]
    clock_views = dict(zip(bar_sizes, view_names))
    requests: dict[tuple[str, str], tuple[str, Expr]] = {}
    clock_read_names: set[str] = set()

    def observed_daily(bar_size: str) -> bool:
        # A named Daily clock on uncalendared data closes on observed bars, so
        # its session forecasts would read future rows (as with no session).
        plan = plans_by_size.get(bar_size)
        return first_observed and clock_views.get(bar_size) is not None and plan is not None and plan.is_daily

    def register(bar_size: str, node: Expr, *, preferred_name: str | None = None,
                 clock_read: bool = False) -> str:
        if not scheduled and several_a_day:
            reads = sorted({item.name for item in walk(node) if isinstance(item, (Variable, FuncCall))
                            and item.name.lower() in SESSION_CONTEXT_READS})
            if reads:
                raise ValueError(f"{', '.join(reads)} counts within a day, but this run takes each of the several bars a day for a "
                                 "day: say their size in df.attrs['timeframe'], for example '1h', and bar_label='start' or 'end'")
        if observed_daily(bar_size):
            _reject_observed_forecasts(node, f"{bar_size} clock expression {ast_to_string(node)!r}",
                                       getattr(cache, "extra_matrices", None) or ())
        if symbol_plans_by_size.get(bar_size):
            def operand(value):
                if isinstance(value, Variable) and any(value.name == item[0] for item in requests.values()):
                    return value
                return Variable(register(bar_size, value))

            def bind_cross_symbol(value):
                if isinstance(value, CrossAgg):
                    return CrossAgg(value.func, tuple(operand(arg) for arg in value.args))
                if isinstance(value, FuncCall):
                    if value.name.lower() == "extern" and len(value.args) == 2 and not _is_runtime_extern(value):
                        return FuncCall(value.name, (value.args[0], operand(value.args[1])))
                    return FuncCall(value.name, tuple(bind_cross_symbol(arg) for arg in value.args))
                if isinstance(value, (BinOp, Compare)):
                    return type(value)(value.op, bind_cross_symbol(value.left), bind_cross_symbol(value.right))
                if isinstance(value, UnaryOp):
                    return UnaryOp(value.op, bind_cross_symbol(value.operand))
                if isinstance(value, Offset):
                    return Offset(bind_cross_symbol(value.expr), value.n)
                return value
            node = bind_cross_symbol(node)
        canonical = _clock_request_key(node, preferred_name, clock_read)
        key = (bar_size, canonical)
        if key not in requests:
            if preferred_name is None:
                digest = hashlib.sha256(f"{bar_size}\0{canonical}".encode()).hexdigest()[:12]
                preferred_name = f"__strategy_clock_{bar_size}_{digest}"
            requests[key] = (preferred_name, node)
        name = requests[key][0]
        if clock_read:
            clock_read_names.add(name)
        return name

    def recursive_data_name(bar_size: str, data_key: str) -> str:
        digest = hashlib.sha256(f"{bar_size}\0data\0{data_key}".encode()).hexdigest()[:12]
        return f"__strategy_clock_{bar_size}_{digest}"

    plans_by_size = {size: plan for size, plan, skip in zip(bar_sizes, plans, unscheduled) if not skip}
    symbol_plans_by_size = {
        size: symbol_plans
        for size, symbol_plans, skip in zip(bar_sizes, context_symbol_plans, unscheduled)
        if not skip
    } if context_symbol_plans else {}

    def ensure_clock(value: str, view=None) -> str:
        size = _normalize_timeframe_code(value, field_name="Data/Extern BarSize")
        if not scheduled:
            legacy = normalize_strategy_bar_size(size)
            if legacy not in plans_by_size:
                plans_by_size[legacy] = build_strategy_clock_plan(
                    getattr(cache, "all_dates"), legacy,
                    trading_days_per_year=int(options.get("trading_days_per_year", 252)),
                )
            return legacy
        _validate_timeframe_step(
            clock_context.metadata.source_timeframe, size,
            source_name="source", target_name="Data/Extern clock",
        )
        if view not in view_windows:
            from photontest.engine.source_clock import resolve_named_symbol_windows
            views = resolve_named_symbol_windows(clock_context, symbols, view, options)
            view_windows[view] = views[0]
            if any(not views[0].equals(item) for item in views[1:]):
                view_symbol_windows[view] = views
        key = clock_key(size, view)
        if key not in plans_by_size:
            from photontest.engine.source_clock import (
                _build_first_observed_clock_plan, build_scheduled_clock_plan,
                _first_observed_session_bars,
                _periods_per_year_for_first_observed, _periods_per_year_for_target,
            )
            if first_observed and view is None:
                # The same declared session end as the run's own first-observed clocks (Q6).
                plan = _build_first_observed_clock_plan(
                    clock_context.source_starts, clock_context.source_ends,
                    view_windows[view], timeframe=size,
                    periods_per_year=_periods_per_year_for_first_observed(
                        size, options, allow_bars_per_session=False,
                    ),
                    session_boundary_time=clock_context.metadata.session_boundary_time,
                    session_bars=_first_observed_session_bars(clock_context.metadata, options),
                    market=str(options.get("market", "equity") or "equity"),
                )
            else:
                plan = build_scheduled_clock_plan(
                    clock_context.source_starts, clock_context.source_ends,
                    trading_windows=view_windows[view],
                    timeframe=size,
                    periods_per_year=_periods_per_year_for_target(
                        size, options, view_windows[view], allow_bars_per_session=False,
                    ),
                    observed_daily_close=first_observed,
                )
            if view in view_symbol_windows:
                distinct, resolved = {}, []
                for windows in view_symbol_windows[view]:
                    signature = pd.util.hash_pandas_object(windows, index=False).values.tobytes()
                    if signature not in distinct:
                        distinct[signature] = build_scheduled_clock_plan(
                            clock_context.source_starts, clock_context.source_ends,
                            trading_windows=windows, timeframe=size,
                            periods_per_year=_periods_per_year_for_target(size, options, windows, allow_bars_per_session=False),
                            observed_daily_close=first_observed,
                        )
                    resolved.append(distinct[signature])
                symbol_plans_by_size[key] = tuple(resolved)
                plan = resolved[0]
            plans_by_size[key] = plan
            clock_views[key] = view
        return key

    external_values: dict[str, tuple[str, str, str]] = {}
    value_file_cache: dict[str, Any] = {}
    data_names = {str(name).lower(): name for name in definitions}
    # ROC30 / MA20 shorthand is the built-in indicator only when neither a Data item nor a data
    # column has that name (L2, as compiler.lower_indicator_calls on the base path).
    preserved_names = {*data_names, *(str(name).lower() for name in (getattr(cache, "extra_matrices", None) or {}))}
    # A call over a Learn output, or a Library item that reads one, keeps its call form (compiler.keep_learn_calls).
    from photontest.learn.spec import learn_aliases

    preserved_names |= learn_reading_names(learn_aliases(options), library)
    if len(data_names) != len(definitions):
        raise ValueError("Data names must be unique ignoring case")
    if data_names.keys() & {str(name).lower() for name in library}:
        raise ValueError("Data and Library names must be distinct")

    def timeframe_extern(node: Expr) -> tuple[str, Expr] | None:
        if not (isinstance(node, FuncCall) and node.name.lower() == "extern"
                and len(node.args) == 2):
            return None
        selector = node.args[0]
        if isinstance(selector, UnaryOp) and selector.op == "~":
            if not isinstance(selector.operand, Variable):
                raise ValueError("timeframe Extern requires a named timeframe")
            return ensure_clock(selector.operand.name), node.args[1]
        return None

    def bind_contexts(
        node: Expr,
        seen: frozenset[str] = frozenset(),
        view=None,
        recursive_names: Mapping[str, str] | None = None,
        lagged_self: frozenset[str] = frozenset(),
        *,
        library_clock: str | None = None,
    ) -> Expr:
        if uses_static_symref:
            from photontest.tf_resolve import resolve_realtest_static_symbols

            node = resolve_realtest_static_symbols(node, symbols)
        recursive_names = recursive_names or {}
        # Unlike a named Data offset, an outer Extern offset belongs to its
        # producer. Preserve that boundary before ordinary market lowering.
        inner = node
        offsets = []
        while isinstance(inner, Offset):
            offsets.append(inner.n)
            inner = inner.expr
        foreign = timeframe_extern(inner)
        if foreign is not None:
            size, expression = foreign
            for offset in reversed(offsets):
                expression = Offset(expression, offset)
            return Variable(register(
                size,
                bind_contexts(
                    expression,
                    seen,
                    recursive_names=recursive_names,
                    lagged_self=lagged_self,
                ),
                clock_read=True,
            ))
        if isinstance(node, Variable) and node.name.lower() in data_names:
            key = node.name.lower()
            if key in seen:
                if key in lagged_self and key in recursive_names:
                    return Variable(recursive_names[key])
                raise ValueError(f"cyclic Data definition {node.name!r}")
            definition = definitions[data_names[key]]
            if not isinstance(definition, Mapping) or not {"expression", "bar_size"} <= set(definition) or set(definition) - {"expression", "bar_size", "session", "value_file"}:
                raise ValueError(f"invalid Data definition {node.name!r}")
            producer_view = definition.get("session", view)
            producer_clock = ensure_clock(definition["bar_size"], producer_view)
            request_name = recursive_data_name(producer_clock, key)
            if "value_file" in definition:
                from photontest.data_value_files import parse_data_value_tags
                parse_data_value_tags(definition["expression"])
                value_name = f"__external_value_{request_name}"
                external_values[value_name] = (
                    definition["value_file"], data_names[key], definition["expression"],
                )
                producer = Variable(value_name)
            else:
                expression = _expand_library_aliases(
                    parse_expression(definition["expression"]), library_asts,
                )
                scalars = build_scalar_env(
                    {}, dict(options.get("parameters") or {}),
                    referenced_asts={key: expression},
                )
                scalars.update(static_data_scalars)
                expression = lower_indicator_calls(
                    substitute_scalars(expression, scalars), preserve_names=preserved_names,
                )
                if not _clock_is_market_pure(expression):
                    raise ValueError(f"Data definition {node.name!r} must be a market expression")
                producer = bind_contexts(expression, seen | {key}, producer_view,
                                         {**recursive_names, key: request_name})
            data = Variable(register(producer_clock, producer, preferred_name=request_name))
            if library_clock is not None and library_clock != producer_clock:
                # Only the Library's test-clock read needs the source-bar mask.
                return Variable(register(producer_clock, data, clock_read=True))
            return data

        def bind_child(child: Expr) -> Expr:
            return bind_contexts(child, seen, view, recursive_names, lagged_self,
                                 library_clock=library_clock)

        if isinstance(node, (BinOp, Compare)):
            return type(node)(node.op, bind_child(node.left), bind_child(node.right))
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, bind_child(node.operand))
        if isinstance(node, Offset):
            return Offset(
                bind_contexts(node.expr, seen, view, recursive_names, seen, library_clock=library_clock),
                bind_child(node.n),
            )
        if isinstance(node, FuncCall):
            if _is_runtime_extern(node):
                return node
            return FuncCall(node.name, tuple(bind_child(arg) for arg in node.args))
        if isinstance(node, CrossAgg):
            return CrossAgg(node.func, tuple(bind_child(arg) for arg in node.args))
        return node

    prepared_clocks = {}

    def generated_clock_cache(frame, plan):
        # aggregate_daily_cache made a complete period x symbol product here.
        # Reuse its OHLCV columns instead of pivoting that product back through pandas.
        from photontest.data_validation import validate_ohlcv_matrices
        from photontest.shared_cache import SharedDataCache

        dates = pd.DatetimeIndex(plan.scheduled_period_ends)
        shape = (len(dates), len(symbols))
        arrays = {
            name: frame[name].to_numpy(dtype=np.float64, copy=False).reshape(shape)
            for name in "OHLCV"
        }
        validate_ohlcv_matrices(
            *(arrays[name] for name in "OHLCV"),
            context="SharedDataCache.from_df", mode="strict",
        )
        if np.any(np.isfinite(arrays["O"]) & ~np.isfinite(arrays["V"])):
            raise ValueError("SharedDataCache.from_df contains non-finite volume values")
        return SharedDataCache(
            **arrays,
            all_dates=dates,
            symbols=list(symbols),
            date_to_row={date: row for row, date in enumerate(dates)},
            symbol_to_col={symbol: col for col, symbol in enumerate(symbols)},
            dtype="float64",
            build_metadata={
                "skipped_symbols": [], "skipped_symbol_count": 0,
                "skipped_symbol_errors": {},
            },
        )

    def prepare_clocks():
        from photontest.engine.source_clock import build_scheduled_bar_context
        for bar_size, representative in plans_by_size.items():
            if bar_size in prepared_clocks:
                continue
            per_symbol = symbol_plans_by_size.get(bar_size)
            grouped = {}
            for column, plan in enumerate(per_symbol or (representative,) * len(symbols)):
                grouped.setdefault(id(plan), (plan, []))[1].append(column)
            contexts = []
            for plan, columns in grouped.values():
                higher_data = aggregate_daily_cache(cache, plan, symbols)
                valid = np.isfinite(higher_data["C"].to_numpy()).reshape(len(plan.scheduled_period_ends), len(symbols))
                view = clock_views[bar_size]
                windows = (view_symbol_windows[view][columns[0]] if view in view_symbol_windows else view_windows[view])
                calendar = (
                    _first_observed_bar_context(plan, clock_context) if first_observed and view is None else
                    build_scheduled_bar_context(plan.scheduled_period_ends, trading_windows=windows,
                                                calendar_timezone=clock_context.calendar_timezone)
                )
                if plan.is_daily:
                    # Date fields name the owning Daily session, including sessions
                    # closing next midnight; event times and availability stay unchanged.
                    from photontest.bar_context import build_bar_context_vectors
                    session_dates = pd.to_datetime(
                        calendar["SessionId"].astype(str), format="%Y%m%d"
                    )
                    daily_calendar = build_bar_context_vectors(session_dates, include_week=uses_week)
                    for name in ("BarDate", "DayOfWeek", "DateMonth", "DateYear", "Day", "RTWeek"):
                        if name not in daily_calendar:
                            continue
                        calendar[name] = daily_calendar[name]
                supplied = _supplied_daily_context(plan, windows, clock_context, options, symbols, view)
                if supplied is not None:
                    plan, higher_data, valid, calendar = supplied
                if uses_week:
                    from photontest.bar_context import realtest_week_numbers

                    calendar["RTWeek"] = realtest_week_numbers(pd.to_datetime(
                        calendar["BarDate"].astype(str), format="%Y%m%d",
                    ))
                contexts.append((plan, np.asarray(columns), higher_data, valid, calendar, windows, supplied is None))
            prepared_clocks[bar_size] = contexts

    if scheduled:
        prepare_clocks()

    decision_names: dict[str, str] = {}
    generated: dict[str, np.ndarray] = {}
    for bar_size, plan in {
        value: plans[index] for index, value in enumerate(bar_sizes) if not unscheduled[index]
    }.items():
        if not scheduled and bar_size == "daily":
            continue
        decision_name = f"__strategy_clock_decision_{bar_size}"
        decision_names[bar_size] = decision_name
        decision_matrix = np.zeros((len(plan.decision_mask), len(symbols)), dtype=bool)
        if scheduled:
            for symbol_plan, columns, _data, valid, _calendar, _windows, _generated in prepared_clocks[bar_size]:
                # A decision reads the period it publishes: its own, or (Q6) the period before
                # the next period's first row it is published on.
                period_index = np.where(symbol_plan.decision_mask, symbol_plan.available_period_index,
                                        symbol_plan.higher_timeframe_row_index)
                assigned = period_index >= 0
                symbol_valid = np.zeros(decision_matrix.shape, dtype=bool)
                symbol_valid[assigned] = valid[period_index[assigned]]
                decision_matrix[:, columns] = (symbol_plan.decision_mask[:, None] & symbol_valid)[:, columns]
        else:
            decision_matrix[:] = np.asarray(plan.decision_mask)[:, None]
        decision_matrix.setflags(write=False)
        generated[decision_name] = decision_matrix

    rewritten: list[Any] = []
    daily_gates: dict[str, tuple[str, str | None]] = {}
    gate_fields = {"entry_setup", "exit_rule", "setup_skip"}
    expression_fields = get_preparable_expression_fields()
    late_names = _late_names(options)
    runtime_names = _RUNTIME_NAMES | late_names.keys()
    for strategy, bar_size, view, skip in zip(strategies, bar_sizes, view_names, unscheduled):
        own_bindings = (
            context_bindings if getattr(strategy, "is_tracker", False) else real_context_bindings
        )
        if skip or (not scheduled and bar_size == "daily" and not own_bindings):
            rewritten.append(strategy)
            continue
        strategy_name = str(getattr(strategy, "name", "strategy"))
        updates: dict[str, Any] = {} if scheduled else {"bar_size": None if bar_size == "daily" else bar_size}
        selector = _selector_contract(strategy)
        sources = [(field, getattr(strategy, field, None)) for field in expression_fields]
        if selector is not None:
            sources.extend(("selector." + key, selector.get(key)) for key in SELECTOR_EXPRESSION_KEYS)
        for field, source in sources:
            if not isinstance(source, str) or not source.strip():
                continue
            # Strategy vars were already substituted (apply_strategy_vars).
            ast = _expand_library_aliases(parse_expression(source), library_asts)
            authored_ast = ast
            scalars = build_scalar_env(
                {}, dict(options.get("parameters") or {}),
                referenced_asts={field: ast},
            )
            scalars.update(static_data_scalars)
            ast = lower_indicator_calls(
                substitute_scalars(ast, scalars), preserve_names=preserved_names,
            )
            if first_observed and view is None or observed_daily(bar_size):
                _reject_observed_forecasts(ast, f"strategy {strategy_name!r} field {field!r}",
                                           getattr(cache, "extra_matrices", None) or ())
            _reject_explicit_clock_forms(ast, strategy=strategy_name, field=field)
            if field == "entry_skip" and getattr(strategy, "entry_skip_each_bar", False):
                # EntrySkipEachBar: the formula runs on the test clock at every bar an order waits.
                # Plain market and static-Extern terms stay on the base path; calendar values, Data
                # items and Extern(~BarSize) bind on the test clock as in a test-clock strategy.
                bound = bind_contexts(ast, view=None)
                if bound != ast or expression_has_clock_context(authored_ast):
                    if not scheduled:
                        raise ValueError(f"strategy {strategy_name!r}: EntrySkipEachBar with a Data item, "
                                         "Extern(~...) or a calendar value needs an intraday test")
                    test_key = ensure_clock(clock_context.test_plan.bar_size)
                    updates[field] = ast_to_string(
                        _rewrite_clock_market_nodes(bound, bar_size=test_key, register=register,
                                                    runtime_names=runtime_names))
                continue
            bound = bind_contexts(ast, view=view)
            if (
                field in _BASE_CLOCK_RUNTIME_FIELDS
                and bar_size == (clock_context.test_plan.bar_size if scheduled else "daily")
                and view is None
                and bound == ast
                and not expression_has_clock_context(authored_ast)
            ):
                continue
            ast = bound
            if field == "daily_setup":
                if not _clock_is_market_pure(ast):
                    raise ValueError("DailySetup must be a market expression")
                daily_name = register(ensure_clock("1d", view), ast)
                gate_name = daily_name + "_prior_session"
                daily_gates[gate_name] = (daily_name, view)
                updates[field] = gate_name
                continue
            source_phase_exit = False
            if field in {"exit_limit", "exit_stop"}:
                timing_field = f"{field}_time"
                global_timing = normalize_exit_order_time(
                    options.get(timing_field),
                    default="intraday",
                    field_name=timing_field,
                )
                effective_timing = normalize_exit_order_time(
                    getattr(strategy, timing_field, None),
                    default=global_timing,
                    field_name=timing_field,
                )
                source_phase_exit = effective_timing in {
                    "this_close",
                    "next_open",
                    "next_close",
                }
            if not source_phase_exit:
                late_read = next((late_names[item.name.lower()] for item in walk(authored_ast)
                                  if isinstance(item, Variable) and item.name.lower() in late_names), None)
                if late_read is not None and (
                    view is not None or bar_size != (clock_context.test_plan.bar_size if scheduled else "daily")
                ):
                    raise ValueError(
                        f"strategy {strategy_name!r} field {field!r} runs on its own clock and reads {late_read}; "
                        "script columns and Learn forecasts run on the test bar size only, so only a strategy on "
                        "the test bar size may read them"
                    )
                ast = _rewrite_clock_market_nodes(
                    ast, bar_size=bar_size, register=register, runtime_names=runtime_names
                )
            if field in gate_fields and bar_size in decision_names:
                ast = BinOp("&", Variable(decision_names[bar_size]), ast)
            if field.startswith("selector."):
                selector[field.split(".", 1)[1]] = ast_to_string(ast)
            else:
                updates[field] = ast_to_string(ast)
        if selector is not None:
            updates["_selector_contract"] = selector
        if is_dataclass(strategy):
            rewritten.append(replace(strategy, **updates))
        else:
            strategy_copy = copy.copy(strategy)
            for key, value in updates.items():
                setattr(strategy_copy, key, value)
            rewritten.append(strategy_copy)

    rewritten_library = dict(library)
    if context_bindings and library_asts:
        test_clock = clock_context.test_plan.bar_size if scheduled else "daily"
        for key, expression in library_asts.items():
            bound = bind_contexts(_expand_library_aliases(expression, library_asts), library_clock=test_clock)
            if bound != expression:
                # Strategy copies were already expanded in their own context.
                rewritten_library[key] = ast_to_string(bound)
    if scheduled:
        prepare_clocks()

    from photontest.tf_resolve import evaluate_tf_expressions as _evaluate_tf_expressions

    # Indicators on a strategy clock come from the base path's builder with
    # the run's indicator options, as analyze_portfolio resolves them.
    base_indicator_options = clock_indicator_options(options)

    # Scratch belongs to this preparation, never to a session or shared cache.
    bar_num_cache = {}

    def evaluate_tf_expressions(*args, **kwargs):
        try:
            return _evaluate_tf_expressions(
                *args, base_indicator_options=base_indicator_options,
                _session_cache_scope=bar_size,
                _bar_num_cache=bar_num_cache,
                incremental=bool(options.get("incremental_preparation", False)),
                use_available_bars=bool(options.get("rt_library_use_available_bars",
                                                    options.get("use_available_bars", False))),
                **kwargs,
            )
        except ValueError as exc:
            raise ValueError(
                f"strategy-clock preparation ({bar_size}) cannot evaluate an expression: {exc}. "
                "The strategy-clock evaluator supports market data, indicators, offsets, "
                "Data items and calendar values; this name or function is not available there"
            ) from exc

    from photontest.engine.analysis import (
        _ROLLING_HELPER_FIELDS,
        RollingHelperRequests,
        materialize_rolling_helpers,
        rewrite_rolling_helpers,
    )

    def prepare_clock_rolling_helpers(nodes, higher_data, extras, calendar, bar_size):
        """Compute PercentRankN/RankN/rolling-pair helpers on this clock's bars.

        ``analyze_portfolio`` already replaced these calls in some fields by
        names the runner fills on the base clock; other fields still carry the
        call. Both use the runner's own rewrite and kernels, fed with operands
        evaluated on the strategy-clock bars.
        """
        found = {field: list(getattr(rolling_helpers, field, None) or ()) for field in _ROLLING_HELPER_FIELDS}
        rewritten_nodes = {}
        for key, node in nodes.items():
            rewritten_nodes[key], local = rewrite_rolling_helpers(node)
            for field in _ROLLING_HELPER_FIELDS:
                found[field].extend(getattr(local, field))
        by_name = {request.name: request for requests in found.values() for request in requests}
        pending = [
            item.name for node in rewritten_nodes.values() for item in walk(node)
            if isinstance(item, Variable) and item.name in by_name
        ]
        needed: set[str] = set()
        while pending:
            name = pending.pop()
            if name in needed:
                continue
            needed.add(name)
            request = by_name[name]
            for operand in (
                getattr(request, "inner_expr", None),
                getattr(request, "left_expr", None),
                getattr(request, "right_expr", None),
            ):
                if operand is not None:
                    pending.extend(
                        item.name for item in walk(parse_expression(operand))
                        if isinstance(item, Variable) and item.name in by_name
                    )
        if not needed:
            return rewritten_nodes
        helpers: dict[str, np.ndarray] = {}

        def evaluate_operand(expression: str, label: str) -> np.ndarray:
            operand = _expand_library_aliases(parse_expression(expression), library_asts)
            if observed_daily(bar_size):
                _reject_observed_forecasts(operand, f"{bar_size} clock operand {expression!r}",
                                           getattr(cache, "extra_matrices", None) or ())
            scalars = build_scalar_env(
                {}, dict(options.get("parameters") or {}), referenced_asts={label: operand},
            )
            scalars.update(static_data_scalars)
            operand = lower_indicator_calls(
                substitute_scalars(operand, scalars), preserve_names=preserved_names,
            )
            return evaluate_tf_expressions(
                higher_data,
                {label: operand},
                symbols,
                dtype="float64",
                extra_matrices={**extras, **helpers},
                bar_context=calendar,
                strict=True,
                rank_mode=str(options.get("rt_rank_mode", "default")),
            )[label]

        selected = RollingHelperRequests(**{
            field: [request for request in found[field] if request.name in needed]
            for field in _ROLLING_HELPER_FIELDS
        })
        materialize_rolling_helpers(selected, helpers, evaluate_operand)
        extras.update(helpers)
        return rewritten_nodes

    diagnostics: list[PreparationDiagnostic] = []
    retained_bytes = sum(matrix.nbytes for matrix in generated.values())
    raw_evaluated = {}
    pending = dict(requests)
    request_names = {name for name, _node in requests.values()}
    request_clocks = {name: size for (size, _key), (name, _node) in requests.items()}
    source_grid_names = {daily_name for daily_name, _view in daily_gates.values()}
    for strategy in rewritten:
        sources = [getattr(strategy, field, None) for field in expression_fields]
        selector = _selector_contract(strategy)
        if selector is not None:
            sources.extend(selector.get(key) for key in SELECTOR_EXPRESSION_KEYS)
        for source in sources:
            if isinstance(source, str) and source.strip():
                source_grid_names.update(
                    item.name for item in walk(parse_expression(source))
                    if isinstance(item, Variable) and item.name in request_names
                )
    for source in rewritten_library.values():
        if isinstance(source, str) and source.strip():
            source_grid_names.update(
                item.name for item in walk(parse_expression(source))
                if isinstance(item, Variable) and item.name in request_names
            )
    has_cross_clock_reads = False
    for (size, _key), (_name, node) in requests.items():
        dependencies = {
            item.name for item in walk(node)
            if isinstance(item, Variable) and item.name in request_names
        }
        cross_clock = {name for name in dependencies if request_clocks[name] != size}
        has_cross_clock_reads |= bool(cross_clock)
        source_grid_names.update(cross_clock)
    source_shape = cache.C.shape
    source_bars = bar_rows(cache.C) if clock_read_names or has_cross_clock_reads else None
    if source_bars is not None and source_bars.all():
        source_bars = None
    storage_dtypes = {
        name: _clock_storage_dtype(node) for name, node in requests.values()
    }
    identity_rows = np.arange(source_shape[0], dtype=np.int32)
    identity_rows.setflags(write=False)
    output_bytes = len(source_grid_names) * int(source_shape[0]) * int(source_shape[1]) * 8
    scratch_dir = (
        _clock_scratch_dir(options, output_bytes)
        if os.name == "posix" and output_bytes >= _CLOCK_SPILL_THRESHOLD_BYTES
        else None
    )
    completed_names = set(generated)
    producer_caches = {}
    period_stamps = {}
    producer_extras = {}
    # A clock's raw period values are read only by later requests on that clock
    # and by DailySetup gates; keep each until its last reader has run.
    raw_dependencies = {
        key: {
            item.name for item in walk(node)
            if isinstance(item, Variable) and item.name in request_names and item.name != name
        }
        for key, (name, node) in requests.items()
    }
    raw_readers: dict[str, int] = {}
    for dependencies in raw_dependencies.values():
        for dependency in dependencies:
            raw_readers[dependency] = raw_readers.get(dependency, 0) + 1
    gate_sources = {daily_name for daily_name, _view in daily_gates.values()}
    while pending:
        ready = {
            key: value for key, value in pending.items()
            if all(not isinstance(item, Variable) or item.name not in request_names
                   or item.name in completed_names or item.name == value[0]
                   for item in walk(value[1]))
        }
        if not ready:
            raise ValueError("cyclic Data/Extern clock dependency")
        for bar_size in sorted({key[0] for key in ready}):
            contexts = prepared_clocks[bar_size] if scheduled else [
                (plans_by_size[bar_size], np.arange(len(symbols)), None, None, None, None, False)
            ]
            per_symbol = symbol_plans_by_size.get(bar_size)
            compact_parts: dict[str, list[tuple[StrategyClockPlan, np.ndarray, np.ndarray, np.ndarray]]] = {}
            compact_clock = scheduled and all(
                4 * len(plan.period_identity) < source_shape[0]
                for plan, *_rest in contexts
            )
            for plan, columns, higher_data, end_valid, calendar, windows, generated_dense in contexts:
                stamp = None
                if scheduled:
                    # A context's period stamps never change between rounds.
                    stamp = period_stamps.get(id(higher_data))
                    if stamp is None:
                        stamp = pd.DatetimeIndex(higher_data.index.get_level_values(0).unique())
                        period_stamps[id(higher_data)] = stamp
                calendar_stamp = stamp
                if not scheduled:
                    higher_data = aggregate_daily_cache(cache, plan, symbols)
                    end_valid = period_end_validity(cache, plan)
                    stamp = pd.DatetimeIndex(higher_data.index.get_level_values(0).unique())
                    # The aggregate is keyed by each period's first day; calendar
                    # values describe its closing day, as RealTest's BarDate does
                    # for non-daily bars ("the closing date of the bar").
                    daily_dates = pd.DatetimeIndex(np.asarray(getattr(cache, "all_dates")))
                    period_rows = np.asarray(plan.higher_timeframe_row_index)
                    calendar_stamp = pd.DatetimeIndex([
                        daily_dates[rows[-1]]
                        for rows in (np.flatnonzero(period_rows == period) for period in range(len(plan.period_identity)))
                        if len(rows)
                    ])
                    if len(calendar_stamp) != len(stamp):
                        raise ValueError("strategy-clock periods and their closing dates do not align")
                    from photontest.bar_context import build_bar_context_vectors
                    calendar = build_bar_context_vectors(calendar_stamp, include_week=uses_week)
                producer_cache = None
                if scheduled:
                    frame_id = id(higher_data)
                    producer_cache = producer_caches.get(frame_id)
                    if producer_cache is None:
                        from photontest.shared_cache import SharedDataCache

                        producer_cache = (
                            generated_clock_cache(higher_data, plan)
                            if generated_dense else
                            SharedDataCache.from_df(higher_data, dtype="float64")
                        )
                        producer_caches[frame_id] = producer_cache
                calendar = dict(calendar)
                if scheduled and stamp.tz is not None:
                    stamp = stamp.tz_convert(clock_context.calendar_timezone)
                    calendar_stamp = stamp
                calendar["Hour"] = np.asarray(calendar_stamp.hour)
                calendar["Minute"] = np.asarray(calendar_stamp.minute)
                if scheduled:
                    calendar["BarTime"] = np.asarray(stamp.hour) * 100 + np.asarray(stamp.minute)
                calendar["BarDateTime"] = (
                    np.asarray(calendar_stamp.year, dtype=np.int64) * 100000000
                    + np.asarray(calendar_stamp.month) * 1000000 + np.asarray(calendar_stamp.day) * 10000
                    + np.asarray(calendar_stamp.hour) * 100 + np.asarray(calendar_stamp.minute)
                )
                if scheduled and not plan.is_daily and plan.bar_size not in {"1w", "1mo"}:
                    session_ids = np.asarray(calendar["SessionId"])
                    if first_observed and clock_views[bar_size] is None:
                        from photontest.bar_context import parse_session_boundary_minutes, session_start_instants
                        # Native full-session SessionMin uses the logical day start,
                        # independently of the first-observation aggregation anchor.
                        days = pd.DatetimeIndex(pd.to_datetime(session_ids.astype(str), format="%Y%m%d"))
                        minutes = parse_session_boundary_minutes(clock_context.metadata.session_boundary_time)
                        if stamp.tz is not None:
                            starts = session_start_instants(days, minutes, stamp.tz)
                        else:
                            starts = days + pd.Timedelta(minutes=minutes)
                    else:
                        session_starts = windows.groupby("session_id", sort=False)["start"].min()
                        starts = pd.DatetimeIndex([session_starts.loc[value] for value in session_ids])
                    calendar["SessionMin"] = (
                        plan.scheduled_period_ends.as_unit("ns").asi8 - starts.as_unit("ns").asi8
                    ) / 60_000_000_000
                    session_bar = np.zeros(end_valid.shape, dtype=np.int32)
                    counts = np.zeros(len(symbols), dtype=np.int32)
                    for row in range(len(session_ids)):
                        if row == 0 or session_ids[row] != session_ids[row - 1]:
                            counts[:] = 0
                        counts += end_valid[row]
                        session_bar[row] = counts
                    calendar["SessionBar"] = session_bar
                else:
                    calendar["SessionMin"] = np.zeros(len(end_valid), dtype=np.int32)
                    calendar["SessionBar"] = np.zeros(len(end_valid), dtype=np.int32)
                calendar.update({
                    name: np.full(len(end_valid), value)
                    for name, value in (
                        ("BarsPerYear", plan.bars_per_year),
                        ("BarsPerQuarter", plan.bars_per_quarter),
                        ("BarsPerMonth", plan.bars_per_month),
                        ("BarsPerWeek", plan.bars_per_week),
                    )
                })
                requests_for_size = {
                    key: node for (size, key), (_name, node) in ready.items() if size == bar_size
                }
                # Incomplete Daily parents stay unavailable through the existing
                # completed-period broadcast; they do not invalidate earlier data.
                parent_requests = {
                    name: node for (size, _key), (name, node) in requests.items() if size == bar_size
                }

                def reads_current_parent_ma(node, in_ma=False, seen=frozenset()):
                    if isinstance(node, Offset) and isinstance(node.n, Number) and node.n.value > 0:
                        return False
                    if isinstance(node, Variable):
                        if in_ma and node.name.upper() in {"O", "H", "L", "C", "V"}:
                            return True
                        if in_ma and node.name in parent_requests and node.name not in seen:
                            return reads_current_parent_ma(parent_requests[node.name], True, seen | {node.name})
                        return False
                    if isinstance(node, (BinOp, Compare)):
                        return (reads_current_parent_ma(node.left, in_ma, seen)
                                or reads_current_parent_ma(node.right, in_ma, seen))
                    if isinstance(node, UnaryOp):
                        return reads_current_parent_ma(node.operand, in_ma, seen)
                    if isinstance(node, Offset):
                        return reads_current_parent_ma(node.expr, in_ma, seen)
                    if isinstance(node, (FuncCall, CrossAgg)):
                        in_ma = in_ma or (isinstance(node, FuncCall) and node.name.lower() == "rt_ma")
                        return any(reads_current_parent_ma(child, in_ma, seen) for child in node.args)
                    return False

                if (plan.is_daily and (options.get("tf_data") or {}).get("1d") is not None
                        and not bool(options.get("rt_library_use_available_bars", options.get("use_available_bars", False)))
                        and len(plan.period_complete) and not plan.period_complete[-1]
                        and any(reads_current_parent_ma(node) for node in requests_for_size.values())):
                    # Native independently bounded parent MA warmup also differs
                    # from the retained parent history. Keep that existing refusal
                    # without rejecting completed-only price/volume consumers.
                    raise ValueError(
                        "Native RealTest Daily parent MA warmup is unsettled and terminal "
                        "session completion is unproven; use a declared calendar/session boundary"
                    )
                session_names = sorted({
                    _SESSION_OHL_NAMES[item.name.lower()]
                    for node in requests_for_size.values() for item in walk(node)
                    if isinstance(item, Variable) and item.name.lower() in _SESSION_OHL_NAMES
                })
                if session_names:
                    reason = (
                        f"a {plan.bar_size} bar spans several sessions, so it has no single session open, high, "
                        "low or VWAP"
                        if plan.bar_size in {"weekly", "monthly", "1w", "1mo"}
                        else "session open, high, low and VWAP are prepared only on the base clock"
                    )
                    raise ValueError(
                        f"{', '.join(session_names)} cannot be evaluated on the {plan.bar_size} strategy clock: "
                        f"{reason}. Use O, H or L of the strategy bar instead"
                    )
                extern_nodes: dict[tuple[str, str], Expr] = {}
                for node in requests_for_size.values():
                    for item in walk(node):
                        if isinstance(item, FuncCall) and item.name.lower() == "extern":
                            if len(item.args) != 2:
                                raise ValueError("Extern requires exactly symbol and expression arguments")
                            symbol = _symbol_from_node(item.args[0]).upper()
                            inner = item.args[1]
                            _validate_inner(inner)
                            if symbol not in {value.upper() for value in symbols}:
                                raise ValueError(f"Extern symbol {symbol!r} is absent from the daily grid")
                            extern_nodes[(symbol, ast_to_string(inner))] = inner
                extras: dict[str, np.ndarray] = {}
                required_external = {
                    item.name for node in requests_for_size.values() for item in walk(node)
                    if isinstance(item, Variable) and item.name in external_values
                }
                for value_name in required_external:
                    from photontest.data_value_files import (
                        read_data_value_file, align_data_value_file, parse_data_value_tags,
                    )
                    path, field, tags = external_values[value_name]
                    if path not in value_file_cache:
                        value_frame = read_data_value_file(path)
                        value_columns = {str(name).casefold() for name in value_frame.columns}
                        # The separate-file native probe still drops the gap value
                        # when its CSV contains both raw and aligned item names.
                        alignment_modes = {parse_data_value_tags(definition["expression"])["align"]
                                           for name, definition in definitions.items()
                                           if name.casefold() in value_columns and isinstance(definition, Mapping)
                                           and definition.get("value_file")}
                        value_frame.attrs["mixed_alignment"] = len(alignment_modes) > 1
                        value_file_cache[path] = value_frame
                    # Date-only Daily records belong to the owning session, even
                    # when the completed bar is labelled at next-day midnight.
                    # Weekly/monthly bars are keyed by their closing day, so a
                    # record dated D lands on the bar that closes on or after D.
                    value_dates = (
                        pd.DatetimeIndex(pd.to_datetime(calendar["SessionId"].astype(str), format="%Y%m%d"))
                        if plan.is_daily and scheduled else calendar_stamp
                    )
                    value_frame = value_file_cache[path]
                    value_tags = parse_data_value_tags(tags)
                    if plan.bar_size in {"weekly", "monthly", "1w", "1mo"} and value_tags["align"]:
                        # Photon period records retain next-closing-day alignment.
                        # Imported RTS refuses Weekly/Monthly DVF at import time.
                        stamps = pd.DatetimeIndex(value_frame["Date"])
                        closing_dates = value_dates.tz_localize(None) if value_dates.tz is not None else value_dates
                        positions = closing_dates.searchsorted(stamps, side="left")
                        columns = pd.Index(symbols).get_indexer(value_frame["Symbol"])
                        keep = (columns >= 0) & (positions < len(value_dates))
                        for column in range(len(symbols)):
                            physical = np.flatnonzero(end_valid[:, column])
                            selected = columns == column
                            if len(physical):
                                keep[selected] &= ((stamps[selected] >= closing_dates[physical[0]])
                                                   & (stamps[selected] <= closing_dates[physical[-1]]))
                            else:
                                keep[selected] = False
                        value_frame = value_frame.loc[keep].copy()
                        value_frame["Date"] = closing_dates[positions[keep]]
                    extras[value_name] = align_data_value_file(
                        value_frame, field, value_dates, symbols, end_valid,
                        intraday=not plan.is_daily and plan.bar_size not in {"weekly", "monthly", "1w", "1mo"},
                        **value_tags,
                    )
                context_extras = producer_extras.get(id(plan))
                if context_extras is None:
                    period_rows = np.full(len(end_valid), -1, dtype=int)
                    for row, period in enumerate(plan.higher_timeframe_row_index):
                        if period >= 0:
                            period_rows[period] = row
                    selected = period_rows >= 0
                    base_extras = {}
                    if "is_in_universe" not in higher_data.columns:
                        base_extras["is_in_universe"] = end_valid.astype(float)
                    extra_matrices = getattr(cache, "extra_matrices", None) or {}
                    if extra_matrices:
                        # A data column is read at the symbol's last real bar of the period, the bar
                        # its period close comes from (aggregate_daily_cache); a symbol without a
                        # period bar has no value.
                        period_index = np.asarray(plan.higher_timeframe_row_index)
                        assigned = period_index >= 0
                        real = assigned[:, None] & np.logical_and.reduce([
                            np.isfinite(np.asarray(getattr(cache, field))) for field in "OHLCV"
                        ])
                        # each row: the symbol's last real row up to it; a period's rows are one block
                        last_real = np.where(real, np.arange(len(real), dtype=np.int32)[:, None], np.int32(-1))
                        np.maximum.accumulate(last_real, axis=0, out=last_real)
                        periods, first = np.unique(period_index[assigned], return_index=True)
                        first_rows = np.full(len(end_valid), -1)
                        first_rows[periods] = np.flatnonzero(assigned)[first]
                        last_rows = np.full(end_valid.shape, -1)
                        last_rows[selected] = last_real[period_rows[selected]]
                        last_rows[last_rows < first_rows[:, None]] = -1
                        has_bar = (last_rows >= 0) & end_valid
                        bar_rows_at, bar_columns = last_rows[has_bar], np.nonzero(has_bar)[1]
                    events = (_datasets.event_columns(cache) if any(
                        str(name).lower().startswith(_datasets.COLUMN_PREFIX) for name in extra_matrices)
                        else frozenset())
                    for name, source_values in extra_matrices.items():
                        if name in higher_data.columns:
                            continue
                        if str(name).lower() in events:
                            # A StoreValue event column is the sum over the symbol's real bars of the period
                            # (datasets.period_values): every event published inside the period, none twice.
                            width = real.shape[1]
                            owner = np.where(real, period_index[:, None] * width + np.arange(width), -1)
                            sums = _datasets.period_values(np.asarray(source_values).ravel(), real.ravel(),
                                                           owner.ravel(), end_valid.size,
                                                           event=True).reshape(end_valid.shape)
                            base_extras[name] = np.where(has_bar, sums, np.nan)
                            continue
                        values = np.full(end_valid.shape, np.nan)
                        values[has_bar] = source_values[bar_rows_at, bar_columns]
                        base_extras[name] = values
                    context_extras = period_rows, selected, base_extras
                    producer_extras[id(plan)] = context_extras
                period_rows, selected, base_extras = context_extras
                extras.update(base_extras)
                slots = np.flatnonzero(selected)
                rows = period_rows[slots]
                dependencies = {name for key in requests_for_size for name in raw_dependencies[(bar_size, key)]}
                for name in dependencies:
                    same_clock = request_clocks[name] == bar_size
                    if same_clock and not per_symbol:
                        extras[name] = raw_evaluated[(bar_size, id(plan), name)]
                        continue
                    values = np.full(end_valid.shape, np.nan)
                    if same_clock:
                        # Each symbol publishes its own completed period. An empty period
                        # stays empty here, while resting order levels use the carried projection.
                        for producer, producer_cols, _data, valid, *_rest in contexts:
                            periods = producer.available_period_index[rows]
                            visible = (periods >= 0) & (producer.higher_timeframe_row_index[rows] >= 0)
                            cells = np.ix_(periods[visible], producer_cols)
                            raw = raw_evaluated[(bar_size, id(producer), name)]
                            values[np.ix_(slots[visible], producer_cols)] = np.where(valid[cells], raw[cells], np.nan)
                    else:
                        sampled = generated[name][rows]
                        # Apply the cross-clock mask at the read, leaving the shared projection intact.
                        if source_bars is not None:
                            sampled = np.where(source_bars[rows], sampled, np.nan)
                        values[slots] = sampled
                    extras[name] = values
                extern_names: dict[tuple[str, str], str] = {}
                if extern_nodes:
                    evaluated_extern = evaluate_tf_expressions(
                        higher_data,
                        {f"extern_{index}": node for index, node in enumerate(extern_nodes.values())},
                        symbols,
                        dtype="float64", extra_matrices=extras, prebuilt_cache=producer_cache,
                        bar_context=calendar, strict=True,
                        rank_mode=str(options.get("rt_rank_mode", "default")),
                    )
                    symbol_lookup = {symbol.upper(): index for index, symbol in enumerate(symbols)}
                    for index, ((symbol, canonical), _node) in enumerate(extern_nodes.items()):
                        digest = hashlib.sha256(f"{symbol}\0{canonical}".encode()).hexdigest()[:12]
                        name = f"__strategy_clock_extern_{digest}"
                        column = evaluated_extern[f"extern_{index}"][:, symbol_lookup[symbol]]
                        # RealTest: a reference to a symbol on a date where it has no bar returns nan
                        # (realtest_guide.txt 13158, 9531-9532), whatever the formula (BarDateTime, NoNaN, a window)
                        column = np.where(end_valid[:, symbol_lookup[symbol]], column, np.nan)
                        extras[name] = np.broadcast_to(column[:, None], (len(column), len(symbols))).copy()
                        extern_names[(symbol, canonical)] = name
                rewritten_requests = {
                    key: _rewrite_clock_extern_nodes(node, extern_names)
                    for key, node in requests_for_size.items()
                }
                rewritten_requests = prepare_clock_rolling_helpers(
                    rewritten_requests, higher_data, extras, calendar, bar_size,
                )
                recursive_requests = {}
                ordinary_requests = {}
                for key, node in rewritten_requests.items():
                    request_name = requests[(bar_size, key)][0]
                    target = (
                        recursive_requests
                        if any(
                            isinstance(item, Variable) and item.name == request_name
                            for item in walk(node)
                        )
                        else ordinary_requests
                    )
                    target[key] = node
                # Strict on every clock: a row that fails to evaluate (such as an
                # unknown name) would otherwise leave NaN, which gates read as true.
                evaluated = evaluate_tf_expressions(
                    higher_data,
                    ordinary_requests,
                    symbols,
                    dtype="float64",
                    storage_dtypes={
                        key: storage_dtypes[requests[(bar_size, key)][0]]
                        for key in ordinary_requests
                    },
                    extra_matrices=extras,
                    prebuilt_cache=producer_cache,
                    bar_context=calendar,
                    strict=True,
                    rank_mode=str(options.get("rt_rank_mode", "default")),
                )
                if recursive_requests:
                    from photontest.engine.library import resolve_library

                    for key, node in recursive_requests.items():
                        request_name = requests[(bar_size, key)][0]
                        dependencies = {
                            item.name: Variable(item.name)
                            for item in walk(node)
                            if isinstance(item, Variable) and item.name != request_name
                        }
                        dependencies.setdefault("C", Variable("C"))
                        base_matrices = evaluate_tf_expressions(
                            higher_data,
                            dependencies,
                            symbols,
                            dtype="float64", prebuilt_cache=producer_cache,
                            extra_matrices=extras,
                            bar_context=calendar,
                            strict=True,
                            rank_mode=str(options.get("rt_rank_mode", "default")),
                        )
                        resolved = resolve_library(
                            {request_name: ast_to_string(node)},
                            base_matrices,
                            symbols=symbols,
                            rank_mode=str(options.get("rt_rank_mode", "default")),
                            parsed_asts={request_name: node},
                            dtype=np.float64,
                            roc_use_available_bars=base_indicator_options["roc_use_available_bars"],
                            use_available_bars=bool(options.get("rt_library_use_available_bars",
                                                                options.get("use_available_bars", False))),
                        )
                        evaluated[key] = np.asarray(
                            resolved[request_name], dtype=storage_dtypes[request_name],
                        )
                # Each matrix is released once stored or broadcast. Broadcasts are
                # setup tasks; each writes only its own output's columns.
                broadcasts = []
                for key in list(evaluated):
                    period_values = evaluated.pop(key)
                    name = requests[(bar_size, key)][0]
                    if raw_readers.get(name) or name in gate_sources:
                        raw_evaluated[(bar_size, id(plan), name)] = period_values
                    if name in source_grid_names:
                        # A reader on another clock gets the symbol's last own period. A DailySetup gate
                        # keeps the published day: it decides, and no decision is taken on a day without a bar.
                        read_values, read_valid = (
                            (period_values, end_valid) if name in gate_sources
                            else own_period_values(period_values, end_valid, plan, columns, cache.C)
                        )
                        if compact_clock and name not in generated:
                            compact_parts.setdefault(name, []).append(
                                (plan, columns, read_values, read_valid)
                            )
                        else:
                            if name not in generated:
                                generated[name] = _clock_output_matrix(
                                    source_shape, scratch_dir, storage_dtypes[name],
                                )
                            broadcasts.append(SetupTask(
                                partial(
                                    broadcast_completed_period_values,
                                    read_values, plan, read_valid,
                                    output=generated[name], columns=columns,
                                    source_bars=source_bars if name in clock_read_names else None,
                                ),
                                nbytes=matrix_bytes(source_shape),
                            ))
                period_values = None
                run_tasks(broadcasts)
                # Drop this context's matrices before the next evaluation.
                evaluated = extras = broadcasts = evaluated_extern = None
                diagnostics.append(PreparationDiagnostic(
                    code="strategy_clock_prepared",
                    message=(
                        f"bar_size={bar_size} expressions={len(requests_for_size)} "
                        f"decision_rows={int(np.count_nonzero(plan.decision_mask))} "
                        f"leading_incomplete={plan.leading_incomplete} "
                        f"trailing_incomplete={plan.trailing_incomplete}"
                    ),
                ))
            def compact_or_dense(name, groups):
                dtype = storage_dtypes[name]
                bars = source_bars if name in clock_read_names else None
                compact = ClockRows.from_groups(tuple(groups), source_shape, dtype=dtype, source_bars=bars)
                if dtype == np.float32:
                    return compact
                if 2 * compact.nbytes < source_shape[0] * source_shape[1] * 8:
                    return compact
                dense = _clock_output_matrix(source_shape, scratch_dir)
                for group_plan, columns, values, valid in groups:
                    broadcast_completed_period_values(
                        values, group_plan, valid, output=dense, columns=columns, source_bars=bars,
                    )
                return dense

            generated.update(zip(compact_parts, run_tasks([
                SetupTask(partial(compact_or_dense, name, groups), nbytes=matrix_bytes(source_shape))
                for name, groups in compact_parts.items()
            ])))
            # Use the existing mapped representation to expose float64 reads.
            # Leaving a float32 ndarray in the expression environment would
            # change NumPy arithmetic between it and another float32 operand.
            for (size, key), (name, _node) in ready.items():
                if size == bar_size and isinstance(generated.get(name), np.ndarray):
                    values = generated[name]
                    if values.dtype == np.float32:
                        values.setflags(write=False)
                        generated[name] = ClockRows(values, identity_rows)
            compact_parts = None
            for (size, key), (name, _node) in ready.items():
                if size == bar_size:
                    completed_names.add(name)
                    pending.pop((size, key))
                    for dependency in raw_dependencies[(size, key)]:
                        raw_readers[dependency] -= 1
                        if not raw_readers[dependency] and dependency not in gate_sources:
                            for raw_key in [k for k in raw_evaluated if k[2] == dependency]:
                                del raw_evaluated[raw_key]
    # Release shared scratch before compilation; generated outputs retain
    # any sampled matrices they actually need.
    producer_extras.clear()
    context_extras = base_extras = None
    for gate_name, (daily_name, view) in daily_gates.items():
        daily_values = generated[daily_name]
        gate = np.zeros(daily_values.shape, dtype=bool)
        if scheduled:
            daily_key = clock_key("1d", view)
            for plan, columns, _data, _valid, _calendar, windows, _generated in prepared_clocks[daily_key]:
                starts = pd.DatetimeIndex(windows["start"]).as_unit("ns").asi8
                ends = pd.DatetimeIndex(windows["end"]).as_unit("ns").asi8
                source_starts = clock_context.source_starts.as_unit("ns").asi8
                source_ends = clock_context.source_ends.as_unit("ns").asi8
                owners = starts.searchsorted(source_starts, side="right") - 1
                inside = owners >= 0
                inside[inside] &= source_ends[inside] <= ends[owners[inside]]
                session_ids = np.full(len(owners), -1, dtype=np.int64)
                session_ids[inside] = windows["session_id"].to_numpy()[owners[inside]]
                daily_raw = raw_evaluated[(daily_key, id(plan), daily_name)]
                completed_ends = pd.DatetimeIndex(plan.scheduled_period_ends).as_unit("ns").asi8
                # Freeze at this symbol's first eligible bar, even when rows
                # outside its window followed the preceding Daily close.
                for session_id in np.unique(session_ids[inside]):
                    rows = np.flatnonzero(session_ids == session_id)
                    previous = completed_ends.searchsorted(source_starts[rows[0]], side="right") - 1
                    if previous >= 0 and plan.period_complete[previous]:
                        value = daily_raw[previous, columns]
                        gate[np.ix_(rows, columns)] = _valid[previous, columns] & np.isfinite(value) & (value != 0)
        else:
            gate[1:] = np.isfinite(daily_values[:-1]) & (daily_values[:-1] != 0)
        gate.setflags(write=False)
        generated[gate_name] = gate
        retained_bytes += gate.nbytes
    for matrix in generated.values():
        if isinstance(matrix, np.ndarray):
            matrix.setflags(write=False)
    retained_bytes = sum(matrix.nbytes for matrix in generated.values())
    plans = tuple(None if skip else plan for plan, skip in zip(plans, unscheduled))
    return rewritten, generated, plans, diagnostics, retained_bytes, len(requests), rewritten_library


def clock_indicator_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """compute_indicators keyword arguments for the run's indicator options, as analyze_portfolio
    resolves them: strategy clocks, Data clocks and Daily()/TF() wrappers build with these."""
    adx_available = options.get("rt_adx_use_available_bars")
    return {
        "use_available_bars": bool(options.get("rt_use_available_bars", True)),
        "roc_use_available_bars": bool(options.get("_roc_use_available_bars", False)),
        "adx_use_available_bars": None if adx_available is None else bool(adx_available),
        "adx_realtest_seed": str(options.get("rt_adx_seed_mode", "photon")).lower() == "realtest",
    }


def prepare_expressions(
    strategies: Any,
    library: Mapping[str, Any] | None,
    cache: Any,
    *,
    options: Mapping[str, Any] | None,
    clock_context: Any = None,
    unscheduled_strategies: tuple[bool, ...] | None = None,
    rolling_helpers: Any = None,
    bar_label: str | None = None,
    source_timezone: str | None = None,
) -> PreparedProgram:
    """Prepare expression-backed data once before compilation and execution.

    ``unscheduled_strategies`` flags strategies that keep the single-clock path
    (no clock plan, expressions unchanged) inside a scheduled clock context.

    ``rolling_helpers`` holds the PercentRankN/RankN/rolling-pair requests that
    ``analyze_portfolio`` hoisted out of the strategies; strategy clocks
    recompute the ones they read on their own bars. ``bar_label`` is the bar edge
    the data declares (``options['bar_label']`` when unset); with a declared
    calendar it places intraday bars in their sessions for the timeframe roll-up.
    """

    opts = dict(options or {})
    started = perf_counter()
    strategy_list = (
        list(strategies) if isinstance(strategies, (list, tuple)) else [strategies]
    )
    strategy_scope_names = {
        str(getattr(strategy, "name", "")).strip().lower()
        for strategy in strategy_list
        if str(getattr(strategy, "name", "")).strip()
    }
    stats_groups = opts.get("stats_groups", {})
    if isinstance(stats_groups, Mapping):
        strategy_scope_names.update(str(name).strip().lower() for name in stats_groups)
    elif isinstance(stats_groups, (list, tuple)):
        strategy_scope_names.update(
            str(group.get("name", "")).strip().lower()
            for group in stats_groups
            if isinstance(group, Mapping) and str(group.get("name", "")).strip()
        )
    strategy_scope_names.add("combined")
    for strategy in strategy_list:
        for field in get_preparable_expression_fields():
            source = getattr(strategy, field, None)
            if not isinstance(source, str) or "extern" not in source.lower():
                continue
            for node in walk(parse_expression(source)):
                if not (
                    isinstance(node, FuncCall)
                    and node.name.lower() == "extern"
                    and len(node.args) == 2
                    and isinstance(node.args[0], Variable)
                    and node.args[0].name.startswith("@")
                ):
                    continue
                ref = node.args[0].name[1:].strip().lower()
                if ref not in strategy_scope_names:
                    raise ValueError(
                        f"unknown strategy reference {node.args[0].name!r} in "
                        f"{getattr(strategy, 'name', '<unnamed>')}.{field}"
                    )
    symbols = [str(symbol) for symbol in getattr(cache, "symbols", [])]
    timing_identity = str(opts.get("timeframe", "1d"))
    (
        clock_strategies,
        clock_generated,
        clock_plans,
        clock_diagnostics,
        clock_bytes,
        clock_request_count,
        clock_library,
    ) = _prepare_strategy_clock_expressions(
        strategy_list,
        dict(library or {}),
        cache,
        opts,
        clock_context,
        unscheduled_strategies,
        rolling_helpers,
    )
    extern_strategies, extern_library, extern_requests = _rewrite_extern_sources(
        clock_strategies, clock_library, symbols, timing_identity
    )
    extern_generated, extern_diagnostics, extern_bytes = _evaluate_extern_requests(
        extern_requests, cache,
        roc_use_available_bars=bool(opts.get("_roc_use_available_bars", False)),
        use_available_bars=bool(options.get("rt_library_use_available_bars",
                                            options.get("use_available_bars", False))),
    )

    rewritten_strategies, rewritten_library, mtf_generated, mtf_requests = resolve_mtf(
        extern_strategies,
        extern_library,
        cache,
        # The cache retains source rows even when the test clock is coarser.
        base_tf=(clock_context.metadata.source_timeframe
                 if clock_context is not None else timing_identity),
        market=str(opts.get("market", "equity")),
        bars_per_session=opts.get("bars_per_session"),
        tf_data=opts.get("tf_data"),
        session_boundary_time=opts.get("session_boundary_time"),
        calendar=opts.get("calendar") or None,
        bar_label=bar_label or opts.get("bar_label"),
        # The source's declared timezone places the session boundary.
        timezone=source_timezone or opts.get("timezone"),
        use_available_bars=bool(opts.get("rt_library_use_available_bars",
                                        opts.get("use_available_bars", False))),
        base_indicator_options=clock_indicator_options(opts),
    )
    generated = {**clock_generated, **extern_generated, **mtf_generated}
    immutable_generated: dict[str, np.ndarray | ClockRows] = {}
    for name in sorted(generated):
        matrix = generated[name]
        if isinstance(matrix, np.ndarray):
            matrix.setflags(write=False)
        immutable_generated[name] = matrix

    diagnostics = [*clock_diagnostics, *extern_diagnostics]
    if mtf_generated:
        diagnostics.append(
            PreparationDiagnostic(
                code="mtf_prepared",
                message=f"prepared {len(mtf_requests)} MTF request(s) into {len(mtf_generated)} generated matrix/matrices",
            )
        )
    elapsed = perf_counter() - started
    resources = PreparationResourceStatistics(
        prepared_request_count=clock_request_count + len(extern_requests) + len(mtf_requests),
        generated_matrix_count=len(immutable_generated),
        generated_matrix_bytes=clock_bytes + extern_bytes
        + sum(matrix.nbytes for matrix in mtf_generated.values()),
        elapsed_seconds=elapsed,
    )
    return PreparedProgram(
        strategies=tuple(rewritten_strategies),
        library=MappingProxyType(dict(rewritten_library)),
        generated_matrices=MappingProxyType(immutable_generated),
        diagnostics=tuple(diagnostics),
        resource_statistics=resources,
        strategy_clock_plan=clock_plans,
    )


__all__ = [
    "PreparedProgram",
    "PreparationDiagnostic",
    "PreparationResourceStatistics",
    "prepare_static_externs",
    "prepare_expressions",
]
