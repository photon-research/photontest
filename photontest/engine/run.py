"""Photon engine runner: orchestration, library wiring, and results contract.

Important gotchas:
- Library preprocessing must happen on the post-MTF rewritten library, not raw
    ``options['library']``.
- ``use_library_data_block=True`` disables legacy RealTest helper injection for
    the main engine path and uses library-resolved matrices plus compatibility
    aliases instead.
- Build and runtime warning payloads are part of the diagnosability contract:
    strict mode should raise on the first emitted warning, while non-strict mode
    must preserve enough stage, strategy, symbol, and bar context to make the
    fallback path debuggable without reproducing the whole run.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import warnings
from pathlib import Path
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TA_LARGE_UNIVERSE_WARNING_THRESHOLD = 2000
_REALTEST_RUNTIME_LIBRARY_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "side",
        "shares",
        "fillfraction",
        "fill_fraction",
        "symbol",
    }
)
_REALTEST_RUNTIME_LIBRARY_FUNCS: frozenset[str] = frozenset(
    {
        "rt_assert",
        "positionsum",
        "ordersum",
        "setupsum",
        "tradestatavg",
        "tradestatmin",
        "tradestatmax",
        "tradestatsum",
    }
)

from photontest.advanced_strategy import AdvancedStrategy
from photontest.dsl_field_contract import (
    STRATEGY_EXPRESSION_FIELDS,
    get_preparable_expression_fields,
    is_runtime_identifier,
    set_strategy_formula,
    target_event_formulas,
)
from photontest.engine.analysis import (
    analyze_portfolio,
    collect_indicator_requests,
    materialize_rolling_helpers,
)
from photontest.engine.compiler import (AUTHORED_TIMING_FIELDS, compile_portfolio, keep_learn_calls,
                                       learn_reading_names)
from photontest.engine.session import simulate as session_simulate
from photontest.engine import orders_mode
from photontest.engine.driver import run_simulation
from photontest.engine.types import CoarseExecutionBindings
from photontest.engine.group_limits import unkept_group_limits
from photontest.engine.fallbacks import ADVISORY_STAGES, exec_ignored_notes, fallback_summary, money_path_fallbacks
from photontest.engine.indicators import build_in_column_blocks, compute_indicators, indicator_footprint
from photontest.engine.indicator_registry import ast_to_indicator_name, indicator_name_to_request
from photontest.memory_advice import ordinary_page_advice
from photontest.engine.setup_scheduler import setup_scheduler, use_scheduler
from photontest.reconciliation_manifest import (
    build_matrix_data_identity,
    build_timeframe_source_metadata,
    build_run_input_manifest,
    declared_semantic_fields,
    derive_run_data_contract,
)
from photontest.result_contract import build_temporal_contract
from photontest.engine.library import (
    build_scalar_env,
    merge_indicator_requests,
    preprocess_library,
    resolve_library,
    substitute_scalars,
)
from photontest.engine.expression_preparation import (
    prepare_expressions,
    prepare_static_externs,
)
from photontest.engine.opening_session import inject_opening_session_feature_matrices
from photontest.engine.premarket import inject_premarket_feature_matrices
from photontest.engine.options import (
    resolve_cache_build_options,
    resolve_backtest_point_value,
    resolve_library_data_block,
    validate_photon_options,
)
from photontest.engine.phase_timing import PhaseTimingRecorder
from photontest.engine.trace_options import allocator_trace_expression_library
from photontest.columns import SCRIPT_COLUMN_BUILDER, full_history_notes
from photontest.feature_providers import (
    compute_feature_providers,
    feature_provider_contract_entries,
    load_feature_providers,
    max_feature_provider_history_bars,
    normalize_feature_provider_specs,
)
from photontest.engine.results import build_results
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
from photontest.vars_substitute import apply_strategy_vars
from photontest.selectors import (
    bind_selector_aliases,
    build_selector_snapshots,
    validate_selector_library_usage,
)
from photontest.timeframe import (
    TimeframeConfig,
    make_timeframe_config,
    resolve_timeframe_options,
    validate_time_index_shape,
)

from photontest.own_bars import STALE_CLOSE
from photontest.shared_cache import SharedDataCache, _unique_two_level_codes






def _format_build_warning(detail: dict[str, Any]) -> str:
    stage = str(detail.get("stage", "build"))
    handler = str(detail.get("handler", "unknown"))
    exception_type = str(detail.get("exception_type", "Exception"))
    fallback = str(detail.get("fallback_action", "continued"))
    message = str(detail.get("message", "")).strip()
    parts = [f"{stage}/{handler}: {exception_type}"]
    strategy = detail.get("strategy")
    if strategy:
        parts.append(f"strategy={strategy}")
    symbol = detail.get("symbol")
    if symbol:
        parts.append(f"symbol={symbol}")
    bar = detail.get("bar")
    if bar is not None:
        parts.append(f"bar={bar}")
    expression = detail.get("expression")
    if expression:
        parts.append(f"expression={expression!r}")
    parts.append(f"fallback={fallback}")
    if message:
        parts.append(f"message={message}")
    return " | ".join(parts)


@dataclass(slots=True)
class _BuildWarningCollector:
    strict_exceptions: bool = False
    details: list[dict[str, Any]] = field(default_factory=list)
    _seen: set[tuple[Any, ...]] = field(default_factory=set)

    def emit(self, payload: dict[str, Any], *, fatal: bool = True) -> None:
        """Record one warning; under ``strict_exceptions`` raise it unless ``fatal`` is False (a recoverable record)."""
        detail = {
            "stage": str(payload.get("stage", "build")),
            "handler": str(payload.get("handler", "unknown")),
            "strategy": (
                str(payload.get("strategy"))
                if payload.get("strategy") not in (None, "")
                else None
            ),
            "symbol": (
                str(payload.get("symbol"))
                if payload.get("symbol") not in (None, "")
                else None
            ),
            "bar": payload.get("bar"),
            "expression": (
                str(payload.get("expression"))
                if payload.get("expression") not in (None, "")
                else None
            ),
            "exception_type": str(payload.get("exception_type", "Exception")),
            "fallback_action": str(payload.get("fallback_action", "continued")),
            "message": str(payload.get("message", "")),
        }
        key = (
            detail["stage"],
            detail["handler"],
            detail["strategy"],
            detail["symbol"],
            detail["bar"],
            detail["expression"],
            detail["exception_type"],
            detail["fallback_action"],
            detail["message"],
        )
        if key in self._seen:
            return
        self._seen.add(key)
        self.details.append(detail)
        if (fatal and self.strict_exceptions and detail["exception_type"] != "DataCoverageWarning"
                and detail["stage"] not in ADVISORY_STAGES):
            raise RuntimeError(_format_build_warning(detail))

    def summaries(self) -> list[str]:
        return [_format_build_warning(detail) for detail in self.details]


def _causal_check_off_notes(specs: Any, *, live: bool = False) -> list[dict[str, Any]]:
    """The info lines on the look-ahead check of script columns: one naming those set to ``causal_check = off``, one
    naming the weights books that left the opt-in check of a backtest off (not in a live step, which checks by
    default), one naming those that passed (a column that fails stops the run before this).

    Both cores emit them: run.py after the feature providers run, the Rust glue next to its clock warnings."""
    from photontest.columns import is_weights_column

    specs = [spec for spec in specs if spec.builder_path == SCRIPT_COLUMN_BUILDER]
    off = [f"'{spec.config.get('alias')}'" for spec in specs if spec.config.get("causal_check") == "off"]
    books = [f"'{spec.config.get('alias')}'" for spec in specs
             if not live and spec.config.get("causal_check") is None and is_weights_column(spec.config)]
    passed = [f"'{spec.config.get('alias')}'" for spec in specs if not live and spec.config.get("causal_check") == "on"]
    messages = []
    if off:
        messages.append("look-ahead checks are off for script columns " + ", ".join(off) + ' (causal_check = "off")')
    if books:
        more = f" and {len(books) - 2} more" if len(books) > 2 else ""
        messages.append(f"look-ahead was not checked in the weights book columns {', '.join(books[:2])}{more}: the "
                        "check is opt-in in backtests; run once with the option check_columns=True")
    notes = [{"stage": "info", "handler": "causal_check_off", "exception_type": "Info",
              "fallback_action": "not_checked", "message": message} for message in messages]
    if passed:
        more = f" and {len(passed) - 2} more" if len(passed) > 2 else ""
        notes.append({"stage": "info", "handler": "causal_check_passed", "exception_type": "Info",
                      "fallback_action": "none", "message": f"look-ahead check passed: {', '.join(passed[:2])}{more}"})
    return notes


def _emit_build_warning(
    warning_sink: Callable[[dict[str, Any]], None] | None,
    *,
    stage: str,
    handler: str,
    exc: Exception,
    fallback_action: str,
    strategy: str | None = None,
    symbol: str | None = None,
    bar: int | None = None,
    expression: str | None = None,
) -> None:
    if warning_sink is None:
        return
    warning_sink(
        {
            "stage": stage,
            "handler": handler,
            "strategy": strategy,
            "symbol": symbol,
            "bar": bar,
            "expression": expression,
            "exception_type": type(exc).__name__,
            "fallback_action": fallback_action,
            "message": str(exc),
        }
    )


def _warn_for_missing_strategy_scope_symbols(
    strategies: list[Any],
    symbols: Any | None,
    warning_sink: Callable[[dict[str, Any]], None] | None,
) -> None:
    """Validate declared strategy scopes once against the full cache universe."""
    if symbols is None:
        return
    available = set(symbols)
    for strategy in strategies:
        declared = getattr(strategy, "symbols", None)
        if not declared:
            continue
        missing = sorted({symbol for symbol in declared if symbol not in available})
        if not missing:
            continue
        name = str(
            getattr(strategy, "name", getattr(strategy, "strategy_name", "strategy"))
        )
        _emit_build_warning(
            warning_sink,
            stage="compile",
            handler="strategy_symbols_scope",
            exc=ValueError(
                f"Strategy '{name}' declares symbols absent from the cache: "
                f"{', '.join(missing)}"
            ),
            fallback_action="missing_symbols_ignored",
            strategy=name,
        )


def _normalize_df_for_cache(df: pd.DataFrame) -> pd.DataFrame:
    out = df
    if isinstance(out.index, pd.MultiIndex) and out.index.nlevels >= 2:
        index = out.index
        canonical = (index.nlevels == 2 and index.names == ["date", "symbol"]
            and isinstance(index.levels[0], pd.DatetimeIndex)
            and type(index.levels[1]) is pd.Index
            and all(isinstance(value, str) for value in index.levels[1])
            and not bool(np.any(index.codes[1] < 0)))
        if not canonical:
            dt = pd.to_datetime(index.get_level_values(0), errors="coerce")
            sym = index.get_level_values(1).astype(str)
            mi = pd.MultiIndex.from_arrays([dt, sym], names=["date", "symbol"])
            out = out.copy()
            out.index = mi
    cols = {c: str(c).lower() for c in out.columns}
    need = {"open", "high", "low", "close", "volume"}
    if need.issubset(set(cols.values())):
        rename: dict[Any, str] = {}
        for k, v in cols.items():
            if v == "open":
                rename[k] = "O"
            elif v == "high":
                rename[k] = "H"
            elif v == "low":
                rename[k] = "L"
            elif v == "close":
                rename[k] = "C"
            elif v == "volume":
                rename[k] = "V"
        out = out.rename(columns=rename)
    return out






def coerce_strategies(strategies: Any) -> tuple[list[Any], bool]:
    is_multi = isinstance(strategies, (list, tuple)) and len(strategies) > 1
    seq = list(strategies) if isinstance(strategies, (list, tuple)) else [strategies]
    out: list[Any] = []
    for s in seq:
        if isinstance(s, dict):
            out.append(AdvancedStrategy(**s))
        else:
            out.append(s)
    return out, is_multi


def _validate_prebuilt_cache_matrices(
    cache: Any,
    options: dict[str, Any] | None,
    *,
    warning_sink: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Engine-boundary OHLC sanity check for caches that bypass from_df validation
    (loaded from disk, hand-built, or direct matrix injection)."""
    from ..data_validation import validate_ohlcv_matrices
    mode = resolve_cache_build_options(options).get("validation_mode", "strict")
    if mode == "off":
        return
    mats = {k: getattr(cache, k, None) for k in ("O", "H", "L", "C", "V")}
    if not all(isinstance(mats[k], np.ndarray) for k in ("O", "H", "L", "C")):
        return
    try:
        validate_ohlcv_matrices(
            mats["O"],
            mats["H"],
            mats["L"],
            mats["C"],
            mats["V"] if isinstance(mats["V"], np.ndarray) else None,
            context="pre-built cache",
            mode="strict",
        )
    except ValueError as exc:
        if mode == "strict":
            raise
        _emit_build_warning(
            warning_sink,
            stage="cache_build",
            handler="prebuilt_cache_ohlc_validation",
            exc=exc,
            fallback_action="continue_with_invalid_ohlc_bars",
        )
        warnings.warn(str(exc), UserWarning, stacklevel=3)


def _duplicate_date_symbol_error(df: pd.DataFrame) -> ValueError | None:
    """Detect duplicate ``(date, symbol)`` rows that ``from_df`` would silently
    collapse via ``unique().sort_values()`` (WS1.5.a)."""
    idx = df.index
    if not (isinstance(idx, pd.MultiIndex) and set(idx.names) >= {"date", "symbol"}):
        return None
    if idx.nlevels == 2 and _unique_two_level_codes(idx):
        return None
    if idx.nlevels == 2 and idx.is_unique:
        return None
    dup_mask = idx.duplicated(keep=False)
    if not dup_mask.any():
        return None
    dups = idx[idx.duplicated(keep="first")].unique().tolist()
    sample = ", ".join(str(p) for p in dups[:5])
    extra = max(0, len(dups) - 5)
    suffix = f" and {extra} more" if extra else ""
    return ValueError(f"data contains duplicate (date, symbol) rows: {sample}{suffix}")


def _non_monotonic_dates_error(df: pd.DataFrame) -> ValueError | None:
    """Detect non-monotonically-increasing per-symbol dates that ``from_df`` would
    silently re-sort (WS1.5.a)."""
    idx = df.index
    if not (isinstance(idx, pd.MultiIndex) and set(idx.names) >= {"date", "symbol"}):
        return None
    if len(idx) < 2:
        return None
    if (idx.names == ["date", "symbol"] and isinstance(idx.levels[0], pd.DatetimeIndex)
            and (_unique_two_level_codes(idx) or idx.is_unique) and idx.is_monotonic_increasing
            and not idx.levels[0].hasnans and idx.codes[0].min() >= 0):
        # Globally ordered unique timestamp/symbol pairs prove that each
        # symbol's dates strictly increase; no expanded rows or sort is needed.
        return None
    dates = pd.to_datetime(idx.get_level_values("date"), errors="coerce").asi8
    symbols = pd.Index(idx.get_level_values("symbol"))
    symbol_codes, unique_symbols = pd.factorize(symbols, sort=False)
    valid = symbol_codes >= 0
    if not bool(np.any(valid)):
        return None
    row_order = np.arange(len(symbol_codes), dtype=np.int64)
    grouped_order = np.lexsort((row_order[valid], symbol_codes[valid]))
    valid_codes = symbol_codes[valid][grouped_order]
    valid_dates = dates[valid][grouped_order]
    same_symbol = valid_codes[1:] == valid_codes[:-1]
    non_increasing = valid_dates[1:] <= valid_dates[:-1]
    offender_code_set = set(
        int(code) for code in valid_codes[1:][same_symbol & non_increasing]
    )
    if not offender_code_set:
        return None
    offender_codes = [
        int(code)
        for code in range(len(unique_symbols))
        if int(code) in offender_code_set
    ]
    offenders = [str(unique_symbols[code]) for code in offender_codes[:5]]
    if not offenders:
        return None
    sample = ", ".join(offenders[:5])
    extra = max(0, len(offender_codes) - 5)
    suffix = f" and {extra} more" if extra else ""
    if undated := int((dates == pd.NaT.value).sum()):
        return ValueError(f"{undated} row(s) of the data have no date that can be read. Leave them out, or write their dates as 2024-01-02")
    return ValueError(
        f"data has non-monotonic (non-increasing) dates for symbol(s): {sample}{suffix}. Sort it first: df = df.sort_index()"
    )


def _validate_dataframe_boundary(
    df: pd.DataFrame,
    mode: str,
    *,
    warning_sink: Callable[[dict[str, Any]], None] | None,
) -> bool:
    """Engine-boundary OHLC validation for raw DataFrames honoring
    ``data_validation_mode`` (WS1.5 / Invariant I6).

    Surfaces violations into the build-warning stream (so ``warn`` is counted in
    ``build_warning_details``, not just a bare ``warnings.warn``), adds the
    duplicate ``(date, symbol)`` and non-monotonic-date checks that ``from_df``
    would otherwise silently collapse/re-sort, and tolerates only leading warmup
    NaN (mid-stream NaN is rejected by the OHLC structural check). ``off`` skips
    entirely; ``strict`` raises on the first violation.
    """
    if mode == "off":
        return False
    try:
        from photontest.data_validation import validate_ohlcv_frame
    except Exception:  # pragma: no cover - defensive
        validate_ohlcv_frame = None  # type: ignore[assignment]

    # (handler, exc, emit_warning): OHLC violations are still warned by
    # SharedDataCache.from_df downstream, so here they are only surfaced into the
    # build-warning stream (emit_warning=False) to avoid a duplicate bare warning.
    # Duplicate (date, symbol) and non-monotonic dates are NOT checked by from_df,
    # so they own their warnings.warn (emit_warning=True).
    errors: list[tuple[str, ValueError, bool]] = []
    if validate_ohlcv_frame is not None:
        try:
            validate_ohlcv_frame(
                df,
                context="data",
                mode="strict",
            )
        except ValueError as exc:
            errors.append(("dataframe_ohlc_validation", exc, False))
    dup_err = _duplicate_date_symbol_error(df)
    if dup_err is not None:
        errors.append(("duplicate_date_symbol", dup_err, True))
    mono_err = _non_monotonic_dates_error(df)
    if mono_err is not None:
        errors.append(("non_monotonic_dates", mono_err, True))

    if not errors:
        return validate_ohlcv_frame is not None
    if mode == "strict":
        raise errors[0][1]
    for handler, exc, emit_warning in errors:
        _emit_build_warning(
            warning_sink,
            stage="cache_build",
            handler=handler,
            exc=exc,
            fallback_action="continue_with_invalid_data",
        )
        if emit_warning:
            warnings.warn(str(exc), UserWarning, stacklevel=3)
    return False


def coerce_to_cache(
    df_or_cache: Any,
    options: dict[str, Any] | None = None,
    *,
    warning_sink: Callable[[dict[str, Any]], None] | None = None,
    strategies: Sequence[Any] | None = None,
) -> Any:
    """A cache for the run; with ``strategies``, a frame's unread columns get no matrices."""
    if isinstance(df_or_cache, SharedDataCache):
        _validate_prebuilt_cache_matrices(
            df_or_cache, options, warning_sink=warning_sink
        )
        return df_or_cache
    if isinstance(df_or_cache, pd.DataFrame):
        df = _normalize_df_for_cache(df_or_cache)
        validation_mode = resolve_cache_build_options(options).get(
            "validation_mode", "strict"
        )
        clean = _validate_dataframe_boundary(df, validation_mode, warning_sink=warning_sink)
        cache_kwargs = resolve_cache_build_options(options)
        if clean:
            # OHLC validation already succeeded at the engine boundary.
            # Invalid/warn inputs keep the constructor's warning behavior.
            cache_kwargs["validation_mode"] = "off"
        columns = None
        if strategies is not None:
            from photontest.engine.input_columns import required_input_columns

            columns = required_input_columns(strategies, options, df)
        cache = SharedDataCache.from_df(df, columns=columns, **cache_kwargs)
        if columns is not None:
            kept = set(columns) | {"O", "H", "L", "C", "V"}
            not_loaded = sorted(str(c) for c in df.columns if c not in kept)
            if not_loaded:
                cache.build_metadata = {**dict(cache.build_metadata or {}),
                                        "input_columns_not_loaded": not_loaded}
        return cache
    return df_or_cache


def _cache_dates(cache: Any) -> Any | None:
    d = getattr(cache, "all_dates", None)
    if d is None:
        d = getattr(cache, "dates", None)
    return d


def _cache_symbols(cache: Any) -> list[str] | None:
    sym = getattr(cache, "symbols", None)
    if isinstance(sym, (list, tuple)) and sym:
        return [str(s) for s in sym]
    return None


def _resolve_flexdata_timeframe_sources(
    strategies: Sequence[Any],
    cache: Any,
    options: Mapping[str, Any],
    clock_context: Any | None,
) -> dict[str, Any]:
    """Materialize native tf_data sources once so execution and identity share bytes."""

    raw_tf_data = options.get("tf_data")
    if not isinstance(raw_tf_data, Mapping) or not any(
        isinstance(value, str) and value == "flexdata"
        for value in raw_tf_data.values()
    ):
        return dict(options)

    symbols = list(_cache_symbols(cache) or ())
    for strategy in strategies:
        for symbol in getattr(strategy, "symbols", None) or ():
            if str(symbol) not in symbols:
                symbols.append(str(symbol))
    raw_global_scope = options.get("symbols_include")
    if isinstance(raw_global_scope, (list, tuple, set)):
        for symbol in raw_global_scope:
            if str(symbol) not in symbols:
                symbols.append(str(symbol))
    if not symbols:
        raise ValueError("tf_data='flexdata' requires a resolved symbol universe")

    if clock_context is not None:
        base_start = pd.Timestamp(clock_context.source_starts[0])
        base_end = pd.Timestamp(clock_context.source_ends[-1])
    else:
        dates = pd.DatetimeIndex(_cache_dates(cache))
        if dates.empty:
            raise ValueError("tf_data='flexdata' requires a non-empty source clock")
        # Preserve the legacy MTF loader bounds when no scheduled clock exists.
        base_start = pd.Timestamp(dates[0])
        base_end = pd.Timestamp(dates[-1])

    from photontest.tf_resolve import resolve_tf_data

    resolved = dict(raw_tf_data)
    for timeframe, value in raw_tf_data.items():
        if not (isinstance(value, str) and value == "flexdata"):
            continue
        frame, _ = resolve_tf_data(
            str(timeframe),
            symbols,
            base_start,
            base_end,
            dict(raw_tf_data),
            None,
            np.array([], dtype=np.int32),
            1,
            adjusted=(getattr(cache, "build_metadata", None) or {}).get("adjusted"),
        )
        resolved[timeframe] = frame
    updated = dict(options)
    updated["tf_data"] = resolved
    return updated


def _base_matrices_from_cache(cache: Any) -> dict[str, Any]:
    from photontest.engine.strategy_clock import ClockRows
    mats: dict[str, Any] = {}
    for k in ("O", "H", "L", "C", "V"):
        v = getattr(cache, k, None)
        if isinstance(v, np.ndarray):
            mats[k] = v
    extra = getattr(cache, "extra_matrices", None)
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k not in mats and isinstance(v, (np.ndarray, ClockRows)):
                mats[str(k)] = v
    metadata = getattr(cache, "build_metadata", None) or {}
    if "futures_roll_provenance" in metadata:
        from photontest.futures_identity import ROLL_COST_METADATA_KEYS, validate_attached_roll_cost_provenance
        mats.update({key: metadata[key] for key in ROLL_COST_METADATA_KEYS if key in metadata})
        event_ids = mats.get("futures_roll_event_id")
        category = metadata.get("categorical_columns", {}).get("futures_roll_event_id")
        if event_ids is not None and category and np.issubdtype(np.asarray(event_ids).dtype, np.number):
            encoded = np.asarray(event_ids, dtype=np.float64)
            labels = category["labels"]
            selected = np.isfinite(encoded) & (encoded != 0)
            codes = encoded[selected]
            if (np.any(np.isinf(encoded)) or np.any(codes != np.floor(codes))
                    or np.any(codes < 1) or np.any(codes > len(labels))):
                raise ValueError("futures roll event categorical code must identify an original label")
            restored = np.full(encoded.shape, "", dtype=object)
            restored[selected] = np.asarray(labels, dtype=object)[codes.astype(np.int64) - 1]
            mats["futures_roll_event_id"] = restored
        validate_attached_roll_cost_provenance(mats, dates=cache.all_dates, symbols=cache.symbols)
    return mats


def _remap_cache_roll_costs(cache: Any, updates: dict[str, Any], *, rows, columns) -> None:
    if "futures_roll_provenance" not in (getattr(cache, "build_metadata", None) or {}):
        return
    from photontest.futures_identity import ROLL_COST_METADATA_KEYS, remap_attached_roll_costs
    remapped = remap_attached_roll_costs(_base_matrices_from_cache(cache),
        dates=updates.get("all_dates", cache.all_dates), symbols=updates.get("symbols", cache.symbols),
        old_to_new_rows=rows, old_to_new_columns=columns)
    updates["extra_matrices"].update({key: remapped[key] for key in (
        "futures_roll_cost", "futures_roll_event_id")})
    updates["build_metadata"] = {**dict(cache.build_metadata or {}),
        **{key: remapped[key] for key in ROLL_COST_METADATA_KEYS if key in remapped}}


def _merge_extra_matrices_into_cache(cache: Any, extra: dict[str, np.ndarray]) -> Any:
    if not extra:
        return cache
    with_extra = getattr(cache, "with_extra", None)
    if callable(with_extra):
        return with_extra(extra)
    existing = dict(getattr(cache, "extra_matrices", None) or {})
    existing.update(extra)
    setattr(cache, "extra_matrices", existing)
    return cache


def _economic_session_label(value: Any) -> pd.Timestamp:
    if isinstance(value, (int, np.integer)):
        return pd.Timestamp(str(int(value))).normalize()
    label = pd.Timestamp(value)
    if label.tzinfo is not None:
        label = label.tz_localize(None)
    return label.normalize()


def _expand_cache_symbols(cache: Any, symbols: list[str]) -> Any:
    old_symbols = list(getattr(cache, "symbols", ()))
    if symbols == old_symbols:
        return cache
    d = len(getattr(cache, "all_dates"))
    old_columns = {symbol: index for index, symbol in enumerate(old_symbols)}

    def expanded(values: np.ndarray, *, fill: float | bool | int) -> np.ndarray:
        source = np.asarray(values)
        out = np.full((d, len(symbols)), fill, dtype=source.dtype)
        for new_column, symbol in enumerate(symbols):
            old_column = old_columns.get(symbol)
            if old_column is not None:
                out[:, new_column] = source[:, old_column]
        return out

    updates: dict[str, Any] = {
        name: expanded(getattr(cache, name), fill=np.nan)
        for name in "OHLCV"
    }
    extras: dict[str, np.ndarray] = {}
    for name, values in dict(getattr(cache, "extra_matrices", None) or {}).items():
        array = np.asarray(values)
        if array.shape == (d, len(old_symbols)):
            if array.dtype == np.bool_:
                fill_value: float | bool | int = False
            elif np.issubdtype(array.dtype, np.floating):
                fill_value = np.nan
            else:
                fill_value = 0
            extras[name] = expanded(
                array,
                fill=fill_value,
            )
        else:
            extras[name] = array
    updates.update(symbols=list(symbols), extra_matrices=extras)
    _remap_cache_roll_costs(cache, updates, rows=np.arange(d),
        columns=np.asarray([symbols.index(symbol) if symbol in symbols else -1
                            for symbol in old_symbols], dtype=np.int64))
    if hasattr(cache, "symbol_to_col"):
        updates["symbol_to_col"] = {
            symbol: index for index, symbol in enumerate(symbols)
        }
    if hasattr(cache, "source_df"):
        updates["source_df"] = None
    return replace(cache, **updates)


def _readonly_array(values: Any, *, dtype: Any | None = None) -> np.ndarray:
    result = np.asarray(values, dtype=dtype)
    result.setflags(write=False)
    return result


def _remap_clock_plan_rows(
    plan: Any,
    *,
    old_to_new: np.ndarray,
    new_row_count: int,
    event_rows: Mapping[pd.Timestamp, int],
) -> Any:
    """Insert execution-only rows without turning them into observed strategy bars."""

    old_row_count = len(old_to_new)

    def row_values(name: str, fill: int | bool) -> np.ndarray:
        source = np.asarray(getattr(plan, name))
        out = np.full(new_row_count, fill, dtype=source.dtype)
        out[old_to_new] = source
        return out

    higher = row_values("higher_timeframe_row_index", -1)
    available = row_values("available_period_index", -1)
    period_start = row_values("period_start_base_row", -1)
    period_end = row_values("period_end_base_row", -1)
    decision = row_values("decision_mask", False)
    next_execution = row_values("next_execution_row", -1)
    for values in (period_start, period_end, next_execution):
        selected = values >= 0
        values[selected] = old_to_new[values[selected]]

    # Availability is timestamp state rather than an observed-bar count. Carry it
    # onto an event row while leaving ownership/decision false for the fine plans.
    scheduled_ends = getattr(plan, "scheduled_period_ends", None)
    period_complete = getattr(plan, "period_complete", None)
    if "completion_published_next_period" in getattr(plan, "diagnostics", ()):
        # A period published on the next period's first row (Q6) is not known at its own
        # end time: an event row carries the availability of the row before it.
        for row in sorted(event_rows.values()):
            available[row] = available[row - 1] if row > 0 else -1
    elif scheduled_ends is not None and period_complete is not None:
        ends = pd.DatetimeIndex(scheduled_ends)
        complete = np.asarray(period_complete, dtype=np.bool_)
        for timestamp, row in event_rows.items():
            candidate = int(ends.searchsorted(timestamp, side="right") - 1)
            while candidate >= 0 and not bool(complete[candidate]):
                candidate -= 1
            available[row] = candidate

    assert len(higher) == new_row_count and old_row_count <= new_row_count
    return replace(
        plan,
        higher_timeframe_row_index=_readonly_array(higher),
        available_period_index=_readonly_array(available),
        period_start_base_row=_readonly_array(period_start),
        period_end_base_row=_readonly_array(period_end),
        decision_mask=_readonly_array(decision),
        next_execution_row=_readonly_array(next_execution),
    )


def _insert_execution_event_rows(
    cache: Any,
    clock_context: Any,
    timestamps: Sequence[pd.Timestamp],
) -> tuple[Any, Any, dict[pd.Timestamp, int]]:
    """Insert zero-duration phase rows only at boundaries wholly inside source gaps."""

    events = sorted({pd.Timestamp(value) for value in timestamps})
    if not events:
        return cache, clock_context, {}
    starts = pd.DatetimeIndex(clock_context.source_starts)
    ends = pd.DatetimeIndex(clock_context.source_ends)
    old_count = len(starts)
    if old_count != len(getattr(cache, "all_dates")):
        raise ValueError("execution clock and cache rows must have equal length")

    insert_before = [int(ends.searchsorted(event, side="right")) for event in events]
    new_count = old_count + len(events)
    old_to_new = np.empty(old_count, dtype=np.int32)
    event_rows: dict[pd.Timestamp, int] = {}
    old_row = 0
    event_index = 0
    for new_row in range(new_count):
        if (
            event_index < len(events)
            and old_row == insert_before[event_index]
        ):
            event_rows[events[event_index]] = new_row
            event_index += 1
        else:
            old_to_new[old_row] = new_row
            old_row += 1

    def expand_rows(values: Any, *, fill: float | bool | int) -> np.ndarray:
        source = np.asarray(values)
        out = np.full((new_count, *source.shape[1:]), fill, dtype=source.dtype)
        out[old_to_new] = source
        return out

    updates: dict[str, Any] = {
        name: expand_rows(getattr(cache, name), fill=np.nan)
        for name in "OHLCV"
    }
    old_dates = pd.DatetimeIndex(getattr(cache, "all_dates"))
    new_dates: list[pd.Timestamp] = [pd.NaT] * new_count
    for old_index, new_index in enumerate(old_to_new):
        new_dates[int(new_index)] = old_dates[old_index]
    for timestamp, row in event_rows.items():
        new_dates[row] = timestamp
    updates["all_dates"] = pd.DatetimeIndex(new_dates, name=old_dates.name)
    extras: dict[str, np.ndarray] = {}
    for name, values in dict(getattr(cache, "extra_matrices", None) or {}).items():
        array = np.asarray(values)
        if array.shape and array.shape[0] == old_count:
            normalized_name = str(name).casefold()
            if normalized_name in {"dividend", "dividends", "div"}:
                fill_value = 0
            elif normalized_name == "split_ratio":
                fill_value = 1
            elif array.dtype == np.bool_:
                fill_value: float | bool | int = False
            elif np.issubdtype(array.dtype, np.floating):
                fill_value = np.nan
            else:
                fill_value = 0
            extras[name] = expand_rows(array, fill=fill_value)
        else:
            extras[name] = array
    updates["extra_matrices"] = extras
    _remap_cache_roll_costs(cache, updates, rows=old_to_new,
        columns=np.arange(len(cache.symbols)))
    if hasattr(cache, "source_df"):
        updates["source_df"] = None
    cache = replace(cache, **updates)

    new_starts: list[pd.Timestamp] = [pd.NaT] * new_count
    new_ends: list[pd.Timestamp] = [pd.NaT] * new_count
    for old_index, new_index in enumerate(old_to_new):
        new_starts[int(new_index)] = starts[old_index]
        new_ends[int(new_index)] = ends[old_index]
    for timestamp, row in event_rows.items():
        new_starts[row] = timestamp
        new_ends[row] = timestamp

    remap = lambda plan: _remap_clock_plan_rows(
        plan,
        old_to_new=old_to_new,
        new_row_count=new_count,
        event_rows=event_rows,
    )
    strategy_symbol_plans = tuple(
        tuple(remap(plan) for plan in plans) if plans is not None else None
        for plans in getattr(clock_context, "strategy_symbol_plans", ())
    )
    clock_context = replace(
        clock_context,
        source_starts=pd.DatetimeIndex(new_starts),
        source_ends=pd.DatetimeIndex(new_ends),
        test_plan=remap(clock_context.test_plan),
        strategy_plans=tuple(remap(plan) for plan in clock_context.strategy_plans),
        strategy_symbol_plans=strategy_symbol_plans,
    )
    return cache, clock_context, event_rows


def _instant(value: pd.Timestamp) -> tuple[int, bool]:
    """A hash key that matches like ``==``: the UTC instant (a DST fold-1 local time hashes as fold 0) and
    whether the time is naive (naive never equals aware)."""
    return int(value.value), value.tzinfo is None


def _bind_daily_source_periods(
    plan: Any,
    period_rows: Sequence[tuple[pd.Timestamp, pd.Timestamp, int, int]],
) -> Any:
    """Make authoritative Daily completions visible on their physical event rows."""

    scheduled_starts = getattr(plan, "scheduled_period_starts", None)
    scheduled_ends = getattr(plan, "scheduled_period_ends", None)
    if scheduled_starts is None or scheduled_ends is None:
        return plan
    starts = pd.DatetimeIndex(scheduled_starts)
    ends = pd.DatetimeIndex(scheduled_ends)
    higher = np.asarray(plan.higher_timeframe_row_index).copy()
    available = np.asarray(plan.available_period_index).copy()
    period_start = np.asarray(plan.period_start_base_row).copy()
    period_end = np.asarray(plan.period_end_base_row).copy()
    decision = np.asarray(plan.decision_mask).copy()
    next_execution = np.asarray(plan.next_execution_row).copy()
    complete = np.asarray(plan.period_complete, dtype=np.bool_).copy()

    # The period each decision row publishes: its own, or (Q6) the period before it.
    published = np.where(decision, available, -1)
    periods_by_span: dict[tuple[tuple[int, bool], tuple[int, bool]], list[int]] = {}
    for period, (start, end) in enumerate(zip(starts, ends)):
        if start is not pd.NaT and end is not pd.NaT:
            periods_by_span.setdefault((_instant(start), _instant(end)), []).append(period)
    bound: list[tuple[int, int, int]] = []
    for session_start, session_end, open_row, close_row in period_rows:
        matches = periods_by_span.get((_instant(pd.Timestamp(session_start)), _instant(pd.Timestamp(session_end))), [])
        if len(matches) != 1:
            raise ValueError(
                "Daily-only execution session does not map to one strategy period"
            )
        period = matches[0]
        owned = np.arange(int(open_row), int(close_row) + 1, dtype=np.int32)
        unassigned = higher[owned] < 0
        higher[owned[unassigned]] = period
        period_start[owned] = int(open_row)
        period_end[owned] = int(close_row)
        decision[int(close_row)] = True
        published[int(close_row)] = period
        complete[period] = True
        bound.append((period, int(open_row), int(close_row)))

    bound.sort()
    next_execution[:] = -1
    open_by_period = {period: open_row for period, open_row, _ in bound}
    # Each decision row executes at the earliest open after it among the later periods: scan the opens in row
    # order from the first one past the row and take the first that belongs to a later period.
    by_open = sorted((open_row, period) for period, open_row in open_by_period.items())
    open_rows = np.asarray([open_row for open_row, _ in by_open], dtype=np.int64)
    for row in np.flatnonzero(decision):
        period = int(published[int(row)])
        position = int(np.searchsorted(open_rows, row, side="right"))
        while position < len(by_open) and by_open[position][1] <= period:
            position += 1
        if position < len(by_open):
            next_execution[int(row)] = by_open[position][0]

    # Each row's available period is the one its latest decision row published (-1 before the first).
    latest = np.where(decision, np.arange(len(available)), -1)
    np.maximum.accumulate(latest, out=latest)
    available[:] = np.where(latest >= 0, published[np.maximum(latest, 0)], -1)

    diagnostics = tuple(
        item for item in plan.diagnostics if item != "scheduled_period_incomplete"
    )
    if not bool(np.all(complete)):
        diagnostics = (*diagnostics, "scheduled_period_incomplete")
    return replace(
        plan,
        higher_timeframe_row_index=_readonly_array(higher),
        available_period_index=_readonly_array(available),
        period_start_base_row=_readonly_array(period_start),
        period_end_base_row=_readonly_array(period_end),
        decision_mask=_readonly_array(decision),
        next_execution_row=_readonly_array(next_execution),
        period_complete=_readonly_array(complete),
        leading_incomplete=bool(len(complete) and not complete[0]),
        trailing_incomplete=bool(len(complete) and not complete[-1]),
        diagnostics=diagnostics,
    )


def _prepare_coarse_execution_bindings(
    strategies: list[Any],
    cache: Any,
    options: Mapping[str, Any],
    clock_context: Any | None,
    *,
    primary_source_membership: Sequence[str] = (),
) -> tuple[Any, CoarseExecutionBindings | None, np.ndarray | None, Any | None]:
    """Align explicitly scoped Daily-only symbols without inventing fine bars."""

    tf_data = dict(options.get("tf_data") or {})
    daily_source = tf_data.get("1d")
    if not isinstance(daily_source, pd.DataFrame):
        return cache, None, None, clock_context
    if not isinstance(daily_source.index, pd.MultiIndex) or "symbol" not in (
        daily_source.index.names or ()
    ):
        raise ValueError("tf_data['1d'] requires a (date, symbol) MultiIndex")
    declared_timeframe = str(daily_source.attrs.get("timeframe") or "1d").strip().lower()
    if declared_timeframe not in {"1d", "d", "day", "daily"}:
        raise ValueError("tf_data['1d'] must contain Daily data")

    primary_symbols = list(getattr(cache, "symbols", ()))
    known_primary_symbols = {str(symbol) for symbol in primary_source_membership}
    daily_symbols = list(
        dict.fromkeys(
            str(value)
            for value in daily_source.index.get_level_values("symbol")
        )
    )
    explicit_daily_symbols: list[str] = []
    symbol_strategy_indices: dict[str, list[int]] = {}
    from photontest.engine.strategy_clock import resolve_strategy_timeframe

    def daily_clock(strategy: Any) -> bool:
        # The strategy's effective clock; an unset clock is the test clock.
        return resolve_strategy_timeframe(
            getattr(strategy, "bar_size", None), getattr(strategy, "decision_timeframe", None),
            base_timeframe=str(options.get("timeframe") or "1d"),
        ) == "1d"

    for strategy_index, strategy in enumerate(strategies):
        if not daily_clock(strategy):
            unavailable_daily_only = [
                str(symbol)
                for symbol in getattr(strategy, "symbols", None) or ()
                if str(symbol) not in primary_symbols
                and str(symbol) not in known_primary_symbols
                and str(symbol) in daily_symbols
            ]
            if unavailable_daily_only:
                raise ValueError(
                    f"intraday strategy {getattr(strategy, 'name', 'strategy')!r} "
                    "cannot trade Daily-only symbol(s): "
                    + ", ".join(unavailable_daily_only)
                )
            continue
        for symbol in getattr(strategy, "symbols", None) or ():
            symbol = str(symbol)
            if (
                symbol not in primary_symbols
                and symbol not in known_primary_symbols
                and symbol in daily_symbols
            ):
                if symbol not in explicit_daily_symbols:
                    explicit_daily_symbols.append(symbol)
                symbol_strategy_indices.setdefault(symbol, []).append(strategy_index)
    raw_global_scope = options.get("symbols_include")
    global_scope = (
        [str(value) for value in raw_global_scope]
        if isinstance(raw_global_scope, (list, tuple, set))
        else []
    )
    for symbol in global_scope:
        if (
            symbol in primary_symbols
            or symbol in known_primary_symbols
            or symbol not in daily_symbols
        ):
            continue
        candidate_strategy = next(
            (
                index
                for index, strategy in enumerate(strategies)
                if daily_clock(strategy)
                and not (getattr(strategy, "symbols", None) or ())
            ),
            None,
        )
        if candidate_strategy is None:
            continue
        if symbol not in explicit_daily_symbols:
            explicit_daily_symbols.append(symbol)
        symbol_strategy_indices.setdefault(symbol, []).append(candidate_strategy)
    if not explicit_daily_symbols:
        return cache, None, None, clock_context
    if clock_context is None:
        raise ValueError(
            "Daily-only execution requires a resolved calendar/session clock"
        )
    source_view = daily_source.attrs.get("session")
    effective_views = {
        str(
            getattr(strategies[index], "session", None)
            or options.get("session")
            or getattr(clock_context.metadata, "session", None)
            or ""
        )
        .split(":", 1)[0]
        .casefold()
        for indices in symbol_strategy_indices.values()
        for index in indices
    }
    if source_view:
        if effective_views != {str(source_view).casefold()}:
            raise ValueError(
                f"tf_data['1d'] session {source_view!r} does not match the "
                f"Daily-only strategy session(s) {sorted(effective_views)!r}"
            )
    elif any(effective_views):
        raise ValueError(
            "tf_data['1d'] requires session metadata for Daily-only execution"
        )

    daily_cache = coerce_to_cache(
        daily_source,
        {**dict(options), "timeframe": "1d"},
    )
    daily_labels = pd.DatetimeIndex(getattr(daily_cache, "all_dates"))
    daily_labels = (
        daily_labels.tz_localize(None).normalize()
        if daily_labels.tz is not None
        else daily_labels.normalize()
    )
    if daily_labels.has_duplicates:
        raise ValueError("tf_data['1d'] requires one bar per economic session")
    daily_rows = {label: index for index, label in enumerate(daily_labels)}
    daily_columns = dict(getattr(daily_cache, "symbol_to_col", {}))

    starts = pd.DatetimeIndex(clock_context.source_starts)
    ends = pd.DatetimeIndex(clock_context.source_ends)
    from photontest.engine.source_clock import (
        build_scheduled_clock_plan,
        resolve_named_symbol_windows,
    )

    windows_by_symbol: dict[str, pd.DataFrame] = {}
    # One expansion per named Session over the Daily-only symbols whose strategies request it (a Session without
    # symbol rows expands once); a symbol on its default clock is never expanded (it may not fit the Session's rows).
    named_views: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol in explicit_daily_symbols:
        resolved: list[pd.DataFrame] = []
        for strategy_index in symbol_strategy_indices[symbol]:
            strategy = strategies[strategy_index]
            session_name = getattr(strategy, "session", None)
            if session_name:
                key = str(session_name).casefold()
                if key not in named_views:
                    requesting = [name for name in explicit_daily_symbols if any(
                        str(getattr(strategies[i], "session", None) or "").casefold() == key
                        for i in symbol_strategy_indices[name])]
                    named_views[key] = dict(zip(requesting, resolve_named_symbol_windows(
                        clock_context, requesting, session_name, options)))
                resolved.append(named_views[key][symbol])
            elif strategy_index < len(clock_context.strategy_windows):
                resolved.append(clock_context.strategy_windows[strategy_index])
            else:
                resolved.append(clock_context.trading_windows)
        windows = resolved[0]
        if any(not windows.equals(candidate) for candidate in resolved[1:]):
            raise ValueError(
                f"Daily-only symbol {symbol!r} resolves to different strategy sessions"
            )
        if windows.empty:
            raise ValueError("Daily-only execution requires resolved trading windows")
        windows_by_symbol[symbol] = windows

    # Extend the already-resolved per-strategy plans before adding zero-duration
    # event rows. The clock builder correctly requires positive source intervals;
    # event rows are phase markers and are remapped into these plans below.
    all_symbols = primary_symbols + explicit_daily_symbols
    # Daily-only symbols on the same windows get the same plan: build each distinct schedule once.
    built_plans: list[tuple[pd.DataFrame, Any, Any, Any]] = []

    def daily_only_plan(windows: pd.DataFrame, base: Any) -> Any:
        for built_windows, bar_size, bars_per_year, plan in built_plans:
            if bar_size == base.bar_size and bars_per_year == base.bars_per_year and built_windows.equals(windows):
                return plan
        plan = build_scheduled_clock_plan(
            clock_context.source_starts,
            clock_context.source_ends,
            trading_windows=windows,
            timeframe=base.bar_size,
            periods_per_year=base.bars_per_year,
        )
        built_plans.append((windows, base.bar_size, base.bars_per_year, plan))
        return plan

    initial_symbol_plans: list[tuple[Any, ...]] = []
    initial_symbol_windows: list[tuple[pd.DataFrame, ...] | None] = []
    existing_symbol_plans = getattr(clock_context, "strategy_symbol_plans", ())
    existing_symbol_windows = getattr(clock_context, "strategy_symbol_windows", ())
    for strategy_index, representative in enumerate(clock_context.strategy_plans):
        existing = (
            existing_symbol_plans[strategy_index]
            if strategy_index < len(existing_symbol_plans)
            else None
        )
        existing_windows = (
            existing_symbol_windows[strategy_index]
            if strategy_index < len(existing_symbol_windows)
            else None
        )
        representative_windows = (
            clock_context.strategy_windows[strategy_index]
            if strategy_index < len(clock_context.strategy_windows)
            else clock_context.trading_windows
        )
        plans_for_strategy: list[Any] = []
        windows_for_strategy: list[pd.DataFrame] = []
        for symbol_index, symbol in enumerate(all_symbols):
            base = (
                existing[symbol_index]
                if existing is not None and symbol_index < len(existing)
                else representative
            )
            windows = (
                existing_windows[symbol_index]
                if existing_windows is not None
                and symbol_index < len(existing_windows)
                else representative_windows
            )
            if symbol in windows_by_symbol and getattr(base, "is_daily", False):
                windows = windows_by_symbol[symbol]
                # A Daily-only symbol has no fine bars: its sessions are the
                # declared windows, never the fine symbols' observed days.
                if not representative_windows.equals(windows) or (
                    not clock_context.metadata.calendar and getattr(strategies[strategy_index], "session", None)
                ):
                    base = daily_only_plan(windows, base)
            plans_for_strategy.append(base)
            windows_for_strategy.append(windows)
        initial_symbol_plans.append(tuple(plans_for_strategy))
        initial_symbol_windows.append(
            tuple(windows_for_strategy)
            if any(
                not representative_windows.equals(candidate)
                for candidate in windows_for_strategy
            )
            else None
        )
    clock_context = replace(
        clock_context,
        strategy_symbol_plans=tuple(initial_symbol_plans),
        strategy_symbol_windows=tuple(initial_symbol_windows),
    )

    session_labels: dict[Any, pd.Timestamp] = {}

    def session_table(windows: pd.DataFrame) -> list[tuple[Any, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """Each session's id, economic label, first window start and last window end, in schedule order."""
        spans = windows.groupby("session_id", sort=False).agg(start=("start", "min"), end=("end", "max"))
        table = []
        for session_id, start, end in zip(spans.index, spans["start"], spans["end"]):
            if session_id not in session_labels:
                session_labels[session_id] = _economic_session_label(session_id)
            table.append((session_id, session_labels[session_id], pd.Timestamp(start), pd.Timestamp(end)))
        return table

    sessions_by_symbol = {symbol: session_table(windows) for symbol, windows in windows_by_symbol.items()}

    def boundary_rows(values: pd.DatetimeIndex, *, first: bool) -> dict[tuple[int, bool], int]:
        # Each instant's first (open) or last (close) row, as ``values == boundary`` would find it.
        rows: dict[tuple[int, bool], int] = {}
        for row, value in enumerate(values):
            if value is not pd.NaT and (not first or _instant(value) not in rows):
                rows[_instant(value)] = row
        return rows

    open_rows, close_rows = boundary_rows(starts, first=True), boundary_rows(ends, first=False)
    missing_boundaries: list[pd.Timestamp] = []
    absent: set[tuple[str, tuple[int, bool]]] = set()

    def boundary_present(boundary: pd.Timestamp, *, phase: str) -> bool:
        if _instant(boundary) in (open_rows if phase == "open" else close_rows):
            return True
        if (phase, _instant(boundary)) in absent:
            return False
        absent.add((phase, _instant(boundary)))
        inside = np.flatnonzero((starts < boundary) & (boundary < ends))
        if inside.size:
            raise ValueError(
                f"Daily {phase} boundary {boundary} falls inside an observed "
                "fine candle; provide finer execution data"
            )
        missing_boundaries.append(boundary)
        return False

    # E.4: boundaries a real strategy's Daily-only symbol needs. Event rows inserted
    # for tracker-only symbols are marked so real strategies end on their last row.
    real_boundaries: set[pd.Timestamp] = set()
    for symbol in windows_by_symbol:
        real_owned = not all(
            bool(getattr(strategies[index], "is_tracker", False))
            for index in symbol_strategy_indices[symbol]
        )
        for _, label, session_open, session_close in sessions_by_symbol[symbol]:
            if label not in daily_rows:
                continue
            boundary_present(session_open, phase="open")
            boundary_present(session_close, phase="close")
            if real_owned:
                real_boundaries.update((session_open, session_close))

    cache, clock_context, event_rows = _insert_execution_event_rows(
        cache, clock_context, missing_boundaries
    )
    starts = pd.DatetimeIndex(clock_context.source_starts)
    ends = pd.DatetimeIndex(clock_context.source_ends)

    symbols = all_symbols
    cache = _expand_cache_symbols(cache, symbols)
    d = len(getattr(cache, "all_dates"))
    k = len(explicit_daily_symbols)
    symbol_indices = np.asarray(
        [symbols.index(symbol) for symbol in explicit_daily_symbols], dtype=np.int32
    )
    open_prices = np.full((d, k), np.nan, dtype=np.float64)
    high_prices = np.full((d, k), np.nan, dtype=np.float64)
    low_prices = np.full((d, k), np.nan, dtype=np.float64)
    close_prices = np.full((d, k), np.nan, dtype=np.float64)
    open_eligible = np.zeros((d, k), dtype=np.bool_)
    range_eligible = np.zeros((d, k), dtype=np.bool_)
    close_eligible = np.zeros((d, k), dtype=np.bool_)
    period_complete = np.zeros((d, k), dtype=np.bool_)
    source_lifetime = np.zeros((d, k), dtype=np.bool_)
    initial_marks = np.full(k, np.nan, dtype=np.float64)
    volumes = np.full((d, k), np.nan, dtype=np.float64)
    daily_volume = getattr(daily_cache, "V", None)
    event_only_rows = np.zeros(d, dtype=np.bool_)
    tracker_only_event_rows = np.zeros(d, dtype=np.bool_)
    for event_timestamp, event_row in event_rows.items():
        event_only_rows[event_row] = True
        tracker_only_event_rows[event_row] = event_timestamp not in real_boundaries

    open_rows, close_rows = boundary_rows(starts, first=True), boundary_rows(ends, first=False)

    def boundary_row(boundary: pd.Timestamp, *, phase: str) -> int:
        row = (open_rows if phase == "open" else close_rows).get(_instant(boundary))
        if row is not None:
            return row
        values = starts if phase == "open" else ends
        matches = np.flatnonzero(values == boundary)
        if matches.size:
            return int(matches[0] if phase == "open" else matches[-1])
        inside = np.flatnonzero((starts < boundary) & (boundary < ends))
        if inside.size:
            raise ValueError(
                f"Daily {phase} boundary {boundary} falls inside an observed "
                "fine candle; provide finer execution data"
            )
        raise AssertionError("missing Daily boundary was not inserted")

    range_rows: dict[tuple[tuple[int, bool], tuple[int, bool]], int | None] = {}

    def first_range_row(session_start: pd.Timestamp, session_end: pd.Timestamp) -> int | None:
        """The session's first observed fine row with a complete primary bar (the same for every symbol)."""
        key = (_instant(session_start), _instant(session_end))
        if key not in range_rows:
            range_rows[key] = None
            observed = np.flatnonzero(
                (starts >= session_start)
                & (ends <= session_end)
                & (ends > starts)
            )
            if observed.size and primary_symbols:
                primary_columns = np.arange(len(primary_symbols), dtype=np.int32)
                fine_complete = np.all(
                    np.isfinite(
                        np.stack(
                            [
                                np.asarray(getattr(cache, name))[
                                    observed[:, None], primary_columns[None, :]
                                ]
                                for name in "OHLC"
                            ],
                            axis=0,
                        )
                    ),
                    axis=0,
                )
                eligible_rows = observed[np.any(fine_complete, axis=1)]
                if eligible_rows.size:
                    range_rows[key] = int(eligible_rows[0])
        return range_rows[key]

    source_period_rows: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, int, int]]] = {
        symbol: [] for symbol in explicit_daily_symbols
    }
    for coarse_column, symbol in enumerate(explicit_daily_symbols):
        source_column = daily_columns.get(symbol)
        if source_column is None:
            continue
        symbol_sessions = sessions_by_symbol[symbol]
        first_session_label = symbol_sessions[0][1]
        prior_rows = np.flatnonzero(daily_labels < first_session_label)
        if prior_rows.size:
            prior_close = float(daily_cache.C[int(prior_rows[-1]), source_column])
            if np.isfinite(prior_close) and prior_close > 0.0:
                initial_marks[coarse_column] = prior_close
        first_event = d
        last_event = -1
        for _, label, session_start, session_end in symbol_sessions:
            daily_row = daily_rows.get(label)
            if daily_row is None:
                continue
            open_row = boundary_row(session_start, phase="open")
            close_row = boundary_row(session_end, phase="close")
            open_price = float(daily_cache.O[daily_row, source_column])
            high_price = float(daily_cache.H[daily_row, source_column])
            low_price = float(daily_cache.L[daily_row, source_column])
            close_price = float(daily_cache.C[daily_row, source_column])
            if daily_volume is not None:
                volumes[open_row : close_row + 1, coarse_column] = float(
                    daily_volume[daily_row, source_column]
                )
            if np.isfinite(open_price) and open_price > 0.0:
                open_prices[open_row, coarse_column] = open_price
                open_eligible[open_row, coarse_column] = True
                first_event = min(first_event, open_row)
                last_event = max(last_event, open_row)
            if np.isfinite(close_price) and close_price > 0.0:
                close_prices[close_row, coarse_column] = close_price
                close_eligible[close_row, coarse_column] = True
                period_complete[close_row, coarse_column] = True
                first_event = min(first_event, close_row)
                last_event = max(last_event, close_row)
            range_row = first_range_row(session_start, session_end)
            if (
                range_row is not None
                and np.isfinite(high_price)
                and np.isfinite(low_price)
                and high_price > 0.0
                and low_price > 0.0
            ):
                high_prices[range_row, coarse_column] = high_price
                low_prices[range_row, coarse_column] = low_price
                range_eligible[range_row, coarse_column] = True
            daily_values = np.asarray(
                [
                    daily_cache.O[daily_row, source_column],
                    daily_cache.H[daily_row, source_column],
                    daily_cache.L[daily_row, source_column],
                    daily_cache.C[daily_row, source_column],
                ],
                dtype=np.float64,
            )
            if bool(np.all(np.isfinite(daily_values) & (daily_values > 0.0))):
                source_period_rows[symbol].append(
                    (session_start, session_end, open_row, close_row)
                )
        if last_event >= first_event:
            source_lifetime[first_event : last_event + 1, coarse_column] = True

    event_mask = open_eligible | close_eligible
    extras = dict(getattr(cache, "extra_matrices", None) or {})
    universe = extras.get("is_in_universe")
    if not isinstance(universe, np.ndarray) or universe.shape != (d, len(symbols)):
        universe = np.isfinite(np.asarray(cache.C, dtype=np.float64))
    else:
        universe = np.asarray(universe, dtype=np.bool_).copy()
    universe[:, symbol_indices] = event_mask
    extras["is_in_universe"] = universe

    daily_extras = dict(getattr(daily_cache, "extra_matrices", None) or {})
    for action_name in ("dividend", "dividends", "Dividends", "DIV"):
        source_action = daily_extras.get(action_name)
        if source_action is None:
            continue
        action = extras.get(action_name)
        if not isinstance(action, np.ndarray) or action.shape != (d, len(symbols)):
            action = np.zeros((d, len(symbols)), dtype=np.float64)
        else:
            action = np.asarray(action, dtype=np.float64).copy()
        action[:, symbol_indices] = 0.0
        for coarse_column, symbol in enumerate(explicit_daily_symbols):
            source_column = daily_columns.get(symbol)
            if source_column is None:
                continue
            for _, label, session_start, _ in sessions_by_symbol[symbol]:
                daily_row = daily_rows.get(label)
                if daily_row is None:
                    continue
                open_row = boundary_row(session_start, phase="open")
                value = float(source_action[daily_row, source_column])
                if np.isfinite(value):
                    action[open_row, symbol_indices[coarse_column]] = value
        extras[action_name] = action
        break

    source_split = daily_extras.get("split_ratio")
    if source_split is not None:
        split = extras.get("split_ratio")
        if not isinstance(split, np.ndarray) or split.shape != (d, len(symbols)):
            split = np.ones((d, len(symbols)), dtype=np.float64)
        else:
            split = np.asarray(split, dtype=np.float64).copy()
        split[:, symbol_indices] = 1.0
        for coarse_column, symbol in enumerate(explicit_daily_symbols):
            source_column = daily_columns.get(symbol)
            if source_column is None:
                continue
            for _, label, session_start, _ in sessions_by_symbol[symbol]:
                daily_row = daily_rows.get(label)
                if daily_row is None:
                    continue
                open_row = boundary_row(session_start, phase="open")
                value = float(source_split[daily_row, source_column])
                if np.isfinite(value) and value > 0.0:
                    split[open_row, symbol_indices[coarse_column]] = value
        extras["split_ratio"] = split
    cache = replace(cache, extra_matrices=extras)

    symbol_plans: list[tuple[Any, ...]] = []
    symbol_windows: list[tuple[pd.DataFrame, ...] | None] = []
    existing_symbol_plans = getattr(clock_context, "strategy_symbol_plans", ())
    existing_symbol_windows = getattr(clock_context, "strategy_symbol_windows", ())
    for strategy_index, representative in enumerate(clock_context.strategy_plans):
        existing = (
            existing_symbol_plans[strategy_index]
            if strategy_index < len(existing_symbol_plans)
            else None
        )
        existing_windows = (
            existing_symbol_windows[strategy_index]
            if strategy_index < len(existing_symbol_windows)
            else None
        )
        representative_windows = (
            clock_context.strategy_windows[strategy_index]
            if strategy_index < len(clock_context.strategy_windows)
            else clock_context.trading_windows
        )
        per_symbol: list[Any] = []
        per_symbol_windows: list[pd.DataFrame] = []
        for symbol_index, symbol in enumerate(symbols):
            base = (
                existing[symbol_index]
                if existing is not None and symbol_index < len(existing)
                else representative
            )
            windows = (
                existing_windows[symbol_index]
                if existing_windows is not None
                and symbol_index < len(existing_windows)
                else representative_windows
            )
            if symbol in source_period_rows and getattr(base, "is_daily", False):
                windows = windows_by_symbol[symbol]
                base = _bind_daily_source_periods(base, source_period_rows[symbol])
            per_symbol.append(base)
            per_symbol_windows.append(windows)
        symbol_plans.append(tuple(per_symbol))
        symbol_windows.append(
            tuple(per_symbol_windows)
            if any(
                not representative_windows.equals(candidate)
                for candidate in per_symbol_windows
            )
            else None
        )
    clock_context = replace(
        clock_context,
        strategy_symbol_plans=tuple(symbol_plans),
        strategy_symbol_windows=tuple(symbol_windows),
    )

    default_allowed = set(global_scope) if global_scope else set(primary_symbols)
    default_symbol_mask = np.asarray(
        [symbol in default_allowed for symbol in symbols], dtype=np.bool_
    )
    bindings = CoarseExecutionBindings(
        symbol_indices=symbol_indices,
        open_prices=open_prices,
        high_prices=high_prices,
        low_prices=low_prices,
        close_prices=close_prices,
        open_eligible=open_eligible,
        range_eligible=range_eligible,
        close_eligible=close_eligible,
        period_complete=period_complete,
        source_lifetime=source_lifetime,
        initial_marks=initial_marks,
        event_only_rows=event_only_rows,
        tracker_only_event_rows=tracker_only_event_rows,
        volumes=volumes,
    )
    return cache, bindings, default_symbol_mask, clock_context


def _runtime_library_keys(
    library: Mapping[str, Any], parsed_asts: Mapping[str, Expr]
) -> set[str]:
    """Return library names whose expressions require position/allocator runtime state."""

    expr_key_by_lower = {
        str(key).lower(): str(key)
        for key, value in (library or {}).items()
        if isinstance(value, str) and str(key) in parsed_asts
    }
    runtime_keys: set[str] = set()

    changed = True
    while changed:
        changed = False
        for key, ast in parsed_asts.items():
            if key in runtime_keys:
                continue
            names = _ast_variable_names(ast, skip_extern_symbol=True)
            if any(
                is_runtime_identifier(name)
                or str(name).lower() in _REALTEST_RUNTIME_LIBRARY_IDENTIFIERS
                for name in names
            ):
                runtime_keys.add(key)
                changed = True
                continue
            if _ast_has_runtime_library_func(ast):
                runtime_keys.add(key)
                changed = True
                continue
            for name in names:
                dep_key = expr_key_by_lower.get(str(name).lower())
                if dep_key in runtime_keys:
                    runtime_keys.add(key)
                    changed = True
                    break
    return runtime_keys


def _ast_has_runtime_library_func(ast: Expr) -> bool:
    found = False

    def _walk(node: Expr) -> None:
        nonlocal found
        if found:
            return
        match node:
            case FuncCall(name, args):
                if str(name).lower() in _REALTEST_RUNTIME_LIBRARY_FUNCS:
                    found = True
                    return
                # @name is a strategy, StatsGroup or Combined scope, known only while the run trades
                if (str(name).lower() == "extern" and len(args) == 2
                        and isinstance(args[0], Variable) and args[0].name.startswith("@")):
                    found = True
                    return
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
            case CrossAgg(_, args):
                for arg in args:
                    _walk(arg)
            case String() | Number() | Variable():
                return

    _walk(ast)
    return found


# Fields whose text has none of these read no calendar name that needs a check or its own vector.
CALENDAR_WORDS = ("rtweek", "endof", "barsleft", "datebars")


def _field_asts(
    strategies: Sequence[Any], library_asts: Mapping[str, Expr], words: tuple[str, ...]
) -> list[Expr]:
    """The library ASTs and the strategy expression fields whose text names one of ``words``."""
    from photontest.expr_parser import parse_expression

    return [*library_asts.values(), *(parse_expression(text) for strategy in strategies for text in _formula_texts(strategy)
                                      if any(word in text.lower() for word in words))]


def _formula_texts(strategy: Any) -> list[str]:
    values = [getattr(strategy, field_name, None)
              for field_name in dict.fromkeys((*STRATEGY_EXPRESSION_FIELDS, *get_preparable_expression_fields()))]
    return [value for value in (*values, *(text for _, text in target_event_formulas(strategy))) if isinstance(value, str)]


def _symbol_name_asts(strategies: Sequence[Any], library_asts: Mapping[str, Expr], symbols: Sequence[Any]) -> dict[Any, Expr]:
    """The formulas that say which symbol names are values: those that read ``Symbol``, and every other text with a name found there. A
    text that is no formula (``qty_round="1."``, a date) names none; the run itself reads or refuses it."""
    from photontest.expr_ast import walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    found = _field_asts(strategies, {}, ("symbol", "__rts_symref"))
    known = {str(symbol).lower() for symbol in symbols}
    beside = {node.name.lower().lstrip("$") for tree in (*library_asts.values(), *found) for node in walk(tree)
              if isinstance(node, Variable)} & known
    for text in {text for name in beside for strategy in strategies for text in _formula_texts(strategy) if name in text.lower()}:
        with contextlib.suppress(ExpressionSyntaxError):
            found.append(parse_expression(text))
    return {**library_asts, **dict(enumerate(found))}


def _reads_excursions(strategies: Any, options: Mapping[str, Any]) -> bool:
    """A formula or Library item reads MAE or MFE, of the open trade or of closed ones (``T.MAE``)."""
    from photontest.expr_ast import walk
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    words = ("mae", "mfe")
    try:
        library = {name: parse_expression(text) for name, text in (options.get("library") or {}).items()
                   if isinstance(text, str) and any(word in text.lower() for word in words)}
        trees = _field_asts(coerce_strategies(strategies)[0], library, words)
    except (ExpressionSyntaxError, ValueError):
        return False  # the run itself names a formula that does not read
    names = {f"{prefix}{word}" for prefix in ("", "t.", "trade_") for word in words}
    return any(isinstance(node, Variable) and node.name.lower() in names for tree in trees for node in walk(tree))


def _available_bar_names(strategies: Sequence[Any], library_asts: Mapping[str, Expr]) -> set[str]:
    """The ``*_avail`` indicator names the strategies and library read, as variables or as
    window calls with a min(BarNum, n) count (``ast_to_indicator_name``)."""
    from photontest.expr_ast import walk

    names: set[str] = set()
    for ast in _field_asts(strategies, library_asts, ("_avail", "bar_num", "barnum")):
        for node in walk(ast):
            name = (node.name if isinstance(node, Variable)
                    else ast_to_indicator_name(node.name, list(node.args)) if isinstance(node, FuncCall)
                    else None)
            if name and name.lower().endswith("_avail") and indicator_name_to_request(name) is not None:
                names.add(name)
    return names


def available_bar_matrices(
    cache: Any, strategies: Sequence[Any], library_asts: Mapping[str, Expr], **indicator_options: Any
) -> dict[str, np.ndarray]:
    """The ``*_avail`` matrices the strategies and library read: each indicator over the
    symbol's available bars, native's min(BarNum, n) window. Shared by every run path."""
    avail_names = _available_bar_names(strategies, library_asts)
    if not avail_names:
        return {}
    avail_requests: dict[str, Any] = {}
    for name in sorted(avail_names):
        avail_requests = merge_indicator_requests(avail_requests, indicator_name_to_request(name))
    built = build_in_column_blocks(
        cache,
        partial(compute_indicators, requests=avail_requests,
                use_available_bars=True, own_bar_ma=True, **indicator_options),
        matrices=indicator_footprint(avail_requests, itemsize=4),
    )
    by_lower = {str(key).lower(): value for key, value in built.items()}
    aliases: dict[str, np.ndarray] = {}
    for name in avail_names:
        base = by_lower.get(name[:-6].lower())
        if base is None:
            raise ValueError(f"{name}: the available-bar indicator {name[:-6]!r} could not be built")
        aliases[name] = base
    return aliases


def _ast_variable_names(ast: Expr, *, skip_extern_symbol: bool) -> set[str]:
    names: set[str] = set()

    def _walk(node: Expr) -> None:
        match node:
            case Variable(name):
                names.add(str(name))
            case Offset(inner, n):
                _walk(inner)
                _walk(n)
            case BinOp(_, left, right) | Compare(_, left, right):
                _walk(left)
                _walk(right)
            case UnaryOp(_, operand):
                _walk(operand)
            case FuncCall(name, args):
                start = (
                    1
                    if skip_extern_symbol
                    and str(name).lower() == "extern"
                    and len(args) >= 1
                    else 0
                )
                for arg in args[start:]:
                    _walk(arg)
            case CrossAgg(_, args):
                for arg in args:
                    _walk(arg)
            case String() | Number():
                return

    _walk(ast)
    return names


def _inline_runtime_library_aliases_in_strategies(
    strategies: list[Any],
    runtime_aliases: Mapping[str, Expr],
) -> list[Any]:
    if not runtime_aliases:
        return strategies

    aliases_by_lower = {
        str(key).lower(): value for key, value in runtime_aliases.items()
    }
    rewritten: list[Any] = []
    for strategy in strategies:
        new_strategy = copy.copy(strategy)
        changed = False
        for field_name, expr in [*((name, getattr(new_strategy, name, None)) for name in STRATEGY_EXPRESSION_FIELDS),
                                 *target_event_formulas(new_strategy)]:
            if expr is None or (isinstance(expr, str) and not expr.strip()):
                continue
            ast = (
                expr
                if isinstance(
                    expr,
                    (
                        Number,
                        Variable,
                        Offset,
                        BinOp,
                        UnaryOp,
                        Compare,
                        FuncCall,
                        CrossAgg,
                    ),
                )
                else None
            )
            if ast is None:
                try:
                    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

                    ast = parse_expression(str(expr))
                except ExpressionSyntaxError:
                    continue
            expanded = _inline_runtime_library_aliases_in_ast(
                ast, aliases_by_lower, stack=()
            )
            if expanded != ast:
                set_strategy_formula(new_strategy, field_name, ast_to_string(expanded))
                changed = True
        rewritten.append(new_strategy if changed else strategy)
    return rewritten


def _inline_runtime_library_aliases_in_group_formulas(options: dict[str, Any], runtime_aliases: Mapping[str, Expr]) -> None:
    """Inline runtime Library items into StatsGroup MaxNewPos, MaxEntries and formula cap formulas (evaluated like
    strategy fields)."""
    groups = options.get("stats_groups")
    if not runtime_aliases or not isinstance(groups, Mapping):
        return
    from photontest.expr_parser import parse_expression

    aliases = {str(key).lower(): value for key, value in runtime_aliases.items()}
    out = {}
    for name, cfg in groups.items():
        formula_keys = {"maxnewpositions", "maxnewpos", "maxpositions", "maxgrossexposure", "maxnetexposure",
                        "minnetexposure", "maxexposure", "maxgrossexp", "maxnetexp", "minnetexp", "maxentries"}
        for key in [k for k in cfg if str(k).lower().replace("_", "") in formula_keys] if isinstance(cfg, Mapping) else ():
            value = cfg.get(key)
            if isinstance(value, str):
                try:
                    float(value)
                except ValueError:
                    expanded = _inline_runtime_library_aliases_in_ast(parse_expression(value), aliases, stack=())
                    cfg = {**cfg, key: ast_to_string(expanded)}
        out[name] = cfg
    options["stats_groups"] = out


def _inline_runtime_library_aliases_in_ast(
    ast: Expr,
    aliases_by_lower: Mapping[str, Expr],
    *,
    stack: tuple[str, ...],
) -> Expr:
    match ast:
        case Variable(name):
            key = str(name).lower()
            replacement = aliases_by_lower.get(key)
            if replacement is None:
                return ast
            if key in stack:
                cycle = " -> ".join([*stack, key])
                raise ValueError(f"Runtime library alias cycle detected: {cycle}")
            return _inline_runtime_library_aliases_in_ast(
                replacement, aliases_by_lower, stack=(*stack, key)
            )
        case Offset(inner, n):
            return Offset(
                _inline_runtime_library_aliases_in_ast(
                    inner, aliases_by_lower, stack=stack
                ),
                _inline_runtime_library_aliases_in_ast(
                    n, aliases_by_lower, stack=stack
                ),
            )
        case BinOp(op, left, right):
            return BinOp(
                op,
                _inline_runtime_library_aliases_in_ast(
                    left, aliases_by_lower, stack=stack
                ),
                _inline_runtime_library_aliases_in_ast(
                    right, aliases_by_lower, stack=stack
                ),
            )
        case Compare(op, left, right):
            return Compare(
                op,
                _inline_runtime_library_aliases_in_ast(
                    left, aliases_by_lower, stack=stack
                ),
                _inline_runtime_library_aliases_in_ast(
                    right, aliases_by_lower, stack=stack
                ),
            )
        case UnaryOp(op, operand):
            return UnaryOp(
                op,
                _inline_runtime_library_aliases_in_ast(
                    operand, aliases_by_lower, stack=stack
                ),
            )
        case FuncCall(name, args):
            if str(name).lower() == "extern" and len(args) >= 1:
                rebuilt = [args[0]]
                rebuilt.extend(
                    _inline_runtime_library_aliases_in_ast(
                        arg, aliases_by_lower, stack=stack
                    )
                    for arg in args[1:]
                )
                return FuncCall(str(name), tuple(rebuilt))
            rebuilt = tuple(
                _inline_runtime_library_aliases_in_ast(arg, aliases_by_lower, stack=stack)
                for arg in args
            )
            if str(name).lower() in {"if", "iif"} and rebuilt != args:
                if any(isinstance(node, FuncCall) and node.name.lower() in {"rt_assert", "rt_assert_if"}
                       for arg in rebuilt for node in walk(arg)):
                    return FuncCall("rt_assert_if", rebuilt)
            return FuncCall(str(name), rebuilt)
        case CrossAgg(func, args):
            return CrossAgg(
                str(func),
                tuple(
                    _inline_runtime_library_aliases_in_ast(
                        arg, aliases_by_lower, stack=stack
                    )
                    for arg in args
                ),
            )
        case String() | Number():
            return ast
    return ast


def _inline_strategy_parameter_scalars(
    strategies: list[Any],
    global_parameters: Mapping[str, Any] | None,
) -> list[Any]:
    rewritten: list[Any] = []
    any_changed = False
    for strategy in strategies:
        params: dict[str, Any] = {}
        if isinstance(global_parameters, Mapping):
            params.update(dict(global_parameters))
        local_parameters = getattr(strategy, "parameters", None)
        if isinstance(local_parameters, Mapping):
            params.update(dict(local_parameters))
        if not params:
            rewritten.append(strategy)
            continue

        parsed_by_field: dict[str, Expr] = {}
        for field_name, expr in [*((name, getattr(strategy, name, None)) for name in STRATEGY_EXPRESSION_FIELDS),
                                 *target_event_formulas(strategy)]:
            if expr is None or (isinstance(expr, str) and not expr.strip()):
                continue
            if isinstance(
                expr,
                (Number, Variable, Offset, BinOp, UnaryOp, Compare, FuncCall, CrossAgg),
            ):
                parsed_by_field[field_name] = expr
                continue
            try:
                from photontest.expr_parser import ExpressionSyntaxError, parse_expression

                parsed_by_field[field_name] = parse_expression(str(expr))
            except ExpressionSyntaxError:
                continue
        scalars = build_scalar_env({}, params, referenced_asts=parsed_by_field)
        if not scalars:
            rewritten.append(strategy)
            continue

        new_strategy = copy.copy(strategy)
        changed = False
        for field_name, ast in parsed_by_field.items():
            expanded = substitute_scalars(ast, scalars)
            if expanded != ast:
                set_strategy_formula(new_strategy, field_name, ast_to_string(expanded))
                changed = True
        rewritten.append(new_strategy if changed else strategy)
        any_changed = any_changed or changed
    return rewritten if any_changed else strategies


def max_lookback_from_requests(requests: dict[str, Any]) -> int:
    """Best-effort max lookback derived from indicator request sets."""
    m = 0
    for v in (requests or {}).values():
        if isinstance(v, set):
            for x in v:
                try:
                    m = max(m, int(x))
                except (TypeError, ValueError, OverflowError):
                    continue
        elif isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, set):
                    for x in vv:
                        try:
                            m = max(m, int(x))
                        except (TypeError, ValueError, OverflowError):
                            continue
    return int(m)


def derive_start_idx(
    bar_dates: Any | None,
    *,
    analysis_start: Any | None = None,
    max_lookback: int = 0,
) -> int:
    """Derive the first executable bar index (date-aligned + warmup)."""
    if bar_dates is None:
        return max(0, int(max_lookback))
    dates = pd.to_datetime(bar_dates, errors="coerce")
    dates = dates[~pd.isna(dates)]
    if len(dates) == 0:
        return max(0, int(max_lookback))
    if analysis_start is None:
        return max(0, int(max_lookback))
    ts = pd.to_datetime(analysis_start, errors="coerce")
    if pd.isna(ts):
        return max(0, int(max_lookback))
    if ts.tzinfo is None and dates.tz is not None:
        ts = ts.tz_localize(dates.tz)  # a date means the bars' own calendar day
    idx = int(
        np.searchsorted(
            np.asarray(dates, dtype="datetime64[ns]"), ts.to_datetime64(), side="left"
        )
    )
    return max(0, idx, int(max_lookback))


_BAR_ALIGNED_RESULT_KEYS = (
    "equity_curve",
    "equity_curve_alloc",
    "equity_curve_alloc_net",
    "equity_curve_percent",
    "portfolio_equity_curve",
    "position_history",
    "gross_exposure_frac",
    "net_exposure_frac",
    "long_exposure_frac",
    "short_exposure_frac",
    "portfolio_gross_exposure_frac",
    "portfolio_net_exposure_frac",
    "portfolio_long_exposure_frac",
    "portfolio_short_exposure_frac",
    "realtest_period_profit",
    "realtest_period_allocation",
)


def _attach_timeframe_result_contract(
    results: list[dict[str, Any]],
    *,
    timeframe_config: TimeframeConfig,
    bar_dates: Any | None,
    output_start_idx: int = 0,
    market: str = "equity",
    session_boundary_time: str | None = None,
    calendar: str | None = None,
    session_bar_label: str | None = None,
    bar_label: str = "close",
    bar_offset_minutes: int | None = None,
    capital_factor: float | None = None,
    fixed_sizing_capital: float | None = None,
    signal_timing: str = "previous_completed_bar",
    decision_timing: str = "previous_completed_bar",
    order_timing: str = "candidate_bar",
    fill_timing: str = "next_bar_open_or_intrabar_order_touch",
    rts_capture: dict[str, Any] | None = None,
) -> None:
    """Attach one consistent timeframe contract to every Photon result.

    Intraday session labels are the engine's session ids (a declared calendar's
    overnight session is labelled by its trading date); ``session_bar_label`` is
    the bar edge the engine read (unset when the data does not declare one).
    """

    dates = list(pd.to_datetime(bar_dates)) if bar_dates is not None else []
    start = min(max(0, int(output_start_idx)), len(dates))
    full_count = len(dates)
    result_dates = dates[start:]
    session_labels: list[int] | None = None
    session_policy: dict[str, str] | None = None
    if timeframe_config.is_intraday and dates:
        from photontest.bar_context import engine_session_ids

        boundary_time = str(session_boundary_time or "00:00").strip() or "00:00"
        session_labels = [
            int(value)
            for value in engine_session_ids(
                pd.DatetimeIndex(dates), session_boundary_time=boundary_time, calendar=calendar or None,
                timeframe=timeframe_config.timeframe, bar_label=session_bar_label,
            )[start:]
        ]
        timezone = pd.DatetimeIndex(dates).tz
        session_policy = {
            "kind": (
                "calendar_day" if boundary_time == "00:00" else "economic_session"
            ),
            "market": str(market or "equity"),
            "timezone": str(timezone) if timezone is not None else "naive",
            "boundary_time": boundary_time,
        }
    for result in results:
        result["timeframe"] = timeframe_config.timeframe
        result["is_intraday"] = timeframe_config.is_intraday
        if timeframe_config.is_intraday and result.get('realtest_compounded') is not None:
            if rts_capture is not None and result.get('realtest_period_profit') is not None:
                # RTS reports roll these per-bar periods up to sessions (realtest_execution._rts_session_days).
                rts_capture.setdefault('realtest_periods', {})[result.get('strategy_name')] = {
                    key: list(result[key][start:]) for key in ('realtest_period_profit', 'realtest_period_allocation')}
        result["bars_per_session"] = timeframe_config.bars_per_session
        result["trading_days_per_year"] = timeframe_config.trading_days_per_year
        result["bar_dates"] = list(result_dates)
        if session_labels is not None and session_policy is not None:
            result["session_labels"] = list(session_labels)
            result["session_policy"] = dict(session_policy)
        result["temporal_contract"] = build_temporal_contract(
            timeframe=timeframe_config.timeframe,
            is_intraday=timeframe_config.is_intraday,
            bars_per_session=timeframe_config.bars_per_session,
            trading_days_per_year=timeframe_config.trading_days_per_year,
            bar_count=len(result_dates),
            session_labels=session_labels,
            session_policy=session_policy,
            bar_label=bar_label,
            bar_offset_minutes=bar_offset_minutes,
            capital_factor=capital_factor,
            fixed_sizing_capital=fixed_sizing_capital,
            signal_timing=signal_timing,
            decision_timing=decision_timing,
            order_timing=order_timing,
            fill_timing=fill_timing,
        )
        if start:
            result["source_bar_offset"] = start
            for key in _BAR_ALIGNED_RESULT_KEYS:
                values = result.get(key)
                if isinstance(values, (list, tuple, np.ndarray)) and len(values) == full_count:
                    result[key] = list(values[start:])
        else:
            for key in _BAR_ALIGNED_RESULT_KEYS:
                values = result.get(key)
                if isinstance(values, (tuple, np.ndarray)) and len(values) == full_count:
                    result[key] = list(values)
        if start and isinstance(result.get("pnl_attribution"), dict):
            def slice_report(value):
                if isinstance(value, dict):
                    # The per-session views start at the analysis start already (results._pnl_attribution).
                    return {key: item if key in ("daily_by_symbol", "exposure") else slice_report(item)
                            for key, item in value.items()}
                if isinstance(value, list) and len(value) == full_count:
                    return value[start:]
                return value
            result["pnl_attribution"] = slice_report(result["pnl_attribution"])
        if start and isinstance(result.get("refused_entries"), list):
            kept_dates = {str(date) for date in result_dates}
            # the truncation marker row carries no date and is kept
            result["refused_entries"] = [row for row in result["refused_entries"]
                                         if "date" not in row or row["date"] in kept_dates]
        trades = result.get("trades")
        if start and isinstance(trades, list):
            rebased_trades: list[Any] = []
            for trade in trades:
                if not isinstance(trade, dict):
                    rebased_trades.append(trade)
                    continue
                rebased = dict(trade)
                entry_bar = rebased.get("entry_date")
                if (
                    isinstance(entry_bar, (int, np.integer))
                    and not isinstance(entry_bar, bool)
                    and int(entry_bar) < start
                ):
                    continue
                for date_key in ("entry_date", "exit_date"):
                    value = rebased.get(date_key)
                    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                        rebased[date_key] = int(value) - start
                rebased_trades.append(rebased)
            result["trades"] = rebased_trades
        portfolio = result.get("portfolio")
        if isinstance(portfolio, dict):
            curve = portfolio.get("equity_curve")
            if isinstance(curve, (list, tuple, np.ndarray)) and len(curve) == full_count:
                if start:
                    portfolio["equity_curve"] = list(curve[start:])
                elif not isinstance(curve, list):
                    portfolio["equity_curve"] = list(curve)



def _analysis_window_kwargs(opts: dict[str, Any] | None) -> dict[str, Any]:
    opts = opts or {}
    return {
        "analysis_start": opts.get("analysis_start"),
        "analysis_end": opts.get("analysis_end"),
        "start_date": opts.get("start_date"),
        "end_date": opts.get("end_date"),
    }


def _cut_source(source: Any, end: Any) -> Any:
    """``source``, the data a run was given (a frame indexed by date, or by date and symbol, or a SharedDataCache),
    without its bars after ``end``: what a run that ended there would have been given (the Learn audit's cut)."""
    stamp = pd.Timestamp(end)
    if isinstance(source, SharedDataCache):
        dates = pd.DatetimeIndex(source.all_dates)
        rows = int(dates.searchsorted(stamp, side="right"))
        extra = {key: value[:rows] if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == len(dates)
                 else value for key, value in (source.extra_matrices or {}).items()}
        return replace(source, **{name: getattr(source, name)[:rows] for name in ("O", "H", "L", "C", "V")},
                       all_dates=dates[:rows], date_to_row={key: row for key, row in source.date_to_row.items()
                                                            if row < rows},
                       extra_matrices=extra if source.extra_matrices is not None else None)
    if isinstance(source, pd.DataFrame):
        index = source.index
        named = isinstance(index, pd.MultiIndex) and "date" in index.names
        dates = pd.DatetimeIndex(index.get_level_values("date" if named else 0))
        if dates.tz is not None and stamp.tzinfo is None:
            stamp = stamp.tz_localize(dates.tz)
        out = source.loc[np.asarray(dates <= stamp)]
        out.attrs = dict(source.attrs)
        return out
    raise ValueError(f"the audit cuts the run's data at each cut date, but cannot cut {type(source).__name__} data; "
                     "give the run a DataFrame or a SharedDataCache")


def _learn_rebuild(strategies: Any, source: Any, capital: float, options: Mapping[str, Any] | None, bar_dates: Any,
                   symbols: Sequence[Any], learn_features: Mapping[str, str]) -> Any:
    """``rebuild(cut_row)`` for the Learn audit: every Learn feature-library item computed again by the run's own
    preparation (``learn_only="features"``) on the data it was given cut after bar ``cut_row`` (``_cut_source``),
    so a Column, feature provider, Data or Library item that reads later bars of its input gives other values there.
    A symbol with no bar by then is missing."""
    dates = pd.DatetimeIndex(bar_dates)
    names = [str(symbol) for symbol in symbols]

    def rebuild(cut_row: int) -> dict[str, np.ndarray]:
        rows = int(cut_row) + 1
        got = _run_backtest(strategies, _cut_source(source, dates[cut_row]), capital, options,
                            learn_only="features")
        if not pd.DatetimeIndex(got["dates"]).equals(dates[:rows]):
            raise ValueError(f"the data cut at {dates[cut_row]} gives other bars than the first {rows} of the run")
        where = {str(symbol): j for j, symbol in enumerate(got["symbols"])}
        cols = np.asarray([where.get(name, -1) for name in names], dtype=np.int64)
        out = {}
        for key in learn_features:
            values = np.broadcast_to(np.asarray(got["features"][key], dtype=np.float64), (rows, len(where)))
            full = np.full((rows, len(names)), np.nan)
            full[:, cols >= 0] = values[:, cols[cols >= 0]]
            out[key] = full
        return out

    return rebuild


def _drop_off_calendar_rows(frame: Any, calendar: Any, options: Mapping[str, Any]) -> Any:
    """With a declared exchange calendar, drop the daily (date, symbol) rows dated off that calendar's sessions (a
    stray holiday row), so lookbacks count only real sessions. One warning names each symbol, its dates and the row
    count; the run continues. Intraday bars are left as they are: their session needs the bar's clock and label."""
    if not calendar or not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.MultiIndex) or frame.empty:
        return frame
    from photontest.bar_context import resolve_calendar_trading_windows
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    timeframe = options.get("timeframe") or frame.attrs.get("timeframe")
    if timeframe:
        try:
            if _normalize_timeframe_code(timeframe, field_name="timeframe") != "1d":
                return frame
        except ValueError:  # a bar size the clock code does not name (2h) is not daily
            return frame
    dates = frame.index.get_level_values(0)
    unique = pd.DatetimeIndex(dates.unique())
    if not (unique == unique.normalize()).all():
        return frame
    sessions = pd.DatetimeIndex(unique.tz_localize(None) if unique.tz is not None else unique).strftime("%Y%m%d")
    windows = resolve_calendar_trading_windows(str(calendar), unique.min().tz_localize(None) - pd.Timedelta(days=7),
                                               unique.max().tz_localize(None) + pd.Timedelta(days=7))
    off = unique[~np.isin(sessions.astype(int), windows["session_id"].to_numpy())]
    if not len(off):
        return frame
    drop = dates.isin(off)
    dropped = frame.index[drop]
    detail = "; ".join(
        f"{symbol}: {len(group)} row(s) on {', '.join(sorted({str(pd.Timestamp(d).date()) for d in group}))}"
        for symbol, group in pd.Series(dropped.get_level_values(0), index=dropped.get_level_values(1)).groupby(level=0))
    warnings.warn(f"dropped {int(drop.sum())} row(s) outside the {calendar} calendar's sessions ({detail})",
                  UserWarning, stacklevel=3)
    kept = frame[~drop]
    kept.attrs = dict(frame.attrs)
    return kept


@ordinary_page_advice()
def run_backtest(
    strategies: Any,
    df_or_cache: Any,
    initial_capital: float = 100000.0,
    options: dict[str, Any] | None = None,
) -> dict[str, Any] | list[dict[str, Any]]:
    from photontest.engine.rust import dispatch as rust_dispatch
    from photontest.futures_contracts import add_rolls
    from photontest.python_strategy import PythonStrategy
    from photontest.tree._sleeve import sleeve_columns
    from photontest.user_frame import read_bar_size, read_frame, read_times_as_stamped

    if isinstance(df_or_cache, pd.DataFrame) and not len(df_or_cache):
        raise ValueError("the table has no rows, so there is nothing to test")
    if any(isinstance(item, PythonStrategy) for item in (strategies if isinstance(strategies, (list, tuple)) else [strategies])):
        raise ValueError("a PythonStrategy runs with pt.run_backtest_protocol(...); pt.run_backtest would never call its Python code")
    df_or_cache = read_frame(df_or_cache, options or {})
    strategies, options = sleeve_columns(strategies, options)
    given = df_or_cache, options
    df_or_cache, options = read_bar_size(*given, own_clocks=lambda: _names_a_clock(strategies, options or {}))
    options = read_times_as_stamped(given, (df_or_cache, options), strategies)
    if isinstance(options, Mapping) and options.get("calendar"):
        df_or_cache = _drop_off_calendar_rows(df_or_cache, options["calendar"], options)
    accrue = options.get("accrue_funding") if isinstance(options, Mapping) else None
    if accrue is not False:
        if isinstance(df_or_cache, pd.DataFrame):
            metadata, columns = df_or_cache.attrs, df_or_cache.columns
        elif isinstance(df_or_cache, SharedDataCache):
            metadata, columns = df_or_cache.build_metadata or {}, df_or_cache.extra_matrices or {}
        else:
            metadata, columns = {}, ()
        provenance = metadata.get("data_provenance")
        if (isinstance(provenance, Mapping)
                and provenance.get("provider") == "binance_vision" and provenance.get("market") == "um"):
            if "funding_rate" in columns and accrue is None:
                options = {**(options or {}), "accrue_funding": True}
            elif "funding_rate" not in columns and accrue is True:
                raise ValueError("accrue_funding=True requires a 'funding_rate' column for Binance USD-M data")
    metadata = (df_or_cache.attrs if isinstance(df_or_cache, pd.DataFrame)
                else getattr(df_or_cache, "build_metadata", None)) or {}
    bound = metadata.get("dataset_columns") if isinstance(metadata, Mapping) else None
    if bound and not (options or {}).get("dataset_columns"):
        # A frame from data_sources.datasets.bind_datasets (or its cache): its StoreValue columns are known only
        # at the close.
        options = {**(options or {}), "dataset_columns": list(bound)}
    if (options or {}).get("min_order") is not None:
        # MinOrder: specs, for both cores: its value, the bound specs columns, and one missing-minimum warning.
        from photontest.data_sources.datasets import check_min_order
        check_min_order(strategies, df_or_cache, options)
    _warn_intraday_this_close_exits(strategies, df_or_cache, options)
    _check_bar_times(strategies, df_or_cache, options)
    _refuse_close_print_reads(strategies, df_or_cache, options)
    df_or_cache, options = orders_mode.prepare_run(strategies, df_or_cache, options)
    if not (options or {}).get("track_excursions") and _reads_excursions(strategies, options or {}):
        options = {**(options or {}), "track_excursions": True}  # without it they read 0
    options = rust_dispatch.with_engine_default(options)
    if rust_dispatch.requested(options):
        results = rust_dispatch.run(strategies, df_or_cache, initial_capital, options, _test_on_python)
        return add_rolls(_say_data_notices(results, options, strategies, df_or_cache), options)
    if (options or {}).get("_event_holdings"):
        raise ValueError("event holdings run on the Rust core only (core='rust' or 'rust_only')")
    if (options or {}).get("shrink_to_fit") is not None:
        raise ValueError("Settings ShrinkToFit runs on the Rust core only (core='rust')")
    if (options or {}).get("idle_cash") is not None:
        raise ValueError("Settings IdleCash runs on the Rust core only (core='rust')")
    if (options or {}).get("currency"):
        raise ValueError("Settings Currency runs on the Rust core only (core='rust')")
    results = _test_on_python(strategies, df_or_cache, initial_capital, options)
    return add_rolls(_say_data_notices(results, options, strategies, df_or_cache), options)


def _test_on_python(strategies: Any, df_or_cache: Any, initial_capital: float, options: Mapping[str, Any] | None) -> Any:
    """A test on the Python engine stops at a StatsGroup limit that this engine would leave out (``group_limits``). Next-bar orders
    and the preparation of a live stop also come here and are no tests: every live path is one of the two."""
    if orders_mode._ACTIVE.get() is None and not (options or {}).get("_setup_locals_sink"):
        if unkept := unkept_group_limits(coerce_strategies(strategies)[0], options):
            raise ValueError("; ".join(unkept))
    return _run_backtest_scheduled(strategies, df_or_cache, initial_capital, options)


def _check_bar_times(strategies: Any, df_or_cache: Any, options: Mapping[str, Any] | None) -> None:
    """The notices about the bars' times (``time_index_guard``), for both engines; a live step has given its own."""
    opts = resolve_timeframe_options(options, df_or_cache)
    mode = str(opts.get("time_index_guard") or "warn").strip().lower()
    if mode == "off" or opts.get("_live_step"):
        return
    timeframe = str(opts.get("timeframe") or "1d")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the run says itself which bar size it does not know
            config = make_timeframe_config(timeframe=timeframe, market=str(opts.get("market") or "equity"),
                                           bars_per_session=opts.get("bars_per_session"))
        coerced, _ = coerce_strategies(strategies)
    except (TypeError, ValueError):  # the run refuses the value itself
        return
    if _decides_on_other_bars(coerced, df_or_cache, opts):
        return
    validate_time_index_shape(df_or_cache, config, mode=mode, session_boundary_time=opts.get("session_boundary_time"),
                              calendar=opts.get("calendar") or None,
                              bar_label=opts.get("bar_label") or (getattr(df_or_cache, "attrs", None) or {}).get("bar_label"))


def _names_a_clock(strategies: Any, options: Mapping[str, Any]) -> bool:
    """Whether anything of the run decides or reads on a bar size of its own. Such a run also needs the bars' label, their zone or
    a calendar once their size is known, so only the person can say it; unsaid, the run stays what it was."""
    from photontest.engine.source_clock import BAR_TIME_READS, has_expression_clock_bindings
    from photontest.expr_parser import ExpressionSyntaxError

    if options.get("tf_data") or options.get("feature_providers"):
        return True
    try:
        coerced, _ = coerce_strategies(strategies)
        return (any(getattr(strategy, "decision_timeframe", None) or getattr(strategy, "bar_size", None) for strategy in coerced)
                or has_expression_clock_bindings(coerced, options, besides=BAR_TIME_READS))  # a bar's own time needs none of these
    except (TypeError, ValueError, ExpressionSyntaxError):  # the run itself refuses such a strategy or formula, in its own words
        return True


def _decides_on_other_bars(strategies: Sequence[Any], df_or_cache: Any, opts: Mapping[str, Any]) -> bool:
    """Data declared finer than the test, under a clock of its own: its rows are not counted by the test's bar size."""
    from photontest.engine.source_clock import _source_timeframe, has_expression_clock_bindings
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    try:
        source = _source_timeframe(df_or_cache, opts, required=False)[0]
        test = _normalize_timeframe_code(opts.get("timeframe") or "1d", field_name="timeframe")
    except ValueError:  # the run refuses the declaration itself
        return False
    return source not in (None, test) and (
        any(getattr(strategy, "decision_timeframe", None) for strategy in strategies)
        or has_expression_clock_bindings(strategies, opts))


def _say_data_notices(results: Any, options: Mapping[str, Any] | None, strategies: Any, data: Any) -> Any:
    """What a run found in the data, the same on both engines: one warning for each of the first three symbols whose data ended
    before the test, and one for all entries lost because their symbol had no next bar."""
    from photontest.data_sources.symbol_info import foreign_currency_line
    from photontest.engine.results import DataNotice, big_contract_line, borrowed_line, dropped_entries_lines, empty_days_line

    if (options or {}).get("_live_step") or (options or {}).get("_slim_result"):
        return results
    rows = [row for row in (results if isinstance(results, list) else [results]) if isinstance(row, dict)]
    book = next((row for row in rows if row.get("strategy_name") == "PORTFOLIO"), rows[0] if rows else {})
    sleeves = [] if (options or {}).get("rt_source_lifecycle") else strategies if isinstance(strategies, (list, tuple)) else [strategies]
    # a script's Import says its own; with Settings Currency they are converted
    marked = (options or {}).get("instrument_metadata_by_symbol") if sleeves and not (options or {}).get("currency") else None
    present = getattr(getattr(data, "index", None), "levels", (None, marked))[1] if marked else ()
    foreign = foreign_currency_line({symbol: marked[symbol] for symbol in present if symbol in marked})
    for line in filter(None, [big_contract_line(book, options or {}), borrowed_line(book, options or {}), empty_days_line(sleeves, data), foreign]):
        for row in rows:
            row.update({key: [*(row.get(key) or ()), {"stage": "info", "handler": "data_notice", "exception_type": "Info", "message": line}]
                        for key in ("warning_events", "build_warning_details")})
    row = results[0] if isinstance(results, list) and results else results
    events = row.get("warning_events") if isinstance(row, Mapping) else None
    endings = [event for event in events or () if event.get("handler") == "symbol_data_end"]
    for event in endings[:3]:
        warnings.warn(event["message"], UserWarning, stacklevel=4)
    if len(endings) > 3:
        warnings.warn(f"the data of {len(endings) - 3} more symbols ended early too (the result's warning_events names them)",
                      UserWarning, stacklevel=4)
    for line in dropped_entries_lines([row] if isinstance(row, Mapping) else []):
        warnings.warn(line, DataNotice, stacklevel=4)
    return results


def _warn_intraday_this_close_exits(strategies: Any, df_or_cache: Any, options: Mapping[str, Any] | None) -> None:
    """One warning per run, on both cores: an exit_time 'this_close' on an intraday clock fills at the bar's close,
    which no live order reaches (live refuses it at activation). The run's own timeframe (option, else the data's
    attrs) and strategy coercion (a dict strategy) decide."""
    from photontest.engine.strategy_clock import _INTRADAY_TIMEFRAME_MINUTES
    from photontest.order_timing import normalize_exit_rule_time

    opts = resolve_timeframe_options(options, df_or_cache)
    if str(opts.get("timeframe") or "1d").strip().lower() not in _INTRADAY_TIMEFRAME_MINUTES:
        return
    names = []
    try:
        coerced, _ = coerce_strategies(strategies)
    except (TypeError, ValueError):  # the run refuses the strategy itself
        return
    for st in coerced:
        try:
            timing = normalize_exit_rule_time(getattr(st, "exit_time", None) or opts.get("exit_time"))
        except ValueError:  # the run refuses the value itself
            continue
        if timing == "this_close":
            names.append(str(getattr(st, "name", "")))
    if names:
        warnings.warn(f"exit_time 'this_close' on an intraday clock ({', '.join(names)}) fills at the bar's close, "
                      "which no live order reaches. Live forms: 'next_open' (a market order sent right after the bar "
                      "closes) and 'session_close' (the official close)", UserWarning, stacklevel=3)


def _refuse_close_print_reads(strategies: Any, df_or_cache: Any, options: Mapping[str, Any] | None) -> None:
    """The official close print of an intraday load (load_flexdata close_auction=True) is a fill price, known only
    after the close: no formula may read it, on both cores. A daily column of that name stays an ordinary input."""
    from photontest.engine.input_columns import _text_tokens
    from photontest.engine.strategy_clock import _INTRADAY_TIMEFRAME_MINUTES

    columns = (df_or_cache.columns if isinstance(df_or_cache, pd.DataFrame)
               else getattr(df_or_cache, "extra_matrices", None) or ())
    if "close_auction" not in columns:
        return
    opts = resolve_timeframe_options(options, df_or_cache)
    if str(opts.get("timeframe") or "1d").strip().lower() not in _INTRADAY_TIMEFRAME_MINUTES:
        return
    named: set[str] = set()
    _text_tokens([strategies if isinstance(strategies, (list, tuple)) else [strategies],
                  *(opts.get(key) for key in ("library", "data_definitions", "learn", "exposure_groups", "stats_groups",
                                              "rt_group_caps", "max_new_entries", "max_new_entries_per_strategy"))],
                 named, set())
    if "close_auction" in named:
        raise ValueError("a formula reads close_auction: the official close print is known only after the close, so it "
                         "is a fill price (exit_time: session_close fills there) and not a signal")


def _mark_stale_closes(cache: Any, opts: Mapping[str, Any]) -> Any:
    """A step session's feed misses (``stale_symbols``) become real bars with an unknown close for the own-bar
    lookbacks (own_bars.STALE_CLOSE). A key that names no bar or symbol is left to resolve_step_inputs' own error."""
    stale = opts.get("stale_symbols")
    if not stale:
        return cache
    dates = pd.DatetimeIndex(cache.all_dates)
    timezone = str(opts.get("timezone") or (
        "UTC" if str(opts.get("market", "equity")).lower() == "crypto" else "America/New_York"))
    columns = {str(symbol): j for j, symbol in enumerate(cache.symbols)}
    close = np.array(cache.C)
    for bar, listed in dict(stale).items():
        stamp = pd.Timestamp(bar)
        if dates.tz is None and stamp.tzinfo is not None:
            stamp = stamp.tz_convert(timezone).tz_localize(None)
        row = dates.get_indexer([stamp])[0]
        for symbol in [listed] if isinstance(listed, str) else listed:
            j = columns.get(str(symbol))
            if row >= 0 and j is not None and np.isnan(close[row, j]):
                close[row, j] = STALE_CLOSE
    return replace(cache, C=close)


# Library-data mode (``use_library_data_block``): Library items the run also reads under a second name. The live
# Learn owner check (``photontest_live.learn_live.learn_aliases_read_by_owner``) follows the same table.
LIBRARY_DATA_ALIASES = {
    "quantity_multiplier": "quantity_multiplier_rt",
    "max_positions_multiplier": "max_positions_multiplier_rt",
    "basemaxexposure": "basemaxexposure_rt",
    "maxlongnetexposure": "maxlongnetexposure_rt",
    "maxshortnetexposure": "maxshortnetexposure_rt",
    "CanTrade": "CanTrade_like",
}


def _run_backtest_scheduled(
    strategies: Any,
    df_or_cache: Any,
    initial_capital: float,
    options: dict[str, Any] | None,
    *,
    learn_only: bool | str = False,
) -> dict[str, Any] | list[dict[str, Any]]:
    # Indicator and formula preparation share one setup scheduler (setup_scheduler.py).
    with use_scheduler(setup_scheduler(options if isinstance(options, Mapping) else None)):
        return _run_backtest(strategies, df_or_cache, initial_capital, options, learn_only=learn_only)


def _run_backtest(
    strategies: Any,
    df_or_cache: Any,
    initial_capital: float,
    options: dict[str, Any] | None,
    *,
    learn_only: bool | str = False,
) -> dict[str, Any] | list[dict[str, Any]]:
    """One Python-engine run. ``learn_only=True`` stops at the Learn step and returns its forecasts,
    ``{"outputs", "dates", "symbols", "report", "notes"}`` (the Rust glue's entry), with no timing file.
    Live Learn (``photontest_live.learn_live``): ``learn_only="features"`` stops before any fit and returns
    ``{"features": {feature key: (D, N)}, "dates", "symbols"}`` (``"signal"``: the same for ``research.signal_report``,
    whose formula may read ``Extern``); ``learn_only="publish"`` also returns ``"fits"``,
    the last two refits of each Learn (``prepass.run_learn(fits_out=...)``)."""
    df_or_cache_given = df_or_cache   # a trade target's first pass runs on the data as given (prepass.primary_trades)
    raw_timing_path = (
        options.get("phase_timing_path") if isinstance(options, Mapping) and not learn_only else None
    )
    timing = PhaseTimingRecorder(
        raw_timing_path,
        engine="photon",
        flush_policy=(
            options.get("phase_timing_flush_policy", "incremental")
            if isinstance(options, Mapping)
            else "incremental"
        ),
    )
    with timing.phase("validate_options"):
        # Provenance must be read from what the CALLER passed, before resolution merges
        # frame-derived attributes into the options and validation fills defaults. Reading it
        # from `opts` afterwards labelled an injected "1d" — or a value copied off the frame —
        # as explicit_configuration, the exact overstatement R14 exists to prevent
        # (audit F-03: the direct engine path was the one builder still doing this).
        raw_declared = (
            declared_semantic_fields(options) if isinstance(options, Mapping) else ()
        )
        _raw_timeframe_absent = not (
            isinstance(options, Mapping)
            and (
                options.get("timeframe") is not None
                or options.get("flexdata_timeframe") is not None
            )
        )
        resolved_options = resolve_timeframe_options(options, df_or_cache)
        rate_symbol = resolved_options.get("_risk_free_rate_symbol")
        if rate_symbol:
            from photontest.engine.driver_accounting import bind_risk_free_rate_symbol
            if not isinstance(df_or_cache, pd.DataFrame):
                raise ValueError("RiskFreeRateSym requires a DataFrame source; use risk_free_rate_series with a cache")
            df_or_cache, rates = bind_risk_free_rate_symbol(df_or_cache, rate_symbol, options=resolved_options)
            resolved_options["risk_free_rate_series"] = rates
        # "Loader fact" must mean the FRAME answered, not that validation filled a default: a
        # plain frame with no timeframe metadata gets "1d" from validate_photon_options, and
        # labelling that a loader fact overstates it exactly the way explicit_configuration
        # did (final review, finding 8). Frame-derived == resolution produced a value the
        # caller never supplied.
        timeframe_is_frame_derived = _raw_timeframe_absent and bool(
            isinstance(resolved_options, Mapping)
            and resolved_options.get("timeframe") is not None
        )
        opts = validate_photon_options(resolved_options)
        timeframe_config = make_timeframe_config(
            timeframe=str(opts.get("timeframe", "1d")),
            market=str(opts.get("market", "equity")),
            bars_per_session=opts.get("bars_per_session"),
            trading_days_per_year=int(opts.get("trading_days_per_year", 252)),
            strict=bool(opts.get("strict_exceptions", False)),
        )
    with timing.phase("prepare_inputs"):
        warning_collector = _BuildWarningCollector(
            strict_exceptions=bool(opts.get("strict_exceptions", False))
        )
        alloc_base_mode = str(opts.get("alloc_base_mode") or "portfolio_equity").strip().lower()
        if opts.get("alloc_uses_prev_close_equity") and alloc_base_mode != "cash":
            warning_collector.emit({
                "stage": "options",
                "handler": "alloc_uses_prev_close_equity",
                "exception_type": "OptionWarning",
                "fallback_action": "option_has_no_effect",
                "message": (f"alloc_uses_prev_close_equity only changes alloc_base_mode='cash'; with "
                            f"alloc_base_mode={alloc_base_mode!r} sizing already uses the previous close's "
                            "equity, so the option does nothing"),
            })
        strat_list, is_multi = coerce_strategies(strategies)
        if not strat_list:
            raise ValueError("run_backtest requires at least one strategy")
        for note in exec_ignored_notes(strat_list):
            warning_collector.emit(note)
        source_strategies = tuple(strat_list)
        # Vars first, so every later stage sees the text that runs and a var value
        # may reference a parameter.
        strat_list = apply_strategy_vars(strat_list)
        from photontest.engine.strategy_numbers import resolve_strategy_numbers
        strat_list = resolve_strategy_numbers(strat_list, opts)
        from photontest.engine.source_clock import drop_whole_day_sessions
        strat_list = drop_whole_day_sessions(strat_list, opts, df_or_cache)
        strat_list = _inline_strategy_parameter_scalars(
            strat_list,
            opts.get("parameters") if isinstance(opts.get("parameters"), Mapping) else None,
        )
        from photontest.engine.stratdata import prepare_stratdata
        strat_list = prepare_stratdata(strat_list, opts)
        from photontest.engine.source_clock import (
            normalize_existing_clock_path, resolve_scheduled_clocks, resolve_source_clock_metadata,
            resolve_source_timezone,
        )
        # Capture source declarations before SharedDataCache drops frame attrs.
        real_strats = [s for s in strat_list if not getattr(s, "is_tracker", False)]
        strat_list = normalize_existing_clock_path(strat_list, df_or_cache, options=opts)
        clock_context = resolve_scheduled_clocks(
            df_or_cache, options=opts, strategies=strat_list
        )
        # E.4: when only trackers put the run on the scheduled clock path, the real
        # strategies keep the single-clock path they take alone (no clock plans).
        unscheduled_strategies = None
        if (
            clock_context is not None
            and real_strats
            and len(real_strats) < len(strat_list)
            and clock_context.metadata.source_timeframe
            == clock_context.metadata.test_timeframe
        ):
            reals_alone = normalize_existing_clock_path(real_strats, df_or_cache, options=opts)
            if resolve_source_clock_metadata(
                df_or_cache, options=opts, strategies=reals_alone
            ) is None:
                lowered = iter(reals_alone)
                strat_list = [
                    strategy if getattr(strategy, "is_tracker", False) else next(lowered)
                    for strategy in strat_list
                ]
                unscheduled_strategies = tuple(
                    not getattr(strategy, "is_tracker", False) for strategy in strat_list
                )
        source_attrs = getattr(df_or_cache, "attrs", None)
        raw_source_symbols = (
            source_attrs.get("source_symbols")
            if isinstance(source_attrs, Mapping)
            else None
        )
        primary_source_membership = (
            tuple(str(value) for value in raw_source_symbols)
            if isinstance(raw_source_symbols, (list, tuple, set))
            else ()
        )
        cache = coerce_to_cache(df_or_cache, opts, warning_sink=warning_collector.emit,
                                strategies=strat_list)
        if any(getattr(strategy, "roll_cost", None) is not None
               and str(strategy.roll_cost).strip() for strategy in strat_list):
            from photontest.futures_identity import validate_authored_roll_events
            validate_authored_roll_events(_base_matrices_from_cache(cache),
                                         dates=cache.all_dates, symbols=cache.symbols)
        list_bindings = opts.get("realtest_data_bindings") or {}
        if list_bindings.get("lists"):
            from photontest.tf_resolve import bind_realtest_list_constants
            list_matrices = bind_realtest_list_constants(
                list_bindings, list(cache.symbols), cache.C.shape[0],
                dtype=np.dtype("float64"), ordered_include_lists=(
                    source_attrs.get("ordered_include_lists") if isinstance(source_attrs, Mapping) else None))
            cache = _merge_extra_matrices_into_cache(cache, list_matrices)
        opts = _resolve_flexdata_timeframe_sources(
            strat_list, cache, opts, clock_context
        )
        supplied_tf_metadata = build_timeframe_source_metadata(opts)
        (
            cache,
            coarse_execution_bindings,
            default_execution_symbol_mask,
            clock_context,
        ) = _prepare_coarse_execution_bindings(
            strat_list,
            cache,
            opts,
            clock_context,
            primary_source_membership=primary_source_membership,
        )
        loaded_feature_providers = load_feature_providers(
            normalize_feature_provider_specs(opts),
            engine_mode="backtest",
        )
        cache = _mark_stale_closes(cache, opts)
        base_mats = _base_matrices_from_cache(cache)
        if not base_mats:
            raise ValueError("Failed to extract base OHLCV matrices from cache")
        bar_dates = _cache_dates(cache)
        symbols = _cache_symbols(cache)
        bindings = opts.get("realtest_data_bindings") or {}
        instrument_fields = [item for item in bindings.get("metadata", [])
                             if item.get("kind") == "instrument"]
        if bindings.get("economics") or instrument_fields:
            from photontest.realtest_execution import normalize_csv_symbol
            from photontest.engine.types import ClockRows

            metadata = {normalize_csv_symbol(symbol): facts for symbol, facts in
                        dict(opts.get("instrument_metadata_by_symbol") or {}).items()}
            facts = [metadata.get(normalize_csv_symbol(symbol), {}) for symbol in symbols]
            if bindings.get("economics"):
                multipliers = {float(item.get("point_value", 1)) for item in facts}
                multiplier = next(iter(multipliers)) if len(multipliers) == 1 else None
                explicit = next((options[key] for key in ("point_value", "PointValue")
                                 if options is not None and key in options), None)
                if explicit is not None and any(float(explicit) != value for value in multipliers):
                    raise ValueError("Explicit point_value conflicts with imported SymInfoFile PointValue")
                if multiplier is not None:
                    opts["point_value"] = multiplier
                else:
                    opts.pop("point_value", None)
                    opts.pop("PointValue", None)
                opts["instrument_metadata_by_symbol"] = {
                    str(symbol): metadata[normalize_csv_symbol(symbol)] for symbol in symbols
                    if normalize_csv_symbol(symbol) in metadata}
            if instrument_fields:
                rows = np.zeros(len(bar_dates), dtype=np.int64)
                defaults = {"point_value": 1.0, "tick_size": 0.0, "margin": 0.0}
                static_fields = {item["column"]: ClockRows(
                    values=np.array([[float(fact.get(item["field"], defaults[item["field"]]))
                                      for fact in facts]], dtype=np.float64), bar_to_row=rows)
                    for item in instrument_fields}
                if set(static_fields) & set(base_mats):
                    raise ValueError("Imported SymInfo economics collide with supplied input columns")
                base_mats.update(static_fields)
                cache = _merge_extra_matrices_into_cache(cache, static_fields)
        learn_items: list[dict[str, Any]] = []
        learn_features: dict[str, str] = {}
        from photontest.learn.spec import learn_aliases, learn_specs

        if learn_aliases(opts):  # the Rust glue's test, so a malformed value is the same error on both cores
            from photontest.learn.prepass import check_run, feature_library

            learn_items = learn_specs(opts)
            learn_features = feature_library(learn_items)
            check_run(learn_items, opts, data_columns=list(base_mats),
                      coarse_bindings=coarse_execution_bindings is not None, extern=learn_only == "signal")
        date_tokens = ("__rts_startdate", "__rts_enddate")
        date_sources = [
            *(str(getattr(strategy, field, "") or "") for strategy in strat_list
              for field in STRATEGY_EXPRESSION_FIELDS),
            *(text for strategy in strat_list for _, text in target_event_formulas(strategy)),
            *(str(value) for value in dict(opts.get("library") or {}).values()),
            *learn_features.values(),
            *(str(value.get("expression", "")) for value in dict(opts.get("data_definitions") or {}).values()
              if isinstance(value, Mapping)),
        ]
        used_dates = {name for name in date_tokens if any(name in text for text in date_sources)}
        if used_dates:
            from photontest.bar_context import build_period_selected_mask

            parameters = dict(opts.get("parameters") or {})
            admitted_dates = pd.DatetimeIndex(bar_dates)[build_period_selected_mask(
                bar_dates, **_analysis_window_kwargs(opts),
            )]
            if not len(admitted_dates):
                raise ValueError("RealTest date context has no admitted test dates")
            for name, date in zip(date_tokens, (admitted_dates[0], admitted_dates[-1])):
                if name in used_dates and name not in parameters:
                    parameters[name] = int(date.strftime("%Y%m%d"))
            opts["parameters"] = parameters
            strat_list = _inline_strategy_parameter_scalars(strat_list, parameters)
        coarse_symbol_set = {
            symbols[int(index)]
            for index in (
                np.asarray(coarse_execution_bindings.symbol_indices, dtype=np.int32)
                if coarse_execution_bindings is not None
                else ()
            )
        }
        primary_execution_timeframe = (
            clock_context.metadata.source_timeframe
            if clock_context is not None
            else str(opts.get("timeframe", "1d"))
        )
        execution_source_metadata = {
            "declared_primary_source_membership": list(primary_source_membership),
            "symbols": {
                symbol: (
                    {
                        "timeframe": "1d",
                        "source": "tf_data.1d",
                        "open_close_timing": "known_session_boundary",
                        "range_timing": "modeled_first_eligible_fine_event",
                    }
                    if symbol in coarse_symbol_set
                    else {
                        "timeframe": primary_execution_timeframe,
                        "source": "primary",
                        "timing": "observed_interval",
                    }
                )
                for symbol in symbols or ()
            },
        }
    rolling_pair_extern = any(
        "extern" in text.lower()
        and any(name in text.lower() for name in ("correl(", "beta(", "spearman("))
        for text in [
            *(
                str(getattr(strategy, field, "") or "")
                for strategy in strat_list
                for field in STRATEGY_EXPRESSION_FIELDS
            ),
            *(text for strategy in strat_list for _, text in target_event_formulas(strategy)),
            *(
                str(value)
                for value in dict(opts.get("library") or {}).values()
                if isinstance(value, str)
            ),
        ]
    )
    prepared_pair_matrices: dict[str, np.ndarray] = {}
    analysis_strategies = strat_list
    same_bar_authored_strategies = strat_list  # before pair and rolling helpers become generated names
    analysis_options = opts
    prepared_pair_library = dict(opts.get("library") or {})
    if rolling_pair_extern:
        (
            prepared_pair_strategies,
            prepared_pair_library_view,
            prepared_pair_matrix_view,
        ) = prepare_static_externs(
            strat_list,
            prepared_pair_library,
            cache,
            timing_identity=str(opts.get("timeframe", "1d")),
            use_available_bars=bool(opts.get("rt_library_use_available_bars",
                                            opts.get("use_available_bars", False))),
            roc_use_available_bars=opts["_roc_use_available_bars"],
        )
        analysis_strategies = list(prepared_pair_strategies)
        prepared_pair_library = dict(prepared_pair_library_view)
        prepared_pair_matrices = dict(prepared_pair_matrix_view)
        if prepared_pair_matrices:
            base_mats = {**base_mats, **prepared_pair_matrices}
            cache = cache.with_extra(prepared_pair_matrices)
        analysis_options = dict(opts)
        analysis_options["library"] = prepared_pair_library
    with timing.phase("analyze_portfolio"):
        analysis = analyze_portfolio(
            strategies=analysis_strategies, options=analysis_options
        )
    use_lib_data = resolve_library_data_block(opts)
    lib_in = dict(prepared_pair_library)
    lib_in.update(allocator_trace_expression_library(opts.get("allocator_trace_expressions")))
    lib_in.update(analysis.synthetic_library)
    lib_in.update(learn_features)
    with timing.phase("prepare_expressions"):
        prepared_program = prepare_expressions(
            analysis.strategies_rewritten,
            lib_in,
            cache,
            options=opts,
            clock_context=clock_context,
            unscheduled_strategies=unscheduled_strategies,
            rolling_helpers=analysis,
            bar_label=(getattr(df_or_cache, "attrs", None) or {}).get("bar_label"),
            source_timezone=resolve_source_timezone(df_or_cache, opts)[0],
        )
    if clock_context is not None:
        for strategy_index, (strategy, representative_plan) in enumerate(zip(
            analysis.strategies_rewritten, prepared_program.strategy_clock_plan or ()
        )):
            if representative_plan is None:
                continue
            plans = (clock_context.strategy_symbol_plans[strategy_index]
                     if strategy_index < len(clock_context.strategy_symbol_plans) else None)
            if plans is None:
                plans = (representative_plan,)
            incomplete_dates: set[str] = set()
            trailing_dates: set[str] = set()
            for plan in plans:
                if not plan.is_daily or plan.period_complete is None:
                    continue
                # D7: the period holding the data's last bar (and any after it) cannot be proven complete
                # because the data ends there; that is an info line, not a gap inside the data.
                periods = np.asarray(plan.higher_timeframe_row_index)
                last_data_period = int(periods.max()) if periods.size else -1
                for period, (date, complete) in enumerate(zip(plan.scheduled_period_ends, plan.period_complete)):
                    if not complete:
                        (trailing_dates if period >= last_data_period else incomplete_dates).add(
                            str(pd.Timestamp(date).date()))
            trailing_dates -= incomplete_dates
            if trailing_dates:
                warning_collector.emit({
                    "stage": "info",
                    "handler": "data_ends_before_session_close",
                    "strategy": strategy.name,
                    "exception_type": "Info",
                    "fallback_action": "skip_incomplete_period_decisions",
                    "message": ("data ends before the last session close on " + ", ".join(sorted(trailing_dates))
                                + "; no Daily decision there"),
                })
            if incomplete_dates:
                warning_collector.emit({
                    "stage": "clock",
                    "handler": "scheduled_period_incomplete",
                    "strategy": strategy.name,
                    "exception_type": "ClockWarning",
                    "fallback_action": "skip_incomplete_period_decisions",
                    "message": (f"{len(incomplete_dates)} incomplete Daily period(s); decisions skipped on "
                                + ", ".join(sorted(incomplete_dates))),
                })
    if clock_context is not None:
        from photontest.engine.source_clock import next_session_completion_clocks
        late_clocks = next_session_completion_clocks(clock_context, opts)
        if late_clocks:
            warning_collector.emit({
                "stage": "info",
                "handler": "session_completion_next_session",
                "exception_type": "Info",
                "fallback_action": "decide_on_next_session_first_bar",
                "message": (
                    f"{'/'.join(late_clocks)} clock on intraday bars: a session that does not reach the session "
                    "boundary or hold bars_per_session (no declared session end, or a missing tail) publishes its "
                    "period's completion on the next session's first bar, one bar later than RealTest; declare "
                    "bars_per_session, session_boundary_time or a calendar to decide at the session's last bar"
                ),
            })
    from photontest.engine.session import preparation_cache
    if preparation_cache() is not None:
        # Recursive preparation closures can retain completed temporary matrices;
        # release them before compilation allocates the next working set.
        from photontest.engine.session import release_live_temporaries
        release_live_temporaries()
    rewritten_strats = list(prepared_program.strategies)
    rewritten_lib = dict(prepared_program.library)
    injected = {
        **prepared_pair_matrices,
        **dict(prepared_program.generated_matrices),
    }
    if injected:
        base_mats = dict(base_mats)
        base_mats.update(injected)
        # Runtime-evaluated fields (notably exit rules) read from the shared
        # cache rather than the compile-time matrix mapping. Keep both views in
        # sync so rewritten __tf_* variables have identical entry/exit meaning.
        cache = cache.with_extra(injected)

    rewritten_lib_effective = rewritten_lib
    # The Learn outputs and the Library items that read one: a window call over one keeps its call form on this core
    # (compiler.keep_learn_calls). Empty without Learn.
    learn_names = learn_reading_names([spec["alias"] for spec in learn_items], rewritten_lib_effective)

    lib_requests, lib_parsed_asts, lib_classifications = preprocess_library(
        rewritten_lib_effective,
        parameters=(
            opts.get("parameters") if isinstance(opts.get("parameters"), dict) else None
        ),
    )
    runtime_lib_keys = _runtime_library_keys(rewritten_lib_effective, lib_parsed_asts)
    runtime_lib_key_lows = {key.lower() for key in runtime_lib_keys}
    runtime_lib_asts = {
        key: ast
        for key, ast in lib_parsed_asts.items()
        if key.lower() in runtime_lib_key_lows
    }
    static_lib_effective = {
        key: value
        for key, value in rewritten_lib_effective.items()
        if str(key).lower() not in runtime_lib_key_lows
    }
    static_lib_parsed_asts = {
        key: ast
        for key, ast in lib_parsed_asts.items()
        if key.lower() not in runtime_lib_key_lows
    }
    static_lib_classifications = {
        key: classification
        for key, classification in lib_classifications.items()
        if key.lower() not in runtime_lib_key_lows
    }
    rewritten_strats = _inline_runtime_library_aliases_in_strategies(
        rewritten_strats, runtime_lib_asts
    )
    _inline_runtime_library_aliases_in_group_formulas(opts, runtime_lib_asts)
    warmup_requests = None
    if learn_features:
        # A Learn feature's lookback never moves the test start (as a script column's warm-up). The merge below
        # updates its left side's sets in place, so this one starts from a copy.
        warmup_requests = merge_indicator_requests(copy.deepcopy(analysis.indicator_requests), preprocess_library(
            {key: value for key, value in rewritten_lib_effective.items() if key not in learn_features},
            parameters=opts.get("parameters") if isinstance(opts.get("parameters"), dict) else None,
        )[0])
    merged_requests = merge_indicator_requests(
        analysis.indicator_requests, lib_requests
    )
    if warmup_requests is None:
        warmup_requests = merged_requests
    indicator_requests = merged_requests
    special_requests = any(
        getattr(analysis, name)
        for name in (
            "percentrankn_requests", "rankn_requests", "beta_requests",
            "correl_requests", "spearman_requests", "stderr_requests",
        )
    )
    if (
        prepared_program.strategy_clock_plan is not None
        and not special_requests
        and not any(getattr(s, "_selector_contract", None) for s in rewritten_strats)
    ):
        # Clock preparation has already evaluated and replaced its indicator
        # expressions. Materialize only indicators still read on the execution
        # grid; retain the original requests for the existing warmup contract.
        remaining_fields = [
            value
            for strategy in rewritten_strats
            for field in dict.fromkeys(
                (*STRATEGY_EXPRESSION_FIELDS, *get_preparable_expression_fields())
            )
            if isinstance(value := getattr(strategy, field, None), str)
        ] + [text for strategy in rewritten_strats for _, text in target_event_formulas(strategy)]
        indicator_requests = merge_indicator_requests(
            collect_indicator_requests(rewritten_strats, library_exprs=remaining_fields),
            lib_requests,
        )
    ta_request_names = (
        merged_requests.get("ta_names", set())
        if isinstance(merged_requests, dict)
        else set()
    )
    if ta_request_names and len(symbols) >= TA_LARGE_UNIVERSE_WARNING_THRESHOLD:
        warning_collector.emit(
            {
                "stage": "performance",
                "handler": "ta_large_universe",
                "exception_type": "PerformanceWarning",
                "fallback_action": "native_promotion_recommended",
                "message": (
                    f"ta.* detected across {len(symbols)} symbols. Very large universes may exceed the "
                    "public performance envelope; narrow the universe or promote hot-path indicators to native-backed equivalents."
                ),
            }
        )

    with timing.phase("compute_indicators"):
        if any(bool(value) for value in indicator_requests.values()):
            ind_mats = build_in_column_blocks(
                cache,
                partial(
                    compute_indicators,
                    requests=indicator_requests,
                    use_available_bars=analysis.use_available_bars,
                    roc_use_available_bars=opts["_roc_use_available_bars"],
                    adx_use_available_bars=analysis.adx_use_available_bars,
                    adx_realtest_seed=analysis.adx_realtest_seed,
                ),
                matrices=indicator_footprint(indicator_requests, itemsize=4),
            )
        else:
            universe = getattr(cache, "is_in_universe", None)
            if not isinstance(universe, np.ndarray):
                universe = (getattr(cache, "extra_matrices", None) or {}).get(
                    "is_in_universe"
                )
            ind_mats = (
                {"is_in_universe": universe}
                if isinstance(universe, np.ndarray)
                else {}
            )
        # A window function with a min(BarNum, n) count (Highest(H, min(BarNum, 30)), or its
        # normalized name highest_H_30_avail) reads the *_avail matrix: the indicator over each
        # symbol's available bars, native's min(BarNum, n) window. Build exactly the referenced
        # names, on every run path.
        ind_mats_available_aliases = available_bar_matrices(
            cache, rewritten_strats, lib_parsed_asts,
            adx_use_available_bars=analysis.adx_use_available_bars,
            adx_realtest_seed=analysis.adx_realtest_seed,
        )
    mats0 = dict(base_mats)
    # D10: a data column named like an indicator (ATR_5, RSI_5, EMA_200) is the user's data; the
    # computed indicator of that name must not replace it. An info line names the shadowed indicator.
    shadowed = {
        name.lower(): name for name in base_mats
        if name not in {"O", "H", "L", "C", "V"} and indicator_name_to_request(name.lower()) is not None
        and any(key.lower() == name.lower() for key in ind_mats)
    }
    # A computed matrix never replaces a data column of the same name (L2, 2026-11-16).
    data_columns = {name.lower() for name in base_mats if name not in {"O", "H", "L", "C", "V"}}
    mats0.update({key: value for key, value in ind_mats.items()
                  if key.lower() not in shadowed and key.lower() not in data_columns})
    mats0.update(ind_mats_available_aliases)
    if shadowed:
        referenced = {
            node.name.lower()
            for tree in _field_asts(rewritten_strats, lib_parsed_asts, tuple(shadowed))
            for node in walk(tree) if isinstance(node, Variable)
        }
        for low, column in sorted(shadowed.items()):
            if low in referenced:
                warning_collector.emit({
                    "stage": "info",
                    "handler": "data_column_shadows_indicator",
                    "expression": column,
                    "exception_type": "Info",
                    "fallback_action": "read_data_column",
                    "message": (f"{column} is read from the data column of that name, not the computed "
                                f"indicator {low}; rename the column to use the indicator"),
                })
    try:
        d0, n0 = int(mats0["C"].shape[0]), int(mats0["C"].shape[1])
    except Exception:
        d0, n0 = 0, 0
    if d0 > 0 and n0 > 0:
        c0 = mats0.get("C")
        if isinstance(c0, np.ndarray) and c0.ndim == 2:
            valid = np.isfinite(c0)
            bar_num = np.cumsum(valid.astype(np.int32), axis=0).astype(np.float64)
            bar_num[~valid] = 0.0
            reserved = sorted(name for name in base_mats if str(name).lower() in {"barnum", "bar_num"})
            if reserved:
                # The engine's bar counter would silently replace it (L2, 2026-11-16).
                raise ValueError(f"data column {reserved[0]!r} collides with the engine's bar counter; rename it")
            mats0["BarNum"] = bar_num
            mats0["bar_num"] = bar_num
    _bar_ctx = None
    if d0 > 0 and n0 > 0 and bar_dates is not None:
        from photontest.bar_context import (
            build_session_ohl_matrices,
            build_session_vwap_matrix,
            calendar_matrices,
            refuse_unplaceable_calendar_reads,
            run_calendar,
        )

        _read = {node.name for tree in _field_asts(rewritten_strats, lib_parsed_asts, CALENDAR_WORDS)
                 for node in walk(tree) if isinstance(node, Variable)}
        _bar_ctx = run_calendar(bar_dates, opts, _read, df_or_cache)
        refuse_unplaceable_calendar_reads(_bar_ctx, _read)
        for _cal_name, _v in calendar_matrices(_bar_ctx, (d0, n0)).items():
            mats0.setdefault(_cal_name, _v)
        _session_ohl_names = ("sessionopen", "sessionhigh", "sessionlow")
        # a rolling helper's operands (Correl(C, SessionVWAP, 20)) left the rewritten fields: its request names them
        _helper_texts = [str(request).lower() for kind in ("percentrankn_requests", "rankn_requests", "beta_requests",
                                                           "correl_requests", "spearman_requests", "stderr_requests")
                         for request in getattr(analysis, kind, None) or ()]
        _uses_session_ohl = any(
            any(
                name in str(getattr(strategy, field_name, "") or "").lower()
                for name in _session_ohl_names
            )
            for strategy in rewritten_strats
            for field_name in STRATEGY_EXPRESSION_FIELDS
        ) or any(
            any(name in text.lower() for name in _session_ohl_names)
            for strategy in rewritten_strats for _, text in target_event_formulas(strategy)
        ) or any(
            any(name in str(expr).lower() for name in _session_ohl_names)
            for expr in rewritten_lib_effective.values()
        ) or any(  # a helper reading a supplied data column of that name keeps reading it (L2)
            name in text for text in _helper_texts for name in _session_ohl_names if name not in data_columns
        )
        if _uses_session_ohl:
            _session_open, _session_high, _session_low = build_session_ohl_matrices(
                np.asarray(mats0["O"]),
                np.asarray(mats0["H"]),
                np.asarray(mats0["L"]),
                np.asarray(_bar_ctx["SessionId"]),
                dtype=np.asarray(mats0["O"]).dtype,
            )
            mats0["SessionOpen"] = _session_open
            mats0["SessionHigh"] = _session_high
            mats0["SessionLow"] = _session_low
        _uses_session_vwap = any(
            "sessionvwap" in str(getattr(strategy, field_name, "") or "").lower()
            for strategy in rewritten_strats
            for field_name in STRATEGY_EXPRESSION_FIELDS
        ) or any("sessionvwap" in str(expr).lower() for expr in (*rewritten_lib_effective.values(), *_helper_texts))
        if _uses_session_vwap and "sessionvwap" not in data_columns:  # a data column of that name stays (L2)
            mats0["SessionVWAP"] = build_session_vwap_matrix(
                np.asarray(mats0["H"]),
                np.asarray(mats0["L"]),
                np.asarray(mats0["C"]),
                np.asarray(mats0["V"]),
                np.asarray(_bar_ctx["SessionId"]),
                dtype=np.asarray(mats0["O"]).dtype,
            )
    if d0 > 0 and n0 > 0:
        lib0 = rewritten_lib_effective
        if isinstance(lib0, dict):
            for k, v in lib0.items():
                if isinstance(v, str):
                    continue
                if isinstance(v, (bool, int, float, np.number)):
                    if isinstance(v, bool):
                        mats0.setdefault(k, np.full((d0, n0), bool(v), dtype=bool))
                    elif k not in mats0:
                        mats0[k] = np.broadcast_to(
                            np.asarray(float(v), dtype=np.float64), (d0, n0)
                        )
        rm = opts.get("risk_multipliers") or {}
        if isinstance(rm, dict):
            for k, v in rm.items():
                if isinstance(v, (bool, int, float, np.number)):
                    if isinstance(v, bool):
                        mats0.setdefault(k, np.full((d0, n0), bool(v), dtype=bool))
                    else:
                        mats0.setdefault(
                            k, np.full((d0, n0), float(v), dtype=np.float64)
                        )

        if "is_in_universe" not in mats0:
            c0 = mats0.get("C")
            if isinstance(c0, np.ndarray) and c0.ndim == 2:
                mats0["is_in_universe"] = np.asarray(np.isfinite(c0), dtype=bool)

        # RealTest ``Symbol = $AAA`` (normalized ``symbol == AAA``): the symbol index and
        # the referenced symbol constants, as the clocked path binds them (tf_resolve).
        from photontest.tf_resolve import _bind_symbol_aliases

        _bind_symbol_aliases(
            mats0,
            list(symbols or []),
            _symbol_name_asts(rewritten_strats, lib_parsed_asts, symbols or []),
            dtype=np.dtype(np.float64),
        )

    if loaded_feature_providers:
        provider_mats, _ = compute_feature_providers(
            loaded_feature_providers,
            cache,
            mats0,
            engine_mode="backtest",
            options=opts,
        )
        if provider_mats:
            mats0.update(provider_mats)
            cache = _merge_extra_matrices_into_cache(cache, provider_mats)
            orders_mode.record_feature_values(bar_dates, symbols, provider_mats)
        for note in _causal_check_off_notes([item.spec for item in loaded_feature_providers],
                                            live=bool(opts.get("_live_step"))):
            warning_collector.emit(note)
        for note in full_history_notes([item.spec for item in loaded_feature_providers]):
            warning_collector.emit(note)
    premarket_feature_mats = inject_premarket_feature_matrices(
        rewritten_strats,
        rewritten_lib_effective,
        mats0,
        all_dates=bar_dates,
        timeframe=str(opts.get("timeframe", "1d")),
        market=str(opts.get("market", "equity") or "equity"),
        bars_per_session=opts.get("bars_per_session"),
    )
    if premarket_feature_mats:
        mats0.update(premarket_feature_mats)
        cache = _merge_extra_matrices_into_cache(cache, premarket_feature_mats)
    opening_feature_mats = inject_opening_session_feature_matrices(
        rewritten_strats,
        rewritten_lib_effective,
        mats0,
        all_dates=bar_dates,
        timeframe=str(opts.get("timeframe", "1d")),
        market=str(opts.get("market", "equity") or "equity"),
        bars_per_session=opts.get("bars_per_session"),
        session_boundary_time=opts.get("session_boundary_time"),
    )
    if opening_feature_mats:
        mats0.update(opening_feature_mats)
        cache = _merge_extra_matrices_into_cache(cache, opening_feature_mats)

    # Bind the manifest after every externally supplied feature provider and
    # session enrichment has been materialized. Base-only identity allowed two
    # runs with different provider values to share a manifest hash.
    engine_data_identity = build_matrix_data_identity(
        matrices=mats0,
        dates=bar_dates,
        symbols=symbols,
        provider=str(opts.get("input_provider", "in_memory")),
        provider_version=(
            str(opts["input_provider_version"])
            if opts.get("input_provider_version") is not None
            else None
        ),
        query={
            "analysis_start": opts.get("analysis_start"),
            "analysis_end": opts.get("analysis_end"),
            "timeframe": timeframe_config.timeframe,
            "market": opts.get("market", "equity"),
            "session": opts.get("session", "rth"),
        },
        symbol_mapping=opts.get("symbol_mapping"),
    )
    engine_input_manifest = build_run_input_manifest(
        manifest_id=str(opts.get("run_id", "direct-engine-run")),
        engine="photon",
        requested_start_date=str(opts.get("analysis_start") or bar_dates[0]),
        requested_end_date=str(opts.get("analysis_end") or bar_dates[-1]),
        loaded_data_identity=engine_data_identity,
        metadata={
            **(
                {"tf_data_sources": supplied_tf_metadata}
                if supplied_tf_metadata
                else {}
            ),
            "execution_sources": execution_source_metadata,
            **(
                {"input_columns_not_loaded": list(cache.build_metadata["input_columns_not_loaded"])}
                if "input_columns_not_loaded" in (getattr(cache, "build_metadata", None) or {})
                else {}
            ),
        },
        data_contract=derive_run_data_contract(
            options=opts,
            instrument_metadata_by_symbol=opts.get("instrument_metadata_by_symbol"),
            instrument_metadata_identity=opts.get("instrument_metadata_identity"),
        ),
        timezone=opts.get("timezone"),
        calendar=opts.get("calendar"),
        session=str(opts.get("session", "rth")),
        timeframe=timeframe_config.timeframe,
        bar_offset_minutes=opts.get("bar_offset_minutes"),
        capital_factor=opts.get("capital_factor"),
        fixed_sizing_capital=opts.get("fixed_sizing_capital"),
        # R14: without these every value here reads as `unavailable`, including ones the
        # caller stated outright. `timeframe` is resolved from the frame unless the caller
        # named it, so it is a loader fact exactly when it is not configuration. The declared
        # set comes from the raw caller options captured before resolution.
        declared_semantic_fields=raw_declared,
        loader_fact_fields=(
            ("timeframe",)
            if ("timeframe" not in raw_declared and timeframe_is_frame_derived)
            else ()
        ),
        bar_label=str(opts.get("bar_label", "close")),
        adjustment_policy=str(opts.get("adjustment_policy", "unspecified")),
        missing_data_policy=str(opts.get("missing_data_policy", "explicit_nan_grid")),
        snapshot_policy=str(opts.get("snapshot_policy", "finalized_close")),
        rank_tie_policy=str(opts.get("rank_tie_policy", "stable_symbol_ascending")),
        date_slice_policy=str(opts.get("date_slice_policy", "inclusive_start_inclusive_end")),
        lookback_warmup_policy=str(opts.get("lookback_warmup_policy", "full_required_history_or_refuse")),
        continuous_futures_policy=str(opts.get("continuous_futures_policy", "not_applicable")),
    )
    selector_snapshots: dict[str, Any] = {}
    if any(
        getattr(strategy, "_selector_contract", None) is not None
        for strategy in rewritten_strats
    ):
        if bar_dates is None or symbols is None:
            raise ValueError("selector snapshots require cache dates and symbols")
        selector_snapshots = build_selector_snapshots(
            rewritten_strats,
            all_dates=bar_dates,
            symbols=symbols,
            matrices=mats0,
            timeframe=str(opts.get("timeframe", "1d")),
            market=str(opts.get("market", "equity") or "equity"),
            bars_per_session=opts.get("bars_per_session"),
            session_boundary_time=opts.get("session_boundary_time"),
            feature_provider_identity=feature_provider_contract_entries(
                loaded_feature_providers
            ),
        )
        validate_selector_library_usage(rewritten_lib_effective)
    lib_exprs = {k: v for k, v in static_lib_effective.items() if isinstance(v, str)}
    # When library data-block parity is active, force "realtest" rank mode
    # to match V2 and live adapter behaviour (unique integer ranks).
    _rank_mode = str(opts.get("rt_rank_mode", "default"))
    if use_lib_data and _rank_mode == "default":
        _rank_mode = "realtest"
    _library_use_available_bars = bool(
        opts.get("rt_library_use_available_bars", analysis.use_available_bars)
    )
    _library_nan_if_condition = bool(opts.get("rt_library_nan_if_condition", False))
    library_kwargs = dict(
        symbols=symbols,
        rank_mode=_rank_mode,
        parsed_asts=static_lib_parsed_asts,
        classifications=static_lib_classifications,
        use_available_bars=_library_use_available_bars,
        roc_use_available_bars=opts["_roc_use_available_bars"],
        rank_inputs_require_full_window=bool(
            opts.get("rt_rank_inputs_require_full_window", False)
        ),
        realtest_nan_if_condition=_library_nan_if_condition,
        dtype=np.float64,
    )
    learn_outputs: dict[str, np.ndarray] = {}
    learn_report: dict[str, Any] | None = None
    learn_notes: list[dict[str, Any]] = []
    learn_fits: dict[str, Any] | None = {} if learn_only == "publish" else None
    if learn_items and opts.get("learn_values") is not None:
        # Given values (live and paper): the logged forecasts, no fit and no report.
        from photontest.learn.prepass import given_outputs

        learn_outputs = given_outputs(learn_items, opts["learn_values"], bar_dates, list(symbols))
    elif learn_items:
        # After Column outputs, Data and Library formulas; before the items that read Learn (resolved below).
        from photontest.learn.prepass import feature_closure, run_learn

        with timing.phase("learn", feature_count=len(learn_features)):
            closure = feature_closure(list(learn_features), static_lib_parsed_asts)
            resolved = resolve_library({key: value for key, value in lib_exprs.items() if key in closure}, mats0,
                                       **library_kwargs)
            if learn_only in ("features", "signal"):
                return {"features": {key: resolved[key] for key in learn_features}, "dates": bar_dates,
                        "symbols": list(symbols or ()), "O": mats0["O"], "C": mats0["C"],
                        "member": mats0["is_in_universe"], "metadata": opts.get("instrument_metadata_by_symbol")}
            from photontest.learn.prepass import primary_trades, trade_primaries
            from photontest.learn.targets import test_end_stop

            test_end = test_end_stop(bar_dates, opts)

            def first_pass(name: str, stop: int) -> dict[str, Any]:
                # A trade target's primary backtested alone up to row stop - 1, on the arguments this run was given;
                # the audit's cuts (stop before the test end) on that data cut after row stop - 1, so nothing the
                # primary reads (a feature provider included) sees a later bar.
                given = df_or_cache_given if stop >= test_end else _cut_source(df_or_cache_given, bar_dates[stop - 1])
                return primary_trades(name, strategies, given, initial_capital, options or {}, bar_dates,
                                      list(symbols), stop, timeframe=str(opts.get("timeframe") or "1d"))

            primaries = trade_primaries(learn_items)
            trades = {name: first_pass(name, test_end) for name in primaries}
            rebuild = None
            if opts.get("learn_audit") is not None and (primaries or any(spec.get("levels") for spec in learn_items)):
                rebuild = _learn_rebuild(strategies, df_or_cache_given, initial_capital, options, bar_dates,
                                         list(symbols), learn_features)
            learn_outputs, learn_report, learn_notes = run_learn(
                learn_items, {key: resolved[key] for key in learn_features}, mats0["O"], mats0["C"],
                mats0["is_in_universe"], bar_dates, list(symbols), opts, fits_out=learn_fits, H=mats0.get("H"),
                L=mats0.get("L"), rebuild=rebuild,
                **({"trades": trades, "first_pass": first_pass} if trades else {}))
            del resolved
    if learn_items:
        taken = sorted(alias for alias in learn_outputs if alias.lower() in {str(key).lower() for key in mats0})
        if taken:
            raise ValueError(f"Learn '{taken[0]}' has the name of an input or computed column; give it another name")
        mats0.update(learn_outputs)
        cache = _merge_extra_matrices_into_cache(cache, learn_outputs)
        for note in learn_notes:
            warning_collector.emit(note)
        lib_exprs = {key: value for key, value in lib_exprs.items() if key not in learn_features}
    if learn_only:
        return {"outputs": learn_outputs, "dates": bar_dates, "symbols": list(symbols or ()),
                "report": learn_report, "notes": [dict(note) for note in learn_notes],
                **({"fits": learn_fits} if learn_fits is not None else {})}
    with timing.phase("resolve_library", library_expression_count=len(lib_exprs)):
        mats = resolve_library(lib_exprs, mats0, **library_kwargs)
    if use_lib_data:
        for src, dst in LIBRARY_DATA_ALIASES.items():
            if src in mats:
                mats[dst] = mats[src]
    if (
        getattr(analysis, "percentrankn_requests", None)
        or getattr(analysis, "rankn_requests", None)
        or getattr(analysis, "beta_requests", None)
        or getattr(analysis, "correl_requests", None)
        or getattr(analysis, "spearman_requests", None)
        or getattr(analysis, "stderr_requests", None)
    ):
        from photontest.engine.compiler import compile_expression

        def _static_operand(expression: str, label: str) -> np.ndarray:
            with keep_learn_calls(learn_names):
                compiled = compile_expression(expression, runtime_vars=set(), matrices=mats,
                                              roc_use_available_bars=opts["_roc_use_available_bars"])
            if compiled.kind != "matrix" or compiled.matrix is None:
                raise ValueError(f"{label} expression must be static: {expression!r}")
            return np.asarray(compiled.matrix, dtype=np.float64)

        materialize_rolling_helpers(analysis, mats, _static_operand)
    rewritten_strats, mats, selector_alias_bindings = bind_selector_aliases(
        rewritten_strats,
        mats,
        selector_snapshots,
        library=rewritten_lib_effective,
    )
    selector_internal_mats = {
        name: value
        for name, value in mats.items()
        if isinstance(value, np.ndarray)
        and value.ndim == 2
        and str(name).startswith("__selector__")
    }
    if selector_internal_mats:
        cache = _merge_extra_matrices_into_cache(cache, selector_internal_mats)
    if opts.get("beta_policy") is not None:
        if bar_dates is None or symbols is None or "C" not in mats:
            raise ValueError("beta_policy requires dated close data and symbols")
        from photontest.engine.beta_policy import calculate_beta_policy

        beta_calculation = calculate_beta_policy(
            np.asarray(mats["C"], dtype=np.float64),
            symbols=symbols,
            dates=bar_dates,
            policy=opts["beta_policy"],
        )
        opts = dict(opts)
        opts["_beta_calculation"] = beta_calculation
    if "start_idx" not in opts:
        provider_warmup = max_feature_provider_history_bars(loaded_feature_providers)
        warmup = max(max_lookback_from_requests(warmup_requests), provider_warmup)
        # Strict windows delay the first executable bar unless the caller evaluates
        # every bar with unavailable values propagating (imported RTS, as RealTest does).
        executable_warmup = (
            warmup
            if not analysis.use_available_bars and opts.get("rt_execution_warmup", True)
            else 0
        )
        opts = dict(opts)
        opts["start_idx"] = derive_start_idx(
            bar_dates,
            analysis_start=opts.get("analysis_start"),
            max_lookback=executable_warmup,
        )
        real_analysis_strategies = [
            s for s in analysis_strategies if not getattr(s, "is_tracker", False)
        ]
        if executable_warmup and len(real_analysis_strategies) < len(analysis_strategies):
            # E.4: a tracker's lookback must not delay the real strategies. The run
            # starts where the real strategies alone would start; trackers get no
            # entries before the all-strategy start (their results stay unchanged).
            real_analysis = analyze_portfolio(
                strategies=real_analysis_strategies, options=analysis_options
            )
            # Hoisted cross-sectionals only the trackers use (names differ per call).
            real_synthetic = set(real_analysis.synthetic_library.values())
            tracker_synthetic = {
                key
                for key, value in analysis.synthetic_library.items()
                if value not in real_synthetic
            }
            real_lib_requests, _, _ = preprocess_library(
                {
                    key: value
                    for key, value in rewritten_lib_effective.items()
                    if key not in tracker_synthetic and key not in learn_features
                },
                parameters=(
                    opts.get("parameters")
                    if isinstance(opts.get("parameters"), dict)
                    else None
                ),
            )
            real_warmup = max(
                max_lookback_from_requests(
                    merge_indicator_requests(
                        real_analysis.indicator_requests, real_lib_requests
                    )
                ),
                provider_warmup,
            )
            if real_warmup < warmup:
                opts["_tracker_start_idx"] = opts["start_idx"]
                opts["start_idx"] = derive_start_idx(
                    bar_dates,
                    analysis_start=opts.get("analysis_start"),
                    max_lookback=real_warmup,
                )
    selector_mode_name = str(opts.get("selector_mode", "sequential"))
    timing.checkpoint(
        "prepared_for_execution",
        strategy_count=len(rewritten_strats),
        matrix_count=len(mats),
        selector_mode=selector_mode_name,
    )
    _warn_for_missing_strategy_scope_symbols(
        rewritten_strats,
        symbols,
        warning_collector.emit,
    )
    # Formula rewriting clones strategies without dynamic metadata. Preserve the
    # resolved live owner restriction at the final compilation seam.
    for source_strategy, rewritten_strategy in zip(source_strategies, rewritten_strats):
        if bool(getattr(source_strategy, "_live_run_off", False)):
            rewritten_strategy._live_run_off = True
    # Clock preparation rewrites an entry order price's Highest/Lowest calls into generated
    # clock names; the full-lookback mask also reads the price as it entered preparation (1g).
    for authored_strategy, rewritten_strategy in zip(analysis.strategies_rewritten, rewritten_strats):
        authored_prices = tuple(getattr(authored_strategy, name, None) for name in ("entry_limit", "entry_stop"))
        if authored_prices != tuple(getattr(rewritten_strategy, name, None) for name in ("entry_limit", "entry_stop")):
            rewritten_strategy._authored_entry_prices = authored_prices
    for authored_strategy, rewritten_strategy in zip(same_bar_authored_strategies, rewritten_strats):
        # A prepared Extern or helper matrix name no longer says which prices a same-bar entry field reads.
        authored_fields = {field: getattr(authored_strategy, field, None) for field in AUTHORED_TIMING_FIELDS
                           if getattr(authored_strategy, field, None) != getattr(rewritten_strategy, field, None)}
        if authored_fields:
            rewritten_strategy._authored_same_bar_fields = authored_fields
    with timing.phase("compile_portfolio"):
        portfolio = compile_portfolio(
            rewritten_strats,
            mats,
            opts,
            float(initial_capital),
            dates=bar_dates,
            symbols=symbols,
            warning_sink=warning_collector.emit,
            strategy_clock_plans=prepared_program.strategy_clock_plan,
            strategy_symbol_clock_plans=(
                tuple(
                    plans if prepared_program.strategy_clock_plan[index] is not None else None
                    for index, plans in enumerate(clock_context.strategy_symbol_plans)
                )
                if clock_context is not None and clock_context.strategy_symbol_plans
                else None
            ),
            execution_bar_starts=(
                clock_context.source_starts
                if clock_context is not None
                else None
            ),
            strategy_clock_windows=(
                clock_context.strategy_windows
                or tuple(
                    clock_context.trading_windows
                    for _ in clock_context.strategy_plans
                )
                if clock_context is not None
                else None
            ),
            strategy_symbol_clock_windows=(
                clock_context.strategy_symbol_windows
                if clock_context is not None
                else None
            ),
            default_execution_symbol_mask=default_execution_symbol_mask,
            coarse_execution_bindings=coarse_execution_bindings,
            generated_definitions=analysis.synthetic_library,
            # Only with Learn: a run without it calls compile_portfolio exactly as before.
            **({"learn_names": learn_names} if learn_names else {}),
        )
    if timing.enabled:
        timing.checkpoint(
            "compiled_storage",
            bars=int(portfolio.entry_signals_packed.shape[1]),
            symbols=int(portfolio.entry_signals_packed.shape[2]),
            strategies=int(portfolio.entry_signals_packed.shape[0]),
            packed_bytes={
                name: int(getattr(portfolio, name).nbytes)
                for name in (
                    "entry_signals_packed", "setup_scores_packed",
                    "setup_skip_packed", "limit_extra_packed",
                )
            },
            strategy_order_price_bytes={
                field: int(sum(
                    getattr(strategy, field).nbytes
                    for strategy in portfolio.strategies
                    if getattr(strategy, field) is not None
                ))
                for field in ("entry_limit", "entry_stop")
            },
        )
    portfolio.bar_dates = (
        list(pd.to_datetime(bar_dates)) if bar_dates is not None else None
    )
    # F2: each row's trading session (the calendar's SessionId), which ends an intraday Day entry order
    portfolio.session_ids = (
        np.asarray(_bar_ctx["SessionId"], dtype=np.int64) if _bar_ctx is not None else None
    )
    portfolio.bar_label = opts.get("bar_label") or (
        getattr(df_or_cache, "attrs", None) or getattr(df_or_cache, "build_metadata", None) or {}).get("bar_label")
    if clock_context is not None:
        portfolio.test_clock_plan = clock_context.test_plan
        portfolio.execution_source_timeframe = clock_context.metadata.source_timeframe
        portfolio.execution_bar_starts = list(
            pd.to_datetime(clock_context.source_starts)
        )
        portfolio.execution_bar_ends = list(
            pd.to_datetime(clock_context.source_ends)
        )
    portfolio.symbols = list(symbols) if symbols is not None else None
    portfolio.matrix_metadata = dict(getattr(cache, "build_metadata", {}) or {})
    if selector_snapshots:
        portfolio.matrix_metadata["selector_snapshots"] = {
            scope_id: snapshot.summary_dict()
            for scope_id, snapshot in selector_snapshots.items()
        }
        portfolio.matrix_metadata["selector_alias_bindings"] = dict(
            selector_alias_bindings
        )
    runtime_opts = dict(opts)
    result_recording = None
    if opts.get("include_pnl_attribution") or opts.get("include_refused_entries"):
        capture = runtime_opts.setdefault("_rts_output_capture", {})
        result_recording = capture.setdefault("result_recording", {})
        if opts.get("include_pnl_attribution") and bar_dates is not None:
            from photontest.bar_context import engine_session_ids

            # Daily attribution rows group bars by the engine's sessions (the result labels' key).
            result_recording["session_ids"] = engine_session_ids(
                bar_dates, opts.get("session_boundary_time"), calendar=opts.get("calendar") or None,
                timeframe=timeframe_config.timeframe,
                bar_label=opts.get("bar_label") or (getattr(df_or_cache, "attrs", None) or {}).get("bar_label"),
            )
    runtime_opts["_warning_sink"] = warning_collector.emit
    runtime_path_counters: dict[str, int] | None = None
    if bool(opts.get("runtime_path_counters", False)):
        runtime_path_counters = {
            "allocator_fallback_count": 0,
            "retry_pass_count": 0,
            "non_vectorized_path_count": 0,
        }
        runtime_opts["_runtime_path_counters"] = runtime_path_counters
    if timing.enabled:
        runtime_opts["_phase_timing_checkpoint"] = timing.checkpoint
        if bool(opts.get("simulation_subphase_timing", False)):
            runtime_opts["_phase_timing_aggregate"] = timing.aggregate
    with timing.phase("run_simulation"):
        state = session_simulate(
            run_simulation,
            portfolio,
            selector_mode=selector_mode_name,
            options=runtime_opts,
        )
    # Results never depend on the path; the timing record names it: "core" when the compiled
    # core ran the bars, otherwise why the Python loop ran them.
    timing.checkpoint("simulation_path", core_path=getattr(state, "core_path", None))
    with timing.phase("build_results"):
        target_result_options = {}
        if result_recording is not None:
            target_result_options["result_recording"] = runtime_opts["_rts_output_capture"]["result_recording"]
        if getattr(state, "target_state", None) is not None:
            target_result_options["point_value"] = resolve_backtest_point_value(
                runtime_opts, runtime_opts.get("instrument_metadata_by_symbol"), portfolio.symbols,
            )
        results = build_results(
            state,
            portfolio,
            include_orders=bool(opts.get("include_orders", False)),
            include_allocator_debug=bool(opts.get("include_allocator_debug", False)),
            include_portfolio_records=is_multi or bool(opts.get("return_portfolio")),
            **target_result_options,
        )
    from photontest.engine.results import python_dropped_entries_event

    # A live step runs over the same past at every event, so it neither looks for them nor says them.
    if not opts.get("_live_step") and (dropped := python_dropped_entries_event(portfolio, state, results)):
        warning_collector.emit(dropped)
    if prepared_program.strategy_clock_plan is not None:
        clock_metadata = {
            str(getattr(strategy, "name", f"strategy_{index}")): plan.metadata()
            for index, (strategy, plan) in enumerate(
                zip(rewritten_strats, prepared_program.strategy_clock_plan)
            )
            if plan is not None
        }
        for result in results:
            result["strategy_clocks"] = clock_metadata
    if supplied_tf_metadata:
        for result in results:
            result["tf_data_sources"] = supplied_tf_metadata
    for result in results:
        result["execution_sources"] = execution_source_metadata
        if learn_report is not None:
            result["learn"] = learn_report
        if opts.get("realtest_bundle"):
            # What allocator_mode=realtest / full_rt_compatibility switched for this run.
            result["realtest_bundle"] = dict(opts["realtest_bundle"])
    if runtime_path_counters is not None:
        for result in results:
            result["runtime_path_counters"] = dict(runtime_path_counters)
    output_start_idx = int(opts.get("start_idx", 0)) if opts.get("analysis_start") else 0
    _attach_timeframe_result_contract(
        results,
        rts_capture=opts.get("_rts_output_capture"),
        timeframe_config=timeframe_config,
        bar_dates=bar_dates,
        output_start_idx=output_start_idx,
        market=str(opts.get("market", "equity")),
        session_boundary_time=opts.get("session_boundary_time"),
        calendar=opts.get("calendar"),
        session_bar_label=opts.get("bar_label") or (getattr(df_or_cache, "attrs", None) or {}).get("bar_label"),
        bar_offset_minutes=opts.get("bar_offset_minutes"),
        capital_factor=opts.get("capital_factor"),
        fixed_sizing_capital=opts.get("fixed_sizing_capital"),
        bar_label=str(opts.get("bar_label", "close")),
        signal_timing=(
            "previous_completed_bar"
            if bool(opts.get("use_prev_bar_for_entries", True))
            else "current_bar"
        ),
        decision_timing=(
            "previous_completed_bar"
            if bool(opts.get("use_prev_bar_for_entries", True))
            else "current_bar"
        ),
        order_timing=str(opts.get("order_timing", "candidate_bar")),
        fill_timing=str(
            opts.get("fill_timing", "next_bar_open_or_intrabar_order_touch")
        ),
    )
    for result in results:
        temporal_contract = dict(result.get("temporal_contract") or {})
        if clock_context is not None:
            source_metadata = clock_context.metadata
            temporal_contract["source_clock"] = {
                "source_timeframe": source_metadata.source_timeframe,
                "test_timeframe": source_metadata.test_timeframe,
                "bar_label": source_metadata.bar_label,
                "timezone": source_metadata.timezone,
                "calendar": source_metadata.calendar,
                "session": source_metadata.session,
                "session_boundary_time": source_metadata.session_boundary_time,
                "provenance": list(source_metadata.provenance),
            }
            temporal_contract["test_clock"] = clock_context.test_plan.metadata()
        if "strategy_clocks" in result:
            temporal_contract["strategy_clocks"] = dict(result["strategy_clocks"])
        temporal_contract["execution_sources"] = dict(execution_source_metadata)
        result["temporal_contract"] = temporal_contract
    warning_summaries = warning_collector.summaries()
    warning_details = [dict(item) for item in warning_collector.details]
    if warning_details:
        for result in results:
            result["engine_warnings"] = list(warning_summaries)
            result["engine_warning_details"] = [dict(item) for item in warning_details]
            result["build_warnings"] = list(warning_summaries)
            result["build_warning_details"] = [dict(item) for item in warning_details]
    # I1: money-path fallbacks must be counted + surfaced, never invisible.
    # warning_events = full stream; fallback_events = filtered money-path subset.
    warning_events = [dict(item) for item in warning_collector.details]
    fallback_events = money_path_fallbacks(warning_events)
    fallback_counts = fallback_summary(warning_events)
    for result in results:
        result["input_manifest"] = dict(engine_input_manifest)
        result["warning_events"] = [dict(e) for e in warning_events]
        result["fallback_events"] = [dict(e) for e in fallback_events]
        result["fallback_counts"] = dict(fallback_counts)
    trace_path = opts.get("allocator_trace_path")
    if trace_path and getattr(state, "allocator_trace", None):
        path = Path(str(trace_path)).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        trace_strategies = opts.get("trace_strategies") or []
        if isinstance(trace_strategies, str):
            trace_strategy_list = [trace_strategies]
        else:
            trace_strategy_list = [str(item) for item in trace_strategies]
        payload = {
            "engine": "photon",
            "selector_mode": str(opts.get("selector_mode", "sequential")),
            "trace_strategies": trace_strategy_list,
            "allocator_trace_start_date": opts.get("allocator_trace_start_date"),
            "allocator_trace_end_date": opts.get("allocator_trace_end_date"),
            "records": list(state.allocator_trace),
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    timing.finish("completed")
    # return_portfolio: the full row list (with PORTFOLIO) also for one strategy.
    return results if is_multi or opts.get("return_portfolio") else results[0]


__all__ = ["run_backtest", "coerce_strategies", "coerce_to_cache"]
