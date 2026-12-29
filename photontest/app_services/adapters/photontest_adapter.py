"""Adapter layer for PhotonTest integration (GUI/MCP).

Historically the only NiceGUI module that imported `photontest`; the GUI was removed 2026-07-30 and this adapter now serves PhotonDesk and the managed run path.
It is responsible for:
- Loading data from `RunSpec.data_source` (including `flexdata` routing via `engine_options.*`)
- Normalizing the data contract to `(date, symbol)` MultiIndex for engines
- Running backtests and converting outputs into GUI result models

Gotchas / invariants:
- `data_source="flexdata"` supports exactly one of:
  - explicit symbols (`flexdata:AAA,BBB` or `engine_options.symbols_include`), OR
  - a flexdata universe (`engine_options.flexdata_universe` or `engine_options.flexdata_universe_kwargs`)
  Mixing both is rejected (no silent precedence).
- `engine_options.flexdata_kwargs` must be a dict; prefer `sync=False` for reproducible research.
- `engine="portfolio_deprecated"` is now stored-value-only for historical artifacts.
    Validation and execution fail closed until the saved config is migrated to
    `photon` or `advanced_fast`.
- Keep adapter routing keys out of engine internals: engines should not depend on flexdata.
"""
from __future__ import annotations
import json
from dataclasses import fields, replace
import hashlib
import math
import os
import importlib.metadata
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, List
import warnings
import numpy as np
import pandas as pd
from photontest.reconciliation_manifest import (
    resolve_session_option,
    build_run_input_manifest,
    build_timeframe_source_metadata,
    declared_semantic_fields,
    derive_run_data_contract,
)
from photontest.memory_advice import ordinary_page_advice
from photontest.result_contract import normalize_metric_values
from photontest.metrics.calculator import PERCENT_KEYS, REALTEST_ACCOUNTING_KEYS, bar_table, stored_row
from photontest.metrics.trade_metrics import closed_trades, trade_facts
from photontest.result_helpers import LEFTOVER_CASH, dated_trades, result_row_kind
from ..domain.models import RunSpec, ResultModel
from ..domain.portfolio_config import PortfolioConfig, StrategyConfig
from ..domain.settings import normalize_metric_aliases
from ..services.engine_options_schema import DEFAULT_ALLOCATOR_MODE, normalize_engine_name, sanitize_engine_options
from ..services.metric_definitions import METRIC_DEFINITIONS_VERSION
from ..services.run_resolution import (
    RunResolutionError,
    resolve_run_identity,
    resolve_run_portfolio,
)
from ..worker.protocol import ProgressEvent, LogEvent

MODERN_ENGINES = {"advanced_fast", "photon", ""}  # v1/legacy removed 2026-07-30; refused at normalization
_ADAPTER_ONLY_ENGINE_OPTION_KEYS = {
    "realtest_source",
    "use_portfolio_config",
    "portfolio_config_json",
    "portfolio_config_path",
    "_portfolio_config_deferred",
    "demo_portfolio",
    "benchmark_source",
    "symbols_include",
    "symbols_exclude",
    "flexdata_universe",
    "flexdata_universe_kwargs",
    "flexdata_kwargs",
    "flexdata_market",
    "flexdata_realtime",
    "universe_definition",
    "universe_source",
    "universe_symbols_path",
    "include_funding_rates",
}

def _noop_emit(event):
    """No-op emit for testing without worker context."""
    pass


def _legacy_portfolio_engine_retired_message() -> str:
    """Canonical adapter message for the retired portfolio compatibility lane."""
    return (
        "engine='portfolio_deprecated' has been retired; migrate the saved config to "
        "engine='photon' or 'advanced_fast' before validation or execution"
    )


def _compile_probe_portfolio(
    strategy: Any,
    data: pd.DataFrame,
    *,
    engine_options: Mapping[str, Any] | None = None,
):
    """Prepare and compile one strategy through the normal Photon path.

    Probes only need the compiler's entry matrices, but explicit decision clocks
    still require the same source-clock and expression preparation used by a
    backtest.  Keeping this compile-only path here avoids running a simulation
    merely to count signals.
    """
    from photontest.engine.analysis import analyze_portfolio, materialize_rolling_helpers
    from photontest.engine.compiler import compile_expression, compile_portfolio
    from photontest.engine.expression_preparation import (
        prepare_expressions,
        prepare_static_externs,
    )
    from photontest.engine.indicators import compute_indicators
    from photontest.engine.library import merge_indicator_requests, preprocess_library, resolve_library
    from photontest.engine.options import validate_photon_options
    from photontest.engine.run import (
        _base_matrices_from_cache,
        _cache_dates,
        _cache_symbols,
        coerce_to_cache,
        _inline_strategy_parameter_scalars,
        _runtime_library_keys,
        _inline_runtime_library_aliases_in_strategies,
    )
    from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, target_event_formulas
    from photontest.engine.source_clock import (
        normalize_existing_clock_path,
        resolve_scheduled_clocks,
    )
    from photontest.timeframe import resolve_timeframe_options

    raw_options = {
        key: value
        for key, value in dict(engine_options or {}).items()
        if key not in _ADAPTER_ONLY_ENGINE_OPTION_KEYS
    }
    options = validate_photon_options(resolve_timeframe_options(raw_options, data))
    from photontest.vars_substitute import apply_strategy_vars

    strategies = _inline_strategy_parameter_scalars(
        apply_strategy_vars([strategy]),
        options.get("parameters")
        if isinstance(options.get("parameters"), Mapping)
        else None,
    )
    strategies = normalize_existing_clock_path(strategies, data, options=options)
    clock_context = resolve_scheduled_clocks(
        data, options=options, strategies=strategies
    )
    cache = coerce_to_cache(data, options)
    base_matrices = _base_matrices_from_cache(cache)
    if not base_matrices:
        raise ValueError("Probe data did not produce OHLCV matrices")

    rolling_pair_extern = any(
        "extern" in text.lower()
        and any(name in text.lower() for name in ("correl(", "beta(", "spearman("))
        for text in [
            *(
                str(getattr(strategies[0], field, "") or "")
                for field in STRATEGY_EXPRESSION_FIELDS
            ),
            *(text for _, text in target_event_formulas(strategies[0])),
            *(
                str(value)
                for value in dict(options.get("library") or {}).values()
                if isinstance(value, str)
            ),
        ]
    )
    prepared_pair_matrices: dict[str, np.ndarray] = {}
    analysis_strategies = strategies
    analysis_options = options
    prepared_pair_library = dict(options.get("library") or {})
    if rolling_pair_extern:
        (
            prepared_pair_strategies,
            prepared_pair_library_view,
            prepared_pair_matrix_view,
        ) = prepare_static_externs(
            strategies,
            prepared_pair_library,
            cache,
            timing_identity=str(options.get("timeframe", "1d")),
        )
        analysis_strategies = list(prepared_pair_strategies)
        prepared_pair_library = dict(prepared_pair_library_view)
        prepared_pair_matrices = dict(prepared_pair_matrix_view)
        if prepared_pair_matrices:
            base_matrices.update(prepared_pair_matrices)
            cache = cache.with_extra(prepared_pair_matrices)
        analysis_options = dict(options)
        analysis_options["library"] = prepared_pair_library

    analysis = analyze_portfolio(analysis_strategies, options=analysis_options)
    library = dict(prepared_pair_library)
    library.update(analysis.synthetic_library)
    prepared = prepare_expressions(
        analysis.strategies_rewritten,
        library,
        cache,
        options=options,
        clock_context=clock_context,
        rolling_helpers=analysis,
    )

    rewritten_library = dict(prepared.library)
    lib_requests, parsed_asts, classifications = preprocess_library(
        rewritten_library,
        parameters=(
            options.get("parameters")
            if isinstance(options.get("parameters"), dict)
            else None
        ),
    )
    merged_requests = merge_indicator_requests(
        analysis.indicator_requests, lib_requests
    )
    matrices = dict(base_matrices)
    matrices.update(dict(prepared.generated_matrices))
    # As the backtest (run.py, L2): only the requested families, and a computed matrix never
    # replaces a data column of the same name.
    data_columns = {str(name).lower() for name in base_matrices}
    matrices.update({
        key: value for key, value in compute_indicators(
            cache=cache,
            requests=merged_requests,
            use_available_bars=analysis.use_available_bars,
            roc_use_available_bars=options["_roc_use_available_bars"],
            adx_use_available_bars=analysis.adx_use_available_bars,
            adx_realtest_seed=analysis.adx_realtest_seed,
        ).items() if str(key).lower() not in data_columns
    })

    close = matrices.get("C")
    if isinstance(close, np.ndarray) and close.ndim == 2:
        reserved = sorted(name for name in base_matrices if str(name).lower() in {"barnum", "bar_num"})
        if reserved:
            raise ValueError(f"data column {reserved[0]!r} collides with the engine's bar counter; rename it")
        valid = np.isfinite(close)
        bar_num = np.cumsum(valid.astype(np.int32), axis=0).astype(np.float64)
        bar_num[~valid] = 0.0
        matrices["BarNum"] = bar_num
        matrices["bar_num"] = bar_num

    # The normal runner injects calendar fields before compiling expressions.
    # Keep those fields available to probes as well (BarNum, PeriodSelected,
    # session boundaries, and calendar end markers are common Library inputs),
    # placed by the run's calendar and bar_label so session-aware fields match the run.
    from photontest.bar_context import calendar_matrices, refuse_unplaceable_calendar_reads, run_calendar
    from photontest.engine.run import CALENDAR_WORDS, _field_asts
    from photontest.expr_ast import Variable, walk

    bar_context = None
    read = {node.name for tree in _field_asts(prepared.strategies, parsed_asts, CALENDAR_WORDS)
            for node in walk(tree) if isinstance(node, Variable)}
    try:
        dates = _cache_dates(cache)
        if dates is not None and isinstance(matrices.get("C"), np.ndarray):
            bar_context = run_calendar(dates, options, read, data)
            for name, values in calendar_matrices(bar_context, matrices["C"].shape).items():
                matrices.setdefault(name, values.copy())
    except Exception:
        # Calendar fields are optional formula inputs. Unknown or malformed
        # source metadata should retain the compiler's normal error surface.
        pass
    if bar_context is not None:
        # As a run: a read session field the calendar cannot place is an error, not zero signals.
        refuse_unplaceable_calendar_reads(bar_context, read)

    runtime_keys = _runtime_library_keys(rewritten_library, parsed_asts)
    runtime_asts = {
        key: ast
        for key, ast in parsed_asts.items()
        if str(key).lower() in {str(item).lower() for item in runtime_keys}
    }
    rewritten_strategies = _inline_runtime_library_aliases_in_strategies(
        list(prepared.strategies), runtime_asts
    )
    static_library = {
        key: value
        for key, value in rewritten_library.items()
        if str(key).lower() not in {str(item).lower() for item in runtime_keys}
    }
    matrices = resolve_library(
        {key: value for key, value in static_library.items() if isinstance(value, str)},
        matrices,
        symbols=_cache_symbols(cache),
        parsed_asts={
            key: ast
            for key, ast in parsed_asts.items()
            if str(key).lower() not in {str(item).lower() for item in runtime_keys}
        },
        classifications={
            key: classification
            for key, classification in classifications.items()
            if str(key).lower() not in {str(item).lower() for item in runtime_keys}
        },
        use_available_bars=bool(
            options.get("rt_library_use_available_bars", analysis.use_available_bars)
        ),
        roc_use_available_bars=options["_roc_use_available_bars"],
        rank_mode=str(options.get("rt_rank_mode", "default")),
        dtype=np.float64,
    )

    # ``analyze_portfolio`` hoists rolling and rank helpers to named matrices.
    # The normal runner materializes those requests after library resolution;
    # probes must do the same before compiling entry signals.
    def _static_operand(expression: str, label: str) -> np.ndarray:
        compiled = compile_expression(expression, runtime_vars=set(), matrices=matrices,
                                      roc_use_available_bars=options["_roc_use_available_bars"])
        if compiled.kind != "matrix" or compiled.matrix is None:
            raise ValueError(f"{label} expression must be static: {expression!r}")
        return np.asarray(compiled.matrix, dtype=np.float64)

    materialize_rolling_helpers(analysis, matrices, _static_operand)
    return compile_portfolio(
        rewritten_strategies,
        matrices,
        options,
        100000.0,
        dates=_cache_dates(cache),
        symbols=_cache_symbols(cache),
        strategy_clock_plans=prepared.strategy_clock_plan,
    )


def probe_entry_signal_matches(
    strategy,
    data: pd.DataFrame,
    max_dates: int = 1500,
    *,
    engine_options: Mapping[str, Any] | None = None,
) -> dict:
    """Probe how often the entry signal matches on a (possibly sampled) dataset.

    This is a lightweight smoke test used by the agent to detect "0 trades" issues
    early (e.g. missing indicators or too-strict thresholds).
    """
    try:
        df = data
        if max_dates and hasattr(df.index, "get_level_values"):
            dates = df.index.get_level_values("date").unique().sort_values()
            if len(dates) > max_dates:
                keep = set(dates[-max_dates:])
                mask = df.index.get_level_values("date").isin(keep)
                df = df.loc[mask]
        compiled = _compile_probe_portfolio(
            strategy, df, engine_options=engine_options
        )
        entry_signals = getattr(compiled, "strategies", [])[0].entry_signals
        # Keep the public probe denominator tied to observed rows.  The compiler
        # uses a rectangular date/symbol matrix and may include empty grid cells.
        total_bars = int(len(df))
        total_matches = int(np.asarray(entry_signals, dtype=bool).sum())
        symbols_with_matches = int(
            np.asarray(entry_signals, dtype=bool).sum(axis=0).astype(bool).sum()
        )
        match_rate = (float(total_matches) / float(total_bars)) if total_bars else 0.0
        return {
            "total_bars": total_bars,
            "entry_matches": total_matches,
            "match_rate": match_rate,
            "symbols_with_matches": symbols_with_matches,
            "total_symbols": int(entry_signals.shape[1]) if entry_signals.ndim == 2 else 0,
            "sampled": bool(max_dates),
        }
    except Exception as e:
        return {"error": str(e), "total_bars": 0, "entry_matches": 0, "match_rate": 0.0}

# ---------------------------------------------------------------------------
# Stage 1: Portfolio-config-driven pipeline (with demo fallback)
# ---------------------------------------------------------------------------

def load_portfolio_config(spec: RunSpec, artifact_path: Optional[str] = None) -> Optional[PortfolioConfig]:
    """Compatibility wrapper over the authoritative fail-closed resolver."""
    return resolve_run_portfolio(
        spec,
        artifact_root=Path(artifact_path) if artifact_path is not None else None,
    ).config

def build_strategy_from_config(
    cfg: StrategyConfig,
    *,
    portfolio_config: PortfolioConfig | None = None,
):
    """Convert StrategyConfig → AdvancedStrategy.

    Until 2026-07-30 this produced a legacy PortfolioStrategy compatibility model; that
    family was removed with the V1/V0 engines, and the modern builder is the one behavior.
    The name is kept because probe/preview services and tests call it.
    """
    if portfolio_config is None:
        return build_advanced_strategy_from_config(cfg)
    return _build_advanced_strategy_from_portfolio_config(portfolio_config, cfg)

def build_strategies_from_config(config: PortfolioConfig) -> List:
    """Build all strategies from a PortfolioConfig."""
    return build_advanced_strategies_from_config(config)


def build_advanced_strategy_from_config(
    cfg: StrategyConfig,
    *,
    _lower_imported_zero: bool = False,
):
    """Convert GUI StrategyConfig → photontest.AdvancedStrategy.
    
    Used by engine_advanced_fast path. Supports all advanced fields
    (entry_limit, exit_stop, quantity_expr, etc.) when present.
    """
    from photontest import AdvancedStrategy
    quantity = 1.0 if _lower_imported_zero else cfg.quantity
    quantity_expr = cfg.quantity_expr
    if _lower_imported_zero and not str(quantity_expr or "").strip() and cfg.target_events is None:
        quantity_expr = "0"

    strategy = AdvancedStrategy(
        name=cfg.name,
        position_mode=cfg.position_mode,
        side=cfg.side,
        entry_setup="" if cfg.position_mode == "target" else cfg.entry_setup,
        exit_rule="" if cfg.position_mode == "target" else cfg.exit_rule,
        daily_setup=cfg.daily_setup,
        setup_score=cfg.setup_score,
        max_positions=cfg.max_positions,
        max_setups=cfg.max_setups,
        max_per_turn=cfg.max_per_turn,
        qty_type=cfg.qty_type,
        quantity=quantity,
        qty_price=cfg.qty_price,
        qty_round=cfg.qty_round,
        price_round=cfg.price_round,
        allow_missing_bar=cfg.allow_missing_bar,
        allow_no_volume=cfg.allow_no_volume,
        slippage=cfg.slippage,
        open_slip=cfg.open_slip,
        close_slip=cfg.close_slip,
        limit_slip=cfg.limit_slip,
        stop_slip=cfg.stop_slip,
        ignore_dividends=cfg.ignore_dividends,
        owner_fees_in_out=cfg.owner_fees_in_out,
        owner_cash_in_out=cfg.owner_cash_in_out,
        commission=cfg.commission,
        futures_margin=cfg.futures_margin,
        roll_cost=cfg.roll_cost,
        commission_fixed=cfg.commission_fixed,
        commission_rate=cfg.commission_rate,
        entry_commission_rate=cfg.entry_commission_rate,
        exit_commission_rate=cfg.exit_commission_rate,
        indicators=list(cfg.indicators) if cfg.indicators else None,
        vars=cfg.vars,
        symbols=list(cfg.symbols) if cfg.symbols else None,
        setup_skip=cfg.setup_skip,
        entry_skip=cfg.entry_skip,
        entry_trade_value=cfg.entry_trade_value,
        entry_skip_each_bar=cfg.entry_skip_each_bar,
        exit_trade_value=cfg.exit_trade_value,
        strategy_score=cfg.strategy_score,
        reduce=cfg.reduce,
        exclude_from_core_pnl=cfg.exclude_from_core_pnl,
        is_tracker=cfg.is_tracker,
        allocation=cfg.allocation,
        allocation_basis=cfg.allocation_basis,
        allocation_scale=cfg.allocation_scale,
        realtest_compounded=cfg.realtest_compounded,
        realtest_drawdown_compounded=cfg.realtest_drawdown_compounded,
        # Advanced order types (Phase 10)
        entry_limit=cfg.entry_limit,
        exit_limit=cfg.exit_limit,
        entry_stop=cfg.entry_stop,
        entry_order_tif=cfg.entry_order_tif,
        entry_time=cfg.entry_time,
        exit_stop=cfg.exit_stop,
        exit_limit_tif=cfg.exit_limit_tif,
        exit_stop_tif=cfg.exit_stop_tif,
        exit_time=cfg.exit_time,
        exit_limit_time=cfg.exit_limit_time,
        exit_stop_time=cfg.exit_stop_time,
        bar_size=cfg.bar_size,
        decision_timeframe=cfg.decision_timeframe,
        session=cfg.session,
        category=cfg.category,
        max_same_cat=cfg.max_same_cat,
        limit_extra=cfg.limit_extra,
        quantity_expr=quantity_expr,
        exit_qty=cfg.exit_qty,
        exit_limit_qty=cfg.exit_limit_qty,
        exit_stop_qty=cfg.exit_stop_qty,
        entry_score=cfg.entry_score,
        qty_final=cfg.qty_final,
        exec=cfg.exec,
        target_events=cfg.target_events,
        _selector_contract=cfg._selector_contract,
    )
    strategy.group = cfg.group
    return strategy


def build_advanced_strategies_from_config(config: PortfolioConfig) -> List:
    """Build all AdvancedStrategy instances from a PortfolioConfig (Step 3)."""
    return [
        _build_advanced_strategy_from_portfolio_config(config, strategy)
        for strategy in config.strategies
    ]


def _is_imported_research_zero_quantity(
    config: PortfolioConfig,
    strategy: StrategyConfig,
) -> bool:
    """Return whether imported RTS provenance admits a research-only zero size."""
    return (
        strategy.quantity == 0
        and str(strategy.position_mode or "orders").strip().lower() == "orders"
        and str(strategy.strategy_type or "dsl").strip().lower() == "dsl"
        and isinstance(config.realtest_source, dict)
        and bool(config.realtest_source)
    )


def _build_advanced_strategy_from_portfolio_config(
    config: PortfolioConfig,
    strategy: StrategyConfig,
):
    return build_advanced_strategy_from_config(
        strategy,
        _lower_imported_zero=_is_imported_research_zero_quantity(
            config, strategy
        ),
    )


def build_protocol_strategy_from_config(
    cfg: StrategyConfig,
    *,
    portfolio_config: PortfolioConfig | None = None,
):
    """Build one strategy for the shared DSL/Python protocol engine."""
    if str(cfg.strategy_type or "dsl").lower() == "python":
        from photontest import create_python_strategy

        if cfg.exec is not None:
            raise ValueError(f"Strategy '{cfg.name}': exec rides declarative strategies only; "
                             "a python strategy cannot carry it")
        if cfg.target_events is not None:
            raise ValueError(f"Strategy '{cfg.name}': target_events is not supported on a registered Python strategy")
        if not cfg.python_strategy_id:
            raise ValueError(
                f"Strategy '{cfg.name}' requires python_strategy_id; arbitrary python_class imports are unsupported"
            )
        strategy = create_python_strategy(cfg.python_strategy_id, cfg.python_parameters)
        strategy.name = cfg.name
        strategy.group = cfg.group
        # A config value left at its StrategyConfig default keeps the class declaration.
        defaults = {f.name: f.default for f in fields(StrategyConfig)}
        for key in ("side", "max_positions", "qty_type", "quantity"):
            if getattr(cfg, key) != defaults[key]:
                setattr(strategy, key, getattr(cfg, key))
        return strategy

    from photontest.dsl_strategy_adapter import DSLStrategyAdapter

    return DSLStrategyAdapter(
        build_strategy_from_config(cfg, portfolio_config=portfolio_config)
    )


def build_protocol_strategies_from_config(config: PortfolioConfig) -> List:
    return [
        build_protocol_strategy_from_config(
            strategy,
            portfolio_config=config,
        )
        for strategy in config.strategies
    ]


def _validate_order_fields(
    strat: StrategyConfig,
    prefix: str,
    errors: list,
    warnings: list,
    validate_expr_fn,
    library_symbols: set[str] | None = None,
    live_safe: bool = False,
) -> None:
    """Validate advanced order fields (entry_limit, exit_stop, etc.) on a strategy.
    
    Checks:
    - Entry order mutual exclusion (entry_limit + entry_stop is unusual, warn)
    - Expression validation for order price expressions
    """
    has_entry_limit = bool(strat.entry_limit and strat.entry_limit.strip())
    has_entry_stop = bool(strat.entry_stop and strat.entry_stop.strip())
    has_exit_limit = bool(strat.exit_limit and strat.exit_limit.strip())
    has_exit_stop = bool(strat.exit_stop and strat.exit_stop.strip())
    has_limit_extra = bool(strat.limit_extra and strat.limit_extra.strip())
    has_quantity_expr = bool(strat.quantity_expr and strat.quantity_expr.strip())
    has_exit_qty = any(
        bool(value and value.strip())
        for value in (strat.exit_qty, strat.exit_limit_qty, strat.exit_stop_qty)
    )
    has_runtime_sizing = any(
        bool(value and value.strip())
        for value in (strat.entry_score, strat.qty_final)
    )
    has_rounding = strat.qty_round is not None or strat.price_round is not None
    has_category = bool(strat.category and strat.category.strip())
    has_any_advanced = any([
        has_entry_limit,
        has_entry_stop,
        has_exit_limit,
        has_exit_stop,
        has_limit_extra,
        has_quantity_expr,
        has_exit_qty,
        has_runtime_sizing,
        has_rounding,
        has_category,
        strat.max_same_cat is not None,
    ])
    
    if not has_any_advanced:
        return  # No advanced orders, nothing to validate

    if strat.max_same_cat is not None:
        try:
            category_cap = int(strat.max_same_cat)
        except (TypeError, ValueError, OverflowError):
            category_cap = -1
        if category_cap < 0 or float(category_cap) != float(strat.max_same_cat):
            errors.append(f"{prefix}: max_same_cat must be a non-negative integer")
        if not has_category:
            errors.append(f"{prefix}: max_same_cat requires category")
    if live_safe and (has_category or strat.max_same_cat is not None):
        errors.append(
            f"{prefix}: category/max_same_cat is Photon-native research/backtest only"
        )
    
    # Warn if both entry_limit and entry_stop are set (unusual, not necessarily wrong)
    if has_entry_limit and has_entry_stop:
        warnings.append(
            f"{prefix}: both entry_limit and entry_stop are set. "
            "Usually only one is used per strategy."
        )

    def _is_live_extern_contract_message(message: str) -> bool:
        return "Extern" in message or "extern" in message

    def _is_live_runtime_identifier_contract_message(message: str) -> bool:
        return message.startswith("Identifier '") and "not available in" in message

    def _append_live_runtime_identifier_errors(field_name: str, expr: str) -> None:
        if not live_safe or not expr or not expr.strip():
            return
        try:
            from photontest_live.runtime_identifier_contract import (
                collect_unsupported_live_runtime_identifiers,
                format_unsupported_live_runtime_identifier_message,
            )
            unsupported = collect_unsupported_live_runtime_identifiers(expr, field_name)
            for item in unsupported:
                errors.append(f"{prefix}.{field_name}: {format_unsupported_live_runtime_identifier_message(item)}")
        except Exception:
            pass
    
    # Validate order price expressions (available: standard OHLCV + position fields)
    if validate_expr_fn is not None:
        available_for_order = {"bars_held", "fill_price", "is_exit", "BarNum", "BarDate", "nan", "NaN"}
        if library_symbols:
            available_for_order.update(library_symbols)
        
        order_fields = [
            ("entry_limit", strat.entry_limit),
            ("entry_stop", strat.entry_stop),
            ("exit_limit", strat.exit_limit),
            ("exit_stop", strat.exit_stop),
            ("limit_extra", strat.limit_extra),
            ("quantity_expr", strat.quantity_expr),
            ("exit_qty", strat.exit_qty),
            ("exit_limit_qty", strat.exit_limit_qty),
            ("exit_stop_qty", strat.exit_stop_qty),
            ("entry_score", strat.entry_score),
            ("qty_final", strat.qty_final),
            ("category", strat.category),
            ("qty_round", strat.qty_round),
            ("price_round", strat.price_round),
        ]
        
        for field_name, expr in order_fields:
            if expr is None or not str(expr).strip():
                continue
            expr_text = str(expr)
            _append_live_runtime_identifier_errors(field_name, expr_text)
            try:
                vr = validate_expr_fn(
                    expr_text,
                    field_name=field_name,
                    available_columns=available_for_order,
                )
                for w in (vr.warnings or []):
                    target = errors if (
                        live_safe and (
                            _is_live_extern_contract_message(w.message)
                            or _is_live_runtime_identifier_contract_message(w.message)
                        )
                    ) else warnings
                    target.append(f"{prefix}.{field_name}: {w.message}")
                for e in (vr.errors or []):
                    errors.append(f"{prefix}.{field_name}: {e.message}")
            except Exception:
                pass  # Validator failed, skip


_CUSTOM_COLUMN_NOTE = re.compile(r"Unknown identifier '([^']+)' - is this a custom column\?")


def is_custom_column_note(warning: Any) -> bool:
    """A validation note about an identifier that may be a column of the data."""
    return _CUSTOM_COLUMN_NOTE.search(str(warning)) is not None


def drop_known_column_notes(warnings: List[Any], columns: Any) -> List[Any]:
    """Drop custom-column notes for identifiers the data does have.

    Validation sees only the config, so every data column a rule uses (for
    example a prepared ``b2_ibs``) is reported as unknown until the data is known.
    """
    known = {str(c).lower() for c in columns}
    out = []
    for warning in warnings:
        m = _CUSTOM_COLUMN_NOTE.search(str(warning))
        if m is None or m.group(1).lower() not in known:
            out.append(warning)
    return out


def peek_data_columns(data_source: Any) -> Optional[set[str]]:
    """Column names of a local parquet or CSV data file, read without loading it.

    None when the source is not such a file (named datasets, FlexData, ...).
    """
    if not isinstance(data_source, str) or not data_source.strip():
        return None
    path = Path(data_source).expanduser()
    if not os.path.isfile(path):
        return None
    try:
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            import pyarrow.parquet as pq

            return set(pq.read_schema(path).names)
        if suffix == ".csv":
            return {str(c) for c in pd.read_csv(path, nrows=0).columns}
    except Exception:
        return None
    return None


def validate_portfolio_config(config: PortfolioConfig, engine: str = "photon", live_safe: bool = False) -> dict:
    """Validate a PortfolioConfig and return detailed diagnostics.
    Returns: {"valid": bool, "errors": [...], "warnings": [...]}

    ``live_safe`` is an older, stricter screen that no live path calls; the live authority is the
    activation gate ``photontest_live.engine_cycle.engine_path_activation_errors`` plus engine admission.
    """
    errors, warnings = [], []
    library_symbols = {
        key for key in (getattr(config, "library", None) or {}).keys()
        if isinstance(key, str) and key
    }

    raw_engine_options = dict(getattr(config, "engine_options", None) or {})
    # Extern(@Strategy, <StratData name>) reads stored StratData state, which the run executes.
    strat_data_names = set(raw_engine_options.get("strat_data") or {})
    has_python_strategy = any(
        str(getattr(strategy, "strategy_type", "dsl") or "dsl").lower() == "python"
        for strategy in config.strategies
    )
    raw_engine_name = normalize_engine_name(
        raw_engine_options.get("engine"),
        allow_legacy_engine=True,
    )
    allow_legacy_engine = raw_engine_name == "portfolio_deprecated" or str(engine).strip().lower() == "portfolio_deprecated"

    clean_engine_options, opt_warnings, opt_errors = sanitize_engine_options(
        raw_engine_options,
        fill_defaults=False,
        strip_reserved=False,
        allow_legacy_engine=allow_legacy_engine,
    )
    warnings.extend(f"engine_options: {message}" for message in opt_warnings)
    errors.extend(f"engine_options: {message}" for message in opt_errors)

    if "engine" in clean_engine_options:
        engine = clean_engine_options["engine"]
    else:
        clean_engine_arg, arg_warnings, arg_errors = sanitize_engine_options(
            {"engine": engine},
            fill_defaults=False,
            allow_legacy_engine=allow_legacy_engine,
        )
        warnings.extend(f"engine: {message}" for message in arg_warnings)
        errors.extend(f"engine: {message}" for message in arg_errors)
        engine = clean_engine_arg.get(
            "engine",
            normalize_engine_name(engine, allow_legacy_engine=allow_legacy_engine),
        )

    if engine == "portfolio_deprecated":
        errors.append(_legacy_portfolio_engine_retired_message())

    if live_safe:
        configured_groups = list(getattr(config, "groups", None) or [])
        raw_stats_groups = raw_engine_options.get("stats_groups") or {}
        if isinstance(raw_stats_groups, dict):
            configured_groups.extend(raw_stats_groups.values())
        elif isinstance(raw_stats_groups, (list, tuple)):
            configured_groups.extend(raw_stats_groups)
        if any(
            isinstance(group, dict) and "max_entries" in group
            for group in configured_groups
        ):
            errors.append(
                "groups.max_entries is Photon research/backtest only"
            )
        if bool(raw_engine_options.get("allow_negative_free_cash", False)):
            errors.append(
                "engine_options.allow_negative_free_cash is Photon research/backtest only"
            )

    if has_python_strategy and bool(
        raw_engine_options.get("allow_negative_free_cash", False)
    ):
        errors.append(
            "engine_options.allow_negative_free_cash is supported only by the Photon DSL "
            "research engine, not Python/protocol strategies"
        )

    is_modern_engine = engine in MODERN_ENGINES

    def _append_validation_result(prefix: str, vr) -> None:
        for w in (vr.warnings or []):
            target = errors if live_safe and (
                "Extern" in w.message
                or "extern" in w.message
                or (w.message.startswith("Identifier '") and "not available in" in w.message)
            ) else warnings
            target.append(f"{prefix}: {w.message}")
        for e in (vr.errors or []):
            errors.append(f"{prefix}: {e.message}")

    def _append_live_runtime_identifier_errors(prefix: str, field_name: str, expr: str) -> None:
        if not live_safe or not expr or not expr.strip():
            return
        try:
            from photontest_live.runtime_identifier_contract import (
                collect_unsupported_live_runtime_identifiers,
                format_unsupported_live_runtime_identifier_message,
            )
            unsupported = collect_unsupported_live_runtime_identifiers(expr, field_name)
            for item in unsupported:
                errors.append(f"{prefix}: {format_unsupported_live_runtime_identifier_message(item)}")
        except Exception:
            pass

    if not config.strategies:
        errors.append("Portfolio has no strategies")
    from photontest.vars_substitute import apply_strategy_vars

    # Validate the text that runs: vars substituted into every expression field.
    for i, strat in enumerate(apply_strategy_vars(list(config.strategies))):
        prefix = f"strategies[{i}].{strat.name}"
        position_mode = str(getattr(strat, "position_mode", "orders") or "orders").strip().lower()
        if live_safe and getattr(strat, "qty_price", None) is not None:
            errors.append(
                f"{prefix}: qty_price is Photon research/backtest only"
            )
        if live_safe and any(
            getattr(strat, field_name, None) is not None
            for field_name in ("qty_round", "price_round")
        ):
            errors.append(
                f"{prefix}: qty_round/price_round is Photon research/backtest only"
            )
        if live_safe and any(
            getattr(strat, field_name, None) is not None
            for field_name in ("allow_missing_bar", "allow_no_volume")
        ):
            errors.append(
                f"{prefix}: allow_missing_bar/allow_no_volume is Photon research/backtest only"
            )
        if position_mode not in {"orders", "target"}:
            errors.append(f"{prefix}: position_mode must be 'orders' or 'target'")
        # Check required expressions
        if position_mode == "target":
            if getattr(strat, "target_events", None) is not None:
                from photontest.advanced_strategy import target_events_error

                error = target_events_error(strat.target_events, quantity_expr=strat.quantity_expr,
                                            entry_time=strat.entry_time, exit_time=strat.exit_time)
                if str(getattr(strat, "strategy_type", "dsl") or "dsl").lower() == "python":
                    error = "target_events is not supported on a registered Python strategy"
                if error:
                    errors.append(f"{prefix}: {error}")
            elif (
                str(getattr(strat, "strategy_type", "dsl") or "dsl").lower() != "python"
                and (not strat.quantity_expr or not strat.quantity_expr.strip())
            ):
                errors.append(f"{prefix}: quantity_expr is required in target mode")
            entry_time = str(strat.entry_time or "next_open").strip().lower()
            exit_time = str(strat.exit_time or "next_open").strip().lower()
            if entry_time != exit_time:
                errors.append(f"{prefix}: entry_time and exit_time must match in target mode")
        else:
            if not strat.entry_setup or not strat.entry_setup.strip():
                errors.append(f"{prefix}: entry_setup is empty")
            if not strat.exit_rule or not strat.exit_rule.strip():
                errors.append(f"{prefix}: exit_rule is empty")
        # Try to build the strategy (catches photontest validation)
        try:
            if is_modern_engine:
                build_advanced_strategy_from_config(
                    strat,
                    _lower_imported_zero=_is_imported_research_zero_quantity(
                        config, strat
                    ),
                )
            else:
                build_strategy_from_config(strat)
        except Exception as e:
            errors.append(f"{prefix}: {e}")
        # Semantic expression checks (unknown identifiers + unsupported indicators)
        validate_expression = None
        try:
            from ..services.expression_validator import validate_expression
            available = {"bars_held", "fill_price", "is_exit", "BarNum", "BarDate", "nan", "NaN"}
            available.update(library_symbols)
            if (
                getattr(strat, "selector", None)
                or getattr(strat, "selector_ref", None)
                or getattr(strat, "_selector_contract", None)
            ):
                from photontest.selectors.aliases import SELECTOR_PUBLIC_ALIAS_NAMES

                available.update(SELECTOR_PUBLIC_ALIAS_NAMES)
            for label, expr in [
                ("entry_setup", strat.entry_setup),
                ("exit_rule", strat.exit_rule),
                ("daily_setup", getattr(strat, "daily_setup", None) or ""),
                ("setup_score", strat.setup_score or ""),
            ]:
                vr = validate_expression(
                    expr or "",
                    available_columns=available,
                    field_name=label,
                    live_safe=live_safe,
                    strat_data_names=strat_data_names,
                )
                _append_validation_result(f"{prefix}.{label}", vr)
                _append_live_runtime_identifier_errors(f"{prefix}.{label}", label, expr or "")
        except Exception:
            pass
        # Validate advanced order fields (Phase 10)
        validate_expr = lambda expr, field_name=None, available_columns=None: validate_expression(
            expr,
            available_columns=available_columns,
            field_name=field_name,
            live_safe=live_safe,
            strat_data_names=strat_data_names,
        )
        _validate_order_fields(
            strat,
            prefix,
            errors,
            warnings,
            validate_expr,
            library_symbols=library_symbols,
            live_safe=live_safe,
        )
        # Warnings
        if strat.max_positions < 0 or (live_safe and strat.max_positions == 0):
            minimum = "> 0" if live_safe else ">= 0"
            errors.append(f"{prefix}: max_positions must be {minimum}")
        imported_zero = (
            _is_imported_research_zero_quantity(config, strat) and not live_safe
        )
        if strat.quantity <= 0 and not imported_zero:
            errors.append(f"{prefix}: quantity must be > 0")
        if strat.quantity > 1 and strat.qty_type in ("percent", "fraction"):
            warnings.append(f"{prefix}: quantity {strat.quantity} > 1 for {strat.qty_type}")
    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}

def _level_unique(index: pd.MultiIndex, name: str) -> pd.Index:
    """``index.get_level_values(name).unique()`` from the level codes, without per-row values."""
    position = index.names.index(name)
    codes = index.codes[position]
    if len(codes) and codes.min() < 0:
        return index.get_level_values(name).unique()
    return index.levels[position].take(pd.unique(codes))


def _filter_symbols(df: pd.DataFrame, include: List[str] = None, exclude: List[str] = None) -> pd.DataFrame:
    """Filter MultiIndex DataFrame by symbol include/exclude lists."""
    if not hasattr(df.index, 'get_level_values'):
        return df  # Not multi-indexed
    symbols = _level_unique(df.index, 'symbol')
    present_count = len(symbols)
    if include:
        include_set = set(s.upper() for s in include)
        symbols = [s for s in symbols if s.upper() in include_set]
    if exclude:
        exclude_set = set(s.upper() for s in exclude)
        symbols = [s for s in symbols if s.upper() not in exclude_set]
    if not symbols:
        raise ValueError("Symbol filtering removed all symbols")
    if len(symbols) == present_count:
        return df
    return df.loc[df.index.get_level_values('symbol').isin(symbols)]


def _read_parquet_panel(path: str, metadata: Mapping[bytes, bytes], filters: list) -> Optional[pd.DataFrame]:
    """A long parquet panel as the (date, symbol) frame of the general path, built from Arrow arrays.

    Gives the same frame as the general path (``read_parquet`` with the date ``filters`` pushed down,
    ``set_index``, ``sort_index``, index levels and ``source_symbols`` from the whole file's keys)
    without factorizing every label in pandas: integer codes against sorted levels and one stable
    sort. Returns None for layouts it does not cover (other date units or time zones, non-string
    symbols, nulls in the keys, non-numeric or nullable integer value columns, stored index columns,
    pandas metadata asking for other dtypes); those use the general path.
    """
    import pyarrow
    import pyarrow.compute as compute
    import pyarrow.parquet as parquet

    pandas_metadata = json.loads(metadata.get(b"pandas", b"{}"))
    if any(isinstance(column, str) for column in pandas_metadata.get("index_columns", [])):
        return None  # a stored index the general path rebuilds and then drops
    # Object-typed timestamps are converted by the general path too (pd.to_datetime).
    # pandas 3 writes datetime64[us] dates and "str" symbols; the general path keeps the file's unit.
    plain = {"date": ("datetime64[ns]", "datetime64[us]", "datetime64[ms]", "datetime64[s]", "object"),
             "symbol": ("object", "str")}
    for column in pandas_metadata.get("columns", []):
        name, numpy_type = column.get("name"), str(column.get("numpy_type"))
        if name in plain:
            if numpy_type not in plain[name]:
                return None
            continue
        try:  # extension dtypes (Int64, Float64, string, ...) are not NumPy dtypes
            if not np.issubdtype(np.dtype(numpy_type), np.number):
                return None
        except TypeError:
            return None
    # As read_parquet: PANDAS_ATTRS replaces the attributes pyarrow restores from its pandas metadata.
    attrs = (json.loads(metadata[b"PANDAS_ATTRS"]) if b"PANDAS_ATTRS" in metadata
             else dict(pandas_metadata.get("attributes") or {}))

    def plain_keys(table) -> bool:
        date, symbol = table.column("date"), table.column("symbol")
        return (pyarrow.types.is_timestamp(date.type) and date.type.tz is None
                and not date.null_count and not symbol.null_count
                and (pyarrow.types.is_string(symbol.type) or pyarrow.types.is_large_string(symbol.type)))

    keys = parquet.read_table(path, columns=["date", "symbol"]) if filters else None
    if keys is not None and not plain_keys(keys):
        return None
    if keys is not None:
        stamps = keys.column("date").to_numpy()
        inside = all(((stamps >= bound.to_datetime64()) if operator == ">=" else (stamps <= bound.to_datetime64())).all()
                     for _, operator, bound in filters)
        # A window that holds every row reads the file without the (slower) filtered scan.
        filters = [] if inside else filters
    table = parquet.read_table(path, filters=filters or None)
    if not plain_keys(table) or (keys is not None and keys.column("date").type != table.column("date").type):
        return None
    unit = table.column("date").type.unit
    values = table.drop_columns(["date", "symbol"])
    for field, column in zip(values.schema, values.columns):
        if not (pyarrow.types.is_floating(field.type)
                or (pyarrow.types.is_integer(field.type) and column.null_count == 0)):
            return None
    source = keys if keys is not None else table
    # Levels are the sorted distinct keys of the whole file (as MultiIndex.from_frame builds them).
    date_values = np.sort(pd.unique(source.column("date").to_numpy().view(np.int64)))
    date_level = pd.DatetimeIndex(date_values.view(f"datetime64[{unit}]"), name="date")
    symbol_labels = compute.unique(source.column("symbol")).to_pylist()
    # no forced dtype: pandas infers object (2.x) or str (3.x), as the general path's labels do
    symbol_level = pd.Index(np.sort(np.asarray(symbol_labels, dtype=object)), name="symbol")

    def codes(part) -> tuple[np.ndarray, np.ndarray]:
        date_code = np.searchsorted(date_values, part.column("date").to_numpy().view(np.int64))
        encoded = compute.dictionary_encode(part.column("symbol")).combine_chunks()
        positions = symbol_level.get_indexer(encoded.dictionary.to_pylist())
        return date_code, positions[encoded.indices.to_numpy()]

    date_code, symbol_code = codes(table)
    rows = np.argsort(date_code.astype(np.int64) * len(symbol_level) + symbol_code, kind="stable")
    index = pd.MultiIndex(levels=[date_level, symbol_level], codes=[date_code[rows], symbol_code[rows]],
                          names=["date", "symbol"], verify_integrity=False)
    frame = pd.DataFrame({name: values.column(name).to_numpy()[rows] for name in values.column_names},
                         index=index)
    frame.attrs = attrs
    if keys is not None:
        # Source membership in first-date order, ties by symbol (the general path's key projection).
        # Without a pushed-down filter the table's rows are the keys' rows.
        key_dates, key_symbols = codes(keys) if filters else (date_code, symbol_code)
        first = np.full(len(symbol_level), len(date_level), dtype=np.int64)
        np.minimum.at(first, key_symbols, key_dates)
        order = np.lexsort((np.arange(len(first)), first))
        frame.attrs.setdefault("source_symbols", [str(x) for x in symbol_level[order]])
    return frame


def _normalize_symbol_list(raw: Any) -> list[str]:
    """Normalize symbols config value into a cleaned list."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [s.strip() for s in raw.split(",") if s.strip()]
    return [str(s).strip() for s in list(raw) if str(s).strip()]


def _is_date_only_string(raw: Any) -> bool:
    """True when value looks like YYYY-MM-DD without time component."""
    if raw is None:
        return False
    s = str(raw).strip()
    return len(s) == 10 and s[4:5] == "-" and s[7:8] == "-"


_SENSITIVE_PROVENANCE_KEYS = {
    "api_key",
    "apikey",
    "access_key",
    "authorization",
    "client_secret",
    "credential",
    "credentials",
    "password",
    "private_key",
    "secret",
    "token",
}
_CANONICAL_SENSITIVE_PROVENANCE_KEYS = {
    re.sub(r"[^a-z0-9]", "", key.lower()) for key in _SENSITIVE_PROVENANCE_KEYS
}


def _redact_provenance_value(value: Any) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            normalized = re.sub(r"[^a-z0-9]", "", key.lower())
            if normalized in _CANONICAL_SENSITIVE_PROVENANCE_KEYS or normalized.endswith(
                ("password", "secret", "token", "apikey", "accesskey", "privatekey")
            ):
                redacted[key] = "[redacted]"
            else:
                redacted[key] = _redact_provenance_value(item)
        return redacted
    if isinstance(value, (list, tuple)):
        return [_redact_provenance_value(item) for item in value]
    return value


def _frame_arrays_sha256(frame: pd.DataFrame) -> Optional[str]:
    """SHA-256 over a (date, symbol) frame's arrays: each index level and its codes, then each column
    in name order, each part preceded by its name and dtype. None for frames without plain numeric
    columns or a two-level index (those keep the row-hash fingerprint)."""
    index = frame.index
    if (not isinstance(index, pd.MultiIndex) or list(index.names) != ["date", "symbol"]
            or not isinstance(index.levels[0], pd.DatetimeIndex) or not frame.columns.is_unique):
        return None
    if not all(isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.number) for dtype in frame.dtypes):
        return None
    digest = hashlib.sha256()

    def part(label: str, values: np.ndarray) -> None:
        values = np.ascontiguousarray(values)
        digest.update(json.dumps([label, str(values.dtype), len(values)]).encode())
        digest.update(values.data)

    part("date", pd.DatetimeIndex(index.levels[0]).asi8)
    digest.update(json.dumps([str(value) for value in index.levels[1]]).encode())
    for name, codes in zip(index.names, index.codes):
        part(f"{name}_codes", codes)
    for name in sorted(frame.columns, key=str):
        part(str(name), frame[name].to_numpy())
    return digest.hexdigest()


def build_loaded_data_provenance(spec: RunSpec, data: pd.DataFrame) -> dict[str, Any]:
    """Build provider/query/content identity from the exact normalized run frame."""
    source = str(spec.data_source)
    options = dict(spec.engine_options or {})
    provider = (
        "flexdata" if source == "flexdata" or source.startswith("flexdata:")
        else source.split(":", 1)[0] if ":" in source
        else "local_file" if Path(source).suffix.lower() in {".csv", ".parquet", ".pq"}
        else source
    )
    try:
        # The "flexdata" provider is installed as the photondata distribution (renamed 2026-12-03).
        distribution = "photondata" if provider == "flexdata" else provider
        provider_version = importlib.metadata.version(distribution) if provider not in {"local_file", "demo_etf", "demo_intraday"} else None
    except importlib.metadata.PackageNotFoundError:
        provider_version = None
    from photontest.engine.rust import dispatch as rust_dispatch

    # Runs on the Rust core hash the loaded arrays directly (a different, cheaper fingerprint).
    arrays_hash = _frame_arrays_sha256(data) if rust_dispatch.requested(options) else None
    if arrays_hash is not None:
        schema, content_hash, normalized = "photontest.loaded-data-provenance.arrays-v1", arrays_hash, data
        columns = [str(column) for column in data.columns.sort_values()]
        dates = pd.to_datetime(_level_unique(data.index, "date"), utc=True)
    else:
        # sort_index copies even when the frame is already sorted.
        normalized = data if data.index.is_monotonic_increasing else data.sort_index()
        normalized = normalized.sort_index(axis=1)
        row_hashes = pd.util.hash_pandas_object(normalized, index=True, categorize=True).to_numpy()
        schema, content_hash = "photontest.loaded-data-provenance.v1", hashlib.sha256(row_hashes.tobytes()).hexdigest()
        columns = [str(column) for column in normalized.columns]
        dates = pd.to_datetime(normalized.index.get_level_values("date"), utc=True)
    symbols = sorted({str(value) for value in _level_unique(normalized.index, "symbol")})
    query = {
        "source": source,
        "start": spec.start_date,
        "end": spec.end_date,
        "symbols_include": options.get("symbols_include"),
        "symbols_exclude": options.get("symbols_exclude"),
        "universe": options.get("flexdata_universe", options.get("flexdata_universe_kwargs")),
        "timeframe": options.get("flexdata_timeframe", options.get("timeframe", "1d")),
        "market": options.get("flexdata_market", options.get("market")),
        "realtime": bool(options.get("flexdata_realtime", False)),
        "provider_kwargs": options.get("flexdata_kwargs", {}),
    }
    query_sha256 = hashlib.sha256(
        json.dumps(query, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    safe_query = _redact_provenance_value(query)
    return {
        "schema": schema,
        "provider": provider,
        "provider_version": provider_version,
        "query": safe_query,
        "query_sha256": query_sha256,
        "content_sha256": content_hash,
        "row_count": len(normalized),
        "columns": columns,
        "symbols": symbols,
        "symbol_mapping": options.get("symbol_mapping"),
        "coverage": {
            "first": dates.min().isoformat() if len(dates) else None,
            "last": dates.max().isoformat() if len(dates) else None,
        },
        "cache_policy": {
            "sync": (options.get("flexdata_kwargs") or {}).get("sync"),
            "realtime": bool(options.get("flexdata_realtime", False)),
            "returned_content_hashed": True,
        },
        **_dataset_provenance(data),
    }


def _dataset_provenance(data: pd.DataFrame) -> dict[str, Any]:
    """The frame's catalog-dataset binding (StoreValue, Prices:) and the bars Prices: made missing."""
    attrs = getattr(data, "attrs", None) or {}
    if not attrs.get("datasets"):
        return {}
    out: dict[str, Any] = {"datasets": dict(attrs["datasets"])}
    if attrs.get("prices_missing"):
        missing = attrs["prices_missing"]
        out["prices_missing"] = {"total": int(missing.get("total", 0)),
                                 "by_symbol": dict(missing.get("by_symbol") or {})}
    return out

def _parquet_source_keys(path):
    """Recover full-source index levels and first-date symbol order from keys only."""
    import pyarrow.parquet as parquet

    keys = parquet.read_table(path, columns=["date", "symbol"]).combine_chunks()
    date_level = pd.DatetimeIndex(pd.to_datetime(keys["date"].unique().to_pandas()),
                                  name="date").dropna().sort_values()
    # Keep pandas metadata: symbol strings and ordered/unused categories are part
    # of the index contract, even though only observed groups enter source_symbols.
    first = (keys.group_by("symbol").aggregate([("date", "min")])
             .rename_columns(["symbol", "date"])
             .replace_schema_metadata(keys.schema.metadata).to_pandas())
    symbol_level = pd.MultiIndex.from_frame(first[["symbol"]]).levels[0]
    first_index = first.set_index(["date", "symbol"]).sort_index().index
    return [date_level, symbol_level], list(map(str, first_index.get_level_values("symbol").unique()))


def load_data(spec: RunSpec, emit_progress: Callable = _noop_emit, *,
              portfolio_config: Optional[PortfolioConfig] = None,
              holdout_start: Optional[str] = None) -> pd.DataFrame:
    """Load data based on RunSpec.data_source. Supports symbol filtering via engine_options.

    ``holdout_start``: a sealed holdout, cut (``research.holdout.apply_holdout``) before the dataset binding, so
    ``StoreValue``, ``Prices:`` and ``Funding:`` reads bind and are checked on the kept bars only.
    """
    emit_progress(ProgressEvent(phase="load_data", percent=5, message="Loading data..."))
    from photontest import load_crypto_csv, load_flexdata
    from photontest.data import (
        load_csv as load_single_csv,
        load_saved_yahoo,
        normalize_ohlcv_columns,
        prepare_multiindex_data,
        stale_yahoo_note,
        yahoo_symbols,
    )
    opts = spec.engine_options or {}
    source = spec.data_source

    def _resolve_file_path(raw: str) -> Optional[str]:
        p = Path(raw).expanduser()
        if p.exists() and p.is_file():
            return str(p.resolve())
        # Try relative to CWD
        try:
            p2 = (Path.cwd() / p).resolve()
            if p2.exists() and p2.is_file():
                return str(p2)
        except Exception:
            pass
        # Try relative to repo data/ (useful for bundled examples)
        try:
            data_dir = Path(__file__).resolve().parent.parent.parent / "data"
            p3 = (data_dir / raw).resolve()
            if p3.exists() and p3.is_file():
                return str(p3)
        except Exception:
            pass
        return None

    imported_config = (portfolio_config.to_dict() if portfolio_config is not None else
                       json.loads(opts["portfolio_config_json"])
                       if opts.get("use_portfolio_config") and opts.get("portfolio_config_json") else {})
    source_metadata = imported_config.get("realtest_source") or opts.get("realtest_source") or {}
    imported_options = imported_config.get("engine_options") or {}
    authored_roll_cost = any(strategy.get("roll_cost") is not None and str(strategy["roll_cost"]).strip()
                            for strategy in imported_config.get("strategies", []))
    rate_symbol = opts.get("_risk_free_rate_symbol", (imported_config.get("engine_options") or {}).get("_risk_free_rate_symbol"))
    if rate_symbol and source.lower().startswith("flexdata"):
        raise ValueError("RiskFreeRateSym provider loading lacks pre-start rate history; supply complete CSV inputs or risk_free_rate_series")
    recipes = source_metadata.get("import_sources") or []
    yahoo = yahoo_symbols(source)
    resolved = None if yahoo else _resolve_file_path(source)
    rts_csv = bool(recipes) and (bool(yahoo) or Path(source).is_dir() or
                                Path(source).suffix.casefold() == ".csv")
    if rts_csv:
        from photontest.realtest_execution import load_import_csv
        df = load_import_csv(source, source_metadata, opts, holdout_start=holdout_start)
        df = normalize_ohlcv_columns(df, copy=False)
    elif resolved and resolved.lower().endswith(".csv"):
        emit_progress(LogEvent(message=f"Loading CSV: {resolved}"))
        imported = {}
        date_format = None
        if opts.get("use_portfolio_config") and opts.get("portfolio_config_json"):
            config = json.loads(opts["portfolio_config_json"])
            source_metadata = config.get("realtest_source") or {}
            imported = source_metadata.get("import_settings") or {}
            recipes = source_metadata.get("import_sources") or []
            if len(recipes) == 1:
                date_format = next((value for key, value in recipes[0].items()
                                    if key.casefold() == "csvdatefmt"), None)
        # Detect single-symbol vs multi-symbol CSV quickly
        try:
            head_cols = pd.read_csv(resolved, nrows=0).columns
        except Exception:
            head_cols = []
        columns = set(str(c) for c in head_cols)
        from photontest.user_frame import SYMBOL_NAMES, column_named
        if {"Date", "Symbol"}.issubset(columns) or (
            any(str(c).lower() == "time" for c in head_cols)
            and any(str(c).lower() == "symbol" for c in head_cols)
        ) or (
            date_format is not None
            and {"date", "symbol"}.issubset({str(c).lower() for c in head_cols})
        ):
            from photontest.realtest_execution import load_ohlcv_csv
            df = load_ohlcv_csv(
                resolved,
                bar_times=imported.get("bar_times") or opts.get("bar_label"),
                source_bar_size=imported.get("bar_size") or opts.get("flexdata_timeframe") or opts.get("timeframe"),
                csv_date_format=date_format,
                holdout_start=holdout_start,
            )
        elif column_named(columns, SYMBOL_NAMES) is not None:
            df = load_crypto_csv(resolved, validation_mode=opts.get("data_validation_mode") or "strict")
        else:
            single = (load_single_csv(resolved, csv_date_format=date_format)
                      if date_format is not None else load_single_csv(resolved))
            df = prepare_multiindex_data([single])
        df = normalize_ohlcv_columns(df, copy=False)
        if opts.get("flexdata_timeframe"):
            from photontest.engine.strategy_clock import _normalize_timeframe_code
            declared = _normalize_timeframe_code(opts["flexdata_timeframe"], field_name="flexdata_timeframe")
            actual = df.attrs.get("timeframe")
            if actual is not None and _normalize_timeframe_code(actual, field_name="source timeframe") != declared:
                raise ValueError("loaded CSV timeframe conflicts with declared source timeframe")
            df.attrs["timeframe"] = declared
    elif resolved and (resolved.lower().endswith(".parquet") or resolved.lower().endswith(".pq")):
        emit_progress(LogEvent(message=f"Loading Parquet: {resolved}"))
        import pyarrow
        import pyarrow.parquet as parquet

        schema = parquet.read_schema(resolved)
        metadata = schema.metadata or {}
        stored_attrs = json.loads(metadata.get(b"PANDAS_ATTRS", b"{}"))
        stored_index = json.loads(metadata.get(b"pandas", b"{}")).get("index_columns", [])
        filters = []
        # Rates need pre-start history; roll provenance/costs need full roll boundaries;
        # stock metadata/event bindings can validate or derive data outside the window.
        # Only a recipe's SymInfo/EventList files make bind_realtest_stock_data read the panel;
        # a price-only Import recipe does not.
        stock_files = any(str(key).casefold() in {"syminfo", "syminfofile", "eventlistfile"}
                          for recipe in recipes for key in recipe)
        needs_history = (rate_symbol or authored_roll_cost or "futures_roll_provenance" in stored_attrs
                         or opts.get("realtest_data_bindings") or imported_options.get("realtest_data_bindings")
                         or stock_files)
        if (not needs_history and {"date", "symbol"} <= set(schema.names)
                and "date" not in stored_index and "symbol" not in stored_index):
            date_type = schema.field("date").type
            # Strings and other date encodings still use the existing full read/conversion.
            if pyarrow.types.is_timestamp(date_type):
                for value, operator, padding in ((spec.start_date, ">=", -1), (spec.end_date, "<=", 1)):
                    if value is not None:
                        bound = pd.to_datetime(value, utc=True) + pd.Timedelta(days=padding)
                        bound = bound.tz_convert(date_type.tz) if date_type.tz else bound.tz_localize(None)
                        filters.append(("date", operator, bound.as_unit(date_type.unit)))
        def read_panel() -> pd.DataFrame:
            source_levels = None
            source_symbols = None
            fast = (_read_parquet_panel(resolved, metadata, filters)
                    if {"date", "symbol"} <= set(schema.names) else None)
            if fast is not None:
                raw_df = None
            elif filters:
                # The full key projection preserves source membership/order and unused index
                # levels without decoding or sorting the full OHLCV panel.
                source_levels, source_symbols = _parquet_source_keys(resolved)
            if fast is None:
                raw_df = pd.read_parquet(resolved, filters=filters or None)
            # Return the parquet decode buffers Arrow's allocator keeps cached (about the frame's size).
            pyarrow.default_memory_pool().release_unused()
            # Normalize to MultiIndex(date, symbol); raw_df is this function's own frame, so no copy.
            if fast is not None:
                df = fast
            elif isinstance(raw_df.index, pd.MultiIndex) and set(raw_df.index.names) >= {"date", "symbol"}:
                df = raw_df
                if not isinstance(days := df.index.levels[at := df.index.names.index("date")], pd.DatetimeIndex):
                    df.index = df.index.set_levels(pd.to_datetime(days), level=at)  # a day file comes back as date objects
            elif "date" in raw_df.columns and "symbol" in raw_df.columns:
                raw_df["date"] = pd.to_datetime(raw_df["date"])
                df = raw_df.set_index(["date", "symbol"]).sort_index()
                if source_levels is not None:
                    df.index = pd.MultiIndex(
                        levels=source_levels,
                        codes=[level.get_indexer(df.index.get_level_values(name))
                               for name, level in zip(df.index.names, source_levels)],
                        names=df.index.names,
                    )
                    df.attrs.setdefault("source_symbols", source_symbols)
            else:
                raise ValueError("Parquet must contain date+symbol columns or MultiIndex(date, symbol)")
            return normalize_ohlcv_columns(df, copy=False)  # df is this function's own frame

        # The read depends only on the file and the filters; a long-lived run worker reuses it.
        from photontest.app_services.worker import run_cache
        df = run_cache.frame("parquet", resolved, repr(filters), read_panel)
    elif source == "demo_etf":
        from photontest.data_sources.public_demo import daily_demo

        emit_progress(LogEvent(message="Loading offline synthetic ETF teaching fixture"))
        df = daily_demo(spec.start_date, spec.end_date)
    elif source == "demo_intraday":
        from photontest.data_sources.public_demo import intraday_demo

        emit_progress(LogEvent(message="Loading offline synthetic 5-minute RTH fixture"))
        df = intraday_demo(spec.start_date, spec.end_date)
    elif yahoo:
        emit_progress(LogEvent(message=f"Loading from Yahoo Finance: {yahoo}"))
        df = load_saved_yahoo(yahoo)
    elif source.startswith("binancevision:"):
        # Binance Vision daily data
        from photontest.data_sources.binance_vision import BinanceVisionProvider
        market = source.replace("binancevision:", "").lower() or "um"
        if market not in ("um", "spot"):
            raise ValueError(f"Unknown Binance Vision market: {market}. Use 'um' or 'spot'.")
        emit_progress(LogEvent(message=f"Loading from Binance Vision ({market})..."))
        provider = BinanceVisionProvider(market=market)
        # Get symbols from engine_options or use cached
        symbols_to_load = opts.get("symbols_include")
        try:
            df = provider.load(
                start_date=spec.start_date,
                end_date=spec.end_date,
                symbols=symbols_to_load,
                include_funding_rates=opts.get("include_funding_rates", imported_options.get("include_funding_rates")),
            )
            emit_progress(LogEvent(message=f"Loaded {len(df)} bars from Binance Vision cache"))
        except ValueError as e:
            # Backtests never mutate the cache; synchronization is an explicit tool action.
            raise ValueError(
                "Binance Vision cache is empty or missing the requested range.\n"
                "Use the agent/MCP tool sync_binancevision_daily(...) before running.\n"
                f"Details: {e}"
            )
    elif source == "flexdata" or source.startswith("flexdata:"):
        symbols_part = source.split(":", 1)[1].strip() if source.startswith("flexdata:") else ""
        symbols = [s.strip() for s in symbols_part.split(",") if s.strip()] if symbols_part else []
        if not symbols:
            symbols = _normalize_symbol_list(opts.get("symbols_include"))
        universe_kwargs = opts.get("flexdata_universe_kwargs")
        if universe_kwargs is not None and not isinstance(universe_kwargs, dict):
            raise ValueError("engine_options.flexdata_universe_kwargs must be a dict when provided")
        universe_spec = opts.get("flexdata_universe")
        if universe_spec is not None and not isinstance(universe_spec, (dict, str)):
            raise ValueError("engine_options.flexdata_universe must be a dict or string when provided")
        if universe_spec is not None and universe_kwargs is not None:
            raise ValueError("Provide only one of engine_options.flexdata_universe or flexdata_universe_kwargs")
        if (universe_spec is not None or universe_kwargs is not None) and symbols:
            raise ValueError(
                "Provide either symbols (data_source='flexdata:AAA,BBB' or engine_options.symbols_include) "
                "OR a flexdata universe (engine_options.flexdata_universe / flexdata_universe_kwargs), not both"
            )
        flexdata_kwargs = opts.get("flexdata_kwargs", {})
        if flexdata_kwargs is None:
            flexdata_kwargs = {}
        if not isinstance(flexdata_kwargs, dict):
            raise ValueError("engine_options.flexdata_kwargs must be a dict when provided")
        # Honour `timeframe` as a fallback, matching the other flexdata path in this file and the
        # run manifest, both of which read `flexdata_timeframe -> timeframe -> "1d"`. Reading only
        # the first key here meant `timeframe="1h"` loaded daily bars while the manifest recorded
        # hourly -- a correct content hash wrapped around a false description of the load.
        timeframe = str(
            opts.get("flexdata_timeframe") or opts.get("timeframe") or "1d"
        )
        market = opts.get("flexdata_market")
        realtime = bool(opts.get("flexdata_realtime", False))
        emit_progress(LogEvent(message=f"Loading from flexdata (symbols={len(symbols)}, realtime={realtime})"))
        stock_recipes = source_metadata.get("import_sources") or []
        if stock_recipes:
            if len(stock_recipes) != 1 or universe_spec is not None or universe_kwargs is not None:
                raise ValueError("Supplied RTS FlexData stock loading requires one explicit recipe and no implicit universe")
            from photontest.data import load_realtest_stock_recipe
            if realtime:
                raise ValueError("RTS stock recipes are read-only: realtime must be False")
            df = load_realtest_stock_recipe(
                stock_recipes[0], start=spec.start_date, end=spec.end_date,
                bindings=opts.get("realtest_data_bindings"),
                supplied_lists=source_metadata.get("ordered_include_lists") or None,
                flexdata_kwargs={"timeframe": timeframe, "market": market, **flexdata_kwargs},
            )
        elif universe_spec is not None:
            df = load_flexdata(
                universe=universe_spec,
                start=spec.start_date,
                end=spec.end_date,
                timeframe=timeframe,
                market=market,
                realtime=realtime,
                **flexdata_kwargs,
            )
        elif universe_kwargs is not None:
            df = load_flexdata(
                universe_kwargs=universe_kwargs,
                start=spec.start_date,
                end=spec.end_date,
                timeframe=timeframe,
                market=market,
                realtime=realtime,
                **flexdata_kwargs,
            )
        else:
            if not symbols:
                raise ValueError(
                    "flexdata source requires symbols (use 'flexdata:AAA,BBB' or set engine_options.symbols_include), "
                    "or provide engine_options.flexdata_universe / flexdata_universe_kwargs"
                )
            df = load_flexdata(
                symbols,
                start=spec.start_date,
                end=spec.end_date,
                timeframe=timeframe,
                market=market,
                realtime=realtime,
                **flexdata_kwargs,
            )
    else:
        if resolved:
            raise ValueError(f"Unsupported data file format: {resolved}")
        raise ValueError(f"Unknown data source: {source}")
    if not yahoo:
        for name in ("yahoo_stale", "yahoo_quoted", "yahoo_missing"):
            df.attrs.pop(name, None)  # a Yahoo frame saved to a file is a fixed dataset
    from photontest.data import bind_realtest_stock_data
    df = bind_realtest_stock_data(df, {"realtest_source": source_metadata,
                                     "engine_options": {**imported_options, **opts}})
    rate_symbol = opts.get("_risk_free_rate_symbol", imported_options.get("_risk_free_rate_symbol"))
    if rate_symbol:
        from photontest.engine.driver_accounting import bind_risk_free_rate_symbol
        df, _ = bind_risk_free_rate_symbol(df, rate_symbol, options=opts)
    # Membership belongs to the loaded source, before an analysis slice removes
    # observations. A missing fine interval must not become a Daily fallback.
    if isinstance(df.index, pd.MultiIndex) and "symbol" in df.index.names:
        if "source_symbols" not in df.attrs:
            df.attrs["source_symbols"] = list(map(str, _level_unique(df.index, "symbol")))
    # Filter date range
    if hasattr(df.index, 'get_level_values'):
        # Robust date filtering across tz-aware and tz-naive indices:
        # normalize both index dates and spec bounds into UTC timestamps for safe comparison.
        idx = df.index
        codes = None
        if isinstance(idx, pd.MultiIndex) and idx.names.count("date") == 1:
            pos = idx.names.index("date")
            if isinstance(idx.levels[pos], pd.DatetimeIndex) and idx.codes[pos].min(initial=0) >= 0:
                codes = idx.codes[pos]
        date_labels = idx.levels[pos] if codes is not None else idx.get_level_values('date')
        dates = pd.to_datetime(date_labels, errors="coerce", utc=True)
        start_dt = pd.to_datetime(spec.start_date, utc=True)
        end_dt = pd.to_datetime(spec.end_date, utc=True)
        # For date-only end_date (YYYY-MM-DD), include the full day so intraday bars
        # on that date are not dropped.
        if _is_date_only_string(spec.end_date):
            end_exclusive = end_dt + pd.Timedelta(days=1)
            mask = (dates >= start_dt) & (dates < end_exclusive)
        else:
            mask = (dates >= start_dt) & (dates <= end_dt)
        # Apply the bounds to the level once; expand its mask only if it excludes a date.
        if codes is not None and not mask.all():
            mask = mask[codes]
        filtered = df if mask.all() else df.loc[mask]
        if "futures_roll_provenance" in df.attrs or authored_roll_cost:
            from photontest.futures_identity import preserve_roll_costs_on_frame_filter
            preserve_roll_costs_on_frame_filter(df, filtered, authored=authored_roll_cost)
        df = filtered
    # Apply symbol filtering from engine_options
    symbols_include = _normalize_symbol_list(opts.get("symbols_include"))
    symbols_exclude = _normalize_symbol_list(opts.get("symbols_exclude"))
    if symbols_include or symbols_exclude:
        filtered = _filter_symbols(df, symbols_include, symbols_exclude)
        if "futures_roll_provenance" in df.attrs or authored_roll_cost:
            from photontest.futures_identity import preserve_roll_costs_on_frame_filter
            preserve_roll_costs_on_frame_filter(df, filtered, authored=authored_roll_cost)
        df = filtered
        emit_progress(LogEvent(message=f"Symbol filter applied: {len(_level_unique(df.index, 'symbol'))} symbols"))
    emit_progress(ProgressEvent(phase="load_data", percent=15, message=f"Loaded {len(df)} rows"))
    from photontest.long_history import simulated_history
    for said in filter(None, (stale_yahoo_note(df), (simulated_history(df) or {}).get("note"))):
        emit_progress(LogEvent(message=said))
    # P4 (Part B): opt-in PIT feature enrichment. Declared inputs are part of the
    # run identity, so resolution failures must abort rather than silently run a
    # different strategy input set.
    _feature_tables = opts.get("feature_tables")
    if _feature_tables and isinstance(df.index, pd.MultiIndex) and len(df) > 0:
        try:
            from photontest.data_sources.feature_provider import enrich_ohlcv_df, resolve_feature_tables
            _syms = list(pd.Index(df.index.get_level_values("symbol")).unique())
            _tables = resolve_feature_tables(_feature_tables, _syms,
                                             start=spec.start_date, end=spec.end_date)
            if _tables:
                df = enrich_ohlcv_df(df, **_tables)
                emit_progress(LogEvent(message=f"feature_tables enriched: {sorted(_tables)}"))
        except Exception as e:
            raise ValueError(f"feature_tables resolution failed: {e}") from e
    if holdout_start is not None:
        from photontest.research.holdout import apply_holdout
        df, _ = apply_holdout(df, holdout_start)
    binding = imported_config.get("datasets") or {}
    if binding.get("requests") or binding.get("cash") or binding.get("prices"):
        # The one StoreValue and Prices: binding point of every load (RTS Test, Optimize, Orders, sweeps,
        # PhotonDesk managed runs): before provenance, Funding and the cache; a frame already bound is kept.
        from photontest.data_sources.datasets import DatasetBinding, bind_frame
        options = {**imported_options, **opts}
        crypto = (source.lower().startswith("flexdata")
                  and str(options.get("flexdata_market") or "").casefold() == "crypto")
        df = bind_frame(df, DatasetBinding.from_dict(binding), options, flexdata_crypto=crypto)
    return df

def create_demo_strategy(portfolio_name: str):
    """Create a demo strategy based on portfolio name."""
    from photontest import AdvancedStrategy as PortfolioStrategy  # field-compatible modern class
    if portfolio_name == "MomentumDemo":
        return PortfolioStrategy(
            name="MomentumDemo",
            side="long",
            entry_setup="(C > ma_20) & (roc_5 > 1)",
            exit_rule="(C < ma_20) | (bars_held >= 10)",
            setup_score="roc_5",
            max_positions=3,
            qty_type="percent",
            quantity=0.25,
            slippage="0.001 * fill_price",
            indicators=['ma', 'roc']
        )
    elif portfolio_name == "MeanReversionDemo":
        return PortfolioStrategy(
            name="MeanReversionDemo",
            side="long",
            entry_setup="(rsi_14 < 30) & (C < ma_20)",
            exit_rule="(rsi_14 > 60) | (bars_held >= 5)",
            setup_score="-rsi_14",
            max_positions=3,
            qty_type="percent",
            quantity=0.25,
            slippage="0.001 * fill_price",
            indicators=['rsi', 'ma']
        )
    else:
        # Default simple strategy
        return PortfolioStrategy(
            name=portfolio_name,
            side="long",
            entry_setup="C > ma_10",
            exit_rule="C < ma_10",
            max_positions=5,
            qty_type="percent",
            quantity=0.15,
            indicators=['ma']
        )


def load_timeframe_sources(
    spec: RunSpec, emit_progress: Callable = _noop_emit,
) -> dict[str, pd.DataFrame]:
    """Resolve saved history descriptors without modifying the saved run request."""
    raw = (spec.engine_options or {}).get("tf_data")
    if raw is None:
        return {}
    clean, _, errors = sanitize_engine_options({"tf_data": raw}, fill_defaults=False)
    if errors:
        raise ValueError("Invalid timeframe source: " + "; ".join(errors))
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    resolved = {}
    for timeframe, descriptor in clean["tf_data"].items():
        options = dict(descriptor.get("options") or {})
        options.update(timeframe=timeframe, flexdata_timeframe=timeframe)
        child = RunSpec(
            portfolio_name=spec.portfolio_name,
            data_source=descriptor["data_source"],
            start_date=descriptor["start_date"],
            end_date=descriptor["end_date"],
            engine_options=options,
        )
        frame = load_data(child, emit_progress)
        actual = frame.attrs.get("timeframe")
        if actual is not None and _normalize_timeframe_code(
            actual, field_name=f"tf_data[{timeframe}].timeframe"
        ) != timeframe:
            raise ValueError(f"tf_data[{timeframe}] loaded timeframe conflicts with descriptor")
        frame.attrs["timeframe"] = timeframe
        for field in ("calendar", "timezone", "session", "bar_label", "adjustment_policy"):
            if field in options:
                existing = frame.attrs.get(field)
                requested = options[field]
                if field == "bar_label":
                    labels = {"open": "start", "start": "start", "close": "end", "end": "end"}
                    existing = labels.get(str(existing).lower(), existing)
                    requested = labels.get(str(requested).lower(), requested)
                if existing is not None and existing != requested:
                    raise ValueError(f"tf_data[{timeframe}] loaded {field} conflicts with descriptor")
                frame.attrs[field] = options[field]
        frame.attrs.setdefault("source", descriptor["data_source"])
        resolved[timeframe] = frame
    return resolved


def _build_engine_call_options(
    spec: RunSpec,
    portfolio_config: Optional[PortfolioConfig],
    strategies: List,
) -> dict:
    """Build engine options for the runtime call without leaking adapter-only keys."""
    opts = dict(spec.engine_options or {})
    engine_opts = {
        key: value
        for key, value in opts.items()
        if key not in _ADAPTER_ONLY_ENGINE_OPTION_KEYS
    }
    from photontest.python_strategy import PythonStrategy

    if not any(isinstance(strategy, PythonStrategy) for strategy in strategies):
        engine_opts.pop("dtype", None)
    if opts.get("tf_data") and opts.get("symbols_include"):
        excluded = set(_normalize_symbol_list(opts.get("symbols_exclude")))
        engine_opts["symbols_include"] = [
            symbol for symbol in _normalize_symbol_list(opts["symbols_include"])
            if symbol not in excluded
        ]
    engine_opts["engine"] = normalize_engine_name(opts.get("engine"), allow_legacy_engine=True)
    engine_opts.setdefault("shared_cash", True)
    engine_opts.setdefault("allocator_mode", DEFAULT_ALLOCATOR_MODE)
    engine_opts.setdefault("shared_indicators", True)
    engine_opts.setdefault("tweq_enabled", True)
    engine_opts["return_portfolio"] = len(strategies) > 1
    feature_tables = opts.get("feature_tables")
    if (
        isinstance(feature_tables, Mapping)
        and feature_tables.get("corporate_actions") is not None
    ):
        # The resolved corporate-actions table is the explicit source contract.
        # Bare provider columns with similar names remain formula inputs only.
        engine_opts.setdefault("corporate_action_policy", "separate_actions")

    lib = {}
    if portfolio_config and isinstance(getattr(portfolio_config, "library", None), dict):
        lib.update(dict(portfolio_config.library or {}))
    if isinstance(engine_opts.get("library"), dict):
        lib.update(dict(engine_opts.get("library") or {}))
    if lib:
        engine_opts["library"] = lib

    if portfolio_config:
        engine_opts.setdefault("account_model", portfolio_config.account_model)
        parameters = dict(getattr(portfolio_config, "parameters", None) or {})
        parameters.update(engine_opts.get("parameters") or {})
        if parameters:
            engine_opts["parameters"] = parameters
        if getattr(portfolio_config, "sessions", None):
            engine_opts.setdefault("sessions", dict(portfolio_config.sessions or {}))
        if getattr(portfolio_config, "include_lists", None):
            engine_opts.setdefault(
                "include_lists", dict(portfolio_config.include_lists or {})
            )
        portfolio_engine_options = dict(portfolio_config.engine_options or {})
        if "instrument_metadata_by_symbol" in portfolio_engine_options:
            engine_opts.setdefault(
                "instrument_metadata_by_symbol",
                portfolio_engine_options["instrument_metadata_by_symbol"],
            )

    return engine_opts


def _effective_instrument_metadata(
    data: pd.DataFrame,
    options: Mapping[str, Any],
    portfolio_config: PortfolioConfig,
) -> Mapping[str, Any] | None:
    """Keep realized economics while carrying configured delisting evidence per symbol."""
    attrs = dict(getattr(data, "attrs", {}) or {})
    realized = attrs.get("instrument_metadata_by_symbol")
    if not isinstance(realized, Mapping) or not realized:
        realized = options.get("instrument_metadata_by_symbol")
    if not realized:
        # Nobody said otherwise: stocks, in the currency their loader names, else dollars. Never futures, coins or a Currency account.
        symbols = [str(symbol) for symbol in _level_unique(data.index, "symbol")] if isinstance(data.index, pd.MultiIndex) else []
        kinds = {str(options.get(key) or "equity").lower() for key in ("asset_class", "market", "flexdata_market")}
        if (portfolio_config.account_model not in {"usd_cash_equities", "usd_margin_equities"} or options.get("currency")
                or not kinds <= {"equity", "equities", "stocks"} or "binance" in str(attrs.get("data_provenance"))
                or any(symbol.lower().endswith((".n.0", "=f")) for symbol in symbols)):
            return None
        quoted = attrs.get("symbol_currency") or {}
        realized = {symbol: {"price_currency": quoted.get(symbol) or "USD"} for symbol in symbols}
    if not isinstance(realized, Mapping):
        return None
    configured = dict(getattr(portfolio_config, "engine_options", None) or {}).get(
        "instrument_metadata_by_symbol"
    )
    if not isinstance(configured, Mapping):
        configured = {}
    effective: dict[str, Any] = {}
    for symbol, current_record in realized.items():
        if not isinstance(current_record, Mapping):
            effective[symbol] = current_record
            continue
        record = dict(current_record)
        evidence = configured.get(symbol)
        if (
            not record.get("delist_date")
            and isinstance(evidence, Mapping)
            and evidence.get("delist_date")
            and evidence.get("delisting_source")
        ):
            record["delist_date"] = evidence["delist_date"]
            record["delisting_source"] = evidence["delisting_source"]
        effective[symbol] = record
    return effective


def _validate_realized_account_contract(
    portfolio_config: PortfolioConfig,
    data: pd.DataFrame,
    options: Mapping[str, Any],
) -> str:
    """Fail before execution unless every realized symbol has named economics."""
    from photontest.account_models import (
        instrument_metadata_identity,
        validate_account_model,
    )

    raw_metadata = options.get("instrument_metadata_by_symbol") or dict(
        getattr(data, "attrs", {}) or {}
    ).get("instrument_metadata_by_symbol")
    if not isinstance(raw_metadata, Mapping) or not raw_metadata:
        raise RunResolutionError(
            'This run needs the facts of each symbol: engine_options {"instrument_metadata_by_symbol": {"ES.n.0": {"price_currency": "USD", '
            '"point_value": 50}}}, and for futures or coins their account_model and asset_class. Only plain stocks run without'
        )
    if not isinstance(data.index, pd.MultiIndex) or "symbol" not in data.index.names:
        raise RunResolutionError("Run data must expose a realized symbol index")
    symbols = tuple(
        sorted(str(value) for value in _level_unique(data.index, "symbol"))
    )
    asset_class = str(options.get("asset_class") or "equity").strip().lower()
    asset_class = {"crypto": "crypto_spot", "future": "futures"}.get(
        asset_class, asset_class
    )
    validate_account_model(
        portfolio_config.account_model,
        asset_class=asset_class,
        instrument_metadata=raw_metadata,
        required_symbols=symbols,
        declared_sides=tuple(
            str(strategy.side)
            for strategy in portfolio_config.strategies
            if not bool(getattr(strategy, "is_tracker", False))
        ),
        requested_leverage=(
            options.get("max_leverage", 1.0)
            if bool(options.get("enable_leverage", False))
            else 1.0
        ),
    )
    identity = instrument_metadata_identity(raw_metadata)
    declared = options.get("instrument_metadata_identity")
    if declared is not None and str(declared) != identity:
        raise RunResolutionError(
            "instrument_metadata_identity does not match realized instrument metadata"
        )
    return identity


def _run_backtest_advanced_fast(
    spec: RunSpec,
    data: pd.DataFrame,
    emit_progress: Callable,
    portfolio_config: Optional[PortfolioConfig],
    strategies: List,
    probe: Optional[dict],
) -> dict:
    """Run backtest using engine_advanced_fast (Step 4).
    
    Supports single-strategy initially, multi-strategy in Step 5.
    Returns normalized results compatible with the existing pipeline.
    Step 6: Includes dates and normalized trade schema.
    """
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    from photontest.python_strategy import PythonStrategy
    engine_opts = _runtime_engine_options(spec, data, portfolio_config, strategies)
    strategy_groups = {
        sc.name: sc.group
        for sc in (portfolio_config.strategies if portfolio_config else [])
        if sc.group
    }
    
    emit_progress(ProgressEvent(phase="backtest", percent=30, message=f"Running backtest ({len(strategies)} strategies)..."))
    
    # Run the advanced engine
    has_python = any(isinstance(strategy, PythonStrategy) for strategy in strategies)
    if has_python:
        from photontest.engine.python_portfolio import run_backtest_protocol

        # Product-managed Python runs fail closed. The run manager publishes a
        # terminal failure and cannot persist a partial success result.
        engine_opts["strict_protocol_errors"] = True
        engine_opts["python_worker_boundary"] = "isolated_process"
        raw_results = run_backtest_protocol(
            strategies,
            data,
            initial_capital=spec.initial_capital,
            options=engine_opts,
        )
    else:
        raw_results = run_backtest_advanced_fast(
            strategies,
            data,
            initial_capital=spec.initial_capital,
            options=engine_opts,
        )
    return normalize_engine_results(
        raw_results, spec, data, strategies, strategy_groups, probe, emit_progress
    )


def _runtime_engine_options(
    spec: RunSpec,
    data: pd.DataFrame,
    portfolio_config: Optional[PortfolioConfig],
    strategies: List,
) -> dict:
    """The engine options a product run passes for this data and config."""
    engine_opts = _build_engine_call_options(spec, portfolio_config, strategies)
    if portfolio_config is not None:
        effective_metadata = _effective_instrument_metadata(
            data, engine_opts, portfolio_config
        )
        if effective_metadata is not None:
            engine_opts["instrument_metadata_by_symbol"] = effective_metadata
        engine_opts["instrument_metadata_identity"] = _validate_realized_account_contract(
            portfolio_config, data, engine_opts
        )
    return engine_opts


def explain_backtest_entry(
    spec: RunSpec,
    data: pd.DataFrame,
    portfolio_config: PortfolioConfig,
    *,
    strategy: str,
    symbol: str,
    date: str,
) -> dict:
    """Explain one entry decision by rerunning a product run with a one-date trace (X-IDEA-01)."""
    from photontest.engine.explain import explain_entry

    if any(str(sc.strategy_type or "dsl").lower() == "python" for sc in portfolio_config.strategies):
        raise ValueError("explain supports DSL strategies only")
    strategies = build_advanced_strategies_from_config(portfolio_config)
    engine_opts = _runtime_engine_options(spec, data, portfolio_config, strategies)
    return explain_entry(
        strategies, data, spec.initial_capital, engine_opts,
        strategy=strategy, symbol=symbol, date=date,
    )


def _target_record(row: dict) -> dict | None:
    """A weight strategy's record with the data bar its row begins at: its fills count bars from the first of the data."""
    target = row.get("target")
    return {**target, "source_bar_offset": int(row.get("source_bar_offset") or 0)} if isinstance(target, dict) else target


def normalize_engine_results(
    raw_results,
    spec: RunSpec,
    data: Optional[pd.DataFrame],
    strategies: List,
    strategy_groups: dict,
    probe: Optional[dict] = None,
    emit_progress: Callable = _noop_emit,
) -> dict:
    """One result dict from engine output (a dict, or a list per strategy plus PORTFOLIO).

    ``strategies`` names the non-PORTFOLIO results in order; ``data`` supplies the
    date grid only when the results carry no ``bar_dates``.
    """
    # Step 6: Extract canonical date grid from data
    dates = []
    try:
        if hasattr(data.index, 'get_level_values'):
            raw_dates = data.index.get_level_values('date').unique().sort_values()
        else:
            raw_dates = data.index.unique().sort_values()
        dates = [d.strftime("%Y-%m-%d") if hasattr(d, 'strftime') else str(d) for d in raw_dates]
    except Exception:
        pass
    
    def _first_nonempty(*values):
        for value in values:
            if value is None:
                continue
            if isinstance(value, np.ndarray):
                if value.size == 0:
                    continue
                return value
            if isinstance(value, (list, tuple, dict, str)):
                if len(value) == 0:
                    continue
                return value
            return value

    def _sum_equity_curves(curves):
        valid_curves = []
        for curve in curves:
            if curve is None:
                continue
            if hasattr(curve, 'tolist'):
                curve = curve.tolist()
            if not curve:
                continue
            valid_curves.append(list(curve))
        if not valid_curves:
            return []
        max_len = max(len(curve) for curve in valid_curves)
        combined = [0.0] * max_len
        for curve in valid_curves:
            last = float(curve[-1])
            for idx in range(max_len):
                value = float(curve[idx]) if idx < len(curve) else last
                combined[idx] += value
        return combined

    def _sum_position_histories(raw_series: list) -> list[int]:
        histories = []
        for series in raw_series:
            if series is None:
                continue
            if isinstance(series, np.ndarray):
                values = series.tolist()
            else:
                values = list(series)
            if values:
                histories.append([int(v) for v in values])
        if not histories:
            return []
        max_len = max(len(h) for h in histories)
        combined = [0] * max_len
        for history in histories:
            last = int(history[-1]) if history else 0
            for idx in range(max_len):
                combined[idx] += int(history[idx]) if idx < len(history) else last
        return combined

    # Normalize results: engine returns list for multi-strategy, dict for single
    if isinstance(raw_results, list):
        # Multi-strategy: combine into unified result
        raw_portfolio = next((r for r in raw_results if r.get("strategy_name") == "PORTFOLIO"), None)
        raw_strats = [r for r in raw_results if r.get("strategy_name") != "PORTFOLIO"]
        result_authority = raw_portfolio if isinstance(raw_portfolio, dict) else (raw_strats[0] if raw_strats else {})
        all_trades = []
        strategy_curves = {}
        for idx, r in enumerate(raw_strats):
            if idx >= len(strategies):
                break
            strat_name = r.get("strategy_name") or strategies[idx].name
            is_tracker = bool(
                r.get("is_tracker", getattr(strategies[idx], "is_tracker", False))
            )
            for raw_trade in closed_trades(r):
                t = dict(raw_trade)
                t["strategy"] = strat_name
                t["is_tracker"] = is_tracker
                t["account_participating"] = not is_tracker
                # Step 6: Normalize trade date fields to ISO strings
                t = _normalize_trade_dates(t)
                all_trades.append(t)
            # Step 7 prep: capture per-strategy allocated equity
            eq = r.get("equity_curve_alloc_net")
            if eq is None:
                eq = r.get("equity_curve_alloc")
            if eq is None:
                eq = r.get("equity_curve")
            if eq is not None:
                strategy_curves[f"Strategy: {strat_name} [alloc]"] = (
                    eq.tolist() if hasattr(eq, 'tolist') else list(eq)
                )
        combined_from_alloc = _sum_equity_curves(
            (
                r.get("equity_curve_alloc_net")
                if r.get("equity_curve_alloc_net") is not None
                else r.get("equity_curve_alloc")
            )
            for r in raw_strats
        )
        strategy_equity_is_attribution = bool(raw_strats) and all(
            r.get("equity_curve_role") == "strategy_attribution" for r in raw_strats
        )
        combined_from_strategy_equity = (
            _sum_equity_curves(r.get("equity_curve") for r in raw_strats)
            if strategy_equity_is_attribution
            else []
        )
        # Use portfolio_equity or first strategy equity for "equity_curve"
        combined_eq = _first_nonempty(
            raw_portfolio.get("equity_curve") if isinstance(raw_portfolio, dict) else None,
            raw_strats[0].get("portfolio_equity") if raw_strats else None,
            raw_strats[0].get("portfolio_equity_curve") if raw_strats else None,
            combined_from_alloc,
            combined_from_strategy_equity,
            raw_strats[0].get("equity_curve") if len(raw_strats) == 1 else None,
            [],
        )
        if combined_eq is None:
            combined_eq = []
        if hasattr(combined_eq, 'tolist'):
            combined_eq = combined_eq.tolist()
        if len(raw_strats) > 1 and not combined_eq:
            raise ValueError(
                "Ambiguous multi-strategy equity: engine output must provide a PORTFOLIO "
                "account curve or labeled strategy attribution curves"
            )
        gross_exp = _first_nonempty(
            raw_portfolio.get("gross_exposure_frac") if isinstance(raw_portfolio, dict) else None,
            raw_strats[0].get("portfolio_gross_exposure_frac") if raw_strats else None,
        )
        net_exp = _first_nonempty(
            raw_portfolio.get("net_exposure_frac") if isinstance(raw_portfolio, dict) else None,
            raw_strats[0].get("portfolio_net_exposure_frac") if raw_strats else None,
        )
        long_exp = _first_nonempty(
            raw_portfolio.get("long_exposure_frac") if isinstance(raw_portfolio, dict) else None,
            raw_strats[0].get("portfolio_long_exposure_frac") if raw_strats else None,
        )
        short_exp = _first_nonempty(
            raw_portfolio.get("short_exposure_frac") if isinstance(raw_portfolio, dict) else None,
            raw_strats[0].get("portfolio_short_exposure_frac") if raw_strats else None,
        )
        if isinstance(raw_portfolio, dict) and "position_history" in raw_portfolio:
            combined_positions = raw_portfolio.get("position_history") or []
            if isinstance(combined_positions, np.ndarray):
                combined_positions = combined_positions.tolist()
        else:
            combined_positions = _sum_position_histories(
                [
                    r.get("position_history")
                    for idx, r in enumerate(raw_strats)
                    if idx >= len(strategies)
                    or not bool(
                        r.get(
                            "is_tracker",
                            getattr(strategies[idx], "is_tracker", False),
                        )
                    )
                ]
            )
        account_trades = None
        if isinstance(raw_portfolio, dict) and "trades" in raw_portfolio:
            account_trades = []
            for raw_trade in closed_trades(raw_portfolio):
                trade = _normalize_trade_dates(dict(raw_trade))
                trade.setdefault(
                    "strategy",
                    trade.get("strategy_name", spec.portfolio_name),
                )
                trade["is_tracker"] = False
                trade["account_participating"] = True
                account_trades.append(trade)
        
        # Step 9: Derive group-level curves by summing member strategies' curves
        group_curves = _derive_group_curves(
            strategy_curves,
            strategy_groups,
            spec.initial_capital,
        )
        strategy_curves.update(group_curves)
        
        results = {
            "equity_curve": combined_eq,
            "trades": all_trades,
            "account_trades": account_trades,
            "final_equity": (raw_portfolio.get("final_equity") if isinstance(raw_portfolio, dict) else None)
            or (raw_strats[0].get("final_equity") if raw_strats else spec.initial_capital),
            "position_history": combined_positions,
            "gross_exposure_frac": gross_exp,
            "net_exposure_frac": net_exp,
            "long_exposure_frac": long_exp,
            "short_exposure_frac": short_exp,
            "_raw_strategy_results": raw_strats,  # Keep for per-strategy data
            "_strategy_curves": strategy_curves,  # Step 7+9: per-strategy and group curves
            "dates": dates,
            # Engine metadata (may be needed for intraday metrics aggregation)
            "bar_dates": (raw_portfolio.get("bar_dates") if isinstance(raw_portfolio, dict) else None)
            or (raw_strats[0].get("bar_dates") if raw_strats else None),
            "is_intraday": (raw_strats[0].get("is_intraday") if raw_strats else None),
            "timeframe": (raw_strats[0].get("timeframe") if raw_strats else None),
            "trading_days_per_year": (raw_strats[0].get("trading_days_per_year") if raw_strats else None),
            "bars_per_session": result_authority.get("bars_per_session"),
            "session_labels": result_authority.get("session_labels"),
            "session_policy": result_authority.get("session_policy"),
            "symbol_session_policies": result_authority.get("symbol_session_policies"),
            "portfolio_session_policy": result_authority.get("portfolio_session_policy"),
            "temporal_contract": result_authority.get("temporal_contract"),
            "result_schema_version": result_authority.get("result_schema_version"),
            "account_summary": result_authority.get("account_summary"),
            "entry_signal_matches": result_authority.get("entry_signal_matches"),
            "core_path": result_authority.get("core_path"),
            "core_fallback": result_authority.get("core_fallback"),
            "symbol_data_endings": result_authority.get("symbol_data_endings"),
            "engine_warnings": result_authority.get("engine_warnings"),
            "engine_warning_details": result_authority.get("engine_warning_details"),
            "build_warnings": result_authority.get("build_warnings"),
            "build_warning_details": result_authority.get("build_warning_details"),
            "target": _target_record(result_authority),
            "pnl_attribution": result_authority.get("pnl_attribution"),
            "refused_entries": result_authority.get("refused_entries"),
            "idle_cash_interest": result_authority.get("idle_cash_interest"),
            "idle_cash_sharpe": result_authority.get("idle_cash_sharpe"),
            **{key: result_authority[key] for key in REALTEST_ACCOUNTING_KEYS if key in result_authority},
        }
    else:
        # Single strategy: use directly
        eq = raw_results.get("equity_curve", [])
        if hasattr(eq, 'tolist'):
            eq = eq.tolist()
        # Normalize trades
        trades = [_normalize_trade_dates(t) for t in map(dict, closed_trades(raw_results))]
        strat_name = strategies[0].name if strategies else "default"
        for t in trades:
            t.setdefault("strategy", strat_name)
        
        # Step 7: Capture per-strategy curve for single-strategy too
        strategy_curves = {}
        alloc_eq = raw_results.get("equity_curve_alloc_net")
        if alloc_eq is None:
            alloc_eq = raw_results.get("equity_curve_alloc")
        if alloc_eq is not None:
            if hasattr(alloc_eq, 'tolist'):
                alloc_eq = alloc_eq.tolist()
            strategy_curves[f"Strategy: {strat_name} [alloc]"] = alloc_eq
        
        results = {
            "equity_curve": eq,
            "trades": trades,
            "final_equity": raw_results.get("final_equity", spec.initial_capital),
            "position_history": raw_results.get("position_history", []),
            "gross_exposure_frac": raw_results.get("gross_exposure_frac"),
            "net_exposure_frac": raw_results.get("net_exposure_frac"),
            "long_exposure_frac": raw_results.get("long_exposure_frac"),
            "short_exposure_frac": raw_results.get("short_exposure_frac"),
            "equity_curve_alloc": raw_results.get("equity_curve_alloc"),
            "portfolio_equity": raw_results.get("portfolio_equity"),
            "_strategy_curves": strategy_curves,  # Step 7: per-strategy curve
            "dates": dates,
            # Engine metadata (may be needed for intraday metrics aggregation)
            "bar_dates": raw_results.get("bar_dates"),
            "is_intraday": raw_results.get("is_intraday"),
            "timeframe": raw_results.get("timeframe"),
            "trading_days_per_year": raw_results.get("trading_days_per_year"),
            "bars_per_session": raw_results.get("bars_per_session"),
            "session_labels": raw_results.get("session_labels"),
            "session_policy": raw_results.get("session_policy"),
            "symbol_session_policies": raw_results.get("symbol_session_policies"),
            "portfolio_session_policy": raw_results.get("portfolio_session_policy"),
            "temporal_contract": raw_results.get("temporal_contract"),
            "result_schema_version": raw_results.get("result_schema_version"),
            "account_summary": raw_results.get("account_summary"),
            "entry_signal_matches": raw_results.get("entry_signal_matches"),
            "core_path": raw_results.get("core_path"),
            "core_fallback": raw_results.get("core_fallback"),
            "symbol_data_endings": raw_results.get("symbol_data_endings"),
            "engine_warnings": raw_results.get("engine_warnings"),
            "engine_warning_details": raw_results.get("engine_warning_details"),
            "build_warnings": raw_results.get("build_warnings"),
            "build_warning_details": raw_results.get("build_warning_details"),
            "pnl_attribution": raw_results.get("pnl_attribution"),
            "refused_entries": raw_results.get("refused_entries"),
            "idle_cash_interest": raw_results.get("idle_cash_interest"),
            "idle_cash_sharpe": raw_results.get("idle_cash_sharpe"),
            "target": _target_record(raw_results),
            **{key: raw_results[key] for key in (*REALTEST_ACCOUNTING_KEYS, *PERCENT_KEYS) if key in raw_results},
        }

    authoritative_dates = results.get("bar_dates")
    if authoritative_dates is not None and len(authoritative_dates):
        is_intraday_result = bool(results.get("is_intraday"))
        results["dates"] = [
            (
                pd.Timestamp(value).isoformat()
                if is_intraday_result
                else pd.Timestamp(value).strftime("%Y-%m-%d")
            )
            for value in authoritative_dates
        ]
        for key in ("trades", "account_trades"):
            if results.get(key):
                results[key] = dated_trades(results[key], results["dates"])
    
    if probe:
        results["signal_probe"] = probe
    emit_progress(ProgressEvent(phase="backtest", percent=85, message="Backtest complete"))
    return results


def _derive_group_curves(
    strategy_curves: dict,
    strategy_groups: dict,
    initial_capital: float
) -> dict:
    """Step 9: Derive group-level equity curves by summing member strategies' curves.

    We assume per-strategy curves are normalized (each starts around some base equity).
    For each group we sum member equity curves element-wise, then re-normalize so the
    group starts at `initial_capital` (robust to per-curve starting values).
    """
    if not strategy_groups:
        return {}
    
    # Invert: group -> list of strategy names
    group_members: dict = {}
    for strat_name, group_name in strategy_groups.items():
        if group_name not in group_members:
            group_members[group_name] = []
        group_members[group_name].append(strat_name)
    
    group_curves = {}
    for group_name, members in group_members.items():
        # Find curves for member strategies
        member_curves = []
        for strat_name in members:
            key = f"Strategy: {strat_name} [alloc]"
            if key in strategy_curves:
                member_curves.append(strategy_curves[key])
        
        if not member_curves:
            continue
        
        # Sum the equity curves element-wise
        max_len = max(len(c) for c in member_curves)
        group_eq = [0.0] * max_len
        for curve in member_curves:
            if not curve:
                continue
            last = float(curve[-1])
            for i in range(max_len):
                v = float(curve[i]) if i < len(curve) else last
                group_eq[i] += v
        
        # Re-normalize group to start at initial_capital.
        base_sum = 0.0
        for curve in member_curves:
            if curve:
                base_sum += float(curve[0])
        if base_sum:
            adjustment = base_sum - float(initial_capital)
            group_eq = [v - adjustment for v in group_eq]
        
        group_curves[f"Group: {group_name} [alloc]"] = group_eq
    
    return group_curves


def _serialize_temporal_value(value: Any) -> str:
    timestamp = pd.Timestamp(value)
    if timestamp.tz is not None or any(
        (timestamp.hour, timestamp.minute, timestamp.second, timestamp.microsecond)
    ):
        return timestamp.isoformat()
    return timestamp.strftime("%Y-%m-%d")


def _normalize_trade_dates(trade: dict) -> dict:
    """Step 6: Normalize trade date fields to ISO strings."""
    for key in ('entry_date', 'exit_date'):
        if key in trade:
            val = trade[key]
            if hasattr(val, 'strftime'):
                trade[key] = _serialize_temporal_value(val)
            elif isinstance(val, (int, np.integer)):
                # Keep as index but also add _idx suffix
                trade[f"{key}_idx"] = int(val)
    return trade


def run_backtest(
    spec: RunSpec,
    data: pd.DataFrame,
    emit_progress: Callable = _noop_emit,
    portfolio_config: Optional[PortfolioConfig] = None
) -> dict:
    """Run backtest using photontest engine.
    
    Engine selection:
    - omitted or "photon" → Photon V3 (default)
    - "advanced_fast" → deprecated alias routed to Photon V3
    - retired "v1" / V1 or V0 names are refused during normalization

    Uses a resolved real portfolio, or a demo only when ``demo_portfolio=true``.
    Managed callers should resolve snapshots through ``resolve_run_portfolio`` first.
    """
    emit_progress(ProgressEvent(phase="compile", percent=20, message="Creating strategy..."))
    opts = spec.engine_options or {}
    engine = normalize_engine_name(opts.get("engine"), allow_legacy_engine=True)
    if engine == "portfolio_deprecated":
        raise ValueError(_legacy_portfolio_engine_retired_message())
    if engine not in MODERN_ENGINES:
        raise ValueError(f"Unsupported engine: {engine}")
    use_real = opts.get("use_portfolio_config", False)
    use_demo = bool(opts.get("demo_portfolio", False))
    # Load portfolio_config from engine_options if not passed directly
    if portfolio_config is None and use_real:
        config_json = opts.get("portfolio_config_json")
        if config_json:
            try:
                portfolio_config = PortfolioConfig.from_json(config_json)
                emit_progress(LogEvent(message=f"Loaded portfolio config from snapshot: {portfolio_config.name}"))
            except Exception as e:
                raise ValueError(f"Invalid portfolio_config_json: {e}") from e
        if portfolio_config is None:
            raise ValueError(
                "use_portfolio_config=true requires a valid PortfolioConfig; "
                "demo fallback is only available when use_portfolio_config=false"
            )
    
    # DSL-only portfolios stay on the proven Photon path. Registered trusted-local
    # Python strategies use the shared protocol allocator/account path.
    if portfolio_config and portfolio_config.strategies:
        has_python = any(
            str(strategy.strategy_type or "dsl").lower() == "python"
            for strategy in portfolio_config.strategies
        )
        strategies = (
            build_protocol_strategies_from_config(portfolio_config)
            if has_python
            else build_advanced_strategies_from_config(portfolio_config)
        )
        lane = "registered Python/protocol" if has_python else "Advanced"
        emit_progress(LogEvent(message=f"[REAL] {lane} engine: {len(strategies)} strategies"))
    elif use_demo:
        # Explicit demo: build from a bundled demo config.
        from photontest.app_services.domain.portfolio_config import DEMO_PORTFOLIOS
        demo_config = DEMO_PORTFOLIOS.get(spec.portfolio_name)
        if demo_config:
            portfolio_config = demo_config
            strategies = build_advanced_strategies_from_config(demo_config)
        else:
            demo_strategy = StrategyConfig(
                name=spec.portfolio_name,
                entry_setup="C > ma_20",
                exit_rule="C < ma_20",
            )
            portfolio_config = PortfolioConfig(
                name=spec.portfolio_name,
                strategies=[demo_strategy],
                engine_options={
                    "instrument_metadata_by_symbol": dict(
                        getattr(data, "attrs", {}) or {}
                    ).get("instrument_metadata_by_symbol", {})
                },
            )
            strategies = [build_advanced_strategy_from_config(demo_strategy)]
        emit_progress(LogEvent(message=f"[DEMO] Advanced engine: {strategies[0].name}"))
    else:
        raise RunResolutionError(
            "run_backtest requires a resolved PortfolioConfig; set demo_portfolio=true "
            "only for an explicit demo run"
        )
    if portfolio_config is not None and portfolio_config.realtest_source:
        # Settings Funding is a formula over the rates; this returns a new frame, so a sweep's shared panel keeps them.
        from photontest.realtest_execution import _rts_bind_funding
        data, _ = _rts_bind_funding(portfolio_config.to_dict(), data, None)
    strategy_for_probe = strategies[0]  # Use first strategy for probe

    from photontest.engine.rust import dispatch as rust_dispatch

    # Probe entry-signal match count (warn early if signal never fires). The probe prepares the strategy on the
    # Python engine (about 9 s on a large book); a run on the optional Rust core skips this diagnostic.
    if rust_dispatch.requested(getattr(spec, "engine_options", None) or {}):
        return _run_backtest_advanced_fast(spec, data, emit_progress, portfolio_config, strategies, None)
    try:
        probe = probe_entry_signal_matches(
            strategy_for_probe, data, max_dates=1500,
            engine_options=_build_engine_call_options(spec, portfolio_config, strategies),
        )
        # A target strategy has no entry signal: zero matches say nothing there.
        probe_is_target = (
            str(getattr(portfolio_config.strategies[0], "position_mode", "") or "").lower() == "target"
            if portfolio_config is not None and portfolio_config.strategies
            else False
        )
        if probe.get("entry_matches", 0) == 0 and probe.get("total_bars", 0) > 0 and not probe_is_target:
            emit_progress(LogEvent(
                level="warning",
                message=(
                    "Entry signal matched 0 bars on sampled data "
                    f"({probe.get('total_bars')} bars). Risk: 0 trades. "
                    "Check indicator naming/availability and thresholds."
                ),
            ))
    except Exception:
        probe = None
    
    return _run_backtest_advanced_fast(spec, data, emit_progress, portfolio_config, strategies, probe)

def calculate_strategy_metrics(
    strat_res: dict, initial_capital: float
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Metrics for one strategy's allocated equity and trades.

    The one per-strategy metric path: the run path calls it for each strategy,
    and PhotonDesk calls it on a date window of the stored strategy curve.
    Returns the alias-normalized metrics and their exceptional-value states.
    """
    strat_trades = strat_res.get("trades") or []
    sm = calculate_metrics_safe(strat_res, initial_capital=initial_capital)
    clean_sm = {}
    for k, v in sm.items():
        if isinstance(v, (np.integer, np.floating)):
            clean_sm[k] = float(v)
        elif isinstance(v, (int, float, str, bool)):
            clean_sm[k] = v
        else:
            clean_sm[k] = str(v)
    clean_sm, clean_sm_states = normalize_metric_values(
        clean_sm,
        trade_pnls=[trade.get("pnl") for trade in strat_trades],
    )
    # Add trade-derived fields MetricsCalculator doesn't expose directly
    if strat_trades:
        bars = [t.get('bars_held', 0) for t in strat_trades if t.get('bars_held')]
        if bars:
            clean_sm["AvgBarsHeld"] = float(np.mean(bars))
        clean_sm["Winners"] = len([t for t in strat_trades if t.get('pnl', 0) > 0])
        clean_sm["Losers"] = len([t for t in strat_trades if t.get('pnl', 0) < 0])
    return normalize_metric_aliases(clean_sm), clean_sm_states


def calculate_metrics_safe(results: dict, emit_progress: Callable = _noop_emit, initial_capital: float = 100000) -> dict:
    """Calculate comprehensive metrics from backtest results using MetricsCalculator."""
    emit_progress(ProgressEvent(phase="metrics", percent=88, message="Calculating metrics..."))
    try:
        from photontest.metrics.calculator import (
            PERCENT_KEYS, REALTEST_ACCOUNTING_KEYS, MetricsCalculator,
        )
        # Ensure required fields
        results_for_calc = {
            'equity_curve': results.get('equity_curve', [initial_capital]),
            'initial_capital': results.get('initial_capital', initial_capital),
            'final_equity': results.get('final_equity', initial_capital),
            'trades': (
                results.get('account_trades')
                if results.get('account_trades') is not None
                else results.get('trades', [])
            ),
            'position_history': results.get('position_history', []),
            # Preserve intraday aggregation + engine-emitted series when present
            'is_intraday': results.get('is_intraday'),
            'bar_dates': results.get('bar_dates'),
            'bars_per_session': results.get('bars_per_session'),
            'session_labels': results.get('session_labels'),
            'session_policy': results.get('session_policy'),
            'symbol_session_policies': results.get('symbol_session_policies'),
            'portfolio_session_policy': results.get('portfolio_session_policy'),
            'trading_days_per_year': results.get('trading_days_per_year'),
            'gross_exposure_frac': results.get('gross_exposure_frac'),
            'net_exposure_frac': results.get('net_exposure_frac'),
            'long_exposure_frac': results.get('long_exposure_frac'),
            'short_exposure_frac': results.get('short_exposure_frac'),
            **{key: results[key] for key in (*REALTEST_ACCOUNTING_KEYS, *PERCENT_KEYS) if results.get(key) is not None},
        }
        timeframe = str(results.get("timeframe") or "").strip().lower()
        explicit_ppy = results.get("annualization_periods_per_year")
        if timeframe and timeframe != "1d" and not results.get("is_intraday") and explicit_ppy is None:
            raise RunResolutionError(
                f"Annualization for timeframe {timeframe!r} requires annualization_periods_per_year"
            )
        # None: MetricsCalculator annualizes on the data's calendar (365 when it trades on weekends).
        calc = MetricsCalculator(results_for_calc, periods_per_year=explicit_ppy)
        all_metrics = calc.calculate_all()
        
        # Store ALL metrics with consistent naming
        net_profit = all_metrics.get("NetProfit", 0)
        metric_trades = (
            results.get("account_trades")
            if results.get("account_trades") is not None
            else results.get("trades", [])
        )
        formatted = {
            # Basic Performance
            "NetProfit": net_profit,
            "TotalReturnPct": (calc.growth[-1] - 1) * 100 if initial_capital > 0 else 0,
            "CAGR": all_metrics.get("ROR", 0),
            "ROR": all_metrics.get("ROR", 0),
            "ROR_1y": all_metrics.get("ROR_1y", 0),
            "MaxDD": all_metrics.get("MaxDD", 0),
            "MaxDD_1y": all_metrics.get("MaxDD_1y", 0),
            "MAR": all_metrics.get("MAR", 0),
            "MAR_1y": all_metrics.get("MAR_1y", 0),
            
            # Risk Metrics
            "Volatility": all_metrics.get("Volatility", 0),
            "Volatility_1Y": all_metrics.get("Volatility_1Y", 0),
            "Sharpe": all_metrics.get("Sharpe", 0),
            "Sharpe_1y": all_metrics.get("Sharpe_1y", 0),
            "Sortino": all_metrics.get("Sortino", 0),
            "Sortino_1y": all_metrics.get("Sortino_1y", 0),
            "VaR99": all_metrics.get("VaR99", 0),
            "VaR99_1Y": all_metrics.get("VaR99_1Y", 0),
            "Skew": all_metrics.get("Skew", 0),
            "UlcerIndex": all_metrics.get("_UlcerIndex_Overall", 0),
            "RorToUlcerIndex": all_metrics.get("RorToUlcerIndex", 0),
            "RorToUlcerIndex_1y": all_metrics.get("RorToUlcerIndex_1y", 0),
            
            # Advanced Metrics
            # Calmar and MAR are one canonical full-run definition here. The
            # historical 3-year variant remains internal to AdvancedMetrics.
            "Calmar": all_metrics.get("MAR", 0),
            "KRatio1996": all_metrics.get("KRatio1996", 0),
            "KRatio2003": all_metrics.get("KRatio2003", 0),
            "KRatio": all_metrics.get("KRatio2013", 0),
            "R2": all_metrics.get("R2", 0),
            "BurkeRatio": all_metrics.get("BurkeRatio", 0),
            
            # Exposure Metrics
            "AvgExposure": all_metrics.get("AvgExp", 0),
            "AvgExposure_1y": all_metrics.get("AvgExp_1y", 0),
            "MaxExposure": all_metrics.get("MaxExp", 0),
            
            # Trade Metrics
            "Trades": all_metrics.get(
                "Trades", all_metrics.get("Exits", len(metric_trades))
            ),
            "Trades_per_year": all_metrics.get("Trades_per_year", 0),
            "PctWins": all_metrics.get("PctWins", 0),
            "Expectancy": all_metrics.get("Expectancy", 0),
            "Expectancy_1Y": all_metrics.get("Expectancy_1Y", 0),
            "AvgWin": all_metrics.get("AvgWin", 0),
            "AvgLoss": all_metrics.get("AvgLoss", 0),
            "WinLen": all_metrics.get("WinLen", 0),
            "LossLen": all_metrics.get("LossLen", 0),
            "ProfitFactor": all_metrics.get("ProfitFactor", 0),
            "TharpSQN": all_metrics.get("TharpSQN", 0),
            "MAE": all_metrics.get("MAE", 0),
            "MFE": all_metrics.get("MFE", 0),
            
            # Meta
            "Periods": all_metrics.get("Periods", 0),
            "PeriodsPerYear": all_metrics.get("PeriodsPerYear"),
            "Final Equity": results.get('final_equity', initial_capital),
            "Initial Capital": initial_capital,
            **({"Interest": results["idle_cash_interest"], "SharpeAboveInterest": results["idle_cash_sharpe"]} if results.get("idle_cash_interest") is not None else {}),
        }
        return formatted
    except RunResolutionError:
        raise
    except Exception as e:
        emit_progress(LogEvent(level="warning", message=f"Full metrics calculation failed: {e}"))
        # Return basic metrics as fallback
        equity = results.get('equity_curve', [])
        fallback_trades = (
            results.get("account_trades")
            if results.get("account_trades") is not None
            else results.get("trades", [])
        )
        wins = sum(float(trade.get("pnl") or 0.0) > 0.0 for trade in fallback_trades)
        if len(equity) > 1:
            total_return = (equity[-1] / equity[0] - 1) if equity[0] != 0 else 0
        else:
            total_return = 0
        return {
            "TotalReturnPct": total_return * 100,
            "Final Equity": results.get('final_equity', initial_capital),
            "Trades": len(fallback_trades),
            "PctWins": wins / len(fallback_trades) if fallback_trades else float('nan'),
        }

def _finite_or_none(value):
    """Non-finite floats become None so the result stays strict JSON."""
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_or_none(item) for item in value]
    return value


def convert_to_result_model(
    run_id: str,
    spec: RunSpec,
    results: dict,
    metrics: dict,
    emit_progress: Callable = _noop_emit
) -> ResultModel:
    """Convert photontest results to canonical ResultModel.
    
    Step 6/7: Includes per-strategy curves when available, standardized dates.
    """
    emit_progress(ProgressEvent(phase="persist", percent=95, message="Preparing results..."))
    def _align_curve(curve: list, n: int) -> list:
        if not curve or n <= 0:
            return curve
        if len(curve) == n:
            return curve
        if len(curve) > n:
            return curve[:n]
        last = curve[-1]
        return curve + [last] * (n - len(curve))
    # Extract equity curve
    equity_curve = results.get('equity_curve', [])
    if isinstance(equity_curve, np.ndarray):
        equity_curve = equity_curve.tolist()
    # Build dates (if available from results, otherwise generate)
    dates = results.get('dates', [])
    if not dates and equity_curve:
        # Generate placeholder dates
        from datetime import datetime, timedelta
        start = datetime.strptime(spec.start_date, "%Y-%m-%d")
        dates = [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(len(equity_curve))]
    elif hasattr(dates, 'tolist'):
        dates = [
            _serialize_temporal_value(d) if hasattr(d, "strftime") else str(d)
            for d in dates
        ]
    target_len = len(dates) if isinstance(dates, list) else 0
    raw_strategy_results = results.get('_raw_strategy_results', [])
    
    # Step 6/7: Build equity_curves dict with Combined + per-strategy curves
    equity_curves = {"Combined": _align_curve(equity_curve, target_len)}
    drawdowns_dict = {}
    
    # Add per-strategy curves if available (Step 7)
    strategy_curves = results.get('_strategy_curves', {})
    for series_name, curve in strategy_curves.items():
        if isinstance(curve, np.ndarray):
            curve = curve.tolist()
        equity_curves[series_name] = _align_curve(curve, target_len)
    # Money no strategy owns: its value per bar, kept apart from the curves.
    leftover_cash = equity_curves.pop(f"Strategy: {LEFTOVER_CASH} [alloc]", None)

    allocated = [
        curve
        for name, curve in equity_curves.items()
        if name.startswith("Strategy: ") and name.endswith(" [alloc]") and curve
    ] + ([leftover_cash] if leftover_cash else [])
    equity_reconciliation = None
    combined = equity_curves["Combined"]
    if combined and allocated and all(len(curve) == len(combined) for curve in allocated):
        combined_change = np.asarray(combined, dtype=float) - float(combined[0])
        strategy_change = sum(
            np.asarray(curve, dtype=float) - float(curve[0]) for curve in allocated
        )
        residual = combined_change - strategy_change
        equity_reconciliation = {
            "basis": "combined_change_minus_allocated_strategy_changes",
            "residual": residual.tolist(),
            "final_residual": float(residual[-1]),
            "max_abs_residual": float(np.max(np.abs(residual))),
        }
    
    # What each strategy's percentages are measured on, for the later readers of a stored run
    rows = {f"Strategy: {r['strategy_name']} [alloc]": r for r in raw_strategy_results
            if result_row_kind(r) != "leftover_cash"}
    rows = rows or dict.fromkeys(strategy_curves, results)  # one strategy: the run's own row
    strategy_percent = {name: {key: r[key] for key in (*PERCENT_KEYS, *REALTEST_ACCOUNTING_KEYS) if r.get(key) is not None}
                        for name, r in rows.items()}

    # The fall of each curve on the money its percentages are of
    series = {"dates": dates, "curves": equity_curves, "strategy_percent": strategy_percent,
              "realtest_accounting": {key: results[key] for key in REALTEST_ACCOUNTING_KEYS if results.get(key) is not None}}
    for curve_name, curve in equity_curves.items():
        table = bar_table(stored_row(series, curve_name)) if curve else None
        drawdowns_dict[curve_name] = [] if table is None else (table["drawdown_pct"] / 100.0).tolist()
    
    # Convert trades (Step 6: ensure strategy tag and ISO dates)
    trades = results.get('trades', [])
    trades_list = []
    for t in trades:
        trade_dict = {}
        for k, v in t.items():
            if isinstance(v, (np.integer, np.floating)):
                trade_dict[k] = float(v)
            elif isinstance(v, np.ndarray):
                trade_dict[k] = v.tolist()
            elif hasattr(v, 'strftime'):
                trade_dict[k] = _serialize_temporal_value(v)
            else:
                trade_dict[k] = v
        # Ensure strategy tag exists
        trade_dict.setdefault("strategy", trade_dict.get("strategy_name", spec.portfolio_name))
        trade_dict.update(trade_facts(trade_dict))
        trades_list.append(trade_dict)

    # Optional: order history (advanced engines)
    def _jsonify(v):
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
        if isinstance(v, np.ndarray):
            return [_jsonify(item) for item in v.tolist()]
        if hasattr(v, "strftime"):
            return _serialize_temporal_value(v)
        if isinstance(v, dict):
            return {str(k): _jsonify(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return [_jsonify(x) for x in v]
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        return str(v)
    order_history_raw = results.get("order_history")
    order_history_list = None
    if isinstance(order_history_raw, list) and order_history_raw:
        out = []
        for ev in order_history_raw:
            if isinstance(ev, dict):
                out.append({k: _jsonify(v) for k, v in ev.items()})
            else:
                out.append({"event": _jsonify(ev)})
        order_history_list = out

    def _compact_selector_snapshot(snapshot: Any) -> dict[str, Any] | None:
        if not isinstance(snapshot, dict):
            return None
        compact = {
            str(key): _jsonify(value)
            for key, value in snapshot.items()
            if key != "artifacts"
        }
        artifacts = snapshot.get("artifacts")
        if isinstance(artifacts, list):
            compact.setdefault("artifact_count", len(artifacts))
            compact["artifacts_available"] = True
        return compact

    selector_summaries: list[dict[str, Any]] = []
    seen_selector_keys: set[tuple[str, str]] = set()

    def _append_selector_summary(strategy_name: str, payload: dict[str, Any]) -> None:
        scope_id = payload.get("selector_scope_id")
        snapshot = _compact_selector_snapshot(payload.get("selector_snapshot"))
        if scope_id in (None, "") or snapshot is None:
            return
        key = (str(strategy_name), str(scope_id))
        if key in seen_selector_keys:
            return
        seen_selector_keys.add(key)
        selector_summaries.append(
            {
                "strategy_name": str(strategy_name),
                "selector_scope_id": str(scope_id),
                "selector_snapshot": snapshot,
            }
        )

    top_level_strategy_name = str(results.get("strategy_name") or spec.portfolio_name)
    _append_selector_summary(top_level_strategy_name, results)
    for raw_strategy_result in raw_strategy_results:
        if not isinstance(raw_strategy_result, dict):
            continue
        strategy_name = str(raw_strategy_result.get("strategy_name") or spec.portfolio_name)
        _append_selector_summary(strategy_name, raw_strategy_result)
    
    # Clean metrics (ensure JSON-serializable)
    clean_metrics = {}
    for k, v in metrics.items():
        if isinstance(v, (np.integer, np.floating)):
            clean_metrics[k] = float(v)
        elif isinstance(v, (int, float, str, bool)):
            clean_metrics[k] = v
        else:
            clean_metrics[k] = str(v)
    clean_metrics, metric_states = normalize_metric_values(
        clean_metrics,
        trade_pnls=[
            trade.get("pnl")
            for trade in (
                results.get("account_trades")
                if results.get("account_trades") is not None
                else trades_list
            )
        ],
    )
    # Step 14: Build positions_count dict with Combined + per-strategy
    positions_present = 'position_history' in results and results.get('position_history') is not None
    positions = results.get('position_history', [])
    if isinstance(positions, np.ndarray):
        positions = positions.tolist()
    positions_dict = {}
    if positions_present and not positions and target_len:
        positions_dict["Combined"] = [0] * target_len
    elif positions:
        positions_dict["Combined"] = _align_curve(positions, target_len) if target_len else positions
    # Extract per-strategy positions from raw results
    for r in raw_strategy_results:
        strat_name = r.get('strategy_name')
        strat_positions = r.get('position_history', [])
        if strat_name and strat_positions is not None and strat_name != 'PORTFOLIO':
            if isinstance(strat_positions, np.ndarray):
                strat_positions = strat_positions.tolist()
            if strat_positions:
                positions_dict[f"Strategy: {strat_name} [alloc]"] = _align_curve(strat_positions, target_len) if target_len else strat_positions

    # Exposure series (fractions, aligned to equity_dates)
    exposure_dict = {}
    gross = results.get("gross_exposure_frac")
    net = results.get("net_exposure_frac")
    if isinstance(gross, np.ndarray) and gross.size > 0:
        g = gross.tolist()
        exposure_dict["Combined"] = _align_curve(g, target_len) if target_len else g
    elif isinstance(gross, list) and gross:
        exposure_dict["Combined"] = _align_curve(list(gross), target_len) if target_len else list(gross)
    if isinstance(net, np.ndarray) and net.size > 0:
        n = net.tolist()
        exposure_dict["Combined_net"] = _align_curve(n, target_len) if target_len else n
    elif isinstance(net, list) and net:
        exposure_dict["Combined_net"] = _align_curve(list(net), target_len) if target_len else list(net)
    for r in raw_strategy_results:
        strat_name = r.get('strategy_name')
        strat_gross = r.get('gross_exposure_frac')
        if strat_name and strat_name != 'PORTFOLIO' and strat_gross is not None and len(strat_gross):
            strat_gross = list(np.asarray(strat_gross, dtype=float))
            exposure_dict[f"Strategy: {strat_name} [alloc]"] = _align_curve(strat_gross, target_len) if target_len else strat_gross
    
    # Compute per-strategy metrics from raw engine results
    per_strategy_metrics = []
    strategy_metric_states = []
    for r in raw_strategy_results:
        strat_name = r.get('strategy_name')
        if not strat_name or strat_name == 'PORTFOLIO':
            continue
        strat_eq = r.get('equity_curve_alloc_net')
        if strat_eq is None:
            strat_eq = r.get('equity_curve_alloc')
        if strat_eq is None:
            strat_eq = r.get('equity_curve', [])
        if hasattr(strat_eq, 'tolist'):
            strat_eq = strat_eq.tolist()
        strat_init = float(r.get('initial_capital', spec.initial_capital))
        if result_row_kind(r) == "leftover_cash":  # money, not a strategy: no ratios
            per_strategy_metrics.append({"name": strat_name, "NetProfit": float(strat_eq[-1]) - strat_init})
            continue
        strat_trades = [
            t for t in trades_list
            if t.get('strategy_name', t.get('strategy')) == strat_name
        ]
        tracker = {"is_tracker": True} if result_row_kind(r) == "tracker" else {}
        try:
            strat_res = {
                'equity_curve': list(strat_eq),
                'initial_capital': strat_init,
                'final_equity': float(strat_eq[-1]) if strat_eq else strat_init,
                'trades': strat_trades,
                'position_history': r.get('position_history', []),
                **strategy_percent[f"Strategy: {strat_name} [alloc]"],
                **{key: r.get(key) for key in (
                    'gross_exposure_frac', 'net_exposure_frac',
                    'long_exposure_frac', 'short_exposure_frac')},
                'is_intraday': results.get('is_intraday'),
                'bar_dates': results.get('bar_dates'),
                'bars_per_session': results.get('bars_per_session'),
                'session_labels': results.get('session_labels'),
                'session_policy': results.get('session_policy'),
                'symbol_session_policies': results.get('symbol_session_policies'),
                'portfolio_session_policy': results.get('portfolio_session_policy'),
                'timeframe': results.get('timeframe'),
                'trading_days_per_year': results.get('trading_days_per_year'),
            }
            clean_sm, clean_sm_states = calculate_strategy_metrics(strat_res, strat_init)
            per_strategy_metrics.append({"name": strat_name, **tracker, **clean_sm})
            if clean_sm_states:
                strategy_metric_states.append({"name": strat_name, "states": clean_sm_states})
        except Exception:
            per_strategy_metrics.append({"name": strat_name, **tracker, "Trades": len(strat_trades)})
    if not per_strategy_metrics:
        only = next(iter(strategy_curves), "").removeprefix("Strategy: ").removesuffix(" [alloc]")
        per_strategy_metrics = [{"name": only or spec.portfolio_name, **normalize_metric_aliases(clean_metrics)}]

    return ResultModel(
        run_id=run_id,
        portfolio_metrics=clean_metrics,
        strategy_metrics=per_strategy_metrics,
        equity_curves=_finite_or_none(equity_curves),
        strategy_percent=_finite_or_none(strategy_percent),
        leftover_cash=_finite_or_none(leftover_cash),
        equity_dates=dates,
        drawdowns=_finite_or_none(drawdowns_dict),
        trades=_finite_or_none(trades_list),
        positions_count=positions_dict if positions_dict else None,
        exposure=_finite_or_none(exposure_dict) if exposure_dict else None,
        order_history=order_history_list,
        selector_summaries=selector_summaries if selector_summaries else None,
        input_manifest=dict((spec.data_provenance or {}).get("input_manifest") or {}) or None,
        resolved_portfolio=(
            dict((spec.data_provenance or {}).get("resolved_portfolio") or {}) or None
        ),
        run_identity=(
            dict((spec.data_provenance or {}).get("run_identity") or {}) or None
        ),
        equity_reconciliation=equity_reconciliation,
        metric_definitions_version=METRIC_DEFINITIONS_VERSION,
        account_model=(
            str((spec.data_provenance or {}).get("account_model"))
            if (spec.data_provenance or {}).get("account_model") is not None
            else None
        ),
        result_schema_version=results.get("result_schema_version"),
        pnl_attribution=results.get("pnl_attribution"),
        refused_entries=results.get("refused_entries"),
        realtest_accounting=_finite_or_none(series["realtest_accounting"]) or None,
        account_summary=(
            dict(results.get("account_summary"))
            if isinstance(results.get("account_summary"), dict)
            else None
        ),
        temporal_contract=(
            dict(results.get("temporal_contract"))
            if isinstance(results.get("temporal_contract"), dict)
            else None
        ),
        session_labels=(
            [int(value) for value in results.get("session_labels")]
            if results.get("session_labels") is not None
            else None
        ),
        session_policy=(
            dict(results.get("session_policy"))
            if isinstance(results.get("session_policy"), dict)
            else None
        ),
        metric_states=metric_states or None,
        strategy_metric_states=strategy_metric_states or None,
        entry_signal_matches=(
            int(results["entry_signal_matches"])
            if results.get("entry_signal_matches") is not None
            else None
        ),
        core_path=results.get("core_path"),
        core_fallback=_jsonify(results.get("core_fallback")) if results.get("core_fallback") else None,
        symbol_data_endings=(
            [_jsonify(item) for item in results["symbol_data_endings"]]
            if results.get("symbol_data_endings") is not None
            else None
        ),
        engine_warnings=(
            [str(item) for item in results["engine_warnings"]]
            if results.get("engine_warnings") is not None
            else None
        ),
        engine_warning_details=(
            [_jsonify(item) for item in results["engine_warning_details"]]
            if results.get("engine_warning_details") is not None
            else None
        ),
        build_warnings=(
            [str(item) for item in results["build_warnings"]]
            if results.get("build_warnings") is not None
            else None
        ),
        build_warning_details=(
            [_jsonify(item) for item in results["build_warning_details"]]
            if results.get("build_warning_details") is not None
            else None
        ),
        target=(
            _finite_or_none(_jsonify(results.get("target")))
            if isinstance(results.get("target"), dict)
            else None
        ),
    )

def compute_benchmark_equity(
    benchmark_source: str,
    dates: List[str],
    initial_capital: float = 100000.0,
    emit_progress: Callable = _noop_emit,
    *,
    session_labels: Optional[List[Any]] = None,
    is_intraday: Optional[bool] = None,
    bars_per_session: Optional[int] = None,
    session_policy: Optional[dict[str, Any]] = None,
    trading_days_per_year: int = 252,
) -> Optional[dict]:
    """Compute a causally projected adjusted-price reference curve.
    
    Args:
        benchmark_source: Format "yfinance:SPY" or just "SPY" (assumes yfinance)
        dates: List of ISO date strings for the equity grid
        initial_capital: Starting capital for normalization
    
    Returns:
        dict with 'equity' (list[float]) and 'ticker' (str), or None on failure
    """
    if not benchmark_source or not dates:
        return None
    try:
        # Parse benchmark source
        if ':' in benchmark_source:
            provider, ticker = benchmark_source.split(':', 1)
        else:
            provider, ticker = 'yfinance', benchmark_source
        
        if provider.lower() != 'yfinance':
            emit_progress(LogEvent(level="warning", message=f"Benchmark: only yfinance supported, got {provider}"))
            return {
                "status": "unavailable",
                "ticker": ticker,
                "diagnostic": f"unsupported benchmark provider: {provider}",
            }
        
        import yfinance as yf
        from datetime import timedelta
        
        # Fetch benchmark data for the date range (with some buffer)
        start_dt = pd.Timestamp(dates[0]).tz_localize(None) - timedelta(days=5)
        end_dt = pd.Timestamp(dates[-1]).tz_localize(None) + timedelta(days=6)
        
        emit_progress(LogEvent(message=f"Fetching benchmark: {ticker} from yfinance"))
        df = yf.download(
            ticker,
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
        
        if df.empty:
            emit_progress(LogEvent(level="warning", message=f"Benchmark {ticker}: no data returned"))
            return {
                "status": "unavailable",
                "ticker": ticker,
                "diagnostic": "benchmark provider returned no data",
            }
        
        close = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        reference_dates = [pd.Timestamp(value) for value in close.index]
        reference_prices = [float(value) for value in close.to_numpy().reshape(-1)]
        if not reference_prices:
            emit_progress(LogEvent(level="warning", message=f"Benchmark {ticker}: no overlapping dates"))
            return {
                "status": "unavailable",
                "ticker": ticker,
                "diagnostic": "benchmark data has no usable prices",
            }

        from photontest.metrics.benchmark import project_reference_to_chart

        strategy_result = {
            "equity_curve": [1.0] * len(dates),
            "bar_dates": list(dates),
            "dates": list(dates),
            "is_intraday": is_intraday,
            "timeframe": "intraday" if is_intraday else "1d",
            "bars_per_session": bars_per_session,
            "session_labels": session_labels,
            "session_policy": session_policy,
            "trading_days_per_year": int(trading_days_per_year),
        }
        reference_result = {
            "equity_curve": reference_prices,
            "bar_dates": reference_dates,
            "is_intraday": False,
            "timeframe": "1d",
            "trading_days_per_year": int(trading_days_per_year),
        }
        equity = project_reference_to_chart(
            strategy_result,
            reference_result,
            initial_capital=initial_capital,
        )
        if not any(np.isfinite(value) for value in equity):
            emit_progress(LogEvent(level="warning", message=f"Benchmark {ticker}: no overlapping dates"))
            return {
                "status": "unavailable",
                "ticker": ticker,
                "diagnostic": "benchmark data does not overlap the reporting interval",
            }
        return {
            "equity": equity,
            "ticker": ticker,
            "reference_dates": [value.isoformat() for value in reference_dates],
            "reference_prices": reference_prices,
            "return_basis": "adjusted_price_return",
        }
    except Exception as e:
        emit_progress(LogEvent(level="warning", message=f"Benchmark computation failed: {e}"))
        return {
            "status": "unavailable",
            "ticker": ticker if "ticker" in locals() else str(benchmark_source),
            "diagnostic": f"benchmark computation failed: {e}",
        }


@ordinary_page_advice()
def run_full_backtest(
    run_id: str,
    spec: RunSpec,
    emit_progress: Callable = _noop_emit,
    artifact_path: Optional[str] = None,
) -> ResultModel:
    """Run complete backtest pipeline: load -> run -> metrics -> convert.
    Automatically loads PortfolioConfig and uses real strategies when enabled.
    Step 10: Also computes benchmark if benchmark_source is specified.
    
    Args:
        run_id: Unique run identifier
        spec: Run specification
        emit_progress: Callback for progress/log events
        artifact_path: Path to artifact directory (needed for file-based portfolio configs)
    """
    emit_progress(ProgressEvent(phase="load_data", percent=0, message="Starting..."))
    emit_progress(LogEvent(message=f"Portfolio: {spec.portfolio_name}"))
    emit_progress(LogEvent(message=f"Period: {spec.start_date} to {spec.end_date}"))
    from photontest.engine.rust.dispatch import with_backtest_default
    spec.engine_options = with_backtest_default(spec.engine_options)
    opts = dict(spec.engine_options or {})
    declared_run = resolve_run_identity(
        spec,
        artifact_root=Path(artifact_path) if artifact_path is not None else None,
    )
    resolved = declared_run.portfolio
    portfolio_config = resolved.config
    diag = validate_portfolio_config(portfolio_config, engine=opts.get("engine", "photon"))
    if not diag["valid"]:
        raise RunResolutionError("Invalid PortfolioConfig:\n" + "\n".join(diag["errors"]))
    # Custom-column notes wait for the data: only identifiers it lacks are reported.
    column_notes = [w for w in diag["warnings"] if is_custom_column_note(w)]
    for warning in (*resolved.warnings, *diag["warnings"]):
        if not is_custom_column_note(warning):
            emit_progress(LogEvent(level="warning", message=str(warning)))
    emit_progress(
        LogEvent(
            message=(
                f"PortfolioConfig resolved from {resolved.source}: "
                f"{len(portfolio_config.strategies)} strategies "
                f"(sha256:{resolved.config_hash})"
            )
        )
    )
    spec.data_provenance = {
        **dict(spec.data_provenance or {}),
        "resolved_portfolio": {
            "source": resolved.source,
            "config_hash": resolved.config_hash,
            "canonical_json": resolved.canonical_json,
        },
        "account_model": portfolio_config.account_model,
        "run_identity": {
            "schema_version": "photontest.run-identity.v1",
            "declared_hash": declared_run.run_hash,
        },
    }
    # Load data
    data = load_data(spec, emit_progress, portfolio_config=portfolio_config)
    for warning in drop_known_column_notes(column_notes, getattr(data, "columns", [])):
        emit_progress(LogEvent(level="warning", message=str(warning)))
    timeframe_sources = load_timeframe_sources(spec, emit_progress)
    timeframe_metadata = build_timeframe_source_metadata({"tf_data": timeframe_sources})
    account_options = dict(opts)
    portfolio_engine_options = dict(portfolio_config.engine_options or {})
    if "instrument_metadata_by_symbol" in portfolio_engine_options:
        account_options.setdefault(
            "instrument_metadata_by_symbol",
            portfolio_engine_options["instrument_metadata_by_symbol"],
        )
    effective_instrument_metadata = _effective_instrument_metadata(
        data, account_options, portfolio_config
    )
    if effective_instrument_metadata is not None:
        account_options["instrument_metadata_by_symbol"] = effective_instrument_metadata
    resolved_instrument_metadata_identity = _validate_realized_account_contract(
        portfolio_config, data, account_options
    )
    loaded_identity = build_loaded_data_provenance(spec, data)
    input_manifest = build_run_input_manifest(
        manifest_id=run_id,
        engine=normalize_engine_name(opts.get("engine"), allow_legacy_engine=True),
        requested_start_date=spec.start_date,
        requested_end_date=spec.end_date,
        loaded_data_identity=loaded_identity,
        metadata={"tf_data_sources": timeframe_metadata} if timeframe_metadata else None,
        data_contract=derive_run_data_contract(
            options=opts,
            data_provenance=dict(spec.data_provenance or {}),
            instrument_metadata_by_symbol=(
                effective_instrument_metadata
            ),
            instrument_metadata_identity=resolved_instrument_metadata_identity,
        ),
        timezone=opts.get("timezone"),
        calendar=opts.get("calendar"),
        session=str(resolve_session_option(opts) or "rth"),
        include_lists=(
            dict(opts.get("include_lists") or {})
            if opts.get("include_lists") is not None
            else None
        ),
        timeframe=str(opts.get("flexdata_timeframe", opts.get("timeframe", "1d"))),
        bar_offset_minutes=opts.get("bar_offset_minutes"),
        bar_label=str(opts.get("bar_label", "close")),
        adjustment_policy=str(opts.get("adjustment_policy", "split_adjusted")),
        missing_data_policy=str(opts.get("missing_data_policy", "explicit_nan_grid")),
        snapshot_policy=str(opts.get("snapshot_policy", "finalized_close")),
        rank_tie_policy=str(opts.get("rank_tie_policy", "stable_symbol_ascending")),
        date_slice_policy=str(opts.get("date_slice_policy", "inclusive_start_inclusive_end")),
        # An injected schema default is not a declaration; reporting it as
        # explicit_configuration is the overstatement R14 exists to prevent.
        declared_semantic_fields=tuple(
            f
            for f in declared_semantic_fields(opts)
            if f not in set(getattr(spec, "injected_option_keys", ()) or ())
        ),
        lookback_warmup_policy=str(
            opts.get("lookback_warmup_policy", "full_required_history_or_refuse")
        ),
        continuous_futures_policy=str(
            opts.get("continuous_futures_policy", "not_applicable")
        ),
        account_model=portfolio_config.account_model,
        instrument_metadata_identity=resolved_instrument_metadata_identity,
        # R9: the manifest itself states the data-trust level, digest-gated. The managed
        # pipeline's PIT claim labels (validated/downgraded in resolve_run_data_provenance)
        # feed it; structural validation is labelled structural and the
        # data_not_point_in_time finding stays until a source can prove provider truth.
        data_provenance=dict(spec.data_provenance or {}),
    )
    data_bound_run = resolve_run_identity(
        spec,
        explicit=portfolio_config,
        data_manifest=input_manifest,
    )
    # R10: the data-bound execution-assumption preview is a projection of the manifest,
    # attached BEFORE the engine runs — the run record carries what the operator could have
    # inspected pre-simulation, not a post-hoc reconstruction. (The static stage is available
    # from configuration alone via build_static_preview; surfacing both in PhotonDesk is the
    # delegable presentation slice.)
    from photontest.app_services.services.run_preview import build_data_bound_preview

    execution_preview = build_data_bound_preview(input_manifest)
    emit_progress(
        LogEvent(
            level="info",
            message=(
                "Execution preview (pre-run): "
                f"session={execution_preview['fields'].get('session')} "
                f"timeframe={execution_preview['fields'].get('timeframe')} "
                f"pit={execution_preview['data_trust'].get('pit_status')}"
            ),
        )
    )
    spec.data_provenance = {
        **dict(spec.data_provenance or {}),
        "execution_preview": execution_preview,
        "loaded_data": loaded_identity,
        "input_manifest": input_manifest,
        "run_identity": {
            "schema_version": "photontest.run-identity.v1",
            "declared_hash": declared_run.run_hash,
            "data_bound_hash": data_bound_run.run_hash,
        },
    }
    # Run backtest (passes config for real strategy building)
    runtime_options = dict(opts)
    if effective_instrument_metadata is not None:
        runtime_options["instrument_metadata_by_symbol"] = effective_instrument_metadata
    if timeframe_sources:
        runtime_options["tf_data"] = timeframe_sources
    runtime_spec = replace(spec, engine_options=runtime_options)
    results = run_backtest(runtime_spec, data, emit_progress, portfolio_config)
    from photontest.engine.results import dropped_entries_lines
    for line in dropped_entries_lines([results]):
        emit_progress(LogEvent(level="warning", message=line))
    del data
    # Calculate metrics
    metrics = calculate_metrics_safe(results, emit_progress, spec.initial_capital)
    # Convert to ResultModel
    result_model = convert_to_result_model(run_id, spec, results, metrics, emit_progress)
    
    # Step 10: Compute and add benchmark if specified
    benchmark_source = opts.get("benchmark_source") or (
        portfolio_config.benchmark_source if portfolio_config else None
    )
    if benchmark_source and result_model.equity_dates:
        emit_progress(ProgressEvent(phase="benchmark", percent=98, message="Computing benchmark..."))
        benchmark = compute_benchmark_equity(
            benchmark_source,
            result_model.equity_dates,
            spec.initial_capital,
            emit_progress,
            session_labels=results.get("session_labels"),
            is_intraday=results.get("is_intraday"),
            bars_per_session=results.get("bars_per_session"),
            session_policy=results.get("session_policy"),
            trading_days_per_year=int(results.get("trading_days_per_year") or 252),
        )
        if benchmark:
            ticker = benchmark.get("ticker", "BM")
            series_name = f"Benchmark: {ticker}"
            from photontest.metrics.benchmark import build_benchmark_comparison
            from photontest.metrics.calculator import calendar_periods_per_year

            if benchmark.get("status") == "unavailable":
                result_model.benchmark_metrics = {
                    "status": "unavailable",
                    "benchmark_id": str(benchmark_source),
                    "benchmark_label": series_name,
                    "periods_per_year": calendar_periods_per_year(
                        results.get("bar_dates"), results.get("trading_days_per_year"),
                        results.get("session_labels")
                    ),
                    "return_basis": "adjusted_price_return",
                    "alignment_basis": "common_reporting_sessions",
                    "diagnostic": str(
                        benchmark.get("diagnostic")
                        or "benchmark reference data is unavailable"
                    ),
                }
                emit_progress(
                    LogEvent(
                        level="warning",
                        message=f"Benchmark {ticker}: {result_model.benchmark_metrics['diagnostic']}",
                    )
                )
                benchmark = None

            if benchmark is not None:
                comparison_strategy = {
                    **results,
                    "equity_curve": result_model.equity_curves["Combined"],
                    "dates": result_model.equity_dates,
                }
                comparison_reference = {
                    "equity_curve": benchmark["reference_prices"],
                    "bar_dates": benchmark["reference_dates"],
                    "is_intraday": False,
                    "timeframe": "1d",
                    "trading_days_per_year": int(
                        results.get("trading_days_per_year") or 252
                    ),
                }
                result_model.benchmark_metrics = build_benchmark_comparison(
                    comparison_strategy,
                    comparison_reference,
                    benchmark_id=str(benchmark_source),
                    benchmark_label=series_name,
                    return_basis=str(
                        benchmark.get("return_basis") or "adjusted_price_return"
                    ),
                )
            if benchmark is not None and result_model.benchmark_metrics.get("relative_status") == "available":
                result_model.portfolio_metrics.update(
                    result_model.benchmark_metrics.get("relative") or {}
                )
            eq_arr = np.asarray(benchmark.get("equity") or [], dtype=float) if benchmark is not None else np.asarray([], dtype=float)
            if len(eq_arr) and np.isfinite(eq_arr).any():
                chart_curve = [
                    float(value) if np.isfinite(value) else None for value in eq_arr
                ]
                result_model.equity_curves[series_name] = chart_curve
                first_valid = int(np.flatnonzero(np.isfinite(eq_arr))[0])
                running_max = np.maximum.accumulate(eq_arr[first_valid:])
                with np.errstate(divide='ignore', invalid='ignore'):
                    dd = (eq_arr[first_valid:] - running_max) / running_max
                result_model.drawdowns[series_name] = (
                    [None] * first_valid + np.nan_to_num(dd, nan=0.0).tolist()
                )
    
    emit_progress(ProgressEvent(phase="persist", percent=100, message="Complete"))
    return result_model
