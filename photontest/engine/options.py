"""Photon engine options validation (Task 10 bootstrap).

This module intentionally stays minimal: validate the small set of knobs
needed by the photon pipeline and apply stable defaults.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from photontest.capital_sizing import resolve_capital_sizing
from photontest.reduce import validate_reduce
from photontest.order_timing import normalize_exit_order_time, normalize_exit_rule_time
from photontest.offset_bars import validate_bar_offset
from photontest.timeframe import make_timeframe_config
from photontest.engine.setup_scheduler import setup_options
from photontest.engine.rt_native_compare import _OPTION, _validate_comparison_option

_PHOTON_ALLOWED_KEYS: set[str] = {
    "_orders_bar_sink",  # set by engine.orders_mode, never by callers
    "_orders_entry_children",  # likewise: OrdersCapture(price_entry_children=True)
    "_warning_sink",  # internal runtime/diagnostic hooks
    "_bar_digest_sink",
    "_setup_locals_sink",
    "_rts_output_capture",  # requested-only research CSV output; no persistent state
    "_phase_timing_checkpoint",
    "_phase_timing_aggregate",
    "_runtime_path_counters",
    "_tracker_start_idx",
    "_beta_calculation",
    "seed",  # live step inputs (engine.step_inputs)
    "fill_corrections",
    "account_value",
    "stale_symbols",
    "close_decision_bar",
    "close_settlements",
    "missed_open_rows",
    "missed_entry_window_rows",
    "missed_entry_rows",
    "_close_sink",  # set by engine.orders_mode with the close inputs, never by callers
    "bar_core",
    "core",
    "incremental_preparation",
    "engine",
    "max_workers",
    "parallel_indicators",
    "setup_memory_fraction",
    "analysis_start",
    "analysis_end",
    "start_date",
    "end_date",
    "start_idx",
    "timeframe",
    "market",
    "bars_per_session",
    "trading_days_per_year",
    "time_index_guard",
    "session_boundary_time",
    "calendar",
    "timezone",
    "bar_label",
    "bar_offset_minutes",
    "capital_factor",
    "fixed_sizing_capital",
    "tf_data",
    "symbols_include",
    "data_definitions",
    "sessions",
    "include_lists",
    "use_prev_bar_for_entries",
    "use_available_bars",
    "rt_use_available_bars",
    "_roc_use_available_bars",
    "rt_adx_use_available_bars",
    "rt_adx_seed_mode",
    "rt_rank_inputs_require_full_window",
    "rt_library_use_available_bars",
    "rt_library_nan_if_condition",
    "rt_ema_precision_pct",
    "shrink_to_fit",
    "currency",
    "comm_currency",
    "currency_cost_bps",
    "rt_execution_warmup",
    "selector_mode",
    "rt_rank_mode",
    "rt_selection_mode",
    "ambiguity_mode",
    "event_realism",
    "event_realism_ambiguity_mode",
    "event_realism_spread_slippage_factor",
    "event_realism_participation_bps",
    "same_bar_entry_exit",
    "price_on_market",
    "block_same_bar_reentry",
    "entry_require_flat_prev_close",
    "allow_multi_strategy_same_symbol",
    "allow_opposite_same_sym",
    "entry_order_days",
    "entry_order_calendar_days",
    "entry_order_price_requires_full_lookback",
    "entry_order_price_min_lookback",
    "entry_quantity_expr_timing",
    "accrue_funding",
    "attribute_funding_per_trade",
    "accrue_financing_interest",
    "long_financing_rate_annual",
    "short_borrow_rate_annual",
    "financing_periods_per_year",
    "maintenance_action_mode",
    "maintenance_max_attempts",
    "flatten_bars_before_close",  # engine.session_risk
    "flatten_exit",
    "daily_loss_limit",
    "account_interest_model",
    "risk_free_rate_series",
    "_risk_free_rate_symbol",  # imported RTS data binding; Python uses the dated series
    "idle_cash",
    "account_ledger_audit",
    "cash_interest_rate_annual",
    "margin_interest_rate_annual",
    "short_borrow_interest_rate_annual",
    "short_proceeds_interest_rate_annual",
    "account_type",
    "AccountType",
    "allow_negative_free_cash",
    "MarginIntPct",
    "CashIntPct",
    "ShortLoanIntPct",
    "ShortPrcdsIntPct",
    "futures_margin",
    "maintenance_margin_frac",
    "FuturesMargin",
    "point_value",
    "PointValue",
    "instrument_metadata_by_symbol",
    "max_volume_participation",
    "volume_overflow",
    "volume_overflow_remainder_policy",
    "exit_volume_participation",
    "rt_skip_zero_volume_fills",
    "feature_tables",  # P4: loader-only PIT feature sources (consumed by load_data; engine ignores)
    "realtest_data_bindings",  # Import-time extras, consumed by the shared data binder.
    "dataset_columns",  # StoreValue columns bound to the frame (data_sources.datasets): known only at the close.
    "dataset_prices",  # Prices: <dataset> bound to the frame (data_sources.datasets): provenance for live admission.
    "min_order",  # MinOrder: specs: entries below the bound exchange minimum are refused (data_sources.datasets).
    "adjustment_policy",
    "corporate_action_policy",
    "dividend_policy",
    "split_policy",
    "symbol_lifecycle_policy",
    "selection_method",
    "data_contract",
    "input_provider",
    "input_provider_version",
    "run_id",
    "session",
    "symbol_mapping",
    "missing_data_policy",
    "snapshot_policy",
    "rank_tie_policy",
    "date_slice_policy",
    "lookback_warmup_policy",
    "continuous_futures_policy",
    "roll_cost_policy",
    "order_timing",
    "fill_timing",
    "enable_leverage",
    "max_leverage",
    "slippage_model",
    "slippage_model_bps",
    "slippage_model_coef",
    "impact_model",
    "impact_model_coef",
    "fill_price_round_step",
    "tick_size",
    "TickSize",
    "roll_cost_bps",
    "RollCostBps",
    "fill_latency_bars",
    "pyramid_trailing_stop_pct",
    "rebalance_mode",
    "rebalance_frequency",
    "rebalance_threshold_pct",
    "rebalance_target_weights",
    "attribute_roll_per_trade",
    "liquidate_on_end",
    "liquidate_on_symbol_end",
    "rt_source_lifecycle",
    "realtest_cost_semantics",
    "exposure_mode",
    "min_net_exposure",
    "max_net_exposure",
    "max_gross_exposure",
    "max_symbol_exposure",
    "target_policy",
    "beta_policy",
    "max_long_net_exposure",
    "max_short_net_exposure",
    "slippage_bps",
    "fee_bps",
    "rt_fillprice_pre_fee",
    "shared_cash",
    "use_combined_equity",
    "allow_legacy_combined_identity",
    "alloc_uses_prev_close_equity",
    "setupskip_uses_prev_close_equity",
    "qty_round_step",
    "include_orders",
    "include_allocator_debug",
    "include_pnl_attribution",
    "include_refused_entries",
    "trace_strategies",
    "track_excursions",
    "allocator_trace_start_date",
    "allocator_trace_end_date",
    "allocator_trace_path",
    "allocator_trace_fields",
    "allocator_trace_expressions",
    "phase_timing_path",
    "phase_timing_bar_interval",
    "phase_timing_flush_policy",
    "simulation_subphase_timing",
    "runtime_path_counters",
    "library",
    "strat_data",
    "parameters",
    "feature_providers",
    "learn",  # pt.Learn specs (photontest.learn): walk-forward forecasts as named columns
    "learn_export_path",  # write the Learn forecasts as a DataValueFile layout CSV
    "learn_audit",  # photontest learn audit: placebo and cut test per Learn item ({})
    "learn_values",  # live and paper: given Learn forecasts (learn.prepass.given_outputs); no fit runs
    "weights_log",  # live and paper: a weights book's logged blocks (photontest.tree._live)
    "fold_workers",  # weights books: forked workers computing a fold's leaves (photontest.tree._pool); 1 = serial
    "_weights_check",  # live weights steps: {column key: why} the daily full look-ahead check failed (never logged)
    "_weights_full_check",  # the daily full look-ahead check of a live weights book (photontest_live.weights_check)
    "check_columns",  # True: the look-ahead check of every Column item (and weights book) that does not say
    "_slim_result",  # set only by run_rts(slim_result=True): the Rust core's rows hold profits and trade arrays alone
    "_live_step",  # set only by the live cycle and its replay: a Rust Orders run returns the slim step result
    "_event_holdings",  # script parts: a Rust model run returning each row's holdings after its close and next open
    "_event_next_timestamp",  # with _event_holdings: the session after the last row, so the last row gets its open
    "series",  # dated input series that are not symbols (photontest.series): {name: {path|values, at, stale}}
    "series_asof",  # live and paper: the event's decision time; series rows taken after it are ignored
    "series_seen",  # live replays: a logged event's decision-row facts per series (photontest.series.align)
    "target_reduce_only",  # live: {target owner: [decision row timestamps]} on which it only reduces (Rust core)
    "learn_primaries",  # trade targets' primaries that only their first pass runs (learn.prepass.primary_trades)
    "learn_first_pass",  # learn compare: the full script's primaries and options for each variant's first pass
    "_learn_core",  # set by the Rust glue's Learn call: the core a trade target's first pass runs on
    "custom_matrices",
    "risk_multipliers",
    "stats_groups",
    "rt_group_caps",
    "full_rt_compatibility",
    "use_library_data_block",
    "allocator_mode",
    "realtest_bundle",  # resolved record of what allocator_mode=realtest switched (recomputed on validation)
    "exit_time",
    "exit_limit_time",
    "exit_stop_time",
    "exit_order_expr_timing",
    "allow_exit_rule_on_entry_bar",
    # A.2: per-fill-type slippage
    "open_slip_bps",
    "close_slip_bps",
    "stop_slip_bps",
    "limit_slip_bps",
    # A.3: dollar commission model
    "fee_model",
    "entry_fee_rate",
    "exit_fee_rate",
    "commission_fixed",
    "commission_rate",
    # A.5: price rounding
    "price_round_step",
    "price_round_step_ge1",
    "price_round_step_lt1",
    "rt_price_round_field",
    "rt_default_tick",
    # A.7: qty rounding extensions
    "qty_round_mode",
    "qty_min",
    "qty_lot_size",
    # A.4: working order fill priority
    "working_order_priority",
    # B.1: exposure groups
    "exposure_groups",
    # B.2: categories
    "max_same_cat",
    # B.3: dollar caps
    "max_invested",
    "max_long_invested",
    "max_short_invested",
    "min_free_cash",
    # B.4: entry caps
    "max_new_entries",
    "max_new_entries_per_strategy",
    # B.5: StatsGroup exited mode
    "statsgroup_exited_this_bar_mode",
    "statsgroup_count_exited_this_bar",
    # B.6: MaxSameSymbol side awareness
    # B.2: symbol categories
    "symbol_categories",
    # C.1: exit-before-allocation
    "exit_before_alloc",
    # C.3: legacy SetupScore sort direction knob; accepted for config compatibility,
    # but canonical Photon does not change short ranking from it.
    # C.5: stage cap to free slots
    "rt_stage_cap_to_free_slots",
    # C.6: Reduce
    "reduce",
    # D.3: alloc_base_mode
    "alloc_base_mode",
    # D.4: alloc_minus_orders
    "alloc_minus_orders",
    "data_validation_mode",
    "symbol_skip_mode",
    "symbol_skip_threshold",
    "max_skipped_symbols",
    "strict_exceptions",
    "account_model",
    "instrument_metadata_identity",
    "return_portfolio",
    "shared_indicators",
    "tweq_enabled",
    "accounting_audit",  # WS1.2 I2: per-bar independent accounting-identity audit (default ON)
    # Read by the engine but previously missing here, so strict validation refused them.
    "flexdata_timeframe",  # source-clock declaration (source_clock.py); emitted by rts_import
    "allow_exit_on_entry_bar",
    "allow_unresolved_group_members",
    "asset_class",
    "live_entry_row_is_decision_bar",
    "rt_max_per_turn",
    "setupskip_netexp_source",
    "split_matrix",
}

# Options removed in 0.10.0 (native RealTest, F1b): the value equal to the remaining
# behaviour is dropped, any other value is an error.
_ANY_VALUE = object()
REMOVED_OPTIONS: dict[str, Any] = {
    "rt_price_round_missing_field_fallback": "",
    "parallel_backend": _ANY_VALUE,
    "use_arrays_single": _ANY_VALUE,
    "use_arrays_multi": _ANY_VALUE,
    "max_same_symbol_side_aware": False,
    'sparse_selector_execution': False,
    'sparse_selector_execution_mode': 'selected_symbol_days',
    'realtest_fast_profile': 'off',
    'realtest_allocator_impl': 'python',
    'realtest_setupskip_guard_impl': 'runtime_fallback',
    'realtest_direct_sizing_impl': 'off',
    'realtest_reentry_precheck': False,
    'realtest_fast_path_trace_policy': 'python_oracle',
    'realtest_fast_path_shadow_sample': 0,
    'realtest_fast_path_fail_on_shadow_mismatch': True,
    'prior_materialized_attempt_selector_path': None,
    'identity_materialized_attempt_selector_path': None,
    'evaluated_working_order_selector_path': None,
    'setupscore_bottom_for_shorts': False,
    'max_same_symbol_mode': 'any',
    # 2026-12-22: one rule for exits on the bar of a limit or stop entry (exits.reached_after_entry)
    'rt_intraday_entry_exit_model_v2': _ANY_VALUE,
    'rt_same_bar_entry_exit_policy': _ANY_VALUE,
    'defer_intraday_exit_fills': True,

    # resting entry orders hold their reservation from creation (native F1b q1); fill_time
    # sized and capped orders at the fill and could over-fill a limit
    "working_orders_mode": "creation_time",
    "materialization_aware_entry_price_blocker": True,
    "materialization_aware_stats_group_same_symbol": False,
    "materialization_aware_strategy_capacity_retry": False,
    "materialization_aware_retry_max_passes": 1,
    "capacity_rejected_price_orders_carry": False,
    "derive_prior_materialized_attempts_from_expired_lifecycle": False,
    "derived_prior_provenance_path": None,
    # A3 (2026-11-15): decision-time caps always value held positions at the decision close
    "mtm_exposure_use_prev_close": True,
}

# 2026-11-17: the old spellings of allocator_mode='realtest' are an error that names 'realtest'.
REMOVED_ALLOCATOR_MODES = frozenset({"realtest_like", "realtest_like_v2", "realtest_like_experimental"})


def drop_removed_engine_options(options: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Handle removed options and report every migration error."""
    clean = dict(options)
    errors: list[str] = []
    if "apply_global_max_positions_multiplier" in clean:
        clean.pop("apply_global_max_positions_multiplier")
        errors.append(
            "Engine option 'apply_global_max_positions_multiplier' was removed; "
            "write the multiplication into MaxPositions instead."
        )
    # The removed RealTest helper layer injected a fixed universe and could
    # overwrite eligibility formulas supplied by the strategy.
    for key in ("with_realtest_helpers", "use_legacy_helpers"):
        if key in clean and clean.pop(key):
            errors.append(
                f"Engine option '{key}' was removed with the legacy RealTest helpers; define CanTrade, "
                "VolRank and the other names in the Library, the data or a feature provider instead."
            )
    clean.pop("rt_quantity_index_policy", None)  # read only by the removed helpers
    # 2026-11-18: no engine read it. A stop or limit exit whose level the open gaps through always
    # fills at the open. The option only changed the removed Python order-protocol loop.
    # The engine accepts and drops True and rejects False.
    if "gap_aware_exits" in clean and clean.pop("gap_aware_exits") is not True:
        errors.append(
            "Engine option 'gap_aware_exits' was removed: a stop or limit exit that the open gaps "
            "through always fills at the open (only True, that behaviour, is accepted and dropped). "
            "Remove it from the portfolio or run."
        )
    allocator_mode = str(clean.get("allocator_mode", "") or "").strip().lower()
    if allocator_mode in REMOVED_ALLOCATOR_MODES:
        errors.append(
            f"Engine option 'allocator_mode={allocator_mode}' was removed; use 'allocator_mode=realtest' "
            "(the same RealTest bundle)."
        )
    replacements = {
        "defer_intraday_exit_fills": "exit_before_alloc",
    }
    for key, kept in REMOVED_OPTIONS.items():
        if key not in clean:
            continue
        value = clean.pop(key)
        if kept is _ANY_VALUE or value == kept or (kept is None and value == ""):
            continue
        replacement = replacements.get(key)
        advice = f" Use '{replacement}' instead." if replacement else " Remove it from the portfolio or run."
        errors.append(
            f"Engine option '{key}' was removed in 0.10.0; only {kept!r} (the remaining "
            f"behaviour) is accepted and dropped, got {value!r}." + advice
        )
    return clean, errors


def reject_unknown_photon_options(options: Mapping[str, Any]) -> None:
    """Reject unread keys after the caller applies removed-option migration rules."""
    _validate_comparison_option(options)
    unknown = sorted(set(options) - _PHOTON_ALLOWED_KEYS - {_OPTION})
    if unknown:
        raise ValueError(f"Unknown photon option keys: {unknown}")


_CLOCK_BAR_LABELS = {"start", "open", "end", "close"}


def _normalize_clock_context_options(options: dict[str, Any]) -> None:
    """Validate explicit source-clock metadata without inventing defaults.

    ``calendar`` and ``timezone`` remain caller-provided strings.  ``bar_label``
    accepts the historical start/open and end/close spellings and stores a
    lower-case spelling so direct engine calls and managed-schema calls agree.
    An explicit empty value is rejected rather than treated as absent.
    """
    for key in ("calendar", "timezone", "bar_label"):
        if key not in options:
            continue
        value = options[key]
        if value is None:
            continue
        if not isinstance(value, str):
            raise TypeError(
                f"options[{key!r}] must be a non-empty string or None, "
                f"got {type(value).__name__}"
            )
        value = value.strip()
        if not value:
            raise ValueError(f"options[{key!r}] must be a non-empty string or None")
        if key == "bar_label":
            value = value.lower()
            if value not in _CLOCK_BAR_LABELS:
                raise ValueError(
                    "options['bar_label'] must be one of "
                    "'start', 'open', 'end', or 'close'"
                )
        options[key] = value


DEFAULT_PHOTON_CACHE_VALIDATION_MODE = "strict"  # P1.4: native/live default fails closed on invalid OHLC; pass data_validation_mode="warn" to opt into warn-and-continue (research/exploratory loaders)
DEFAULT_PHOTON_SYMBOL_SKIP_MODE = "warn"
DEFAULT_PHOTON_USE_LIBRARY_DATA_BLOCK = False
PHASE_TIMING_FLUSH_POLICY_VALUES = frozenset({"incremental", "final"})


def resolve_cache_build_options(
    options: Mapping[str, Any] | None,
    *,
    validation_default: str = DEFAULT_PHOTON_CACHE_VALIDATION_MODE,
    symbol_skip_default: str = DEFAULT_PHOTON_SYMBOL_SKIP_MODE,
) -> dict[str, Any]:
    """Resolve cache build options from engine options dict.

    Args:
        options: Raw engine options dict (may include ``data_validation_mode``,
            ``symbol_skip_mode``, etc.).
        validation_default: Default OHLCV validation mode.  ``"strict"`` for
            native/live paths (P1.4): invalid rows (high<low, negative prices,
            mid-stream NaN, non-monotonic dates)
            raise ``ValueError`` and fail closed.  Exploratory/research loaders
            can opt into warn-and-continue by passing
            ``data_validation_mode="warn"`` in engine options (invalid rows then
            emit a ``UserWarning`` and are surfaced into the build-warning
            stream rather than raising); ``"off"`` skips value validation entirely.
            Duplicate ``(date, symbol)`` identities always raise because there is no
            deterministic bar to select.
        symbol_skip_default: Default symbol-skip mode (``"warn"`` by default).

    Returns:
        dict with keys: ``validation_mode``, ``symbol_skip_mode``,
        ``symbol_skip_threshold``, ``max_skipped_symbols``.
    """
    opts = options or {}
    validation_mode = (
        str(opts.get("data_validation_mode", validation_default) or validation_default)
        .strip()
        .lower()
    )
    if validation_mode not in {"strict", "warn", "off"}:
        raise ValueError(f"data_validation_mode must be 'strict', 'warn' or 'off', got {validation_mode!r}")
    symbol_skip_mode = (
        str(opts.get("symbol_skip_mode", symbol_skip_default) or symbol_skip_default)
        .strip()
        .lower()
    )
    if symbol_skip_mode not in {"strict", "warn", "off"}:
        raise ValueError(f"symbol_skip_mode must be 'strict', 'warn' or 'off', got {symbol_skip_mode!r}")
    return {
        "validation_mode": validation_mode,
        "symbol_skip_mode": symbol_skip_mode,
        "symbol_skip_threshold": opts.get("symbol_skip_threshold"),
        "max_skipped_symbols": opts.get("max_skipped_symbols"),
        **({"price_round_field": opts["rt_price_round_field"]}
           if opts.get("rt_price_round_field") else {}),
    }


_ALLOCATOR_MODE_TO_SELECTOR_MODE = {
    "fast": "sequential",
    "realtest": "realtest",
}


def realtest_bundle_active(options: Mapping[str, Any] | None) -> bool:
    """Whether ``allocator_mode='realtest'`` or ``full_rt_compatibility`` switches the RealTest bundle
    (listed per run in the resolved option ``realtest_bundle``). Removed spellings are an error, also for
    callers that bypass ``validate_photon_options``."""
    opts = options or {}
    alloc_mode = str(opts.get("allocator_mode", "") or "").strip().lower()
    if alloc_mode in REMOVED_ALLOCATOR_MODES:
        raise ValueError(f"allocator_mode={alloc_mode!r} was removed; use 'realtest'")
    return bool(opts.get("full_rt_compatibility", False)) or alloc_mode == "realtest"


def resolved_selector(options: Mapping[str, Any] | None) -> str:
    """The selector a run uses. ``allocator_mode`` chooses it only when ``selector_mode`` is not written: written as ``None`` it is the
    default, ``"sequential"``."""
    opts = options or {}
    mapped = _ALLOCATOR_MODE_TO_SELECTOR_MODE.get(str(opts.get("allocator_mode", "") or "").strip().lower())
    return str(opts.get("selector_mode", mapped) or "sequential").strip().lower()


def realtest_allocator_enforces_setup_skip_exposure_guards(
    options: Mapping[str, Any] | None,
    *,
    selector_mode: str | None = None,
) -> bool:
    """Whether the RealTest allocator enforces a SetupSkip exposure-cap clause
    (``NetExp > maxlongnetexposure`` / ``NetExp < -maxshortnetexposure``) that the
    compiler strips into ``setup_skip_allocator_guards``.

    The compiler strips such a clause only when this holds; otherwise the clause stays
    in the runtime SetupSkip. The driver passes its own ``selector_mode``; the compiler
    resolves it from the options (``allocator_mode`` aliases included)."""
    opts = options or {}
    if selector_mode is None:
        if "selector_mode" not in opts:
            realtest_bundle_active(opts)  # removed allocator_mode spellings are an error
        selector_mode = resolved_selector(opts)
    if str(selector_mode).strip().lower() != "realtest":
        return False
    exposure_mode = str(opts.get("exposure_mode", "absolute") or "absolute").strip().lower()
    return bool(
        exposure_mode == "weight"
        or opts.get("full_rt_compatibility", False)
        or opts.get("use_library_data_block", False)
    )


def resolve_library_data_block(options: Mapping[str, Any] | None) -> bool:
    """Library data-block mode: RealTest ranks and the realtest allocator's SetupSkip guard stripping."""
    return bool((options or {}).get("use_library_data_block", DEFAULT_PHOTON_USE_LIBRARY_DATA_BLOCK))


def _resolve_rt_margin_aliases(opts: dict[str, Any]) -> None:
    """RealTest percent rates use the calendar balance model; snake-case financing
    remains a separate, explicitly requested position-value model."""
    if opts.get("risk_free_rate_series") is not None:
        from photontest.engine.driver_accounting import normalize_risk_free_rate_series
        opts["risk_free_rate_series"] = normalize_risk_free_rate_series(
            opts["risk_free_rate_series"], timezone=opts.get("timezone"))
        if str(opts.get("account_interest_model", "")).lower() == "off":
            raise ValueError("risk_free_rate_series conflicts with account_interest_model='off'")
        if not opts.get("shared_cash", True):
            raise ValueError("risk_free_rate_series requires shared cash")
        opts["account_interest_model"] = "balances_v1"
        if float(opts.get("ShortPrcdsIntPct", 0.0) or 0.0) != 0.0 or float(opts.get("short_proceeds_interest_rate_annual", 0.0) or 0.0) != 0.0:
            raise ValueError("risk_free_rate_series with short-proceeds interest is not supported")
    if opts.get("idle_cash") is not None:
        # Settings IdleCash (PhotonTest extension, Rust core): the rate that cash no position uses earns
        from photontest.engine.driver_accounting import idle_cash_terms
        idle_cash_terms(opts["idle_cash"], opts.get("currency"))
        if opts.get("risk_free_rate_series") is not None or opts.get("_risk_free_rate_symbol") or any(
                float(opts.get(key) or 0.0) for key in ("CashIntPct", "cash_interest_rate_annual")):
            raise ValueError("IdleCash and CashIntPct or RiskFreeRateSym both set the interest on cash; keep one of them")
        if str(opts.get("account_interest_model") or "balances_v1").strip().lower() == "off":
            raise ValueError("idle_cash conflicts with account_interest_model='off'")
        opts["account_interest_model"] = "balances_v1"
    acct = str(opts.get("AccountType", opts.get("account_type", "cash")) or "cash").strip().lower()
    if acct not in {"cash", "margin"}:
        raise ValueError(f"AccountType must be 'cash' or 'margin', got {acct!r}")
    opts["account_type"] = acct
    rates = {
        "CashIntPct": "cash_interest_rate_annual",
        "MarginIntPct": "margin_interest_rate_annual",
        "ShortLoanIntPct": "short_borrow_interest_rate_annual",
        "ShortPrcdsIntPct": "short_proceeds_interest_rate_annual",
    }
    if any(key in opts for key in rates):
        nonzero_alias = False
        for key, native in rates.items():
            if key not in opts:
                continue
            try:
                rate = float(opts[key]) / 100.0
            except (TypeError, ValueError):
                rate = float("nan")
            nonzero_alias |= rate != 0.0
            if native in opts:
                continue
            if key == "MarginIntPct" and opts["account_type"] != "margin":
                continue
            opts[native] = rate
        if nonzero_alias:
            if str(opts.get("account_interest_model", "") or "").strip().lower() == "off":
                raise ValueError(
                    "nonzero RealTest interest rates conflict with account_interest_model='off'"
                )
            opts["account_interest_model"] = "balances_v1"
    interest_model = str(opts.get("account_interest_model", "off") or "off").strip().lower()
    if "account_interest_model" in opts:
        opts["account_interest_model"] = interest_model
    if interest_model == "balances_v1" and "financing_periods_per_year" in opts:
        raise ValueError(
            "financing_periods_per_year is incompatible with balances_v1: "
            "balance interest uses calendar days / 365.25"
        )
    if interest_model == "balances_v1" and bool(opts.get("accrue_financing_interest", False)):
        raise ValueError(
            "account_interest_model='balances_v1' cannot be combined with "
            "accrue_financing_interest=True: both would charge margin interest"
        )


def resolve_roc_use_available_bars(options: Mapping[str, Any]) -> bool:
    """Keep ROC's opt-in distinct from the default for other indicators."""
    return bool(options.get("_roc_use_available_bars",
                            options.get("rt_use_available_bars", options.get("use_available_bars", False))))


def validate_photon_options(
    options: dict[str, Any] | None, *, strict: bool = False
) -> dict[str, Any]:
    _validate_comparison_option(options or {})
    opts_in, errors = drop_removed_engine_options(dict(options or {}))
    if errors:
        raise ValueError("; ".join(errors))
    _normalize_clock_context_options(opts_in)
    if "beta_policy" in opts_in:
        from photontest.engine.beta_policy import beta_policy_dict

        opts_in["beta_policy"] = beta_policy_dict(opts_in["beta_policy"])
    if "target_policy" in opts_in:
        raw_policy = opts_in["target_policy"]
        if not isinstance(raw_policy, Mapping):
            raise TypeError("options['target_policy'] must be a mapping")
        allowed_policy_keys = {"drift_band", "min_delta_weight", "min_trade_value"}
        unknown_policy_keys = sorted(set(raw_policy) - allowed_policy_keys)
        if unknown_policy_keys:
            raise ValueError(
                f"options['target_policy'] has unknown key(s): {unknown_policy_keys}"
            )
        normalized_policy: dict[str, float] = {}
        for key in sorted(raw_policy):
            try:
                value = float(raw_policy[key])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"options['target_policy']['{key}'] must be finite and non-negative"
                ) from exc
            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"options['target_policy']['{key}'] must be finite and non-negative"
                )
            normalized_policy[key] = value
        opts_in["target_policy"] = normalized_policy
    if "max_symbol_exposure" in opts_in:
        try:
            symbol_cap = float(opts_in["max_symbol_exposure"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "options['max_symbol_exposure'] must be finite and non-negative"
            ) from exc
        if not np.isfinite(symbol_cap) or symbol_cap < 0:
            raise ValueError(
                "options['max_symbol_exposure'] must be finite and non-negative"
            )
        opts_in["max_symbol_exposure"] = symbol_cap
    if opts_in.get("flatten_bars_before_close") is not None:
        k = opts_in["flatten_bars_before_close"]
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("options['flatten_bars_before_close'] must be an integer of at least 1")
        opts_in["flatten_bars_before_close"] = int(k)
    if opts_in.get("flatten_exit") is not None:
        if opts_in["flatten_exit"] not in ("next_open", "session_close"):
            raise ValueError("options['flatten_exit'] must be 'next_open' or 'session_close'")
        if opts_in.get("flatten_bars_before_close") is None:
            raise ValueError("options['flatten_exit'] needs flatten_bars_before_close (the bars before the close "
                             "it exits in)")
    if opts_in.get("fold_workers") is not None:
        workers = opts_in["fold_workers"]
        if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
            raise ValueError("options['fold_workers'] must be an integer of at least 1 (1: the fold runs serially)")
        opts_in["fold_workers"] = int(workers)
    if opts_in.get("check_columns") not in (None, True, False):
        raise ValueError("options['check_columns'] must be True or False (True: run the look-ahead check of every "
                         f"script column that does not set causal_check), not {opts_in['check_columns']!r}")
    if opts_in.get("daily_loss_limit") is not None:
        try:
            loss = float(opts_in["daily_loss_limit"])
        except (TypeError, ValueError, OverflowError):
            loss = float("nan")
        if not 0.0 < loss < 1.0:
            raise ValueError("options['daily_loss_limit'] must be a fraction between 0 and 1")
        opts_in["daily_loss_limit"] = loss
    rt_aliases = {
        "AccountType",
        "MarginIntPct",
        "CashIntPct",
        "ShortLoanIntPct",
        "ShortPrcdsIntPct",
    }
    for key in opts_in:
        if isinstance(key, str):
            for alias in rt_aliases:
                if key.casefold() == alias.casefold() and key != alias:
                    raise ValueError(
                        f"Malformed RealTest alias {key!r}; use {alias!r}"
                    )
    setup_options(opts_in)
    if not isinstance(opts_in.get("incremental_preparation", False), (bool, np.bool_)):
        raise ValueError("options['incremental_preparation'] must be a boolean")
    # P2.1: money/control coercion fails closed when EITHER the explicit strict
    # param is set OR the caller asked for strict_exceptions in the options dict.
    # The run boundary calls validate_photon_options(options) without strict=,
    # so strict_exceptions=True is the user-facing fail-closed switch for the
    # money/control surfaces below; the non-strict default stays permissive but
    # must WARN (counted), never silently swallow.
    strict_money = bool(strict) or bool(opts_in.get("strict_exceptions", False))

    def _warn_coercion(key: str, value: Any, fallback: Any) -> None:
        import warnings

        warnings.warn(
            f"options[{key!r}]={value!r} could not be coerced; falling back to "
            f"{fallback!r}. Pass strict_exceptions=True to fail closed instead.",
            UserWarning,
            stacklevel=2,
        )

    # RUN-07: one parse for every boolean option, so 'false' is False
    def _as_bool_option(key: str, default: bool) -> bool:
        value = opts_in.get(key, default)
        if value is None:
            return bool(default)
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
        if isinstance(value, (int, float, np.integer, np.floating)) and value in {0, 1}:
            return bool(value)
        if strict_money:
            raise TypeError(f"options[{key!r}] must be a bool")
        _warn_coercion(key, value, default)
        return bool(default)

    _resolve_rt_margin_aliases(opts_in)
    account_interest_model = str(
        opts_in.get("account_interest_model", "off") or "off"
    )
    if account_interest_model not in {"off", "balances_v1"}:
        if strict_money:
            raise ValueError(
                "options['account_interest_model'] must be 'off' or 'balances_v1'"
            )
        _warn_coercion(
            "account_interest_model",
            account_interest_model,
            "off",
        )
        opts_in.pop("account_interest_model", None)
    elif account_interest_model == "balances_v1":
        for rate_key in (
            "cash_interest_rate_annual",
            "margin_interest_rate_annual",
            "short_borrow_interest_rate_annual",
            "short_proceeds_interest_rate_annual",
        ):
            if rate_key not in opts_in:
                continue
            try:
                rate_value = float(opts_in[rate_key])
            except (TypeError, ValueError):
                rate_value = float("nan")
            # A RiskFreeRateSym import binds its series after this validation.
            signed_spread = (opts_in.get("risk_free_rate_series") is not None
                             or bool(opts_in.get("_risk_free_rate_symbol"))) and rate_key in {
                "cash_interest_rate_annual", "margin_interest_rate_annual"}
            if not np.isfinite(rate_value) or (rate_value < 0.0 and not signed_spread):
                if strict_money:
                    raise ValueError(
                        f"options['{rate_key}'] must be a finite non-negative annual rate"
                    )
                _warn_coercion(rate_key, opts_in[rate_key], 0.0)
                rate_value = 0.0
            opts_in[rate_key] = rate_value
    # The per-position financing divisor (balances_v1 refuses the key above).
    if "financing_periods_per_year" in opts_in:
        try:
            periods_value = float(opts_in["financing_periods_per_year"])
        except (TypeError, ValueError):
            periods_value = float("nan")
        if not np.isfinite(periods_value) or periods_value <= 0.0:
            if strict_money:
                raise ValueError(
                    "options['financing_periods_per_year'] must be finite and > 0"
                )
            _warn_coercion(
                "financing_periods_per_year",
                opts_in["financing_periods_per_year"],
                "the timeframe's bars per year",
            )
            del opts_in["financing_periods_per_year"]
        else:
            opts_in["financing_periods_per_year"] = periods_value
    # WS3.2.c: RT-cased FuturesMargin -> snake-case futures_margin so it survives into the
    # driver-visible `out` (the driver reads only opts.get("futures_margin")). snake-case wins.
    if "FuturesMargin" in opts_in and "futures_margin" not in opts_in:
        opts_in["futures_margin"] = opts_in["FuturesMargin"]
    maintenance_action_mode = str(
        opts_in.get("maintenance_action_mode", "warn_only") or "warn_only"
    ).strip().lower()
    if maintenance_action_mode not in {
        "warn_only",
        "propose_conservative",
        "schedule_conservative",
    }:
        raise ValueError(
            "options['maintenance_action_mode'] must be 'warn_only', "
            "'propose_conservative', or 'schedule_conservative'"
        )
    if "maintenance_action_mode" in opts_in:
        opts_in["maintenance_action_mode"] = maintenance_action_mode
    # WS3.4.a: RT-cased PointValue -> snake-case point_value (driver reads snake-case only).
    # snake-case wins when both supplied (same alias rule as FuturesMargin).
    if "PointValue" in opts_in and "point_value" not in opts_in:
        opts_in["point_value"] = opts_in["PointValue"]
    refuse_point_value_conflict(opts_in, opts_in.get("instrument_metadata_by_symbol"))
    # WS3.4.c: RT-cased TickSize/RollCostBps -> snake-case (driver reads snake-case only).
    # snake-case wins when both supplied. tick_size then aliases fill_price_round_step
    # (pure alias, zero new fill math); explicit fill_price_round_step wins.
    if "TickSize" in opts_in and "tick_size" not in opts_in:
        opts_in["tick_size"] = opts_in["TickSize"]
    if "RollCostBps" in opts_in and "roll_cost_bps" not in opts_in:
        opts_in["roll_cost_bps"] = opts_in["RollCostBps"]
    if "tick_size" in opts_in and "fill_price_round_step" not in opts_in:
        opts_in["fill_price_round_step"] = opts_in["tick_size"]
    alloc_mode = str(opts_in.get("allocator_mode", "") or "").strip().lower()
    # The bundle is listed in the resolved options; a resolved record passed back in is recomputed.
    opts_in.pop("realtest_bundle", None)
    realtest_bundle: dict[str, Any] = {}
    if realtest_bundle_active({**opts_in, "full_rt_compatibility": _as_bool_option("full_rt_compatibility", False)}):
        realtest_bundle["switched_by"] = (
            "allocator_mode=realtest" if alloc_mode == "realtest" else "full_rt_compatibility"
        )
        # Multi-strategy same-symbol entries are allowed unless set.
        if "allow_multi_strategy_same_symbol" not in opts_in:
            opts_in["allow_multi_strategy_same_symbol"] = True
            realtest_bundle["allow_multi_strategy_same_symbol"] = True
        # A strategy without EntryTime enters next_open (market) or intraday (limit/stop), as in RealTest
        # (compiler resolve_entry_time); limit/stop entry prices are held only by their own unavailable values
        # (1h native control: RealTest has no extra full-lookback hold; the mask is an opt-in extension).
        realtest_bundle["entry_time_default"] = "next_open market, intraday limit/stop"
        realtest_bundle["entry_order_price_requires_full_lookback"] = bool(
            opts_in.get("entry_order_price_requires_full_lookback", False)
        )
    # Map V1-style allocator_mode to Photon's selector_mode when not explicitly set.
    if "selector_mode" not in opts_in and alloc_mode in _ALLOCATOR_MODE_TO_SELECTOR_MODE:
        opts_in["selector_mode"] = resolved_selector(opts_in)
        if opts_in["selector_mode"] == "realtest":
            realtest_bundle["selector_mode"] = "realtest"
    reject_unknown_photon_options(opts_in)
    core = opts_in.get("core")
    if core is not None and str(core).strip().lower() not in {"python", "rust", "rust_only"}:
        raise ValueError(f"options['core'] must be 'python', 'rust' or 'rust_only', got {core!r}")
    engine = str(opts_in.get("engine", "photon") or "photon").strip().lower()
    if strict and engine not in {"photon", ""}:
        raise ValueError(
            f"validate_photon_options expected engine='photon', got {engine!r}"
        )
    tf = str(opts_in.get("timeframe", "1d") or "1d").strip().lower()
    if not tf:
        tf = "1d"
    market = str(opts_in.get("market", "equity") or "equity").strip().lower()
    if not market:
        market = "equity"
    resolve_cache_build_options(opts_in)  # an invalid data_validation_mode / symbol_skip_mode is an error (L2)
    guard_mode = str(opts_in.get("time_index_guard", "warn") or "warn").strip().lower()
    if guard_mode not in {"off", "warn", "strict"}:
        if strict_money:
            raise ValueError(
                "options['time_index_guard'] must be one of {'off','warn','strict'}"
            )
        _warn_coercion("time_index_guard", opts_in.get("time_index_guard"), "warn")
        guard_mode = "warn"

    def _positive_int_option(key: str, default: int | None) -> int | None:
        raw = opts_in.get(key, default)
        if raw in (None, "") and default is None:
            return None
        try:
            if isinstance(raw, bool):
                raise ValueError
            value = int(raw)
            if float(raw) != float(value) or value <= 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            if strict_money:
                raise ValueError(f"options['{key}'] must be an integer > 0")
            _warn_coercion(key, raw, default)
            return default
        return value

    bars_per_session = _positive_int_option("bars_per_session", None)
    trading_days_per_year = _positive_int_option("trading_days_per_year", 252)
    if strict_money:
        make_timeframe_config(
            timeframe=tf,
            market=market,
            bars_per_session=bars_per_session,
            trading_days_per_year=int(trading_days_per_year or 252),
            strict=True,
        )
    selector_mode = resolved_selector(opts_in)
    rt_selection_mode = (
        str(opts_in.get("rt_selection_mode", "default") or "default").strip().lower()
    )
    if rt_selection_mode not in {"default", "turns"}:
        raise ValueError("options['rt_selection_mode'] must be one of {'default','turns'}")
    if rt_selection_mode == "turns" and selector_mode != "realtest":
        raise ValueError("options['rt_selection_mode']='turns' requires selector_mode='realtest'")
    if selector_mode not in {"sequential", "turns", "global", "realtest"}:
        if strict_money:
            raise ValueError(
                "options['selector_mode'] must be one of "
                "{'sequential','turns','global','realtest'}"
            )
        _warn_coercion("selector_mode", opts_in.get("selector_mode"), "sequential")
        selector_mode = "sequential"
    if opts_in.get("reduce") is not None:
        reduce_values = [validate_reduce(value) for value in np.asarray(opts_in["reduce"], dtype=object).flat]
        if selector_mode != "realtest" and any(reduce_values):
            raise ValueError("enabled reduce requires selector_mode='realtest'")
    rank_mode = str(opts_in.get("rt_rank_mode", "default") or "default").strip().lower()
    if rank_mode not in {"default", "realtest"}:
        if strict_money:
            raise ValueError(
                "options['rt_rank_mode'] must be one of {'default','realtest'}"
            )
        _warn_coercion("rt_rank_mode", opts_in.get("rt_rank_mode"), "default")
        rank_mode = "default"
    ambiguity_mode = (
        str(opts_in.get("ambiguity_mode", "default") or "default").strip().lower()
    )
    if ambiguity_mode not in {"default", "stop", "target", "neither"}:
        if strict_money:
            raise ValueError("options['ambiguity_mode'] must be one of {'default','stop','target','neither'}")
        _warn_coercion("ambiguity_mode", opts_in.get("ambiguity_mode"), "default")
        ambiguity_mode = "default"
    event_realism = _as_bool_option("event_realism", False)
    event_realism_ambiguity_mode = (
        str(opts_in.get("event_realism_ambiguity_mode", "stop") or "stop")
        .strip()
        .lower()
    )
    if event_realism_ambiguity_mode not in {"default", "stop", "target", "neither"}:
        if strict_money:
            raise ValueError(
                "options['event_realism_ambiguity_mode'] must be one of {'default','stop','target','neither'}"
            )
        _warn_coercion("event_realism_ambiguity_mode", opts_in.get("event_realism_ambiguity_mode"), "stop")
        event_realism_ambiguity_mode = "stop"
    phase_timing_flush_policy = (
        str(opts_in.get("phase_timing_flush_policy", "incremental") or "incremental")
        .strip()
        .lower()
    )
    if phase_timing_flush_policy not in PHASE_TIMING_FLUSH_POLICY_VALUES:
        if strict_money:
            raise ValueError(
                "options['phase_timing_flush_policy'] must be one of "
                "{'incremental','final'}"
            )
        _warn_coercion("phase_timing_flush_policy", opts_in.get("phase_timing_flush_policy"), "incremental")
        phase_timing_flush_policy = "incremental"


    price_on_market = (
        str(opts_in.get("price_on_market", "open") or "open").strip().lower()
    )
    if price_on_market not in {"open", "close"}:
        if strict_money:
            raise ValueError("options['price_on_market'] must be one of {'open','close'}")
        _warn_coercion("price_on_market", opts_in.get("price_on_market"), "open")
        price_on_market = "open"
    same_bar_entry_exit = _as_bool_option("same_bar_entry_exit", True)
    block_same_bar_reentry = _as_bool_option("block_same_bar_reentry", True)
    entry_require_flat_prev_close = _as_bool_option("entry_require_flat_prev_close", False)
    allow_multi_strategy_same_symbol = _as_bool_option("allow_multi_strategy_same_symbol", False)
    allow_opposite_same_sym = _as_bool_option("allow_opposite_same_sym", False)
    entry_quantity_expr_timing = (
        str(opts_in.get("entry_quantity_expr_timing", "setup_bar") or "setup_bar")
        .strip()
        .lower()
    )
    if entry_quantity_expr_timing not in {"setup_bar", "fill_bar"}:
        if strict_money:
            raise ValueError(
                "options['entry_quantity_expr_timing'] must be one of {'setup_bar','fill_bar'}"
            )
        _warn_coercion("entry_quantity_expr_timing", opts_in.get("entry_quantity_expr_timing"), "setup_bar")
        entry_quantity_expr_timing = "setup_bar"
    lib = opts_in.get("library")
    if opts_in.get("strat_data") is not None and not isinstance(opts_in["strat_data"], dict):
        raise TypeError("options['strat_data'] must be a dict")
    if lib is None:
        lib = {}
    if not isinstance(lib, dict):
        if strict_money:
            raise TypeError("options['library'] must be a dict")
        lib = {}
    out = dict(opts_in)
    if account_interest_model == "off":
        out.pop("account_interest_model", None)
    out.setdefault("engine", "photon")
    out["engine"] = "photon"
    out["timeframe"] = tf
    out["market"] = market
    raw_bar_offset = opts_in.get("bar_offset_minutes", 0)
    out["bar_offset_minutes"] = validate_bar_offset(
        0 if raw_bar_offset is None else raw_bar_offset
    )
    capital_factor, fixed_sizing_capital = resolve_capital_sizing(opts_in)
    out["capital_factor"] = capital_factor
    out["fixed_sizing_capital"] = fixed_sizing_capital
    out["time_index_guard"] = guard_mode
    out["trading_days_per_year"] = int(trading_days_per_year or 252)
    if bars_per_session is None:
        out.pop("bars_per_session", None)
    else:
        out["bars_per_session"] = int(bars_per_session)
    out["exit_time"] = normalize_exit_rule_time(
        opts_in.get("exit_time", None), default="next_open"
    )
    exit_order_expr_timing = str(
        opts_in.get("exit_order_expr_timing", "prior_bar") or "prior_bar"
    ).strip().lower()
    if exit_order_expr_timing not in {"current_bar", "prior_bar"}:
        if strict_money:
            raise ValueError(
                "options['exit_order_expr_timing'] must be one of {'current_bar','prior_bar'}"
            )
        _warn_coercion("exit_order_expr_timing", opts_in.get("exit_order_expr_timing"), "prior_bar")
        exit_order_expr_timing = "prior_bar"
    out["exit_order_expr_timing"] = exit_order_expr_timing
    if "exit_limit_time" in opts_in:
        out["exit_limit_time"] = normalize_exit_order_time(
            opts_in.get("exit_limit_time", None),
            default=None,
            field_name="exit_limit_time",
        )
    if "exit_stop_time" in opts_in:
        out["exit_stop_time"] = normalize_exit_order_time(
            opts_in.get("exit_stop_time", None),
            default=None,
            field_name="exit_stop_time",
        )
    out["allow_exit_rule_on_entry_bar"] = bool(
        opts_in.get(
            "allow_exit_rule_on_entry_bar", opts_in.get("allow_exit_on_entry_bar", True)
        )
    )
    out["_roc_use_available_bars"] = resolve_roc_use_available_bars(out)
    use_available_bars = bool(
        out.get("rt_use_available_bars", out.get("use_available_bars", True))
    )
    out["rt_use_available_bars"] = use_available_bars
    out["use_available_bars"] = use_available_bars
    if "rt_adx_use_available_bars" in out:
        out["rt_adx_use_available_bars"] = bool(out["rt_adx_use_available_bars"])
    if "rt_execution_warmup" in out:
        out["rt_execution_warmup"] = bool(out["rt_execution_warmup"])
    adx_seed_mode = str(out.get("rt_adx_seed_mode", "photon") or "photon").strip().lower()
    if adx_seed_mode not in {"photon", "realtest"}:
        raise ValueError("options['rt_adx_seed_mode'] must be 'photon' or 'realtest'")
    out["rt_adx_seed_mode"] = adx_seed_mode
    out["rt_rank_inputs_require_full_window"] = bool(
        out.get("rt_rank_inputs_require_full_window", False)
    )
    out["rt_library_use_available_bars"] = bool(
        out.get("rt_library_use_available_bars", use_available_bars)
    )
    out["rt_library_nan_if_condition"] = bool(
        out.get("rt_library_nan_if_condition", False)
    )
    if "rt_ema_precision_pct" in out:
        # Read by the RTS import rewrite; validated here, never defaulted in.
        precision = float(out["rt_ema_precision_pct"])
        if not (np.isfinite(precision) and precision >= 0):
            raise ValueError("options['rt_ema_precision_pct'] must be a percent >= 0 (0 = full history)")
        out["rt_ema_precision_pct"] = precision
    if out.get("shrink_to_fit") is not None:
        # Settings ShrinkToFit (PhotonTest extension, Rust core): the smallest kept fraction of an entry cut to fit
        # the Combined exposure caps; None (the default) refuses an entry that does not fit whole, as RealTest does.
        fraction = float(out["shrink_to_fit"])
        if not (np.isfinite(fraction) and 0.0 <= fraction <= 1.0):
            raise ValueError("options['shrink_to_fit'] must be a fraction from 0 to 1 (the smallest kept part)")
        out["shrink_to_fit"] = fraction
    if out.get("currency") is not None:
        out["currency"] = str(out["currency"]).strip().upper()
        if not re.fullmatch("[A-Z]{3}", out["currency"]):
            raise ValueError(f"options['currency'] must be a currency's three letters such as EUR, got {opts_in['currency']!r}")
        out["comm_currency"] = str(out.get("comm_currency") or "instrument").strip().lower()
        if out["comm_currency"] not in {"instrument", "account"}:
            raise ValueError("options['comm_currency'] must be 'instrument' or 'account'")
        out["currency_cost_bps"] = float(out.get("currency_cost_bps") or 0.0)
        if not (np.isfinite(out["currency_cost_bps"]) and 0.0 <= out["currency_cost_bps"] < 10_000):
            raise ValueError("options['currency_cost_bps'] must be a number of basis points from 0")
    elif out.get("comm_currency") or out.get("currency_cost_bps"):
        raise ValueError("options 'comm_currency' and 'currency_cost_bps' need options['currency']")
    out["use_prev_bar_for_entries"] = bool(out.get("use_prev_bar_for_entries", True))
    out["entry_quantity_expr_timing"] = entry_quantity_expr_timing
    out["selector_mode"] = selector_mode
    out["rt_rank_mode"] = rank_mode
    out["rt_selection_mode"] = rt_selection_mode
    out["rt_group_caps"] = _as_bool_option("rt_group_caps", False)
    out["ambiguity_mode"] = ambiguity_mode
    out["event_realism"] = event_realism
    out["event_realism_ambiguity_mode"] = event_realism_ambiguity_mode
    out["phase_timing_flush_policy"] = phase_timing_flush_policy
    out["runtime_path_counters"] = _as_bool_option("runtime_path_counters", False)
    out["same_bar_entry_exit"] = same_bar_entry_exit
    out["price_on_market"] = price_on_market
    out["block_same_bar_reentry"] = block_same_bar_reentry
    out["entry_require_flat_prev_close"] = entry_require_flat_prev_close
    out["allow_multi_strategy_same_symbol"] = allow_multi_strategy_same_symbol
    out["allow_opposite_same_sym"] = allow_opposite_same_sym
    out["full_rt_compatibility"] = _as_bool_option("full_rt_compatibility", False)
    if realtest_bundle:
        out["realtest_bundle"] = realtest_bundle
    out["use_library_data_block"] = resolve_library_data_block(opts_in)
    out["liquidate_on_end"] = _as_bool_option("liquidate_on_end", False)
    out["rt_source_lifecycle"] = _as_bool_option("rt_source_lifecycle", False)
    out["account_type"] = opts_in["account_type"]
    if opts_in.get("account_interest_model") == "balances_v1":
        out["account_interest_model"] = "balances_v1"
    if "cash_interest_rate_annual" in opts_in:
        out["cash_interest_rate_annual"] = opts_in["cash_interest_rate_annual"]
    if "margin_interest_rate_annual" in opts_in:
        out["margin_interest_rate_annual"] = opts_in[
            "margin_interest_rate_annual"
        ]
    if "short_borrow_interest_rate_annual" in opts_in:
        out["short_borrow_interest_rate_annual"] = opts_in[
            "short_borrow_interest_rate_annual"
        ]
    if "short_proceeds_interest_rate_annual" in opts_in:
        out["short_proceeds_interest_rate_annual"] = opts_in[
            "short_proceeds_interest_rate_annual"
        ]
    out["allow_negative_free_cash"] = _as_bool_option("allow_negative_free_cash", False)
    try:
        out["entry_order_days"] = int(out.get("entry_order_days", 1))
    except (TypeError, ValueError):
        raise TypeError("options['entry_order_days'] must be an int >= 0") from None
    if int(out["entry_order_days"]) < 0:
        raise ValueError("options['entry_order_days'] must be >= 0")
    v = opts_in.get("entry_order_calendar_days", None)
    if v is None:
        out["entry_order_calendar_days"] = None
    else:
        try:
            days = int(v)
        except (TypeError, ValueError):
            raise TypeError("options['entry_order_calendar_days'] must be an int >= 1 or None") from None
        if days < 1:
            raise ValueError("options['entry_order_calendar_days'] must be >= 1 or None")
        out["entry_order_calendar_days"] = int(days)
    out["library"] = lib
    if "tf_data" in opts_in:
        out["tf_data"] = opts_in.get("tf_data")
    if "session_boundary_time" in opts_in:
        out["session_boundary_time"] = opts_in.get("session_boundary_time")

    def _as_nonneg_bps(key: str, default: float) -> float:
        v = opts_in.get(key, default)
        try:
            f = float(v)
        except (TypeError, ValueError):
            if strict_money:
                raise TypeError(f"options[{key!r}] must be a float (bps)")
            _warn_coercion(key, v, default)
            return float(default)
        if not (f == f and abs(f) != float("inf")):
            if strict_money:
                raise ValueError(f"options[{key!r}] must be finite")
            _warn_coercion(key, v, default)
            return float(default)
        if f < 0.0:
            if strict_money:
                raise ValueError(f"options[{key!r}] must be >= 0")
            _warn_coercion(key, v, 0.0)
            return 0.0
        return float(f)

    out["slippage_bps"] = _as_nonneg_bps("slippage_bps", 0.0)
    out["fee_bps"] = _as_nonneg_bps("fee_bps", 0.0)
    # WS3.2.c: per-contract initial margin + maintenance fraction (default OFF => byte-identical).
    out["futures_margin"] = _as_nonneg_bps("futures_margin", 0.0)
    out["maintenance_margin_frac"] = _as_nonneg_bps("maintenance_margin_frac", 0.5)
    # WS3.4.a: contract multiplier (dollars-per-point). Default 1.0 => byte-identical for
    # equities/crypto. Must be a finite, strictly-positive float; coerce bad/non-positive to 1.0.
    _pv = opts_in.get("point_value", 1.0)
    # G-2: a Mapping is a per-symbol capability REQUEST, never a typo, so it is rejected even
    # on the non-strict path. Coercing it to 1.0 with a warning meant a user who declared the
    # ES multiplier of 50 per symbol — exactly what the financial-realism matrix asks for —
    # silently ran futures at one dollar a point across sizing, exposure, marks, PnL and
    # financing. 1.0 is never the right answer to "I told you the multiplier".
    if isinstance(_pv, Mapping):
        raise TypeError(
            "options['point_value'] is a per-symbol mapping, but this option accepts a "
            "scalar multiplier. Imported heterogeneous books use SymInfoFile metadata. Coercing this to 1.0 "
            "would silently misprice every contract."
        )
    try:
        _pv = float(_pv)
    except (TypeError, ValueError):
        if strict_money:
            raise TypeError("options['point_value'] must be a float")
        _warn_coercion("point_value", opts_in.get("point_value"), 1.0)
        _pv = 1.0
    if not np.isfinite(_pv) or _pv <= 0.0:
        # RUN-02: refused even when non-strict; a zero, negative or NaN multiplier is never 1.0
        raise ValueError(f"options['point_value'] must be a finite float > 0, got {_pv!r}")
    out["point_value"] = float(_pv)
    # WS3.3.b: spill remainder policy. "carry" (default) keeps the unfilled spill remainder working
    # across bars (landed behavior, byte-identical); "cancel" drops the remainder once the order's
    # first capped slice has filled (only the signal/first-fill bar's slice fills). Unknown -> "carry".
    _rp = (
        str(opts_in.get("volume_overflow_remainder_policy", "carry") or "carry")
        .strip()
        .lower()
    )
    if _rp not in {"carry", "cancel"}:
        if strict_money:
            raise ValueError("options['volume_overflow_remainder_policy'] must be one of {'carry','cancel'}")
        _warn_coercion("volume_overflow_remainder_policy", opts_in.get("volume_overflow_remainder_policy"), "carry")
        _rp = "carry"
    out["volume_overflow_remainder_policy"] = _rp
    # WS3.4.c: roll_cost_bps is a multiplicative scale on the caller-supplied futures_roll_cost
    # price-point matrix (NOT spec-3.4.b notional-bps roll-date detection). ROLL-3: unset/None =>
    # 1.0x scale; an explicit 0 => no roll cost; an invalid value falls back to unset (1.0x).
    out.pop("roll_cost_bps", None)
    if opts_in.get("roll_cost_bps") is not None:
        try:
            _roll_bps = float(opts_in["roll_cost_bps"])
        except (TypeError, ValueError):
            _roll_bps = float("nan")
        if np.isfinite(_roll_bps) and _roll_bps >= 0.0:
            out["roll_cost_bps"] = _roll_bps
        elif strict_money:
            raise ValueError("options['roll_cost_bps'] must be a finite float >= 0 (bps)")
        else:
            _warn_coercion("roll_cost_bps", opts_in["roll_cost_bps"], None)
    # WS3.3.c: named market-impact model (linear / sqrt participation impact) composing additively
    # with the landed slippage stack. Default "none" => no extra term => byte-identical. Unknown ->
    # "none". coef is a non-negative scale (0 => inert).
    # RUN-03 / DRV1-03: an unknown cost model is refused even when non-strict, like fee_model:
    # it would silently run uncosted.
    _im = str(opts_in.get("impact_model", "none") or "none").strip().lower()
    if _im not in {"none", "linear", "sqrt"}:
        raise ValueError(
            f"options['impact_model'] must be one of {{'none','linear','sqrt'}}, got {_im!r}"
        )
    out["impact_model"] = _im
    _sm = str(opts_in.get("slippage_model", "none") or "none").strip().lower()
    if _sm not in {"none", "fixed", "sqrt_impact"}:
        raise ValueError(
            f"options['slippage_model'] must be one of {{'none','fixed','sqrt_impact'}}, got {_sm!r}"
        )
    out["slippage_model"] = _sm
    out["impact_model_coef"] = _as_nonneg_bps("impact_model_coef", 0.0)
    out["event_realism_spread_slippage_factor"] = _as_nonneg_bps(
        "event_realism_spread_slippage_factor", 0.5
    )
    out["event_realism_participation_bps"] = _as_nonneg_bps(
        "event_realism_participation_bps", 25.0
    )
    out["rt_fillprice_pre_fee"] = _as_bool_option("rt_fillprice_pre_fee", True)
    out["rt_skip_zero_volume_fills"] = _as_bool_option("rt_skip_zero_volume_fills", False)
    out["rt_default_tick"] = _as_bool_option("rt_default_tick", False)

    out["shared_cash"] = _as_bool_option("shared_cash", True)
    out["realtest_cost_semantics"] = _as_bool_option("realtest_cost_semantics", False)
    out["use_combined_equity"] = _as_bool_option("use_combined_equity", True)
    out["allow_legacy_combined_identity"] = _as_bool_option("allow_legacy_combined_identity", False)
    out["alloc_uses_prev_close_equity"] = _as_bool_option("alloc_uses_prev_close_equity", False)
    out["setupskip_uses_prev_close_equity"] = _as_bool_option("setupskip_uses_prev_close_equity", False)
    try:
        qty_round_step = float(opts_in.get("qty_round_step", 0.0))
    except (TypeError, ValueError):
        raise TypeError("options['qty_round_step'] must be a float") from None
    if not (qty_round_step == qty_round_step and abs(qty_round_step) != float("inf")):
        raise ValueError("options['qty_round_step'] must be finite")
    if qty_round_step < 0.0:
        raise ValueError("options['qty_round_step'] must be >= 0")
    out["qty_round_step"] = float(qty_round_step)

    # A.2: per-fill-type slippage
    out["open_slip_bps"] = _as_nonneg_bps("open_slip_bps", 0.0)
    out["close_slip_bps"] = _as_nonneg_bps("close_slip_bps", 0.0)
    out["stop_slip_bps"] = _as_nonneg_bps("stop_slip_bps", 0.0)
    out["limit_slip_bps"] = _as_nonneg_bps("limit_slip_bps", 0.0)

    # A.3: fee model
    fee_model = (
        str(opts_in.get("fee_model", "price_impact") or "price_impact").strip().lower()
    )
    if fee_model not in {"price_impact", "commission"}:
        # Refused even when non-strict, matching the futures `point_value` decision. Downgrading
        # to 'price_impact' silently disables commission charging: the run completes, reports a
        # plausible equity curve, and is simply uncosted, with the mistake invisible in the
        # result. A misspelled model is never a request to trade for free, and non-strict mode
        # is meant to tolerate imperfect *data*, not to quietly rewrite an economic control.
        raise ValueError(
            f"options['fee_model'] must be 'price_impact' or 'commission', got {fee_model!r}. "
            "An unrecognised model would silently disable costing, so the run is refused rather "
            "than reporting uncosted results."
        )
    out["fee_model"] = fee_model
    out["entry_fee_rate"] = _as_nonneg_bps("entry_fee_rate", 0.0)
    out["exit_fee_rate"] = _as_nonneg_bps("exit_fee_rate", 0.0)
    out["commission_fixed"] = _as_nonneg_bps("commission_fixed", 0.0)
    # Legacy alias: commission_rate sets both entry and exit
    cr = opts_in.get("commission_rate", None)
    if cr is not None:
        try:
            cr_f = float(cr)
        except (TypeError, ValueError):
            if strict_money:
                raise TypeError("options['commission_rate'] must be a float")
            _warn_coercion("commission_rate", cr, 0.0)
            cr_f = 0.0
        if cr_f >= 0.0:
            if "entry_fee_rate" not in opts_in:
                out["entry_fee_rate"] = cr_f
            if "exit_fee_rate" not in opts_in:
                out["exit_fee_rate"] = cr_f
        else:
            # Negative, or NaN -- which also fails the comparison above. Both used to fall
            # through here silently, leaving entry and exit rates at zero: a declared cost
            # became no cost with nothing reported, even under strict_exceptions. That is the
            # same fail-open shape as Bug 31, and the alias was the one cost input that never
            # got the finite/non-negative check its target fields receive.
            if strict_money:
                raise ValueError(
                    f"options['commission_rate'] must be finite and non-negative, got {cr!r}"
                )
            _warn_coercion("commission_rate", cr, 0.0)

    # A.4: working order fill priority
    wop = str(opts_in.get("working_order_priority", "none") or "none").strip().lower()
    if wop not in {"creation", "score", "none"}:
        raise ValueError("options['working_order_priority'] must be one of {'creation','score','none'}")
    out["working_order_priority"] = wop

    # A.5: price rounding
    out["price_round_step"] = _as_nonneg_bps("price_round_step", 0.0)
    out["price_round_step_ge1"] = _as_nonneg_bps("price_round_step_ge1", 0.0)
    out["price_round_step_lt1"] = _as_nonneg_bps("price_round_step_lt1", 0.0)
    # price_round_step as shorthand for both
    prs = float(out["price_round_step"])
    if prs > 0.0:
        if float(out["price_round_step_ge1"]) == 0.0:
            out["price_round_step_ge1"] = prs
        if float(out["price_round_step_lt1"]) == 0.0:
            out["price_round_step_lt1"] = prs

    # A.7: qty rounding extensions
    qrm = str(opts_in.get("qty_round_mode", "floor") or "floor").strip().lower()
    if qrm not in {"floor", "ceil", "round"}:
        raise ValueError("options['qty_round_mode'] must be one of {'floor','ceil','round'}")
    out["qty_round_mode"] = qrm
    out["qty_min"] = _as_nonneg_bps("qty_min", 0.0)
    out["qty_lot_size"] = _as_nonneg_bps("qty_lot_size", 0.0)

    # B.2: category cap
    try:
        out["max_same_cat"] = int(opts_in.get("max_same_cat", 0) or 0)
    except (TypeError, ValueError):
        if strict_money:
            raise TypeError("options['max_same_cat'] must be an int")
        _warn_coercion("max_same_cat", opts_in.get("max_same_cat"), 0)
        out["max_same_cat"] = 0

    # B.3: dollar capacity caps
    def _as_float_or_inf(key: str, default: float = float("inf")) -> float:
        v = opts_in.get(key, default)
        if v is None:
            return float(default)
        try:
            return float(v)
        except (TypeError, ValueError):
            if strict_money:
                raise TypeError(f"options[{key!r}] must be a float")
            _warn_coercion(key, v, default)
            return float(default)

    out["max_invested"] = _as_float_or_inf("max_invested")
    out["max_long_invested"] = _as_float_or_inf("max_long_invested")
    out["max_short_invested"] = _as_float_or_inf("max_short_invested")
    out["min_free_cash"] = _as_nonneg_bps("min_free_cash", 0.0)

    # B.4: per-bar entry caps
    try:
        _raw_entries = opts_in.get("max_new_entries")
        out["max_new_entries"] = 1_000_000 if _raw_entries is None else int(_raw_entries)  # RUN-07: 0 is 0
    except (TypeError, ValueError):
        if strict_money:
            raise TypeError("options['max_new_entries'] must be an int")
        _warn_coercion("max_new_entries", opts_in.get("max_new_entries"), 1_000_000)
        out["max_new_entries"] = 1_000_000
    try:
        _raw_entries = opts_in.get("max_new_entries_per_strategy")
        out["max_new_entries_per_strategy"] = 1_000_000 if _raw_entries is None else int(_raw_entries)  # RUN-07: 0 is 0
    except (TypeError, ValueError):
        if strict_money:
            raise TypeError("options['max_new_entries_per_strategy'] must be an int")
        _warn_coercion(
            "max_new_entries_per_strategy",
            opts_in.get("max_new_entries_per_strategy"),
            1_000_000,
        )
        out["max_new_entries_per_strategy"] = 1_000_000

    # B.5: StatsGroup exited mode
    sg_mode = (
        str(opts_in.get("statsgroup_exited_this_bar_mode", "free") or "free")
        .strip()
        .lower()
    )
    if sg_mode not in {"free", "blocked"}:
        raise ValueError("options['statsgroup_exited_this_bar_mode'] must be one of {'free','blocked'}")
    # Legacy alias
    if (
        "statsgroup_count_exited_this_bar" in opts_in
        and "statsgroup_exited_this_bar_mode" not in opts_in
    ):
        sg_mode = (
            "blocked" if bool(opts_in["statsgroup_count_exited_this_bar"]) else "free"
        )
    out["statsgroup_exited_this_bar_mode"] = sg_mode

    # C.1 / G.5
    out["exit_before_alloc"] = _as_bool_option("exit_before_alloc", False)

    refuse_look_ahead_options(out)

    return out


def refuse_look_ahead_options(options: Mapping[str, Any]) -> None:
    """Wave Q4: options that let a decision read data from later in its own bar are refused, not ignored.
    validate_photon_options and run_simulation (for direct driver callers) both call this."""

    def on(key: str) -> bool:
        value = options.get(key, False)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value) if value is not None else False

    def text(key: str) -> str:
        return str(options.get(key) or "").strip().lower()

    look_ahead = []
    if on("exit_before_alloc"):
        look_ahead.append("exit_before_alloc=True fills intrabar ExitStop/ExitLimit exits before the bar's "
                          "opening allocation, so an open-time entry uses capacity freed later in that bar")
    if on("rt_stage_cap_to_free_slots"):
        look_ahead.append("rt_stage_cap_to_free_slots=True gives the opening allocation slots freed by later "
                          "intrabar exits (it acted only with exit_before_alloc)")
    if text("exit_order_expr_timing") == "current_bar":
        look_ahead.append("exit_order_expr_timing='current_bar' computes intrabar stop and limit levels from "
                          "the bar they trade in (its high, low and close); use 'prior_bar'")
    # entry_quantity_expr_timing='fill_bar' is checked per strategy at compile time (Wave D5): allowed when the
    # quantity formula reads only the fill bar's open and earlier bars.
    if look_ahead:
        raise ValueError("Look-ahead options are refused: " + "; ".join(look_ahead) + ".")


def refuse_point_value_conflict(options: Mapping[str, Any], metadata: Mapping[str, Any] | None) -> None:
    """Refuse an explicit scalar ``point_value``/``PointValue`` that differs from a point value declared in
    ``instrument_metadata_by_symbol``: the scalar is the value of undeclared symbols, so a differing one is a
    contradiction. Imported economics keep their own rule (``resolve_backtest_point_value``)."""
    explicit = options.get("point_value", options.get("PointValue"))
    if explicit is None or isinstance(explicit, Mapping) or (options.get("realtest_data_bindings") or {}).get("economics"):
        return
    try:
        scalar = float(explicit)
    except (TypeError, ValueError):
        return  # the scalar's own coercion reports it
    conflicting = sorted(
        (str(symbol), float(meta.get("point_value", meta.get("multiplier"))))
        for symbol, meta in dict(metadata or {}).items()
        if isinstance(meta, Mapping) and meta.get("point_value", meta.get("multiplier")) is not None
        and abs(float(meta.get("point_value", meta.get("multiplier"))) - scalar) > 1e-9
    )
    if conflicting:
        raise ValueError(
            f"options['point_value']={scalar:g} conflicts with the point values declared in "
            f"instrument_metadata_by_symbol: {conflicting}. Each declared symbol takes its own value and the "
            "scalar is the value of undeclared symbols: drop the scalar or make it match."
        )


def resolve_backtest_point_value(
    options: Mapping[str, Any],
    instrument_metadata: Mapping[str, Any] | None = None,
    symbols: Sequence[str] | None = None,
) -> float | np.ndarray:
    """The run's point value: a scalar for a homogeneous run, else one value per symbol.

    Point values declared in ``instrument_metadata_by_symbol`` (``point_value`` or ``multiplier``)
    apply to their symbols on every path; the others take the run's scalar ``point_value``.
    Imported RealTest economics keep their own rule (undeclared symbols 1, an explicit conflicting
    scalar refused)."""
    point_value_options = {
        key: value for key, value in options.items()
        if key in {"point_value", "PointValue", "strict_exceptions"}
    }
    point_value = float(validate_photon_options(point_value_options, strict=True)["point_value"])
    declared = {
        str(symbol): float(meta.get("point_value", meta.get("multiplier")))
        for symbol, meta in (instrument_metadata or {}).items()
        if isinstance(meta, Mapping)
        and meta.get("point_value", meta.get("multiplier")) is not None
    }
    names = [str(symbol) for symbol in (() if symbols is None else symbols)]
    if (options.get("realtest_data_bindings") or {}).get("economics"):
        values = np.asarray([declared.get(symbol, 1.0) for symbol in names], dtype=np.float64)
        if values.size:
            explicit = options.get("point_value", options.get("PointValue"))
            if explicit is not None and np.any(values != float(explicit)):
                raise ValueError("Explicit point_value conflicts with imported SymInfoFile PointValue")
            if not np.all(np.isfinite(values) & (values > 0.0)):
                raise ValueError("Imported PointValue must be finite and positive")
            if np.all(values == values[0]):
                return float(values[0])
            return values
    if not declared:
        return point_value
    if not all(math.isfinite(value) and value > 0.0 for value in declared.values()):
        raise ValueError(f"instrument_metadata_by_symbol point values must be finite and positive: {declared}")
    if symbols is None:
        values = np.asarray(sorted(set(declared.values()) | {point_value}), dtype=np.float64)
        if values.size > 1:
            raise ValueError("instrument_metadata_by_symbol declares point values that differ from the run's "
                             f"scalar point_value={point_value}, and no symbol order was given to apply them")
        return point_value
    values = np.asarray([declared.get(symbol, point_value) for symbol in names], dtype=np.float64)
    if not values.size or np.all(values == values[0]):
        return float(values[0]) if values.size else point_value
    return values


__all__ = [
    "drop_removed_engine_options",
    "realtest_bundle_active",
    "reject_unknown_photon_options",
    "resolve_backtest_point_value",
    "validate_photon_options",
]
