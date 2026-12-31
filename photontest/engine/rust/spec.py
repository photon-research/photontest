"""Build the Rust core's portfolio spec and columnar data from normalized inputs, and assemble results.

Phase 2 slice (P2_ENGINE.md): anything outside it raises ``RustUnsupported`` so the whole run stays on Python.
"""
from __future__ import annotations

import functools
import gc
import json
import os
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from photontest.dsl_field_contract import TARGET_EVENT_FIELDS, target_event_formulas
from photontest.engine import orders_mode
from photontest.engine.driver_runtime import (RT_INTRADAY_EQUITY_READS, coerce_runtime_float_option,
                                           perpetual_funding_without_rates)
from photontest.engine.strategy_numbers import (BOOK_OFFSET_MAX_BARS, LAGGED_STATISTIC_MAX_BARS, LAGGED_STATISTICS,
                                                 OWNER_CASHLIST_EQUITY_SERIES, STATISTIC_SERIES)
from photontest.engine.group_limits import CAP_ALIASES
from photontest.engine.rust.dispatch import ORDERS_STEP_INPUTS, RustUnsupported, not_live
from photontest.expr_ast import Expr
from photontest.order_timing import normalize_exit_rule_time

_CORE_CALLED = False


def core_called() -> bool:
    """Whether this process has run the Rust core (its thread pool then exists; see research.forked)."""
    return _CORE_CALLED


BAR_MS = {"1m": 60_000, "2m": 120_000, "5m": 300_000, "10m": 600_000, "15m": 900_000, "20m": 1_200_000,
          "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "8h": 28_800_000, "1d": 86_400_000}
INTRADAY = frozenset(BAR_MS) - {"1d"}
_DAY_MS = 86_400_000


def bar_days(starts_ms: Any, bar_ms: int) -> np.ndarray:
    """Each bar's UTC day (its midnight, in ms), as rust_core data::bar_day: an intraday bar belongs to the day of its
    end instant (one ending at midnight closes the day before; one crossing midnight belongs to the day it ends
    in); a daily or coarser bar keeps its start day. ``starts_ms``: the bars' start times, as the core's ``t``."""
    starts_ms = np.asarray(starts_ms, dtype=np.int64)
    instant = starts_ms + (bar_ms - 1) if bar_ms < _DAY_MS else starts_ms
    return instant // _DAY_MS * _DAY_MS
_NEW_BAR_SIZES = frozenset({"1m", "2m", "10m", "15m", "20m", "4h", "8h"})  # 2026-11-17; checked for UTC-day tiling

# Portfolio and cross-strategy reads the Rust core evaluates, per field; any other is refused (it would read 0).
_PORTFOLIO_READS = {
    "entry_setup": {"fn:extern@", "agg:positionsum", "agg:ordersum"},
    "setup_skip": {"fn:combined", "fn:ordersum", "fn:positionsum", "portfolio:symbol_side_count", "portfolio:own_order_fraction", "portfolio:netexp",
                   "agg:positionsum", "agg:ordersum"},
    # Decision-time book reads (strategy_numbers.reads_book): the book at the formula bar's close.
    "max_new_positions": {"agg:positionsum", "agg:ordersum", "portfolio:poscount", "portfolio:s.positions"},
    "max_setups": {"portfolio:poscount", "portfolio:s.positions"},  # compiler.py maps S.Positions to PosCount
    "entry_skip": {"fn:extern@"},
    "quantity_expr": {"portfolio:rtwinamt", "portfolio:equity", "fn:extern@"},
    # E1c: QtyFinal reads the strategy's sizing equity and its Cash (with Shares and Side)
    "qty_final": {"portfolio:equity", "portfolio:cash"},
    "reduce": {"portfolio:equity", "portfolio:s.alloc"},
    # C26 (W4.5): a Slippage formula reads the strategy's live Cash and the bar's equity base at the fill ([PY] kernel
    # _slippage_value: _strat_cash, A_EQ_BASE)
    "slippage": {"portfolio:cash", "portfolio:equity", "portfolio:poscount", "portfolio:s.positions", *(
        f"portfolio:{prefix}{name}" for prefix in ("", "s.") for name in ("netexp", "longexp", "shortexp", "grossexp"))},
}
_DAILY_STATISTICS = {f"portfolio:rt{name}" for name in (
    "number", "startequity", "exposure", "tweq", "netpct", "ddpct", "dddlr", "ddbars",
    "maxddpct", "maxdddlr", "maxddbars", "entries", "exits", "wins", "losses", "winamt", "lossamt",
    "winpct", "losspct", "winpctalloc", "losspctalloc", "prevwinamt", "prevwinpct", "prevexits",
    "preventries", "prevnetpct", "prevtweq")}
for _field in ("quantity_expr", "setup_skip", "exit_rule", "exit_qty", "exit_stop_qty", "exit_limit_qty"):
    _PORTFOLIO_READS.setdefault(_field, set()).update(_DAILY_STATISTICS | {"fn:extern@"})
_PORTFOLIO_READS["exit_rule"].update({"agg:positionsum", "agg:ordersum"})
# The equity statistics settle at each closed bar, so a decision field reads the value at the previous close
# whatever it is (entry formulas, EntrySkip, a MaxNewPos rule): brakes in any of them (plan batch 3, R3). The
# trade-count statistics keep their exit/entry period split and stay with the fields above.
_EQUITY_STATISTICS = {f"portfolio:rt{name}" for name in (
    "number", "startequity", "tweq", "netpct", "ddpct", "dddlr", "ddbars", "maxddpct", "maxdddlr", "maxddbars",
    "prevnetpct", "prevtweq")}
# StdDev(S.NetPct, n) (strategy_numbers.netpct_stddev_bars) reads the equity statistics' history.
_EQUITY_STATISTICS.add("portfolio:rtnetpctstddev")
_DAILY_STATISTICS.add("portfolio:rtnetpctstddev")
# S.Equity[k] / S.Alloc[k] (strategy_numbers.STATISTIC_SERIES) are settled rows of the same history (543); daily only
_EQUITY_STATISTICS.update({"portfolio:rtequity", "portfolio:rtalloc"})
_DAILY_STATISTICS.update({"portfolio:rtequity", "portfolio:rtalloc"})
for _field in ("quantity_expr", "setup_skip", "exit_rule", "exit_qty", "exit_stop_qty", "exit_limit_qty"):
    _PORTFOLIO_READS[_field].update({"portfolio:rtnetpctstddev", "portfolio:rtequity", "portfolio:rtalloc"})
for _field in ("entry_setup", "entry_skip", "max_new_positions"):
    _PORTFOLIO_READS[_field].update(_EQUITY_STATISTICS | {"fn:extern@"})
# Statistics an Extern(@group, ...) reads over a StatsGroup of more than one strategy (compiler.py): the group's own
# equity statistics, and WinAmt/Exits/FuturesMargin/RollCosts summed over its members.
_MULTI_GROUP_STATISTICS = {f"portfolio:rt{name}" for name in (
    "tweq", "netpct", "ddpct", "dddlr", "ddbars", "maxddpct", "maxdddlr", "maxddbars", "prevnetpct", "prevtweq",
    "netpctstddev", "winamt", "exits", "futuresmargin", "rollcosts", "equity", "alloc")}
_GROUP_CAP_KEYS = ("max_positions", "max_gross_exposure", "max_net_exposure", "min_net_exposure")
_GROUP_CAP_FIELD_NAMES = tuple(f"group_{cap}" for cap in _GROUP_CAP_KEYS)
_GROUP_BOOK_CAPS = ("max_positions", "max_new_positions", "max_gross_exposure", "max_net_exposure",
                    "min_net_exposure", "max_invested", "max_long_invested", "max_short_invested", "max_long_exposure",
                    "max_short_exposure")
# dollars counted at the order, never on a target or a pyramid
_ORDER_BOOK_CAPS = ("max_new_invested", "max_new_exposure", "max_net_invested", "min_net_invested",
                    "max_category_exposure", "max_category_invested")
for _cap in _GROUP_CAP_KEYS:  # a formula group cap reads what a MaxNewPos rule reads
    _PORTFOLIO_READS[f"group_{_cap}"] = set(_PORTFOLIO_READS["max_new_positions"])
# Row 7: a book-reading StatsGroup MaxEntries rule (strategy_numbers.max_entries_reads_book) reads the live book's
# positions and S.Positions (the members' count) at the period's first fill attempt; OrderSum there stays refused.
_PORTFOLIO_READS["group_max_entries"] = {"agg:positionsum", "portfolio:poscount", "portfolio:s.positions"}
# Cash is an allocator scalar in entry fields and a live snapshot in exit fields.
for _field in ("entry_skip", "setup_skip", "max_setups", "quantity_expr", "exit_rule", "exit_stop",
               "exit_limit", "exit_qty", "exit_stop_qty", "exit_limit_qty"):
    _PORTFOLIO_READS.setdefault(_field, set()).update({"portfolio:cash", "fn:extern@"})
# Gap batch C (R3/R4): EntrySkip and Quantity read NetExp and its parts on the bar's opening book (driver.py
# net_exp_open: the positions after the open's exits at the decision close over the decision-cap equity, before any
# entry fill of the bar) and PosCount live (driver.py np.count_nonzero(state.active[si])). A MaxNewPos formula and a
# formula StatsGroup cap read the account Cash of the decision-close book (8a finding 2; the core's close_cash).
# Timing table: docs/specs/RUST_CORE_SEMANTICS.md, gap batch C.
_OPEN_BOOK = {f"portfolio:{prefix}{name}" for prefix in ("", "s.") for name in ("netexp", "longexp", "shortexp",
                                                                                   "grossexp")}
_LIVE_COUNTS = {"portfolio:poscount", "portfolio:s.positions"}
for _field in ("entry_skip", "quantity_expr"):
    # PositionSum: the live book (EntrySkip at the check, Quantity at allocation); OrderSum stays refused
    _PORTFOLIO_READS[_field].update(_OPEN_BOOK | _LIVE_COUNTS | {"agg:positionsum"})
for _field in ("max_new_positions", *_GROUP_CAP_FIELD_NAMES):
    _PORTFOLIO_READS[_field].add("portfolio:cash")
for _field in ("quantity_expr", "setup_skip", "exit_rule", "futures_margin", "roll_cost"):
    _PORTFOLIO_READS.setdefault(_field, set()).update({
        "portfolio:rtfuturesmargin", "portfolio:rtprevfuturesmargin",
        "portfolio:rtrollcosts", "portfolio:rtprevrollcosts", "portfolio:rtfuturesmarginprev",
        "portfolio:rtrollcostsprev", "fn:extern@"})

# E3b: S.Alloc is the sizing equity in the sizing fields; OwnEquity is live at each read; the invested notionals are the
# last completed bar's whatever the field. Other fields read a different equity ([PY] eq_ref_ by phase) and stay refused.
_OWN_EQUITY_READS = {"portfolio:ownequity", "portfolio:own_equity"}
_INVESTED_READS = {"portfolio:rtinvested", "portfolio:rtlonginv", "portfolio:rtshortinv"}
for _field in ("quantity_expr", "qty_final"):
    _PORTFOLIO_READS[_field].add("portfolio:s.alloc")
for _field in ("quantity_expr", "qty_final", "entry_skip", "exit_rule"):
    _PORTFOLIO_READS[_field].update(_OWN_EQUITY_READS)
# C26 (W4.5): EntrySkip reads Equity (the strategy's sizing equity, [PY] _entry_skip_blocks eq_base_combined or
# eq_base_strat) and AccountEquity (the account's cash plus its real positions at the formula bar's close,
# [PY] _account_equity_value; engine.rs account_equity)
_PORTFOLIO_READS["entry_skip"].update({"portfolio:equity", "portfolio:accountequity", "portfolio:account_equity"})
# C26 (W4.5): a Commission formula reads Equity as the account cash at the fill, after a RealTest fill's principal and
# before a Python selector's ([PY] kernel _fill_commission A_CASH + entry_principal_delta; engine.rs with_fee_cash)
_PORTFOLIO_READS["commission"] = {"portfolio:equity"}
for _field in ("quantity_expr", "setup_skip", "exit_rule", "exit_qty", "exit_stop_qty", "exit_limit_qty"):
    _PORTFOLIO_READS[_field].update(_INVESTED_READS)
# Event-timed targets: each event's formula is a target quantity formula and gets every check of one.
_TARGET_FORMULAS = ("quantity_expr", *TARGET_EVENT_FIELDS.values())
for _field in _TARGET_FORMULAS[1:]:
    _PORTFOLIO_READS[_field] = set(_PORTFOLIO_READS["quantity_expr"])
# An ordinary Quantity reads AccountEquity ([PY] driver._account_equity_value, engine.rs account_equity) and S.M2M
# (the strategy snapshot's mark-to-market, [PY] _sizing_position_kwargs strat_m2m_; engine.rs own_m2m) at its formula
# bar. Added after the target event fields' copy: a target formula's reads are _target_spec's.
_ACCOUNT_EQUITY_READS = {"portfolio:accountequity", "portfolio:account_equity"}
_STRATEGY_M2M_READS = {"portfolio:s.m2m", "portfolio:strategym2m", "portfolio:strategy_m2m", "portfolio:strat_m2m"}
_PORTFOLIO_READS["quantity_expr"].update(_ACCOUNT_EQUITY_READS | _STRATEGY_M2M_READS)
# 543 P1-b6 (rows 12, 27): the reads of a runtime StrategyScore, EntryScore and SetupScore where both cores read one
# value: the settled equity statistics (also periods back; settled at the last close, whichever moment of the bar
# reads them) and, for StrategyScore and EntryScore, NetExp and its parts on the bar's opening book ([PY] driver.py
# net_exp_open, set once per bar; engine.rs open_book). [PY]'s SetupScore contract reads no bare runtime identifier
# (dsl_field_contract.py setup_score), only scopes, so there Extern(@scope, statistic) too; [PY] refuses Extern in
# StrategyScore and EntryScore (compiler.py _assert_supported_extern_contract, _runtime_score_ast). The live counts,
# Cash, Equity, the book totals and SetupSum read state that moves within the bar on one core and not the other:
# refused by name.
_RUNTIME_SCORE_LABELS = {"strategy_score": "StrategyScore", "entry_score": "EntryScore", "setup_score": "SetupScore"}
_RUNTIME_SCORE_READS = {"strategy_score": _EQUITY_STATISTICS | _OPEN_BOOK,
                        "entry_score": _EQUITY_STATISTICS | _OPEN_BOOK,
                        "setup_score": _EQUITY_STATISTICS | {"fn:extern@"}}
for _field, _reads in _RUNTIME_SCORE_READS.items():
    _PORTFOLIO_READS.setdefault(_field, set()).update(_reads)

# Resolved engine options that may differ from Python's defaults, with the values the Rust core implements
# (None = any value). Any other option that differs from its default refuses the run.
_ALLOWED_OPTIONS: dict[str, Any] = {
    "target_policy": None, "realtest_bundle": None,
    "allocator_mode": {"realtest", "sequential", "fast"},  # validation maps fast to sequential by default
    "selector_mode": {"realtest", "sequential"}, "rt_selection_mode": {"default", "turns"},
    "rt_rank_mode": {"default", "realtest"},  # lower.py ranks every cross node with it (ties by symbol name)
    "use_prev_bar_for_entries": None,
    "allow_negative_free_cash": None, "liquidate_on_end": None, "fee_model": {"commission"},
    "liquidate_on_symbol_end": {True},
    "allow_multi_strategy_same_symbol": None, "allow_opposite_same_sym": None, "realtest_cost_semantics": None,
    "block_same_bar_reentry": None, "entry_require_flat_prev_close": None,  # allocator admission flags
    "allow_exit_rule_on_entry_bar": None,  # engine.rs: the rule sites skip a position on its entry's fill bar
    "min_free_cash": None,  # portfolio_spec checks the forms (RealTest selector: [PY] warns and ignores it)
    "missed_entry_window_rows": {0},  # the core has no carry rule yet: only "off" is supported
    "rt_group_caps": None, "rt_source_lifecycle": None, "rt_library_nan_if_condition": None, "rt_execution_warmup": None, "rt_max_per_turn": None,
    "rt_library_use_available_bars": None, "rt_use_available_bars": None, "use_available_bars": None,
    "rt_adx_use_available_bars": None, "rt_adx_seed_mode": None, "ambiguity_mode": None, "same_bar_entry_exit": None,
    "exit_time": None, "max_symbol_exposure": None, "stats_groups": None,
    "allow_unresolved_group_members": None,  # _stats_groups skips the names as compiler.py does, with its warning
    "timeframe": None, "core": None, "bar_core": None, "engine": None, "shared_cash": None, "accrue_funding": None,
    "attribute_funding_per_trade": None,
    "sessions": None, "session_boundary_time": None, "tf_data": None,
    "rt_skip_zero_volume_fills": None, "rt_default_tick": None,
    "start_idx": None,
    # E1: the sizing basis (use_combined_equity, allocation_basis) and capital sizing; _sizing_basis checks the forms
    "use_combined_equity": None, "capital_factor": None, "fixed_sizing_capital": None,
    "qty_round_step": None, "qty_round_mode": None, "qty_lot_size": None, "qty_min": None,
    "library": None, "parameters": None,
    "use_library_data_block": None,  # spec.run checks for modes that affect ranks or allocation
    # C12 (batch B): the flag switches the RealTest bundle (validate_photon_options resolves it into the options above)
    # and, as exposure_mode='weight' and use_library_data_block do, the allocator's SetupSkip exposure guards
    "full_rt_compatibility": None,
    # C12 (batch B): without exit_before_alloc (refused) the SetupSkip divisor is the previous close's equity either way
    # ([PY] setupskip_eq_mtm); the Equity reads it also changes stay refused in SetupSkip
    "setupskip_uses_prev_close_equity": None,
    "working_order_priority": {"none", "creation"},  # C12 (batch B): 'score' reads each fill's current SetupScore
    "slippage_bps": None, "open_slip_bps": None, "close_slip_bps": None,
    "limit_slip_bps": None, "stop_slip_bps": None,
    "slippage_model": {"fixed", "sqrt_impact"}, "slippage_model_bps": None, "slippage_model_coef": None,
    # 543 rows 15 / 50b: the fee in the fill price (fee_model='price_impact') and the participation impact models
    "fee_bps": None, "impact_model": {"linear", "sqrt"}, "impact_model_coef": None,
    # 543 row 10: a market entry without an EntryTime fills at its fill bar's close (portfolio_spec market_close)
    "price_on_market": {"open", "close"},
    "exposure_mode": {"weight", "absolute"}, "max_gross_exposure": None,
    "max_long_net_exposure": None, "max_short_net_exposure": None,
    # E2b: the account net band, the dollar investment caps and the new-entry count (realtest selector only)
    "min_net_exposure": None, "max_net_exposure": None, "max_invested": None, "max_long_invested": None,
    "max_short_invested": None, "max_new_entries": None,
    "enable_leverage": None, "max_leverage": None,
    "shrink_to_fit": None, "idle_cash": None,
    "currency": None, "comm_currency": None, "currency_cost_bps": None,  # economics.currency_spec
    "data_definitions": None, "rt_fillprice_pre_fee": None, "market": None,
    # event_realism's fill blocks; its costs and target mode are refused by name (_event_realism_nodes)
    "event_realism": None, "event_realism_ambiguity_mode": None, "event_realism_spread_slippage_factor": None,
    "event_realism_participation_bps": None,
    # Crypto perpetuals retain the crypto-book path; equity and spot capabilities use the shared validator (spot: long-only and
    # no leverage, refused there exactly as [PY] driver.py refuses them; a long-only book then trades as a cash account).
    "account_model": {"usdt_crypto_linear_perp", "usdt_crypto_spot", "usd_cash_equities", "usd_margin_equities",
                      "usd_futures_margin"},
    "point_value": None, "PointValue": None, "commission_fixed": None, "entry_fee_rate": None, "exit_fee_rate": None,
    # Sizing already uses the previous close's account; the flag only changes alloc_base_mode='cash' (refused).
    "alloc_uses_prev_close_equity": None,
    "futures_margin": None, "FuturesMargin": None, "maintenance_margin_frac": None,
    "maintenance_action_mode": None, "maintenance_max_attempts": None,
    # engine.session_risk: _session_risk_spec (both refused in target mode, as [PY])
    "flatten_bars_before_close": None, "daily_loss_limit": None, "flatten_exit": {"next_open", "session_close"},
    "roll_cost_policy": {"apply", "none"}, "roll_cost_bps": None, "RollCostBps": None,
    "attribute_roll_per_trade": None, "continuous_futures_policy": None,
    "account_type": {"cash", "margin"}, "AccountType": None,
    "account_interest_model": {"off", "balances_v1"}, "account_ledger_audit": None,
    "accounting_audit": None,
    "include_refused_entries": None,
    "include_pnl_attribution": None,
    "cash_interest_rate_annual": None, "margin_interest_rate_annual": None,
    "short_borrow_interest_rate_annual": None, "short_proceeds_interest_rate_annual": None,
    "CashIntPct": None, "MarginIntPct": None, "ShortLoanIntPct": None, "ShortPrcdsIntPct": None,
    "risk_free_rate_series": None, "accrue_financing_interest": None,
    "financing_periods_per_year": None, "long_financing_rate_annual": None, "short_borrow_rate_annual": None,
    "fill_price_round_step": None, "tick_size": None, "TickSize": None,
    # PRS-1 (batch B): the global directional order-price step before PriceRound (engine.rs order_step)
    "price_round_step": None, "price_round_step_ge1": None, "price_round_step_lt1": None,
    "corporate_action_policy": {"none", "separate_actions", "separate_cash_actions", "raw_with_separate_actions"},
    "dividend_policy": {"none", "separate_actions", "separate_cash_actions", "raw_with_separate_actions"},
    "realtest_data_bindings": None,
    "rt_ema_precision_pct": None,  # the import has written it into the calls
    "include_lists": None,  # tagged lists: the shared session windows read them; InList reads the bindings
    "dataset_columns": None,  # close-only timing checks read it (compiler.reads_unopened_bar)
    "dataset_prices": None,  # Prices: provenance (the swap happens on the frame before the run)
    "min_order": {"specs"},  # MinOrder: specs: spec.min_order_nodes (engine.rs below_exchange_minimum)
    # A declared calendar shapes the calendar leaves, which come from the shared bar-context builder
    # (sessions.calendar_columns), and the scheduled clock plans, which come from the shared resolver.
    "calendar": None, "timezone": None,  # spec.run checks the timezone against the source index
    "bar_label": {"start", "end", "close"}, "adjustment_policy": {"unspecified", "raw", "unadjusted", "split_adjusted"},
    # [PY] the shifted bars are in the data; the engine only states the offset in the result's temporal contract
    # (run.py _attach_timeframe_result_contract, which spec.run calls with it). validate_photon_options checks it.
    "bar_offset_minutes": None,
    # Validated at the same frame boundary as run.py coerce_to_cache.
    "data_validation_mode": None,
    "entry_order_days": None,  # 0 (day orders) is checked in portfolio_spec
    "entry_order_calendar_days": None,  # portfolio_spec: the shorter of the two lifetimes (C12, batch B)
    # 1h: the opt-in full-lookback entry price mask (a Photon extension) is not in the core
    "entry_order_price_requires_full_lookback": {False},
    "entry_quantity_expr_timing": None,  # fill_bar: checked per strategy in portfolio_spec
    # G9: providers run in the glue as run.py runs them (spec._feature_provider_outputs).
    "feature_providers": None, "custom_matrices": None,
    # Learn forecasts come from run.py's own preparation (learn_only=True) and enter as input columns (spec.run).
    "learn": None, "learn_export_path": None, "learn_audit": None,
    "learn_primaries": None,  # trade targets' primaries that only the first pass runs (learn.prepass.primary_trades)
    "learn_first_pass": None,  # learn compare: the full script's first pass (learn.prepass.primary_trades)
    "learn_values": None,  # live given forecasts: run.py's preparation returns them unfitted (learn.prepass)
    "weights_log": None,  # live weights steps: read by the weights columns (photontest.tree._live)
    "check_columns": None,  # the default look-ahead check of the script columns (feature_providers resolves it)
    "fold_workers": None,  # weights books: the fold's leaf workers, read by the weights columns (photontest.tree._pool)
    # dated input series and a live step's decision time: read by the columns in the glue (photontest.series)
    "series": None, "series_asof": None, "series_seen": None,
    "target_reduce_only": None,  # live: an owner's reduce-only decision rows (_target_spec, target.rs batch)
    "commission_rate": None, "track_excursions": None, "tweq_enabled": None, "return_portfolio": None, "bars_per_session": None, "trading_days_per_year": None,
    # T3: trim-only scheduled rebalance; _rebalance_spec checks the values as driver.py parses them.
    "rebalance_mode": None, "rebalance_frequency": None, "rebalance_threshold_pct": None,
    "rebalance_target_weights": None,
    "max_volume_participation": None, "exit_volume_participation": None,
    "volume_overflow": {"truncate", "spill"}, "volume_overflow_remainder_policy": {"carry", "cancel"},
}
# E2b account caps in the core's order (strat.rs account_caps) and the values that mean no cap.
_ACCOUNT_CAP_KEYS = ("min_net_exposure", "max_net_exposure", "max_invested", "max_long_invested", "max_short_invested")
_ACCOUNT_CAP_UNSET = {"min_net_exposure": float("-inf"), "max_net_exposure": float("inf"), "max_invested": float("inf"),
                      "max_long_invested": float("inf"), "max_short_invested": float("inf")}


def _account_caps(resolved: Mapping[str, Any]) -> list[float | None]:
    """The finite account caps ([PY] driver.py min_net_scalar, max_net_scalar, max_invested...); None: no cap."""
    out = []
    for key in _ACCOUNT_CAP_KEYS:
        value = resolved.get(key)
        value = _ACCOUNT_CAP_UNSET[key] if value is None else float(value)
        out.append(value if np.isfinite(value) else None)
    return out


def _new_entry_cap(resolved: Mapping[str, Any]) -> int | None:
    """[PY] allocator max_new_entries: real admissions per allocation pass; the default 1,000,000 is no cap here."""
    value = resolved.get("max_new_entries")
    return None if value is None or int(value) >= 1_000_000 else int(value)


# Diagnostic and bookkeeping keys that do not change results.
_IGNORED_OPTION_PREFIXES = ("_", "phase_timing", "allocator_trace", "simulation_subphase", "include_allocator_debug",
                            "trace_strategies", "max_workers", "parallel_indicators", "setup_memory_fraction",
                            "strict_exceptions", "time_index_guard", "result_recording", "analysis_start",
                            "analysis_end", "start_date", "end_date", "instrument_metadata_by_symbol",
                            "symbols_include", "asset_class", "data_source", "flexdata", "input_manifest",
                            "resolved_portfolio", "execution_preview", "loaded_data", "portfolio_config",
                            "shared_indicators", "instrument_metadata_identity")


# The driver's own defaults of options that validate_photon_options leaves out: written out they ask for nothing.
_DRIVER_DEFAULTS = {
    "fill_latency_bars": 0, "pyramid_trailing_stop_pct": 0.0, "alloc_base_mode": "portfolio_equity",
    "alloc_minus_orders": False, "exposure_groups": [], "include_orders": False, "symbol_skip_mode": "warn",
    "include_lists": {}, "strat_data": {}, "exit_stop_time": "intraday", "exit_limit_time": "intraday",
}
_LABELS = ("missing_data_policy", "split_policy")  # the driver reads neither: they only stand in the result's manifest


def _check_options(options: Mapping[str, Any]) -> None:
    from photontest.engine.options import validate_photon_options

    resolved = validate_photon_options(dict(options))
    trace = resolved.get("trace_strategies")
    if (str(trace).strip() if isinstance(trace, str) else bool(trace)) if trace is not None else False:
        # [PY] driver.py records allocator traces (source-allocator-trace.csv) for these strategies; the core has none
        raise RustUnsupported("allocator traces (trace_strategies) run on the Python engine")
    defaults = validate_photon_options({"timeframe": resolved.get("timeframe", "1d")})
    for key, value in resolved.items():
        if key.startswith(_IGNORED_OPTION_PREFIXES) or key == "risk_free_rate_series":
            continue
        if np.ndim(value) and hasattr(value, "__array__"):  # its comparison with the default is no yes or no
            raise RustUnsupported(f"option {key} given as a table is not supported yet")
        if value == defaults.get(key):
            continue
        if key in _LABELS or key in _DRIVER_DEFAULTS and value == _DRIVER_DEFAULTS[key]:
            continue
        if key == "max_net_exposure" and value == float("inf"):
            continue  # driver.py's default for an absent account net cap
        if key in _ACCOUNT_CAP_KEYS and value is not None and float(value) == _ACCOUNT_CAP_UNSET[key]:
            continue  # the cap's own default: no cap

        if key not in _ALLOWED_OPTIONS:
            raise RustUnsupported(f"option {key}={value!r} is not supported yet")
        allowed = _ALLOWED_OPTIONS[key]
        if allowed is not None and value not in allowed:
            raise RustUnsupported(f"option {key}={value!r} is not supported yet")
    for key in ("max_gross_exposure", "max_long_net_exposure", "max_short_net_exposure", *_ACCOUNT_CAP_KEYS):
        value = resolved.get(key)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise RustUnsupported(f"option {key} requires a scalar cap") from None
        if np.isnan(value) or (value < 0.0 and key not in ("min_net_exposure", "max_net_exposure")):
            raise RustUnsupported(f"option {key} requires a nonnegative cap")
    if _account_caps(resolved)[0] is not None and _account_caps(resolved)[1] is not None and (
            _account_caps(resolved)[0] > _account_caps(resolved)[1]):
        raise RustUnsupported("min_net_exposure above max_net_exposure is refused by the Python engine")
    entries = resolved.get("max_new_entries")
    if entries is not None and (not isinstance(entries, (int, np.integer)) or entries < 0):
        raise RustUnsupported("max_new_entries must be a nonnegative integer")
    try:
        leverage = float(resolved.get("max_leverage", 1.0) or 1.0)
    except (TypeError, ValueError):
        raise RustUnsupported("max_leverage must be a finite positive scalar") from None
    if not np.isfinite(leverage) or leverage <= 0.0:
        raise RustUnsupported("max_leverage must be a finite positive scalar")


def _fill_time_statistic_ops() -> frozenset[str]:
    from photontest.engine.strategy_numbers import FILL_TIME_STATISTICS
    return frozenset({f"portfolio:{name}" for name in FILL_TIME_STATISTICS} | {"portfolio:rtnetpctstddev"})


_FILL_TIME_STATISTIC_OPS = _fill_time_statistic_ops()
_FILL_COST_FORMULAS = frozenset({"slippage", "commission", "commission_lifetime_sum"})


def _node_ops(program: Any, root: int) -> set[str]:
    out, seen, stack = set(), set(), [root]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        node = program.nodes[i]
        out.add(node.op)
        stack.extend(node.args)
    return out


def _descendants(program: Any, root: int) -> list[Any]:
    seen, stack, out = set(), [root], []
    while stack:
        node_id = stack.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        out.append(program.nodes[node_id])
        stack.extend(program.nodes[node_id].args)
    return out


# 8b C: with separate split processing [PY] reads a formula's position values in its formula bar's share units. The
# core converts the exit formulas' own position (ExitRule, ExitStop/ExitLimit, ExitQty, ExitTradeValue: FillPrice, the
# watermarks, the shares, FillQty), a scope's Shares through Extern, the exit levels, the entry legs, the order anchors
# and LimitExtra. These reads elsewhere are refused on a run with a split (spec tests below).
_SPLIT_PRICE_READS = frozenset(f"position:{name}" for name in (
    "fill_price", "fillprice", "high_since_entry", "highsinceentry", "highest_since_entry", "highestsinceentry",
    "trailing_high", "trailinghigh", "trail_high", "trailhigh", "low_since_entry", "lowsinceentry",
    "lowest_since_entry", "lowestsinceentry", "trailing_low", "trailinglow", "trail_low", "traillow",
    "close_high_since_entry", "closehighsinceentry", "close_low_since_entry", "closelowsinceentry",
    "unrealized_pnl", "unrealized_pct", "prevexitstop", "prevexitlimit"))
_SPLIT_POSITION_SHARE_READS = frozenset(f"position:{name}" for name in (
    "position_shares", "positionshares", "fill_qty", "fillqty"))
_SPLIT_FILL_SHARE_READS = frozenset(f"position:{name}" for name in ("fill_shares", "fillshares", "shares"))
_SPLIT_EXIT_FIELDS = frozenset({"exit_rule", "exit_stop", "exit_limit", "exit_qty", "exit_stop_qty", "exit_limit_qty",
                                "exit_trade_value"})
# [PY] passes no formula bar to these (driver slippage_eval, RollCost): nothing is converted there
_SPLIT_UNCONVERTED_FIELDS = frozenset({"slippage", "roll_cost"})


def _check_split_unit_reads(strategy: Any, program: Any, fields: Mapping[str, int]) -> None:
    for name, root in fields.items():
        if name in _SPLIT_UNCONVERTED_FIELDS:
            continue
        for node in _descendants(program, root):
            if node.op.startswith("agg:"):
                # [PY] PositionSum/OrderSum items: a position's FillPrice and shares, an order's shares and price
                # (its FillFraction) in the formula bar's units
                orders = node.op == "agg:ordersum"
                item_reads = {op for op in _node_ops(program, node.args[0]) if op.startswith("position:")}
                allowed = {"position:side", "position:stratnum"} | (
                    set() if orders else {"position:fillfraction", "position:bars_held"})
                if item_reads - allowed:
                    raise RustUnsupported(f"{strategy.name}: {name}: a split with PositionSum/OrderSum items reading "
                                          f"{sorted(item_reads - allowed)} is not supported yet")
            elif node.op == "fn:extern@" and node.args:
                inner = {op for op in _node_ops(program, node.args[0]) if op.startswith("position:")}
                if inner & (_SPLIT_PRICE_READS | {"position:fill_qty", "position:fillqty", "position:fill_value",
                                                  "position:fillvalue"}):
                    raise RustUnsupported(f"{strategy.name}: {name}: a split with Extern({node.attr}, ...) reading "
                                          "position prices is not supported yet")
        if name in _SPLIT_EXIT_FIELDS:
            continue
        own = {node.op for node in _outside_items(program, root, skip=("fn:extern@",))}
        refused = _SPLIT_PRICE_READS | _SPLIT_POSITION_SHARE_READS | (
            _SPLIT_FILL_SHARE_READS if name in _TARGET_FORMULAS else frozenset())
        if own & refused:
            # [PY] _eval_runtime_expr converts these whenever a formula bar is given (commission, quantity, entry
            # fields); a Quantity's shares output across a split is not converted in [PY] yet either
            raise RustUnsupported(f"{strategy.name}: {name} reading {sorted(own & refused)} across a split is not "
                                  "supported yet")


def _portfolio_reads(program: Any, root: int) -> set[str]:
    return {op for op in _node_ops(program, root) if op.startswith(("portfolio:", "agg:")) or op in {
        "fn:combined", "fn:ordersum", "fn:positionsum", "fn:setupsum", "fn:extern@"}}
def _reads_book(program: Any, root: int, field: str) -> bool:
    """strategy_numbers.reads_book on the lowered graph (Library items included): a Combined aggregate, or in an
    ExitRule any value aggregate."""
    for node in _descendants(program, root):
        if node.op.startswith("agg:"):
            combined, _symbol = node.attr
            item = program.nodes[node.args[0]]
            if combined or (field == "exit_rule" and not (item.op == "const" and item.attr == 1.0)):
                return True
    return False


def _outside_items(program: Any, root: int, skip: tuple[str, ...] = ()) -> list[Any]:
    """The nodes of a formula outside its PositionSum/OrderSum items (and outside ``skip`` nodes)."""
    seen, stack, out = set(), [root], []
    while stack:
        node_id = stack.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        node = program.nodes[node_id]
        out.append(node)
        if not node.op.startswith("agg:") and node.op not in skip:
            stack.extend(node.args)
    return out


# Values that are the same on every symbol of a row: Python reads a MaxNewPos formula at symbol 0 (driver.py), the
# Rust core at a symbol with a bar; both see these alike (a broadcast cross-sectional aggregate, a fixed symbol).
_SYMBOL_INVARIANT = ("fn:extern", "cross:sum", "cross:avg", "cross:sum32", "cross:avg32", "cross:count", "cross:std", "cross:median",
                     "cross:highest", "cross:lowest")
_LAGGED_STATISTIC_OPS = frozenset(f"portfolio:{name}" for name in LAGGED_STATISTICS)
_GROUP_SHARE_READS = frozenset({"position:shares", "position:position_shares"})  # driver.py overrides these keys


def _runtime_leaf(program: Any, node_id: int) -> bool:
    """A value read at the event itself (not a book total, not market data): it has no earlier close to read."""
    node = program.nodes[node_id]
    return (node.op.startswith(("position:", "portfolio:")) or node.op in {"fn:extern@", "fn:setupsum", "fn:s",
            "fn:extern_at", "fn:this", "dynamic_offset"}
            or node.op == "offset" and bool(program.flags[node.args[0]] & {"position", "portfolio"}))


def _rebalance_mode(options: Mapping[str, Any]) -> str:
    return str(options.get("rebalance_mode", "none") or "none").strip().lower()  # driver.py P5 Slice B


def _rebalance_warning(handler: str, fallback_action: str, message: str, exception_type: str,
                       expression: str) -> dict[str, Any]:
    """driver.py _emit_runtime_warning's payload for an option it parses before the bar loop."""
    return {"stage": "runtime", "handler": handler, "strategy": None, "symbol": None, "bar": None,
            "expression": expression, "exception_type": exception_type, "fallback_action": fallback_action,
            "message": message}


def _rebalance_spec(strategies: list[Any], options: Mapping[str, Any], spec_obj: Mapping[str, Any],
                    data: Mapping[str, Any], core: Any) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """rebalance_mode as driver.py parses it (P5 Slice B), for engine.rs, and the warnings the parse emits.

    The spec is None when the rebalance is off or trims nothing. A value the Python engine warns about is warned
    about the same way and replaced by its fallback (a bad mode or weights container disables the rebalance).
    Target strategies are never trimmed but count in the equal default weights (driver.py target_strategy_mask).
    """
    from photontest.engine.driver_runtime import coerce_runtime_float_option
    from photontest.rebalance_calendar import REBALANCE_FREQUENCIES, rebalance_boundary_mask

    mode = _rebalance_mode(options)
    if mode == "none":
        return None, []
    if mode not in ("calendar", "threshold"):
        return None, [_rebalance_warning(
            "rebalance_mode_eval", "disable_rebalance",
            f"rebalance_mode {mode!r} invalid; expected none/calendar/threshold - disabling",
            "InvalidOptionValue", "rebalance_mode")]
    raw = options.get("rebalance_target_weights", None)
    trackers = [bool(getattr(st, "is_tracker", False)) for st in strategies]
    weights: list[float | None] = [None] * len(strategies)
    if isinstance(raw, dict) and raw:
        for i, st in enumerate(strategies):
            name = str(getattr(st, "name", ""))
            if name in raw and not trackers[i]:
                try:
                    value = float(raw[name])
                except (TypeError, ValueError):
                    value = float("nan")
                if np.isfinite(value) and value >= 0.0:
                    weights[i] = value
    elif raw is None or isinstance(raw, dict):
        real = [i for i, tracker in enumerate(trackers) if not tracker]
        for i in real:
            weights[i] = 1.0 / float(len(real))
    else:
        return None, [_rebalance_warning(
            "rebalance_weights_eval", "disable_rebalance",
            f"rebalance_target_weights must be a dict[str,float]; got {type(raw).__name__} - disabling",
            "InvalidOptionValue", "rebalance_target_weights")]
    notes: list[dict[str, Any]] = []
    threshold, boundary = 0.0, []
    if mode == "threshold":
        threshold, warning = coerce_runtime_float_option(
            options, key="rebalance_threshold_pct", default=5.0, handler="rebalance_threshold_eval",
            fallback_action="fallback_to_default_rebalance_threshold", minimum=0.0)
        if warning is not None:
            notes.append(_rebalance_warning(**warning.as_emit_kwargs()))
        threshold /= 100.0
    else:
        frequency = str(options.get("rebalance_frequency", "monthly") or "monthly").strip().lower()
        if frequency not in REBALANCE_FREQUENCIES:
            notes.append(_rebalance_warning(
                "rebalance_frequency_eval", "fallback_to_monthly",
                f"rebalance_frequency {frequency!r} invalid; using 'monthly'", "InvalidOptionValue",
                "rebalance_frequency"))
            frequency = "monthly"
        # driver.py reads portfolio.bar_dates, a list of the grid's (zoned) timestamps
        boundary = rebalance_boundary_mask(list(data["dates"]), frequency).tolist()
    weights = [None if _is_target(st) else w for st, w in zip(strategies, weights)]
    if all(w is None for w in weights):
        return None, notes
    if data.get("coarse") is not None:
        # [PY] trims a Daily-only symbol on any fine row at its carried published mark (the day's open until its close
        # publishes); the core trims at the symbol's own bars only
        raise RustUnsupported("rebalance_mode with Daily-only coarse symbols is not supported yet")
    if not getattr(core, "supports_rebalance", False) or (
            any(_is_target(st) for st in strategies) and not getattr(core, "supports_rebalance_targets", False)):
        raise RustUnsupported("rebalance_mode needs a newer Rust core build (rebuild the Rust core)")
    return {"threshold_mode": mode == "threshold", "boundary": boundary, "weights": weights,
            "threshold": float(threshold), "slippage_bps": float(options.get("slippage_bps", 0.0) or 0.0)}, notes


def _is_target(strategy: Any) -> bool:
    return str(getattr(strategy, "position_mode", "orders")) == "target"


def _qty_type(strategy: Any) -> str:
    """The QtyType the Python engine sizes with ([PY] driver_fill_math.QTY_TYPE_MODES; target units pass through)."""
    from photontest.engine.driver_fill_math import QTY_TYPE_MODES

    raw = str(getattr(strategy, "qty_type", "percent") or "percent").strip().lower()
    return QTY_TYPE_MODES.get(raw, raw)


def _has_universe(source: Any) -> bool:
    """A membership mask of a prepared cache ([PY] target eligibility reads it instead of a finite close). A frame's
    is_in_universe column is read as the target decisions' membership (`universe_node`)."""
    names = {"is_in_universe", "in_universe", "universe"}
    if isinstance(source, pd.DataFrame):
        return False
    extra = getattr(source, "extra_matrices", None) or {}
    return getattr(source, "is_in_universe", None) is not None or any(str(key).lower() in names for key in extra)


def _participation(value: Any) -> float:
    try:
        fraction = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return fraction if np.isfinite(fraction) and fraction > 0.0 else 0.0


def _check_price_orders(spec: Mapping[str, Any], data: Mapping[str, Any], core: Any) -> None:
    for row in spec["strategies"]:
        fields = row["fields"]
        stop_limit = "entry_stop" in fields and "entry_limit" in fields
        if not (row["price_at_open"] or stop_limit):
            continue
        form = "stop-limit entries" if stop_limit else "NextOpen price orders"
        capability = "supports_stop_limit" if stop_limit else "supports_next_open_price"

        def refuse(reason: str) -> None:
            raise RustUnsupported(f"{row['name']}: {form} {reason}")

        if not getattr(core, capability, False):
            refuse("need a newer Rust core build")
        # Row 36: a stop-limit takes the route of a single price order of its timing (a Day order, an AllowMissingBar
        # carry, an Intraday order on a managed clock) and its legs follow a split as [PY]'s working order
        # (pend_entry_stop_px / pend_entry_limit_px / ratio)
        if row["price_at_open"] and spec["clock_managed"]:
            # [PY] compiler.py: a scheduled clock takes Intraday price entries only (C8); the run falls back to it
            refuse("on a managed clock are refused by the Python engine (Intraday price orders only)")
        if row["weekly"]:
            refuse("on a Weekly clock are unsupported (they wait for the weekly execution-clock work)")
        if data.get("coarse") is not None:
            refuse("beside Daily-only (coarse) symbols are unsupported")


def _check_volume_caps(spec: dict[str, Any], data: Mapping[str, Any], core: Any,
                       options: Mapping[str, Any]) -> None:
    entry_cap = spec["max_volume_participation"] > 0.0
    spill = spec["volume_spill"]
    exit_cap = spec["exit_volume_participation"] > 0.0
    if not (entry_cap or exit_cap):
        return
    if not (getattr(core, "supports_volume_caps", False) and getattr(core, "supports_volume_shapes", False)):
        raise RustUnsupported("volume participation needs a newer Rust core build")
    # a target sleeve's orders take the participation budget inside its own planner and fill checks ([PY] kernel
    # _tgt_batch); the spill path below concerns the other strategies' entries (trackers keep the gates as before)
    ordinary = any(row.get("target") is None for row in spec["strategies"])
    if spill and any(row.get("target") is not None for row in spec["strategies"]) \
            and any(row.get("target") is None and not row["tracker"] for row in spec["strategies"]):
        # [PY] the target net has its own per-bar budget beside the spilled entries' shared one: two budgets per bar
        raise RustUnsupported("volume spill beside a target sleeve is unsupported (two volume budgets per bar)")
    if spill and ordinary:
        if not getattr(core, "supports_volume_spill", False):
            raise RustUnsupported("volume spill needs a newer Rust core build")
        # [PY] _reserved_order_values: a spilled market remainder reserves money-cap room at its position's fill
        # price (the raw fill under rt_fillprice_pre_fee, else the execution fill); the core reserves it at the
        # order's anchor (engine.rs reservations), so a cap that reads the reservations can differ
        group_money = (*_ACCOUNT_CAP_KEYS, "max_gross_exposure", "max_long_exposure", "max_short_exposure",
                       "max_symbol_exposure", "min_free_cash", *_ORDER_BOOK_CAPS, "formula_caps")
        reserving_caps = (any(cap is not None for cap in (*spec["account_caps"], *spec["exposure_caps"]))
                          or spec.get("max_leverage") is not None
                          or (not spec["allow_negative_free_cash"]
                              and (spec["capital_factor"] != 1.0 or spec["fixed_sizing_capital"] is not None))
                          or any(group.get(key) is not None for group in spec["stats_groups"] for key in group_money))
        market = [row["name"] for row in spec["strategies"] if row.get("target") is None and not row["tracker"]
                  and "entry_limit" not in row["fields"] and "entry_stop" not in row["fields"]]
        if reserving_caps and market:
            raise RustUnsupported(f"{market[0]}: a volume spill remainder of a market entry beside money caps needs "
                                  "capped-size reservations at the position's fill price (not supported yet)")
        # an exact 0 entry leg is a market order too ([PY] _entry_order_price): the core refuses its remainder by name
        spec["spill_reserving_caps"] = reserving_caps
        for row in spec["strategies"]:
            if "entry_stop" in row["fields"] and "entry_limit" in row["fields"]:
                raise RustUnsupported(f"{row['name']}: a volume spill remainder of a stop-limit entry is not supported "
                                      "yet")
            if row["market_close"]:
                # 543 row 10: [PY] _carry_spill_remainders keeps a leftover as a working order for the next bar; a
                # price_on_market='close' entry's remainder has no parity case on the core (refused, as on ffd7ff48b)
                raise RustUnsupported(f"{row['name']}: a volume spill remainder of a price_on_market='close' entry is "
                                      "not supported yet")
            if row["entry_time"] in ("this_close", "next_close") and (
                    "entry_stop" in row["fields"] or "entry_limit" in row["fields"]):
                # [PY] _carry_spill_remainders keeps only the leftover's shares: it fills later as a market close
                # order (CloseSlip, FillPrice at the order-bar close); the core keeps it a price order
                raise RustUnsupported(f"{row['name']}: a volume spill remainder of a close-time price entry is not "
                                      "supported yet")
            if (row["scheduled"] or spec.get("split_node") is not None) and any(
                    name in row["fields"] for name in ("open_slip", "close_slip", "limit_slip", "stop_slip")):
                # [PY] a market remainder's route formula reads the order-bar close of its fill bar (the clock's
                # source row, in that bar's split units): not copied
                raise RustUnsupported(f"{row['name']}: a volume spill remainder's route slippage formula on a strategy "
                                      "clock or with splits is not supported yet")


def _check_sqrt_impact(spec: Mapping[str, Any], data: Mapping[str, Any], core: Any, strategies: list[Any]) -> None:
    """slippage_model='sqrt_impact' and impact_model ([PY] driver.py _compute_fill_price, size_priced_entries): the
    forms the core prices as Python does; fee_bps and price_on_market='close' need a core that runs them."""
    if any(row.get("market_close") for row in spec["strategies"]) and not getattr(core, "supports_market_close", False):
        raise RustUnsupported("price_on_market='close' needs a newer Rust core build")
    if spec["fee_bps"] > 0.0 and not getattr(core, "supports_fee_bps", False):
        raise RustUnsupported("fee_bps needs a newer Rust core build")
    if spec["sqrt_impact_coef"] <= 0.0 and not spec["impact_model"] and spec["event_costs"][1] <= 0.0:
        return
    label = ("slippage_model='sqrt_impact'" if spec["sqrt_impact_coef"] > 0.0 else
             "impact_model" if spec["impact_model"] else "event_realism_participation_bps")
    if not getattr(core, "supports_volume_shapes", False) or (
            spec["impact_model"] and not getattr(core, "supports_impact_model", False)):
        raise RustUnsupported(f"{label} needs a newer Rust core build")
    if any(getattr(st, "qty_price", None) == "fill_price" for st in strategies):
        # [PY] driver.py raises: size-priced costs do not support QtyPrice: FillPrice
        raise RustUnsupported(f"{label} with QtyPrice: FillPrice is refused by the Python engine")
    if any(group.get("fill_shrink") is not None for group in spec["stats_groups"]):
        # a fill FillShrink cuts would keep the impact priced for its full size (engine.rs commit_entry)
        raise RustUnsupported(f"{label} with StatsGroup FillShrink is not supported yet")
    # rc_b3: slippage_model='sqrt_impact' reads the completed period volume on managed clocks, Daily-only symbols and
    # in Orders mode (volume shapes); impact_model (543 row 50b) has no parity case on the first two yet
    if spec["impact_model"] and (spec["clock_managed"] or data.get("coarse") is not None):
        raise RustUnsupported("impact_model with managed clocks or Daily-only symbols (completed period volume) is not "
                              "supported yet")


# C14 runtime targets: the decision-book reads a target formula may make ([PY] driver._target_raw_value). Shares (a
# fill quantity, 0 there), BarsHeld and FillPrice have no meaning at a target decision and refuse by name.
_TARGET_RUNTIME_READS = {"position:positionshares", "position:position_shares", "position:side", "portfolio:equity",
                         "portfolio:cash", "portfolio:netexp", "portfolio:longexp", "portfolio:shortexp",
                         "portfolio:grossexp", "portfolio:poscount"}
_BOOK_FUNCTIONS = {"fn:combined", "fn:ordersum", "fn:positionsum", "fn:setupsum", "fn:extern@", "fn:atentry"}
# 542: the strategy statistics a runtime target formula reads (target.rs TargetEnv; [PY] _target_raw_value has the
# entry formulas' callbacks): the equity statistics settled at the last completed row, k rows back, StdDev(S.NetPct,
# n), and those inside Combined(...) / Extern(@group or @strategy, ...). Trade-period counts, Exposure and the rest
# need the order book's period values and refuse by name.
_TARGET_STATISTIC_READS = frozenset({f"portfolio:{name}" for name in LAGGED_STATISTICS}
                                    | {"portfolio:rtprevnetpct", "portfolio:rtprevtweq", "portfolio:rtnetpctstddev"})
_TARGET_POSITION_ITEM_OPS = {
    "const", "field", "input", "synth:true", "synth:false", "synth:nan",
    "position:shares", "position:position_shares", "position:positionshares",
    "position:fill_price", "position:fillprice",
    "fn:if", "fn:iif", "fn:min", "fn:max", "fn:rt_min", "fn:rt_max", "fn:abs", "fn:pow",
    "fn:isnan", "fn:nonan", "fn:nz", "round32",
}


#: The no-trade band, IF(Abs(20 - 100 * Shares * C / S.Equity) > 2, 20, NaN): in the target formula of the one strategy that
#: owns the account, Shares is the held position and S.Equity the account's equity, both from the decision's book.
_ONE_OWNER_READS = {"position:shares": "position:position_shares", "portfolio:ownequity": "portfolio:equity",
                    "portfolio:accountequity": "portfolio:equity"}


def _lower_target_position_reads(strategy: Any, program: Any, root: int, names: set[str], one_owner: bool) -> int:
    """Lower the scoped sum and the one owner's reads only in the target quantity's graph, even if another field shares the
    original nodes."""
    from dataclasses import replace

    from photontest.engine.rust.lower import Node

    @functools.cache
    def visit(ident: int) -> int:
        node = program.nodes[ident]
        if not program.flags[ident] & {"position", "portfolio"} or node.op == "offset":
            return ident
        if one_owner and node.op in _ONE_OWNER_READS:
            return program.add(replace(node, op=_ONE_OWNER_READS[node.op]), program.flags[ident])
        if node.op == "fn:extern@":
            if len(node.args) != 1 or (item := program.nodes[node.args[0]]).op != "fn:positionsum":
                return ident
            scope = str(node.attr).lstrip("@").lower()
            label = f"{strategy.name}: quantity_expr Extern({node.attr}, PositionSum(...))"
            if scope == "combined" or scope not in names:
                raise RustUnsupported(f"{label} requires a named strategy")
            if len(item.args) != 1:
                raise RustUnsupported(f"{label} requires one item expression")
            for value in _descendants(program, item.args[0]):
                if value.clock or (value.op not in _TARGET_POSITION_ITEM_OPS
                                   and not value.op.startswith(("bin", "cmp", "un"))):
                    raise RustUnsupported(f"{label} reading {value.op} is not supported yet")
            total = program.add(Node("agg:positionsum", item.args, (False, False), item.clock), {"portfolio"})
            return program.add(replace(node, args=(total,)), program.flags[ident])
        args = tuple(visit(arg) for arg in node.args)
        return program.add(replace(node, args=args), program.flags[ident]) if args != node.args else ident

    return visit(root)


# The window helpers rt.rs evaluates at the event when a control reads the position or portfolio (window.rs
# event_sources): they need the symbol's grid row, which a target formula's TargetEnv does not have.
_EVENT_WINDOWS = frozenset({"counttrue", "trueinrow", "sincetrue", "highestbars", "lowestbars", "win_highest",
                            "win_lowest", "win_avg", "win_stddev", "ref", "top", "whentrue", "sumsince"})


def _runtime_ops(program: Any, root: int) -> set[str]:
    """The ops of the nodes under ``root`` that read the position or portfolio."""
    out, seen, stack = set(), set(), [root]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        if program.flags[i] & {"position", "portfolio"}:
            out.add(program.nodes[i].op)
        stack.extend(program.nodes[i].args)
    return out


def _target_scope_reads(program: Any, root: int) -> set[str]:
    """The runtime reads of a target formula outside the statistics an Extern(@scope, ...) may read: a scope reading
    anything else (a position value, another scope) is returned as its op so the caller refuses it by name."""
    out, seen, stack = set(), set(), [root]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        node = program.nodes[i]
        if node.op == "fn:extern@":
            if len(node.args) == 1 and program.nodes[node.args[0]].op == "agg:positionsum":
                continue
            inner = {op for op in _node_ops(program, node.args[0]) if op.startswith(("position:", "portfolio:", "agg:"))
                     or op in _BOOK_FUNCTIONS}
            if inner - _TARGET_STATISTIC_READS:
                out.add("fn:positionsum" if "fn:positionsum" in inner else "fn:extern@")
            continue
        if node.op.startswith(("position:", "portfolio:", "agg:")) or node.op in _BOOK_FUNCTIONS:
            out.add(node.op)
        stack.extend(node.args)
    return out


def _target_spec(strategies: list[Any], program: Any, options: Mapping[str, Any], resolved: Mapping[str, Any],
                 spec_obj: dict[str, Any], data: Mapping[str, Any], source: Any, core: Any,
                 legacy_clocks: bool = False) -> None:
    """E7, target mode slice 1 (docs/specs/RUST_CORE_SEMANTICS.md): the per-strategy and portfolio target inputs
    ([PY] core/program.py _targets). Every shape outside the slice refuses here by name."""
    targets = [si for si, st in enumerate(strategies) if _is_target(st)]
    if not targets:
        return

    def refuse(what: str) -> None:
        raise RustUnsupported(f"target mode: {what} is not supported yet")

    if (any(getattr(strategies[si], "is_tracker", False) for si in targets) or spec_obj.get("universe_node") is not None) \
            and not getattr(core, "supports_target_trackers_and_membership", False):
        # an older build trades a tracker against the account and ignores the membership column
        raise RustUnsupported("target mode: target trackers and a universe membership column need a newer Rust core "
                              "build (rebuild the Rust core)")
    if _participation(resolved.get("max_volume_participation")) > 0.0 \
            and not getattr(core, "supports_target_volume_caps", False):
        raise RustUnsupported("target mode: volume participation needs a newer Rust core build (rebuild the Rust core)")
    groups = spec_obj["stats_groups"]
    target_groups = [group for group in groups if any(si in group["members"] for si in targets)]
    if target_groups and not getattr(core, "supports_target_group_caps", False):
        raise RustUnsupported("target mode: StatsGroups need a newer Rust core build (rebuild the Rust core)")
    caps = _GROUP_BOOK_CAPS
    for group in target_groups:
        # A target leg asks a group's MaxPositions, MaxNewPositions and value caps ([PY] kernel _tgt_sg_reason,
        # _tgt_fill_reason). [PY] raises on MaxEntries and never applies the caps below to a target leg.
        name = group["name"]
        if group.get("max_entries_available") is not None or group.get("max_entries_formula") is not None:
            refuse(f"StatsGroup {name!r} MaxEntries with a target member")
        if "max_positions" in (group.get("formula_caps") or {}) or group.get("max_new_positions_strategy") is not None:
            # [PY] raises: a count formula over target members (RealTest DynamicSizing takes no count caps)
            refuse(f"StatsGroup {name!r} count formula caps with a target member")
        if group.get("max_fill_exposure") is not None:
            refuse(f"StatsGroup {name!r} MaxFillExp with a target member")
        # 46.4: a group MaxSymbolExposure, MinFreeCash and value formula caps clip a target leg at its fill
        # ([PY] _tgt_fill_reason; compiler.py admits them over target members only, with shared cash)
        value_caps = [key for key in ("max_symbol_exposure", "min_free_cash") if group.get(key) is not None]
        if (value_caps or group.get("formula_caps")) and not getattr(core, "supports_target_group_value_caps", False):
            raise RustUnsupported("target mode: StatsGroup MaxSymbolExposure, MinFreeCash and formula caps need a newer "
                                  "Rust core build (rebuild the Rust core)")
        for key in _ORDER_BOOK_CAPS:
            if group.get(key) is not None:
                # [PY] compiler.py raises: these caps do not support target/DynamicSizing
                refuse(f"StatsGroup {name!r} {key} with a target member")
        # A group's caps over target and other members would need one shared book across the target batches and the
        # ordinary allocator (its queued close orders, a tracker's own count, a slot a target fill frees): refused.
        book_caps = (any(group.get(key) is not None for key in (*caps, "max_symbol_exposure", "min_free_cash"))
                     or group.get("formula_caps") or group.get("max_same_symbol"))
        if book_caps and any(si not in targets for si in group["members"]):
            refuse(f"StatsGroup {name!r} caps over target members beside ordinary (order-mode) members, a rules "
                   "sleeve and a target sleeve in one group,")
        # a tracker plans alone against its own book; a group's book over it is not built ([PY] keeps one)
        if book_caps and any(getattr(strategies[si], "is_tracker", False) for si in group["members"]):
            refuse(f"StatsGroup {name!r} caps with a tracker target member")
        # [PY] counts MaxNewPositions per target batch: a second batch of the other timing would get its own budget
        timings = {str(strategies[si].entry_time or "next_open") for si in group["members"]}
        if group.get("max_new_positions") is not None and len(timings) > 1:
            refuse(f"StatsGroup {name!r} MaxNewPositions over target sleeves of both timings")
        if group.get("max_new_positions") is not None and any(
                getattr(strategies[si], "target_events", None) is not None for si in group["members"]):
            # an event owner plans in two batches a bar, each with its own new-position budget
            refuse(f"StatsGroup {name!r} MaxNewPositions with a target_events member")
    if any(cap is not None for cap in _account_caps(resolved)) \
            and not getattr(core, "supports_target_account_caps", False):
        raise RustUnsupported("target mode: account net exposure and invested caps need a newer Rust core build "
                              "(rebuild the Rust core)")
    if resolved.get("slippage_model") == "sqrt_impact" and not getattr(core, "supports_volume_shapes", False):
        raise RustUnsupported("target mode: slippage_model='sqrt_impact' needs a newer Rust core build")
    if resolved.get("beta_policy") or options.get("beta_policy"):
        refuse("beta_policy")
    if data.get("coarse") is not None:
        refuse("Daily-only coarse symbols")
    # Stage 4a: roll costs charge a target slot on its own side; FuturesMargin freezes each target lot's collateral and
    # the target cash check reads the native free cash (backtests only: live refuses FuturesMargin)
    collateral = any(spec_obj.get("symbol_margin") or ()) or any(
        "futures_margin" in row["fields"] for row in spec_obj["strategies"])
    futures = (spec_obj.get("roll_cost_node") is not None or spec_obj.get("roll_event_node") is not None
               or bool(spec_obj.get("futures_margin")) or collateral)
    if futures and not getattr(core, "supports_target_futures", False):
        raise RustUnsupported("target mode: roll costs and futures margin need a newer Rust core build (rebuild the "
                              "Rust core)")
    if (collateral or spec_obj.get("futures_margin")) and spec_obj.get("orders_mode"):
        # an Orders seed or step carries no target lot's frozen collateral, and the maintenance model's target
        # liquidation is not proven there
        refuse("futures margin in an Orders run")
    names = [str(st.name) for st in strategies]
    target_names = [names[si] for si in targets]
    if len(set(target_names)) != len(target_names):
        # the target planner keys its book by (strategy name, symbol) ([PY] too): two target sleeves of one name
        refuse("duplicate target strategy names")
    # every Extern(@name) the strategy fields read (Library formulas inline into them): a target strategy's scope
    # reads its slots' Shares and its statistics; its other position values have no target meaning (refused).
    # Extern(@target, PositionSum(...)) lowered in a target quantity (_lower_target_position_reads) is checked there.
    target_scopes = {names[si].lower() for si in targets}
    for node in (node for table in program.strategies for root in table.values() for node in _descendants(program, root)):
        if node.op == "fn:extern@" and str(node.attr).lstrip("@").lower() in target_scopes:
            if len(node.args) == 1 and program.nodes[node.args[0]].op == "agg:positionsum":
                continue
            reads = {op for arg in node.args for op in _node_ops(program, arg)
                     if op.startswith("position:") and op not in {"position:shares", "position:position_shares"}}
            if reads:
                refuse(f"an Extern on a target strategy reading {sorted(reads)[0]}")
    if _has_universe(source) and spec_obj.get("universe_node") is None:
        # a prepared cache's membership matrix (the frame's column goes in as an input)
        refuse("a universe membership mask of a prepared cache")
    # Live (a failed weights fold, stage 2 C): {owner name: [decision row timestamps]} on which that owner only reduces
    reduce_only: dict[int, list[int]] = {}
    if options.get("target_reduce_only"):
        row_of = {pd.Timestamp(bar): row for row, bar in enumerate(data["dates"])}
        for name, bars in dict(options["target_reduce_only"]).items():
            si = names.index(str(name)) if str(name) in names else -1
            if si not in targets:
                # Fail closed (money safety): the owner's reduce-only state cannot be established
                raise ValueError(f"target_reduce_only: {name!r} is not a target owner of the run")
            missing = [bar for bar in bars if pd.Timestamp(bar) not in row_of]
            if missing:
                # Fail closed (money safety): the owner's reduce-only state cannot be established
                raise ValueError(f"target_reduce_only: {name!r} names {missing[0]!r}, not a bar of the data")
            if bars:
                reduce_only[si] = sorted({row_of[pd.Timestamp(bar)] for bar in bars})
        if reduce_only and not getattr(core, "supports_target_reduce_only", False):
            # Money safety (fail closed: the step is refused, nothing is traded): an older core ignores the rows and
            # lets a failed owner's stale targets grow and take shared room
            raise RustUnsupported("target_reduce_only needs a newer Rust core build (rebuild the Rust core)")
    # A Daily (intraday bars) or Weekly (daily bars) target strategy decides on its own clock's decision rows
    # (target.rs boundary); a test-clock target beside it decides on every row. Named or native clocks stay refused
    # (a Daily NextClose refuses in portfolio_spec; [PY] raises on a Weekly one).
    for si, row in enumerate(spec_obj["strategies"]):
        if legacy_clocks and si not in targets and not getattr(strategies[si], "is_tracker", False):
            # an ordinary Weekly or Monthly strategy of a Daily test decides on its bars; the others keep the plain daily path
            continue
        if si not in targets and (spec_obj.get("clock_managed") or row.get("daily") or row.get("weekly")
                                  or row.get("scheduled")):
            # an ordinary or tracker strategy on the managed-clock path beside target sleeves is not proven yet (also
            # one on a row 37 legacy Weekly/Monthly plan of a Daily test)
            refuse("an ordinary strategy on a strategy clock beside target sleeves")
        if row.get("clock_id") is not None:
            refuse("a named or native strategy clock")
        if si in targets and getattr(strategies[si], "target_events", None) is not None and (
                row.get("daily") or row.get("weekly")):
            # an event owner decides on the test clock's rows (stage 1a); one on its own Daily/Weekly clock is unproven
            refuse(f"{names[si]}: event-timed targets (target_events) on a strategy clock")
    for si, st in enumerate(strategies):
        row = spec_obj["strategies"][si]
        table = row["fields"]
        if not _is_target(st):
            continue
        # an ordinary sleeve's pyramiding and category caps beside targets run as without them (target slots count in
        # its category caps as [PY] state.active does); on a target strategy they have no meaning
        if row.get("max_pyramid"):
            refuse("pyramiding")
        if row.get("max_same_category") is not None or "category" in row["fields"]:
            refuse("category caps")
        # W18 fill memory: a target has no entry or exit fills of its own to count (spec 5.1)
        for name, root in table.items():
            for op, label in (("position:barssinceentry", "BarsSinceEntry"), ("position:barssinceexit", "BarsSinceExit")):
                if _reads_ops(program, root, {op}):
                    refuse(f"{st.name}: {label} in {name} (target mode)")
        # [PY] compiler.py refuses a target strategy's skip, setup, price-order and exit fields, and one without a formula
        if getattr(st, "target_events", None) is None and "quantity_expr" not in table:
            refuse(f"{st.name}: no quantity_expr")
        for name in ("setup_skip", "entry_skip", "entry_setup", "entry_limit", "entry_stop", "limit_extra", "exit_limit", "exit_stop", "exit_rule"):
            if name in table:
                refuse(f"{st.name}: {name}")
        events = getattr(st, "target_events", None) is not None
        if events and not getattr(core, "supports_target_events", False):
            raise RustUnsupported("target mode: target_events needs a newer Rust core build (rebuild the Rust core)")
        if events and orders_mode._ACTIVE.get() is not None and not getattr(core, "supports_orders_close_targets", False):
            # Money safety (fail closed: the run is refused, nothing is traded): an older core would trade an event
            # owner's live close natively, booking fills nobody proved (stage 1c)
            raise RustUnsupported(f"{st.name}: event-timed targets (target_events) in Orders mode need a newer Rust "
                                  "core build (rebuild the Rust core)")
        timing = str(st.entry_time or "next_open")
        if timing not in ("next_open", "this_close", "next_close"):
            refuse(f"{st.name}: entry time {timing}")
        if str(getattr(st, "exit_time", None) or "next_open") != timing:
            # [PY] compiler.py raises: a target strategy's entry_time and exit_time must match
            raise RustUnsupported(f"{st.name}: a target strategy's entry_time and exit_time must match (the Python "
                                  "engine raises)")
        if timing == "next_close" and not getattr(core, "supports_target_next_close", False):
            raise RustUnsupported("target mode: NextClose needs a newer Rust core build (rebuild the Rust core)")
        unit = str(st.qty_type).strip().lower()
        unit_code = {"shares": 0, "value": 1, "money": 1, "amount": 1, "percent": 2, "weight": 2, "fraction": 2}.get(unit)
        if unit_code is None:
            refuse(f"{st.name}: qty_type {unit}")
        if "setup_score" in table and program.flags[table["setup_score"]] & {"position", "portfolio"}:
            # [PY] the field contract refuses runtime identifiers in SetupScore; target.rs reads it as static
            refuse(f"{st.name}: setup_score reading the book")
        for name in _TARGET_FORMULAS:
            # C14: a runtime target formula reads the decision's book (RUST_CORE_SEMANTICS 10.z): the slot's own
            # position and the account's equity, cash, exposures and the strategy's count. The rest refuses by name.
            if name in table and program.flags[table[name]] & {"position", "portfolio"}:
                if getattr(st, "is_tracker", False):
                    # target.rs builds the decision book of the account, not a tracker's own
                    refuse(f"{st.name}: a tracker's {name} reading the book")
                if not getattr(core, "supports_target_runtime", False):
                    raise RustUnsupported("target mode: a runtime quantity needs a newer Rust core build (rebuild the "
                                          "Rust core)")
                reads = _target_scope_reads(program, table[name])
                if _node_ops(program, table[name]) & (_TARGET_STATISTIC_READS | {"fn:extern@"}) and not getattr(
                        core, "supports_target_statistics", False):
                    # an older core evaluates target formulas without statistics (they would read 0)
                    raise RustUnsupported("target mode: strategy statistics need a newer Rust core build (rebuild "
                                          "the Rust core)")
                outside = sorted(reads - _TARGET_RUNTIME_READS - _TARGET_STATISTIC_READS)
                if outside:
                    refuse(f"{st.name}: {name} reading {outside[0]}")
                windows = sorted(op[3:] for op in _runtime_ops(program, table[name]) if op[3:] in _EVENT_WINDOWS)
                if windows:
                    # target.rs TargetEnv has no grid-row context for a window whose count is computed at the
                    # decision (rt.rs: "<name>() is not available in this formula"); a literal count is a column
                    refuse(f"{st.name}: {name} with a runtime window count ({windows[0]})")
        # 46.4: a value formula StatsGroup cap held by its first (target) member, read by the target fill checks
        allowed = {*_TARGET_FORMULAS, "setup_score", "price_round", "group_max_gross_exposure",
                   "group_max_net_exposure", "group_min_net_exposure"}
        if getattr(core, "supports_target_futures", False):
            # Stage 4a: the roll pass charges the slot's own position; FuturesMargin freezes per target lot
            allowed |= {"roll_cost", "futures_margin"}
        # Commission and price-proportional Slippage formulas over the fill's own values (Shares, FillPrice and
        # constants), with or without StatsGroups: target.rs prices both per fill through the strategy's own formulas
        # with the values [PY] _commission_for / _compute_fill_price give them. A formula reading bar data or the book
        # (its formula row and book differ on a target fill) stays refused.
        fill_ops = {"const", "position:fill_price", "position:fillprice", "bin*", "bin+", "bin-", "fn:max", "fn:min", "fn:rt_max", "fn:rt_min"}
        if "commission" in table and all(node.op in fill_ops | {"position:shares"}
                                         for node in _descendants(program, table["commission"])):
            allowed.add("commission")
        if "slippage" in table and str(getattr(st, "slippage_mode", "price")).strip().lower() == "price" \
                and all(node.op in fill_ops for node in _descendants(program, table["slippage"])):
            allowed.add("slippage")
        # OpenSlip and CloseSlip price an opening fill; a target has no limit or stop fill for the other two
        if routes := {"open_slip", "close_slip", "limit_slip", "stop_slip"} & set(table):
            not_live("OpenSlip, CloseSlip, LimitSlip or StopSlip of a target strategy")  # an order sheet does not run them either
        outside = sorted(set(table) - allowed - routes)
        if outside:
            refuse(f"{st.name}: {outside[0]}")
        if getattr(st, "strategy_score_ast", None) is not None or isinstance(getattr(st, "strategy_score", 0.0), str):
            refuse(f"{st.name}: a StrategyScore formula")
        if getattr(st, "_live_run_off", False) and not getattr(core, "supports_target_run_off", False):
            # Money safety (fail closed: the step is refused, nothing is traded): an older core ignores the flag and
            # can open a removed owner's old target (a sale of 17 against 10 held)
            raise RustUnsupported(f"{st.name}: a removed (run-off) target owner needs a newer Rust core build "
                                  "(rebuild the Rust core)")
        row["target"] = {
            "unit": unit_code, "this_close": timing == "this_close" and not events,
            "next_close": timing == "next_close" and not events, "events": events,
            "allocation": float(getattr(st, "allocation", 0.0) or 0.0),
            "strategy_score": float(getattr(st, "strategy_score", 0.0) or 0.0),
            # [PY] compiler.py: the strategy's own, else rt_max_per_turn, else no limit
            "max_per_turn": int(st.max_per_turn if st.max_per_turn is not None
                                else resolved.get("rt_max_per_turn") if resolved.get("rt_max_per_turn") is not None
                                else 1_000_000),
            "name_rank": sorted(names).index(names[si]),
            # [PY] driver.py: a removed (live run-off) target owner may only reduce toward flat
            "run_off": bool(getattr(st, "_live_run_off", False)),
        }
        if si in reduce_only:
            row["target"]["reduce_only_rows"] = reduce_only[si]
    symbols = [str(x) for x in data["symbols"]]
    order = sorted(range(len(symbols)), key=lambda j: symbols[j])
    rank = [0] * len(symbols)
    for position, j in enumerate(order):
        rank[j] = position
    policy = dict(options.get("target_policy") or {})

    def cap(key: str) -> float | None:
        value = resolved.get(key)
        return None if value is None or not np.isfinite(float(value)) else float(value)

    lot = float(resolved.get("qty_lot_size", 1.0) or 1.0)
    capabilities = options.get("account_model")
    spec_obj["target"] = {
        "symbol_order": order, "symbol_rank": rank, "lot": lot if lot > 0.0 else 1.0,
        "min_delta_weight": float(policy.get("min_delta_weight", 0.0)),
        "min_trade_value": float(policy.get("min_trade_value", 0.0)),
        "drift_band": float(policy.get("drift_band", 0.0)),
        # [PY] driver.py: the planner reads the account's min/max net caps; each fill also checks max net, the
        # min-net floor and the invested dollars
        "caps": [cap("max_symbol_exposure"), cap("max_long_net_exposure"), cap("max_short_net_exposure"),
                 cap("max_gross_exposure"), *_account_caps(resolved)[:2]],
        "invested": _account_caps(resolved)[2:],
        "weight_mode": resolved.get("exposure_mode") == "weight",
        "no_short": bool(capabilities) and not _account_shorting(strategies, options, symbols),
        "fill_pre_fee": bool(resolved.get("rt_fillprice_pre_fee", True)),
        "slippage_bps": float(resolved.get("slippage_bps", 0.0) or 0.0),
        "close_slip_bps": float(resolved.get("close_slip_bps", 0.0) or 0.0),
        "open_slip_bps": float(resolved.get("open_slip_bps", 0.0) or 0.0),
        "limit_slip_bps": float(resolved.get("limit_slip_bps", 0.0) or 0.0),
        "stop_slip_bps": float(resolved.get("stop_slip_bps", 0.0) or 0.0),
        "min_free_cash": float(resolved.get("min_free_cash", 0.0) or 0.0),
        "leverage": spec_obj["max_leverage"] if spec_obj.get("max_leverage") is not None else 1.0,
        "universe_node": spec_obj.pop("universe_node", None),
    }


def _account_shorting(strategies: list[Any], options: Mapping[str, Any], symbols: list[str]) -> bool:
    """Whether the run's account model supports short positions ([PY] loc["account_capabilities"])."""
    return _check_account_model(strategies, options, symbols).model.supports_shorting


def _target_payload(raw: Mapping[str, Any], strategies: list[Any], data: Mapping[str, Any],
                    options: Mapping[str, Any], *, bar_dates: Sequence[Any] | None = None,
                    consume: bool = False) -> dict[str, Any] | None:
    """E7: build the final ``target`` result records directly in one pass from the core's arrays (no intermediate
    TargetState, dataclass or payload copies), with metrics computed from NumPy arrays."""
    records = raw.get("target_records")
    if records is None:
        return None
    import hashlib

    from photontest.engine import record_layout as L
    from photontest.engine.options import resolve_backtest_point_value
    from photontest.engine.types import RT_GROUP_CAP_FIELDS
    from photontest.numeric_validation import require_finite_number
    from photontest.target_planning import _stable_id

    s, n = len(strategies), len(data["symbols"])
    mask = np.asarray([_is_target(st) for st in strategies], dtype=np.bool_)
    names = [str(st.name) for st in strategies]
    symbols = [str(x) for x in data["symbols"]]
    units = [str(st.qty_type) for st in strategies]
    is_tracker = [bool(getattr(st, "is_tracker", False)) for st in strategies]
    # [PY] driver.py: a homogeneous run's scalar, else the symbols' values
    point_value = resolve_backtest_point_value(options, options.get("instrument_metadata_by_symbol"), symbols)
    if isinstance(point_value, np.ndarray):
        pv_arr: np.ndarray | None = np.asarray(point_value, dtype=np.float64)
        point_values = pv_arr.tolist()
    else:
        pv_arr = None
        point_values = [float(point_value)] * n
    target_policy = dict(options.get("target_policy") or {})

    quantities = np.zeros((s, n))
    for si, j, side, shares in records["open"]:
        quantities[si, j] = side * shares
    prior_map: dict[tuple[int, int], tuple[int, float]] = {}
    for si, j, rank, value in records["prior"]:
        rank_i = int(rank)
        if rank_i >= 0:
            prior_map[(int(si), int(j))] = (rank_i, float(value))
    prior_targets = {
        key: value
        for key, (_rank, value) in sorted(prior_map.items(), key=lambda item: (item[1][0], item[0][0], item[0][1]))
    }

    last_prices = np.zeros(n)
    offsets = np.asarray(data["offsets"])
    close = np.asarray(data["C"], dtype=float)
    marks = records.get("marks")
    for j in range(n):
        # the engine's terminal valuation mark (a carried or quarantined last bar, in its split units); [PY] takes the
        # last finite raw close (RUST_CORE_SEMANTICS 13)
        if marks is not None and np.isfinite(marks[j]) and marks[j] > 0.0:
            last_prices[j] = marks[j]
            continue
        column = close[offsets[j]:offsets[j + 1]]
        finite = np.flatnonzero(np.isfinite(column))
        if finite.size:
            last_prices[j] = column[finite[-1]]

    TD_arr = records["td"]
    TS_arr = records["ts"].reshape(-1)
    TA_arr = records["ta"]
    TF_arr = records["tf"]
    TE_arr = records["te"]

    target_indices = [i for i in range(s) if mask[i]]
    real_targets = frozenset(i for i in target_indices if not is_tracker[i])
    sole_target = len(target_indices) == 1
    metric_subsets: list[frozenset[int]] = [frozenset((i,)) for i in target_indices]
    if len(real_targets) > 1:
        metric_subsets.append(real_targets)

    # Compute notional and count metrics directly from NumPy arrays (vectorized products, exact left-to-right sums).
    numpy_metrics: dict[frozenset[int], dict[str, Any]] = {}
    ta_exec = TA_arr[TA_arr[:, L.TA_EXEC] != 0] if len(TA_arr) else TA_arr
    if len(ta_exec):
        ta_si = ta_exec[:, L.TA_SI].astype(np.int64)
        ta_j = ta_exec[:, L.TA_J].astype(np.int64)
        ta_pv = pv_arr[ta_j] if pv_arr is not None else float(point_value)
        if "ta_rate" in records:
            ta_pv = ta_pv * records["ta_rate"][TA_arr[:, L.TA_EXEC] != 0]
        ta_ref = ta_exec[:, L.TA_REF]
        ta_req_vec = np.abs(ta_exec[:, L.TA_REQ]) * ta_ref * ta_pv
        eff_app_arr = np.where(
            (ta_exec[:, L.TA_EREASON] != 0) | (ta_exec[:, L.TA_EAPP] != ta_exec[:, L.TA_APP]),
            ta_exec[:, L.TA_EAPP],
            ta_exec[:, L.TA_APP],
        )
        ta_ord_vec = np.abs(eff_app_arr) * ta_ref * ta_pv
        ta_sup_vec = (ta_exec[:, L.TA_EREASON] != 0) | (ta_exec[:, L.TA_REASON] != 0)
        for sub in metric_subsets:
            if sole_target:
                req_n = float(sum(ta_req_vec.tolist()))
                ord_n = float(sum(ta_ord_vec.tolist()))
                sup_c = int(np.count_nonzero(ta_sup_vec))
            else:
                if len(sub) == 1:
                    (only,) = sub
                    m = ta_si == only
                else:
                    m = np.isin(ta_si, list(sub))
                req_n = float(sum(ta_req_vec[m].tolist()))
                ord_n = float(sum(ta_ord_vec[m].tolist()))
                sup_c = int(np.count_nonzero(ta_sup_vec[m]))
            numpy_metrics[sub] = {"requested_notional": req_n, "ordered_notional": ord_n, "suppression_count": sup_c}
        del ta_si, ta_j, ta_ref, ta_req_vec, eff_app_arr, ta_ord_vec, ta_sup_vec
    else:
        for sub in metric_subsets:
            numpy_metrics[sub] = {"requested_notional": 0.0, "ordered_notional": 0.0, "suppression_count": 0}
    del ta_exec

    first_fill_bar: dict[int, int] = {}
    if len(TF_arr):
        tf_kind = TF_arr[:, L.TF_KIND]
        tf_j = TF_arr[:, L.TF_J].astype(np.int64)
        tf_pv = (pv_arr[tf_j] if pv_arr is not None else float(point_value)) * records.get("tf_rate", 1.0)
        tf_notional = np.abs(TF_arr[:, L.TF_Q]) * TF_arr[:, L.TF_XPX] * tf_pv
        ext_mask = tf_kind == L.TFK_EXT
        ext_filled_notional = float(sum(tf_notional[ext_mask].tolist())) if np.any(ext_mask) else 0.0
        strat_mask = ~ext_mask
        tf_si = TF_arr[:, L.TF_SI].astype(np.int64)
        tf_bar = TF_arr[:, L.TF_BAR].astype(np.int64)
        for si in target_indices:
            m = strat_mask if sole_target else (strat_mask & (tf_si == si))
            if np.any(m):
                first_fill_bar[si] = int(tf_bar[m].min())
        for sub in metric_subsets:
            if sub == real_targets:
                filled_n = ext_filled_notional
            elif sole_target:
                filled_n = float(sum(tf_notional[strat_mask].tolist())) if np.any(strat_mask) else 0.0
            elif len(sub) == 1:
                (only,) = sub
                m = strat_mask & (tf_si == only)
                filled_n = float(sum(tf_notional[m].tolist())) if np.any(m) else 0.0
            else:
                m = strat_mask & np.isin(tf_si, list(sub))
                filled_n = float(sum(tf_notional[m].tolist())) if np.any(m) else 0.0
            if sole_target:
                attr_c = int(np.count_nonzero(tf_kind == L.TFK_ATTR))
            elif len(sub) == 1:
                (only,) = sub
                attr_c = int(np.count_nonzero((tf_kind == L.TFK_ATTR) & (tf_si == only)))
            else:
                attr_c = int(np.count_nonzero((tf_kind == L.TFK_ATTR) & np.isin(tf_si, list(sub))))
            numpy_metrics[sub]["filled_notional"] = filled_n
            numpy_metrics[sub]["attribution_fill_count"] = attr_c
        del tf_kind, tf_j, tf_notional, ext_mask, strat_mask, tf_si, tf_bar
    else:
        for sub in metric_subsets:
            numpy_metrics[sub]["filled_notional"] = 0.0
            numpy_metrics[sub]["attribution_fill_count"] = 0

    TD = TD_arr.tolist()
    TS = TS_arr.tolist()
    bars = [int(row[L.TD_BAR]) for row in TD]
    boundaries = [L.TB_NAMES[int(row[L.TD_BND])] for row in TD]
    decision_ids = [f"bar:{bar}:{boundary}" for bar, boundary in zip(bars, boundaries)]
    session_ids = [str(bar) for bar in bars]
    capitals = [float(row[L.TD_CAP]) for row in TD]

    n_dates = len(bar_dates) if bar_dates is not None else 0
    date_iso_cache: dict[int, str] = {}

    def _decision_bar(boundary: str, bar: int) -> str | None:
        row_idx = bar if boundary == "this_close" else bar - 1
        if not (0 <= row_idx < n_dates):
            return None
        iso = date_iso_cache.get(row_idx)
        if iso is None:
            iso = pd.Timestamp(bar_dates[row_idx]).isoformat()  # type: ignore[index]
            date_iso_cache[row_idx] = iso
        return iso

    decisions_meta: list[tuple[dict[str, Any], dict[str, Any] | None, int]] = []
    for k, row in enumerate(TD):
        bar, boundary = bars[k], boundaries[k]
        s0, sn = int(row[L.TD_S0]), int(row[L.TD_SN])
        due = [int(x) for x in TS[s0: s0 + sn]]
        record: dict[str, Any] = {
            "decision_id": decision_ids[k], "bar_index": bar, "execution_boundary": boundary,
            "strategy_count": len(due), "strategy_names": [names[si] for si in due],
        }
        if row[L.TD_STATUS]:
            es, ej = int(row[L.TD_ES]), int(row[L.TD_EJ])
            equity = int(row[L.TD_ERR]) == L.TGE_EQUITY  # TGT-6: the loop's ValueError record
            record.update(status="error", error_type="ValueError" if equity else "TargetPlanningError",
                          error=L.TGE_MESSAGES[int(row[L.TD_ERR])](names[es] if es >= 0 else None, symbols, ej),
                          adjustment_count=0, order_count=0)
            decisions_meta.append((record, None, -1))
        else:
            nadj, nord = int(row[L.TD_NADJ]), int(row[L.TD_NORD])
            diagnostics: dict[str, Any] = {"adjustment_count": nadj, "order_count": nord}
            residuals = {L.BOUND_NAMES[b]: float(row[L.TD_R0 + b]) for b in range(5)
                         if row[L.TD_R0 + b] == row[L.TD_R0 + b]}
            if residuals:
                diagnostics["infeasible_reasons"] = ("infeasible_raw_exposure_bounds",)
                diagnostics["raw_exposure_residuals"] = residuals
            h0, hn = int(row[L.TD_H0]), int(row[L.TD_HN])
            if hn:
                diagnostics["unpriced_symbols"] = tuple(symbols[int(j)] for j in TS[h0: h0 + hn])
            record.update(adjustment_count=nadj, order_count=nord, universe_count=n,
                          suppression_count=int(row[L.TD_NSUP]), error_count=0,
                          status="planned", capital=capitals[k])
            decisions_meta.append((record, diagnostics, int(row[L.TD_A0])))

    sha256 = hashlib.sha256
    quoted_names = [json.dumps(name) for name in names]
    quoted_symbols = [json.dumps(symbol) for symbol in symbols]
    quoted_decisions = [json.dumps(decision) for decision in decision_ids]
    ids: list[str] = []
    if len(TA_arr):
        for dec, si, j, projected, target in zip(*(TA_arr[:, c].tolist() for c in (
                L.TA_DEC, L.TA_SI, L.TA_J, L.TA_PROJ, L.TA_TGT))):
            dec_i, si_i, j_i = int(dec), int(si), int(j)
            if projected - projected != 0.0 or target - target != 0.0:  # not finite: _stable_id raises its error
                ids.append(_stable_id({"owner": "backtest", "decision": decision_ids[dec_i], "strategy": names[si_i],
                                       "symbol": symbols[j_i], "projected": projected, "target": target}))
                continue
            text = (f'{{"decision":{quoted_decisions[dec_i]},"owner":"backtest","projected":{projected!r},'
                    f'"strategy":{quoted_names[si_i]},"symbol":{quoted_symbols[j_i]},"target":{target!r}}}')
            ids.append(sha256(text.encode()).hexdigest()[:20])

    ta_money = [point_values[int(j)] * rate for j, rate in zip(TA_arr[:, L.TA_J], records["ta_rate"])] if "ta_rate" in records else None
    r_names = L.R_NAMES
    xr_names = L.XR_NAMES
    r_no_short = L.R_NO_SHORT

    def _adjustment_dict(k: int, row: list[Any]) -> dict[str, Any]:
        dec = int(row[L.TA_DEC])
        si = int(row[L.TA_SI])
        j = int(row[L.TA_J])
        projected, target, requested = row[L.TA_PROJ], row[L.TA_TGT], row[L.TA_REQ]
        approved = row[L.TA_APP]
        reason = r_names[int(row[L.TA_REASON])]
        ereason = row[L.TA_EREASON]
        eapp = row[L.TA_EAPP]
        if ereason or eapp != approved:
            eff_approved = eapp
            eff_close = row[L.TA_ECLOSE]
            eff_open = 0.0
            eff_reason = (reason if not ereason else
                          "account_model:short_exposure" if int(ereason) == r_no_short
                          else f"stats_group_cap:{(*RT_GROUP_CAP_FIELDS, 'max_same_symbol')[int(ereason) - 1]}")
        else:
            eff_approved = approved
            eff_close = row[L.TA_CLOSE]
            eff_open = row[L.TA_OPEN]
            eff_reason = reason
        capital = capitals[dec]
        after = projected + eff_approved
        xr = row[L.TA_XR]
        status = ("constrained" if xr else
                  "suppressed" if eff_approved == 0.0 and requested != 0.0 else "approved")
        item: dict[str, Any] = {
            "adjustment_id": ids[k], "strategy_name": names[si], "symbol": symbols[j],
            "projected_quantity": projected, "target_quantity": target,
            "requested_delta": requested, "approved_delta": eff_approved,
            "close_quantity": eff_close, "open_quantity": eff_open, "reason": eff_reason,
            "decision_id": decision_ids[dec], "bar_index": bars[dec], "execution_boundary": boundaries[dec],
            "reference_price": row[L.TA_REF], "execution_price": row[L.TA_RAWPX], "point_value": ta_money[k] if ta_money else point_values[j],
            "target_unit": units[si], "raw_target": row[L.TA_RAWT], "normalized_target_quantity": target,
            "allocation_basis": row[L.TA_ALLOC] or capital, "account_equity": capital,
            "actual_quantity": row[L.TA_ACT], "owned_working_remainder": row[L.TA_WORK],
            "constrained_target_quantity": after, "raw_delta": requested, "rounded_delta": approved,
            "status": status, "policy": dict(target_policy) if target_policy else {}, "internal_quantity_before": row[L.TA_ACT],
            "internal_quantity_after": after, "broker_net_quantity_before": row[L.TA_BROKER],
            "broker_net_quantity_after": row[L.TA_BAFTER],
            "classification": (
                "suppressed" if eff_approved == 0.0
                else "flatten" if target == 0.0
                else "reverse" if projected * target < 0.0
                else "reduce" if abs(target) < abs(projected)
                else "increase"),
        }
        if xr:
            item["execution_reason"] = xr_names[int(xr)]
        return item

    decisions: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    adjustments: list[dict[str, Any]] = []
    for dec_idx, (record, diagnostics, a0) in enumerate(decisions_meta):
        boundary = boundaries[dec_idx]
        bar = bars[dec_idx]
        if diagnostics is not None:
            items = TA_arr[a0: a0 + diagnostics["adjustment_count"]].tolist()
            record["target_set_hash"] = sha256(json.dumps(
                [(names[int(row[L.TA_SI])], symbols[int(row[L.TA_J])], row[L.TA_TGT], row[L.TA_APP]) for row in items],
                separators=(",", ":")).encode()).hexdigest()[:20]
            record["diagnostics"] = diagnostics
            dec_id = decision_ids[dec_idx]
            session = session_ids[dec_idx]
            for k, row in enumerate(items, a0):
                delta = row[L.TA_APP]
                if delta != 0:
                    si = int(row[L.TA_SI])
                    j = int(row[L.TA_J])
                    name = names[si]
                    symbol = symbols[j]
                    projected = row[L.TA_PROJ]
                    target = projected + delta
                    if projected != 0 and target * projected >= 0 and abs(target) < abs(projected) or target == 0:
                        side, intent = ("long" if projected > 0 else "short"), "exit_rule"
                    else:
                        side, intent = ("long" if delta > 0 else "short"), "entry"
                    if projected == 0:
                        leg = "open_long" if target > 0 else "open_short"
                    elif target == 0 or projected * target > 0:
                        leg = "adjust_long" if projected > 0 else "adjust_short"
                    else:
                        leg = "reverse_to_long" if target > 0 else "reverse_to_short"
                    abs_delta = abs(delta)
                    if not (abs_delta > 0.0 and abs_delta - abs_delta == 0.0):
                        abs_delta = require_finite_number(abs_delta, "quantity", positive=True)
                    digest = sha256(
                        f"backtest:{name}:{symbol}:{intent}:{boundary}:{session}:target:{leg}".encode()
                    ).hexdigest()[:12]
                    orders.append({
                        "intent_key": f"{name}:{symbol}:{intent}:{digest}", "symbol": symbol, "strategy_name": name,
                        "side": side, "quantity": abs_delta, "price_type": "market",
                        "limit_price": None, "stop_price": None, "intent": intent, "execution_boundary": boundary,
                        "session_id": session, "parent_intent_key": None, "setup_score": None, "bars_held": 0,
                        "fill_price": None,
                        "metadata": {"target_adjustment_id": ids[k], "target_projected_quantity": projected,
                                     "target_quantity": row[L.TA_TGT], "target_approved_delta": delta,
                                     "target_close_quantity": row[L.TA_CLOSE], "target_open_quantity": row[L.TA_OPEN],
                                     "target_economic_leg": leg},
                        "decision_id": dec_id, "bar_index": bar,
                    })
                if row[L.TA_EXEC]:
                    adjustments.append(_adjustment_dict(k, row))
        record["event"] = "open" if boundary == "next_open" else "close"
        record["decision_bar"] = _decision_bar(boundary, bar)
        decisions.append(record)

    if consume and isinstance(records, dict):
        records.pop("ta", None)

    fills: list[dict[str, Any]] = []
    external_fills: list[dict[str, Any]] = []
    tfk_liq, tfk_ext = L.TFK_LIQ, L.TFK_EXT
    kind_names = L.KIND_NAMES
    tf_money = [point_values[int(j)] * rate for j, rate in zip(TF_arr[:, L.TF_J], records["tf_rate"])] if "tf_rate" in records else None
    for start_i in range(0, len(TF_arr), 4096):
        for n, row in enumerate(TF_arr[start_i: start_i + 4096].tolist(), start_i):
            kind = int(row[L.TF_KIND])
            bar = int(row[L.TF_BAR])
            j = int(row[L.TF_J])
            if kind == tfk_ext:
                dec = int(row[L.TF_DEC])
                boundary = boundaries[dec]
                decision = decision_ids[dec] if bar == bars[dec] else f"bar:{bar}:{boundary}"
                q = row[L.TF_Q]
                external_fills.append({
                    "adjustment_id": None, "decision_id": decision, "strategy_index": None,
                    "strategy_name": "_broker_net", "symbol_index": j, "symbol": symbols[j], "bar_index": bar,
                    "execution_boundary": boundary, "signed_quantity": q,
                    "external_signed_quantity": q, "formula_price": row[L.TF_FPX],
                    "execution_price": row[L.TF_XPX], "commission": row[L.TF_COMM],
                    "point_value": tf_money[n] if tf_money else point_values[j], "record_type": "target_external_fill",
                    "component_count": int(row[L.TF_NCOMP]),
                })
                continue
            si = int(row[L.TF_SI])
            if kind == tfk_liq:
                exit_kind = kind_names[int(row[L.TF_XKIND])]
                fills.append({
                    "adjustment_id": None, "decision_id": f"liquidation:{bar}:{exit_kind}", "strategy_index": si,
                    "strategy_name": names[si], "symbol_index": j, "symbol": symbols[j], "bar_index": bar,
                    "execution_boundary": exit_kind, "signed_quantity": row[L.TF_Q],
                    "formula_price": row[L.TF_FPX], "execution_price": row[L.TF_XPX],
                    "commission": row[L.TF_COMM], "point_value": tf_money[n] if tf_money else point_values[j],
                    "requested_quantity": row[L.TF_REQ], "remaining_quantity": 0.0,
                    "closed_quantity": row[L.TF_CLOSED], "opened_quantity": row[L.TF_OPENED],
                    "realized_pnl": row[L.TF_REAL],
                })
                continue
            dec = int(row[L.TF_DEC])
            boundary = boundaries[dec]
            decision = decision_ids[dec] if bar == bars[dec] else f"bar:{bar}:{boundary}"
            adj = int(row[L.TF_ADJ])
            fills.append({
                "adjustment_id": ids[adj] if adj >= 0 else f"working:{si}:{j}:{bar}",
                "decision_id": decision, "strategy_index": si, "strategy_name": names[si], "symbol_index": j,
                "symbol": symbols[j], "bar_index": bar, "execution_boundary": boundary,
                "signed_quantity": row[L.TF_Q], "formula_price": row[L.TF_FPX],
                "execution_price": row[L.TF_XPX], "commission": row[L.TF_COMM], "point_value": tf_money[n] if tf_money else point_values[j],
                "requested_quantity": row[L.TF_REQ], "remaining_quantity": row[L.TF_REM],
                "closed_quantity": row[L.TF_CLOSED], "opened_quantity": row[L.TF_OPENED],
                "realized_pnl": row[L.TF_REAL], "record_type": "target_attribution_fill",
                "external_signed_quantity": 0.0,
            })

    del ids
    if consume and isinstance(records, dict):
        records.pop("tf", None)

    trade_episodes: list[dict[str, Any]] = []
    te_rate = records["te_rate"].reshape(-1, 2) if "te_rate" in records else None
    for start_i in range(0, len(TE_arr), 4096):
        for n, row in enumerate(TE_arr[start_i: start_i + 4096].tolist(), start_i):
            si = int(row[L.EP_SI])
            j = int(row[L.EP_J])
            gross = row[L.EP_GROSS]
            ecomm = row[L.EP_ECOMM]
            xcomm = row[L.EP_XCOMM]
            div = row[L.EP_DIV]
            trade_episodes.append({
                "strategy_index": si, "symbol_index": j, "side": int(row[L.EP_SIDE]),
                "quantity": row[L.EP_Q], "entry_execution_price": row[L.EP_EPX],
                "exit_execution_price": row[L.EP_XPX], "opened_bar": int(row[L.EP_OBAR]),
                "closed_bar": int(row[L.EP_CBAR]), "gross_pnl": gross,
                "entry_commission": ecomm, "exit_commission": xcomm, "dividends": div,
                "strategy_name": names[si], "symbol": symbols[j],
                "net_pnl": float(gross - ecomm - xcomm + div),
                "record_role": "secondary_target_trade_episode",
            })
            if te_rate is not None:
                money = row[L.EP_Q] * point_values[j]
                rates = te_rate[n].tolist()
                trade_episodes[-1].update(point_value=point_values[j], entry_rate=rates[0], exit_rate=rates[1],
                                          entry_value=money * row[L.EP_EPX] * rates[0], exit_value=money * row[L.EP_XPX] * rates[1])

    if consume and isinstance(records, dict):
        records.pop("te", None)

    return {
        "prebuilt": True,
        "strategy_mask": mask,
        "adjustments": adjustments,
        "orders": orders,
        "fills": fills,
        "external_fills": external_fills,
        "trade_episodes": trade_episodes,
        "decisions": decisions,
        "first_fill_bar": first_fill_bar,
        "numpy_metrics": numpy_metrics,
        "last_prices": last_prices,
        "quantities": quantities,
        "held_positions": quantities != 0,
        "prior_targets": prior_targets,
        "point_value": raw.get("_money_now", point_value),
    }


def _asked_weights_notes(strategies: list[Any], raw: Mapping[str, Any], data: Mapping[str, Any],
                         options: Mapping[str, Any], specs: Any = ()) -> list[dict[str, Any]]:
    """The info lines on event owners sized by weight and the owners of books of one event (whose column is among
    ``specs``) whose account held something else than they asked for, or more than its own money: buys cut by the cash
    or the leverage limit, else longs and shorts (each symbol net over all books) that add up to more than that limit;
    and weights in symbols that were no members of the universe on that day."""
    from photontest.columns import is_weights_column
    from photontest.engine import record_layout as L

    records, events = raw.get("target_records"), ("this_close", "next_open")
    owners = {si: [data[st.target_events[event]] for event in events] for si, st in enumerate(strategies)
              if getattr(st, "target_events", None) is not None and st.qty_type == "weight"
              and not getattr(st, "is_tracker", False) and all(st.target_events[event] in data for event in events)}
    one_event = [str(spec.config.get("alias")) for spec in specs if is_weights_column(spec.config)]
    owners.update({si: [np.zeros(len(data["rows"])), data[st.quantity_expr]] for si, st in enumerate(strategies)
                   if si not in owners and st.qty_type == "weight" and not getattr(st, "is_tracker", False)
                   and str(getattr(st, "quantity_expr", None)) in one_event and st.quantity_expr in data})
    if not owners or records is None or not len(records["ta"]):
        return []
    # the cash limit bounds longs less shorts, ``max_leverage`` the longs
    leverage = float(options.get("max_leverage") or 1.0) if options.get("enable_leverage") else 1.0
    rows, days = np.asarray(data["rows"]), len(data["grid"])
    asked, net = {event: np.zeros(days) for event in events}, {event: np.zeros(len(rows)) for event in events}
    wanted = np.zeros(len(rows), dtype=bool)
    for close, open_ in owners.values():
        for event, weights in zip(events, (close, np.where(np.isnan(open_), close, open_))):  # missing: held through
            weights = np.nan_to_num(weights)
            counted = weights if leverage <= 1 else weights.clip(min=0.0)
            asked[event] += np.bincount(rows, weights=counted, minlength=days)
            if event == "next_open":  # the run ends before the open its last day decides for
                weights = np.where(rows == days - 1, 0.0, weights)
            net[event] += weights
            wanted |= weights != 0
    gross = np.maximum(*(np.bincount(rows, weights=np.abs(held), minlength=days) for held in net.values()))
    legs = np.flatnonzero(records["ta"][:, L.TA_XR] == L.XR_NAMES.index("cash_at_fill"))
    legs = legs[np.isin(records["ta"][legs, L.TA_SI], list(owners))]
    cut = []
    for decision in np.unique(records["ta"][legs, L.TA_DEC]).astype(int):
        event = L.TB_NAMES[int(records["td"][decision, L.TD_BND])]
        row = int(records["td"][decision, L.TD_BAR]) - (event == "next_open")
        if asked[event][row] > leverage * 1.01:  # a cut of a full account's rounding and costs is no news
            cut.append((asked[event][row], row))
    names = ", ".join(f"'{strategies[si].name}'" for si in owners)
    dates, notes = pd.DatetimeIndex(data.get("dates", pd.DatetimeIndex(data["grid"]))), []

    def note(handler: str, action: str, message: str) -> None:
        notes.append({"stage": "info", "handler": handler, "exception_type": "Info", "fallback_action": action,
                      "message": message.replace("%", " %")})

    if cut:
        most, row = max(cut, key=lambda item: item[0])
        note("weights_cut", "cut_to_limit",
             f"{names} asked for up to {most:.0%} of the account ({dates[row].date()}); it may hold at most {leverage:.0%}"
             f"{' in longs' if leverage > 1 else ', longs less shorts'}, so buys were cut at {len(cut)} "
             f"opens{' and closes' if net['this_close'].any() else ''}. Lower the weights, or raise the limit with the "
             "options enable_leverage=True and max_leverage")
    elif gross.max() > leverage * 1.01 and options.get("max_gross_exposure") is None:
        row = int(gross.argmax())
        note("weights_gross", "none",
             f"{names} asked for up to {gross[row]:.0%} of the account, longs and shorts added up ({dates[row].date()}): "
             "the account limits only the longs less the shorts. To cap the sum, give the book the event overlay "
             "t.interval_cap(overnight=1, day=1), in a script IntervalCap(overnight = 1, day = 1)")
    if "is_in_universe" in data:
        outside = np.flatnonzero(wanted & (np.nan_to_num(data["is_in_universe"]) == 0))
        if outside.size:
            at = int(outside[rows[outside].argmin()])  # the rows go symbol by symbol: the first day
            symbol = data["symbols"][int(np.searchsorted(data["offsets"], at, side="right")) - 1]
            note("weights_outside", "no_buys",
                 f"{names} asked for symbols on days when they are not in the universe (is_in_universe), first {symbol} "
                 f"on {dates[int(rows[at])].date()}: they are not bought then, and one already held is not increased. Read the "
                 'column in the leaf, t.leaf(..., inputs=("is_in_universe",)), and give such symbols the weight 0')
    return notes


def _dollar_cap_notes(strategies: list[Any], capital: float, options: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The info line on an account cap below 1 % of the account beside targets sized by weight: such a number was meant
    as a part of the account, and the caps are money unless ``exposure_mode`` is ``"weight"``."""
    small = [f"{key}={float(options[key]):g}" for key in ("max_gross_exposure", "max_net_exposure", "max_long_net_exposure",
                                                          "max_short_net_exposure")
             if options.get(key) is not None and 0 < float(options[key]) < 0.01 * float(capital)]
    if not small or str(options.get("exposure_mode") or "").lower() == "weight" or not any(
            _is_target(st) and st.qty_type in ("weight", "percent", "fraction") for st in strategies):
        return []
    return [{"stage": "info", "handler": "weights_cap", "exception_type": "Info", "fallback_action": "none",
             "message": (f"the account cap {', '.join(small)} is an amount of money, not a part of the account. For a part "
                         'of the account add the option exposure_mode="weight" (1.0 is then 100 %)')}]


def _vol_target_notes(specs: Any, data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The info line on a ``t.vol_target`` that states no ``bars_per_year`` in a run whose bars are not stock days: it
    counts 252 a year. The number of bars a year here is read from the run's dates, for this text alone."""
    from photontest.columns import is_weights_column, resolve_column_spec
    from photontest.metrics.calculator import calendar_periods_per_year
    from photontest.tree._book import _parts
    from photontest.tree._library import YEAR, _vol_target

    dates = pd.DatetimeIndex(data.get("dates", pd.DatetimeIndex(data["grid"])))
    a_day = np.unique(dates.normalize(), return_counts=True)[1]
    year = calendar_periods_per_year(dates) * int(np.median(a_day)) if len(a_day) else YEAR
    if year == YEAR or not any(
            part.fn is _vol_target and "bars_per_year" not in dict(part.params) for spec in specs if is_weights_column(spec.config)
            for part in _parts(resolve_column_spec("", spec.config)[0].__photontest_tree__)):
        return []
    times = (year / YEAR) ** 0.5
    return [{"stage": "info", "handler": "weights_vol_target", "exception_type": "Info", "fallback_action": "none",
             "message": (f"the volatility target of the weights book counts {YEAR} bars a year, and this data has about {year}: "
                         f"where it scales the book, the real yearly volatility is about {times:.2g} times the target. "
                         f"Write bars_per_year={year} in t.vol_target (VolTarget in a script)")}]


def _slot_notes(specs: Any) -> list[dict[str, Any]]:
    """The info line on each weights book of a backtest: when its parts trade. One table of weights gives other results
    at another timing."""
    from photontest.columns import is_weights_column, resolve_column_spec
    from photontest.tree._book import SLOT_WORDS, event_outputs

    books: dict[int, tuple[str, Any]] = {}
    for spec in specs:
        if str(spec.config.get("out")) in event_outputs("book") and is_weights_column(spec.config):
            name = str(spec.config["alias"]).removesuffix("_open").removesuffix("_close").removesuffix("_book")
            found = resolve_column_spec("", spec.config)[0].__photontest_tree__
            books.setdefault(id(found), (name, found))  # the open and the close column read one book
    return [{"stage": "info", "handler": "weights_slots", "exception_type": "Info", "fallback_action": "none",
             "message": f"the weights book '{name}' trades by slot: " + "; ".join(
                 f"{slot} ({SLOT_WORDS[slot]})" if slot in SLOT_WORDS else f"at {slot}" for slot in book.slots)}
            for name, book in books.values() if book.slots]


def _split_weights_notes(specs: Any, data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The info line on a weights book in a run that applies splits, so on raw prices: its functions and blocks read
    the closes as they are."""
    from photontest.columns import is_weights_column

    split = np.asarray(data["split_ratio"], dtype=np.float64)
    hits = np.flatnonzero(np.isfinite(split) & (split != 1.0) & (split != 0.0))
    books = [f"'{spec.config.get('alias')}'" for spec in specs if hits.size and is_weights_column(spec.config)]
    if not books:
        return []
    at = int(hits[0])
    symbol = data["symbols"][int(np.searchsorted(data["offsets"], at, side="right")) - 1]
    day = pd.DatetimeIndex(data.get("dates", pd.DatetimeIndex(data["grid"])))[int(data["rows"][at])].date()
    more = f" and {hits.size - 1} more" if hits.size > 1 else ""
    return [{"stage": "info", "handler": "weights_split", "exception_type": "Info", "fallback_action": "raw_prices",
             "message": (f"the weights book columns {', '.join(books[:2])} read raw prices with a split in them ({symbol} "
                         f"on {day}{more}): the book's functions and its blocks (rebalance, volatility, hedge, drawdown) "
                         "take the split for a price move. Give the run split-adjusted prices, without split_ratio")}]


_OWNER_FEES_DDDLR = ("RealTest dollar drawdown with owner FeesList is unsettled: native fees_true differs from "
                     "net-equity dollar drawdown; percentage DD and TWEQ remain supported")


def _owner_flows(strategies: list[Any], program: Any, dates: Any, start_row: int, orders: bool) -> list:
    """Row 22: the owner FeesList / CashList amounts as (row, strategy, fee, cash), by row then strategy, on the rows
    [PY] compiler.owner_dated_values books them (each test day's first bar)."""
    from photontest.engine.compiler import owner_dated_values

    owners = []
    for si, strategy in enumerate(strategies):
        fee = owner_dated_values(strategy, "owner_fees_in_out", "FeesList", dates, len(dates), start_row)
        cash = owner_dated_values(strategy, "owner_cash_in_out", "CashList", dates, len(dates), start_row)
        if fee is None and cash is None:
            continue
        if any(_is_target(other) for other in strategies):
            not_live("a deposit, a withdrawal or a fee by date beside a target strategy")  # live, the money moves at the broker
        if orders:
            raise RustUnsupported(f"{strategy.name}: FeesList / CashList in Orders mode (live: step it on the "
                                  "Python core, portfolio_options.core: python)")
        owners.append((si, np.zeros(len(dates)) if fee is None else fee,
                       np.zeros(len(dates)) if cash is None else cash))
    if not owners:
        return []
    # [PY] driver.py refuses S.DDDlr / S.MaxDDDlr reads with a FeesList (native probe pending); same message
    if any(strategy.owner_fees_in_out is not None for strategy in strategies) and any(
            node.op in ("portfolio:rtdddlr", "portfolio:rtmaxdddlr") for node in program.nodes):
        raise ValueError(_OWNER_FEES_DDDLR)
    # [PY] driver.py refuses S.Equity[k] with an owner CashList (543 P1-b3); same message
    if any(strategy.owner_cash_in_out is not None for strategy in strategies) and any(
            node.op == "portfolio:rtequity" for node in program.nodes):
        raise ValueError(OWNER_CASHLIST_EQUITY_SERIES)
    return [(t, si, float(fee[t]), float(cash[t])) for t in range(len(dates)) for si, fee, cash in owners
            if fee[t] != 0.0 or cash[t] != 0.0]


def _owner_cash_flows(flows: Sequence[Any], strategies: list[Any], rows: int) -> np.ndarray | None:
    """[PY] results.py owner_cash_flows: the (rows, strategies) CashList amounts, when any strategy has a CashList."""
    if not any(getattr(strategy, "owner_cash_in_out", None) is not None for strategy in strategies):
        return None
    out = np.zeros((rows, len(strategies)))
    for t, si, _, cash in flows:
        out[t, si] += cash
    return out


def _check_strategy_fields(strategies: list[Any]) -> None:
    for strategy in strategies:
        _quantity_round_step(strategy, 0.0)


def _check_qty_final_forms(strategy: Any, table: Mapping[str, int], program: Any, *, selector: str,
                           resolved: Mapping[str, Any], entry_time: str, close_entries: bool, on_clock: bool,
                           allow_missing_bar: bool) -> None:
    """E1c + row 24: the QtyFinal and QtyPrice: FillPrice forms the core ports ([PY] driver._apply_qty_final_with_context,
    _fill_one_entry; kernel _fill_scheduled / _fill_pending): RealTest selector entries at the next open (market or
    price orders) and market close entries on the test clock, sized from the account cash without leverage or capital
    sizing; pyramid adds size through Quantity; StatsGroup reservations keep a QtyFinal order's value. The rest keep
    named refusals."""
    from photontest.capital_sizing import capital_sizing_active, resolve_capital_sizing

    qty_final = "qty_final" in table
    fill_price = getattr(strategy, "qty_price", None) == "fill_price"
    if not (qty_final or fill_price):
        return
    labels = [label for flag, label in ((qty_final, "QtyFinal"), (fill_price, "QtyPrice: FillPrice")) if flag]
    label = " and ".join(labels)
    if selector != "realtest" and qty_final and any(name in table for name in ("entry_limit", "entry_stop")):
        # [PY] the sequential selector sizes every order at its fill (driver.py _fill_one_entry, QtyFinal after the
        # fill-time size); a market order runs on the core (row 17 g), a price order's resting size is not ported
        raise RustUnsupported(f"{strategy.name}: QtyFinal on price orders with the sequential selector is not "
                              "supported yet")
    if close_entries:
        # Row 24: a market close entry on the test clock runs ([PY] the deferred close batch: QtyFinal reads the cash
        # before the bar's entry fills, _preclose_cash_by_strategy; the core's preclose_cash). A scheduled NextClose
        # sizes from its decision row's bases (C7, row 35 routing) and a close-price order routes by row 35: both stay.
        # QtyFinal on the sequential selector's close entries has no parity case yet.
        if selector != "realtest" and qty_final:
            raise RustUnsupported(f"{strategy.name}: QtyFinal with close entries and the sequential selector is not "
                                  "supported yet")
        if on_clock:
            raise RustUnsupported(f"{strategy.name}: {label} with close entries on a strategy clock is not supported "
                                  "yet")
        if "entry_limit" in table or "entry_stop" in table:
            raise RustUnsupported(f"{strategy.name}: {label} with close-price entry orders is not supported yet")
    elif entry_time != "next_open":
        raise RustUnsupported(f"{strategy.name}: {label} with {entry_time} entries is not supported yet")
    if resolved.get("enable_leverage") or capital_sizing_active(*resolve_capital_sizing(resolved)):
        # [PY] the QtyFinal clamp reads the bar's opening long book and the capital budget
        raise RustUnsupported(f"{strategy.name}: {label} with leverage or capital sizing is not supported yet")
    # Row 24 (R5.2): with pyramiding QtyFinal sizes the opening fill only; an add sizes through Quantity ([PY] driver.py
    # Codex F6 note; engine.rs's add path never applies QtyFinal)
    from photontest.engine.compiler import _use_realtest_entry_time_defaults

    carry = bool(getattr(strategy, "entry_time", None) or resolved.get("entry_time") or on_clock
                 or _use_realtest_entry_time_defaults(dict(resolved)))
    if allow_missing_bar and (qty_final or selector != "realtest" or carry):
        # C16 (batch B): QtyPrice: FillPrice runs with AllowMissingBar only where the missing-bar carry is off (no
        # explicit EntryTime, the RealTest selector); with the carry the core sizes a fill after a missing bar from
        # that bar's missing close and drops it, where the last observed close is the right basis (review finding 4)
        raise RustUnsupported(f"{strategy.name}: {label} with AllowMissingBar is not supported yet")
    # Row 24 (C4): QtyFinal with StatsGroup caps runs: a smaller positive fill keeps the order's reservation value, a
    # zero one frees its position count and value but keeps its new-entry count ([PY] driver.py
    # _finalize_stats_group_cap_scheduled_reservations; engine.rs NumericCapBook::finalize)
    # Row 24: FillPrice with Reduce runs: Reduce cuts the admission at the order price, the fill sizes again from
    # Quantity at the fill price ([PY] _fill_one_entry / _fill_pending_creation_time_candidate: the cut is not read).
    # Row 24 (C5): FillPrice with fill-bar quantity timing runs (market entries only, checked above: the prepared
    # matrix's fill-bar value, the core's order quantity).
    if fill_price:
        if on_clock:
            # C5: a resting order on a strategy clock sizes again from the clock's mapped decision row at its fill
            # ([PY] quantity_matrix[t] / _entry_decision_formula_bar via the source rows); the core's fill reads the
            # test clock's previous row
            raise RustUnsupported(f"{strategy.name}: QtyPrice: FillPrice on a strategy clock is not supported yet")
        if "quantity_expr" in table and program.flags[table["quantity_expr"]] & {"position", "portfolio"}:
            # C5: [PY] evaluates a runtime Quantity again at each fill with the live Cash and the bar's sizing Equity
            # at the setup row (_compute_entry_shares); the core does so too. Book counts, exposure and statistics
            # read at the fill keep the refusal (the batch's count overrides and the opening book are not ported).
            reads = _portfolio_reads(program, table["quantity_expr"]) | {
                op for op in _node_ops(program, table["quantity_expr"]) if op.startswith("position:")}
            if reads - {"portfolio:cash", "portfolio:equity"}:
                raise RustUnsupported(f"{strategy.name}: QtyPrice: FillPrice with a runtime Quantity reading "
                                      f"{sorted(reads - {'portfolio:cash', 'portfolio:equity'})} is not supported yet")


def _quantity_round_step(strategy: Any, default: float) -> float:
    value = getattr(strategy, "qty_round", None)
    if value is None:
        return default
    try:
        step = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0  # A prepared static formula is carried separately in the strategy field table.
    if not np.isfinite(step) or step < 0.0:
        raise RustUnsupported(f"{strategy.name}: QtyRound must be finite and non-negative")
    return step


def _check_account_model(strategies: list[Any], options: Mapping[str, Any], symbols: list[str]) -> Any:
    """Use the Python account capability boundary, including metadata and leverage."""
    model = str(options.get("account_model") or "").strip()
    if not model:
        return None
    from photontest.account_models import AccountCapabilityRequest, resolve_account_capabilities

    asset = str(options.get("asset_class") or options.get("market") or "equity").strip().lower()
    asset = {"crypto": "crypto_spot", "spot": "crypto_spot", "future": "futures"}.get(asset, asset)
    return resolve_account_capabilities(AccountCapabilityRequest(
        model_id=model, asset_class=asset,
        instrument_metadata=options.get("instrument_metadata_by_symbol"),
        required_symbols=tuple(symbols),
        declared_sides=tuple("long" if str(getattr(st, "side", "long")).lower().startswith("l") else "short"
                             for st in strategies if not getattr(st, "is_tracker", False)),
        requested_leverage=options.get("max_leverage", 1.0) if options.get("enable_leverage") else 1.0,
    ))


def _interest_spec(options: Mapping[str, Any], dates: pd.DatetimeIndex, start_row: int,
                   coarse: Any = None) -> dict[str, Any]:
    """Resolve static rate/calendar inputs; Rust owns the balance transitions."""
    from photontest.engine.driver_accounting import balance_accrual_years, idle_cash_rates, prior_close_balance_rates
    from photontest.timeframe import make_timeframe_config

    def rate(key: str) -> float:
        value = float(options.get(key, 0.0) or 0.0)
        return value if np.isfinite(value) and value > 0.0 else 0.0

    balance = None
    if options.get("account_interest_model") == "balances_v1":
        rows = len(dates)
        # [PY] driver balance_account_rows: interest never posts on a Daily event row only trackers need
        account_rows = (np.ones(rows, dtype=bool) if coarse is None
                        else ~np.asarray(coarse.tracker_only_event_rows, dtype=bool))
        if options.get("risk_free_rate_series") is not None:
            cash, margin = prior_close_balance_rates(dates, account_rows, options, rows)
        else:
            cash = (np.full(rows, rate("cash_interest_rate_annual")) if options.get("idle_cash") is None
                    else idle_cash_rates(dates, options["idle_cash"], rows))
            margin = np.full(rows, rate("margin_interest_rate_annual"))
        short_borrow = rate("short_borrow_interest_rate_annual")
        short_proceeds = rate("short_proceeds_interest_rate_annual")
        enabled = options.get("risk_free_rate_series") is not None or np.any(cash) or np.any(margin) or short_borrow or short_proceeds
        years = balance_accrual_years(dates, rows, account_rows) if enabled else np.zeros(rows)
        # Warmup is not an interest-bearing account date; the first test date is the date of the account's first
        # row at or after the start (driver.py `_first_account_rows`).
        start = min(max(0, start_row), rows)
        first = np.flatnonzero(account_rows[start:])
        years[:start + (int(first[0]) if first.size else 0) + 1] = 0.0
        balance = {"years": years.tolist(), "cash_rates": cash.tolist(), "margin_rates": margin.tolist(),
                   "short_borrow_rate": short_borrow, "short_proceeds_rate": short_proceeds}
    financing = [0.0, 0.0]
    if options.get("accrue_financing_interest"):
        cfg = make_timeframe_config(timeframe=str(options.get("timeframe") or "1d"),
            market=str(options.get("market") or "equity"), bars_per_session=options.get("bars_per_session"),
            trading_days_per_year=int(options.get("trading_days_per_year", 252)))
        periods = float(options.get("financing_periods_per_year") or cfg.periods_per_year)
        if not np.isfinite(periods) or periods <= 0.0:
            periods = float(cfg.periods_per_year)
        financing = [rate("long_financing_rate_annual") / periods, rate("short_borrow_rate_annual") / periods]
    return {"balance_interest": balance, "financing_rates": financing}


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _is_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _is_all(members: Any) -> bool:
    """StatsGroup members ALL / * (a string, or the RTS import's one-element list)."""
    if isinstance(members, str):
        return members.strip().upper() in {"ALL", "*"}
    return isinstance(members, (list, tuple)) and len(members) == 1 and str(members[0]).strip().upper() in {"ALL", "*"}


def _max_new_formulas(strategies: list[Any], options: Mapping[str, Any]) -> None:
    """Put each group's MaxNewPos formula on its first member, so the lowering reads it there: one field per group
    ([PY] compiler.py max_new_rules keeps one rule per group), max_new_positions, then max_new_positions_2, ... on a
    strategy that is the first member of several such groups (row 30). ``_max_new_fields`` maps group to field."""
    raw = options.get("stats_groups") or {}
    if isinstance(raw, list):
        raw = {str(g.get("name", g.get("id", i))): g for i, g in enumerate(raw) if isinstance(g, Mapping)}
    names = {st.name: st for st in strategies}
    for group_name, cfg in raw.items():
        if not isinstance(cfg, Mapping):
            continue
        # the group cap aliases the compiler takes (compiler.py cap_aliases: MaxNewPos, MaxNewPositions)
        value = next((v for k, v in cfg.items()
                      if str(k).lower().replace("_", "") in {"maxnewpositions", "maxnewpos"}), None)
        members = cfg.get("strategies", cfg.get("members"))
        if _is_all(members):
            members = [st.name for st in strategies if not getattr(st, "is_tracker", False)]
        if isinstance(value, str) and not _is_number(value) and isinstance(members, (list, tuple)) \
                and members and all(str(m) in names for m in members):
            # the first member in strategy order holds the formula (compiler.py owners[0])
            owner = names[min((str(m) for m in members), key=[st.name for st in strategies].index)]
            fields = getattr(owner, "_max_new_fields", None) or {}
            owner._max_new_fields = fields
            field = "max_new_positions" if not fields else f"max_new_positions_{len(fields) + 1}"
            fields[str(group_name)] = field
            setattr(owner, field, value)
            if len(set(map(str, members))) > 1:
                # a shared budget: book-level reads only (checked with the group caps)
                owner._max_new_shared = {*getattr(owner, "_max_new_shared", ()), field}


def _group_cap_formulas(strategies: list[Any], options: Mapping[str, Any]) -> None:
    """Put each formula StatsGroup cap, and a MaxEntries rule reading the book, on its group's first member
    (compiler.py cap_rules: owner = first member), so the lowering reads it there as group_<cap>."""
    raw = options.get("stats_groups") or {}
    if isinstance(raw, list):
        raw = {str(g.get("name", g.get("id", i))): g for i, g in enumerate(raw) if isinstance(g, Mapping)}
    order = [st.name for st in strategies]
    aliases = {"maxpositions": "max_positions", "maxexposure": "max_gross_exposure", "maxgrossexp": "max_gross_exposure",
               "maxgrossexposure": "max_gross_exposure", "maxnetexp": "max_net_exposure",
               "maxnetexposure": "max_net_exposure", "minnetexp": "min_net_exposure", "minnetexposure": "min_net_exposure"}
    for name, cfg in raw.items():
        if not isinstance(cfg, Mapping):
            continue
        members = cfg.get("strategies", cfg.get("members"))
        for key, value in cfg.items():
            cap = aliases.get(str(key).lower().replace("_", ""))
            if key == "max_entries" and isinstance(value, str) and not _is_number(value) and \
                    _group_entry_rule(value, options.get("parameters") or {}, str(name))[1]:
                cap = "max_entries"  # row 7: a book-reading MaxEntries rule
            if cap is None or not isinstance(value, str) or _is_number(value):
                continue
            if _is_all(members):
                owners = [st.name for st in strategies if not getattr(st, "is_tracker", False)]
            else:
                owners = sorted((str(m) for m in members or () if str(m) in order), key=order.index)
            if not owners:
                raise RustUnsupported(f"a formula StatsGroup {cap} needs a member")
            owner = strategies[order.index(owners[0])]
            if getattr(owner, f"group_{cap}", None) not in (None, value):
                raise RustUnsupported(f"{owner.name}: two formula StatsGroup {cap} caps on one first member")
            setattr(owner, f"group_{cap}", value)


def _max_entries_library(options: dict) -> None:
    """[PY] run._inline_runtime_library_aliases_in_group_formulas: a MaxEntries formula reads its runtime Library
    items (the book-reading ones) inlined."""
    groups, library = options.get("stats_groups"), options.get("library") or {}
    if not library or not isinstance(groups, Mapping) or not any(
            isinstance(cfg, Mapping) and isinstance(cfg.get("max_entries"), str) for cfg in groups.values()):
        return
    from photontest.engine.library import preprocess_library
    from photontest.engine.run import _inline_runtime_library_aliases_in_ast, _runtime_library_keys
    from photontest.expr_ast import ast_to_string
    from photontest.expr_parser import parse_expression

    _, parsed, _ = preprocess_library(dict(library), dict(options.get("parameters") or {}))
    keys = _runtime_library_keys(library, parsed)
    aliases = {str(key).lower(): ast for key, ast in parsed.items() if key in keys}
    if not aliases:
        return
    out = {}
    for name, cfg in groups.items():
        value = cfg.get("max_entries") if isinstance(cfg, Mapping) else None
        if isinstance(value, str) and not _is_number(value):
            cfg = {**cfg, "max_entries": ast_to_string(_inline_runtime_library_aliases_in_ast(
                parse_expression(value), aliases, stack=()))}
        out[name] = cfg
    options["stats_groups"] = out


def _group_entry_rule(value: Any, parameters: Mapping[str, Any], name: str) -> tuple[Any, bool]:
    """[PY] driver.py group_entry_rules: the MaxEntries rule after the same scalar binding, admitted with scalar
    terms and S.Positions/PosCount, or with book totals (row 7; Python raises for the rest); and whether it reads
    the book."""
    from photontest.engine.library import build_scalar_env, substitute_scalars
    from photontest.engine.strategy_numbers import max_entries_reads_book
    from photontest.expr_parser import parse_expression

    try:
        rule = parse_expression(str(value))
        rule = substitute_scalars(rule, build_scalar_env({}, dict(parameters), referenced_asts={name: rule}))
    except (ValueError, TypeError) as exc:
        raise RustUnsupported(f"StatsGroup {name!r}: invalid MaxEntries formula: {exc}") from None
    try:
        return rule, max_entries_reads_book(rule, f"StatsGroup {name!r}: MaxEntries")
    except ValueError as exc:
        raise RustUnsupported(str(exc)) from None


@functools.lru_cache(maxsize=64)
def _group_entry_table(rule: Any, most: int) -> tuple[int, ...] | None:
    """The allowance for every open-position count 0..most, evaluated as [PY] _group_entry_limit_reason evaluates it,
    without the trailing repeats (the core reads count >= len as the last entry). None when any count gives an
    allowance Python raises for (not a finite nonnegative integer)."""
    from photontest.expr_ast import Variable, walk
    from photontest.expr_eval import BarContext, eval_scalar

    reads = any(isinstance(node, Variable) and node.name.lower() in {"s.positions", "poscount"} for node in walk(rule))
    table: list[int] = []
    for count in range(most + 1 if reads else 1):
        positions = float(count)
        try:
            allowance = float(eval_scalar(rule, BarContext(data={"S.Positions": positions, "PosCount": positions})))
        except Exception:
            return None
        if not np.isfinite(allowance) or allowance < 0 or allowance != np.floor(allowance) or allowance >= 2**63:
            return None
        table.append(int(allowance))
    while len(table) > 1 and table[-1] == table[-2]:
        table.pop()
    return tuple(table)


def _group_entry_tables(spec_obj: dict, parameters: Mapping[str, Any], n_sym: int) -> None:
    """Give the core each StatsGroup MaxEntries allowance per open-position count of its members."""
    for group in spec_obj["stats_groups"]:
        value = group.pop("max_entries_rule", None)
        if value is None:
            continue
        rule, book = _group_entry_rule(value, parameters, group["name"])
        if book:
            continue  # the first member's group_max_entries field, evaluated by the core at the allowance moment
        table = _group_entry_table(rule, len(group["members"]) * n_sym)
        if table is None:
            raise RustUnsupported(f"StatsGroup {group['name']!r}: MaxEntries must give a finite nonnegative integer "
                                  "for every position count on the Rust core")
        group["max_entries_available"] = list(table)


def _stats_groups(strategies: list[Any], options: Mapping[str, Any],
                  notes: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Resolve the supported group slice as compiler.py's canonical membership rows. ``notes`` gets compiler.py's
    compile warning for each member skipped under allow_unresolved_group_members."""
    raw = options.get("stats_groups") or {}
    if isinstance(raw, list):
        raw = {str(group.get("name", group.get("id", i))): group
               for i, group in enumerate(raw) if isinstance(group, Mapping)}
    if not isinstance(raw, Mapping):
        raise RustUnsupported("stats_groups must be a mapping or list")
    indices = {strategy.name: i for i, strategy in enumerate(strategies)}
    out = []
    for name, cfg in sorted(raw.items(), key=lambda item: str(item[0])):
        if not isinstance(cfg, Mapping):
            continue  # [PY] ignores non-mapping rows.
        name = str(name)
        members = cfg.get("strategies", cfg.get("members"))
        wildcard = isinstance(members, str) and members.strip().upper() in {"ALL", "*"}
        if isinstance(members, (list, tuple, set)):
            wildcards = [m for m in members if str(m).strip().upper() in {"ALL", "*"}]
            if wildcards and len(members) != 1:
                raise RustUnsupported(f"StatsGroup {name!r}: wildcard must be the only member")
            wildcard = bool(wildcards)
        if wildcard:
            resolved = [i for i, st in enumerate(strategies) if not getattr(st, "is_tracker", False)]
        elif isinstance(members, (list, tuple, set)):
            unresolved = [m for m in members if str(m) not in indices]
            if unresolved and not options.get("allow_unresolved_group_members"):
                # [PY] raises ValueError; the fallback run gives that error
                raise RustUnsupported(f"StatsGroup {name!r}: unresolved member {unresolved[0]!r}")
            for member in unresolved if notes is not None else ():
                # [PY] compiler.py skips the name with a compile warning (a strategy slice of a larger script)
                notes.append({"stage": "compile", "handler": "stats_group_membership", "strategy": None,
                              "symbol": None, "bar": None, "expression": None, "exception_type": "ValueError",
                              "fallback_action": "skip_unresolved_member",
                              "message": (f"stats_groups member {member!r} in group {name!r} matches no strategy in "
                                          "this run (allow_unresolved_group_members=True)")})
            resolved = sorted({indices[str(m)] for m in members if str(m) in indices})
        else:
            raise RustUnsupported(f"StatsGroup {name!r}: members must be ALL or exact strategy names in a list")
        row = {"name": name, "members": resolved, "max_same_symbol": 0,
               "max_positions": None, "max_new_positions": None, "max_gross_exposure": None, "max_symbol_exposure": None,
               "max_entries_available": None, "min_free_cash": None, "min_net_exposure": None, "max_net_exposure": None,
               "max_invested": None, "max_long_invested": None, "max_short_invested": None,
               "max_long_exposure": None, "max_short_exposure": None, "max_new_invested": None}
        # [PY] aliases numeric group caps, but MaxSameSym and MaxEntries use canonical keys.
        cap_names = {"maxpositions": "max_positions", "maxnewpositions": "max_new_positions", "maxnewpos": "max_new_positions",
                     "maxexposure": "max_gross_exposure",
                     "maxgrossexp": "max_gross_exposure", "maxgrossexposure": "max_gross_exposure",
                     "maxsymexp": "max_symbol_exposure", "maxsymbolexposure": "max_symbol_exposure",
                     # E2b ([PY] compiler.py cap_aliases)
                     "maxinvested": "max_invested", "maxlonginv": "max_long_invested",
                     "maxlonginvested": "max_long_invested", "maxshortinv": "max_short_invested",
                     "maxshortinvested": "max_short_invested", "maxlongexp": "max_long_exposure",
                     "maxlongexposure": "max_long_exposure", "maxshortexp": "max_short_exposure",
                     "maxshortexposure": "max_short_exposure",
                     # row 72 ([PY] compiler.py cap_aliases, a bounded cap)
                     **{alias: name for alias, name in CAP_ALIASES.items() if name in _ORDER_BOOK_CAPS},
                     # MaxFillExp and FillShrink (PhotonTest extension): checked at each member's entry fill
                     "maxfillexp": "max_fill_exposure", "maxfillexposure": "max_fill_exposure",
                     "fillshrink": "fill_shrink"}
        for key, value in cfg.items():
            if key in {"name", "id", "strategies", "members"}:
                continue
            canonical = cap_names.get(str(key).lower().replace("_", ""))
            if key == "max_same_symbol":
                try:
                    numeric = float(value or 0)
                except (TypeError, ValueError, OverflowError):
                    numeric = float("nan")
                if not np.isfinite(numeric) or numeric < 0 or numeric != int(numeric) or numeric >= 2**63:
                    raise RustUnsupported(f"StatsGroup {name!r}: max_same_symbol must be a nonnegative integer")
                row[key] = int(numeric)
            elif str(key).lower().replace("_", "") in {"maxsamecat", "maxsamecategory"}:
                # [PY] compiler.py category_cap_aliases: the members' positions, working orders and this pass's cells
                # in the candidate's Category (allocator.try_schedule); a bad value is Python's own error
                try:
                    numeric = float(value)
                except (TypeError, ValueError, OverflowError):
                    numeric = float("nan")
                if not np.isfinite(numeric) or numeric < 0 or numeric != int(numeric) or numeric >= 2**63:
                    raise RustUnsupported(f"StatsGroup {name!r}: MaxSameCat must be a nonnegative integer")
                row["max_same_category"] = int(numeric)
            elif key == "max_entries":
                if value is None:
                    continue
                if not resolved:
                    raise RustUnsupported(f"StatsGroup {name!r}: MaxEntries requires members")
                from photontest.engine.rust.lower import canonical_clock, strategy_clock

                clocks = {canonical_clock(strategy_clock(strategies[i]) or options.get("timeframe") or "1d")
                          for i in resolved}
                if len(clocks) != 1:
                    raise RustUnsupported(f"StatsGroup {name!r}: MaxEntries requires members on the same clock")
                if _group_entry_rule(value, options.get("parameters") or {}, name)[1]:
                    row["max_entries_formula"] = resolved[0]  # spec._group_cap_formulas put it there
                row["max_entries_rule"] = value
            elif key == "min_free_cash":
                # The imported single-position equity case needs no cross-strategy
                # cash reservation book (compiler.py:4207-4227, allocator.py:2271).
                st = strategies[0] if len(strategies) == 1 else None
                zero = (None, "", 0, 0.0, "0", "0.0")
                bounded = (st is not None and not getattr(st, "is_tracker", False)
                           and name == f"__strategy_caps_0_{st.name}" and resolved == [0]
                           and len(raw) == 1 and set(cfg) <= {"name", "id", "strategies", "members", "min_free_cash"}
                           and str(value) in {"0", "0.0"}
                           and options.get("shared_cash", True) and options.get("allow_negative_free_cash") is True
                           and str(options.get("account_type", options.get("AccountType")) or "margin").lower() == "margin"
                           and options.get("account_model") != "usd_cash_equities"
                           and not options.get("enable_leverage")
                           and str(options.get("timeframe") or "1d") == "1d"
                           and getattr(st, "side", "long") == "long" and getattr(st, "qty_type", None) == "shares"
                           and getattr(st, "max_positions", None) == 1
                           and not getattr(st, "allow_pyramid", False)
                           and getattr(st, "entry_time", None) in (None, "next_open")
                           and not getattr(st, "decision_timeframe", None)
                           and getattr(st, "bar_size", None) in (None, "daily", "1d")
                           and all(getattr(st, field, None) in (None, "") for field in ("entry_limit", "entry_stop"))
                           and all(getattr(st, field, None) in zero for field in ("commission", "slippage"))
                           and all(options.get(field) in zero for field in
                                   ("slippage_bps", "open_slip_bps", "max_symbol_exposure",
                                    "max_gross_exposure", "max_long_net_exposure", "max_short_net_exposure")))
                futures = (bool((options.get("realtest_data_bindings") or {}).get("economics"))
                           or any(getattr(strategy, "futures_margin", None) not in (None, "")
                                  for strategy in strategies))
                try:
                    floor = float(value)
                except (TypeError, ValueError, OverflowError):
                    floor = float("nan")
                bounded = bounded or (futures and st is not None and resolved == [0]
                                      and not getattr(st, "is_tracker", False) and options.get("shared_cash", True)
                                      and np.isfinite(floor)
                                      and str(options.get("selector_mode") or "sequential") == "realtest")
                if not bounded:
                    # E2b general form: shared cash, real members, a finite floor ([PY] the compiler refuses the
                    # sequential selector itself)
                    # (C1: separate strategy cash pools the members' cash; an explicit tracker member's working
                    # orders reserve it as any member's, engine.rs allocate_and_fill)
                    if not np.isfinite(floor) or str(options.get("selector_mode") or "sequential") != "realtest":
                        raise RustUnsupported(f"StatsGroup {name!r}: MinFreeCash must be finite with the RealTest "
                                              "selector; the Python engine refuses the rest")
                row[key] = floor
            elif canonical in _ORDER_BOOK_CAPS:
                # Row 72 ([PY] allocator.bounded_group_cap_headroom index 0 to 3, 6, 7): what this bar's admitted orders
                # may hold at their order prices, the group's net dollars and its dollars per Category; [PY] raises on
                # a formula, a non-finite or (but for the net dollars) a negative value
                try:
                    numeric = float(value)
                except (TypeError, ValueError, OverflowError):
                    numeric = float("nan")
                if not np.isfinite(numeric) or (numeric < 0 and "_net_" not in canonical):
                    raise RustUnsupported(f"StatsGroup {name!r}: {canonical} must be a finite nonnegative number "
                                          "(the Python engine refuses the rest)")
                row[canonical] = numeric
            elif (canonical or key) in _GROUP_CAP_KEYS and isinstance(value, str) and not _is_number(value):
                # A formula cap: the first member's lowered group_<cap> field, evaluated once per bar.
                row.setdefault("formula_caps", {})[canonical or key] = resolved[0]
            elif key in {"min_net_exposure", "max_net_exposure"}:
                # Signed equity fractions; a non-finite cap is no cap ([PY] allocator.py:2189-2226).
                try:
                    numeric = float(value)
                except (TypeError, ValueError, OverflowError):
                    raise RustUnsupported(f"StatsGroup {name!r}: {key} must be a number") from None
                row[key] = numeric if np.isfinite(numeric) else None
            elif canonical == "max_new_positions" and isinstance(value, str) and not _is_number(value):
                # A MaxNewPos formula: the first member and its lowered field for this group (_max_new_formulas).
                if not resolved:
                    raise RustUnsupported(f"StatsGroup {name!r}: a MaxNewPos formula requires a member")
                field = (getattr(strategies[resolved[0]], "_max_new_fields", None) or {}).get(name)
                if field is None:
                    raise RustUnsupported(f"StatsGroup {name!r}: a MaxNewPos formula needs its members in a list")
                row["max_new_positions_strategy"] = [resolved[0], field]
            elif canonical is not None:
                if value is None:
                    continue
                try:
                    numeric = float(value)
                except (TypeError, ValueError, OverflowError):
                    numeric = float("nan")
                if np.isnan(numeric) or numeric < 0:
                    raise RustUnsupported(f"StatsGroup {name!r}: {canonical} must be a nonnegative number")
                row[canonical] = numeric if np.isfinite(numeric) else None
            else:
                raise RustUnsupported(f"StatsGroup {name!r}: {key} is not supported yet")
        if row.get("fill_shrink") is not None:
            if row.get("max_fill_exposure") is None:
                raise RustUnsupported(f"StatsGroup {name!r}: FillShrink needs MaxFillExp")
            if row["fill_shrink"] > 1.0:
                raise RustUnsupported(f"StatsGroup {name!r}: FillShrink must be a fraction from 0 to 1")
        out.append(row)
    return out


# [PY] driver.py _ALLOC_BASIS_CODES
_ALLOC_BASIS_CODES = {None: 0, "combined": 1, "own": 2, "start": 3}


def _sizing_basis(strategies: list[Any], program: Any, resolved: Mapping[str, Any],
                  groups: list[dict[str, Any]]) -> list[tuple[int, float, bool]]:
    """E1: per strategy its allocation basis code, scale and whether it sizes from the account ([PY] driver.py
    alloc_basis_code, alloc_scale, alloc_combined_rows), with named refusals for the forms the core leaves out."""
    from photontest.capital_sizing import capital_sizing_active, resolve_capital_sizing

    combined = bool(resolved.get("use_combined_equity", True))
    codes = []
    for st in strategies:
        basis = getattr(st, "allocation_basis", None)
        if basis not in _ALLOC_BASIS_CODES:
            raise RustUnsupported(f"{st.name}: allocation_basis {basis!r} is not supported yet")
        codes.append(_ALLOC_BASIS_CODES[basis])
    rows = [(code, float(getattr(st, "allocation_scale", 1.0)), combined and code == 0)
            for st, code in zip(strategies, codes)]
    capital = capital_sizing_active(*resolve_capital_sizing(resolved))
    if capital:
        # E1b: shared-cash capital sizing; these shapes size from it in steps the core does not mirror
        if not resolved.get("shared_cash", True):
            # [PY] entry_budget_base_strat: each strategy's budget is its own equity's sizing capital
            raise RustUnsupported("capital sizing with separate strategy cash is not supported yet")
        for st in strategies:
            if bool(getattr(st, "allow_pyramid", False)) and int(getattr(st, "max_pyramid", 0) or 0) > 0:
                raise RustUnsupported(f"{st.name}: pyramiding with capital sizing is not supported yet")
            # C61 (batch B): QtyPrice: OrderPrice runs with capital sizing (capital_case:1 and hand cases with factors,
            # a fixed capital and account caps EQUAL)
            if (str(getattr(st, "entry_time", None) or resolved.get("entry_time") or "") == "next_close"
                    and (getattr(st, "decision_timeframe", None) or getattr(st, "session", None))):
                raise RustUnsupported(f"{st.name}: scheduled NextClose entries with capital sizing are not "
                                      "supported yet")
    if any(codes):
        # [PY] driver.py _alloc_refusal raises for these; the fallback lets Python report it
        for st, code in zip(strategies, codes):
            if code and getattr(st, "is_tracker", False) and code != _ALLOC_BASIS_CODES["start"]:
                raise RustUnsupported("allocation_basis with a tracker is refused by the Python engine")
            if code and getattr(st, "qty_price", None) == "order_price":
                raise RustUnsupported("allocation_basis with QtyPrice: OrderPrice is refused by the Python engine")
        if capital:
            raise RustUnsupported("allocation_basis with capital sizing is refused by the Python engine")
        if _ALLOC_BASIS_CODES["start"] in codes and not any(
                getattr(st, "realtest_compounded", None) is not None for st in strategies) and any(
                node.op in {"portfolio:rtddpct", "portfolio:rtmaxddpct"} for node in program.nodes):
            # [PY] driver.py _validate_realtest_compounding: a start basis's percentage drawdown is not mapped
            raise RustUnsupported("DDPct with a start allocation basis is refused by the Python engine")
    # the real strategies whose S.Alloc is not the account
    own = [si for si, (st, row) in enumerate(zip(strategies, rows)) if not getattr(st, "is_tracker", False) and not row[2]]
    if not own:
        return rows
    names = ", ".join(strategies[si].name for si in own)
    # 543 row 6: QtyPrice: OrderPrice takes the strategy's own S.Alloc as its trade basis (engine.rs commit_entry),
    # OrderSum's live FillFraction divides by the reader's S.Alloc (engine.rs Ctx::aggregate, R2.7) and a percent
    # StatsGroup cap by the entering strategy's (CASH-8, engine.rs allocate_and_fill group_eq)
    if resolved.get("setupskip_uses_prev_close_equity") and any(
            node.op in {"portfolio:own_order_fraction", "agg:ordersum"} for node in program.nodes):
        # [PY] the SetupSkip reader's eq_ref_ is then prev_close_equity_strat, not its S.Alloc
        raise RustUnsupported(f"{names}: OrderSum with strategy equity sizing and setupskip_uses_prev_close_equity "
                              "is not supported yet")
    for group in groups:
        caps = {key for key in ("max_gross_exposure", "max_symbol_exposure", "min_net_exposure", "max_net_exposure",
                                "max_long_exposure", "max_short_exposure", "max_fill_exposure")
                if group.get(key) is not None} | (set(group.get("formula_caps") or {}) - {"max_positions"})
        # [PY] CASH-8 stats_group_cap_bases: percent group caps divide by the entering strategy's base; the RealTest
        # allocator's (engine.rs group_eq) runs on Rust for ordinary strategies (rows 6, 25; the sequential selector
        # refuses StatsGroups in portfolio_spec)
        if caps and set(group["members"]) & set(own) and any(_is_target(strategies[m]) for m in group["members"]):
            # [PY] _target_stats_group_cap_reason divides a target leg's caps by its base too; no case compares it
            raise RustUnsupported(f"StatsGroup {group['name']!r}: StatsGroup exposure caps over a target member with "
                                  "strategy equity sizing are not supported yet")
    if any(str(getattr(strategies[si], "entry_time", None) or resolved.get("entry_time") or "") == "next_close"
           and (getattr(strategies[si], "decision_timeframe", None) or getattr(strategies[si], "session", None))
           for si in own):
        # [PY] NC-5 next_close_equity_base_history: a scheduled NextClose sizes from its decision close's bases
        raise RustUnsupported(f"{names}: scheduled NextClose entries with strategy equity sizing are not "
                              "supported yet")
    return rows


def _static_exit_rule(expression: Any) -> bool:
    """Whether the Python compiler builds the ExitRule as a static matrix ([PY] compiler.py exit_matrix): no book
    read, no runtime aggregate and no runtime name (BarsHeld, trade fields, ...). A form this check cannot read
    raises (the release would hang on it)."""
    from photontest.engine.compiler import (_RUNTIME_AST_NAMES, _RUNTIME_TRADE_ALIAS_NAMES, _RUNTIME_VAR_TO_OPCODE,
                                            _contains_runtime_aggregate_func, _rewrite_portfolio_intrinsics,
                                            lower_indicator_calls, normalize_compile_ast)
    from photontest.expr_ast import Variable, walk
    from photontest.expr_parser import parse_expression
    from photontest.engine.strategy_numbers import reads_book

    source = lower_indicator_calls(parse_expression(expression) if isinstance(expression, str) else expression)
    if reads_book(source, "exit_rule"):
        return False
    ast = _rewrite_portfolio_intrinsics(normalize_compile_ast(_rewrite_portfolio_intrinsics(source)))
    if _contains_runtime_aggregate_func(ast):
        return False
    runtime = set(_RUNTIME_VAR_TO_OPCODE) | _RUNTIME_TRADE_ALIAS_NAMES | _RUNTIME_AST_NAMES
    runtime = {str(name).lower() for name in runtime}
    return not any(isinstance(node, Variable) and node.name.lower() in runtime for node in walk(ast))


def _group_caps_enabled(groups: list[dict[str, Any]]) -> bool:
    """[PY] driver.py stats_group_cap_enabled: a finite literal aggregate cap (RT_GROUP_CAP_FIELDS), a bounded cap
    (MinFreeCash, a group MaxSymbolExposure, MaxNewInv), a MaxNewPos formula or a formula cap in any group."""
    from photontest.engine.types import RT_GROUP_CAP_FIELDS

    for group in groups:
        if any(group.get(name) is not None and np.isfinite(float(group[name])) for name in RT_GROUP_CAP_FIELDS):
            return True
        if any(group.get(key) is not None for key in ("min_free_cash", "max_symbol_exposure", *_ORDER_BOOK_CAPS)):
            return True
        if group.get("formula_caps") or group.get("max_new_positions_strategy") is not None:
            return True
    return False


_PLAIN_NUMBER = re.compile(r"\s*(\d+(\.\d*)?|\.\d+)\s*")


def _close_timed_levels(strategy: Any, options: Mapping[str, Any]) -> bool:
    """[PY] driver.py exit_stop_times / exit_limit_times: an ExitStop or ExitLimit time declared at a close (the
    strategy's, else the run's), with or without its formula."""
    return any((getattr(strategy, name, None) or options.get(name)) in ("this_close", "next_close")
               for name in ("exit_stop_time", "exit_limit_time"))


def _close_release_flags(strategies: list[Any], resolved: Mapping[str, Any], selector: str,
                         groups: list[dict[str, Any]], scheduled: list[bool]) -> list[bool]:
    """Per strategy: whether a held position whose static ThisClose ExitRule fires at this bar's close gives up its
    slot to the bar's ThisClose entries ([PY] driver.py _rt_next_open_exit_release_mask, kernel _release_mask). Only
    with the RealTest selector under Turns or StatsGroup caps, when every real strategy enters at ThisClose; not on a
    scheduled clock ([PY] execution_source_rows), not with an ExitStop/ExitLimit time declared at a close (with or
    without its formula), and only for a full exit (no ExitQty or a plain number of at least 1). The core applies the
    bar's matrix and close-bar tests (engine.rs)."""
    if selector != "realtest" or not (resolved.get("rt_selection_mode") == "turns" or _group_caps_enabled(groups)):
        return [False] * len(strategies)
    real = [st for st in strategies if not getattr(st, "is_tracker", False)]
    if any(str(getattr(st, "entry_time", None) or resolved.get("entry_time") or "") != "this_close"
                       for st in real):
        return [False] * len(strategies)
    flags = []
    for st, on_clock in zip(strategies, scheduled):
        rule = getattr(st, "exit_rule", None)
        if (on_clock or rule is None or str(rule).strip() == ""
                or str(getattr(st, "exit_time", None) or resolved.get("exit_time") or "next_open") != "this_close"
                or _close_timed_levels(st, resolved)):
            flags.append(False)
            continue
        try:
            static = _static_exit_rule(rule)
        except Exception:  # noqa: BLE001 - a rule this check cannot read keeps a named refusal
            raise RustUnsupported(f"{st.name}: a ThisClose ExitRule the same-close slot release cannot classify is "
                                  "not supported yet") from None
        # [PY] exit_qty_closes_everything: no ExitQty, or one constant of at least 1 (the compiled ExitQty AST)
        exit_qty = getattr(st, "exit_qty", None)
        if static and exit_qty is not None and str(exit_qty).strip() != "":
            if not _PLAIN_NUMBER.fullmatch(str(exit_qty)):
                raise RustUnsupported(f"{st.name}: a static ThisClose ExitRule with an ExitQty formula under the "
                                      "RealTest selector (same-close slot release) is not supported yet")
            static = float(str(exit_qty)) >= 1.0
        flags.append(static)
    return flags


def _constant(node: Any) -> float:
    """A literal arithmetic expression's value (StrategyScore after StratNum and parameters are inlined)."""
    from photontest import expr_ast as A
    import operator

    match node:
        case A.Number(v):
            return float(v)
        case A.Variable(name) if name.lower() in {"true", "false"}:
            return float(name.lower() == "true")
        case A.UnaryOp("-", x):
            return -_constant(x)
        case A.BinOp(op, x, y) if op in {"+", "-", "*", "/"}:
            a, b = _constant(x), _constant(y)
            return {"+": operator.add, "-": operator.sub, "*": operator.mul}[op](a, b) if op != "/" else (
                a / b if b != 0 else 0.0)
        case A.Compare(op, x, y):
            fn = {">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le, "==": operator.eq,
                  "!=": operator.ne}[op]
            return float(fn(_constant(x), _constant(y)))
        case A.FuncCall(name, (c, x, y)) if name.lower() in {"if", "iif"}:
            return _constant(x) if _constant(c) else _constant(y)
    raise RustUnsupported("runtime StrategyScore is not supported yet")


def _strategy_scores(strategies: list[Any], runtime: frozenset[int] | set[int] = frozenset()) -> list[float]:
    """Each strategy's static StrategyScore; a runtime one (543 P1-b6) starts at 0, as [PY] driver.py _strat_scores."""
    from photontest.expr_parser import parse_expression

    scores = []
    for si, st in enumerate(strategies):
        raw = getattr(st, "strategy_score", None)
        if si in runtime or raw is None or (isinstance(raw, str) and not raw.strip()):
            scores.append(0.0)
            continue
        try:
            scores.append(float(raw))
        except (TypeError, ValueError):
            scores.append(_constant(parse_expression(str(raw))))
    return scores


def _strategy_order(scores: list[float]) -> list[int]:
    """Allocation turn order: StrategyScore descending, ties in script order ([PY] driver.py:16821; engine.rs
    turn_order sorts a runtime score's bar the same way)."""
    if not any(scores):
        return list(range(len(scores)))
    return sorted(range(len(scores)), key=lambda i: (np.isnan(scores[i]), -scores[i] if not np.isnan(scores[i]) else 0.0))


# Core evaluations that can fail on the data (eval.rs, funcs.rs, panel.rs), as [PY]'s evaluation of the same formula
_DATA_FAILING_OPS = frozenset({"fn:rescale", "fn:rt_days"})


def _refuse_unrooted_failing_requests(program: Any, symbols: Sequence[str]) -> None:
    """[PY] evaluates every registered producer request, also one only an unused Library item reads, and an error
    there stops the run; the core evaluates what strategy fields read. Refuse a request with a part no strategy field
    reads that can fail on the data (the Python engine then returns its result or its error). A symbol Extern fails
    only when the symbol is absent (panel.rs matches names ignoring case)."""
    if not program.requests:
        return
    nodes = program.nodes
    present = {str(symbol).casefold() for symbol in symbols}

    def reach(roots: Any) -> set[int]:
        seen: set[int] = set()
        stack = [int(r) for r in roots if isinstance(r, int)]
        while stack:
            ident = stack.pop()
            if ident in seen:
                continue
            seen.add(ident)
            stack.extend(nodes[ident].args)
            if nodes[ident].op == "selfref" and isinstance(nodes[ident].attr, int):
                stack.append(nodes[ident].attr)
        return seen

    read = reach(value for table in program.strategies for value in table.values())
    for key, ident in program.requests.items():
        for node in (nodes[i] for i in reach([ident]) - read):
            if node.op == "fn:rescale" and len(node.args) in (5, 6):
                lower, upper = (nodes[i] for i in node.args[1:3])
                if (lower.op == upper.op == "const" and lower.attr != upper.attr
                        and np.isfinite((lower.attr, upper.attr)).all()):
                    continue  # Equal source bounds are Rescale's only data-dependent error.
            if (node.op in _DATA_FAILING_OPS or (node.op == "offset" and nodes[node.args[1]].op != "const")
                    or (node.op == "fn:extern" and str(node.attr).casefold() not in present)):
                raise RustUnsupported(f"an unread producer request ({key}) whose formula can fail on the data "
                                      "(the Python engine evaluates it)")


def _authored_field(strategy: Any, field: str) -> Any:
    """[PY] compiler.py's fill-time availability checks read the authored formula (run.py
    _authored_same_bar_fields), before Daily()/Weekly()/Hourly()/TF() became prepared column names."""
    return getattr(strategy, "_authored_same_bar_fields", {}).get(field, getattr(strategy, field, None))


def portfolio_spec(strategies: list[Any], program: Any, options: Mapping[str, Any], initial_capital: float,
                   clock_ids: Sequence[Any] = (), source_timeframe: Any = None, *,
                   source_symbol_count: int | None = None, orders_mode: bool = False,
                   legacy_clocks: bool = False) -> str:
    """``clock_ids``: per strategy, the native clock (sessions.prepare) its plan comes from, or None.
    ``legacy_clocks``: the native clocks are [PY]'s legacy Weekly/Monthly plans of a Daily test (no clock context).
    ``source_timeframe``: the data's bar size on a clock context, or None without one.
    ``source_symbol_count``: number of symbols on an unclocked panel, if known.
    """
    from photontest.engine.compiler import (_use_realtest_entry_time_defaults, reads_account_state,
                                            reads_unopened_bar, same_bar_entry_unopened_fields)
    from photontest.engine.driver_runtime import compute_strategy_initial_capitals
    from photontest.engine.options import validate_photon_options
    from photontest.engine.rust.lower import Node, canonical_clock, is_max_new_field, strategy_clock
    from photontest.engine.session_risk import exits_at_an_open
    from photontest.timeframe import make_timeframe_config

    checked_options = dict(options)
    if all(getattr(st, "session", None) and getattr(st, "decision_timeframe", None) for st in strategies):
        # Scheduled price orders expire with their owning period, not the legacy bar-age option.
        checked_options.pop("entry_order_days", None)
    if strategies and all(_is_target(st) for st in strategies):
        # The free-cash floor of target-only runs is handled by the target cash check.
        checked_options.pop("min_free_cash", None)
    _check_options(checked_options)
    # DVF declarations name opaque input columns, not formulas to inspect for bar reads.
    checked_options["data_definitions"] = {
        name: value for name, value in dict(options.get("data_definitions") or {}).items()
        if not (isinstance(value, Mapping)
                and "#datavaluefile" in str(value.get("expression") or "").lower())
    }
    _check_strategy_fields(strategies)
    resolved = validate_photon_options(dict(options))
    intraday_clock = make_timeframe_config(
        timeframe=resolved["timeframe"], market=resolved["market"], bars_per_session=resolved.get("bars_per_session"),
    ).is_intraday
    calendar_days = resolved.get("entry_order_calendar_days")
    if calendar_days is not None and int(calendar_days) >= 1:
        # C12 (batch B): [PY] driver.py cal_bars: an unscheduled working order also expires after the calendar days
        # times the run's bars per session; the shorter lifetime wins (entry_order_days 0: the calendar one)
        from photontest.timeframe import make_timeframe_config

        bps = resolved.get("bars_per_session")
        cal_bars = int(calendar_days) * int(make_timeframe_config(
            timeframe=str(resolved.get("timeframe", "1d") or "1d"), market=str(resolved.get("market", "equity") or "equity"),
            bars_per_session=None if bps is None else int(bps)).bars_per_session)
        days = int(resolved.get("entry_order_days", 1))
        resolved = {**resolved, "entry_order_days": cal_bars if days <= 0 else min(days, cal_bars)}
    lot = float(resolved["qty_lot_size"])
    round_mode = resolved["qty_round_mode"]
    fixed_slippage_bps = 0.0
    if resolved.get("slippage_model") == "fixed" or "slippage_model_bps" in resolved:
        # The Python driver owns recoverable warnings for malformed model bps.
        try:
            model_bps = float(resolved.get("slippage_model_bps", 0.0))
        except (TypeError, ValueError, OverflowError):
            model_bps = float("nan")
        if not np.isfinite(model_bps) or model_bps < 0.0:
            raise RustUnsupported("slippage_model_bps must be finite and nonnegative on the Rust core")
        if resolved["slippage_model"] == "fixed":
            fixed_slippage_bps = model_bps
    sqrt_impact_coef = 0.0
    if resolved.get("slippage_model") == "sqrt_impact":
        try:
            sqrt_impact_coef = float(resolved.get("slippage_model_coef", 0.0))
        except (TypeError, ValueError, OverflowError):
            sqrt_impact_coef = float("nan")
        if not np.isfinite(sqrt_impact_coef) or sqrt_impact_coef < 0.0:
            raise RustUnsupported("slippage_model_coef must be finite and nonnegative on the Rust core")
    # 543 row 50b ([PY] impact_models.impact_bps after the slippage model, before the fee): 1 linear, 2 sqrt
    impact_model = {"linear": 1, "sqrt": 2}.get(str(resolved.get("impact_model") or "none"), 0)
    impact_coef = float(resolved.get("impact_model_coef") or 0.0) if impact_model else 0.0
    if impact_model and not impact_coef > 0.0:
        # [PY] prices nothing but still sizes and gates every entry as size-priced (size_priced_entries)
        raise RustUnsupported("impact_model with impact_model_coef 0 is not supported yet")
    # 543 row 15 ([PY] driver.py fee_bps): under fee_model='price_impact' every fill price embeds the fee (with
    # 'commission' a fee_bps raises below, as in [PY])
    fee_bps = float(resolved.get("fee_bps") or 0.0) if resolved.get("fee_model") != "commission" else 0.0
    # [PY] _compute_fill_price's fast path: one multiplication by slippage_bps + fee_bps when no fill-type bps, cost
    # model, fill rounding or default tick is on and no strategy of the fill's kind (the real strategies for a real
    # strategy, all of them for a tracker: E.4) declares a Slippage or route slippage formula or a PriceRound
    fee_fast_run = (resolved.get("fee_model") != "commission"
                    and not any(float(resolved.get(f"{route}_slip_bps") or 0.0) > 0.0
                                for route in ("open", "close", "limit", "stop"))
                    and str(resolved.get("slippage_model") or "none") == "none" and not impact_model
                    and not resolved.get("event_realism")
                    and not float(resolved.get("fill_price_round_step") or 0.0) > 0.0
                    and not resolved.get("rt_default_tick"))

    def _declares_fill_cost(st: Any) -> bool:
        slippage, price_round = getattr(st, "slippage", None), getattr(st, "price_round", None)
        return (slippage is not None and bool(str(slippage).strip())
                or any(getattr(st, name, None) is not None for name in ("open_slip", "close_slip", "limit_slip", "stop_slip"))
                or price_round is not None and not (isinstance(price_round, str) and not price_round.strip()))
    fee_declared = [_declares_fill_cost(st) for st in strategies]
    fee_declared_real = any(d for st, d in zip(strategies, fee_declared) if not getattr(st, "is_tracker", False))
    fill_bar = str(resolved.get("entry_quantity_expr_timing") or "setup_bar").strip().lower() == "fill_bar"
    if int(resolved.get("entry_order_days", 1)) == 0:
        # C17 (batch B): no working orders ([PY] allow_working_orders False): a price order lives its creation bar,
        # as the core's unscheduled orders do (hand cases on 1d, 1h and a 4h clock, both selectors, EQUAL)
        if orders_mode and source_timeframe is not None:
            raise RustUnsupported("Orders mode with entry_order_days=0 requires the base execution clock on Rust")
    selector = str(resolved.get("selector_mode") or "sequential")
    levels_read_book = False  # C26 (W4.5): an intraday ExitStop/ExitLimit reads NetExp or its parts
    price_round_prior: set[int] = set()  # C8 (W4.5): a clocked PriceRound read at the previous observed bar
    if selector not in {"realtest", "sequential"}:
        raise RustUnsupported(f"selector {selector!r} is not supported yet")
    # (E7: a target-only run has no order allocation: _target_spec reads these caps or refuses them by name)
    order_selector = selector == "sequential" and not all(_is_target(st) for st in strategies)
    # C19 (W4.4): the sequential selector checks the account exposure, dollar and symbol caps at each entry fill
    # ([PY] driver.py _check_and_commit_fill; engine.rs sequential_fill_label), then the account MinFreeCash and the
    # bar's MaxNewEntries count (row 17 a, b); the leverage clip is the buying power at the fill (row 17 d)
    pyramid_book = any(bool(getattr(st, "allow_pyramid", False)) and int(getattr(st, "max_pyramid", 0) or 0) > 0
                       for st in strategies)
    coarse_test_clock = source_timeframe is not None and canonical_clock(source_timeframe) != canonical_clock(
        str(resolved.get("timeframe") or "1d"))
    if order_selector and _new_entry_cap(resolved) is not None and (coarse_test_clock or pyramid_book):
        # [PY] the count resets with the test clock's owner period (driver.py test_budget_owner_rows), and pyramid
        # adds have their own path; the core counts the fills of each bar
        raise RustUnsupported("sequential selector with max_new_entries on a coarser test clock or with pyramiding "
                              "is not supported yet")
    floor = float(resolved.get("min_free_cash") or 0.0)
    if floor > 0.0 and not all(_is_target(st) for st in strategies):
        # C12 (W4.5): [PY] enforces the account MinFreeCash only at a Python selector's fill gate (row 17 b), on
        # pyramid adds (engine.rs pyramid add) and on target fills (target.rs fill_fits); the RealTest frozen-share
        # path warns and ignores it, with Reduce too (driver.py min_free_cash_eval, spec.run emits the warning). The
        # sequential selector beside pyramiding, Reduce or target sleeves has no parity case yet.
        if order_selector and any(
                _is_target(st) or (bool(getattr(st, "allow_pyramid", False)) and int(getattr(st, "max_pyramid", 0) or 0) > 0)
                or getattr(st, "reduce", None) not in (None, False, 0, 0.0, "0", "false", "False") for st in strategies):
            raise RustUnsupported("account min_free_cash with the sequential selector beside pyramiding, Reduce or "
                                  "target sleeves is not supported yet")
    groups = _stats_groups(strategies, options)
    for si, strategy in enumerate(strategies):  # the default selector sizes a fraction again at its fill, after the limits admitted it
        if order_selector and _qty_type(strategy) == "fraction" and _group_caps_enabled([g for g in groups if si in g["members"]]):
            raise RustUnsupported(f"{strategy.name}: qty_type 'fraction' beside the limits of a StatsGroup needs selector_mode='realtest'")
    if not order_selector and (capped := [group for group in groups if group.get("max_same_category") is not None]):
        if any(_is_target(strategies[m]) for group in capped for m in group["members"]):
            raise RustUnsupported("StatsGroup MaxSameCat with a target strategy in the group is not supported yet")
    daily_stats = any(node.op in _DAILY_STATISTICS - {"portfolio:rtwinamt"} for node in program.nodes)
    # [PY] driver.py's intraday set: the trade-count statistics keep RealTest's daily period (unsettled intraday)
    intraday_ok = ({"portfolio:rtwinamt", "portfolio:rtnetpctstddev", "portfolio:rtnumber", "portfolio:rtstartequity",
                    "portfolio:rtexposure"} | {f"portfolio:{name}" for name in RT_INTRADAY_EQUITY_READS})
    if any(node.op in (_DAILY_STATISTICS | _INVESTED_READS) - intraday_ok for node in program.nodes) and options.get("timeframe", "1d") != "1d":
        raise RustUnsupported("RealTest period statistics other than WinAmt and the equity statistics require daily data")
    for node_id, node in enumerate(program.nodes):
        # A book total k bars back (strategy_numbers.book_offset_bars): Python refuses the rest with its reason.
        if node.op == "offset" and program.nodes[node.args[0]].op in _LAGGED_STATISTIC_OPS:
            # an equity statistic periods back (strategy_numbers.LAGGED_STATISTICS): k >= 1 reads a completed row
            # (engine.rs lagged_statistic), so a close entry or close target reads no value of its own bar (542)
            count = program.nodes[node.args[1]]
            if not (count.op == "const" and 1.0 <= float(count.attr) <= LAGGED_STATISTIC_MAX_BARS
                    and float(count.attr).is_integer()):
                raise RustUnsupported(f"an equity statistic read periods back needs a whole count up to "
                                      f"{LAGGED_STATISTIC_MAX_BARS}")
            import photon_rust_core
            if ((float(count.attr) > BOOK_OFFSET_MAX_BARS
                 or program.nodes[node.args[0]].op[len("portfolio:"):] in STATISTIC_SERIES)
                    and not getattr(photon_rust_core, "supports_statistic_series", False)):
                # an older core keeps 65 rows and no S.Equity / S.Alloc series (543 P1-b3)
                raise RustUnsupported("a statistic read more than 60 periods back or S.Equity[k] / S.Alloc[k] needs "
                                      "a newer Rust core build (rebuild the Rust core)")
            continue
        if node.op == "offset" and program.flags[node.args[0]] & {"position", "portfolio"}:
            count = program.nodes[node.args[1]]
            outside, items, stack = [], [], [(node.args[0], False)]
            while stack:
                inner_id, in_item = stack.pop()
                (items if in_item else outside).append(inner_id)
                stack.extend((arg, in_item or program.nodes[inner_id].op.startswith("agg:"))
                             for arg in program.nodes[inner_id].args)
            if not (count.op == "const" and float(count.attr) >= 0.0 and float(count.attr).is_integer()
                    and float(count.attr) <= BOOK_OFFSET_MAX_BARS) or any(
                    _runtime_leaf(program, i) for i in outside) or any(
                    program.nodes[i].op.startswith(("portfolio:", "agg:")) or program.nodes[i].op in {
                        "fn:this", "fn:extern@", "fn:setupsum", "fn:s", "fn:extern_at"} for i in items):
                raise RustUnsupported("Offset over a position or portfolio value other than a book total "
                                      "(PositionSum/OrderSum) is not supported")
    strategy_names = {str(st.name).lower() for st in strategies}
    owners = [st for st in strategies if not getattr(st, "is_tracker", False)]
    one_owner = len(owners) == 1 and getattr(owners[0], "allocation", None) in (None, 0, 1)  # StartPercent: S.Equity is a part of the account
    for strategy, table in zip(strategies, program.strategies):
        for name in _TARGET_FORMULAS:  # an event owner's formulas are target quantity formulas
            if _is_target(strategy) and name in table:
                table[name] = _lower_target_position_reads(strategy, program, table[name], strategy_names, one_owner)
    group_names = {str(group["name"]).lower() for group in groups}
    group_sizes = {str(group["name"]).lower(): len(group["members"]) for group in groups}
    tracker_groups = {str(group["name"]).lower() for group in groups if len(group["members"]) > 1
                      and all(getattr(strategies[m], "is_tracker", False) for m in group["members"])}
    for node in program.nodes:
        scope = str(node.attr or "").lstrip("@").lower() if node.op == "fn:extern@" else ""
        if not (scope and scope != "combined" and scope not in strategy_names and scope in group_names):
            continue
        if scope in tracker_groups and any(inner.op in _EQUITY_STATISTICS
                                           for inner in _descendants(program, node.args[0])):
            # compiler.py: a group's equity statistics are its non-tracker members' summed P&L
            raise RustUnsupported(f"Extern(@{scope}, ...): every member of this StatsGroup is a tracker")
        statistics = _MULTI_GROUP_STATISTICS if group_sizes[scope] > 1 else _DAILY_STATISTICS | {
            "portfolio:rtfuturesmargin", "portfolio:rtprevfuturesmargin", "portfolio:rtrollcosts",
            "portfolio:rtprevrollcosts", "portfolio:rtfuturesmarginprev", "portfolio:rtrollcostsprev"}
        if any(inner.op.startswith(("portfolio:", "agg:", "fn:extern")) and inner.op not in statistics
               or inner.op.startswith("position:") and inner.op not in _GROUP_SHARE_READS
               for inner in _descendants(program, node.args[0])):
            # driver.py _eval_scope_extern: a group scope keeps the event's other values; its Shares and statistics
            # are ported (a group of more than one strategy: its equity statistics, WinAmt, Exits, FuturesMargin
            # and RollCosts)
            raise RustUnsupported(f"Extern(@{scope}, ...) over a StatsGroup reads only Shares and the supported "
                                  "statistics on the Rust core")
    for node in program.nodes:
        if node.op == "fn:extern@" and node.attr == "@combined" and any(
                "position" in program.flags[arg] for arg in node.args) and not {
                inner.op for arg in node.args for inner in _outside_items(program, arg)
                if inner.op.startswith("position:")} <= _GROUP_SHARE_READS:
            # R9: Combined(Shares) runs (driver.py _eval_scope_extern sums the members' shares on the symbol)
            raise RustUnsupported("Combined position reads other than Shares are not supported yet")
    sizing = _sizing_basis(strategies, program, resolved, groups)
    capitals = compute_strategy_initial_capitals(strategies, initial_capital)
    # driver.py alloc_own_offset: without strategy allocations every statistics start is the account
    own_offset = all(float(getattr(st, "allocation", 0.0) or 0.0) == 0.0
                     for st in strategies if not getattr(st, "is_tracker", False))
    # Default allocations use account-sized own statistics, independently of attribution (driver.py:3810-3815).
    default_statistics_basis = all(not float(getattr(st, "allocation", 0.0) or 0.0)
                                   for st in strategies if not getattr(st, "is_tracker", False))
    # E0 review round 2, finding 1: a full NextOpen exit leaves the decision-close book when it is decided (engine.rs
    # open exits), so its decision may read only values fixed at that close, not the live account after earlier fills
    # of the same open pass.
    # A formula StatsGroup cap reads the same decision-close book (R1, review 2026-12-03).
    book_cap = ("MaxNewPos formula" if any(is_max_new_field(name) for table in program.strategies for name in table)
                else "formula StatsGroup cap" if any(name in table for table in program.strategies
                                                     for name in _GROUP_CAP_FIELD_NAMES) else None)
    out = []
    runtime_scores: set[tuple[int, str]] = set()  # 543 P1-b6: (strategy, field) of each runtime score the core runs
    slippage_bars_held = set()  # strategies whose base-clock Slippage reads BarsHeld (C30)
    intrabar_cost_reads = []  # strategies whose intraday exit's cost reads the live account (W4.5 review A #2)
    for si, (strategy, table, capital) in enumerate(zip(strategies, program.strategies, capitals)):
        max_new = [name for name in table if is_max_new_field(name)]  # one MaxNewPos formula field per group
        for name in ("exit_rule", "exit_qty") if book_cap else ():
            # the settled equity statistics are fixed at the decision close; the account, the books and the trade
            # statistics (own or through Extern(@...)) move with the pass's earlier fills
            live = sorted(op for op in (_node_ops(program, table[name]) if name in table else ())
                          if op.startswith("portfolio:") and op not in _EQUITY_STATISTICS)
            if live:
                raise RustUnsupported(f"{strategy.name}: {name} reading the live account {live} beside a {book_cap} "
                                      "is not supported yet (the decision-close book would depend on the "
                                      "open's earlier fills)")
        commission_fixed = getattr(strategy, "commission_fixed", None)
        if commission_fixed is not None:
            try:
                value = float(commission_fixed)
            except (TypeError, ValueError, OverflowError):
                value = float("nan")
            if isinstance(commission_fixed, (bool, np.bool_)) or not np.isfinite(value) or value < 0:
                raise RustUnsupported(f"{strategy.name}: commission_fixed must be a finite nonnegative number; Python normalizes invalid scalar commissions")
            commission_fixed = value
        # driver.py:3349-3405: entry/exit_commission_rate -> commission_rate -> global entry/exit_fee_rate (bps).
        fee_rates = [float(resolved.get("entry_fee_rate", 0.0) or 0.0), float(resolved.get("exit_fee_rate", 0.0) or 0.0)]
        rates = {}
        for name in ("commission_rate", "entry_commission_rate", "exit_commission_rate"):
            raw_rate = getattr(strategy, name, None)
            if raw_rate is None:
                continue
            try:
                value = float(raw_rate)
            except (TypeError, ValueError, OverflowError):
                value = float("nan")
            if isinstance(raw_rate, (bool, np.bool_)) or not np.isfinite(value) or value < 0:
                raise RustUnsupported(f"{strategy.name}: {name} must be a finite nonnegative number; Python ignores invalid scalar rates with a warning")
            rates[name] = value
        for side, name in enumerate(("entry_commission_rate", "exit_commission_rate")):
            if name in rates or "commission_rate" in rates:
                fee_rates[side] = rates.get(name, rates.get("commission_rate"))
        same_bar_open = (options.get("use_prev_bar_for_entries") is False
            and getattr(strategy, "entry_time", None) is None and options.get("entry_time") is None
            and not _use_realtest_entry_time_defaults(dict(options))
            and getattr(strategy, "qty_type", None) == "shares"
            and not any(name in table for name in ("entry_limit", "entry_stop"))
            and canonical_clock(strategy_clock(strategy)) in ("", canonical_clock(options.get("timeframe") or "1d"))
            and not options.get("sessions") and not options.get("data_definitions")
            and not getattr(strategy, "session", None)
            and str(resolved.get("price_on_market") or "open").lower() == "open"
            # Same-bar open fills from the signal bar's own H/L/C/V: the Python compiler refuses them (Wave Q4).
            and not same_bar_entry_unopened_fields(strategy, options))
        if (options.get("use_prev_bar_for_entries") is False and getattr(strategy, "entry_time", None) is None
                and not same_bar_open):
            raise RustUnsupported(f"{strategy.name}: use_prev_bar_for_entries=False requires explicit EntryTime")
        if selector == "sequential":
            # E2d: price orders, exit levels, trackers, literal MaxSetups and data-only SetupSkip run on the core
            qty_type = _qty_type(strategy)
            if qty_type == "fraction" and not _is_target(strategy):
                not_live("QtyType fraction with the default selector")  # sized at the fill from the cash left; live sends the size before it
            elif qty_type not in {"shares", "percent", "value", "money"} and not _is_target(strategy):
                raise RustUnsupported(f"{strategy.name}: QtyType {qty_type} with the sequential selector is not "
                                      "supported yet")
            if ("quantity_expr" in table and not _is_target(strategy)
                    and getattr(strategy, "qty_price", None) != "fill_price"
                    and "portfolio:cash" in _portfolio_reads(program, table["quantity_expr"])):
                # the same timing: [PY] _fill_one_entry evaluates Quantity at each fill (_compute_entry_shares,
                # cash_base = the live cash after the bar's earlier fills); the core evaluates it at allocation
                # (QtyPrice: FillPrice sizes again at the fill, engine.rs fill_price_shares)
                raise RustUnsupported(f"{strategy.name}: a Quantity formula reading Cash with the sequential selector "
                                      "is not supported yet")
            if "setup_skip" in table and program.flags[table["setup_skip"]] & {"position", "portfolio"} \
                    and not _portfolio_reads(program, table["setup_skip"]) & _DAILY_STATISTICS:
                # [PY] kernel _allocate_py and _setup_skip_at_fill read the book twice, at allocation and at the fill
                raise RustUnsupported(f"{strategy.name}: a SetupSkip reading the book with the sequential selector "
                                      "is not supported yet")
        for name, label in _RUNTIME_SCORE_LABELS.items():
            if name not in table or not program.flags[table[name]] & {"position", "portfolio"}:
                continue
            # 543 P1-b6: the reads both cores give the same value (_RUNTIME_SCORE_READS); the rest refuses by name
            ops = _node_ops(program, table[name])
            outside = sorted(op for op in ops if op.startswith(("position:", "trade:"))) + sorted(
                _portfolio_reads(program, table[name]) - _RUNTIME_SCORE_READS[name])
            if name == "strategy_score":
                # the core reads it at the strategy's first candidate, [PY] at its first signal: no market data
                outside += sorted({node.op for node in _descendants(program, table[name]) if not node.args
                                   and node.op != "const" and not node.op.startswith("portfolio:")})
            if selector != "realtest" or _is_target(strategy) or outside:
                reason = f" reading {outside}" if outside else " with the sequential selector or target mode"
                raise RustUnsupported(f"{strategy.name}: runtime {label}{reason} is not supported yet")
            runtime_scores.add((si, name))
        for name, label in (("qty_round", "QtyRound"), ("price_round", "PriceRound")):
            if name in table and program.flags[table[name]] & {"position", "portfolio"}:
                # [PY] compiler.py _compile_round_step raises (static data and parameter expressions only).
                raise RustUnsupported(f"{strategy.name}: {label} supports static data and parameter expressions only")
        if "price_round" in table and reads_unopened_bar(_authored_field(strategy, "price_round"), checked_options):
            # Wave Q3 (compiler.py _compile_round_step): the step of the symbol's previous observed bar, NaN included.
            if program.nodes[table["price_round"]].clock:
                # C8 (W4.5): on a strategy clock the core reads the clock's value visible at the symbol's previous
                # observed base bar (engine.rs step, price_round_prior), as [PY] shifts the base-row matrix
                price_round_prior.add(si)
            else:
                root = table["price_round"]
                table["price_round"] = program.add(Node("prior_observed", (root,)), set(program.flags[root]))
        close_times = {"this_close", "next_close"}
        close_only = (  # [PY] compiler.py P7-L M1: every fill of the strategy is at a bar's close
            getattr(strategy, "entry_time", None) in close_times
            and not (getattr(strategy, "entry_limit", None) or getattr(strategy, "entry_stop", None))
            and (exit_mode := normalize_exit_rule_time(getattr(strategy, "exit_time", None) or options.get("exit_time"),
                                                       default="next_open")) in {*close_times, "session_close"}
            and all(getattr(strategy, level, None) in (None, "") or (getattr(strategy, f"{level}_time", None)
                    or options.get(f"{level}_time") or "intraday") in close_times for level in ("exit_stop", "exit_limit"))
            and str(options.get("maintenance_action_mode") or "warn_only").strip().lower() == "warn_only"
            and not exits_at_an_open(strategy, exit_mode, options))
        if "slippage" in table and not close_only and reads_unopened_bar(_authored_field(strategy, "slippage"),
                                                                           checked_options):
            # [PY] M1a refuses this unless every fill of the strategy is at a close (C7, batch B: the close-only form
            # runs on Rust, the fill bar's values at its close)
            raise RustUnsupported(f"{strategy.name}: a Slippage formula reading the fill bar's H/L/C/V is not "
                                  "supported yet")
        reduce_floor = None
        reduce_round_after = False
        reduce_formula = "reduce" in table
        reduce_on_target = _is_target(strategy) and isinstance(getattr(strategy, "reduce", None), (str, Expr))
        if (getattr(strategy, "reduce", None) not in (None, False, 0, 0.0, "0", "false", "False")
                and not reduce_on_target):
            # E2c / row 25 Reduce ([PY] allocator.allocate_entries_realtest: _compute_reduce_shares over the account
            # and StatsGroup caps, then the bounded caps (MinFreeCash, the group symbol cap)): the forms below keep
            # named refusals
            from photontest.reduce import validate_reduce

            if not reduce_formula:
                try:
                    reduce_floor = float(validate_reduce(strategy.reduce))
                except ValueError:
                    raise RustUnsupported(f"{strategy.name}: Reduce must be a bool or a finite nonnegative number; the "
                                          "Python engine refuses the rest") from None
            if selector != "realtest":
                raise RustUnsupported(f"{strategy.name}: Reduce requires the RealTest selector; the Python engine "
                                      "refuses the rest")
            # [PY] driver.py realtest_reduce_qty_round_steps: a QtyRound declaration (a real strategy's for a real
            # one, any for a tracker) moves Reduce's rounding to the post-allocation pass
            reduce_round_after = any(getattr(other, "qty_round", None) is not None for other in strategies
                                     if getattr(strategy, "is_tracker", False) or not getattr(other, "is_tracker", False))
        # [PY] gates on the previous completed session even for a literal true formula ("True", "1"); a non-text
        # value fails in its preparation
        daily_setup = getattr(strategy, "daily_setup", None) not in (None, "")
        if daily_setup and not isinstance(strategy.daily_setup, str):
            raise RustUnsupported(f"{strategy.name}: a non-text DailySetup (the Python engine reports it)")
        pyramiding = bool(getattr(strategy, "allow_pyramid", False)) and int(getattr(strategy, "max_pyramid", 0) or 0) > 0
        on_strategy_clock = bool(getattr(strategy, "decision_timeframe", None)
                                 or getattr(strategy, "bar_size", None) not in (None, "daily", "1d"))
        # Row 47 ([PY] driver.py pyramid block): the add fills at the close of the row carrying the packed entry
        # signal (on a scheduled clock the execution row the decision is gathered onto), and checks the account
        # exposure, dollar and symbol caps on the close book and the ordinary StatsGroup caps (+1 position, +1 new)
        for group in groups:
            if not pyramiding or si not in group["members"]:
                continue
            if (group.get("max_entries_rule") is not None or group["max_symbol_exposure"] is not None
                    or group["min_free_cash"] is not None or any(group.get(key) is not None for key in _ORDER_BOOK_CAPS)):
                # [PY] compiler.py: bounded group caps and MaxEntries refuse aggregate pyramiding
                raise RustUnsupported(f"{strategy.name}: pyramiding with StatsGroup MaxEntries or bounded caps (the "
                                      "Python engine refuses them)")
            if group.get("formula_caps") or group.get("max_new_positions_strategy") is not None:
                raise RustUnsupported(f"{strategy.name}: pyramiding with StatsGroup formula caps is not supported yet")
            if any(group.get(key) is not None for key in _GROUP_BOOK_CAPS) and any(
                    _is_target(other) and str(other.entry_time or "next_open") in {"this_close", "next_close"}
                    for other in strategies):
                # [PY] a close-time target boundary runs before the adds and rebuilds the group book
                # (_recompute_stats_group_caps: new entries 0, values at the close); the core's book is not rebuilt there
                raise RustUnsupported(f"{strategy.name}: pyramiding in a capped StatsGroup beside a NextClose/ThisClose "
                                      "target sleeve is not supported yet")
        account_money_caps = (any(resolved.get(key) is not None and np.isfinite(float(resolved[key])) for key in
                                  ("max_gross_exposure", "max_long_net_exposure", "max_short_net_exposure"))
                              or any(cap is not None for cap in _account_caps(resolved)))
        if pyramiding and account_money_caps and (
                any(not getattr(other, "is_tracker", False) and (
                    getattr(other, "entry_limit", None) not in (None, "")
                    or getattr(other, "entry_stop", None) not in (None, "")
                    or str(getattr(other, "entry_time", None) or options.get("entry_time") or "") in {
                        "this_close", "next_close"}
                    or getattr(other, "allow_missing_bar", None)) for other in strategies)
                or (_participation(resolved.get("max_volume_participation")) > 0.0
                    and str(resolved.get("volume_overflow") or "truncate").strip().lower() == "spill")):
            # [PY] the add's account caps also hold the working orders, spill remainders and queued ThisClose orders
            # at their order price (_reserved_order_values, _queued_close_reservation_values): not ported
            raise RustUnsupported(f"{strategy.name}: pyramiding with account exposure caps beside resting price "
                                  "orders, close entries, AllowMissingBar or volume spill is not supported yet")
        if pyramiding and "category" in table:
            raise RustUnsupported(f"{strategy.name}: pyramiding with category is not supported yet")
        if _qty_type(strategy) == "fraction" and not _is_target(strategy):
            # [PY] sizes a pyramid add and a scheduled NextClose order (decision-row cash) from cash the core does not
            # carry there (plan row 47)
            if pyramiding:
                raise RustUnsupported(f"{strategy.name}: QtyType fraction with pyramiding is not supported yet")
        if (pyramiding and getattr(strategy, "qty_price", None) == "order_price"
                and any(getattr(strategy, name, None) not in (None, "")
                        for name in ("open_slip", "close_slip", "limit_slip", "stop_slip"))
                and (getattr(strategy, "entry_limit", None) not in (None, "")
                     or getattr(strategy, "entry_stop", None) not in (None, "")
                     or getattr(strategy, "allow_missing_bar", None)
                     or str(getattr(strategy, "entry_time", None) or options.get("entry_time") or "next_open")
                     not in {"next_open", "this_close"})):
            # [PY] the add's route slip formula reads the order price (_scheduled_order_price_anchor); the core ports
            # the market order's decision-row close (R4.5), not a price order's level or a carried decision
            raise RustUnsupported(f"{strategy.name}: pyramid add with QtyPrice: OrderPrice on a price order, "
                                  "AllowMissingBar or a close-time entry is not supported yet")
        for name in ("entry_setup", "exit_rule", *max_new):
            if name in table and any(op.startswith("agg:") for op in _node_ops(program, table[name])):
                # Same rule as the Python engine (strategy_numbers.reads_book): only book-reading forms use the
                # decision-time book.
                if not is_max_new_field(name) and not _reads_book(program, table[name], name):
                    raise RustUnsupported(f"{strategy.name}: {name} PositionSum/OrderSum outside Combined is not supported yet")
                if name == "exit_rule" and str(getattr(strategy, "exit_time", None) or options.get("exit_time")
                                               or "next_open") != "next_open":
                    raise RustUnsupported(f"{strategy.name}: book-reading ExitRule requires NextOpen exits")
                if name == "entry_setup" and str(getattr(strategy, "entry_time", None) or options.get("entry_time")
                                                 or "") in {"this_close", "next_close"}:
                    raise RustUnsupported(f"{strategy.name}: book-reading EntrySetup with close entries is not supported yet")
        if any(name in table and any(
                node.op == "fn:extern@" and any("position" in program.flags[arg] for arg in node.args)
                for node in _descendants(program, table[name])) for name in (*max_new, *_GROUP_CAP_FIELD_NAMES)):
            # Python reads the rule at symbol 0, the Rust core at a symbol with a bar: a position differs
            raise RustUnsupported(f"{strategy.name}: a MaxNewPos formula reading a position through Extern(@...) "
                                  "is not supported")
        if "entry_setup" in table and _node_ops(program, table["entry_setup"]) & _EQUITY_STATISTICS and str(
                getattr(strategy, "entry_time", None) or options.get("entry_time") or "") in {"this_close", "next_close"}:
            raise RustUnsupported(f"{strategy.name}: equity statistics in EntrySetup with close entries are not "
                                  "supported yet")
        close_entries = str(getattr(strategy, "entry_time", None) or options.get("entry_time") or "") in {
            "this_close", "next_close"}
        if getattr(strategy, "entry_skip_each_bar", False) and close_entries:
            # [PY] re-checks a close-entry strategy's resting orders in its close batch, not in the main pass
            raise RustUnsupported(f"{strategy.name}: EntrySkipEachBar with close entries is not supported yet")
        for name in ("entry_skip", "quantity_expr"):
            if name not in table or _is_target(strategy):  # a target decision's book reads: _target_spec
                continue
            book_reads = _portfolio_reads(program, table[name]) & (_OPEN_BOOK | _LIVE_COUNTS | {"agg:positionsum"})
            if not book_reads:
                continue
            # Gap batch C: [PY] reads the close-phase EntrySkip on the book at the close and sizes pyramid adds and
            # fill-bar quantities elsewhere; those forms are not ported.
            if close_entries:
                raise RustUnsupported(f"{strategy.name}: {name} reading {sorted(book_reads)} with close entries is "
                                      "not supported yet")
            if name == "quantity_expr" and (pyramiding or fill_bar or selector != "realtest"):
                # [PY] sizes these at the fill (sequential selector, fill-bar timing) or at the add (pyramiding)
                raise RustUnsupported(f"{strategy.name}: Quantity reading {sorted(book_reads)} with pyramiding, "
                                      "fill-bar quantity timing or the sequential selector is not supported yet")
        live_reads = (_portfolio_reads(program, table["quantity_expr"])
                      & (_ACCOUNT_EQUITY_READS | _STRATEGY_M2M_READS | _OWN_EQUITY_READS)
                      if "quantity_expr" in table and not _is_target(strategy) else set())
        if live_reads & _STRATEGY_M2M_READS:
            import photon_rust_core
            if not getattr(photon_rust_core, "supports_quantity_m2m", False):
                raise RustUnsupported(f"{strategy.name}: a Quantity reading S.M2M needs a newer Rust core build")
        if live_reads and selector != "realtest":
            # as Cash above: [PY] _fill_one_entry sizes each order at its fill (_compute_entry_shares; the snapshot
            # memo is cleared after each fill), so a later entry of the bar sees the earlier fills' cash and marks;
            # the core sizes at allocation (QtyPrice: FillPrice with these reads is refused below)
            raise RustUnsupported(f"{strategy.name}: a Quantity formula reading {sorted(live_reads)} with the "
                                  "sequential selector is not supported yet")
        live_reads -= _OWN_EQUITY_READS  # OwnEquity: the lifecycle refusals (_refuse_position_reads)
        if live_reads and (pyramiding or same_bar_open):
            # pyramiding: [PY] sizes an add at the add; same-bar open: [PY] marks the book at this bar's close, after
            # the open the entry fills at (KNOWN_BUGS Review-A-1), engine.rs account_equity at the previous close
            raise RustUnsupported(f"{strategy.name}: Quantity reading {sorted(live_reads)} with pyramiding or a "
                                  "same-bar open entry is not supported yet")
        for name in (*_GROUP_CAP_FIELD_NAMES, *sorted(getattr(strategy, "_max_new_shared", None) or ())):
            if name not in table:
                continue
            # strategy_numbers.check_book_level_formula: account values only through Combined(...)/Extern(@...)
            stack = [table[name]]
            while stack:
                node = program.nodes[stack.pop()]
                if node.op == "fn:extern@":
                    continue
                if node.op.startswith("agg:"):
                    if not node.attr[0]:
                        raise RustUnsupported(f"{strategy.name}: a group cap formula's book total must be Combined(...)")
                    continue
                if node.op.startswith(("portfolio:", "position:")):
                    raise RustUnsupported(f"{strategy.name}: a group cap formula reads {node.op} outside Combined(...)")
                stack.extend(node.args)
            if str(getattr(strategy, "entry_time", None) or options.get("entry_time") or "") in {"this_close", "next_close"}:
                raise RustUnsupported(f"{strategy.name}: a group cap formula with close entries is not supported yet")
        if max_new and str(getattr(strategy, "entry_time", None) or options.get("entry_time")
                                                 or "") == "this_close":
            # [PY] driver.py reads a MaxNewPos formula on the book at the decision close, which for an unshifted
            # (ThisClose) entry context is the current bar's: no snapshot exists yet, so Python raises ValueError.
            raise RustUnsupported(f"{strategy.name}: a MaxNewPos formula with ThisClose entries (the Python engine "
                                  "cannot read the book at the current close)")
        if any(name in table and any(
                node.op != "const" and not node.args and not node.op.startswith(("portfolio:", "position:"))
                for node in _outside_items(program, table[name], skip=_SYMBOL_INVARIANT))
                for name in (*max_new, *_GROUP_CAP_FIELD_NAMES)):
            raise RustUnsupported(f"{strategy.name}: a MaxNewPos formula may read parameters, S.Positions, the book, "
                                  "fixed-symbol Extern values and cross-sectional aggregates only")
        if any(node.op.startswith("position:") for name in (*max_new, *_GROUP_CAP_FIELD_NAMES) if name in table
               for node in _outside_items(program, table[name], skip=_SYMBOL_INVARIANT)):
            # Row 30 (RUST-CORE note 2026-12-16): the core evaluates the cap at its best-scored candidate's symbol,
            # [PY] at symbol 0 (driver.py j_=0, and the loop cannot read BarsSinceEntry/BarsSinceExit at all). The
            # RealTest guide gives capacity formulas no symbol context (realtest_guide.txt 13128): NATIVE-PENDING.
            raise RustUnsupported(f"{strategy.name}: a MaxNewPos formula reading the caller's position "
                                  "(BarsSinceEntry, BarsSinceExit, ...) is not supported")
        if any(name in table and any(
                node.op == "fn:this" or (node.op.startswith("agg:") and node.attr[1])
                for node in _descendants(program, table[name]))
                for name in (*max_new, *_GROUP_CAP_FIELD_NAMES)):
            # The core evaluates the cap once per bar at its first candidate's symbol: a book total over the caller's
            # symbol or a This(...) read would let the top-ranked symbol set the whole cap ([PY] refuses it too).
            raise RustUnsupported(f"{strategy.name}: a MaxNewPos formula reading the caller's symbol in a book total "
                                  "(PositionSum(..., Symbol), This(...)) is not supported")
        for name, root in table.items():
            ops = _node_ops(program, root)
            if name == "futures_margin" and pyramiding and "position" in program.flags[root] and {
                    node.op for node in _descendants(program, root) if node.op.startswith("position:")} - {
                    "position:shares", "position:fill_shares", "position:fillshares", "position:side"}:
                # R4.6: an add's FuturesMargin reads Shares as the PRE-add holding on its formula row ([PY]
                # _futures_margin_for, _sizing_position_kwargs); other position values are not traced for adds
                raise RustUnsupported(f"{strategy.name}: pyramiding with a FuturesMargin reading position values "
                                      "other than Shares and Side is not supported yet")
            if name == "limit_extra" and program.flags[root] & {"position", "portfolio"}:
                raise RustUnsupported(f"{strategy.name}: limit_extra must be static, as in the Python engine")
            if name == "setup_skip" and "fn:extern@" in ops and ops & {"position:shares", "position:fill_shares"}:
                raise RustUnsupported(f"{strategy.name}: SetupSkip Extern Shares is rejected by the Python field contract")
            if name in {"exit_rule", "exit_stop", "exit_limit", "exit_qty", "exit_stop_qty", "exit_limit_qty"} and any(
                node.op == "fn:extern@" and any("position" in program.flags[arg] for arg in node.args)
                for node in _descendants(program, root)
            ):
                raise RustUnsupported(f"{strategy.name}: {name} Extern position reads are rejected by the Python field contract")
            if name in {"exit_rule", "exit_stop", "exit_limit", "exit_qty", "exit_stop_qty", "exit_limit_qty"} and any(
                node.op == "fn:extern@" and any(op.startswith("portfolio:") and not op.startswith("portfolio:rt")
                                                for arg in node.args for op in _node_ops(program, arg))
                for node in _descendants(program, root)
            ):
                # finding 10: Extern(@scope, Cash) and the like; [PY] runs only strategy statistics there
                raise RustUnsupported(f"{strategy.name}: {name} Extern account reads are rejected by the Python field "
                                      "contract")
            if name not in {"exit_rule", "exit_stop", "exit_limit", "exit_qty", "exit_stop_qty", "exit_limit_qty"} and (
                    _node_ops(program, root) & {"position:exit_num", "position:exitnum", "position:fill_qty", "position:fillqty"}):
                raise RustUnsupported(f"{strategy.name}: {name}: ExitNum/FillQty are supported only in exit formulas")
            for node in _descendants(program, root):
                if node.op != "fn:extern@":
                    continue
                inner = _node_ops(program, node.args[0])
                # [PY] driver.py _eval_scope_extern gives a scope its own book: exposures and counts of the scope's
                # live positions at the formula row's close over the scope's equity (the caller's for Combined),
                # and a strategy or group scope's Cash/Equity from its own equity snapshot (D:11127-11250). The core
                # has none of these (a strategy scope read 0, Combined the caller's value).
                scoped = inner & (_OPEN_BOOK | _LIVE_COUNTS | _OWN_EQUITY_READS | _STRATEGY_M2M_READS | _INVESTED_READS
                                  | {"portfolio:pendingcount", "portfolio:s.pending", "portfolio:s.alloc"})
                if node.attr != "@combined":
                    scoped |= inner & {"portfolio:cash", "portfolio:equity"}
                if scoped:
                    raise RustUnsupported(f"{strategy.name}: {name} reading {sorted(scoped)} through "
                                          f"Extern({node.attr}, ...) is not supported yet")
                if node.attr == "@combined" and name not in ("entry_skip", *_TARGET_FORMULAS) and any(
                        "position" in program.flags[arg] for arg in node.args):
                    # R9 is ported where its timing is settled (RUST_CORE_SEMANTICS.md 8.1); main refused it everywhere
                    raise RustUnsupported(f"{strategy.name}: {name}: Combined position reads outside the supported "
                                          "allocation aggregates are not supported yet")
            if name == "commission" and "portfolio:equity" in _portfolio_reads(program, root) and (
                    _is_target(strategy) or (bool(getattr(strategy, "allow_pyramid", False))
                                             and int(getattr(strategy, "max_pyramid", 0) or 0) > 0)):
                raise RustUnsupported(f"{strategy.name}: a Commission formula reading Equity with target mode or "
                                      "pyramiding is not supported yet")
            reads = _portfolio_reads(program, root) - _PORTFOLIO_READS.get(
                "max_new_positions" if is_max_new_field(name) else name, set())
            if name in _TARGET_FORMULAS and _is_target(strategy):
                reads.discard("agg:positionsum")  # _target_spec checks the named scope
            level_time = getattr(strategy, f"{name}_time", None) if name in ("exit_stop", "exit_limit") else "x"
            if reads & _OPEN_BOOK and level_time in (None, "intraday"):
                # C26 (W4.5): an intraday ExitStop/ExitLimit reads NetExp and its parts on the book at the end of the
                # open phase at the open marks ([PY] kernel _ib_open A_IB_*; engine.rs level_book). Row 33 (P3-b2): on
                # a Daily clock over intraday bars, a native clock or a Session's clock too: a level frozen for its
                # owner period is set on the period's first row from that row's opening book ([PY]
                # _set_intrabar_levels refreshes it there with the bar's _set_opening_levels context; engine.rs
                # set_levels, the same level_book). Other strategy clocks: not traced, refused.
                # A close- or open-qualified one keeps the refusal: [PY]'s qualified-phase LongExp values a position at
                # its entry value, the core marks it at the close (W4.5 fix check)
                from photontest.engine.rust.lower import canonical_clock as _cc, strategy_clock as _sc
                level_clock, test_bars = _cc(_sc(strategy)), _cc(options.get("timeframe") or "1d")
                own_plan = ((si < len(clock_ids) and clock_ids[si] is not None)
                            or (test_bars in INTRADAY and level_clock == "1d"))
                if (_is_target(strategy) or orders_mode or bool(resolved.get("exit_before_alloc"))
                        or ((level_clock not in ("", test_bars) or getattr(strategy, "session", None))
                            and not own_plan)):
                    raise RustUnsupported(f"{strategy.name}: {name} reading NetExp or its parts on a strategy clock "
                                          "other than a Daily, native or Session clock, in target mode, Orders mode "
                                          "or with exit_before_alloc is not supported yet")
                if (_participation(resolved.get("max_volume_participation")) > 0.0
                        and str(resolved.get("volume_overflow") or "truncate").strip().lower() == "spill"):
                    # corpus probe 2026-11-27 (spill_case:1): with volume spill the level's book differs from [PY]'s
                    raise RustUnsupported(f"{strategy.name}: {name} reading NetExp or its parts with volume spill is "
                                          "not supported yet")
                reads -= _OPEN_BOOK
                levels_read_book = True
            if reads:
                raise RustUnsupported(f"{strategy.name}: {name} reads {sorted(reads)} (not supported there yet)")
        for name in ("exit_limit_time", "exit_stop_time"):
            if getattr(strategy, name, None) not in (None, "intraday", "this_close", "next_close", "next_open"):
                raise RustUnsupported(f"{strategy.name}: {name} is not supported yet")
        # C17 (W4.5): close- and open-qualified ExitStop / ExitLimit ([PY] kernel _close_exits / _open_exits)
        level_at = {"this_close": 1, "next_close": 2, "next_open": 3}
        stop_at = level_at.get(getattr(strategy, "exit_stop_time", None), 0) if "exit_stop" in table else 0
        limit_at = level_at.get(getattr(strategy, "exit_limit_time", None), 0) if "exit_limit" in table else 0
        close_limit = getattr(strategy, "exit_limit_time", None) == "this_close" and "exit_limit" in table
        exit_time = normalize_exit_rule_time(getattr(strategy, "exit_time", None), default=resolved["exit_time"])
        if exit_time == "session_close":
            if intraday_clock and str(getattr(strategy, "exit_qty", None) or "").strip():
                raise ValueError(f"{strategy.name}: exit_time 'session_close' closes the whole position at the session close; a partial exit quantity (exit_qty) is not supported with it")
            if _is_target(strategy):
                raise RustUnsupported(f"{strategy.name}: exit_time 'session_close' is not supported in target mode")
            if not intraday_clock:
                exit_time = "this_close"
        raw_entry_time = getattr(strategy, "entry_time", None) or options.get("entry_time")
        has_price_order = "entry_limit" in table or "entry_stop" in table
        if _is_target(strategy) and has_price_order:
            raise RustUnsupported(f"{strategy.name}: target mode with price-order timing is not supported yet")
        # The wire's next_open denotes the existing next-bar price-order path;
        # [PY]'s default and explicit Intraday both use that path's H/L touch.
        entry_time = "next_open" if raw_entry_time in (None, "intraday") else str(raw_entry_time)
        if entry_time not in {"next_open", "this_close", "next_close"}:
            raise RustUnsupported(f"{strategy.name}: entry_time {entry_time} is not supported yet")
        if entry_time in {"this_close", "next_close"} and ("entry_limit" in table or "entry_stop" in table):
            # Row 35: the close pass fills a close-time price order at the close iff the close is at or through its
            # level ([PY] resolve_stop_limit_entry); the sequential selector and Orders mode take other paths
            label = "ThisClose" if entry_time == "this_close" else "NextClose"
            import photon_rust_core
            if not getattr(photon_rust_core, "supports_close_price_entries", False):
                raise RustUnsupported(f"{strategy.name}: {label} price entries need a newer Rust core build")
            if selector != "realtest" or orders_mode:
                raise RustUnsupported(f"{strategy.name}: {label} price entries under the sequential selector or in "
                                      "Orders mode are not supported yet")
        tif = getattr(strategy, "entry_order_tif", None)
        if tif not in (None, "bar", "day"):
            raise RustUnsupported(f"{strategy.name}: entry_order_tif {tif!r} is not supported yet")
        qty_price = str(getattr(strategy, "qty_price", None) or "order_price")
        if qty_price not in {"order_price", "fill_price"}:
            raise RustUnsupported(f"{strategy.name}: qty_price {qty_price} is not supported yet")
        from photontest.engine.rust.lower import canonical_clock, strategy_clock

        clock = canonical_clock(strategy_clock(strategy))
        base = canonical_clock(options.get("timeframe") or "1d")
        # 543 row 10 ([PY] driver_entry_semantics.resolve_market_entry): with price_on_market='close' a market entry
        # of a strategy without an EntryTime (and without the RealTest timing defaults, which give it NextOpen) fills
        # at its fill bar's close, as a close fill; its decision and sizing rows stay NextOpen's
        market_close = (not _is_target(strategy) and getattr(strategy, "entry_time", None) is None
                        and str(resolved.get("price_on_market") or "open").lower() == "close"
                        and not _use_realtest_entry_time_defaults(dict(options)))
        if market_close:
            if (clock not in ("", base) or getattr(strategy, "session", None) or options.get("sessions")
                    or orders_mode or source_timeframe is not None):
                raise RustUnsupported(f"{strategy.name}: price_on_market='close' on a strategy clock, a Session or "
                                      "in Orders mode is not supported yet")
            if has_price_order and selector != "realtest":
                not_live("price_on_market='close' with a price order and the default selector")  # live sends no such order at the close
            if selector != "realtest" and any(getattr(other, "entry_time", None) in ("this_close", "next_close")
                                              for other in strategies):
                # [PY] _fill_order_candidates puts this (NextOpen-class) entry before every ThisClose/NextClose
                # strategy's; the core fills both in its close class by creation priority (Codex P5-b24 port)
                raise RustUnsupported(f"{strategy.name}: price_on_market='close' beside a ThisClose or NextClose "
                                      "strategy under the sequential selector is not supported yet")
            if int(resolved.get("entry_order_days", 1)) == 0 or resolved.get("enable_leverage"):
                # the re-entry pass's day orders and leverage reservations have no parity case with a close market
                raise RustUnsupported(f"{strategy.name}: price_on_market='close' with entry_order_days=0 or leverage "
                                      "is not supported yet")
            # a route formula's bar and slot and EntryTradeValue's FillPrice follow the NextOpen row on the core
            for name in ("open_slip", "close_slip", "limit_slip", "stop_slip", "entry_trade_value"):
                if name in table:
                    raise RustUnsupported(f"{strategy.name}: price_on_market='close' with {name} is not supported yet")
        if close_limit and (exit_time != "next_open" or clock not in ("", base) or source_timeframe is not None
                            or program.flags[table["exit_limit"]] & {"position", "portfolio"}
                            or stop_at in (1, 2)):
            close_limit = False  # the general close-qualified path below
        else:
            limit_at = 0 if close_limit else limit_at
        # A Weekly/Monthly clock on intraday bars runs [PY]'s own plan (D17/Q6, sessions.prepare), as a
        # named Session's clock does: a coarse clock on intraday bars, as a Daily one.
        native_clock = si < len(clock_ids) and clock_ids[si] is not None
        daily = base in INTRADAY and (clock == "1d" or (native_clock and clock in ("1w", "1mo")))
        # Row 37: a Weekly/Monthly clock of a Daily test runs [PY]'s legacy plan as a native clock (sessions.prepare)
        legacy_clock = native_clock and base == "1d" and clock in ("1w", "1mo")
        weekly = clock == "1w" and base == "1d" and not legacy_clock
        if legacy_clock and (getattr(strategy, "allow_missing_bar", False) or "commission_lifetime_sum" in table):
            # Lifetime sums sample decision rows and AllowMissingBar carries across periods (Codex P4 review)
            raise RustUnsupported(f"{strategy.name}: weekly clocks (and monthly ones) of a Daily test do not support "
                                  "AllowMissingBar or lifetime commission sums yet")
        runtime_labels = [_RUNTIME_SCORE_LABELS[name] for (row, name) in sorted(runtime_scores) if row == si]
        if runtime_labels and (daily or weekly or native_clock or clock not in ("", base)
                               or getattr(strategy, "session", None) or entry_time == "next_close"):
            # 543 P1-b6: on the test clock only; a clocked decision row (row 12's risk) and a scheduled NextClose
            # (statistics read after the decision, X3) are not compared
            raise RustUnsupported(f"{strategy.name}: runtime {runtime_labels[0]} on a strategy clock, a Session or "
                                  "with NextClose entries is not supported yet")
        if stop_at or limit_at:
            # C17 (batch B): a clock context on the test clock (decision_timeframe equal to the bars) runs, pyramid
            # adds included (row 34: both cores average FillPrice at the add and read the held position's).
            # Row 34 (P3-b2): on [PY]'s own scheduled plan (Daily over intraday bars, a native clock, a Session's
            # clock) a NextOpen level reads the formula bar of the NextOpen rule (driver.py
            # _next_open_exit_formula_bar: the decision row whose next execution row is this one), qualifies on that
            # row's close and fills at this open (RealTest guide 14947, 15122). ThisClose/NextClose levels on a
            # coarser clock read other bars than the core's (hand cases differ, not traced), as do Weekly over
            # daily bars and a source clock: refused.
            on_clock = bool(getattr(strategy, "session", None)) or clock not in ("", base)
            next_open_plan = ({stop_at, limit_at} - {0} == {3} and (daily or native_clock)
                              and (source_timeframe is None or canonical_clock(source_timeframe) == base))
            if _is_target(strategy) or orders_mode or (on_clock and not next_open_plan):
                raise RustUnsupported(f"{strategy.name}: a close- or open-qualified ExitStop/ExitLimit "
                                      "(exit_stop_time / exit_limit_time) on a strategy clock or a Session (other "
                                      "than NextOpen on a Daily, native or Session clock), in target mode or "
                                      "Orders mode is not supported yet")
        if native_clock or clock not in ("", base):
            reads = {op for name in max_new for op in _node_ops(program, table[name])}
            if "portfolio:cash" in reads:
                # E0 review round 2, finding 2: the core reads the book at the member's decision close (entry_book_row),
                # but Cash at the previous base-bar close, which is newer for a carried entry
                raise RustUnsupported(f"{strategy.name}: a MaxNewPos formula reading Cash on a coarser or named clock is not "
                                      "supported yet")
            if any(op.startswith("portfolio:rt") for op in reads):  # on both cores as of the last closed bar of the test
                # an order sheet, and so live, does not restore the statistics (S.DDPct)
                not_live("a MaxNewPos formula reading the equity statistics in a strategy with its own BarSize")
        # [PY] compiler.py carry_missing (8c): a written AllowMissingBar carries an entry of the test's intraday bar size
        # (also on a named Session of that size); on other clocks only True takes the AllowMissingBar route.
        test_clock = base in INTRADAY and canonical_clock(strategy_clock(strategy) or base) == base
        allow_missing_bar = (getattr(strategy, "allow_missing_bar", None) is not None if test_clock
                             else bool(getattr(strategy, "allow_missing_bar", False)))
        if tif == "day" and allow_missing_bar and (daily or weekly or getattr(strategy, "session", None)):
            # C9 (batch B): a Day entry with AllowMissingBar runs on the test clock and on intraday strategy clocks (hand
            # cases EQUAL, the P5-E case too); on a Daily, Weekly or Session clock it has no case to compare
            raise RustUnsupported(f"{strategy.name}: Day entry orders with AllowMissingBar on a Daily, Weekly or session "
                                  "clock are not supported yet")
        # R2 (review 2026-12-03): a native clock coarser than the bars (4h on 1h) fills a NextClose entry at its next
        # period's decision row ([PY] build_next_close_source_rows); the core's plan has only the period's first row
        # 542: a formula evaluated at a scheduled NextClose fill reads the live statistics of rows after its decision
        # close; refused per formula by the routes that call it, as [PY] (driver.py FILL_TIME_STATISTICS guard)
        # (by clock: a coarse clock or a named session may route from an earlier decision; an adjacent one then
        # falls back to [PY], which checks the actual rows)
        if daily or weekly or (native_clock and clock not in ("", base)) or getattr(strategy, "session", None):
            late = {"rule": exit_time == "next_close",
                    "stop": "exit_stop" in table and (getattr(strategy, "exit_stop_time", None) or "intraday") == "next_close",
                    "limit": "exit_limit" in table and (getattr(strategy, "exit_limit_time", None) or "intraday") == "next_close"}
            late_entry = entry_time == "next_close"
            for name, root in table.items():
                if name.startswith("roll_cost"):
                    continue
                hit = (late["stop"] if name.startswith("exit_stop")
                       else late["limit"] if name.startswith("exit_limit")
                       else late["rule"] or (late["stop"] and "exit_stop_qty" not in table)
                       or (late["limit"] and "exit_limit_qty" not in table) if name.startswith("exit_qty")
                       else any(late.values()) if name.startswith("exit_trade_value")
                       else late["rule"] if name.startswith("exit_")
                       else late_entry or any(late.values()) if name in _FILL_COST_FORMULAS or name.startswith("route_slip")
                       else late_entry)
                if hit and _node_ops(program, root) & _FILL_TIME_STATISTIC_OPS:
                    raise RustUnsupported(f"{strategy.name}: a strategy statistic read in {name} at a scheduled "
                                          "NextClose fill is not supported (it would read results after the decision)")
        if entry_time == "next_close" and not _is_target(strategy) and (
                selector != "realtest" or daily or weekly or (native_clock and clock not in ("", base))):
            raise RustUnsupported(f"{strategy.name}: NextClose entries require the RealTest selector on the test clock")
        if weekly and any(
                getattr(strategy, field, None) not in (None, "this_close", "next_open")
                and not (field == "exit_time" and not _is_target(strategy) and strategy.exit_time == "next_close")
                for field in ("entry_time", "exit_time")):
            # [PY] expression_preparation.py raises for a Weekly strategy's other timings (a non-target exit may be
            # NextClose): the run falls back so it reaches that error
            raise RustUnsupported(f"{strategy.name}: a Weekly strategy takes ThisClose or NextOpen timing")
        # A Weekly or Monthly clock on daily bars without [PY]'s plan: it trades at a close and a symbol misses a day (sessions._legacy_daily_clocks)
        hole = (f"{strategy.name}: a Weekly or Monthly strategy that trades at the close runs on the fast engine only when no symbol misses "
                "a day; EndOfWeek or EndOfMonth in a daily strategy has no such limit")
        if weekly and (groups or any(_portfolio_reads(program, root) for root in table.values())):
            raise RustUnsupported(f"{strategy.name}: weekly clocks with portfolio reads or allocation groups are not supported yet"
                                  if _is_target(strategy) else hole)
        # Lifetime sums sample decision rows and AllowMissingBar carries across periods: weekly forms of both are
        # not implemented (Codex P4 review).
        if weekly and not _is_target(strategy) and (has_price_order or exit_time != "next_open" or any(k in table for k in (
                "exit_stop", "exit_limit", "exit_qty", "exit_stop_qty", "exit_limit_qty", "commission_lifetime_sum"))
                or getattr(strategy, "allow_missing_bar", False)):
            raise RustUnsupported(hole)
        if clock not in ("", base) and not daily and not weekly and not getattr(strategy, "session", None) and not native_clock:
            raise RustUnsupported(hole if (clock, base) == ("1mo", "1d") and not _is_target(strategy)
                                  else f"{strategy.name}: strategy clock {clock} on a {base} test is not supported yet")
        if daily_setup and (base not in INTRADAY or weekly or getattr(strategy, "session", None)):
            # The gate is the previous UTC day's value ([PY] expression_preparation.py:2150-2177), exact without a
            # named Session (a whole-day one is dropped in normalization).
            raise RustUnsupported(f"{strategy.name}: DailySetup is supported for intraday strategies without a "
                                  "named Session")
        quantity_fill_bar = fill_bar and "quantity_expr" in table
        if quantity_fill_bar:
            if reads_unopened_bar(_authored_field(strategy, "quantity_expr"), checked_options):
                # The Python compiler refuses it (Wave D5) with its own message.
                raise RustUnsupported(f"{strategy.name}: fill_bar quantity reading the fill bar's H/L/C/V")
            if (program.flags[table["quantity_expr"]] & {"position", "portfolio"} or has_price_order or pyramiding
                    or clock not in ("", base) or getattr(strategy, "session", None)):
                raise RustUnsupported(f"{strategy.name}: entry_quantity_expr_timing='fill_bar' is supported for static "
                                      "quantity formulas of market entries on the test clock")
        _check_qty_final_forms(strategy, table, program, selector=selector, resolved=resolved,
                               entry_time=entry_time, close_entries=entry_time in {"this_close", "next_close"},
                               on_clock=daily or weekly or native_clock or clock not in ("", base)
                               or bool(getattr(strategy, "session", None)), allow_missing_bar=allow_missing_bar)
        side = str(getattr(strategy, "side", "long")).lower()
        fields = {k: v for k, v in table.items() if k in ("entry_setup", "setup_score", "entry_limit", "entry_stop", "exit_rule",
                                                           "commission", *_TARGET_FORMULAS, "exit_stop", "exit_limit",
                                                           "slippage", "price_round", "entry_skip", "setup_skip",
                                                           "max_setups", "commission_lifetime_sum", "entry_score", "category",
                                                           "exit_qty", "exit_stop_qty", "exit_limit_qty", "limit_extra", "qty_round",
                                                           "futures_margin", "roll_cost", "reduce", "entry_trade_value", "exit_trade_value",
                                                           "open_slip", "close_slip", "limit_slip", "stop_slip", "daily_setup",
                                                           *max_new, "qty_final", *_GROUP_CAP_FIELD_NAMES,
                                                           "group_max_entries")}
        if (si, "strategy_score") in runtime_scores:
            fields["strategy_score"] = table["strategy_score"]  # engine.rs turn_order: evaluated once per bar
        if resolved.get("fee_model") != "commission":
            fields.pop("commission", None)
            fields.pop("commission_lifetime_sum", None)
        if "slippage" in fields:
            # The slippage context carries the fill price, IsExit, Side and BarsHeld (engine.rs exec_price_sized;
            # [PY] kernel _slippage_value: 0 on an entry, bars_held_asof(t) on an exit; C30, W4.5: on the test clock
            # only, where the core's counter is that count)
            reads = {node.op for node in _descendants(program, fields["slippage"]) if node.op.startswith("position:")}
            bars = {"position:bars_held", "position:barsheld"}
            on_clock = bool(daily or weekly or native_clock or clock not in ("", base) or getattr(strategy, "session", None))
            if reads - {"position:fill_price", "position:fillprice", "position:is_exit", "position:isexit",
                        "position:side"} - (set() if on_clock else bars):
                raise RustUnsupported(f"{strategy.name}: slippage reading {sorted(reads)} is not supported yet")
            if reads & bars:
                slippage_bars_held.add(si)
            if "portfolio:equity" in _portfolio_reads(program, fields["slippage"]) and getattr(strategy, "is_tracker", False):
                # [PY] _slippage_value reads the account's equity base; the core's Equity is the tracker's own allocation
                raise RustUnsupported(f"{strategy.name}: a tracker's Slippage formula reading Equity is not supported yet")
            if "portfolio:equity" in _portfolio_reads(program, fields["slippage"]):
                if resolved.get("use_combined_equity") is False or getattr(strategy, "allocation_basis", None):
                    # [PY] _slippage_value reads the account's equity base; the core's Equity is the sizing equity
                    # (under capital sizing both are the effective capital: runs since batch B, hand cases EQUAL)
                    raise RustUnsupported(f"{strategy.name}: a Slippage formula reading Equity with strategy equity is "
                                          "not supported yet")
        intrabar_level = ("exit_stop" in table and stop_at == 0) or (
            "exit_limit" in table and limit_at == 0 and not close_limit)
        if intrabar_level and (("slippage" in fields and _portfolio_reads(program, fields["slippage"]) - {
                "portfolio:equity"}) or ("commission" in fields
                                         and "portfolio:equity" in _portfolio_reads(program, fields["commission"]))):
            intrabar_cost_reads.append(strategy.name)
        for name in ("open_slip", "close_slip", "limit_slip", "stop_slip"):
            # Route formulas read FillPrice, Side and IsExit; no market data, so the formula row does not matter.
            if name in fields and any(not node.op.startswith("position:") and node.op != "const" and not node.args
                                      for node in _descendants(program, fields[name])):
                raise RustUnsupported(f"{strategy.name}: {name} reading market data is not supported yet")
            if name in fields and {node.op for node in _descendants(program, fields[name])
                                   if node.op.startswith("position:")} - {
                    "position:fill_price", "position:fillprice", "position:side", "position:is_exit", "position:isexit"}:
                raise RustUnsupported(f"{strategy.name}: {name} reads a position value other than FillPrice, Side, IsExit")
        if "category" in fields and program.flags[fields["category"]] & {"position", "portfolio"}:
            raise RustUnsupported(f"{strategy.name}: runtime Category is not supported yet")
        if getattr(strategy, "slippage", None) in (None, "", 0, 0.0):
            fields.pop("slippage", None)
        if not daily_setup:
            fields.pop("daily_setup", None)
        if getattr(strategy, "price_round", None) in (None, "", 0, 0.0, "0", "0.0"):
            fields.pop("price_round", None)
        try:
            float(getattr(strategy, "qty_round", None))
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            fields.pop("qty_round", None)  # Numeric steps use the scalar wire, including explicit zero.
        if selector == "sequential" and has_price_order and "price_round" in fields \
                and not _is_number(getattr(strategy, "price_round", None)) \
                and (clock not in ("", base) or getattr(strategy, "session", None)):
            # [PY] a working order on a strategy clock or a session rounds its level with the fill bar's step under the
            # sequential selector; an unscheduled order resting entry_order_days is rounded again each bar on both
            # (driver.py _resolve_stop_limit, engine.rs resting_check)
            raise RustUnsupported(f"{strategy.name}: a PriceRound formula on a working order on a strategy clock or "
                                  "a session with the sequential selector is not supported yet")
        if selector == "realtest" and has_price_order and "price_round" in fields \
                and not _is_number(getattr(strategy, "price_round", None)) \
                and int(resolved.get("entry_order_days", 1)) > 1 and raw_entry_time != "next_open" \
                and (clock not in ("", base) or getattr(strategy, "session", None)):
            # the re-rounding of a resting level (engine.rs resting_check) has no parity case on a strategy clock or a
            # session under the RealTest selector; it stays with the Python engine until one exists
            raise RustUnsupported(f"{strategy.name}: a PriceRound formula on a working order that rests past its bar "
                                  "on a strategy clock or a session with the RealTest selector is not supported yet")
        if "qty_round" in fields and selector == "sequential" and (
                allow_missing_bar or clock not in ("", base) or getattr(strategy, "session", None)):
            # [PY] the step is the order's own row (compiler: the carried or scheduled source row); the core reads the
            # row before the fill. An unscheduled resting order floors to its creation row's grid on both (row 17 h).
            raise RustUnsupported(f"{strategy.name}: a QtyRound formula with AllowMissingBar or a strategy clock under "
                                  "the sequential selector is not supported yet")
        if "qty_round" in fields and pyramiding and (on_strategy_clock or getattr(strategy, "session", None)
                                                     or allow_missing_bar or selector != "realtest"):
            # [PY] an add rounds with the QtyRound row of its entry signal (the shifted matrix's row t); on the test
            # clock under the RealTest selector that is the candidate's decision row, as the core reads it; other
            # clocks and the sequential selector are not compared yet
            raise RustUnsupported(f"{strategy.name}: pyramiding with a static QtyRound formula on a strategy clock, "
                                  "with AllowMissingBar or the sequential selector is not supported yet")
        if "qty_round" in fields and (weekly or (daily and clock != "1d")) and has_price_order:
            # C24 (batch B): a Daily clock on intraday bars runs ([PY] the step of the decision row, hand cases EQUAL);
            # a weekly or monthly clock's resting price orders have no case to compare
            raise RustUnsupported(f"{strategy.name}: static QtyRound with weekly/monthly resting price orders is not supported yet")
        max_positions = getattr(strategy, "max_positions", None)
        max_per_turn = getattr(strategy, "max_per_turn", None)
        if max_per_turn is None:
            max_per_turn = options.get("rt_max_per_turn")  # compiler.py C.4: the option is the strategies' default
        qty_round_explicit = getattr(strategy, "qty_round", None) is not None
        out.append({
            "name": strategy.name,
            "tracker": bool(getattr(strategy, "is_tracker", False)),
            "side": 1.0 if side.startswith("l") else -1.0,
            "fields": fields,
            "qty_type": _qty_type(strategy),
            "quantity": float(getattr(strategy, "quantity", 0.0) or 0.0),
            # An explicit QtyRound=0 suppresses the global step (driver.py:5461-5482).
            "qty_round_step": _quantity_round_step(strategy, float(resolved.get("qty_round_step", 0.0))),
            "qty_round_mode": "floor" if qty_round_explicit else round_mode,
            "qty_round_explicit": qty_round_explicit,
            "price_round_explicit": getattr(strategy, "price_round", None) not in (None, ""),
            "fee_fast": fee_fast_run and not (any(fee_declared) if getattr(strategy, "is_tracker", False)
                                              else fee_declared_real),
            # D1: RealTest's default tick (0.01 at or above 1, 0.0001 below) without the strategy's own PriceRound
            "default_tick": bool(resolved.get("rt_default_tick")) and getattr(strategy, "price_round", None) in (None, ""),
            "ignore_dividends": bool(getattr(strategy, "ignore_dividends", False)),
            "reduce_floor": reduce_floor,
            "reduce_round_after": reduce_round_after,
            "commission_fixed": commission_fixed,
            "fee_rates": fee_rates,
            "native_compounded": bool(getattr(strategy, "realtest_compounded", None)),
            # driver.py rt_drawdown_compounded and the statistics start (sleeve plus alloc_own_offset)
            "native_dd_compounded": bool(getattr(strategy, "realtest_drawdown_compounded", None)
                                         if getattr(strategy, "realtest_drawdown_compounded", None) is not None
                                         else getattr(strategy, "realtest_compounded", False)),
            "native_start": float(initial_capital) if own_offset else float(capital),
            "native_offset": float(initial_capital) - float(capital) if own_offset else 0.0,
            "order_price_explicit": getattr(strategy, "qty_price", None) == "order_price",
            "qty_price_fill": getattr(strategy, "qty_price", None) == "fill_price",
            "alloc_basis": sizing[si][0], "alloc_scale": sizing[si][1], "combined_sizing": sizing[si][2],
            "max_positions": int(max_positions) if max_positions is not None else 2**62,
            "max_same_category": getattr(strategy, "max_same_cat", None),
            "max_per_turn": int(max_per_turn) if max_per_turn is not None else 1_000_000,
            "exit_time": exit_time,
            "exit_limit_this_close": close_limit,
            "exit_stop_at": stop_at, "exit_limit_at": limit_at,
            # Row 23: {TIF: Day} on a resting (intraday) ExitStop / ExitLimit; spec_from_inputs adds the session map
            "exit_stop_day": stop_at == 0 and "exit_stop" in table and getattr(strategy, "exit_stop_tif", None) == "day",
            "exit_limit_day": (limit_at == 0 and not close_limit and "exit_limit" in table
                               and getattr(strategy, "exit_limit_tif", None) == "day"),
            "close_timed_levels": _close_timed_levels(strategy, options),
            "price_round_prior": si in price_round_prior,
            "entry_time": entry_time,
            "price_at_open": raw_entry_time == "next_open" and has_price_order,
            "same_bar_open": same_bar_open,
            "market_close": market_close,
            # [PY] driver.py _scheduled_order_price_anchor (D11): a next-open market entry is sized and capped at the
            # previous row's close (NextOpen's order bar), also with no EntryTime when the entry context is shifted.
            # The RealTest selector's own anchor covers it under RealTest timing defaults.
            "setup_close_anchor": ((not has_price_order or (market_close and selector != "realtest"))
                                   and entry_time == "next_open" and not same_bar_open and not daily and not weekly
                                   and (selector != "realtest" or (raw_entry_time is None
                                                                   and not _use_realtest_entry_time_defaults(dict(options))))),
            "initial_capital": float(capital),
            "statistics_initial_capital": float(initial_capital if default_statistics_basis else capital),
            "allow_missing_bar": allow_missing_bar,
            "test_clock": test_clock,
            "missing_bar_carry": getattr(strategy, "allow_missing_bar", None) is not False,
            "daily": daily,
            # [PY] driver.py intraday_daily_clock: `daily` without the Weekly/Monthly native clocks it also marks
            "intraday_daily_clock": base in INTRADAY and clock == "1d",
            "volume_mode": (2 if getattr(strategy, "allow_no_volume", None) is False else
                            1 if getattr(strategy, "allow_no_volume", None) is None
                            and resolved.get("rt_skip_zero_volume_fills") else 0),
            "weekly": weekly,
            # [PY] driver.py coarse_strategy_clock: the strategy's clock against the data's bars, not the test's
            "coarse_clock": source_timeframe is not None and (clock or base) != canonical_clock(source_timeframe),
            "day_order": tif == "day",
            # D5: a static quantity formula is read on the fill bar (its execution row), not the setup bar.
            "quantity_fill_bar": quantity_fill_bar,
            "entry_skip_each_bar": bool(getattr(strategy, "entry_skip_each_bar", False)),
            "max_pyramid": int(getattr(strategy, "max_pyramid", 0) or 0) if pyramiding else 0,
            # 8b B: [PY] compiler CompiledStrategy.attached_levels_read_account (the same test on the same fields): an
            # exit attached to a limit/stop entry filled after the open phase reads the opening account with only its
            # own fill (driver _set_attached_levels)
            "attached_levels_read_account": (
                (getattr(strategy, "entry_limit", None) is not None or getattr(strategy, "entry_stop", None) is not None)
                and any(reads_account_state(getattr(strategy, name, None)) for name in (
                    "exit_stop", "exit_limit", "exit_qty", "exit_stop_qty", "exit_limit_qty"))),
        })
    from photontest.engine.source_clock import has_expression_clock_bindings

    expression_clocks = has_expression_clock_bindings(strategies, options)
    # [PY] run.py: any strategy clock plan (a native clock from sessions.prepare too, such as 4h over 1h bars, P8-G)
    # puts every strategy on the scheduled clock path, except E.4's trackers.
    native = [si < len(clock_ids) and clock_ids[si] is not None for si in range(len(out))]
    clock_managed = any(row["daily"] for row in out) or any(native) or (
        str(options.get("timeframe") or "1d").lower() in INTRADAY
        and expression_clocks
    )
    if clock_managed and resolved.get("rt_fillprice_pre_fee") is False:
        raise RustUnsupported("rt_fillprice_pre_fee=False with managed clocks is not supported yet")
    real_strategies = [st for st in strategies if not getattr(st, "is_tracker", False)]
    real_clocks = (any((row["daily"] or own) and not row["tracker"] for row, own in zip(out, native))
                   or has_expression_clock_bindings(real_strategies, options))
    for si, row in enumerate(out):
        # Trackers alone do not move real strategies onto a different execution path (run.py:2194-2216).
        row["scheduled"] = clock_managed and (row["tracker"] or not real_strategies or real_clocks)
        if legacy_clocks and not native[si]:
            # Row 37: [PY]'s legacy Weekly/Monthly plans of a Daily test (sessions.prepare _legacy_daily_clocks) leave
            # the run unscheduled (no clock context): a strategy off those clocks keeps the plain Daily path
            row["scheduled"] = False
        row["setup_close_anchor"] &= not row["scheduled"]
        if row["scheduled"] and row["market_close"]:
            # [PY] routes the fill by the strategy clock's plan there
            raise RustUnsupported(f"{strategies[si].name}: price_on_market='close' in a book with a strategy clock is "
                                  "not supported yet")
        if row["scheduled"] and si in slippage_bars_held:
            # C30: beside a strategy clock the base-clock strategy's bars-held counter is the scheduled one, which a
            # fill between its decision rows does not start ([PY] reads bars_held_asof)
            raise RustUnsupported(f"{strategies[si].name}: a Slippage formula reading BarsHeld in a book with a "
                                  "strategy clock is not supported yet")
    if selector == "sequential" and intrabar_cost_reads and any(
            row["entry_time"] in ("this_close", "next_close") and not row["tracker"] for row in out):
        # W4.5 review A #2: the sequential main pass spends the bar's close entries' cash before the intrabar exits,
        # whose cost formula then reads that account ([PY] the same; KNOWN_BUGS Review-A-2)
        raise RustUnsupported(f"{intrabar_cost_reads[0]}: an intraday exit's Slippage reading the account or Commission "
                              "reading Equity beside close entries under the sequential selector is not supported yet")
    for row, strategy in zip(out, strategies):
        if selector == "sequential" and getattr(strategy, "qty_type", None) == "money" and (
                row["scheduled"] or strategy_clock(strategy) or getattr(strategy, "session", None)):
            # [PY] the compiler rejects money quantities on a scheduled clock: Python raises its own error
            raise RustUnsupported(f"{strategy.name}: money quantities on a strategy clock are not supported")
        if row["qty_type"] == "fraction" and not _is_target(strategy) and (
                row["scheduled"] or strategy_clock(strategy) or getattr(strategy, "session", None)):
            # [PY] the compiler accepts only shares/percent entries on a scheduled clock: Python raises its own error
            raise RustUnsupported(f"{strategy.name}: QtyType fraction on a strategy clock is not supported")
        # [PY] compiler.py carry_missing: an entry without a written time that fills on its own signal's bar carries nothing
        if row["allow_missing_bar"] and options.get("use_prev_bar_for_entries") is False \
                and not (getattr(strategy, "entry_time", None) or options.get("entry_time")) \
                and not row["scheduled"] and not _use_realtest_entry_time_defaults(dict(options)):
            row["allow_missing_bar"] = False
        if row["allow_missing_bar"] and row["qty_price_fill"]:
            # review finding 4 (C16): the final carry state (a sibling on a strategy clock schedules this one and
            # turns the carry on after _check_qty_final_forms): the core would size the fill from a missing close
            raise RustUnsupported(f"{strategy.name}: QtyPrice: FillPrice with AllowMissingBar is not supported yet")
    for row, flag in zip(out, _close_release_flags(strategies, resolved, selector, groups,
                                                   # [PY] a Weekly or Monthly strategy on daily bars has no execution_source_rows
                                                   [row["scheduled"] and canonical_clock(strategy_clock(st) or "") not in ("1w", "1mo")
                                                    for row, st in zip(out, strategies)])):
        row["close_release"] = flag
    for strategy, row, own in zip(strategies, out, native):
        # Row 37(e): a test-clock strategy running [PY]'s test plan (an hour missing from the grid) has a native clock
        # id too, but its NextClose entries have no parity case there: they keep the refusal below
        if own and not getattr(strategy, "session", None) and canonical_clock(strategy_clock(strategy)) in (
                "", canonical_clock(options.get("timeframe") or "1d")):
            own = False
        if row["scheduled"] and row["entry_time"] in ("this_close", "next_close") and (
                "entry_limit" in row["fields"] or "entry_stop" in row["fields"]):
            # [PY] compiler.py: a scheduled clock takes close-time market entries only (it raises for price ones); the
            # run falls back so it reaches that error
            raise RustUnsupported(f"{row['name']}: close-time price entries on a scheduled clock are refused by the "
                                  "Python engine")
        # a native clock's own NextClose entry runs on its plan (named Sessions before P8-G)
        if row["entry_time"] == "next_close" and ((row["scheduled"] and not own) or expression_clocks):
            raise RustUnsupported("NextClose entries with managed/source clocks require frozen decision context and are not supported yet")
    from photontest.engine import results as engine_results  # the report's row cap (read when the run starts)

    static_scores = _strategy_scores(strategies, {row for (row, name) in runtime_scores if name == "strategy_score"})
    if any(name == "strategy_score" for (_, name) in runtime_scores) and any(_is_target(st) for st in strategies):
        # target.rs ranks its strategies by their static scores
        raise RustUnsupported("a runtime StrategyScore beside target-mode strategies is not supported yet")
    runtime_strategy_score = any(name == "strategy_score" for (_, name) in runtime_scores)
    if runtime_strategy_score and not np.isfinite(static_scores).all():
        # the JSON spec carries no NaN; [PY] ranks a NaN static score last
        raise RustUnsupported("a runtime StrategyScore beside a non-finite static StrategyScore is not supported yet")
    return json.dumps({
        "initial_capital": float(initial_capital),
        "shared_cash": bool(resolved.get("shared_cash", True)),
        "allow_opposite_same_sym": bool(resolved.get("allow_opposite_same_sym")),
        "allow_multi_strategy_same_symbol": bool(resolved.get("allow_multi_strategy_same_symbol")),
        "entry_require_flat_prev_close": bool(resolved.get("entry_require_flat_prev_close")),
        "block_same_bar_reentry": resolved.get("block_same_bar_reentry") is not False,
        "fills_by_creation": resolved.get("working_order_priority") == "creation",
        "allow_exit_rule_on_entry_bar": resolved.get("allow_exit_rule_on_entry_bar") is not False,
        "levels_read_book": levels_read_book,
        "ambiguity_mode": str(resolved.get("ambiguity_mode") or "default").lower(),
        "same_bar_entry_exit": resolved.get("same_bar_entry_exit") is not False,
        "round_commission_cents": _truthy(options.get("realtest_cost_semantics")),
        "commission_fees": resolved.get("fee_model") == "commission",
        "commission_fixed": float(resolved.get("commission_fixed", 0.0) or 0.0),
        "fill_price_round_step": float(resolved.get("fill_price_round_step", 0.0) or 0.0),
        "order_price_steps": [float(resolved.get("price_round_step_ge1", 0.0) or 0.0),
                              float(resolved.get("price_round_step_lt1", 0.0) or 0.0)],
        "account_ledger_audit": bool(resolved.get("account_ledger_audit", False)),
        "include_refused_entries": bool(resolved.get("include_refused_entries", False)),
        "refused_entries_max_rows": int(engine_results.REFUSED_ENTRIES_MAX_ROWS),
        "max_volume_participation": _participation(resolved.get("max_volume_participation")),
        "exit_volume_participation": _participation(resolved.get("exit_volume_participation")),
        "volume_spill": (_participation(resolved.get("max_volume_participation")) > 0.0
                         and str(resolved.get("volume_overflow") or "truncate").strip().lower() == "spill"),
        "spill_cancel": resolved.get("volume_overflow_remainder_policy") == "cancel",
        "generic_slippage_bps": float(resolved.get("slippage_bps") or 0.0),
        "liquidate_on_end": bool(resolved.get("liquidate_on_end")),
        "track_excursions": bool(resolved.get("track_excursions", False)),
        "allow_negative_free_cash": bool(resolved.get("allow_negative_free_cash")),
        "turns": resolved.get("rt_selection_mode") == "turns",
        "clock_managed": clock_managed,
        "realtest": selector == "realtest",
        "stats_groups": [{key: value for key, value in group.items() if not key.startswith("_")} for group in groups],
        "max_symbol_exposure": resolved.get("max_symbol_exposure"),
        # Settings ShrinkToFit (PhotonTest extension): the minimum kept fraction, None = off (refuse whole).
        "shrink_to_fit": resolved.get("shrink_to_fit"),
        "qty_min": float(resolved.get("qty_min", 0.0)),
        "qty_lot_size": lot,
        # Resolve fill-type precedence once; a zero route bps uses global slippage.
        "slippage_bps": [float(resolved.get(f"{route}_slip_bps", 0.0) or resolved.get("slippage_bps", 0.0))
                         for route in ("open", "close", "limit", "stop")],
        "fixed_slippage_bps": fixed_slippage_bps,
        "sqrt_impact_coef": sqrt_impact_coef,
        "impact_model": impact_model, "impact_coef": impact_coef, "fee_bps": fee_bps,
        "event_costs": _event_costs(resolved),
        "exposure_caps": [float(resolved[key]) if resolved.get(key) is not None
                          and np.isfinite(float(resolved[key])) else None
                          for key in ("max_long_net_exposure", "max_short_net_exposure", "max_gross_exposure")],
        "account_caps": _account_caps(resolved),
        # [PY] exposure_mode='absolute' (the default): the exposure and net caps are dollars (engine.rs cap_equity)
        "exposure_absolute": str(resolved.get("exposure_mode", "absolute") or "absolute").strip().lower() != "weight",
        "max_new_entries": _new_entry_cap(resolved),
        # [PY] the account MinFreeCash: the pyramid add's cash check, the sequential selector's entry fill check
        # (row 17 b) and target fills (portfolio_spec refuses the forms that enforce it elsewhere)
        "min_free_cash": float(resolved.get("min_free_cash") or 0.0),
        "capital_factor": float(resolved.get("capital_factor", 1.0)),
        "fixed_sizing_capital": (None if resolved.get("fixed_sizing_capital") is None
                                 else float(resolved["fixed_sizing_capital"])),
        "max_leverage": (float(resolved.get("max_leverage", 1.0) or 1.0)
                         if resolved.get("enable_leverage") and resolved.get("shared_cash", True)
                         and float(resolved.get("max_leverage", 1.0) or 1.0) > 1.0
                         else None),
        # Unscheduled working price orders live entry_order_days bars (driver.py:18376-18390).
        "entry_order_days": int(resolved.get("entry_order_days", 1)),
        "strategy_order": _strategy_order(static_scores),
        # 543 P1-b6: the static scores a runtime StrategyScore is ranked against each bar (engine.rs turn_order)
        "strategy_scores": static_scores if runtime_strategy_score else [],
        "runtime_scores": bool(runtime_scores),
        "rt_compounded_metadata": any(getattr(st, "realtest_compounded", None) is not None for st in strategies),
        "strategies": out,
    })


def columnar(frame: Any, input_fields: tuple[str, ...] = (), wide: tuple[str, ...] = ()) -> dict[str, Any]:
    """A (date, symbol) MultiIndex frame with O/H/L/C/V -> long arrays, one contiguous slice per symbol.

    Like [PY]'s dense date x symbol matrices, each symbol covers every grid row from its first to its last bar; a
    row it has no bar on holds NaN, so offsets and windows count grid rows exactly as [PY] does. Values are the
    float32 ones a frame becomes in [PY]'s cache, except the columns in ``wide``: a prebuilt float64 cache's
    matrices that float32 does not keep exactly (economics.frame_input), which [PY] reads in float64.
    """
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.MultiIndex):
        raise RustUnsupported("only a (date, symbol) DataFrame input is supported yet")
    from photontest.realtest_normalize import FLOAT64_METADATA_COLUMNS
    from photontest.shared_cache import encode_categorical_column
    encoded = {}
    for key in (*"OHLCV", *input_fields):
        if key not in frame.columns:
            raise RustUnsupported(f"column {key} missing")
        if key in input_fields and key != "futures_roll_event_id" and not pd.api.types.is_numeric_dtype(frame[key].dtype):
            if key in (frame.attrs.get("categorical_columns") or {}):
                # a prebuilt cache's codes number its own label list (economics.frame_input restores the labels)
                raise RustUnsupported(f"categorical input column {key!r} of a prebuilt cache is not supported yet")
            # [PY] SharedDataCache.from_df stores a bool or text column as 0/1 or the codes of its sorted labels
            values, _ = encode_categorical_column(frame[key])
            if values is None:
                raise RustUnsupported(f"categorical input column {key!r} without values is not supported yet")
            encoded[key] = values
    reserved = sorted(str(c) for c in frame.columns if str(c).lower() in {"barnum", "bar_num"})
    if reserved:
        # [PY] run.py's error (L2): the engine's bar counter would replace the column. The cache loads it always
        # (input_columns: the engine spells both names).
        raise ValueError(f"data column {reserved[0]!r} collides with the engine's bar counter; rename it")
    if any(str(c).lower() == "is_in_universe" and not (frame[c].astype("float64") > 0).all()
           for c in frame.columns) and "is_in_universe" not in input_fields:
        # [PY] gates entries, latency fills and spills on it (driver.py); the core's universe is a finite close, except
        # for target decisions, which read it as an input (in_universe and universe are plain data columns in [PY])
        raise RustUnsupported("a universe membership column is not supported yet")
    # Work on the MultiIndex codes (small integers), not on 14M timestamps and symbol labels.
    index = frame.index
    date_codes = index.codes[0]
    # pandas 3 builds microsecond (or other) units; the grid is nanoseconds whatever the source unit (a date outside
    # the nanosecond range raises here, never a silent 1970 date).
    level_ns = pd.DatetimeIndex(index.levels[0]).as_unit("ns").asi8
    used = np.sort(pd.unique(date_codes))
    order = np.argsort(level_ns[used], kind="stable")
    grid = level_ns[used][order]
    row_of_code = np.empty(len(level_ns), dtype=np.int64)
    row_of_code[used[order]] = np.arange(len(used), dtype=np.int64)
    row = row_of_code[date_codes]
    # SharedDataCache preserves first-seen symbol order (including late listings).
    sym_code, first_codes = pd.factorize(np.asarray(index.codes[1]), sort=False)
    names = [str(x) for x in index.levels[1][first_codes]]
    first = np.full(len(names), len(grid), dtype=np.int64)
    last = np.full(len(names), -1, dtype=np.int64)
    np.minimum.at(first, sym_code, row)
    np.maximum.at(last, sym_code, row)
    lengths = last - first + 1
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    position = offsets[sym_code] + (row - first[sym_code])
    total = int(offsets[-1])
    rows = np.concatenate([np.arange(a, b + 1, dtype=np.int64) for a, b in zip(first, last)])
    timestamps = grid[rows]
    timestamps //= 1_000_000
    out = {"symbols": list(names), "grid": grid, "offsets": offsets, "rows": rows,
           "t": timestamps}
    try:
        import photon_rust_core
        allow_f32 = bool(getattr(photon_rust_core, "supports_float32_inputs", False))
    except ImportError:
        allow_f32 = False
    for key in (*"OHLCV", *input_fields):
        # Classification IDs keep f64 precision in the Python cache (shared_cache.py:324-332).
        dtype = (np.float64 if key.lower() in FLOAT64_METADATA_COLUMNS or key == "futures_roll_cost" or key in wide
                 else np.float32)
        store_dtype = dtype if allow_f32 else np.float64
        values = np.full(total, np.nan, dtype=store_dtype)
        try:
            if key == "futures_roll_event_id":
                values[position] = (frame[key].notna() & frame[key].ne("")).to_numpy(dtype=np.float64)
            else:
                values[position] = encoded.get(key, frame[key]).to_numpy(dtype=dtype)
        except (TypeError, ValueError):
            raise RustUnsupported(f"input column {key!r}: nonnumeric values are not supported yet") from None
        out[key] = values
    return out


def prepare_static_inputs(program: Any, dates: pd.DatetimeIndex, symbols: list[str], valid: np.ndarray, *,
                          base_timeframe: str = "1d", data_definitions: Mapping[str, Any] | None = None,
                          reuse: Any = None, starts_ms: Any = None, daily_periods: Any = None) -> dict[int, np.ndarray]:
    """Bind DVF nodes to native-clock columns using the Python engine's reader.

    ``dates``, ``symbols`` and ``valid`` describe the input panel's dense axes.
    Daily producers on an hourly panel use UTC day labels and retain symbol gaps. ``starts_ms``: each grid row's bar
    start, when known; the Daily producer's days are then the core's (`bar_days`), else the label dates.
    The returned node columns are one (symbol, producer row) float64 matrix per node. ``reuse(item, build)``, when
    given, may return an earlier identical alignment (the caller keys it on the source content). ``daily_periods``:
    the native Daily clock (`sessions.daily_periods`); its Data items align on [PY]'s session dates per period.
    """
    nodes = [(i, node) for i, node in enumerate(program.nodes) if node.op == "dvf"]
    if not nodes:
        return {}
    dates = pd.DatetimeIndex(dates)
    valid = np.asarray(valid, dtype=bool)
    definitions = list((data_definitions or {}).items())
    if not definitions:
        definitions = [(node.attr[2], {"expression": node.attr[1], "value_file": node.attr[0]})
                       for _, node in nodes]
    loaded = {}
    result = {}
    for ident, node in nodes:
        path, expression, field = node.attr
        if reuse is not None and not str(node.clock).startswith("named:"):
            # Everything the alignment reads: the file (path, size, mtime), its mixed-alignment flag, the field, the
            # tags and clocks. Dates, symbols and validity come from the source the caller keyed the reuse on.
            status = os.stat(path)
            modes = sorted({(str(name).casefold(), str(definition.get("expression"))) for name, definition in definitions
                            if isinstance(definition, Mapping) and definition.get("value_file")})
            # the bar starts (normalized from the bar label) place the hourly ends and the Daily days
            starts = None if starts_ms is None else hash(np.ascontiguousarray(starts_ms, dtype=np.int64).tobytes())
            item = ("dvf", str(Path(path).resolve()), status.st_mtime_ns, status.st_size, tuple(modes),
                    str(field).casefold(), expression, node.clock or base_timeframe, base_timeframe, starts)
            result[ident] = reuse(item, lambda node=node: _aligned_dvf(node, dates, symbols, valid, base_timeframe,
                                                                         definitions, loaded, starts_ms))
            continue
        result[ident] = _aligned_dvf(node, dates, symbols, valid, base_timeframe, definitions, loaded, starts_ms,
                                     daily_periods)
    return result


def _aligned_dvf(node: Any, dates: pd.DatetimeIndex, symbols: list[str], valid: np.ndarray, base_timeframe: str,
                 definitions: list, loaded: dict, starts_ms: Any = None, daily_periods: Any = None) -> np.ndarray:
    from photontest.data_value_files import align_data_value_file, parse_data_value_tags, read_data_value_file

    path, expression, field = node.attr
    if path not in loaded:
        raw = read_data_value_file(path)
        fields = {str(name).casefold() for name in raw.columns}
        modes = {parse_data_value_tags(str(definition["expression"]))["align"]
                 for name, definition in definitions
                 if str(name).casefold() in fields and isinstance(definition, Mapping)
                 and definition.get("value_file")}
        raw.attrs["mixed_alignment"] = len(modes) > 1
        loaded[path] = raw
    producer_dates, producer_valid = dates, valid
    clock = node.clock or base_timeframe
    native_daily = daily_periods is not None and clock == f"named:{daily_periods[0]}"
    if native_daily:
        # [PY]'s own Daily plan: one value per period on its session date, valid where the period is complete and
        # the symbol has a bar in it (expression_preparation value_dates from SessionId, period_end_validity)
        _, producer_dates, owner, complete = daily_periods
        producer_valid = np.zeros((len(producer_dates), valid.shape[1]), dtype=bool)
        inside = owner >= 0
        np.logical_or.at(producer_valid, owner[inside], valid[inside])
        producer_valid &= complete[:, None]
        clock = "1d"
    elif clock == "1h":
        # Declared Data items use completed producer bars: the CSV's timed keys are the bars' ends, the bar start
        # (from the bar label, `starts_ms`) plus one hour; without the starts the rows are start-labelled.
        if starts_ms is None:
            producer_dates = dates + pd.Timedelta(hours=1)
        else:
            label_ms = dates.as_unit("ns").asi8 // 1_000_000
            producer_dates = dates + pd.to_timedelta(BAR_MS["1h"] - (label_ms - np.asarray(starts_ms)), unit="ms")
    elif clock == "1d" and base_timeframe in INTRADAY:
        days = (dates.normalize() if starts_ms is None
                else pd.DatetimeIndex(pd.to_datetime(bar_days(starts_ms, BAR_MS[base_timeframe]), unit="ms")))
        producer_dates = days.unique()
        row = producer_dates.get_indexer(days)
        # The grid is increasing, so each day's rows are one run starting where its index first appears.
        starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        producer_valid = np.logical_or.reduceat(valid, starts, axis=0) if len(row) else valid[:0]
    values = align_data_value_file(loaded[path], field, producer_dates, symbols, producer_valid,
                                   intraday=clock == "1h", **parse_data_value_tags(expression))
    values = np.ascontiguousarray(values.T, dtype=np.float64)
    values.flags.writeable = False
    return values


def _symbol_endings(data: Mapping[str, Any], options: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    """Source ending facts and warnings, matching driver.py (symbol_data_endings)."""
    dates = data.get("dates", pd.DatetimeIndex(data["grid"]))
    last_grid = len(dates) - 1
    endings, warnings = [], []
    metadata = options.get("instrument_metadata_by_symbol") or {}
    stale_life = data.get("stale_life") or {}
    rows_arr = data["rows"]
    o_arr, h_arr, l_arr, c_arr = data["O"], data["H"], data["L"], data["C"]
    for j, (symbol, a, b) in enumerate(zip(data["symbols"], data["offsets"][:-1], data["offsets"][1:])):
        # Fast path: most symbols have a finite price on the final grid row.
        if b > a and int(rows_arr[b - 1]) >= last_grid and (
            not np.isnan(c_arr[b - 1]) or not np.isnan(o_arr[b - 1])
            or not np.isnan(h_arr[b - 1]) or not np.isnan(l_arr[b - 1])
        ):
            continue
        lifetime = np.logical_or.reduce([~np.isnan(arr[a:b]) for arr in (o_arr, h_arr, l_arr, c_arr)])
        observed = np.flatnonzero(lifetime)
        if not len(observed) and j not in stale_life:
            continue
        # [PY] driver.py source_last_rows: a declared feed miss extends the symbol's life (_orders_stale)
        row = max(int(rows_arr[a + observed[-1]]) if len(observed) else -1, stale_life.get(j, -1))
        if row >= last_grid:
            continue
        facts = metadata.get(symbol, {})
        delist = facts.get("delist_date", facts.get("DelistDate"))
        # a delisting dated on the last bar, or later within the test when it carries a settlement price
        known = delist not in (None, "") and (pd.Timestamp(delist).date() == dates[row].date() or (
            _delist_price(facts) is not None and dates[row].date() < pd.Timestamp(delist).date() <= dates[-1].date()))
        endings.append({"symbol": symbol, "last_bar": row, "last_date": str(dates[row]),
            "known_delisting": bool(known), "delist_date": str(delist) if delist not in (None, "") else None,
            "delisting_source": facts.get("delisting_source")})
        if not known:
            warnings.append({"stage": "data", "handler": "symbol_data_end", "symbol": symbol, "bar": row,
                "exception_type": "DataCoverageWarning", "fallback_action": "hold_at_last_close",
                "message": (f"{symbol}: data ended early, not a known delisting (last date: {dates[row]}); "
                            f"open positions stay valued at that close (closed there after {10 if options.get('currency') else 5} sessions without a bar: "
                            "data_ended), and no "
                            "exit or stop can fill after it")})
    return endings, warnings


def _delist_price(facts: Mapping[str, Any]) -> float | None:
    """The cash per share a delisting pays (instrument metadata ``delist_price``), or None when not given."""
    price = facts.get("delist_price")
    if price in (None, ""):
        return None
    value = float(price)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"instrument metadata delist_price must be a finite number >= 0, got {price!r}")
    return value


def _delistings(endings: Sequence[Mapping[str, Any]], data: Mapping[str, Any], options: Mapping[str, Any],
                column: Mapping[str, int]) -> list[tuple[int, int, float]]:
    """Known delistings with a settlement price: (row, symbol, price), by row. Open positions close at that price on
    the first row on or after the delisting date (from the symbol's last bar on), with no bar needed that day."""
    metadata = options.get("instrument_metadata_by_symbol") or {}
    dates = data["dates"]
    out = []
    for ending in endings:
        price = _delist_price(metadata.get(ending["symbol"], {}))
        if not ending["known_delisting"] or price is None:
            continue
        day = pd.Timestamp(ending["delist_date"]).date()
        row = next(r for r in range(ending["last_bar"], len(dates)) if dates[r].date() >= day)
        out.append((row, column[ending["symbol"]], price))
    return sorted(out)


def _data_gaps(data: Mapping[str, Any]) -> list[tuple[int, int, int]]:
    """G4 ([PY] driver.py data_gap_table): (first row, symbol, last row) of each run of wholly missing grid rows
    between two bars of a (fine) symbol, by first row then symbol."""
    coarse = data.get("coarse")
    skip = set() if coarse is None else {int(j) for j in coarse.symbol_indices}
    gaps = []
    for j, (a, b) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
        if j in skip or not np.isnan(data["C"][a:b]).any():  # a close on every one of its contiguous rows: no gap
            continue
        observed = np.logical_or.reduce([~np.isnan(data[field][a:b]) for field in "OHLC"])
        rows = np.asarray(data["rows"][a:b], dtype=np.int64)[observed]
        for k in np.flatnonzero(np.diff(rows) > 1):
            gaps.append((int(rows[k]) + 1, j, int(rows[k + 1]) - 1))
    return sorted(gaps)


def _intraday_sessions(options: Mapping[str, Any], dates: pd.DatetimeIndex, frame: Any) -> np.ndarray | None:
    """Each row's calendar SessionId on an intraday test ([PY] run.py portfolio.session_ids), else None."""
    from photontest.timeframe import make_timeframe_config

    bps = options.get("bars_per_session")
    intraday = make_timeframe_config(timeframe=str(options.get("timeframe", "1d") or "1d"),
                                     market=str(options.get("market", "equity") or "equity"),
                                     bars_per_session=None if bps is None else int(bps)).is_intraday
    if not intraday or not len(dates):
        return None
    from photontest.bar_context import engine_session_ids

    label = options.get("bar_label") or (getattr(frame, "attrs", None) or {}).get("bar_label")
    return np.asarray(engine_session_ids(dates, options.get("session_boundary_time"), calendar=options.get("calendar")
                                         or None, timeframe=options.get("timeframe"), bar_label=label),
                      dtype=np.int64)


def _session_vwap_input(source: Any, strategies: Sequence[Any], library: Mapping[str, Any],
                        options: Mapping[str, Any], *, has_other_clock: bool) -> dict[str, Any] | None:
    """SessionVWAP as a prepared input column: [PY] run.py's matrix (bar_context.build_session_vwap_matrix), from
    the same cache and session ids."""
    from photontest.bar_context import build_session_vwap_matrix, engine_session_ids
    from photontest.engine.options import validate_photon_options
    from photontest.engine.run import STRATEGY_EXPRESSION_FIELDS, coerce_to_cache

    texts = [getattr(st, field, None) for st in strategies for field in STRATEGY_EXPRESSION_FIELDS]
    texts += [text for st in strategies for _, text in target_event_formulas(st)]
    if not any("sessionvwap" in str(text or "").lower() for text in (*texts, *library.values())):
        return None
    supplied = (*getattr(source, "columns", ()), *(getattr(source, "extra_matrices", None) or {}))
    if "sessionvwap" in {str(name).lower() for name in supplied}:
        return None  # [PY] run.py: a data column of that name stays (L2); the strategy reads the column
    if has_other_clock:
        # [PY] prepares it on the base clock only (expression_preparation refuses it on a strategy clock)
        raise RustUnsupported("SessionVWAP with a session or strategy clock")
    cache = coerce_to_cache(source, dict(options), strategies=strategies)
    opts = validate_photon_options(dict(options))
    dates = pd.DatetimeIndex(cache.all_dates)
    label = opts.get("bar_label") or (getattr(source, "attrs", None) or {}).get("bar_label")
    session_id = engine_session_ids(dates, opts.get("session_boundary_time"), calendar=opts.get("calendar") or None,
                                    timeframe=opts.get("timeframe"), bar_label=label)
    vwap = build_session_vwap_matrix(cache.H, cache.L, cache.C, cache.V, session_id, dtype=np.asarray(cache.O).dtype)
    return {"outputs": {"SessionVWAP": vwap}, "dates": dates, "symbols": list(cache.symbols)}


def _check_session_risk(strategies: Sequence[Any], options: Mapping[str, Any]) -> None:
    """[PY] driver.py: engine.session_risk refuses the same forms with the same messages."""
    from photontest.engine.session_risk import check_session_risk
    from photontest.order_timing import normalize_exit_rule_time
    from photontest.timeframe import make_timeframe_config

    if not (options.get("flatten_bars_before_close") or options.get("daily_loss_limit")):
        return
    bps = options.get("bars_per_session")
    intraday = make_timeframe_config(timeframe=str(options.get("timeframe", "1d") or "1d"),
                                     market=str(options.get("market", "equity") or "equity"),
                                     bars_per_session=None if bps is None else int(bps)).is_intraday
    default = normalize_exit_rule_time(options.get("exit_time"), default="next_open") or "next_open"
    check_session_risk(options, intraday=intraday, target=any(_is_target(st) for st in strategies),
                       session_close=any(normalize_exit_rule_time(getattr(st, "exit_time", None), default=default)
                                         == "session_close" and not getattr(st, "is_tracker", False)
                                         for st in strategies))


def _session_risk_spec(spec_obj: dict[str, Any], options: Mapping[str, Any], dates: Any, frame: Any,
                       photon_rust_core: Any) -> None:
    """engine.session_risk on the core: each row's flatten state (0 open, 1 from the cutoff, 2 in the window) and the
    daily_loss_limit sessions, from the same helpers as [PY] driver.py."""
    from photontest.engine.session_risk import flatten_rows, loss_limit_sessions

    if not (options.get("flatten_bars_before_close") or options.get("daily_loss_limit")):
        return
    if not getattr(photon_rust_core, "supports_session_risk", False):
        raise RustUnsupported("flatten_bars_before_close / daily_loss_limit require a rebuilt Rust core")
    clock = {**options, "bar_label": options.get("bar_label") or (getattr(frame, "attrs", None) or {}).get("bar_label")}
    rows, sessions = flatten_rows(dates, clock), loss_limit_sessions(dates, clock)
    spec_obj["flatten_rows"] = [] if rows is None else rows.tolist()
    spec_obj["loss_sessions"] = [] if sessions is None else sessions.tolist()
    spec_obj["daily_loss_limit"] = float(options.get("daily_loss_limit") or 0.0)


def _day_order_sessions(spec_obj: Mapping[str, Any], options: Mapping[str, Any], dates: pd.DatetimeIndex,
                        frame: Any) -> list[int]:
    """F2 ([PY] driver.py entry_day_rest, run.py session_ids): each row's calendar SessionId on an intraday test
    with an unscheduled Day entry order, else none (the rule is off)."""
    if not any(row["day_order"] and not row["scheduled"] for row in spec_obj["strategies"]):
        return []
    sessions = _intraday_sessions(options, dates, frame)
    return [] if sessions is None else sessions.tolist()


def _event_realism_nodes(strategies: Sequence[Any], options: Mapping[str, Any], frame: Any, program: Any,
                         photon_rust_core: Any, computed: Sequence[str]) -> list[int | None]:
    """event_realism's inputs ([PY] driver_event_realism; none: off): the nodes of HaltState, LuldState, CanShort and
    SsrActive (the fill blocks), SpreadBps and BorrowFee (the costs). A missing cost value refuses the run by name, as do
    target-mode strategies (target.rs fills bypass the blocks) and an input that is a computed matrix (``computed``: [PY]
    reads that one, not the frame's column)."""
    from photontest.engine.options import validate_photon_options
    from photontest.engine.rust.lower import Node

    resolved = validate_photon_options(dict(options))
    if not resolved.get("event_realism"):
        return []
    if any(getattr(st, "qty_price", None) == "fill_price" for st in strategies):
        # [PY] driver.py raises it
        raise ValueError("event_realism, slippage_model='sqrt_impact' and impact_model do not support "
                         "QtyPrice: FillPrice (qty_price='fill_price')")
    if any(_is_target(st) for st in strategies):
        raise RustUnsupported("event_realism with target-mode strategies is not supported yet")
    if not getattr(photon_rust_core, "supports_session_risk", False):  # the wheel that brought the blocks
        raise RustUnsupported("event_realism requires a rebuilt Rust core")
    shorts = any(not str(getattr(st, "side", "long")).lower().startswith("l") for st in strategies)
    names = ("SpreadBps", "HaltState", "LuldState", *(("CanShort", "BorrowFee", "SsrActive") if shorts else ()))
    produced = sorted({str(name).lower() for name in computed} & {name.lower() for name in names})
    if produced:
        raise RustUnsupported(f"event_realism with a computed {', '.join(n for n in names if n.lower() in produced)} "
                              "matrix is not supported yet")
    columns = getattr(frame, "columns", ())
    missing = [f"{name} missing" for name in names if name not in columns]
    if missing:
        raise ValueError("event_realism requires aligned realism matrices: " + ", ".join(missing))
    factor, participation = _event_costs(resolved)
    if participation > 0.0 or factor > 0.0 and bool((frame["SpreadBps"] > 0.0).any()) or (
            shorts and bool((frame["BorrowFee"] > 0.0).any())):
        not_live("the costs of event_realism")  # a test's costs: live pays the broker's
    priced = frame[["O", "H", "L", "C"]].notna().any(axis=1)  # a cache's frame also has the cells without a bar
    for name in ("SpreadBps", *(("BorrowFee",) if shorts else ())):
        if not np.isfinite(frame.loc[priced, name].to_numpy(dtype=np.float64)).all():
            # [PY] event_realism_matrix_value needs the value at each fill
            raise RustUnsupported(f"event_realism with a missing {name} value is not supported yet")
    return [program.add(Node("input", (), name), set()) if name in names else None
            for name in ("HaltState", "LuldState", "CanShort", "SsrActive", "SpreadBps", "BorrowFee")]


def _event_costs(resolved: Mapping[str, Any]) -> list[float]:
    """event_realism's cost factors ([PY] event_realism_extra_cost_bps): the share of SpreadBps, the participation bps."""
    if not resolved.get("event_realism"):
        return [0.0, 0.0]
    return [float(resolved.get("event_realism_spread_slippage_factor", 0.5)),
            float(resolved.get("event_realism_participation_bps", 25.0))]


def _session_close_prints(frame: Any, data: Mapping[str, Any], kind: str | None) -> list[tuple[int, int, float]]:
    """(row, symbol, price) of each official close print (load_flexdata close_auction=True), in the float type [PY]'s
    cache keeps it (``kind``: a prebuilt cache's own, see _cache_kinds; a frame's is float32): a timely session_close
    exit fills there (driver.py session_close_print)."""
    if "close_auction" not in getattr(frame, "columns", ()):
        return []
    values = frame["close_auction"].to_numpy(dtype=np.float64 if kind == "f64" else np.float32).astype(np.float64)
    keep = np.flatnonzero(np.isfinite(values) & (values > 0.0))
    if not len(keep):
        return []
    dates = pd.DatetimeIndex(frame.index.get_level_values(0)[keep]).as_unit("ns").asi8
    rows = np.searchsorted(np.asarray(data["grid"]), dates)
    column = {name: j for j, name in enumerate(data["symbols"])}
    symbols = frame.index.get_level_values(1)[keep]
    return [(int(row), column[str(symbol)], float(value)) for row, symbol, value in zip(rows, symbols, values[keep])]


def _stale_closes(data: Mapping[str, Any], options: Mapping[str, Any], frame: Any) -> list[tuple[int, int]]:
    """1d ([PY] driver.py stale_close_rows, driver_runtime.stale_close_table): (row, symbol), by row, where a held
    position whose symbol has had no bar for 5 sessions closes at its carried close (data_ended). A Daily-only
    (coarse) symbol is not counted."""
    from photontest.engine.driver_runtime import stale_close_from_columnar

    d = len(data["grid"])
    coarse = data.get("coarse")
    skip = set() if coarse is None else {int(j) for j in coarse.symbol_indices}
    sessions = _intraday_sessions(options, pd.DatetimeIndex(data["dates"]), frame)
    return stale_close_from_columnar(
        d, data["offsets"], data["rows"], data["O"], data["H"], data["L"], data["C"],
        sessions, skip_symbols=skip, extra_observed=data.get("stale") or None,
        # markets of several countries on one table: a week of holidays in one of them ends nothing
        **({"ended_after": 10} if options.get("currency") else {}),
    )


def _orders_stale(raw: Any, options: Mapping[str, Any], strategies: Sequence[Any], data: dict[str, Any],
                  program: Any) -> None:
    """[PY] step_inputs.py stale_symbols in an Orders run: ``data["stale"]`` maps a row to its declared feed misses,
    ``data["stale_life"]`` a symbol to the last row its life runs through ([PY] driver.py source_last_rows: the
    miss's row, or the synthetic row for a miss on the newest real row). Forms Rust does not mirror are refused."""
    from types import SimpleNamespace

    import photon_rust_core

    from photontest.engine.step_inputs import resolve_step_inputs

    if not getattr(photon_rust_core, "supports_orders_stale_symbols", False):
        raise RustUnsupported("stale_symbols in Orders mode requires a newer Rust core build")
    if data.get("coarse") is not None:
        raise RustUnsupported("stale_symbols with Daily-only symbols")
    # A supplied Daily session producer (sessions.py plan "supplied") exists only with Daily-only symbols, refused
    # above; a Parent producer (plan "producer") is a named clock, checked below.
    if ((program.request_clocks or any(node.clock for node in program.nodes))
            and not getattr(photon_rust_core, "supports_orders_stale_clocks", False)):
        raise RustUnsupported("stale_symbols with a formula on another clock than the test clock "
                              "requires a newer Rust core build")
    portfolio = SimpleNamespace(strategies=strategies, bar_dates=list(data["dates"]), symbols=data["symbols"],
                                start_idx=0, sides=[0] * len(strategies))
    try:
        parsed = resolve_step_inputs({**options, "stale_symbols": raw}, portfolio)
    except ValueError as exc:
        raise RustUnsupported(str(exc)) from None
    last = len(data["grid"]) - 1
    life: dict[int, int] = {}
    for row, columns in parsed.stale.items():
        for j in columns:
            a, b = int(data["offsets"][j]), int(data["offsets"][j + 1])
            rows = np.asarray(data["rows"][a:b], dtype=np.int64)
            bars = rows[np.logical_or.reduce([~np.isnan(data[field][a:b]) for field in "OHLC"])]
            if row in set(bars.tolist()):
                raise ValueError(f"stale_symbols: {data['symbols'][j]!r} has a bar at row {row}")  # as [PY]
            if not len(bars) or row < bars[0]:
                raise RustUnsupported(f"stale_symbols: {data['symbols'][j]!r} is stale before its first bar")
            life[j] = max(life.get(j, -1), last if row >= last - 1 else row)
    data["stale"], data["stale_life"] = parsed.stale, life
    for ending in _symbol_endings(data, options)[0]:
        j = data["symbols"].index(ending["symbol"])
        if j in life and ending["known_delisting"]:
            raise RustUnsupported(f"stale_symbols: {ending['symbol']!r} has a delisting record for a stale row")


def _mark_stale_closes(data: dict[str, Any]) -> None:
    """[PY] run.py _mark_stale_closes: a declared feed miss is a real bar with an unknown close (own_bars.STALE_CLOSE)
    for the own-bar lookbacks and physical-bar functions; every other reader sees a missing close."""
    from photontest.own_bars import STALE_CLOSE

    close = np.array(data["C"], dtype=np.float64, copy=True)
    for row, columns in data["stale"].items():
        for j in columns:
            a, b = int(data["offsets"][j]), int(data["offsets"][j + 1])
            k = a + row - int(data["rows"][a])
            if not (a <= k < b and int(data["rows"][k]) == row):
                raise RustUnsupported(f"stale_symbols: no grid row for {data['symbols'][j]!r} at row {row}")
            close[k] = STALE_CLOSE
    data["C"] = close


def _extend_to_grid_end(data: dict[str, Any], columns: list[int], fields: tuple[str, ...]) -> bool:
    """Give each listed symbol's slice NaN rows up to the grid's last row, as [PY]'s dense matrices have, so formulas
    on the rows after a held ending read missing data there like Python (Q5). `fields` are the per-row columns."""
    offsets, rows, end = data["offsets"], data["rows"], len(data["grid"]) - 1
    extra = {j: end - int(rows[offsets[j + 1] - 1]) for j in columns if offsets[j + 1] > offsets[j]}
    extra = {j: k for j, k in extra.items() if k > 0}
    if not extra:
        return False
    lengths = np.diff(offsets) + np.asarray([extra.get(j, 0) for j in range(len(offsets) - 1)], dtype=np.int64)
    new_offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    slices = [(slice(a, b), slice(start, start + b - a), slice(start + b - a, stop))
              for a, b, start, stop in zip(offsets[:-1], offsets[1:], new_offsets[:-1], new_offsets[1:])]
    new_rows = np.empty(int(new_offsets[-1]), dtype=np.int64)
    for old, head, _ in slices:
        new_rows[head] = rows[old]
    for j, k in extra.items():
        new_rows[new_offsets[j + 1] - k:new_offsets[j + 1]] = np.arange(end - k + 1, end + 1)
    for key in fields:
        values = data[key]
        out = np.empty(len(new_rows), dtype=values.dtype)
        for old, head, tail in slices:
            out[head] = values[old]
            out[tail] = np.nan
        data[key] = out
    data["rows"], data["offsets"] = new_rows, new_offsets
    return True


def _flat_zero_volume_tail_warnings(data: Mapping[str, Any]) -> list[dict]:
    """Coverage warnings for symbols whose data ends in a flat zero-volume run (driver.py, same rule)."""
    from photontest.data_validation import flat_zero_volume_tail, flat_zero_volume_tail_warning

    dates = data.get("dates", pd.DatetimeIndex(data["grid"]))
    coarse = data.get("coarse")
    skip = set() if coarse is None else {int(j) for j in coarse.symbol_indices}
    warnings = []
    o_arr, h_arr, l_arr, c_arr, v_arr = data["O"], data["H"], data["L"], data["C"], data["V"]
    for j, (symbol, a, b) in enumerate(zip(data["symbols"], data["offsets"][:-1], data["offsets"][1:])):
        if j in skip or b <= a:
            continue
        # Fast path: when the slice's last bar is observed (not extended with trailing NaNs), check volume directly.
        if (not np.isnan(c_arr[b - 1]) or not np.isnan(o_arr[b - 1])
                or not np.isnan(h_arr[b - 1]) or not np.isnan(l_arr[b - 1])):
            if v_arr[b - 1] != 0:
                continue
        else:
            observed = np.flatnonzero(np.logical_or.reduce([~np.isnan(arr[a:b]) for arr in (o_arr, h_arr, l_arr, c_arr)]))
            b = a + int(observed[-1]) + 1 if len(observed) else a  # a held ending's slice runs on to the grid's end
            if b <= a or v_arr[b - 1] != 0:  # each slice ends on its last bar
                continue
        tail = flat_zero_volume_tail(*(data[field][a:b] for field in "OHLCV"))
        if tail is not None:
            first, last = (int(data["rows"][a + i]) for i in tail[:2])
            warnings.append(flat_zero_volume_tail_warning(symbol, dates[first], dates[last], tail[2], first))
    return warnings


def _authored_roll(strategy: Any) -> bool:
    return getattr(strategy, "roll_cost", None) not in (None, "") and bool(str(strategy.roll_cost).strip())


def _roll_attribution(strategies: Sequence[Any], options: Mapping[str, Any],
                      matrices: Mapping[str, Any] | None) -> bool:
    """[PY] driver.py attribute_roll: per-trade roll fields when asked for (or a RollCost is authored) and any roll
    cost exists."""
    authored = any(_authored_roll(st) for st in strategies)
    costs = None
    for name in ("futures_roll_cost", "FuturesRollCost"):
        if (matrices or {}).get(name) is not None:
            costs = np.asarray(matrices[name], dtype=np.float64)
            break
    present = authored or (costs is not None and bool(np.any(np.isfinite(costs) & (costs != 0.0))))
    return (bool(options.get("attribute_roll_per_trade")) or authored) and present


SLIM_TRADE_COLUMNS = ("symbol", "side", "entry_date", "exit_date", "entry_price", "raw_entry_price", "exit_price", "shares",
                      "entry_commission", "exit_commission", "entry_kind", "exit_kind")


def _python_trade(trade: dict[str, Any], strategies: list[Any], data: Mapping[str, Any],
                  options: Mapping[str, Any], clock_managed: list[bool] | None, bar_ms: int,
                  starts: Sequence[Any], roll_attribution: bool = False) -> tuple[int, dict[str, Any]]:
    """One Rust trade as the Python driver records it (state.trades): its strategy and ``trade``, changed in place."""
    si = trade.pop("strategy")
    boundary = trade.pop("exit_boundary", None)
    target = trade.pop("target_shares", None)
    if target is not None:  # [PY] driver.py a reduced entry's pieces (Orders mode only)
        trade.update(reduced=True, target_shares=float(target), actual_shares=float(trade["shares"]))
    roll = trade.pop("roll_piece", None)  # the piece's roll cost (a cost is positive), when the core attributes it
    if roll_attribution and roll is not None:
        # [PY] driver.py P4-B3: the signed roll cash flow; an authored RollCost already holds it in pnl
        authored = _authored_roll(strategies[si])
        trade["roll_cost"] = 0.0 - float(roll)
        trade["pnl_incl_roll"] = float(trade["pnl"] if authored else trade["pnl"] - float(roll))
    funding_accrual = trade.pop("funding_accrual", 0.0)
    if options.get("attribute_funding_per_trade") and options.get("accrue_funding") and "funding_rate" in data:
        # [PY] driver.py: the piece's share of the funding its position accrued (C38 lifted, R29)
        trade["funding_accrual"] = float(funding_accrual)
        trade["pnl_incl_funding"] = float(trade["pnl"] + funding_accrual)
    if getattr(strategies[si], "is_tracker", False):
        trade["tracker"] = True
    managed, coarse = bool(clock_managed and clock_managed[si]), data.get("coarse")
    if not managed and coarse is None:
        return si, trade  # the rest labels execution times
    exit_timing = normalize_exit_rule_time(getattr(strategies[si], "exit_time", None),
                                           default=normalize_exit_rule_time(options.get("exit_time")) or "next_open")
    if boundary == "session_close":
        exit_timing, boundary = "session_close", "close"  # flatten_exit session_close: the closing exit
    elif data.get("flatten_close") and "tracker" not in trade and trade.get("exit_kind") == "market" \
            and boundary == "open":
        exit_timing = "next_open"  # flatten_exit session_close: a market exit at an open (its route, a rule)
    elif data.get("flatten_rows") and data["flatten_rows"][trade["exit_date"]] == 2 and "tracker" not in trade:
        exit_timing = "next_open"  # engine.session_risk: a market exit on a window row fills at its open
    if exit_timing == "session_close" and boundary == "open":
        exit_timing = "next_open"  # [PY] a session_close exit routed to an open (owner 608) fills at that bar's open
    # [PY] driver.py _close_position timestamp_phase_="open": a market exit of a NextOpen rule, a maintenance
    # liquidation and a NextOpen ExitStop/ExitLimit level (_eval_open_target_exits; the core fills such a level only
    # at the open, and Orders mode, whose broker-fed stop/limit exits stamp the bar's end, refuses one) fill at the
    # execution bar's open
    kind = trade.get("exit_kind")
    exit_open = ((kind == "market" and exit_timing not in {"this_close", "next_close", "session_close"})
                 or kind == "maintenance_liquidation"
                 or (kind in {"stop", "limit"} and getattr(strategies[si], f"exit_{kind}_time", None) == "next_open"
                     and bool(getattr(strategies[si], f"exit_{kind}", None))))
    if managed:
        # [PY] D:9977: clock-managed trades carry execution-bar timestamps (an open-phase exit: the bar's start)
        delta = pd.Timedelta(milliseconds=bar_ms)
        label_offset = delta if str(options.get("bar_label")).lower() in {"end", "close"} else pd.Timedelta(0)
        start = (data["execution_starts"][trade["entry_date"]] if "execution_starts" in data
                 else starts[trade["entry_date"]] - label_offset)
        timing = str(getattr(strategies[si], "entry_time", None) or "").lower()
        end = (data["execution_ends"][trade["entry_date"]] if "execution_ends" in data else start + delta)
        trade["entry_timestamp"] = (end
                                    if timing in {"this_close", "next_close"} else start)
        exit_start = (data["execution_starts"][trade["exit_date"]] if "execution_starts" in data
                      else starts[trade["exit_date"]] - label_offset)
        exit_end = (data["execution_ends"][trade["exit_date"]] if "execution_ends" in data else exit_start + delta)
        trade["exit_timestamp"] = exit_start if exit_open else exit_end
    if coarse is not None and trade["symbol_idx"] in coarse.symbol_indices:
        j = int(np.flatnonzero(coarse.symbol_indices == trade["symbol_idx"])[0])
        entry, exit = trade["entry_date"], trade["exit_date"]
        entry_close = str(getattr(strategies[si], "entry_time", None)).lower() in {"this_close", "next_close"}
        if coarse.open_eligible[entry, j] and not (entry_close and coarse.close_eligible[entry, j]):
            trade["entry_timing_basis"] = "known_daily_open"
        elif coarse.close_eligible[entry, j]:
            trade["entry_timing_basis"] = "known_daily_close"
        if (trade.get("exit_kind") in {"stop", "limit"} and coarse.range_eligible[exit, j]
                and not (coarse.open_eligible[exit, j] and trade["raw_exit_price"] == coarse.open_prices[exit, j])):
            trade["exit_timing_basis"] = "modeled_daily_range_first_fine_event"
        elif coarse.open_eligible[exit, j] and (exit_open or not coarse.close_eligible[exit, j]):
            trade["exit_timing_basis"] = "known_daily_open"
        elif coarse.close_eligible[exit, j]:
            trade["exit_timing_basis"] = "known_daily_close"
    return si, trade


def _result_strategies(strategies: list[Any]) -> tuple[dict[str, Any], ...]:
    return tuple({
        "name": str(st.name), "trade_name": str(st.name), "allocation": float(getattr(st, "allocation", 0.0) or 0.0),
        "is_tracker": bool(getattr(st, "is_tracker", False)), "realtest_compounded": getattr(st, "realtest_compounded", None),
        "realtest_drawdown_compounded": getattr(st, "realtest_drawdown_compounded", None),
        "allocation_basis": getattr(st, "allocation_basis", None),
        "allocation_scale": getattr(st, "allocation_scale", 1.0),
    } for st in strategies)


def assemble(raw: Mapping[str, Any], strategies: list[Any], data: Mapping[str, Any], initial_capital: float,
             options: Mapping[str, Any], clock_managed: list[bool] | None = None,
             bar_ms: int = 0, clock_warnings: list[dict[str, Any]] = (), *,
             selector_snapshots: Mapping[str, Any] | None = None,
             source_warnings: list[dict[str, Any]] = (),
             symbol_endings: tuple[list[dict], list[dict]] | None = None,
             include_portfolio_records: bool = True) -> list[dict[str, Any]]:
    from photontest.engine.driver_runtime import compute_strategy_initial_capitals
    from photontest.engine.options import validate_photon_options
    from photontest.engine.results import (ResultInputs, _trade_annotations, attach_nonfinite_quantity, dropped_entries_event,
                                           build_results_from_inputs)

    s = len(strategies)
    per: list[list[dict[str, Any]]] = [[] for _ in range(s)]
    annotations: list[list[dict[str, Any] | None]] = [[] for _ in range(s)]
    starts = list(data.get("dates", pd.DatetimeIndex(data["grid"])))
    roll_attribution = _roll_attribution(strategies, options, raw.get("_trade_matrices"))
    continuation = raw.get("_seed_continuation")
    for si, history in (continuation["history"] if continuation else {}).items():
        # [PY] driver.py: a seed's strategy_history replaces the owner's trades closed through its bar
        for trade in history["trades"]:
            per[si].append(dict(trade))
            annotations[si].append(_trade_annotations(per[si][-1], raw["_trade_matrices"], None)
                                   if raw.get("_trade_matrices") else None)
    # The trades read the execution bar times by row: one list each instead of a Timestamp built per read.
    trade_data = {**data, **{key: list(data[key]) for key in ("execution_starts", "execution_ends") if key in data}}
    for record in raw["trades"]:
        if continuation and record["strategy"] in continuation["history"] and record["exit_date"] <= continuation["row"]:
            continue
        si, trade = _python_trade(record, strategies, trade_data, options, clock_managed, bar_ms, starts,
                                  roll_attribution)
        per[si].append(trade)
        annotations[si].append(_trade_annotations(trade, raw["_trade_matrices"], None)
                               if raw.get("_trade_matrices") else None)
    del raw["trades"]
    exposure = np.asarray(raw["exposure_notional"], dtype=float)
    open_positions = tuple(tuple(int(x) for x in p) for p in raw["open_positions"])
    evidence_hash = None
    # Symbol data endings and their DataCoverageWarning, as the Python driver reports them for every book.
    endings, ending_warnings = _symbol_endings(data, options) if symbol_endings is None else symbol_endings
    ending_warnings = ending_warnings + _flat_zero_volume_tail_warnings(data)
    if options.get("account_ledger_audit"):
        from photontest.engine.driver_accounting import AccountLedgerEvent, reconcile_account_events

        events = []
        for sequence, row in enumerate(raw["account_events"], 1):
            bar, si, symbol, component, cash, pnl, mark, bucket = row
            owner = "portfolio" if si < 0 else f"strategy:{si}" + (f":symbol:{symbol}" if symbol >= 0 else "")
            source = ""
            event_ids = (raw.get("_trade_matrices") or {}).get("futures_roll_event_id")
            if component == "roll_cost" and symbol >= 0 and event_ids is not None:
                event_id = str(event_ids[bar, symbol] or "").strip()
                if event_id:
                    source = f":source:{event_id}"
            observed_at = pd.Timestamp(data["grid"][bar], tz="UTC").to_pydatetime()
            events.append(AccountLedgerEvent(
                transition_id=f"bar:{bar}:seq:{sequence}:owner:{owner}:component:{component}{source}",
                observed_at=observed_at, component=component, cash_delta=cash, pnl_delta=pnl,
                position_mark_delta=mark, cash_bucket=bucket))
        evidence_hash = reconcile_account_events(tuple(events)).evidence_hash
    scope_ids = []
    for st in strategies:
        contract = getattr(st, "_selector_contract", None)
        scope_ids.append(contract.get("scope_id") if isinstance(contract, Mapping) else getattr(contract, "scope_id", None))
    inputs = ResultInputs(
        strategies=_result_strategies(strategies),
        symbols=list(data["symbols"]),
        bar_dates=starts,
        initial_capital=float(initial_capital),
        equity_curves=np.asarray(raw["equity_curves"], dtype=float),
        strategy_net_equity_curves=np.asarray(raw["strategy_net_equity_curves"], dtype=float),
        strategy_initial_capital=np.asarray(compute_strategy_initial_capitals(strategies, initial_capital)),
        has_strategy_cash=True,
        final_account_cash=float(raw["final_cash"]),
        account_position_mark=float(np.asarray(raw["equity_curves"])[-1, 0] - raw["final_cash"]),
        account_ledger_evidence_hash=evidence_hash,
        trades=tuple(per),
        trade_annotations=tuple(annotations),
        entry_signal_matches=tuple(int(x) for x in raw["entry_signals"]),
        exposure_notional=tuple(exposure[:, si, :] for si in range(s)),
        open_positions=open_positions,
        cash_in_out=np.zeros(len(data["grid"])),
        realtest_use_combined_equity=bool(validate_photon_options(dict(options)).get("use_combined_equity")),
        shared_cash=bool(validate_photon_options(dict(options)).get("shared_cash")),
        selector_snapshots={key: value.summary_dict() for key, value in (selector_snapshots or {}).items()},
        selector_scope_ids=tuple(scope_ids),
        roll_provenance=raw.get("roll_provenance"), roll_cost_policy=raw.get("roll_cost_policy"),
        roll_cost_source=raw.get("roll_cost_source"), beta_payload=None,
        allocator_trace=None, symbol_data_endings=endings, maintenance_decisions=raw.get("maintenance_decisions"),
        maintenance_terminal_status=raw.get("maintenance_terminal_status"),
        target=_target_payload(raw, strategies, data, options, bar_dates=starts,
                               consume=raw.get("orders_export") is None and isinstance(raw, dict)),
        owner_cash_flows=_owner_cash_flows(raw.get("owner_flows") or (), strategies, len(data["grid"])),
    )
    results = build_results_from_inputs(inputs, include_portfolio_records=include_portfolio_records)
    # labelled as the refused entries (_attach_refused_entries): [PY] portfolio.bar_dates
    attach_nonfinite_quantity(results, raw.get("nonfinite_quantity"), [str(symbol) for symbol in data["symbols"]],
                              data["dates"])
    if options.get("include_refused_entries"):
        _attach_refused_entries(results, raw["refused_entries"], raw["refused_entries_omitted"], strategies, data,
                                options)
    if (raw["account_interest_curve"] or any(raw["interest_cash_flow"])
            or options.get("account_interest_model") == "balances_v1" or options.get("accrue_financing_interest")):
        interest = raw["interest_cash_flow"]
        account_interest = float(interest[s])
        total = account_interest + sum(float(interest[i]) for i, st in enumerate(strategies)
                                       if not getattr(st, "is_tracker", False))
        for si, result in enumerate(results):
            result["interest_cash_flow"] = (float(interest[si]) if si < s else total
                if result.get("strategy_name") == "PORTFOLIO" else account_interest)
            if options.get("idle_cash") is not None:
                result["idle_cash_interest"] = total
            if raw["account_interest_curve"]:
                result["account_interest_curve"] = list(raw["account_interest_curve"])
    if options.get("accrue_funding"):
        total = sum(float(raw["funding_cash_flow"][i]) for i, st in enumerate(strategies)
                    if not getattr(st, "is_tracker", False))
        for si, result in enumerate(results):
            # Unallocated cash holds no positions: only the strategies and the PORTFOLIO row carry funding.
            result["funding_cash_flow"] = (float(raw["funding_cash_flow"][si]) if si < s
                                           else total if result.get("strategy_name") == "PORTFOLIO" else 0.0)
    if raw.get("roll_cost_policy") == "apply":
        total = -sum(float(raw["roll_costs"][i]) for i, st in enumerate(strategies)
                     if not getattr(st, "is_tracker", False))
        for si, result in enumerate(results):
            result["roll_cash_flow"] = (-float(raw["roll_costs"][si]) if si < s
                                       else total if result.get("strategy_name") == "PORTFOLIO" else 0.)
    from photontest.engine.fallbacks import fallback_summary, money_path_fallbacks

    collector = _result_warnings(raw, strategies, data, options, clock_warnings, source_warnings, endings,
                                 ending_warnings)
    starts_of, own_rows, closes = data["offsets"], data["rows"], data["C"]
    if dropped := dropped_entries_event(
            raw.get("dropped_entries"), results, data["symbols"], data["dates"],
            lambda j: own_rows[starts_of[j]:starts_of[j + 1]][np.isfinite(closes[starts_of[j]:starts_of[j + 1]])]):
        collector.emit(dropped)
    # Built once; every result gets its own lists and dict, as before.
    summaries = collector.summaries() if collector.details else []
    fallbacks = money_path_fallbacks(collector.details)
    counts = fallback_summary(collector.details)
    for result in results:
        if collector.details:
            result.update(engine_warnings=list(summaries), engine_warning_details=list(collector.details),
                          build_warnings=list(summaries), build_warning_details=list(collector.details))
        result.update(warning_events=list(collector.details), fallback_events=list(fallbacks),
                      fallback_counts=dict(counts))
    return results


def _result_warnings(raw: Mapping[str, Any], strategies: list[Any], data: Mapping[str, Any],
                     options: Mapping[str, Any], clock_warnings: Any, source_warnings: Any, endings: list[dict],
                     ending_warnings: list[dict]) -> Any:
    """The run's cost-option refusals, then its build and runtime warnings in the order [PY] emits them: one
    collector, read by ``assemble`` and by a live step's slim result (``_slim_step_result``)."""
    from photontest.engine.options import validate_photon_options

    fee_model = str(options.get("fee_model") or "price_impact").strip().lower()
    ignored_commission = fee_model != "commission" and any(  # as driver.py: a declared zero is no cost
        getattr(st, "commission", None) not in (None, "") or any(
            getattr(st, name, None) is not None and float(getattr(st, name)) != 0.0 for name in
            ("commission_fixed", "commission_rate", "entry_commission_rate", "exit_commission_rate"))
        for st in strategies)
    resolved_costs = validate_photon_options(dict(options))  # commission_rate resolves into entry/exit_fee_rate
    ignored_cost_options = sorted(key for key in ("commission_fixed", "entry_fee_rate", "exit_fee_rate")
                                  if fee_model != "commission" and float(resolved_costs.get(key) or 0.) > 0.)
    # driver.py refuses a declared cost the fee model cannot charge (L2, 2026-11-16); same messages.
    if ignored_cost_options:
        raise ValueError(
            f"{', '.join(ignored_cost_options)} declared but fee_model is {fee_model!r}; these are "
            "only charged under fee_model='commission'. Set fee_model='commission' or remove them.")
    if fee_model == "commission" and float(options.get("fee_bps") or 0.0) > 0.0:
        raise ValueError(
            "fee_bps declared but fee_model is 'commission'; fee_bps is only embedded in the fill "
            "price under fee_model='price_impact'. Use entry_fee_rate/exit_fee_rate or remove it.")
    if ignored_commission:
        raise ValueError(
            f"per-strategy commission is declared but fee_model is {fee_model!r}; it is only charged "
            "under fee_model='commission'. Set fee_model='commission' or remove it.")
    maintenance_warning = next((decision for decision in raw.get("maintenance_decisions") or ()
                                if decision["status"] != "satisfied" and decision["requirement"] > 0), None)
    # The warning lists appear only when non-empty, the event streams on every run (run.py:3292-3309).
    from photontest.engine.run import _BuildWarningCollector
    from photontest.engine.fallbacks import exec_ignored_notes

    collector = _BuildWarningCollector(strict_exceptions=bool(options.get("strict_exceptions")))
    alloc_base_mode = str(options.get("alloc_base_mode") or "portfolio_equity").strip().lower()
    if options.get("alloc_uses_prev_close_equity") and alloc_base_mode != "cash":
        # D13 (run.py prepare_inputs, before the clocks): the option only changes alloc_base_mode='cash'
        collector.emit({"stage": "options", "handler": "alloc_uses_prev_close_equity",
                        "exception_type": "OptionWarning", "fallback_action": "option_has_no_effect",
                        "message": (f"alloc_uses_prev_close_equity only changes alloc_base_mode='cash'; with "
                                    f"alloc_base_mode={alloc_base_mode!r} sizing already uses the previous close's "
                                    "equity, so the option does nothing")})
    for note in exec_ignored_notes(strategies):
        collector.emit(note)
    for warning in (*source_warnings, *clock_warnings, *ending_warnings):
        collector.emit(warning)
    if maintenance_warning:
        from photontest.engine.rust.economics import maintenance_spec

        margin = maintenance_spec(options)
        contracts = maintenance_warning["requirement"] / (margin["futures_margin"] * margin["maintenance_margin_frac"])
        # [PY] emits it in the bar loop, at the end of its bar: it joins the runtime warnings below in bar order
        maintenance_warning = {"stage": "runtime", "handler": "futures_margin_maintenance",
            "exception_type": "LiquidationRisk", "fallback_action": "liquidation_risk_warning",
            "expression": "futures_margin", "bar": maintenance_warning["observed_at"],
            "message": f"equity {maintenance_warning['equity']:.2f} < maintenance margin "
                       f"{maintenance_warning['requirement']:.2f} ({contracts:.0f} contracts); liquidation risk "
                       f"({margin['maintenance_action_mode'].replace('_', '-')})."}
    for j in raw.get("sub_tick") or ():
        # D1 (driver.py, after the cost-option warnings): a positive price never rounds to 0
        symbol = str(data["symbols"][j])
        message = (f"{symbol}: prices below half the PriceRound step keep their unrounded value "
                   "(a positive price never rounds to 0)")
        collector.emit({"stage": "data", "handler": "sub_tick_price", "strategy": None, "symbol": symbol, "bar": None,
                        "expression": "PriceRound", "exception_type": "DataCoverageWarning",
                        "fallback_action": "keep_unrounded_price", "message": message})
        warnings.warn(message, UserWarning, stacklevel=2)
    cash_floor = float(resolved_costs.get("min_free_cash") or 0.0)
    if (resolved_costs.get("selector_mode") == "realtest"
            and np.isfinite(cash_floor) and cash_floor > 0.0):
        # [PY] driver.py, once per run after the sub-tick warnings (portfolio_spec refuses the forms that enforce it)
        collector.emit({"stage": "runtime", "handler": "min_free_cash_eval", "strategy": None, "symbol": None, "bar": None,
                        "expression": "min_free_cash", "exception_type": "UnsupportedOptionCombo",
                        "fallback_action": "creation_time_frozen_share_limitation",
                        "message": "min_free_cash is not enforced on the RealTest creation_time frozen-share path; "
                                   "this is a documented limitation."})
    # Rust kinds: 0 exit rule, 1 quantity, 2-4 commission formula (driver.py _commission_for), 5-8 exit levels, 9 slippage
    # -> handler, action, expression; 10 a held data gap (G4); 11-13 ExitQty; 14 QtyFinal; 17 capital sizing ruin (66d).
    kinds = {0: ("exit_rule_eval", "fallback_to_no_exit", None), 1: ("quantity_eval", "fallback_to_zero_quantity", None),
             2: ("commission_formula_eval", "fallback_to_scalar_commission", "commission"),
             3: ("commission_formula_eval", "treat_term_as_zero", "commission lifetime Sum"),  # D9
             4: ("commission_formula_eval", "sum_available_rows", "commission lifetime Sum"),
             5: ("exit_stop_level", "skip_exit_order", None), 6: ("exit_limit_level", "skip_exit_order", None),
             7: ("exit_stop_level", "skip_exit_order", None), 8: ("exit_limit_level", "skip_exit_order", None),
             9: ("slippage_eval", "fallback_to_default_slippage_path", None),
             # 11-13: ExitQty (market, stop, limit exits) not finite: a market or stop exit closes the whole position,
             # a target (limit) is dropped and the stop stays (W2-0b R5; kernel H_EXIT_QTY)
             11: ("exit_qty_eval", "fallback_to_full_exit_qty", None), 12: ("exit_qty_eval", "fallback_to_full_exit_qty", None),
             13: ("exit_qty_eval", "drop_exit_target", None),
             # 14: QtyFinal not finite: no entry (kernel H_QTY_FINAL; [PY] reports no expression text)
             14: ("qty_final_eval", "fallback_to_zero_qty", None)}
    from photontest.engine.driver_runtime import after_ending_repeat

    # Q5/G1 (driver.py, same rule): once per handler, strategy and symbol after an unknown ending
    ending_rows = {e["symbol"]: e["last_bar"] for e in endings if not e["known_delisting"]}
    ending_seen: set = set()
    nonpositive_raw = None
    for si, j, bar, value, kind in raw.get("runtime_warnings") or ():
        if maintenance_warning and bar > maintenance_warning["bar"]:
            collector.emit(maintenance_warning)
            maintenance_warning = None
        if kind == 17:  # 66d [PY] driver.py: capital sizing at an account equity <= 0 blocks new exposure (once)
            warnings.warn("capital_sizing_equity_nonpositive", UserWarning, stacklevel=2)
            continue
        if kind == 15:  # sqrt_impact: the raw price of the nonpositive fill reported next (kind 16)
            nonpositive_raw = value
            continue
        if kind == 16:  # [PY] driver.py _refuse_nonpositive_fill
            payload = after_ending_repeat({
                "stage": "runtime", "handler": "nonpositive_fill_price", "strategy": strategies[si].name,
                "symbol": data["symbols"][j], "bar": bar, "expression": None, "exception_type": "ValueError",
                "fallback_action": "refuse_fill",
                "message": f"size-priced costs took the fill price from {float(nonpositive_raw)} to {float(value)}; "
                           "no fill this bar"}, ending_rows, ending_seen)
            if payload is not None:
                collector.emit(payload)
            continue
        if kind in (20, 21, 22):  # E7: the kernel's target_plan and target_reference_price warnings
            from photontest.engine import record_layout as L
            drow = raw["target_records"]["td"][int(value)]
            if kind == 21:
                first, count = int(drow[L.TD_H0]), int(drow[L.TD_HN])
                held = raw["target_records"]["ts"][first:first + count]
                collector.emit({"stage": "runtime", "handler": "target_reference_price", "strategy": None, "symbol": None,
                                "bar": bar, "expression": None, "exception_type": "MissingReferencePrice",
                                "fallback_action": "hold_symbols", "message": "no finite positive reference price; held "
                                + ", ".join(str(data["symbols"][int(x)]) for x in held)})
            else:
                es, ej = int(drow[L.TD_ES]), int(drow[L.TD_EJ])
                # 22: a live step's one failed owner while the others planned (recoverable: never fatal)
                collector.emit({"stage": "runtime", "handler": "target_plan", "strategy": strategies[si].name,
                                "symbol": None, "bar": bar, "expression": None, "exception_type": "TargetPlanningError",
                                "fallback_action": "skip_target_boundary",
                                "message": f"{L.TB_NAMES[int(drow[L.TD_BND])]} boundary: "
                                + L.TGE_MESSAGES[int(drow[L.TD_ERR])](str(strategies[es].name) if es >= 0 else None,
                                                                     [str(x) for x in data["symbols"]], ej)},
                               fatal=kind != 22)
            continue
        if kind == 10:  # G4: a held position over a gap inside the symbol's data (driver.py data_gap_table)
            from photontest.engine.driver_runtime import data_gap_warning
            collector.emit(data_gap_warning(data["symbols"][j], bar, int(value), data["dates"]))
            continue
        handler, action, expression = kinds[kind]
        payload = after_ending_repeat({
            "stage": "runtime", "handler": handler, "strategy": strategies[si].name,
            "symbol": data["symbols"][j], "bar": bar, "expression": expression,
            "exception_type": "MissingStrategyRows" if kind == 4 else "NonFiniteResult",
            "fallback_action": action,
            "message": ("fewer completed strategy formula rows than expected" if kind == 4
                        else f"precomputed exit level is non-finite ({value!r})" if kind in (7, 8)
                        else f"expression evaluated to non-finite value ({value!r})")}, ending_rows, ending_seen)
        if payload is not None:
            collector.emit(payload)
    if maintenance_warning:
        collector.emit(maintenance_warning)
    # Wave Q9 (driver.py end of run_simulation): a non-finite QtyRound/PriceRound step that a fill read.
    for si, label, j, bar in raw.get("round_missing") or ():
        name, symbol, label = strategies[si].name, data["symbols"][j], ("QtyRound", "PriceRound")[label]
        message = (f"{name}: {label} step for {symbol} is not finite (missing metadata?) at bar {bar}; "
                   "its fills were not rounded")
        collector.emit({"stage": "data", "handler": "round_step_missing", "strategy": name, "symbol": symbol,
                        "bar": bar, "expression": None, "exception_type": "DataCoverageWarning",
                        "fallback_action": "not_rounded", "message": message})
        warnings.warn(message, UserWarning, stacklevel=2)
    return collector


def _slim_step_result(raw: Mapping[str, Any], strategies: list[Any], data: Mapping[str, Any],
                      options: Mapping[str, Any], clock_warnings: list[dict[str, Any]], source_warnings: Any,
                      symbol_endings: tuple[list[dict], list[dict]], portfolio: bool) -> dict[str, Any]:
    """A live step's result row: the keys the live cycle reads from an Orders run's result (``bar_dates`` at full
    length, the warnings and fallback events ``assemble`` would attach, no allocator trace on this core), named as the
    full result's PORTFOLIO row (``portfolio``) or its one strategy's row."""
    from photontest.engine.fallbacks import money_path_fallbacks

    endings, ending_warnings = symbol_endings
    collector = _result_warnings(raw, strategies, data, options, clock_warnings, source_warnings, endings,
                                 ending_warnings + _flat_zero_volume_tail_warnings(data))
    return {"strategy_name": "PORTFOLIO" if portfolio else str(strategies[0].name),
            "bar_dates": list(data.get("dates", pd.DatetimeIndex(data["grid"]))),
            "engine_warning_details": list(collector.details),
            "fallback_events": list(money_path_fallbacks(collector.details)), "allocator_trace": None}


def _slim_results(raw: Mapping[str, Any], strategies: list[Any], data: Mapping[str, Any], initial_capital: float,
                  options: Mapping[str, Any], start: int) -> list[dict[str, Any]]:
    """``run_rts(slim_result=True)``: per strategy the dates, its profit at each bar and its trades as arrays, with the
    numbers of the full result (``assemble``) from row ``start`` on. The rows share one ``bar_dates``."""
    from types import SimpleNamespace

    from photontest.engine.driver_runtime import compute_strategy_initial_capitals
    from photontest.engine.options import validate_photon_options
    from photontest.engine.results import SIDE_MAP, _realtest_shared_context, realtest_period_profit

    inputs = SimpleNamespace(
        strategies=_result_strategies(strategies), initial_capital=float(initial_capital),
        equity_curves=raw["equity_curves"], strategy_net_equity_curves=raw["strategy_net_equity_curves"],
        strategy_initial_capital=compute_strategy_initial_capitals(strategies, initial_capital), has_strategy_cash=True,
        cash_in_out=np.zeros(len(data["grid"])), shared_cash=bool(validate_photon_options(dict(options)).get("shared_cash")),
        owner_cash_flows=_owner_cash_flows(raw.get("owner_flows") or (), strategies, len(data["grid"])))
    context = _realtest_shared_context(inputs)
    dates = pd.DatetimeIndex(data["dates"])[start:]
    trades = raw["trades"]
    labels = {"symbol": [str(symbol) for symbol in data["symbols"]], "entry_kind": trades["kinds"], "exit_kind": trades["kinds"]}
    labels = {name: np.array(values, dtype=object) for name, values in labels.items()}
    results = []
    for si, strategy in enumerate(strategies):
        mine = np.flatnonzero((trades["strategy"] == si) & (trades["entry_date"] >= start))
        columns = {}
        for name in SLIM_TRADE_COLUMNS:
            values = trades[name][mine]
            if name in labels:
                values = labels[name][values]
            elif name == "side":
                values = np.where(values < 0, SIDE_MAP[-1], SIDE_MAP[1]).astype(object)
            elif name in ("entry_date", "exit_date"):
                values = values - start
            columns[name] = values
        results.append({"name": str(strategy.name), "bar_dates": dates, "trades": columns,
                        "realtest_period_profit": realtest_period_profit(inputs, context, si)[0][start:]})
    return results


def _pnl_spec(options: Mapping[str, Any], dates: pd.DatetimeIndex, timeframe: str, frame: Any,
              start_row: int) -> dict[str, Any]:
    """The report days of the P&L attribution, as driver.py records them: the engine's sessions (run.py
    result_recording session_ids), one row per session under its trading date; the first reported row."""
    if not options.get("include_pnl_attribution"):
        return {}
    from photontest.bar_context import engine_session_ids

    label = options.get("bar_label") or (getattr(frame, "attrs", None) or {}).get("bar_label")
    sessions = np.asarray(engine_session_ids(dates, options.get("session_boundary_time"),
                                             calendar=options.get("calendar") or None, timeframe=timeframe,
                                             bar_label=label))
    first = np.r_[True, sessions[1:] != sessions[:-1]]
    return {"include_pnl_attribution": True, "pnl_days": (np.cumsum(first) - 1).tolist(),
            "pnl_start": int(start_row) if options.get("analysis_start") else 0,
            "pnl_report_days": [f"{day // 10000:04d}-{day // 100 % 100:02d}-{day % 100:02d}"
                                for day in sessions[first]]}


def _attach_pnl_attribution(results: list[dict[str, Any]], raw: Mapping[str, Any], strategies: list[Any],
                            data: Mapping[str, Any], options: Mapping[str, Any], initial_capital: float,
                            spec_obj: Mapping[str, Any]) -> None:
    """results._pnl_attribution over the core's recording (driver.py result_recording), on the PORTFOLIO row and on
    a one-strategy book's own row."""
    from types import SimpleNamespace

    from photontest.engine.results import _pnl_attribution

    equity = np.asarray(raw["equity_curves"], dtype=float)
    external_flows = np.zeros(len(equity))
    for row, _, _, component, cash, *_ in raw["account_events"]:
        if component == "external_flow":
            external_flows[row] += cash
    recording = {
        "position_income": np.asarray(raw["position_income"], dtype=float),
        "position_profit": np.asarray(raw["position_profit"], dtype=float).reshape(len(equity), len(strategies), 2),
        "external_flows": external_flows,
        "symbol_day": np.asarray(spec_obj["pnl_days"], dtype=np.int64),
        "symbol_dates": list(spec_obj["pnl_report_days"]),
        "symbol_start_bar": int(spec_obj["pnl_start"]),
        "symbol_baseline": np.asarray(raw["symbol_baseline"], dtype=float),
        "symbol_income": np.asarray(raw["symbol_income"], dtype=float),
        "symbol_profit": np.asarray(raw["symbol_profit"], dtype=float).reshape(len(spec_obj["pnl_report_days"]), -1),
    }
    groups = _stats_groups(strategies, options)
    members = np.zeros((len(groups), len(strategies)), dtype=bool)
    for g, group in enumerate(groups):
        members[g, group["members"]] = True
    portfolio = SimpleNamespace(
        initial_capital=float(initial_capital), strategies=strategies, stats_group_members=members,
        stats_group_names=[group["name"] for group in groups], bar_dates=list(data["dates"]),
        symbols=[str(symbol) for symbol in data["symbols"]])
    account_rows = [i for i, st in enumerate(strategies) if not getattr(st, "is_tracker", False)] or list(
        range(len(strategies)))
    attribution = _pnl_attribution(
        SimpleNamespace(equity_curves=equity, exposure_notional=np.asarray(raw["exposure_notional"], dtype=float)),
        portfolio, recording, account_rows)
    results[-1]["pnl_attribution"] = attribution
    if len(strategies) == 1:
        results[0]["pnl_attribution"] = attribution


def _attach_refused_entries(results: list[dict[str, Any]], rows: Any, omitted: int, strategies: list[Any],
                            data: Mapping[str, Any], options: Mapping[str, Any]) -> None:
    """The refused-entry report as Python builds it (core/bridge.py from kernel _refuse), on the PORTFOLIO row and on
    a one-strategy book's own row. The core already compacted it as results._compact_refused_entries does (the first
    row per date, strategy and symbol, at most REFUSED_ENTRIES_MAX_ROWS); ``omitted`` counts the rest."""
    groups = _stats_groups(strategies, options)
    names = [str(st.name) for st in strategies]
    symbols = [str(symbol) for symbol in data["symbols"]]
    dates = data["dates"]
    records = []
    for t, si, j, code, cap, owner in rows:
        if owner == -1:
            owner_type, owner_name = "account", "account"
        elif owner == -2:
            owner_type, owner_name = "strategy", names[si]
        else:
            owner_type, owner_name = "stats_group", groups[owner]["name"]
            if owner_name.startswith("__strategy_caps_") and len(groups[owner]["members"]) == 1:
                owner_type, owner_name = "strategy", names[groups[owner]["members"][0]]
        records.append({"date": str(dates[t]), "strategy": names[si], "symbol": symbols[j], "reason_code": int(code),
                        "cap_name": str(cap), "cap_owner_type": owner_type, "cap_owner": owner_name})
    if omitted:
        records.append({"truncated": int(omitted), "reason": f"truncated: {int(omitted)} more"})
    results[-1]["refused_entries"] = records
    if len(strategies) == 1:
        results[0]["refused_entries"] = records


# The since-entry watermarks and trade excursions (R10, rust_core/src/ir.rs PosVar::SinceEntry/Excursion): read only
# in a strategy's own exit formulas, where the core keeps [PY]'s prior-close and close-phase timing; MAE/MFE are the
# trade's excursions with track_excursions, else 0.
_EXCURSION_VARS = frozenset({
    "high_since_entry", "highsinceentry", "highest_since_entry", "highestsinceentry", "trailing_high", "trailinghigh",
    "trail_high", "trailhigh", "low_since_entry", "lowsinceentry", "lowest_since_entry", "lowestsinceentry",
    "trailing_low", "trailinglow", "trail_low", "traillow", "close_high_since_entry", "closehighsinceentry",
    "close_low_since_entry", "closelowsinceentry", "mae", "mfe"})
_EXCURSION_FIELDS = frozenset({"exit_rule", "exit_stop", "exit_limit", "exit_qty", "exit_stop_qty", "exit_limit_qty"})
# The position values the Rust core reads at an event (rust_core/src/ir.rs pos_var). Any other position read
# (UnrealizedPnL, PrevExitStop, T.*, ...) is refused before the run.
_RUST_POSITION_VARS = frozenset({
    "bars_held", "barsheld", "fill_price", "fillprice", "fill_shares", "fillshares", "shares", "position_shares",
    "positionshares", "fill_value", "fillvalue", "is_exit", "isexit", "side", "__commission_lifetime_sum__",
    "exit_num", "exitnum", "fill_qty", "fillqty", "entrydate", "rtbardate", "fillfraction", "fill_fraction",
    "stratnum", "barssinceentry", "barssinceexit"}) | _EXCURSION_VARS
# E3b: read in a strategy's own exit formulas only (rust_core/src/ir.rs PosVar::PrevExit/Unrealized)
_PREVIOUS_LEVEL_VARS = frozenset({"prevexitstop", "prevexitlimit"})
_EXIT_ONLY_VARS = _EXCURSION_VARS | _PREVIOUS_LEVEL_VARS | {"unrealized_pnl", "unrealizedpnl", "unrealized_pct",
                                                            "unrealizedpct"}
_RUST_POSITION_VARS = _RUST_POSITION_VARS | _EXIT_ONLY_VARS


def _offset_bars(program: Any, node: Any) -> float | None:
    count = program.nodes[node.args[1]] if len(node.args) > 1 else None
    return float(count.attr) if count is not None and count.op == "const" else None


def _late_group_budget_owners(spec_obj: dict, sessions: Any, rows: int) -> None:
    """[PY] (strategy_clock.entry_budget_owner_rows, driver.py group_entry_counts, 1e): a decision published on the
    next period's first row (D17/Q6) counts its fills on that row toward the period it decides. Give the core that
    owner period per row for a StatsGroup MaxEntries whose first member's clock has such a late decision row, is
    an intraday coarse clock such as 4h, or is [PY]'s own plan (a native clock: local session days, a calendar); the
    core keys the other groups by its own (UTC) days, or by row.
    (max_new_entries_per_strategy is refused already.)"""
    if sessions.context is None:
        return
    from photontest.engine.strategy_clock import entry_budget_owner_rows

    plans = tuple(sessions.context.strategy_plans)
    for group in spec_obj["stats_groups"]:
        if (group.get("max_entries_available") is None and group.get("max_entries_formula") is None) \
                or group["members"][0] >= len(plans):
            continue
        plan = plans[group["members"][0]]
        if plan is None:
            continue
        owner = entry_budget_owner_rows(plan)
        member = spec_obj["strategies"][group["members"][0]]
        # an intraday coarse clock (4h over hourly bars): the core's own key is the row (or the day), [PY]'s the period
        coarse_intraday = not (member["daily"] or member["weekly"]) and bool(np.any(
            (owner[1:] == owner[:-1]) & (owner[1:] >= 0)))
        if (np.array_equal(owner, plan.higher_timeframe_row_index) and not coarse_intraday
                and member.get("clock_id") is None):
            continue
        if len(owner) != rows:
            raise RustUnsupported("StatsGroup MaxEntries with a Daily/Weekly decision published on the next "
                                  "period's first bar is not supported here yet")
        group["budget_owner"] = np.asarray(owner, dtype=np.int64).tolist()


def _refuse_coarse_price_entries(strategies: Any, coarse: Any, symbols: Any) -> None:
    """A price entry on a Daily-only symbol reads the published mark on its range row ([PY] driver.py px_open); the
    Rust entry fill reads the row's own open."""
    if coarse is None:
        return
    daily_only = {symbols[int(j)] for j in coarse.symbol_indices}
    for st in strategies:
        if ((getattr(st, "entry_limit", None) or getattr(st, "entry_stop", None))
                and (not getattr(st, "symbols", None) or daily_only.intersection(st.symbols))):
            raise RustUnsupported("limit or stop entries on Daily-only (coarse) symbols are not supported yet")


# E3b: these read the raw close (or key a level) on [PY]'s formula row. On a Daily, Weekly or session clock over finer
# bars that row is the bar before the event, while the core's formula bar is the clock's source row.
_FORMULA_ROW_READS = (frozenset({f"position:{name}" for name in _EXIT_ONLY_VARS - _EXCURSION_VARS}) | _OWN_EQUITY_READS
                      | _STRATEGY_M2M_READS)


def _refuse_clock_formula_row_reads(strategy: Any, row: Mapping[str, Any], program: Any, base: str) -> None:
    if not (row.get("daily") or row.get("weekly") or row.get("clock_id") is not None or row.get("scheduled")):
        return
    from photontest.engine.rust.lower import canonical_clock, strategy_clock

    # a Weekly or Monthly strategy on daily bars decides on a bar of the test: the formula row is the same on both cores
    on_a_bar = base == "1d" and canonical_clock(strategy_clock(strategy) or "") in ("1w", "1mo") and row.get("clock_id") is not None
    for name, root in row["fields"].items():
        found = _node_ops(program, root) & (_FORMULA_ROW_READS | (_ACCOUNT_EQUITY_READS if name == "quantity_expr"
                                                                   else set()))
        if found and not (on_a_bar and name == "quantity_expr" and found <= _OWN_EQUITY_READS | _ACCOUNT_EQUITY_READS):
            raise RustUnsupported(f"{strategy.name}: {name} reading {sorted(found)} on a Daily, Weekly or session "
                                  "clock is not supported yet")


def _names_directly(text: Any, name: str) -> bool:
    """The field's own text reads ``name`` (not through a Library item, which [PY] evaluates in another context)."""
    compact = name.replace("_", "")
    return isinstance(text, str) and compact in text.lower().replace("_", "")


def _refuse_position_reads(program: Any, strategies: Any, options: Mapping[str, Any], coarse: Any) -> None:
    excursions = False
    lifecycle: set[str] = set()  # E3b: PrevExitStop/Limit and the unrealized values
    for strategy, table in zip(strategies, program.strategies):
        for name, root in table.items():
            for node in _descendants(program, root):
                if node.op in ("position:isstoplimitfill", "position:is_stop_limit_fill"):
                    # E9: the core's cost contexts carry no fill kind ([PY] driver.py _STOP_LIMIT_FILL_KINDS)
                    raise RustUnsupported(f"{strategy.name}: IsStopLimitFill (the fill kind in Commission and "
                                          "Slippage) is not supported yet")
                if node.op.startswith("position:") and node.op[len("position:"):] not in _RUST_POSITION_VARS:
                    raise RustUnsupported(f'{strategy.name}: {name}: op "{node.op}" is not supported yet')
            # an excursion read through another scope, an item or a lag sees another position or bar
            stack, seen = [(root, False)], set()
            while stack:
                ident, scoped = stack.pop()
                if (ident, scoped) in seen:
                    continue
                seen.add((ident, scoped))
                node = program.nodes[ident]
                if scoped and node.op in _OWN_EQUITY_READS | _STRATEGY_M2M_READS | _INVESTED_READS | {
                        "portfolio:s.alloc", "position:barssinceentry", "position:barssinceexit"}:
                    raise RustUnsupported(f'{strategy.name}: {name}: op "{node.op}" inside Extern/PositionSum/This/an '
                                          "offset is not supported yet")
                if node.op.startswith("position:") and node.op[len("position:"):] in _EXIT_ONLY_VARS:
                    previous = node.op[len("position:"):] in _PREVIOUS_LEVEL_VARS
                    if (name not in _EXCURSION_FIELDS and not (previous and name in {"entry_trade_value", "exit_trade_value"})) or scoped:
                        where = "inside Extern/PositionSum/This/an offset" if scoped else "outside the exit formulas"
                        raise RustUnsupported(f'{strategy.name}: {name}: op "{node.op}" {where} is not supported yet')
                    if previous and name in {"exit_qty", "exit_stop_qty", "exit_limit_qty"}:
                        # [PY] compile_expression raises for PrevExit in a quantity formula
                        raise RustUnsupported(f"{strategy.name}: {name}: PrevExitStop/PrevExitLimit in an exit quantity "
                                              "is rejected by the Python engine")
                    if node.op[len("position:"):] not in {"mae", "mfe"} and not _names_directly(
                            getattr(strategy, name, None), node.op[len("position:"):]) and (
                            previous or "unrealized" in node.op):
                        raise RustUnsupported(f'{strategy.name}: {name}: op "{node.op}" through a Library item is not '
                                              "supported yet")
                    if node.op[len("position:"):] in _EXCURSION_VARS:
                        excursions = True
                    else:
                        lifecycle.add(node.op[len("position:"):])
                inner = scoped or node.op in ("fn:extern@", "fn:extern", "fn:this", "clock_read") \
                    or node.op.startswith("agg:") or (node.op == "offset" and _offset_bars(program, node) != 0.0)
                stack.extend((arg, inner) for arg in node.args)
    from photontest.engine.options import validate_photon_options

    if any(node.op in _OWN_EQUITY_READS for node in program.nodes):
        lifecycle.add("OwnEquity")
    if any(node.op in _STRATEGY_M2M_READS for node in program.nodes):
        lifecycle.add("S.M2M")
    if lifecycle and any(bool(getattr(st, "allow_pyramid", False)) and int(getattr(st, "max_pyramid", 0) or 0) > 0
                         for st in strategies):
        # [PY] refuses PrevExit with pyramid lots (driver.py); an unrealized read would see the averaged lot
        raise RustUnsupported(f"{sorted(lifecycle)[0]} with pyramiding is not supported yet")
    if lifecycle and coarse is not None:
        raise RustUnsupported(f"{sorted(lifecycle)[0]} with Daily-only (coarse) symbols is not supported yet")
    if excursions and validate_photon_options(dict(options)).get("rt_fillprice_pre_fee") is False:
        # the watermarks start at the execution fill then ([PY] state.fill_price); the core keeps the raw fill
        raise RustUnsupported("since-entry watermarks with rt_fillprice_pre_fee=False are not supported yet")
    if (excursions or validate_photon_options(dict(options)).get("track_excursions")) and coarse is not None:
        # a Daily-only symbol's highs, lows and closes come from its range and close rows ([PY] coarse bindings)
        raise RustUnsupported("since-entry watermarks or track_excursions with Daily-only (coarse) symbols are not supported yet")


# C55 (W4.5): the fields whose closed-trade reads (T.*, TradeStat) the core evaluates at [PY]'s point in the bar
_TRADE_READ_FIELDS = frozenset({"setup_skip", "entry_skip", "exit_rule", "exit_stop", "exit_limit"})


def _refuse_trade_reads(program: Any, strategies: Any, coarse: Any, options: Mapping[str, Any]) -> None:
    for strategy, table in zip(strategies, program.strategies):
        for name, root in table.items():
            if not any(node.op.startswith("trade:") for node in _descendants(program, root)):
                continue
            if name not in _TRADE_READ_FIELDS:
                raise RustUnsupported(f"{strategy.name}: {name}: closed-trade values (T.*, TradeStat) are not "
                                      "supported there yet")
            if name == "entry_skip":  # read at the fill: a trade that closes at the same open counts, as in Python
                not_live("EntrySkip that reads past trades (T.*, TradeStat)")  # a restored book does not know its past trades
            elif name != "setup_skip":
                # Review finding 1: an exit decided at an earlier close (NextOpen/NextClose rules, intraday or
                # deferred levels) is evaluated later in the core and would read trades closed after its decision
                timing = (getattr(strategy, "exit_time", None) or options.get("exit_time") or "next_open"
                          if name == "exit_rule" else
                          getattr(strategy, f"{name}_time", None) or options.get(f"{name}_time") or "intraday")
                if timing != "this_close":
                    raise RustUnsupported(f"{strategy.name}: {name}: closed-trade values (T.*, TradeStat) in an exit "
                                          "decided before the bar it is evaluated on are not supported yet")
            if _is_target(strategy) or (bool(getattr(strategy, "allow_pyramid", False))
                                        and int(getattr(strategy, "max_pyramid", 0) or 0) > 0):
                raise RustUnsupported(f"{strategy.name}: closed-trade values (T.*, TradeStat) with target mode or "
                                      "pyramiding are not supported yet")
            if coarse is not None:
                raise RustUnsupported("closed-trade values (T.*, TradeStat) with Daily-only (coarse) symbols are not "
                                      "supported yet")


class _ProviderRefused(Exception):
    """A provider used something the Rust path does not reproduce (the run stays on Python)."""


class _ProviderMatrices(Mapping):
    """The matrices a feature provider sees on the Rust path. run.py also hands providers its prepared indicators,
    calendar, Library and helper matrices, so a provider that looks up a name absent here, or lists the names (which
    would differ), cannot be reproduced: each such use is recorded and the run stays on Python."""

    def __init__(self, matrices: Mapping[str, Any], refused: list[str]) -> None:
        self._matrices, self._refused = matrices, refused

    def _absent(self, key: Any) -> None:
        self._refused.append(f"a feature provider read {key!r}, which the Rust path does not prepare")

    def __getitem__(self, key: Any) -> Any:
        if key not in self._matrices:
            self._absent(key)
        return self._matrices[key]

    def __contains__(self, key: Any) -> bool:
        found = key in self._matrices
        if not found:
            self._absent(key)
        return found

    def get(self, key: Any, default: Any = None) -> Any:
        if key not in self._matrices:
            self._absent(key)
        return self._matrices.get(key, default)

    def loaded(self, key: Any) -> bool:
        """Whether a declared loaded-data input is here, not counted as a read: a live weights step checks a node's
        inputs before it runs, and a missing one holds that node (``photontest.columns``)."""
        return key in self._matrices

    def __iter__(self) -> Any:
        self._refused.append("a feature provider listed the matrices (run.py's set differs)")
        raise _ProviderRefused(self._refused[-1])

    def __len__(self) -> int:
        self._refused.append("a feature provider listed the matrices (run.py's set differs)")
        raise _ProviderRefused(self._refused[-1])


class _ProviderCache:
    """The cache a feature provider sees on the Rust path: its dates and symbols. run.py's cache also carries
    merged list constants, SymInfo, pair and generated matrices, so any other attribute refuses the run."""

    def __init__(self, cache: Any, refused: list[str]) -> None:
        self.all_dates, self.symbols, self._refused = cache.all_dates, cache.symbols, refused

    def __getattr__(self, name: str) -> Any:
        self._refused.append(f"a feature provider read cache.{name}, which the Rust path does not reproduce")
        raise AttributeError(name)


# [PY] run.py (use_library_data_block): once the Library resolves, each source present in the matrices is copied to
# its alias name (*_rt, CanTrade_like). No engine code reads the copies; only formulas that name them do (a strategy
# field's read is the lowering's: lower.py block_aliases).
_LIBRARY_BLOCK_ALIASES = ("quantity_multiplier_rt", "max_positions_multiplier_rt", "basemaxexposure_rt",
                          "maxlongnetexposure_rt", "maxshortnetexposure_rt", "cantrade_like")
_LIBRARY_BLOCK_CAPS = ("maxlongnetexposure", "maxshortnetexposure")


def _check_library_block_aliases(library: Mapping[str, Any], strategies: Any = (), data_definitions: Any = None) -> None:
    """A Library formula naming an alias reads a name [PY] defines only after the Library resolved (its own error
    there), so it stays on Python; a strategy field's read is bound by the lowering. With Data definitions [PY]'s
    strategy-clock preparation cannot read a Library number in a strategy formula (expression_preparation: "Unknown
    variable", e.g. SetupSkip ``NetExp > maxlongnetexposure``), so that run stays on Python, which raises its error.
    The cap sources themselves: _check_exposure_guard_caps."""
    def words(text: Any) -> set[str]:
        return {word.lower() for word in re.findall(r"[A-Za-z_]\w*", text)} if isinstance(text, str) else set()

    read = set().union(*(words(value) for value in library.values()))
    aliases = sorted(read.intersection(_LIBRARY_BLOCK_ALIASES))
    if aliases:
        raise RustUnsupported(f"use_library_data_block with a formula that reads the reserved alias {', '.join(aliases)}")
    if data_definitions:
        numbers = {str(key).lower() for key, value in library.items() if not isinstance(value, str)}
        strategy_words = set().union(*(words(value) for st in strategies for value in vars(st).values()))
        named = sorted(numbers & strategy_words)
        if named:
            raise RustUnsupported(f"use_library_data_block with Data definitions and a strategy formula reading the "
                                  f"Library number {', '.join(named)}")


def _valid_exposure_cap(values: Any) -> Any:
    """[PY] driver_runtime.resolve_runtime_exposure_cap_value: a cap cell is used when >= 0 (+inf included)."""
    values = np.asarray(values, dtype=np.float64)
    return (values >= 0.0) & (np.isfinite(values) | np.isposinf(values))


_GUARD_SCALARS = {"maxlongnetexposure": "max_long_net_exposure", "maxshortnetexposure": "max_short_net_exposure"}


def _clock_prepared(strategies: Any, library: Mapping[str, Any], options: Mapping[str, Any], frame: Any,
                    context: Any) -> list[bool]:
    """[PY] expression_preparation._prepare_strategy_clock_expressions rewrites the fields of every strategy on run.py's
    scheduled clock path (not the real strategies only trackers put there, E.4) and, on the daily grid, of one with a
    weekly or monthly bar size or a clock binding (Data, Session, DailySetup, Extern(~)): each market read becomes a
    clock item and the SetupSkip is gated by the decision clock, so the compiler finds no guard to strip there."""
    from photontest.engine.rust.sessions import _scheduled_context
    from photontest.engine.source_clock import has_expression_clock_bindings, normalize_existing_clock_path
    from photontest.engine.strategy_clock import normalize_strategy_bar_size

    context, unscheduled = _scheduled_context(frame, strategies, options, context)
    if context is not None:
        return [not flag for flag in unscheduled]
    bindings = {**options, "library": dict(library)}
    every = has_expression_clock_bindings(strategies, bindings)
    reals = has_expression_clock_bindings([st for st in strategies if not getattr(st, "is_tracker", False)], bindings)
    return [(normalize_strategy_bar_size(getattr(st, "bar_size", None)) or "daily") != "daily"
            or (every if getattr(st, "is_tracker", False) else reals)
            for st in normalize_existing_clock_path(strategies, frame, options=options)]


def _check_exposure_guard_caps(strategies: Any, library: Mapping[str, Any], options: Mapping[str, Any],
                               data: dict[str, Any], prepared: Any, frame: Any, context: Any) -> None:
    """Row 54: [PY] compiler.py _extract_canonical_setupskip strips an OR branch `NetExp > maxlongnetexposure` /
    `NetExp < -maxshortnetexposure` of the SetupSkip into the RealTest allocator when it enforces such guards and the
    cap matrix is the same on every symbol; the allocator reads its first column at the SetupSkip's formula row and
    falls back to the scalar max_long/short_net_exposure, with an exposure_cap_value warning, on an invalid cell
    (driver.py _rt_allocator_setup_skip_cap_ratios_for_bar). On valid cells that is the formula the core evaluates
    (and a symbol-variant matrix, or a strategy whose fields the clock preparation rewrites, keeps the formula on
    both engines). An invalid cell of a cap column is replaced by that scalar for the core, unless another formula
    still reads the column; a Library formula cap, whose cells only the core computes, an invalid Library number and
    a prepared input (a feature provider's or a forecast's) refuse."""
    from photontest.engine.compiler import (_extract_canonical_setupskip, _matrix_is_row_broadcast,
                                            _rewrite_ergonomic_helpers, _strip_extern_calls, lower_indicator_calls)
    from photontest.expr_ast import Expr, ast_to_string
    from photontest.expr_eval import ExpressionError
    from photontest.expr_parser import ExpressionSyntaxError, parse_expression

    from photontest.engine.rust.lower import inline_runtime_aliases

    broadcast = {name: np.zeros((1, 1)) for name in _LIBRARY_BLOCK_CAPS}  # "same on every symbol": what may strip
    guards: set[str] = set()
    reads: list[str] = []  # the formulas that still read a cap column once the guards are stripped
    # [PY] run.py inlines the runtime Library aliases before the compiler strips a guard
    on_clock = _clock_prepared(strategies, library, options, frame, context)
    for strategy, clocked in zip(inline_runtime_aliases(strategies, library, options.get("parameters")), on_clock):
        skip = getattr(strategy, "setup_skip", None)
        reads.extend(str(value) for key, value in vars(strategy).items()
                     if key != "setup_skip" and isinstance(value, (str, Expr)))
        if clocked or not ((isinstance(skip, str) and skip.strip()) or isinstance(skip, Expr)):
            reads.append(str(skip))
            continue
        try:
            ast = _strip_extern_calls(_rewrite_ergonomic_helpers(lower_indicator_calls(
                parse_expression(skip) if isinstance(skip, str) else skip)), default_true=False)
            side = -1 if str(getattr(strategy, "side", "long")).lower() == "short" else 1
            rest, stripped = _extract_canonical_setupskip(ast, strategy_side=side, options=dict(options),
                                                          matrices=broadcast)
        except (ExpressionSyntaxError, ExpressionError, ValueError, TypeError) as exc:
            # [PY] compiler.py runs the same steps on the SetupSkip with no catch: the whole run falls back to Python
            raise RustUnsupported(f"{strategy.name}: a SetupSkip the exposure-cap check cannot read "
                                  f"({type(exc).__name__}) is not supported yet") from None
        guards.update(stripped)
        reads.append("" if rest is None else ast_to_string(rest))
    items = {str(key).lower(): value for key, value in library.items()}
    for name in sorted(guards):
        if name in items:
            value = items[name]
            if not isinstance(value, (int, float)) and not _is_number(value):
                raise RustUnsupported(f"a stripped SetupSkip exposure guard over the Library formula {name} (the "
                                      "Python engine falls back to the scalar cap on its invalid cells)")
            if not bool(_valid_exposure_cap(float(value))):
                raise RustUnsupported(f"a stripped SetupSkip exposure guard over an invalid {name} cell (the Python "
                                      "engine falls back to the scalar cap and warns)")
            continue
        if name in {str(item).lower() for item in prepared}:
            raise RustUnsupported(f"a stripped SetupSkip exposure guard over the prepared input {name} (the Python "
                                  "engine falls back to the scalar cap on its invalid cells)")
        key = next((column for column in data if isinstance(column, str) and column.lower() == name
                    and column not in ("symbols", "grid", "offsets", "rows", "t")), None)
        if key is None:
            continue
        offsets, rows = np.asarray(data["offsets"]), np.asarray(data["rows"])
        values = np.asarray(data[key])
        dense = np.full((len(data["grid"]), len(data["symbols"])), np.nan, dtype=values.dtype)
        for j in range(len(data["symbols"])):
            dense[rows[offsets[j]:offsets[j + 1]], j] = values[offsets[j]:offsets[j + 1]]
        if _matrix_is_row_broadcast(dense) and not bool(np.all(_valid_exposure_cap(dense[:, 0]))):
            if any(re.search(rf"\b{name}\b", text, re.IGNORECASE) for text in reads):
                # the scalar is for the stripped guard alone; a formula that still reads the cell reads it as is
                raise RustUnsupported(f"a stripped SetupSkip exposure guard over an invalid {name} cell beside "
                                      f"another formula that reads {name}")
            # [PY] the allocator uses the scalar option on an invalid cell (resolve_runtime_exposure_cap_value): the
            # core's formula reads the same value there (Python's per-bar exposure_cap_value warnings are not mirrored)
            scalar, _ = coerce_runtime_float_option(options, key=_GUARD_SCALARS[name], default=float("inf"),
                                                    handler="exposure_option",
                                                    fallback_action="fallback_to_default_exposure_cap",
                                                    minimum=0.0, allow_pos_inf=True)
            data[key] = np.where(_valid_exposure_cap(values), values, scalar).astype(values.dtype)


def _provider_collisions(names: tuple[str, ...], norm: Any) -> list[str]:
    """Provider outputs named like a matrix run.py already holds when it runs the providers (feature_providers
    raises "collides with an existing matrix" there): prices, calendar and synthesized names, Library, risk
    multipliers, available-bar aliases and any indicator name."""
    from photontest.engine.indicator_registry import indicator_name_to_request
    from photontest.engine.rust.lower import PRICE_FIELDS, SYNTHESIZED

    calendar = {"barnum", "bardate", "dayofweek", "datemonth", "dateyear", "rtweek", "day", "bartime",
                "tradingdayofmonth", "tradingdaysleftinmonth", "periodselected", "datebars", "barsleft", "sessionbarnum", "endofday",
                "endofmonth", "endofquarter", "endofweek", "endofyear", "sessionopen", "sessionhigh", "sessionlow", "sessionvwap",
                "is_in_universe", "bar_num"}
    taken = ({key.lower() for key in PRICE_FIELDS} | {"o", "h", "l", "c", "v"} | SYNTHESIZED | calendar
             | {str(key).lower() for key in norm.library}
             | {str(key).lower() for key in dict(norm.options.get("risk_multipliers") or {})})
    return [name for name in names if name.lower() in taken or name.lower().endswith("_avail")
            or indicator_name_to_request(name.lower()) is not None]


def _check_learn(source: Any, options: Mapping[str, Any]) -> None:
    """run.py's Learn refusals (learn.prepass.check_run: Orders mode, taken names, features that cannot be read),
    with its messages. The data columns are the source's; run.py loads every one a Learn name could clash with
    (its alias is a token of the options)."""
    from photontest.learn.prepass import check_run
    from photontest.learn.spec import learn_specs

    columns = getattr(source, "columns", None)
    if columns is None:  # a prebuilt cache: its matrices beside OHLCV
        columns = getattr(source, "extra_matrices", None) or {}
    check_run(learn_specs(options), options, data_columns=[str(name) for name in columns])


def _feature_provider_outputs(source: Any, strategies: Any, options: Mapping[str, Any]) -> dict[str, Any] | None:
    """G9: run the feature providers as run.py does (backtest mode, the run's cache, its base matrices, universe,
    BarNum and options) and return their outputs as dense (date, symbol) matrices in the provider's own dtype, with
    the cache's dates and symbols and the providers' history bars (the strict-window warm-up includes them).
    Anything the Rust path cannot reproduce exactly refuses the run."""
    import dataclasses
    import inspect

    from photontest.columns import SCRIPT_COLUMN_BUILDER
    from photontest.engine.options import validate_photon_options
    from photontest.engine.run import _base_matrices_from_cache, _mark_stale_closes, coerce_to_cache
    from photontest.feature_providers import (FeatureProviderError, _call_compute, compute_feature_providers,
                                              feature_provider_contract_entries, load_feature_providers,
                                              max_feature_provider_history_bars, normalize_feature_provider_specs)
    from photontest.timeframe import resolve_timeframe_options

    specs = normalize_feature_provider_specs(options)
    if not specs:
        return None
    # Script columns (photontest.columns) read only O, H, L, C, V, the dates and the symbols through the guarded views
    # below, and from the options only the test end. So what run.py adds for these sources cannot reach them. Any
    # other provider keeps the refusal, also next to script columns.
    script_only = all(spec.builder_path == SCRIPT_COLUMN_BUILDER for spec in specs)
    bindings = options.get("realtest_data_bindings") or {}
    tf_data = options.get("tf_data")
    imported = ((isinstance(bindings, Mapping) and (bindings.get("lists") or bindings.get("economics") or any(
                    item.get("kind") == "instrument" for item in bindings.get("metadata", []))))
                or (isinstance(tf_data, Mapping) and any(isinstance(value, str) and value == "flexdata"
                                                         for value in tf_data.values())))
    if imported and not script_only:
        # run.py merges list constants and SymInfo into the cache and adjusts the options before the providers
        raise RustUnsupported("feature providers with imported lists, SymInfo or FlexData timeframe sources are not "
                              "supported yet")
    refused: list[str] = []
    column_errors: list[Exception] = []  # a script column's own errors, as it raised them

    def recorded(name: str, compute: Any, script: bool) -> Any:
        params = list(inspect.signature(compute).parameters.values())
        positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if not any(p.kind == p.VAR_POSITIONAL for p in params) and len(positional) < 2:
            # feature_providers._call_compute gives it the cache only (or nothing): its reads are not visible here
            if orders_mode._ACTIVE.get() is not None:
                raise RustUnsupported(f"feature provider {name!r}: compute without the matrices is not supported on Rust")
            raise RustUnsupported("a feature provider that does not take the matrices is not supported yet")

        def call(cache: Any, matrices: Any, context: Any) -> Any:
            try:
                return _call_compute(compute, _ProviderCache(cache, refused), _ProviderMatrices(matrices, refused),
                                     context)
            except FeatureProviderError as exc:
                if script:
                    column_errors.append(exc)
                raise
        return call

    try:
        loaded = load_feature_providers(specs, engine_mode="backtest")
    except Exception as exc:  # Python loads them again and raises its own error
        if script_only and isinstance(exc, FeatureProviderError):
            raise  # a script column's own error (trust, import, outputs, parameters), as Python raises it
        raise RustUnsupported(f"feature provider on the Rust path: {exc}") from None
    providers = [dataclasses.replace(item, definition=dataclasses.replace(
        item.definition, compute=recorded(item.definition.name, item.definition.compute,
                                          item.spec.builder_path == SCRIPT_COLUMN_BUILDER))) for item in loaded]
    # [PY] run.py marks a live feed miss before the providers run, so a provider's own-bar lookback sees it
    # One strategy may come bare, as run.py accepts it (run.py builds its list the same way).
    strategy_list = list(strategies) if isinstance(strategies, (list, tuple)) else [strategies]
    cache = _mark_stale_closes(coerce_to_cache(source, dict(options), strategies=strategy_list), options)
    mats = _base_matrices_from_cache(cache)
    universe = getattr(cache, "is_in_universe", None)
    if not isinstance(universe, np.ndarray):
        universe = (getattr(cache, "extra_matrices", None) or {}).get("is_in_universe")
    close = np.asarray(mats["C"])
    mats["is_in_universe"] = (universe if isinstance(universe, np.ndarray)
                              else np.asarray(np.isfinite(close), dtype=bool))
    valid = np.isfinite(close)
    bar_num = np.cumsum(valid.astype(np.int32), axis=0).astype(np.float64)
    bar_num[~valid] = 0.0
    mats["BarNum"] = mats["bar_num"] = bar_num
    run_options = validate_photon_options(resolve_timeframe_options(dict(options), source))  # run.py's opts
    try:
        outputs, _ = compute_feature_providers(providers, cache, mats, engine_mode="backtest", options=run_options)
    except Exception as exc:  # Python runs the providers again and raises its own error, if any
        if not refused and exc in column_errors:
            # A script column's own error (its function, its returned table, its look-ahead check) is the user's:
            # running it again on Python would give the same error.
            raise
        raise RustUnsupported(refused[0] if refused else f"feature provider on the Rust path: {exc}") from None
    if refused:
        raise RustUnsupported(refused[0])
    return {"outputs": outputs, "dates": pd.DatetimeIndex(cache.all_dates), "symbols": [str(s) for s in cache.symbols],
            "warmup": max_feature_provider_history_bars(providers),
            "identity": feature_provider_contract_entries(providers)}


def _prepared_column(prepared: Mapping[str, Any], name: str, data: Mapping[str, Any]) -> np.ndarray:
    """A prepared output in the core's long layout: each symbol's rows, values as [PY] reads them (float64; a
    float32 output's values are exact)."""
    # the grid is naive UTC; a provider over a tz-aware cache dates its rows in the source's timezone, the Daily and
    # selector producers in naive UTC: compare instants
    dates = pd.DatetimeIndex(prepared["dates"])
    if dates.tz is not None:
        dates = dates.tz_convert("UTC").tz_localize(None)
    rows = dates.get_indexer(pd.DatetimeIndex(data["grid"]))
    columns = {symbol: j for j, symbol in enumerate(prepared["symbols"])}
    if np.any(rows < 0) or any(symbol not in columns for symbol in data["symbols"]):
        raise RustUnsupported("prepared outputs on a calendar other than the input's are not supported yet")
    owner = np.repeat([columns[s] for s in data["symbols"]], np.diff(data["offsets"]))
    dense = np.asarray(prepared["outputs"][name])
    return np.ascontiguousarray(dense[rows[data["rows"]], owner], dtype=np.float64)


def _refuse_window_prices_on_older_core(program: Any) -> None:
    """An older build's inline EMA/ATR/RSI can move a static price across a tick-rounding boundary.

    A limit that should touch can round one tick away from the bar and skip the trade.
    """
    import photon_rust_core

    if getattr(photon_rust_core, "supports_numpy_dot", False):
        return
    from photontest.engine.rust.lower import _STATIC_PRICE_FIELDS

    stack = [root for table in program.strategies for field, root in table.items() if field in _STATIC_PRICE_FIELDS]
    seen: set[int] = set()
    while stack:
        ident = stack.pop()
        if ident in seen:
            continue
        seen.add(ident)
        node = program.nodes[ident]
        if node.op in {"fn:rt_inline_ema", "fn:rt_inline_atr", "fn:rt_inline_rsi", "fn:rt_inline_rsif"}:
            raise RustUnsupported(f"{node.op[3:]} in a static price field needs a newer Rust core build (rebuild the "
                                  "Rust core)")
        stack.extend(node.args)


# Nodes [PY] computes in float64 from a float64 cache, as the Rust core does: values, arithmetic, comparisons,
# selections and runtime reads. Prepared indicators (IndicatorCacheV2 rounds its inputs to float32 for most
# families), series helpers, functions and Data preparation are not proven on a float64 cache whose values float32
# does not keep exactly.
_FLOAT64_CACHE_OPS = frozenset({"const", "string", "field", "input", "offset", "calendar", "round32",
                                "fn:if", "fn:iif", "fn:min", "fn:max", "fn:rt_min", "fn:rt_max", "fn:abs",
                                "fn:clamp", "fn:nz", "fn:nonan"})
_FLOAT64_CACHE_PREFIXES = ("bin", "cmp", "un", "synth:", "position:", "portfolio:", "agg:", "syminfo:")


def _refuse_float64_cache_reads(program: Any, inexact: Mapping[str, str]) -> None:
    """C40: a prebuilt float64 cache whose values float32 does not keep exactly runs on Rust only when every
    formula node is one [PY] computes in float64 (_FLOAT64_CACHE_OPS); otherwise the run stays on Python."""
    for node in program.nodes:
        if node.op not in _FLOAT64_CACHE_OPS and not node.op.startswith(_FLOAT64_CACHE_PREFIXES):
            name, dtype = next(iter(inexact.items()))
            raise RustUnsupported(f"cache matrix {name!r} holds {dtype} values that float32 does not keep exactly, "
                                  f"read with {node.op} (not proven in float64)")


def _dtype_kind(dtype: Any) -> str:
    dtype = np.dtype(dtype)
    return {"float32": "f32", "float64": "f64", "bool": "b"}.get(dtype.name, dtype.name)


def _cache_kinds(source: Any) -> dict[str, str]:
    """The dtype kind of each price and extra matrix of a prebuilt cache (the frame path has the lowering's)."""
    from photontest.engine.run import _base_matrices_from_cache
    from photontest.shared_cache import SharedDataCache

    if not isinstance(source, SharedDataCache):
        return {}
    return {str(name): _dtype_kind(np.asarray(value).dtype) for name, value in _base_matrices_from_cache(source).items()
            if isinstance(value, np.ndarray)}


def _execution_warmup(norm: Any) -> int:
    """run.py's strict-window start delay: the largest lookback in the indicator requests of the formulas and
    the merged Library (the same analysis and Library run.py uses).

    The cases where run.py derives it from a different program are refused: trackers (their own start),
    rolling Correl/Beta/Spearman on Extern (prepared pair strategies), and Library Extern or Data items
    (replaced by preparation).
    """
    from photontest.engine.library import merge_indicator_requests, preprocess_library
    from photontest.engine.run import STRATEGY_EXPRESSION_FIELDS, max_lookback_from_requests

    if any(getattr(strategy, "is_tracker", False) for strategy in norm.strategies):
        raise RustUnsupported("strict-window warm-up with tracker strategies is not supported yet")
    texts = [str(getattr(strategy, field, "") or "").lower() for strategy in norm.strategies
             for field in STRATEGY_EXPRESSION_FIELDS] + [str(v).lower() for v in norm.library.values()]
    texts += [text.lower() for strategy in norm.strategies for _, text in target_event_formulas(strategy)]
    if any("extern" in text and any(name in text for name in ("correl(", "beta(", "spearman(")) for text in texts):
        raise RustUnsupported("strict-window warm-up with rolling pair Extern formulas is not supported yet")
    if norm.options.get("data_definitions") or any("extern" in str(v).lower() for v in norm.library.values()):
        # Preparation replaces Library Extern and Data items with generated matrices before run.py collects
        # the Library's requests, so their lookbacks may not count there.
        raise RustUnsupported("strict-window warm-up with Library Extern or Data items is not supported yet")
    from photontest.engine.mtf import _TF_CALL_RE
    if any(_TF_CALL_RE.search(text) for text in texts):
        # Daily()/Weekly()/Hourly()/TF() are rewritten to prepared columns after this count; run.py counts the
        # rewritten Library
        raise RustUnsupported("strict-window warm-up with Daily()/Weekly()/Hourly()/TF() formulas is not supported yet")
    parameters = norm.options.get("parameters") if isinstance(norm.options.get("parameters"), dict) else None
    library_requests, _, _ = preprocess_library(dict(norm.library), parameters=parameters)
    return max_lookback_from_requests(merge_indicator_requests(norm.analysis.indicator_requests, library_requests))


# Before a symbol's first bar every own data read is NaN. Values verified on Python's prepared matrices of a
# late-listed symbol (P7-L): BarNum/bar_num 0; these indicators NaN from a NaN source; min/max skip NaN; NoNan(x, v) v;
# IsNaN 1; Not, If, comparisons, arithmetic and And/Or as in rust_core eval.rs (x / 0 is 0, NaN or 1 is NaN).
def _validate_source(source: Any, mode: str, warning_sink: Any = None) -> None:
    """Use Python's input validation and retain the values for formula evaluation."""
    from photontest.data_validation import validate_ohlcv_frame
    from photontest.engine.run import (_duplicate_date_symbol_error, _non_monotonic_dates_error,
                                       _normalize_df_for_cache, _validate_dataframe_boundary,
                                       _validate_prebuilt_cache_matrices)
    from photontest.shared_cache import SharedDataCache

    if isinstance(source, pd.DataFrame):
        frame = _normalize_df_for_cache(source)
        if mode != "strict":
            error = _duplicate_date_symbol_error(frame) or _non_monotonic_dates_error(frame)
            if error is not None:
                raise RustUnsupported(str(error))
        clean = _validate_dataframe_boundary(frame, mode, warning_sink=warning_sink)
        if mode == "warn" and not clean:
            # Python's shared cache constructor emits this warning after the structured event.
            validate_ohlcv_frame(frame, context="SharedDataCache.from_df", mode="warn")
    elif isinstance(source, SharedDataCache):
        _validate_prebuilt_cache_matrices(source, {"data_validation_mode": mode}, warning_sink=warning_sink)


def _unscheduled(norm: Any, sessions: Any, frame: Any) -> tuple[bool, ...] | None:
    """run.py's E.4 flags: when only trackers put the run on a clock context, the real strategies keep the
    single-clock path they take alone (expression_preparation leaves them unrewritten)."""
    from photontest.engine.source_clock import normalize_existing_clock_path, resolve_source_clock_metadata

    context, strategies = sessions.context, list(norm.strategies)
    real = [strategy for strategy in strategies if not getattr(strategy, "is_tracker", False)]
    if (context is None or not real or len(real) == len(strategies)
            or context.metadata.source_timeframe != context.metadata.test_timeframe):
        return None
    alone = normalize_existing_clock_path(real, frame, options=norm.options)
    if resolve_source_clock_metadata(frame, options=norm.options, strategies=alone) is not None:
        return None
    return tuple(not getattr(strategy, "is_tracker", False) for strategy in strategies)


def _check_orders_strategies(strategies: Sequence[Any], options: Mapping[str, Any],
                            capture: orders_mode.OrdersCapture, core: Any) -> None:
    spill = (_participation(options.get("max_volume_participation")) > 0.0
             and str(options.get("volume_overflow")).strip().lower() == "spill")
    if spill:
        raise RustUnsupported("Rust Orders mode does not export volume spill remainders")
    if _participation(options.get("exit_volume_participation")) > 0.0:
        raise RustUnsupported("Rust Orders mode does not export exit volume participation remainders")
    if any(_is_target(st) for st in strategies) and not getattr(core, "supports_orders_targets", False):
        raise RustUnsupported("Rust Orders mode does not export target-mode FIFO legs")
    for st in strategies:
        if _is_target(st) and any(getattr(st, name, None) not in (None, "")
                                  for name in ("open_slip", "limit_slip", "stop_slip")):
            # [PY] a broker-reported target exit prices with the route's formula; the core prices it with bps
            raise RustUnsupported(f"{st.name}: Orders mode with a route slippage formula on a target owner")
    if any(getattr(st, "allow_pyramid", False) and int(getattr(st, "max_pyramid", 0) or 0) > 0
           for st in strategies):
        raise RustUnsupported("Orders mode does not support: pyramiding")
    supports_prices = getattr(core, "supports_resting_orders_export", False)
    for st in strategies:
        priced_entry = any(getattr(st, name, None) not in (None, "") for name in ("entry_stop", "entry_limit"))
        priced_exit = any(getattr(st, name, None) not in (None, "") for name in ("exit_stop", "exit_limit"))
        if (priced_entry and priced_exit and capture.price_entry_children
                and not getattr(core, "supports_orders_entry_children", False)):
            raise RustUnsupported(f"{st.name}: children of unfilled entry orders require a newer Rust core build")
        if not supports_prices and (priced_entry or priced_exit):
            raise RustUnsupported("Orders mode with resting prices requires a newer Rust core build")


def _check_item_row(library: Mapping[str, Any], timeframe: str) -> None:
    """An item with ``Extern(~T, ...)`` on the test's own bar size T: [PY] prepares it in float64, the core reads the
    test bars' float32 indicator (equal to seven digits; a restart compares the frozen value exactly)."""
    from photontest.engine.rust.lower import canonical_clock

    for name, text in library.items():
        for clock in re.findall(r"(?i)\bextern\s*\(\s*~\s*(\w+)", str(text)):
            if canonical_clock(clock) == canonical_clock(timeframe):
                raise RustUnsupported(f"Library item {name}: Extern(~{clock}, ...) on the test's own bars")


def _item_row_nodes(program: Any, rows: Sequence[Mapping[str, Any]], count: int) -> list[tuple[int, int | None]]:
    """(strategy, node) of the item each of the last ``count`` strategies names in ``IsNaN(item)``; no node for an item
    that reads the position or the account ([PY] has no matrix of it: its value exists only at a fill)."""
    out: list[tuple[int, int | None]] = []
    for si in range(len(rows) - count, len(rows)):
        node = program.nodes[rows[si]["fields"]["exit_rule"]]
        if node.op != "fn:isnan":
            raise RustUnsupported(f"{rows[si]['name']}: an item row without its item")
        out.append((si, None if program.flags[node.args[0]] & {"position", "portfolio"} else node.args[0]))
    return out


def _check_entry_children(strategies: Sequence[Any], rows: Sequence[Mapping[str, Any]], program: Any,
                          resolved: Mapping[str, Any]) -> None:
    """[PY] orders_mode.entry_children_refusal on the lowered strategies: the same cases, each by the same name. A level
    may read bar data and FillPrice, through plain arithmetic, only."""
    def refusal(st: Any, row: Mapping[str, Any]) -> str | None:
        fields = row["fields"]
        families = [family for family in ("stop", "limit") if f"exit_{family}" in fields]
        if row["tracker"] or not families or not {"entry_stop", "entry_limit"} & set(fields):
            return None
        if {"entry_stop", "entry_limit"} <= set(fields):
            return "stop-limit entries (native child pricing is unknown)"
        if getattr(st, "entry_time", None) not in (None, "intraday"):
            return f"entry time {st.entry_time} (only intraday stop or limit entries)"
        carries = getattr(st, "allow_missing_bar", None)  # [PY] a carried entry has source rows, as a clock's
        if (row.get("scheduled") or row.get("daily") or row.get("weekly") or row.get("clock_id") is not None
                or carries is True or carries is False and resolved.get("timeframe", "1d") != "1d"):
            return "a strategy clock"
        if resolved.get("exit_order_expr_timing", "prior_bar") != "prior_bar":
            return "exit levels read the current bar (exit_order_expr_timing current_bar)"
        if resolved.get("same_bar_entry_exit") is False:
            return "same-bar exits are off"
        for family in families:
            label = f"Exit{family.title()}"
            if row[f"exit_{family}_at"] or (family == "limit" and row["exit_limit_this_close"]):
                return f"{label} time {getattr(st, f'exit_{family}_time', None)} (only intraday)"
            reads = sorted(_position_reads(program, fields[f"exit_{family}"]))
            if reads:
                return f"{label} reads position state ({', '.join(reads)})"
            quantity = fields.get(f"exit_{family}_qty", fields.get("exit_qty"))
            if quantity is not None:
                node = program.nodes[quantity]
                if node.op != "const" or not float(node.attr) >= 1.0:
                    return f"{label} closes a partial or formula quantity"
        return None

    for st, row in zip(strategies, rows):
        reason = refusal(st, row)
        if reason is not None:
            raise RustUnsupported(f"{st.name}: children of unfilled entry orders: {reason}")


def _position_reads(program: Any, root: int) -> set[str]:
    """The position and portfolio reads under ``root`` other than this fill's price, and the calls that keep or
    gather such values."""
    runtime = {"position", "portfolio", "seq", "cross"}
    seen, stack, out = set(), [root], set()
    while stack:
        ident = stack.pop()
        if ident in seen or not program.flags[ident] & runtime:
            continue
        seen.add(ident)
        node = program.nodes[ident]
        source = not any(program.flags[arg] & runtime for arg in node.args)
        if (source or node.op in {"offset", "fn:this", "fn:extern@"} or node.op.startswith("agg:")) and node.op not in {
                "position:fill_price", "position:fillprice"}:
            out.add(node.op.rpartition(":")[2])
        stack.extend(node.args)
    return out


def _orders_step_spec(inputs: dict, options: Mapping[str, Any], strategies: Sequence[Any],
                      spec: Mapping[str, Any], data: Mapping[str, Any], core: Any) -> dict | None:
    """Lower the shared parser's indices and quantities onto the Rust execution grid."""
    from types import SimpleNamespace

    from photontest.engine.step_inputs import _get, resolve_step_inputs

    fills = tuple(inputs.get("fill_corrections") or ())
    # a given option is given, an empty close_settlements too (the live close step with nothing settled)
    close_inputs = inputs.get("close_decision_bar") is not None or inputs.get("close_settlements") is not None
    if (not fills and not inputs.get("account_value") and inputs.get("seed") is None
            and not inputs.get("stale_symbols") and not inputs.get("missed_open_rows")
            and not inputs.get("missed_entry_rows") and not close_inputs):
        return None, None
    deferred_exits = any(_get(fill, "deferred_exit_ts") is not None for fill in fills)
    if (close_inputs or deferred_exits) and not getattr(core, "supports_orders_close_inputs", False):
        raise RustUnsupported("close_decision_bar, close_settlements and deferred exit fills (W5 #2) require a newer "
                              "Rust core build")
    if close_inputs and not getattr(core, "supports_orders_close_targets", False) and any(
            _is_target(st) and (getattr(st, "target_events", None) is not None or st.entry_time == "this_close")
            for st in strategies):
        # Money safety (fail closed: the run is refused, nothing is traded): an older core would trade a target
        # owner's live close natively, booking fills nobody proved, or settle its legs twice
        raise RustUnsupported("close_decision_bar and close_settlements of target owners require a newer Rust core "
                              "build")
    if inputs.get("missed_open_rows") and not getattr(core, "supports_orders_missed_open_rows", False):
        raise RustUnsupported("missed_open_rows requires a newer Rust core build")
    if inputs.get("missed_entry_rows"):
        # dispatch._refusal already keeps this input off the core (it is not in ORDERS_STEP_INPUTS);
        # this is the second gate, for the day someone allowlists it without writing the rule.
        raise RustUnsupported("missed_entry_rows (the entry carry) has no Rust core rule yet")
    for bar in inputs.get("missed_open_rows") or ():
        try:
            pd.Timestamp(bar)
        except ValueError as exc:
            raise RustUnsupported(f"missed_open_rows: cannot read bar {bar!r}: {exc}") from None
    if inputs.get("stale_symbols") and spec["clock_managed"] and not getattr(core, "supports_orders_stale_clocks", False):
        raise RustUnsupported("stale_symbols with a scheduled, Daily or Weekly strategy clock "
                              "requires a newer Rust core build")
    for fill in fills:
        if (str(_get(fill, "order_key")).endswith("|stop_limit")
                and not getattr(core, "supports_orders_stop_limit_fills", False)):
            raise RustUnsupported(f"fill_corrections: stop-limit order {_get(fill, 'order_key')!r} requires a newer "
                                  "Rust core build")
        if _get(fill, "deferred_entry_ts") is not None and not getattr(core, "supports_orders_deferred_entries", False):
            raise RustUnsupported(f"fill_corrections: deferred_entry_ts on order {_get(fill, 'order_key')!r} requires "
                                  "a newer Rust core build")
    if not getattr(core, "supports_orders_step_inputs", False):
        raise RustUnsupported("account_value and fill_corrections in Orders mode require a newer Rust core build")
    if inputs.get("seed") is not None and not getattr(core, "supports_orders_seed_import", False):
        raise RustUnsupported("the Orders seed input requires a newer Rust core build")

    portfolio = SimpleNamespace(strategies=strategies, bar_dates=list(data["dates"]), symbols=data["symbols"],
                                start_idx=spec["start_row"], sides=[row["side"] for row in spec["strategies"]])
    try:
        parsed = resolve_step_inputs({**options, **inputs, "fill_corrections": fills}, portfolio)
    except ValueError as exc:
        raise RustUnsupported(str(exc)) from None
    if parsed is None:  # only an empty close_settlements: nothing to apply, sized as the live close step
        return {"account_values": {}, "fill_corrections": {}, "close_inputs": True, "_close_report": {}}, None

    feedback = {row: {"entries": [], "exits": parsed.exit_fills.get(row, ()), "target": []} for row in parsed.fill_rows}
    # The parser already checked direction against the ordinary owner's side. A target owner's fills cap its legs
    # ([PY] target_caps); its exits beyond the model stay in "exits" (the core books them as target liquidations).
    targets = [_is_target(st) for st in strategies]
    for (row, si, j, _side, kind), shares in sorted(parsed.entry_caps.items()):
        if not targets[si]:
            feedback[row]["entries"].append((si, j, kind, shares))
    for (row, si, j, _side, kind), (shares, price) in sorted(parsed.physical_entries.items()):
        feedback[row].setdefault("physical_entries", []).append((si, j, kind, shares, price))
    for (row, si, j, action, side, kind), shares in sorted(parsed.target_caps.items()):
        feedback[row]["target"].append((si, j, action, side, kind, shares))
    for exits in parsed.exit_fills.values():
        for si, j, _, _, quantity, price in exits:
            if not np.isfinite(quantity) or (price is not None and not np.isfinite(price)):
                raise RustUnsupported(f"fill_corrections: non-finite exit total for {strategies[si].name!r} "
                                      f"on {data['symbols'][j]!r}")
    # [PY] driver.py stale_mark_row: a miss on the newest real row also values the synthetic row
    last = len(data["grid"]) - 1
    stale = {(row, j) for row, columns in parsed.stale.items() for j in columns}
    stale |= {(last, j) for row, j in stale if row == last - 1}
    step = {"account_values": parsed.account_values, "fill_corrections": feedback, "stale": sorted(stale),
            "missed_open": sorted(parsed.missed_open_rows)}
    if close_inputs:
        _orders_close_inputs(parsed, step, options, strategies, spec, data)
    if parsed.deferred_exits:
        # [PY] driver.py _apply_deferred_exits: booked at the row's start (they also stay in the row's exit fills)
        step["deferred_exits"] = {row: [{"owner": si, "symbol": j, "side": float(side), "kind": kind,
                                         "quantity": float(quantity), "price": float(price),
                                         "execution_row": int(executed)}
                                        for si, j, side, kind, quantity, price, executed in items]
                                  for row, items in parsed.deferred_exits.items()}
    if parsed.deferred_entries:
        step["deferred_entries"] = _orders_deferred_entries(parsed.deferred_entries, strategies, spec, data, core)
    if parsed.seed_row is None:
        return step, None
    step["seed"] = _orders_seed_input(parsed, strategies, spec, data, core)
    # what the glue restores around the run: trades, last trades, peaks and period counts ([PY] driver.py 16190)
    return step, {"row": parsed.seed_row, "history": parsed.strategy_history,
                  "lifecycle": parsed.position_lifecycle}


def _check_close_input_selector(strategies: Sequence[Any], options: Mapping[str, Any],
                                inputs: Mapping[str, Any]) -> None:
    """[PY] driver.py: close_decision_bar and close_settlements with close entries need the RealTest selector (the
    same ValueError, before any Rust refusal)."""
    from photontest.engine.options import validate_photon_options
    from photontest.order_timing import normalize_entry_time

    if inputs.get("close_decision_bar") is None and not any((inputs.get("close_settlements") or {}).values()):
        return
    selector = str(validate_photon_options(dict(options)).get("selector_mode") or "sequential")
    if selector != "realtest" and any(normalize_entry_time(getattr(st, "entry_time", None), default=None)
                                      in ("this_close", "next_close") for st in strategies):
        raise ValueError("close_decision_bar and close_settlements need selector_mode='realtest' when the "
                         "program has ThisClose or NextClose entries (they are then filled in the close phase)")


def _orders_close_inputs(parsed: Any, step: dict, options: Mapping[str, Any], strategies: Sequence[Any],
                         spec: Mapping[str, Any], data: Mapping[str, Any]) -> None:
    """[PY] step_inputs.py close_decision_bar and close_settlements for the Rust close phase. The glue keeps each
    leg's close event, owner and symbol for the report (spec.py _record_orders_export reads the outcomes by ordinal)."""
    account = _check_account_model(list(strategies), options, list(data["symbols"]))

    def refused(leg: Any) -> bool:
        # [PY] _require_account_position_change from flat, the leg's only state-free check
        if account is None or leg.failure is not None or leg.action != "entry" or leg.settled <= 0.0:
            return False
        from photontest.account_models import AccountModelError
        try:
            account.require_position_change(symbol=leg.symbol, current_quantity=0.0,
                                            proposed_quantity=float(leg.side) * float(leg.settled))
        except AccountModelError:
            return True
        return False

    step["close_decision_row"] = parsed.close_decision_row
    step["close_inputs"] = True
    step["_close_report"] = {row: [(leg.close_event, leg.owner, leg.symbol, leg.action, leg.settled) for leg in legs]
                             for row, legs in (parsed.close_settlements or {}).items()}
    step["close_settlements"] = {row: [{"action": leg.action, "settled": leg.settled, "intended": leg.intended,
                                        "si": leg.si, "j": leg.j, "failure": leg.failure, "side": float(leg.side),
                                        "account_refused": refused(leg)} for leg in legs]
                                 for row, legs in (parsed.close_settlements or {}).items()}


def _orders_deferred_entries(entries: Mapping[int, Sequence[tuple]], strategies: Sequence[Any],
                             spec: Mapping[str, Any], data: Mapping[str, Any], core: Any) -> dict[int, list[dict[str, Any]]]:
    """[PY] step_inputs.py deferred_entries for the Rust bar loop, which adopts them as [PY] driver.py
    _apply_step_inputs does (a target owner's entry joins its slot's FIFO lots). The forms it does not rebuild refuse
    the run, each by name."""
    def refuse(what: str) -> None:
        raise RustUnsupported(f"fill_corrections: deferred entry {what}")

    if data["coarse"] is not None:
        refuse("with Daily-only (coarse) symbols")
    categories = any(row.get(key) is not None for row in (*spec["strategies"], *spec["stats_groups"])
                     for key in ("max_same_category", "max_category_exposure", "max_category_invested"))
    out: dict[int, list[dict[str, Any]]] = {}
    for row, items in entries.items():
        for si, j, quantity, entry_row, price, kind, before_bar, parts, in_gap in items:
            owner = spec["strategies"][si]
            where = f"of {strategies[si].name!r} on {data['symbols'][j]!r}"
            if "futures_margin" in owner["fields"]:
                refuse(f"{where}: an owner with FuturesMargin")
            if any(spec.get("symbol_margin") or ()) and spec["symbol_margin"][j] != 0.0 and not getattr(
                    core, "supports_orders_deferred_margin", False):
                refuse(f"{where}: a symbol with an imported futures margin requires a newer Rust core build")
            if in_gap:
                refuse(f"{where} between stored bars (its close watermarks and bars held do not survive the seed "
                       "round trip)")
            if owner.get("intraday_daily_clock"):
                refuse(f"{where} on a Daily clock over intraday bars (the seed round trip does not carry the close "
                       "it held)")
            if categories and "category" in owner["fields"] and (
                    owner.get("scheduled") or owner.get("daily") or owner.get("weekly")
                    or owner.get("clock_id") is not None):
                refuse(f"{where}: MaxSameCategory on a scheduled entry clock")
            out.setdefault(int(row), []).append({
                "owner": int(si), "symbol": int(j), "quantity": float(quantity), "entry_row": int(entry_row),
                "price": None if price is None else float(price), "kind": kind, "before_bar": bool(before_bar),
                "in_gap": bool(in_gap),
                "parts": [[int(r), float(q), None if px is None else float(px)] for r, q, px in parts]})
    return out


def _orders_seed_input(parsed: Any, strategies: Sequence[Any], spec: Mapping[str, Any], data: Mapping[str, Any],
                       core: Any) -> dict[str, Any]:
    """The seed for the Rust bar loop ([PY] step_inputs.py seed). Forms the core cannot apply with the Python meaning
    refuse the run, each naming the form; the lifecycle the core does not rebuild is refused there."""
    from photontest.engine.step_inputs import SEED_ACCOUNTING_BASIS

    def refuse(what: str) -> None:
        raise RustUnsupported(f"Rust Orders seed import: {what}")

    names = [str(st.name) for st in strategies]
    if data["coarse"] is not None:
        refuse("Daily-only (coarse) symbols")  # [PY] driver.py raises for them
    if (parsed.target_lots or parsed.prior_targets or parsed.working_orders) and not getattr(
            core, "supports_orders_targets", False):
        refuse("target lots and planner maps")  # empty maps change nothing without a target strategy
    for si, history in parsed.strategy_history.items():
        if history.get("accounting_basis") != SEED_ACCOUNTING_BASIS:
            refuse(f"strategy_history of {names[si]!r} with accounting basis {history.get('accounting_basis')!r}")
    dividends = spec.get("dividend_node") is not None
    fields = list(core.seed_values)
    positions = []
    for si, j, quantity, entry_row, price in parsed.seed:
        lifecycle = parsed.position_lifecycle.get((si, j), {})
        where = f"seed position of {names[si]!r} on {data['symbols'][j]!r}"
        for name in ("pyramid_level", "pyramid_best_px"):
            if lifecycle.get(name, 0.0) != 0.0:
                refuse(f"{where}: {name} {lifecycle[name]!r} (pyramiding)")
        if "entry_qty_price_open" in lifecycle and getattr(strategies[si], "qty_price", None) != "order_price":
            refuse(f"{where}: entry_qty_price_open without QtyPrice: OrderPrice")  # [PY] never exports one
        if lifecycle.get("dividend_accrued_open", 0.0) != 0.0 and not dividends:
            refuse(f"{where}: dividend_accrued_open in a run without dividends")
        if "futures_margin" not in spec["strategies"][si]["fields"]:
            margins = spec.get("symbol_margin") or ()
            margin = float(margins[j]) if margins else 0.0
            # [PY] driver.py rejects a captured unit without collateral (no FuturesMargin, no imported margin), and
            # rebuilds a missing one (a book adopted from the broker) from the symbol's imported margin
            if margin == 0.0 and lifecycle.get("futures_margin_unit", 0.0) != 0.0:
                refuse(f"{where}: futures_margin_unit for an owner without FuturesMargin")
            if margin != 0.0 and lifecycle.get("futures_margin_unit") is None:
                lifecycle = {**lifecycle, "futures_margin_unit": margin}
        if (lifecycle.get("entry_was_reduced", 0.0) != 0.0) != (lifecycle.get("entry_target_shares", 0.0) > 0.0):
            refuse(f"{where}: entry_was_reduced without its entry_target_shares (the core flags a nonzero normal size)")
        kind = lifecycle.get("entry_kind_open")
        positions.append([si, j, float(quantity), int(entry_row), float(price), None if kind is None else str(kind),
                          [None if lifecycle.get(name) is None else float(lifecycle[name]) for name in fields]])
    owners = sorted({si for si, st in enumerate(strategies) if not getattr(st, "is_tracker", False)}
                    | set(parsed.tracker_seed_owners))
    history = [{"owner": int(si), "equity": float(h["equity"]), "commission_paid": float(h["commission_paid"]),
                "analytic_carry": float(h["analytic_carry"]),
                "curve": [[int(row), float(value), float(net)] for row, value, net in h["equity_curve"]]}
               for si, h in parsed.strategy_history.items()]
    seed = {"row": int(parsed.seed_row), "owners": owners, "positions": positions, "history": history,
            "per_owner_equity": [[int(si), float(value)] for si, value in sorted(parsed.per_owner_equity.items())]}
    if parsed.target_lots:  # [PY] step_inputs.py: lots in the parser's order (oldest first)
        seed["target_lots"] = [[int(si), int(j), [[float(lot.quantity), float(lot.opened_bar), float(lot.execution_price),
                                                    float(lot.formula_price), float(lot.entry_commission),
                                                    float(lot.dividends)] for lot in lots]]
                               for (si, j), lots in sorted(parsed.target_lots.items())]
    for name in ("prior_targets", "working_orders"):  # None: the seed does not carry the map
        if getattr(parsed, name) is not None:
            seed[name] = [[int(si), int(j), float(q)] for (si, j), q in getattr(parsed, name).items()]
    return seed


def _reads_ops(program: Any, root: int, ops: set[str]) -> bool:
    """Whether the formula at ``root`` reads a node with one of ``ops``."""
    seen, stack = set(), [root]
    while stack:
        ident = stack.pop()
        if ident in seen:
            continue
        seen.add(ident)
        node = program.nodes[ident]
        if node.op in ops:
            return True
        stack.extend(node.args)
    return False


def _check_orders_seed(spec: Mapping[str, Any], strategies: Sequence[Any], options: Mapping[str, Any],
                       core: Any, *, daily_only: bool) -> None:
    """Seed fields the Rust export cannot produce with the Python meaning yet: refuse the Orders run."""
    from photontest.engine.options import validate_photon_options

    def refuse(field: str) -> None:
        raise RustUnsupported(f"Rust Orders seed: {field} is not exported yet")

    if not getattr(core, "supports_orders_seed_export", False):
        raise RustUnsupported("the Orders seed requires a newer Rust core build")
    if validate_photon_options(dict(options)).get("rt_fillprice_pre_fee") is False:
        refuse("fill_price with rt_fillprice_pre_fee=False")
    if any(row["order_price_explicit"] and "entry_stop" in row["fields"] and "entry_limit" in row["fields"]
           for row in spec["strategies"]):
        # [PY] a stop-limit sizes at its limit leg; the core keeps the stop of a resting one that fills as a stop
        refuse("entry_qty_price_open of a stop-limit entry with QtyPrice: OrderPrice")
    if daily_only and not validate_photon_options(dict(options)).get("rt_source_lifecycle"):
        # [PY] driver.py _previous_marks reads the fine-grid close, NaN for a Daily-only symbol (its quote is in
        # the coarse bindings): Python leaves a held one out of account_value and owner equity. Not copied.
        refuse("account_value and per_owner_equity with Daily-only symbols without rt_source_lifecycle")
    if spec.get("balance_interest") is not None and not spec["shared_cash"]:
        refuse("analytic_carry with separate-cash balance interest")


def _orders_seed(exported: Mapping[str, Any], raw: Mapping[str, Any], strategies: Sequence[Any],
                 rows: Sequence[Mapping[str, Any]], data: Mapping[str, Any], dividends: bool, collateral: bool,
                 python_trade: Callable[[Mapping[str, Any]], tuple[int, dict[str, Any]]],
                 continuation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """basis["seed"] as driver.py builds it at the completed boundary (the row before the synthetic Orders bar).

    ``continuation``: a seed input's row, resolved strategy_history and position lifecycles; each history owner
    continues from it."""
    from photontest.engine.step_inputs import SEED_ACCOUNTING_BASIS, SEED_LEVEL_BARS

    names = [str(st.name) for st in strategies]
    trackers = [bool(row["tracker"]) for row in rows]
    symbols, dates = data["symbols"], data["dates"]
    boundary = len(dates) - 1  # the synthetic row; the seed is the state at its top
    seed_positions, tracker_positions = [], []
    lots = {(si, j): items for si, j, items in exported.get("target_lots", ())}
    for si, j, signed, entry_row, entry_price, kind, values in sorted(exported["seed_positions"]):
        # [PY] dividend_accrued_open only with a nonzero dividend, futures_margin_unit only with futures collateral
        lifecycle = {name: float(value) for name, value in zip(exported["seed_fields"], values) if np.isfinite(value)
                     and (dividends or name != "dividend_accrued_open")
                     and (collateral or name != "futures_margin_unit")}
        for bar_name, row_name in SEED_LEVEL_BARS.items():  # a level's bar in place of its run row
            if row_name in lifecycle:
                set_row = int(lifecycle.pop(row_name))
                # a value without a row is still the seed input's, from before this run's history
                before = (continuation["lifecycle"].get((si, j), {}).get(bar_name)
                          if continuation and bar_name.removesuffix("_bar") in lifecycle else None)
                lifecycle[bar_name] = before if set_row < 0 else dates[set_row]
        lifecycle.update(pyramid_level=0.0, pyramid_best_px=0.0, entry_kind_open=str(kind))  # no pyramiding in Orders
        position = {"owner_key": names[si], "symbol": symbols[j], "quantity": float(signed),
                    "entry_ts": dates[entry_row], "entry_price": float(entry_price), "lifecycle": lifecycle}
        if _is_target(strategies[si]):  # [PY] driver.py: a target position's FIFO lots
            position["lots"] = [{"quantity": float(q), "entry_ts": dates[int(bar)], "entry_price": float(xpx),
                                 "formula_price": float(fpx), "entry_commission": float(comm),
                                 **({"dividends": float(div)} if div != 0.0 else {})}
                                for q, bar, xpx, fpx, comm, div in lots.get((si, j), ())]
        (tracker_positions if trackers[si] else seed_positions).append(position)
    equity_rows = np.asarray(raw["equity_curves"], dtype=np.float64)[:boundary]
    net_rows = np.asarray(raw["strategy_net_equity_curves"], dtype=np.float64)[:boundary]
    seed = {"bar": dates[boundary - 1], "positions": seed_positions, "tracker_positions": tracker_positions,
            "account_value": float(equity_rows[-1, 0]),
            "per_owner_equity": {names[si]: float(equity_rows[-1, si + 1])
                                 for si in range(len(names)) if not trackers[si]},
            "strategy_history": {}}
    if any(_is_target(st) for st in strategies):  # [PY] driver.py: the planner maps of real target owners
        for name in ("prior_targets", "working_orders"):
            seed[name] = [{"owner_key": names[si], "symbol": symbols[j], "quantity": float(quantity)}
                          for si, j, quantity in sorted(exported.get(name, ()))]

    def historical(record: Mapping[str, Any]) -> dict[str, Any]:  # [PY] driver.py historical_trade_
        _, output = python_trade(record)
        if output.get("partial"):
            output["net_pct"] = 0.0  # [PY] driver.py trade_pct_: a partial exit's piece records no return
        output["symbol"] = symbols[int(output.pop("symbol_idx"))]
        output["entry_date"], output["exit_date"] = dates[int(record["entry_date"])], dates[int(record["exit_date"])]
        return output

    def restored(record: Mapping[str, Any]) -> dict[str, Any]:  # [PY] historical_trade_ of a restored record
        output = dict(record)
        output["symbol"] = symbols[int(output.pop("symbol_idx"))]
        output["entry_date"], output["exit_date"] = dates[int(record["entry_date"])], dates[int(record["exit_date"])]
        return output

    histories = continuation["history"] if continuation else {}
    seed_row = continuation["row"] if continuation else -1
    for si, name in enumerate(names):
        closed = [record for record in raw["trades"]
                  if int(record["strategy"]) == si and int(record["exit_date"]) < boundary]
        history = histories.get(si)
        # [PY] a restored history replaces the trades closed through the seed bar and continues its facts
        kept = [record for record in closed if history is None or int(record["exit_date"]) > seed_row]
        last: dict[int, tuple[float, float, dict[str, Any]]] = {
            j: (profit, bars, restored(record)) for j, profit, bars, record in (history or {}).get("last_trades", ())}
        for record in kept:  # [PY] T.Profit keeps its older value after a non-positive entry price
            j = int(record["symbol_idx"])
            profit = last.get(j, (0.0, 0.0, None))[0]
            if record["entry_price"] > 0.0:
                size = abs(record["entry_price"] * record["shares"]) * record["point_value"]
                profit = ((record["exit_price"] / record["entry_price"] - 1.0) * record["side"]
                          + record.get("dividends", 0.0) / size)
            last[j] = (profit, float(record["bars"]), historical(record))
        curve = equity_rows[:, si + 1]
        peak, drawdown = float(rows[si]["initial_capital"]), 0
        if history is not None:
            # [PY] driver.py 21148: the restored peak and age; on the seed bar the age does not grow
            peak, drawdown = float(history["equity_peak"]), int(history["drawdown_bars"])
            if curve[seed_row] >= peak:
                peak, drawdown = float(curve[seed_row]), 0
        for value in curve[seed_row + 1:] if history is not None else curve:
            if value >= peak:
                peak, drawdown = float(value), 0
            else:
                drawdown += 1
        period = [record for record in closed if int(record["exit_date"]) == boundary - 1 and not record["partial"]]
        wins = [record for record in period if record["pnl"] > 0.0]
        losses = [record for record in period if record["pnl"] < 0.0]

        def alloc_pct(record: Mapping[str, Any]) -> float:
            basis = record["allocation_basis"]
            return record["pnl"] / basis if basis > 0.0 else 0.0

        entry = seed["strategy_history"][name] = {
            "trades": [restored(record) for record in (history or {}).get("trades", ())]
                      + [historical(record) for record in kept],
            "last_trades": [{"symbol": symbols[j], "profit": float(profit), "bars": float(bars), "record": record}
                            for j, (profit, bars, record) in sorted(last.items())],
            "equity_curve": [[dates[r], float(equity_rows[r, si + 1]), float(net_rows[r, si])]
                             for r in range(boundary)],
            "equity": float(curve[-1]), "equity_peak": peak, "drawdown_bars": drawdown,
            "commission_paid": float(exported["commission_paid"][si]),
            "analytic_carry": float(exported["analytic_carry"][si]),
            "period_entries": int(exported["period_entries"][si]),
            "period_exits": len(period), "period_wins": len(wins), "period_losses": len(losses),
            "period_win_pct": float(sum(record["net_pct"] for record in wins)),
            "period_loss_pct": float(sum(-record["net_pct"] for record in losses)),
            "period_win_pct_alloc": float(sum(alloc_pct(record) for record in wins)),
            "period_loss_pct_alloc": float(sum(-alloc_pct(record) for record in losses)),
            "accounting_basis": SEED_ACCOUNTING_BASIS,
        }
        if history is not None and seed_row == boundary - 1:
            # [PY] the seed bar's completed-period counts are the restored ones
            for key, kind in (("period_entries", int), ("period_exits", int), ("period_wins", int),
                              ("period_losses", int), ("period_win_pct", float), ("period_loss_pct", float),
                              ("period_win_pct_alloc", float), ("period_loss_pct_alloc", float)):
                if key in history:
                    entry[key] = kind(history[key])
    return seed


def _record_orders_export(capture: orders_mode.OrdersCapture, exported: Mapping[str, Any],
                          strategies: Sequence[Any], rows: Sequence[Mapping[str, Any]],
                          data: Mapping[str, Any], program: Any, pending_bar: pd.Timestamp | None,
                          close_report: Mapping[int, list] | None = None) -> None:
    from photontest.engine.step_inputs import order_key

    names = [str(st.name) for st in strategies]
    symbols, dates = data["symbols"], data["dates"]
    capture.completed_cash = exported["completed_cash"]
    # [PY] driver.py _close_phase_end: the close decision row's decisions and each settlement leg, by input ordinal
    for row, si, j, action, side, quantity, price, held, entry_row, entry_price in exported.get("close_decisions", ()):
        bar = pd.Timestamp(dates[row])
        buying = (side > 0) == (action == "entry")
        capture.close_events.append({
            "kind": "decision", "bar": bar, "owner": names[si], "symbol": symbols[j], "action": action,
            "side": "long" if side > 0 else "short", "quantity": float(quantity), "price": float(price),
            "held": float(held), "entry_ts": pd.Timestamp(dates[entry_row]), "entry_price": float(entry_price),
            "order_key": order_key(names[si], symbols[j], bar, action, "buy" if buying else "sell", "market")})
    for row, ordinal, reason in exported.get("settlements", ()):
        close_event, owner, symbol, action, settled = (close_report or {})[row][ordinal]
        capture.close_events.append({
            "kind": "settlement", "close_event": close_event, "owner": owner, "symbol": symbol,
            "bar": pd.Timestamp(dates[row]), "action": action, "settled": settled,
            "status": "applied" if reason is None else "failed", "reason": reason})
    for si, j, signed_shares, entry_row, entry_price, without_bar in exported["positions"]:
        common = {"strategy": names[si], "symbol": symbols[j], "tracker": False,
                  "side": "long" if signed_shares > 0 else "short", "quantity": abs(signed_shares)}
        capture.events.append({"action": "book", **common, "entry_ts": dates[entry_row], "entry_price": entry_price})
        if without_bar:
            capture.events.append({"action": "no_bar", **common, "order_type": "position"})
    for si, j, action, side, shares, price, boundary, synthetic, *levels in exported["events"]:
        stop, limit, attached = levels[:3] or (None, None, False)  # older market-only binaries omit these
        lifetime = levels[3] if len(levels) == 4 else None
        if action == "no_bar":
            kind = "working_entry"
        elif stop is not None and limit is not None:
            kind = "stop_limit"
        elif stop is not None:
            kind = "stop"
        elif limit is not None:
            kind = "limit"
        else:
            kind = "market"
        if action == "exit" and kind in ("stop", "limit"):
            price = stop if stop is not None else limit
        timing = {}
        if lifetime is not None:
            origin, offset = lifetime
            if boundary == "session_close":
                timing = {"decision_bar": dates[origin], "last_bar": pending_bar}
            else:
                timing = {"origin_bar": dates[origin], "expiry_offset": offset}
        capture.events.append({"strategy": names[si], "symbol": symbols[j], "action": action,
                               "side": "long" if side > 0 else "short", "tracker": False, "order_type": kind,
                               "quantity": shares, "price": price, "boundary": boundary, "synthetic": synthetic,
                               "stop_price": stop, "limit_price": limit, "attached": attached, **timing})
    for si, row in enumerate(rows):
        qty = row["fields"].get("quantity_expr")
        runtime_size = qty is not None and bool(program.flags[qty] & {"position", "portfolio"})
        unshifted = row["same_bar_open"] or (row["entry_time"] == "this_close" and not row["scheduled"])
        if row["quantity_fill_bar"] or (unshifted and (runtime_size or "qty_final" in row["fields"])):
            capture.events.append({"action": "note", "strategy": names[si],
                                   "reason": "entry size is evaluated on the fill bar"})


def _declared_timezone_source(source: Any, options: Mapping[str, Any]) -> Any:
    """Row 57(a): [PY] reads a naive source's times as wall times in the declared `timezone` option
    (source_clock resolve_source_timezone: options first; _first_observed_source_intervals localizes naive labels),
    and dates its statistics by the naive labels themselves (driver.py rt_calendar_dates), which are the localized
    index's local dates. Give the core that localized index. An aware index in another zone keeps the refusal in run
    ([PY] dates its statistics in the index's zone, its sessions in the declared one); a naive time the zone does not
    have (a clock change) keeps it too."""
    declared = options.get("timezone")
    if declared is None or not isinstance(source, pd.DataFrame) or not isinstance(source.index, pd.MultiIndex):
        return source
    dates = source.index.levels[0]
    if not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None:
        return source
    try:
        moved = dates.tz_localize(str(declared).strip(), ambiguous="raise", nonexistent="raise")
    except Exception:  # noqa: BLE001 - an unknown zone or a nonexistent/ambiguous naive time
        return source
    frame = source.copy(deep=False)
    frame.index = source.index.set_levels(moved, level=0)
    frame.attrs = dict(source.attrs)
    return frame


def _rts_capture_outputs(capture: dict, raw: Mapping[str, Any], strategies: Sequence[Any],
                         data: Mapping[str, Any]) -> None:
    """Row 4 (plan 543): the RTS report capture from the core outputs, in [PY] driver.py's shapes: `dividends`
    (rows x strategies, each posting on its row) and `positions` (the open positions at the end of the run, which
    is the final row before any flatten: spec.run refuses positions with liquidate_on_end)."""
    names = [str(st.name) for st in strategies]
    capture["strategy_names"] = names
    rows = np.asarray(raw["exposure_notional"]).shape[0]  # the core's rows: [PY] driver.py d
    if "open_books" in raw:  # with currencies: the open profit and cost in the account's money
        capture["open_books"] = raw["open_books"]
    if capture.get("dividends_requested"):
        dividends = np.zeros((rows, len(names)))
        for row, si, amount in raw["dividend_events"]:
            dividends[row, si] += amount
        capture["dividends"] = dividends
    if capture.get("positions_requested"):
        dates = list(data.get("dates", pd.DatetimeIndex(data["grid"])))
        symbols = list(data["symbols"])
        positions = []
        for (si, j, entry_row), values in zip(raw["open_positions"], raw["open_position_values"]):
            shares, price_in, side, fraction, alloc_in, price_now = values
            name = names[si]
            # [PY] a non-compounded strategy reports its native start as both allocations
            compounded = capture.get("compounded_by_strategy", {}).get(name, True)
            start = capture["native_starts"][name] if not compounded else None
            positions.append({
                "Strategy": name, "Side": int(side), "Symbol": symbols[j], "DateIn": dates[entry_row],
                "QtyIn": float(shares), "PriceIn": float(price_in), "PriceNow": float(price_now),
                "AllocIn": float(alloc_in) if compounded else float(start),
                "AllocNow": float(raw["final_allocation"][si]) if compounded else float(start),
                "_Fraction": float(fraction) if np.isfinite(fraction) else None,
            })
        for position, rate in zip(positions, raw.get("open_rates") or ()):
            position["_Rate"] = float(rate)
        capture["positions"] = positions


def run(strategies: Any, df_or_cache: Any, initial_capital: float, options: Mapping[str, Any]) -> list[dict[str, Any]]:
    import photon_rust_core

    global _CORE_CALLED
    _CORE_CALLED = True  # the core's thread pool starts with the first fingerprint or run below

    from photontest.engine.options import resolve_cache_build_options
    from photontest.engine.run import _BuildWarningCollector
    from photontest.engine.rust.lower import lower
    from photontest.engine.rust.normalize import normalize
    from photontest.learn.spec import learn_aliases

    options = dict(options)
    if str(options.get("timeframe")).strip().lower() == "daily":
        not_live("timeframe daily")  # live's price readers know the word 1d alone and take daily for bars inside the day
        options["timeframe"] = "1d"
    if isinstance(df_or_cache, pd.DataFrame) and not isinstance(df_or_cache.index, pd.MultiIndex):
        from photontest.engine.run import _normalize_df_for_cache
        from photontest.shared_cache import single_symbol_panel
        df_or_cache = single_symbol_panel(_normalize_df_for_cache(df_or_cache))  # as [PY]'s cache reads it
    localized_naive = False
    if not learn_aliases(options) and orders_mode._ACTIVE.get() is None and options.get("analysis_start") is None:
        # Row 57(a); a Learn fit, an orders step and analysis_start ([PY] compares it with the naive labels) read the
        # caller's own index: they keep the refusal
        caller_source = df_or_cache
        df_or_cache = _declared_timezone_source(df_or_cache, options)
        localized_naive = df_or_cache is not caller_source
    # Learn: the forecasts come from run.py's preparation with the arguments the Python engine would get, asked for
    # only after every refusal the glue can check before the fit (so such a run falls back and fits once). Three
    # can still come after it and fit again on Python (rare): the forecasts' own calendar check, the core's
    # ValueError and a core panic. run.py's Learn refusals come first, as the ValueError it raises: a Rust refusal
    # in between would turn them into a fallback.
    learn_names = learn_aliases(options)
    learn_call = learned = None
    if learn_names:
        # The core this run is on, for a trade target's first pass (learn.prepass.primary_trades).
        learn_call = (strategies, df_or_cache, initial_capital, {**options, "_learn_core": options.get("core")})
        _check_learn(df_or_cache, options)
    orders_capture = orders_mode._ACTIVE.get()
    step_options = {}
    seed_continuation = None
    close_report: dict = {}
    if orders_capture is not None:
        # Python callbacks belong to the loop. Rust returns data for the same capture after the run.
        options.pop("_orders_bar_sink", None)
        options.pop("_orders_entry_children", None)
        options.pop("_close_sink", None)
        step_options = {key: options.pop(key) for key in ORDERS_STEP_INPUTS if key in options}
        if "missed_open_rows" in step_options:
            # One list, as [PY] step_inputs.py reads it: an iterator is read once and an empty one means no input
            missed = step_options["missed_open_rows"] or ()
            step_options["missed_open_rows"] = [missed] if isinstance(missed, (str, pd.Timestamp)) else list(missed)
    options.pop("_corpus_actions", None)  # A test marker; the driver already sanitizes missing action cells.
    live_step = bool(options.pop("_live_step", False))  # the live cycle and its replay (photontest_live.cycle_log)
    slim_result = bool(options.pop("_slim_result", False))  # run_rts(slim_result=True)
    # Event holdings (private; script parts): each row's holdings after its close and after a dry-run next open
    # (rust_core engine::EventHoldings). The run returns early with that record, the account equity and its notes.
    event_holdings = bool(options.pop("_event_holdings", False))
    event_next = options.pop("_event_next_timestamp", None)
    # Private (photontest_live.engine_cycle._rust_library_values): the last so many strategies have the ExitRule
    # IsNaN(item); the run returns only those items' values on the last bar.
    item_row = int(options.pop("_item_row", 0))
    if event_holdings and orders_capture is not None:
        raise RustUnsupported("event holdings in an Orders run")
    if event_next is not None and not (event_holdings and isinstance(df_or_cache, pd.DataFrame)):
        raise ValueError("_event_next_timestamp needs _event_holdings and a (date, symbol) DataFrame")
    if options.get("_risk_free_rate_symbol"):
        from photontest.engine.driver_accounting import bind_risk_free_rate_symbol
        if not isinstance(df_or_cache, pd.DataFrame):
            raise ValueError("RiskFreeRateSym requires a DataFrame source; use risk_free_rate_series with a cache")
        df_or_cache, rates = bind_risk_free_rate_symbol(df_or_cache, options["_risk_free_rate_symbol"], options=options)
        options["risk_free_rate_series"] = rates
    if isinstance(df_or_cache, pd.DataFrame):
        # [PY] run.py's frame boundary: (date, symbol) level names, datetime dates, text symbols, long OHLCV names
        from photontest.engine.run import _normalize_df_for_cache
        df_or_cache = _normalize_df_for_cache(df_or_cache)
        if event_next is not None:
            # The last row's dry-run open needs a next row: the synthetic Orders bar (O = H = L = C = the last close),
            # which only a dry run reads; the record and the equity leave it out.
            event_next = pd.Timestamp(event_next)
            if event_next <= df_or_cache.index.get_level_values(0).max():
                raise ValueError(f"_event_next_timestamp {event_next} is not after the last bar")
            df_or_cache = orders_mode.append_synthetic_bar(df_or_cache, event_next)
            orders_mode._pad_option_rows(options)
    # G8: the dtypes [PY] computes in. A frame becomes a float32 cache (the lowering's default); a prebuilt cache
    # keeps its own dtypes.
    source_kinds = _cache_kinds(df_or_cache)
    # G9: feature providers run before the lowering (their outputs are input columns), as run.py runs them before
    # compiling the formulas.
    # Providers see the run options as in Python, live step inputs included (run.py passes them through).
    provider = _feature_provider_outputs(
        df_or_cache, strategies, {**options, **step_options, **({"_live_step": True} if live_step else {})})
    provider_names = tuple(provider["outputs"]) if provider else ()
    reduce_only = getattr(orders_capture, "weights_reduce_only", None)
    if reduce_only:
        # A live weights step: the decision rows each reading target owner is reduce-only on (logged flags and this
        # step's failed fold), before the target rows are built.
        from photontest.columns import target_reads

        rows = {alias.lower(): stamps for alias, stamps in reduce_only.items()}
        options["target_reduce_only"] = {
            owner: sorted({stamp for alias in names & set(rows) for stamp in rows[alias]})
            for owner, names in target_reads(strategies, options).items() if names & set(rows)}
    for hook in ("_corpus_roll", "_corpus_cash_flows"):
        if options.get(hook):
            raise RustUnsupported(f"test-hook input {hook} is not supported by the Rust core")
    from photontest.engine.rust import economics, source_cache

    source_key = source_cache.fingerprint(df_or_cache)
    validation_mode = resolve_cache_build_options(options)["validation_mode"]
    if validation_mode != "strict" and not getattr(photon_rust_core, "supports_invalid_ohlc", False):
        try:
            source_cache.reuse(df_or_cache, source_key, ("validated", "strict"),
                               lambda: _validate_source(df_or_cache, "strict"))
        except ValueError as exc:
            raise RustUnsupported(f"permissive OHLC validation requires a rebuilt Rust core: {exc}") from None
    source_warnings = _BuildWarningCollector(strict_exceptions=bool(options.get("strict_exceptions")))
    if validation_mode == "warn":
        _validate_source(df_or_cache, validation_mode, source_warnings.emit)
    else:
        source_cache.reuse(df_or_cache, source_key, ("validated", validation_mode),
                           lambda: _validate_source(df_or_cache, validation_mode))
    source = df_or_cache
    df_or_cache, inexact_float64 = economics.frame_input(df_or_cache)
    # RTS report capture (realtest_execution._rts_capture): the invested-capital book is the Rust exposure output;
    # row 4 (plan 543): the per-bar dividends and the end-of-test open positions come from the core's
    # dividend_events / open_position_values (_rts_capture_outputs). Futures-margin, free-cash and interest history are
    # not produced yet.
    capture = options.get("_rts_output_capture") if isinstance(options, Mapping) else None
    if capture and any(capture.get(key) for key in ("futures_margin_requested", "free_cash_requested",
                                                    "interest_requested")):
        raise RustUnsupported("RTS report capture of futures margin, free cash or interest is not supported yet")
    if capture and (capture.get("positions_requested") or capture.get("dividends_requested")):
        if not getattr(photon_rust_core, "supports_rts_capture", False):
            raise RustUnsupported("RTS report capture of open positions or dividends requires a rebuilt Rust core")
        if capture.get("positions_requested") and bool(options.get("liquidate_on_end", False)):
            # [PY] driver.py takes SavePositionsAs before the final-row flatten; the core keeps only the end state
            raise RustUnsupported("SavePositionsAs with EndOfTestExits: True is not supported yet")
    if "fxratio" in str([getattr(st, "__dict__", st) for st in (strategies if isinstance(strategies, (list, tuple)) else [strategies])]
                        + [options.get("data_definitions"), options.get("library")]).lower() and isinstance(df_or_cache, pd.DataFrame):
        df_or_cache = df_or_cache.assign(fxratio=1.0)  # filled below once the currencies are known; 1 without them
    norm = normalize(strategies, options, frame=df_or_cache)
    members = ("is_in_universe" in getattr(df_or_cache, "columns", ())
               and not (df_or_cache["is_in_universe"].astype("float64") > 0).all())
    if members:
        if any(str(name).lower() == "is_in_universe" for name in (*norm.library, *(norm.options.get("data_definitions") or {}))):
            raise RustUnsupported("a Library or Data item named is_in_universe beside a data column of that name is not supported yet")
        # A rule strategy enters only a symbol that is a member on its decision row, as a target opens one (target.rs
        # eligibility). [PY] also lets in one that is a member on the fill row alone: a look ahead, not followed.
        norm.strategies = [st if _is_target(st) or not str(st.entry_setup or "").strip() else
                           replace(st, entry_setup=f"({st.entry_setup}) and (is_in_universe > 0)") for st in norm.strategies]
    _check_session_risk(norm.strategies, {**norm.options, **step_options})
    if orders_capture is not None:
        _check_close_input_selector(norm.strategies, norm.options, step_options)
        _check_orders_strategies(norm.strategies, norm.options, orders_capture, photon_rust_core)
        if not getattr(photon_rust_core, "supports_orders_export", False):
            raise RustUnsupported("Orders mode requires a Rust core build with Orders export")
    collisions = _provider_collisions(provider_names, norm)
    if collisions:
        raise RustUnsupported(f"feature provider outputs {collisions} collide with a matrix run.py holds")
    learn_taken = sorted(alias for alias in learn_names if alias.lower() in {str(n).lower() for n in provider_names})
    if learn_taken:  # run.py's error once the forecasts meet the provider outputs; here before any fit
        raise ValueError(f"Learn '{learn_taken[0]}' has the name of an input or computed column; give it another name")
    _max_new_formulas(norm.strategies, norm.options)
    _max_entries_library(norm.options)
    _group_cap_formulas(norm.strategies, norm.options)
    source_tz = pd.DatetimeIndex(df_or_cache.index.levels[0]).tz if isinstance(df_or_cache, pd.DataFrame) else None
    declared_tz = norm.options.get("timezone")
    if declared_tz is not None and (source_tz is None or str(declared_tz).strip() != str(source_tz)):
        source_zone = str(source_tz) if source_tz is not None else "naive"
        raise RustUnsupported(f"option timezone={declared_tz!r} is not supported with a {source_zone!r} source index; "
                              "the explicit timezone must match the index timezone")
    _check_strategy_fields(norm.strategies)
    # run.py delays the first executable bar by the indicator warm-up for strict windows unless
    # rt_execution_warmup=False (imported RTS).
    execution_warmup = 0
    if ("start_idx" not in norm.options and norm.options.get("rt_execution_warmup", True)
            and not norm.options.get("rt_use_available_bars", norm.options.get("use_available_bars", True))):
        execution_warmup = max(_execution_warmup(norm), provider["warmup"] if provider else 0)
    texts = [str(v) for st in norm.strategies for v in vars(st).values() if isinstance(v, str)]
    texts += [text for st in norm.strategies for _, text in target_event_formulas(st)]
    texts += [str(v) for v in norm.library.values()]
    texts += [str(v.get("expression", "")) for v in dict(norm.options.get("data_definitions") or {}).values()
              if isinstance(v, Mapping)]
    used_dates = [name for name in ("__rts_startdate", "__rts_enddate") if any(name in t.lower() for t in texts)]
    if used_dates:
        # C32 (batch B): [PY] run.py binds StartDate/EndDate as parameters, the first and last admitted test date as
        # YYYYMMDD, and inlines them into the strategies
        from photontest.bar_context import build_period_selected_mask
        from photontest.engine.run import _analysis_window_kwargs, _cache_dates, _inline_strategy_parameter_scalars

        # the dates the frame uses (a sliced frame keeps unused level labels; review finding 7)
        dates = (pd.DatetimeIndex(source_cache.level_unique(df_or_cache.index, 0)).sort_values()
                 if isinstance(df_or_cache, pd.DataFrame) else pd.DatetimeIndex(_cache_dates(df_or_cache)))
        admitted = dates[build_period_selected_mask(dates, **_analysis_window_kwargs(norm.options))]
        if not len(admitted):
            raise RustUnsupported("RealTest date context has no admitted test dates (the Python engine reports it)")
        parameters = dict(norm.options.get("parameters") or {})
        for name, date in zip(("__rts_startdate", "__rts_enddate"), (admitted[0], admitted[-1])):
            if name in used_dates and name not in parameters:
                parameters[name] = int(date.strftime("%Y%m%d"))
        norm.options["parameters"] = parameters
        norm.strategies = _inline_strategy_parameter_scalars(norm.strategies, parameters)
    from photontest.engine.rust.sessions import prepare as prepare_sessions
    frame_before_sessions = df_or_cache
    sessions = prepare_sessions(df_or_cache, norm.strategies, norm.options)
    df_or_cache = sessions.frame
    source_symbols = ([str(symbol) for symbol in source_cache.level_unique(df_or_cache.index, 1)]
                      if isinstance(df_or_cache, pd.DataFrame) else [])
    norm.options = economics.instrument_options(norm.options, source_symbols)
    timeframe = str(norm.options.get("timeframe") or "1d").lower()
    if timeframe not in BAR_MS:
        raise RustUnsupported(f"timeframe {timeframe} is not supported yet")
    from photontest.data_sources.datasets import event_columns
    from photontest.engine.rust import column_inputs, daily_inputs, selector_inputs
    from photontest.engine.source_clock import resolve_source_timezone

    norm.strategies, selector_columns, selector_snapshots = selector_inputs.prepare(
        source, norm.strategies, norm.options, norm.library,
        BAR_MS[timeframe] // 60_000 if timeframe in INTRADAY else 0,
        has_other_clock=sessions.context is not None, provider=provider,
    )
    norm.strategies, norm.library, daily_columns = daily_inputs.prepare(
        source, norm.strategies, norm.library, norm.options, intraday=timeframe in INTRADAY,
        has_other_clock=sessions.context is not None,
        # run.py: the caller's frame label (a prebuilt cache has no attrs), else the caller's bar_label option
        bar_label=(getattr(source, "attrs", None) or {}).get("bar_label") or options.get("bar_label"),
        # run.py: prepare_expressions(source_timezone=...) from the one resolver, on the caller's source and options
        timezone=resolve_source_timezone(source, options)[0],
    )
    vwap_columns = _session_vwap_input(source, norm.strategies, norm.library, norm.options,
                                       has_other_clock=sessions.context is not None)
    prepared = tuple(item for item in (provider, selector_columns, daily_columns, vwap_columns) if item is not None)
    prepared_kinds = {name: _dtype_kind(np.asarray(values).dtype)
                      for item in prepared for name, values in item["outputs"].items()}
    prepared_kinds.update(dict.fromkeys(learn_names, "f64"))  # the forecasts' values arrive at the input fill below
    if norm.options.get("use_library_data_block"):
        _check_library_block_aliases(norm.library, norm.strategies, norm.options.get("data_definitions"))
    if item_row:
        _check_item_row(norm.library, timeframe)

    def lowered() -> Any:
        return lower(norm.strategies, norm.library, norm.options.get("data_definitions"),
                     norm.options.get("parameters"), timeframe, options=norm.options,
                     input_fields=tuple(str(c) for c in getattr(df_or_cache, "columns", ())) + tuple(prepared_kinds),
                     named_clocks=sessions.clock_ids,
                     scheduled=sessions.context is not None,
                     unscheduled=_unscheduled(norm, sessions, frame_before_sessions),
                     producer_plan=not item_row,  # the Library's own matrices, not a strategy's reads of them
                     first_observed=sessions.context is not None and not sessions.context.metadata.calendar,
                     source_kinds={**source_kinds, **prepared_kinds}, selectors_bound=bool(selector_snapshots),
                     event_columns=lambda: event_columns(source), members=members)

    program = lowered()
    if (columns := column_inputs.prepare(program, norm, source, sessions, timeframe)) is not None:
        prepared = (*prepared, columns)
        prepared_kinds.update({name: _dtype_kind(values.dtype) for name, values in columns["outputs"].items()})
        program = lowered()
    if program.refusals:
        raise RustUnsupported(f"lowering: {dict(program.refusals)}")
    _refuse_unrooted_failing_requests(program, source_symbols)
    if (sessions.context is not None and any(clock.startswith("named:") for clock in program.request_clocks)
            and any(plans is not None for plans in getattr(sessions.context, "strategy_symbol_plans", ()) or ())):
        # [PY] registers cross-symbol operands and reads published values on a Session whose windows differ per
        # symbol (expression_preparation register/bind_cross_symbol, symbol_plans_by_size): not mirrored, for plan
        # requests and for a Session owner's own Data reads alike
        raise RustUnsupported("producer requests on a Session whose windows differ per symbol")
    if program.gated and sessions.context is not None and not np.all(sessions.context.test_plan.decision_mask):
        # the producer plan's decision gate reads the symbol's bar only; [PY]'s also skips the test plan's
        # undecided rows
        raise RustUnsupported("a clock-prepared test-clock strategy on a test plan with undecided rows")
    if inexact_float64:
        _refuse_float64_cache_reads(program, inexact_float64)
    _refuse_window_prices_on_older_core(program)
    _refuse_position_reads(program, norm.strategies, norm.options, sessions.coarse)
    _refuse_trade_reads(program, norm.strategies, sessions.coarse, norm.options)
    _refuse_coarse_price_entries(norm.strategies, sessions.coarse, list(source_cache.level_unique(sessions.frame.index, 1)))
    if sessions.context is not None and any(node.op == "session_ohl" and not node.clock for node in program.nodes):
        raise RustUnsupported("SessionOpen/High/Low on expression strategy clocks are rejected by the Python engine")
    economics.bind_instrument_nodes(program, norm.options, source_symbols,
                                    tuple(str(column) for column in getattr(df_or_cache, "columns", ())))
    economics.bind_list_nodes(program, norm.options, source_symbols)
    from photontest.engine.rust.lower import Node
    from photontest.tf_resolve import rts_symbol_expression_value
    for ident, node in enumerate(program.nodes):
        if node.op == "rts_symbol_expr":
            values = tuple(rts_symbol_expression_value(node.attr, symbol) for symbol in source_symbols)
            program.nodes[ident] = Node("symbol_value", (), values, node.clock)
    roll_spec, roll_results = economics.roll_inputs(df_or_cache, norm.strategies, norm.options)
    roll_nodes = {"roll_cost_node": None, "roll_event_node": None}
    if roll_results.get("roll_cost_policy") == "apply":
        from photontest.engine.rust.lower import Node

        for key, name in (("roll_cost_node", "futures_roll_cost"), ("roll_event_node", "futures_roll_event_id")):
            column = name if name in df_or_cache else "FuturesRollCost" if key == "roll_cost_node" else None
            if column is not None:
                roll_nodes[key] = program.add(Node("input", (), column), set())
    min_order_nodes = None
    if norm.options.get("min_order"):
        # MinOrder: specs: the bound specs columns, read at each entry's decision row (run.check_min_order checked
        # they exist); an older core would ignore the rule.
        if not getattr(photon_rust_core, "supports_min_order", False):
            raise RustUnsupported("MinOrder: specs requires a rebuilt Rust core")
        from photontest.data_sources.datasets import MIN_ORDER_COLUMNS
        from photontest.engine.rust.lower import Node
        min_order_nodes = [program.add(Node("input", (), column), set()) for column in MIN_ORDER_COLUMNS]
    # target eligibility reads the supplied membership column at the decision row (driver.py is_in_universe), beside a
    # finite close there (KNOWN_BUGS Target-Universe-No-Close-1): a column named is_in_universe goes to the target
    # planner as an input
    universe_node = None
    if any(_is_target(st) for st in norm.strategies) and isinstance(df_or_cache, pd.DataFrame) \
            and "is_in_universe" in df_or_cache.columns:
        from photontest.engine.rust.lower import Node
        universe_node = program.add(Node("input", (), "is_in_universe"), set())
    funding_node = None
    if norm.options.get("accrue_funding") and "funding_rate" in getattr(df_or_cache, "columns", ()):
        from photontest.engine.rust.lower import Node
        funding_node = program.add(Node("input", (), "funding_rate"), set())
    elif norm.options.get("accrue_funding") and perpetual_funding_without_rates(norm.options, source_symbols):
        computed = (*norm.library, *(norm.options.get("data_definitions") or {}), *provider_names, *learn_names)
        if any(str(name).lower() == "funding_rate" for name in computed):
            # [PY] a computed matrix of that name (Library, Data, feature provider, Learn) is the one the driver reads
            raise RustUnsupported("accrue_funding with a computed funding_rate matrix is not supported yet")
        # [PY] driver.py raises the same error, after its account check: raised here, the run does not go to Python
        # to fail there
        from photontest.engine.options import validate_photon_options
        _check_account_model(norm.strategies, validate_photon_options(dict(norm.options)), source_symbols)
        raise ValueError("accrue_funding=True requires a 'funding_rate' matrix for perpetual instruments")
    # the target decisions' membership node (universe_node above, the one input; _target_spec hands it to the policy)
    action_nodes = {"dividend_node": None, "split_node": None, "universe_node": universe_node}
    policy = str(norm.options.get("corporate_action_policy") or norm.options.get("dividend_policy") or "none").strip().lower()
    if policy in {"separate_actions", "separate_cash_actions", "raw_with_separate_actions"}:
        from photontest.engine.rust.lower import Node

        columns = getattr(df_or_cache, "columns", ())
        dividend = next((name for name in ("dividend", "dividends", "Dividends", "DIV") if name in columns), None)
        for key, name in (("dividend_node", dividend), ("split_node", "split_ratio" if "split_ratio" in columns else None)):
            if name is not None:
                action_nodes[key] = program.add(Node("input", (), name), set())
    action_nodes["event_realism"] = _event_realism_nodes(
        norm.strategies, norm.options, df_or_cache, program, photon_rust_core,
        (*norm.library, *(norm.options.get("data_definitions") or {}), *provider_names, *learn_names))
    spec = portfolio_spec(
        norm.strategies, program, norm.options, initial_capital, sessions.strategy_ids,
        source_timeframe=None if sessions.context is None else sessions.context.metadata.source_timeframe,
        source_symbol_count=len(source_symbols) if sessions.context is None and source_symbols else None,
        orders_mode=orders_capture is not None,
        legacy_clocks=sessions.context is None and bool(sessions.clock_ids),
    )
    from photontest.engine.rust.lower import runtime_contract_error

    rejected = runtime_contract_error(norm.strategies, norm.library, norm.options.get("parameters"))
    if rejected:
        # The Python compiler raises it (compiler.py _assert_field_runtime_contract) and reports its own error, or
        # it reads an exit quantity's identifier outside the contract as 0 (P7-S2): the Python engine runs it.
        raise RustUnsupported(rejected)
    if sessions.frame is not frame_before_sessions:
        source_key = source_cache.fingerprint(df_or_cache)
    input_fields = tuple(sorted({node.attr for node in program.nodes if node.op == "input"} - prepared_kinds.keys()))
    wide = tuple(sorted(inexact_float64))
    data = dict(source_cache.reuse(df_or_cache, source_key, ("columnar", input_fields, wide),
                                   lambda: source_cache.frozen(columnar(df_or_cache, input_fields, wide))))
    data["coarse"] = sessions.coarse
    _check_exposure_guard_caps(norm.strategies, norm.library, norm.options, data, (*prepared_kinds, *learn_names),
                               df_or_cache, sessions.context)
    dates = pd.DatetimeIndex(data["grid"])
    source_dates = pd.DatetimeIndex(df_or_cache.index.levels[0])
    if source_dates.tz is not None:
        dates = dates.tz_localize("UTC").tz_convert(source_dates.tz)
        if localized_naive:
            dates = dates.tz_localize(None)  # row 57(a): the caller's naive wall times, as [PY]'s bar_dates
    data["dates"] = dates
    if orders_capture is not None and (not len(dates) or dates[-1] != orders_capture.timestamp):
        raise RustUnsupported("Orders mode requires the synthetic bar to be the last execution row on Rust")
    # Q5, driver.py carry_from_rows: an ending without a delisting record for its last date is held at its last
    # close (no settlement); a wholly missing bar is valued at the last valid close from row 0 with
    # rt_source_lifecycle, else from the row after such an ending (never: the row count). Its rows run on to the
    # grid's end (NaN), so runtime formulas there read missing data as in Python.
    column = {symbol: j for j, symbol in enumerate(data["symbols"])}
    if step_options.get("stale_symbols"):
        _orders_stale(step_options["stale_symbols"], norm.options, norm.strategies, data, program)
    symbol_endings = _symbol_endings(data, norm.options)
    delistings = _delistings(symbol_endings[0], data, norm.options, column)
    if delistings and not getattr(photon_rust_core, "supports_delist_price", False):
        raise RustUnsupported("instrument metadata delist_price requires a newer Rust core build")
    # a delisting with a settlement price is held at the last close until it settles on its own row
    settled = {j for _, j, _ in delistings}
    held = [e for e in symbol_endings[0] if not e["known_delisting"] or column[e["symbol"]] in settled]
    last_bar = {column[e["symbol"]]: e["last_bar"] for e in held if column[e["symbol"]] in settled}
    # a symbol stale on the newest real row has no ending and runs on to the synthetic row like a held ending
    stale_held = sorted(j for j, row in (data.get("stale_life") or {}).items() if row >= len(dates) - 1)
    extended = _extend_to_grid_end(data, sorted({column[e["symbol"]] for e in held} | set(stale_held)),
                                   (*"OHLCV", *input_fields))
    if data.get("stale"):
        _mark_stale_closes(data)
    late_lister = any(data["rows"][a] > 0 for a, b in zip(data["offsets"][:-1], data["offsets"][1:]) if b > a)
    if program.prelisting_reads and late_lister:
        # [PY]'s producer holds every grid row: a lag or window there reads a value it has before the symbol lists
        # (NoNaN, a constant, a calendar value); the core's symbol slice starts at the symbol's first bar
        raise RustUnsupported("a producer lag or window over a value that exists before a symbol lists")
    if late_lister and any(_is_target(st) for st in norm.strategies) and any(
            node.op == "fn:dense" for node in program.nodes):
        # a target formula on a symbol's partial range runs on target.rs's own whole-grid copy, which does not
        # recompute a late lister's grid view (`fn:dense`)
        raise RustUnsupported("a producer lag or window over a value that exists before a symbol lists, in target mode")
    if program.setup_before_listing and late_lister:
        raise RustUnsupported("an entry setup that can be true before a symbol lists, beside a Weekly strategy")
    folded = {str(symbol).casefold(): j for symbol, j in column.items()}
    for name in sorted(program.extern_history):
        j = folded.get(name.casefold())
        if j is None:
            continue
        a, b = int(data["offsets"][j]), int(data["offsets"][j + 1])
        rows = np.asarray(data["rows"][a:b])
        if b > a and (rows[-1] != len(data["grid"]) - 1 or rows[-1] - rows[0] + 1 != b - a
                      or not np.all(np.isfinite(np.asarray(data["C"][a:b], dtype=np.float64)))):
            # a producer Extern(Symbol, formula) on another clock whose lag or window has a value on a row the symbol
            # misses (the base clock gives nan there on both cores, RealTest guide 13158)
            raise RustUnsupported(f"a producer Extern({name}) formula reading earlier bars on another clock, with "
                                  f"{name} missing a row after its first bar")
    # Row 57(b): statistics periods, EntryDate/RTBarDate and T.DateIn/T.DateOut on a source whose dates are not UTC
    # dates read [PY]'s local calendar dates (driver.py rt_calendar_dates), sent per grid row below
    local_statistics = (any(node.op in _DAILY_STATISTICS | {"position:entrydate", "position:rtbardate"}
                            or node.op in ("trade:item", "trade:last") and node.attr in (10, 11)
                            for node in program.nodes)
                        and source_dates.tz is not None
                        and any(t.utcoffset() != pd.Timedelta(0) for t in source_cache.level_unique(df_or_cache.index, 0)))
    if sessions.context is not None:
        starts, ends = sessions.context.source_starts, sessions.context.source_ends
        data["execution_starts"], data["execution_ends"] = starts, ends
        data["t"] = pd.DatetimeIndex(starts).as_unit("ns").asi8[data["rows"]]
        data["t"] //= 1_000_000
    else:
        if extended:
            data["t"] = data["grid"][data["rows"]]
            data["t"] //= 1_000_000
        if timeframe in INTRADAY and str(norm.options.get("bar_label")).lower() in {"end", "close"}:
            data["t"] = data["t"] - BAR_MS[timeframe]
    # a strategy's symbol list restricts its candidates (the Rust spec carries it)
    spec_obj = json.loads(spec)
    if any(row["exit_limit_this_close"] for row in spec_obj["strategies"]) and not getattr(
        photon_rust_core, "supports_exit_limit_this_close", False
    ):
        raise RustUnsupported("exit_limit_time='this_close' requires a rebuilt Rust core")
    spec_obj["named_clocks"] = sessions.clocks
    spec_obj["test_period_charge_mask"] = (sessions.context.test_plan.decision_mask.tolist()
                                            if sessions.context is not None else [])
    symbol_plans = tuple(sessions.context.strategy_symbol_plans) if sessions.context is not None else ()
    for si, (row, ident) in enumerate(zip(spec_obj["strategies"], sessions.strategy_ids)):
        row["clock_id"] = ident
        if "daily_setup" in row["fields"]:
            # lowered on the unscoped Daily clock (lower.py daily_setup): [PY]'s own Daily plan when it is native
            row["daily_gate_clock"] = sessions.clock_ids.get(("", "1d"))
        row["symbol_plans"] = si < len(symbol_plans) and symbol_plans[si] is not None
        if ident is not None:
            row["scheduled"] = True
            spec_obj["clock_managed"] = True
        exit_day = row["exit_stop_day"] or row["exit_limit_day"]
        if exit_day and row["scheduled"] and not (row["daily"] or ident is not None):
            # [PY] a test-clock strategy beside a strategy clock is scheduled too: its Day level is frozen per logical
            # session (driver.py _scheduled_exit_owner_key); the core sets a test-clock level on every bar
            raise RustUnsupported(f"{norm.strategies[si].name}: a Day ExitStop/ExitLimit on the test clock beside a "
                                  "strategy clock is not supported yet")
        if exit_day and (row["daily"] or row["weekly"]):
            # A Daily or coarser clock: a session can start inside an owner period (a Weekly clock, a split Session),
            # where [PY] renews the Day level from the prior bar and the core from the period's last decision (P3-b2
            # review). On a sub-daily clock every session start is an owner-period start: the same refresh.
            raise RustUnsupported(f"{norm.strategies[si].name}: a Day ExitStop/ExitLimit on a Daily or coarser "
                                  "strategy clock is not supported yet")
        if row["scheduled"] and (row["day_order"] or exit_day) and sessions.context is not None and timeframe in INTRADAY:
            # [PY] compiler.py day_order_expiry_rows: a scheduled Day order ends with its strategy's session (its
            # local day), on a native clock too (not the clock period's expiry); row 23: a scheduled Day exit level
            # is frozen per that session (day_session_index, driver.py _scheduled_exit_owner_key), not per owner
            # period
            from photontest.order_timing import build_scheduled_window_maps
            context = sessions.context
            per_symbol = (context.strategy_symbol_windows[si]
                          if si < len(context.strategy_symbol_windows) else None)
            windows = (per_symbol or ()) or (context.strategy_windows[si] if si < len(context.strategy_windows)
                                             else context.trading_windows,)
            maps = {id(item): build_scheduled_window_maps(context.source_starts, item) for item in windows}
            first = next(iter(maps.values()))
            for part, what in ((1, "entry order"), (0, "ExitStop/ExitLimit")):
                if (row["day_order"] if part else exit_day) and any(
                        not np.array_equal(first[part], other[part]) for other in maps.values()):
                    raise RustUnsupported(f"{norm.strategies[si].name}: a Day {what} on per-symbol session windows "
                                          "is not supported yet")
            if len(first[1]) != len(data["grid"]):  # the core indexes it by grid row
                raise RuntimeError(f"day_expiry has {len(first[1])} rows for a {len(data['grid'])}-row grid")
            if row["day_order"]:
                row["day_expiry"] = first[1].tolist()
            if exit_day:
                row["day_session"] = first[0].tolist()
        if exit_day and (row["daily"] or ident is not None) and "day_session" not in row:
            raise RustUnsupported(f"{norm.strategies[si].name}: a Day ExitStop/ExitLimit on a strategy clock without "
                                  "trading windows is not supported yet")
    _group_entry_tables(spec_obj, norm.options.get("parameters") or {}, len(data["symbols"]))
    _late_group_budget_owners(spec_obj, sessions, len(data["grid"]))
    spec_obj["funding_node"] = funding_node
    if universe_node is not None:
        spec_obj["universe_node"] = universe_node
    spec_obj["min_order_nodes"] = min_order_nodes
    spec_obj["attribute_funding_per_trade"] = funding_node is not None and bool(norm.options.get("attribute_funding_per_trade"))
    # A clock-managed run evaluates test-clock strategies on Python's interval clock, where an hour missing from the
    # whole grid is a NaN bar (lookbacks across it read NaN); the core has no row there (P7-D, sweep seeds 453/617).
    # The producer plan's test-clock producer (lower.request) is the core's rows too: the same condition.
    if ((spec_obj["clock_managed"] or program.gated) and timeframe in BAR_MS and timeframe != "1d"
            and any(not (row["daily"] or row["weekly"] or row["clock_id"] is not None) for row in spec_obj["strategies"])):
        grid = np.asarray(data["grid"], dtype=np.int64)
        # [PY]'s test plan tiles each observed session with periods, so a missing hour inside a session (also one
        # across UTC midnight under a session boundary or in a local timezone) is a period without a row there
        test_plan = sessions.context.test_plan if sessions.context is not None else None
        if test_plan is not None:
            from photontest.bar_context import compute_session_ids
            day = compute_session_ids(pd.DatetimeIndex(sessions.context.source_ends) - pd.Timedelta(1, "ns"),
                                      sessions.context.metadata.session_boundary_time)
        else:
            day = grid // 86_400_000_000_000
        same_day = day[1:] == day[:-1]
        if (np.any(same_day & (np.diff(grid) != BAR_MS[timeframe] * 1_000_000))
                or (test_plan is not None and len(test_plan.scheduled_period_starts) != len(grid))):
            raise RustUnsupported("test-clock strategies beside Daily ones on a grid missing an intraday bar "
                                  "are not supported yet")
    if sessions.context is not None and not sessions.context.metadata.calendar:
        # D17/Q6: clock.rs completes an observed day at its last bar when it reaches midnight or holds the declared
        # bars per session, as [PY]'s first-observed plans (the same declaration).
        from photontest.engine.source_clock import _first_observed_session_bars

        spec_obj["day_session_bars"] = _first_observed_session_bars(sessions.context.metadata, norm.options)
    grid = np.asarray(data["grid"], dtype=np.int64)
    if timeframe in _NEW_BAR_SIZES and len(grid) and np.any((grid // 1_000_000) % BAR_MS[timeframe] != 0):
        # the core buckets bars into UTC days by their times; a 4h/8h bar crossing midnight does not tile a day
        raise RustUnsupported(f"{timeframe} bars that do not start on a multiple of {timeframe} from UTC midnight "
                              "are not supported yet")
    # C34 (batch B): a StdDev window longer than the run gives no value on both engines
    # (indicators_v2._roll_std_2d; hand cases EQUAL)
    # Daily-only coarse marks are published separately.
    spec_obj["held_close_check"] = data["coarse"] is None
    if data["coarse"] is not None and validation_mode != "strict":
        raise RustUnsupported("data_validation_mode warn/off with Daily-only coarse symbols is not supported yet")
    spec_obj["mask_invalid_prices"] = validation_mode != "strict"
    if data["coarse"] is not None and orders_capture is None:
        # [PY] driver real_eod_row (E.4): Daily event rows only trackers' symbols need can trail the last row with
        # real prices; the real strategies' end-of-data effects (liquidation, symbol end, data ended) run on that row.
        real_rows = np.flatnonzero(~np.asarray(data["coarse"].tracker_only_event_rows, dtype=bool))
        if real_rows.size:
            spec_obj["real_eod_row"] = int(real_rows[-1])
    spec_obj.update(action_nodes)
    if action_nodes["event_realism"]:
        # [PY] driver.py runtime_ambiguity_mode: event_realism's own ambiguity mode
        spec_obj["ambiguity_mode"] = str(norm.options.get("event_realism_ambiguity_mode") or "stop").strip().lower()
    spec_obj.update(roll_spec)
    spec_obj.update(roll_nodes)
    spec_obj.update(economics.instrument_spec(norm.options, data["symbols"]))
    currency, currency_notes, currency_block = economics.currency_spec(norm.options, data["symbols"], data, timeframe in INTRADAY,
                                                       getattr(frame_before_sessions, "attrs", {}).get("symbol_currency"))
    if currency and not getattr(photon_rust_core, "supports_currency", False):
        raise RustUnsupported("Settings Currency needs a newer Rust core build (rebuild the Rust core)")
    spec_obj.update(currency)
    if currency:
        if any(currency["foreign_futures"]) and any(_is_target(st) for st in norm.strategies):
            raise ValueError("Futures in another currency than the account's are not supported in a strategy of target weights yet")
        currency_notes += economics.several_markets_notes(norm.strategies, norm.options, currency_block["symbols"])
    if "fxratio" in data and currency:  # what a rule may see: the rate of the row before
        rates, owner = np.asarray(currency["rates"]), np.repeat(currency["rate_of"], np.diff(data["offsets"]))
        data["fxratio"] = rates[owner, np.asarray(data["rows"])]
    spec_obj["native_futures_cash"] |= any("futures_margin" in row["fields"] for row in spec_obj["strategies"])
    if (spec_obj["native_futures_cash"] and not spec_obj["shared_cash"]
            and any(group.get("min_free_cash") is not None for group in spec_obj["stats_groups"])):
        # [PY] _native_futures_free_cash over the members' collateral and capital (driver.py _recompute_stats_group_caps)
        raise RustUnsupported("StatsGroup MinFreeCash with separate strategy cash and futures collateral is not "
                              "supported yet")
    if not getattr(photon_rust_core, "supports_min_free_cash_forms", False) and (
            (spec_obj["min_free_cash"] > 0.0
             and any(row["max_pyramid"] and not row["tracker"] for row in spec_obj["strategies"]))
            or any(group.get("min_free_cash") is not None and (not spec_obj["shared_cash"] or any(
                spec_obj["strategies"][m]["tracker"] for m in group["members"])) for group in spec_obj["stats_groups"])):
        # an older core ignores the account floor on a pyramid add, pools the account cash for separate strategy
        # cash and drops a tracker member's working orders from the group's free cash
        raise RustUnsupported("MinFreeCash on pyramid adds or a separate-cash or tracker StatsGroup pool needs a "
                              "newer Rust core build (rebuild the Rust core)")
    if (not getattr(photon_rust_core, "supports_max_new_invested", False)
            and any(group.get("max_new_invested") is not None for group in spec_obj["stats_groups"])):
        raise RustUnsupported("StatsGroup MaxNewInv needs a newer Rust core build (rebuild the Rust core)")
    if not spec_obj["realtest"] and (any(spec_obj["symbol_margin"]) or any(
            "futures_margin" in row["fields"] for row in spec_obj["strategies"])):
        raise ValueError("FuturesMargin collateral requires selector_mode='realtest'")
    from photontest.engine.options import validate_photon_options

    resolved = validate_photon_options(dict(norm.options))
    spec_obj.update(economics.maintenance_spec(resolved))
    account = _check_account_model(norm.strategies, resolved, data["symbols"])
    if account is not None and not account.model.supports_leverage and "crypto_spot" in account.model.asset_classes:
        # W4.5 sound (KNOWN_BUGS Review-A-4): a crypto spot account never buys past its cash; [PY] lets
        # allow_negative_free_cash, or capital sizing's buying power, buy on credit there. A cash equities account keeps
        # [PY]'s rules (RTS imports put futures and margin fixtures under it)
        spec_obj["allow_negative_free_cash"] = False
        spec_obj["cash_only"] = True
    adjustment = str(resolved.get("adjustment_policy") or "unspecified").lower()
    if action_nodes["dividend_node"] is not None:
        dividends = data[program.nodes[action_nodes["dividend_node"]].attr]
        if not np.any(np.isfinite(dividends) & (dividends != 0.0)):
            spec_obj["dividend_node"] = None  # Python omits trade dividend fields when the entire matrix is zero.
    if action_nodes["split_node"] is not None:
        split = data["split_ratio"]
        split = np.where(np.isnan(split), 1.0, split)
        if np.any(~np.isfinite(split) | (split < 0.0)):
            raise ValueError("split ratios must be finite and non-negative (0 and 1 mean no split)")
        if adjustment == "split_adjusted" and np.any(split != 1.0):
            raise ValueError("separate split processing cannot be combined with a price basis that already includes splits")
        if np.any((split != 1.0) & (split != 0.0)):
            for strategy, row in zip(norm.strategies, spec_obj["strategies"]):
                # a target formula reads its decision row's units (target.rs, RUST_CORE_SEMANTICS 10.z)
                if not _is_target(strategy):
                    _check_split_unit_reads(strategy, program, row["fields"])
    # driver.py:3920-3937 uses execution ends on managed clocks, otherwise the legacy option's labels.
    # The source's inherited label still determines the physical timestamps sent to Rust.
    spec_obj["statistics_time_offset_ms"] = (BAR_MS[timeframe] if timeframe in INTRADAY and (spec_obj["clock_managed"]
        or str(norm.options.get("bar_label")).lower() in {"end", "close"}
        or str(options.get("bar_label")).lower() == "start") else 0)
    spec_obj["statistics_dates"] = []
    if local_statistics:
        # [PY] driver.py rt_calendar_dates: with a clock context the execution bar ends (run.py execution_bar_ends),
        # else the labels (start labels moved to the bar's end on intraday bars, the core's grid time plus
        # statistics_time_offset_ms), each normalized in its own zone (the labels: the source's)
        if sessions.context is not None:
            if len(sessions.context.source_ends) != len(data["grid"]):
                raise RustUnsupported("RealTest statistics on non-UTC calendar dates with execution ends off the grid "
                                      "are not supported yet")
            local = pd.DatetimeIndex(sessions.context.source_ends)
        else:
            grid_ms = np.zeros(len(data["grid"]), dtype=np.int64)  # each row's bar start, the core's grid_ms
            grid_ms[np.asarray(data["rows"])] = np.asarray(data["t"], dtype=np.int64)
            local = pd.to_datetime(grid_ms + spec_obj["statistics_time_offset_ms"], unit="ms",
                                   utc=True).tz_convert(source_dates.tz)
        spec_obj["statistics_dates"] = (local.year * 10000 + local.month * 100 + local.day).astype(np.float64).tolist()
    if sessions.context is not None and not local_statistics and any(
            (node.op in ("trade:item", "trade:last") and node.attr in (10, 11))
            or (timeframe in INTRADAY and node.op in ("portfolio:rtnumber", "portfolio:rtwinamt",
                                                      "position:entrydate", "position:rtbardate"))
            for node in program.nodes):
        # row 44 (and the intraday day count of S.Number, S.WinAmt, EntryDate and RTBarDate, row 70(a)): the core
        # dates a row by the UTC day of its start plus the bar size, [PY] (driver.py rt_calendar_dates) by the local
        # date of the session bar's own end (a shortened last bar of a session; a timezone declared in metadata only).
        # Row 57(b): with local statistics dates sent above the core reads those instead.
        ends = pd.DatetimeIndex(sessions.context.source_ends)
        ends_ms = (ends.tz_localize(None) if ends.tz is not None else ends).as_unit("ns").asi8[data["rows"]] // 1_000_000
        if np.any((data["t"] + spec_obj["statistics_time_offset_ms"]) // _DAY_MS != ends_ms // _DAY_MS):
            raise RustUnsupported("T.DateIn/T.DateOut, S.Number, S.WinAmt, EntryDate or RTBarDate on a session clock "
                                  "with a bar ending on another day than its start plus the bar size")
    for row, keep, strategy in zip(spec_obj["strategies"], program.prev_exit_keep, norm.strategies):
        row["prev_exit_keep"] = list(keep)
        _refuse_clock_formula_row_reads(strategy, row, program, timeframe)
    for row, strategy in zip(spec_obj["strategies"], norm.strategies):
        listed = getattr(strategy, "symbols", None)
        row["symbols"] = sorted(str(x) for x in listed) if listed else sessions.default_execution_symbols
    if (spec_obj["include_refused_entries"] and not spec_obj["realtest"]
            and any(row["max_per_turn"] < 1_000_000 for row in spec_obj["strategies"])
            and not getattr(photon_rust_core, "supports_max_per_turn_reports", False)):
        raise RustUnsupported("refused-entry reports of the sequential MaxPerTurn trim need a newer Rust core build")
    rebalance, rebalance_warnings = _rebalance_spec(norm.strategies, norm.options, spec_obj, data, photon_rust_core)
    if rebalance is not None:
        if orders_capture is not None:
            raise RustUnsupported("Orders mode does not support: rebalance")
        spec_obj["rebalance"] = rebalance
    from photontest.engine.run import derive_start_idx

    start_row = int(norm.options.get("start_idx", derive_start_idx(
        pd.DatetimeIndex(data["grid"]), analysis_start=norm.options.get("analysis_start"),
        max_lookback=execution_warmup)))
    dates, lifecycle = data["dates"], bool(resolved.get("rt_source_lifecycle", False))
    pending_bar = None
    close_form = norm.options.get("flatten_exit") == "session_close"
    if close_form and not getattr(photon_rust_core, "supports_flatten_session_close", False):
        raise RustUnsupported("flatten_exit='session_close' requires a rebuilt Rust core")
    if close_form or any(row["exit_time"] == "session_close" for row in spec_obj["strategies"]):
        if not getattr(photon_rust_core, "supports_session_risk", False):  # the wheel that brought routes and prints
            raise RustUnsupported("exit_time='session_close' requires a rebuilt Rust core")
        from photontest.engine.orders_mode import session_close_ranges

        real_dates = dates[:-1] if orders_capture is not None else dates
        session_ids = _intraday_sessions(norm.options, real_dates, frame_before_sessions)
        clock_options = {
            **norm.options, "bar_label": norm.options.get("bar_label")
            or (getattr(frame_before_sessions, "attrs", None) or {}).get("bar_label"),
        }
        ranges, pending_bar, routes = session_close_ranges(
            real_dates, session_ids, clock_options, orders=orders_capture is not None,
        )
        spec_obj["session_close_ranges"] = [
            (first, stop, pending_bar is None or stop != len(real_dates)) for first, stop in ranges
        ]
        spec_obj["session_close_pending"] = pending_bar is not None
        spec_obj["session_close_routes"] = routes.tolist()
        spec_obj["session_close_prints"] = _session_close_prints(df_or_cache, data, source_kinds.get("close_auction"))
    _session_risk_spec(spec_obj, norm.options, dates, frame_before_sessions, photon_rust_core)
    data["flatten_rows"] = spec_obj.get("flatten_rows") or ()
    if close_form:
        from photontest.engine.session_risk import check_flatten_close_routes

        check_flatten_close_routes(np.asarray(spec_obj["flatten_rows"]), spec_obj["session_close_routes"], dates,
                                   norm.options["flatten_bars_before_close"])
        spec_obj["flatten_session_close"] = data["flatten_close"] = True
    carry_from = np.full(len(data["symbols"]), 0 if lifecycle else len(dates), dtype=np.int64)
    gaps = [] if lifecycle else _data_gaps(data)
    if not lifecycle:
        for ending in held:
            carry_from[column[ending["symbol"]]] = ending["last_bar"] + 1
        for first, j, _ in gaps:  # G4: from a symbol's first gap too
            carry_from[j] = min(carry_from[j], first)
    spec_obj.update({"start_row": start_row,
                     **_interest_spec(resolved, dates, start_row, data["coarse"]),
                     "carry_from": carry_from.tolist(),
                     "held_endings": sorted({column[e["symbol"]] for e in held} | set(stale_held)),
                     "data_gaps": gaps, "session_ids": _day_order_sessions(spec_obj, norm.options, dates,
                                                                           frame_before_sessions),
                     # past its last bar a settling delisting waits for its own row, not the 5-session close
                     "stale_closes": [item for item in _stale_closes(data, norm.options, frame_before_sessions)
                                      if item[0] <= last_bar.get(item[1], item[0])],
                     "delistings": delistings,
                     **_pnl_spec(norm.options, dates, timeframe, frame_before_sessions, start_row)})
    spec_obj["owner_flows"] = _owner_flows(norm.strategies, program, dates, start_row, orders_capture is not None)
    spec_obj["event_holdings"] = event_holdings
    spec_obj["item_row"] = _item_row_nodes(program, spec_obj["strategies"], item_row)
    for row in spec_obj["strategies"] if event_holdings else ():
        # W6: an order whose decision or size reads the bar it fills on is decided after the next open's decision
        # time (Orders mode's determined=False): the next-open intent cannot hold it.
        if row["same_bar_open"] and not row["scheduled"] and not row["tracker"]:
            raise RustUnsupported(f"event holdings: {row['name']} decides its open entries on the open bar itself "
                                  "(use_prev_bar_for_entries=False), after the decision time")
        if row["quantity_fill_bar"] and not row["tracker"]:
            raise RustUnsupported(f"event holdings: {row['name']} sizes its entries on the fill bar "
                                  "(entry_quantity_expr_timing='fill_bar'), after the decision time")
    if orders_capture is not None:
        # W18: a restored Orders seed has no entry decision bar or fill memory
        for op, label in (("fn:atentry", "AtEntry"), ("position:barssinceentry", "BarsSinceEntry"),
                          ("position:barssinceexit", "BarsSinceExit")):
            if any(node.op == op for node in program.nodes):
                raise RustUnsupported(f"{label} in Orders mode (a restored position has no entry decision bar or "
                                      "fill memory)")
        spec_obj["orders_mode"] = True
        if orders_capture.price_entry_children:
            _check_entry_children(norm.strategies, spec_obj["strategies"], program, resolved)
            spec_obj["orders_entry_children"] = True
        spec_obj["stale_closes"] = [item for item in spec_obj["stale_closes"] if item[0] < len(dates) - 1]
        spec_obj["delistings"] = [item for item in spec_obj["delistings"] if item[0] < len(dates) - 1]
        if step_options:
            step_spec, seed_continuation = _orders_step_spec(step_options, norm.options, norm.strategies, spec_obj,
                                                             data, photon_rust_core)
            if step_spec is not None:
                close_report = step_spec.pop("_close_report", {})
                if currency:
                    raise ValueError("Settings Currency cannot start from restored holdings: their exchange rates are not known")
                spec_obj["orders_step_inputs"] = step_spec
    _target_spec(norm.strategies, program, norm.options, resolved, spec_obj, data, frame_before_sessions, photon_rust_core,
                 legacy_clocks=sessions.context is None and bool(sessions.clock_ids))
    if orders_capture is not None:
        # A Quantity reading the position or portfolio runs: [PY] sizes an ordinary entry again after its fill
        # (_fill_one_entry) on the new book, which sets only the trade's `reduced` / `target_shares` labels, so the
        # cores may label such a trade differently; orders, positions and accounting do not depend on it.
        _check_orders_seed(spec_obj, norm.strategies, norm.options, photon_rust_core,
                           daily_only=data["coarse"] is not None)
    _check_price_orders(spec_obj, data, photon_rust_core)
    if any(row["max_pyramid"] and any(name in row["fields"] for name in ("exit_qty", "exit_stop_qty", "exit_limit_qty"))
           for row in spec_obj["strategies"]) and not getattr(photon_rust_core, "supports_volume_caps", False):
        raise RustUnsupported("pyramiding with partial exits needs a newer Rust core build")
    _check_volume_caps(spec_obj, data, photon_rust_core, resolved)
    if any(group.get("max_fill_exposure") is not None for group in spec_obj["stats_groups"]) \
            and not getattr(photon_rust_core, "supports_fill_caps", False):
        raise RustUnsupported("StatsGroup MaxFillExp needs a newer Rust core build (rebuild the Rust core)")
    _check_sqrt_impact(spec_obj, data, photon_rust_core, norm.strategies)
    if spec_obj.get("runtime_scores") and not getattr(photon_rust_core, "supports_runtime_scores", False):
        # an older core ranks a runtime StrategyScore statically and reads an EntryScore's book as 0
        raise RustUnsupported("runtime StrategyScore/EntryScore/SetupScore need a newer Rust core build (rebuild the "
                              "Rust core)")
    from photontest.engine.rust.sessions import calendar_columns, supplied_input_columns
    extra_columns = calendar_columns(program, data, norm.options, sessions)
    if sessions.producers:
        # [PY] expression_preparation (the parent MA refusal next to _supplied_daily_context): an MA on the supplied
        # Daily clock whose last period is incomplete raises there; leave that run to [PY]'s error (any MA on that
        # clock, a superset of [PY]'s current-read test).
        if not bool(norm.options.get("rt_library_use_available_bars", norm.options.get("use_available_bars", False))):
            for k in sessions.producers:
                plans = sessions.clocks[k]
                if (any(plan["complete"] and not plan["complete"][-1] for plan in plans)
                        and any(node.clock == f"named:{k}" and node.op in ("fn:ma", "fn:rt_ma")
                                for node in program.nodes)):
                    raise RustUnsupported("Native RealTest Daily parent MA warmup is unsettled and terminal session "
                                          "completion is unproven (the Python engine refuses this run)")
        extra_columns.update(supplied_input_columns(program, sessions))
    for item in prepared:  # the non-Learn outputs: their calendar refusal comes before any Learn fit
        for name in item["outputs"]:
            data[name] = _prepared_column(item, name, data)
    # Free dense (D, N) prepared matrices as soon as their long slices are in `data`.
    item = None
    has_provider = bool(provider)
    if orders_capture is None:
        provider = None
    prepared = ()
    columns = None
    daily_columns = None
    selector_columns = None
    vwap_columns = None
    spec = None
    grid_starts = np.zeros(len(data["grid"]), dtype=np.int64)  # each grid row's bar start (the core's `t`)
    grid_starts[np.asarray(data["rows"])] = np.asarray(data["t"], dtype=np.int64)
    daily_periods = None
    if any(node.op == "dvf" for node in program.nodes):
        from photontest.engine.rust.sessions import daily_periods as native_daily_periods
        valid = np.zeros((len(data["grid"]), len(data["symbols"])), dtype=bool)
        for col, (a, b) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
            valid[data["rows"][a:b], col] = np.logical_and.reduce([np.isfinite(data[f][a:b]) for f in "OHLCV"])
        daily_periods = native_daily_periods(sessions) if sessions.context is not None else None
        extra_columns.update(prepare_static_inputs(program, pd.DatetimeIndex(data["grid"]), data["symbols"], valid,
                                              base_timeframe=timeframe, starts_ms=grid_starts,
                                              daily_periods=daily_periods,
                                              data_definitions=norm.options.get("data_definitions"),
                                              reuse=lambda item, build: source_cache.reuse(
                                                  df_or_cache, source_key, item, build)))
        del valid
    if program.prelisting_dvf:
        firsts = [int(data["rows"][a]) if b > a else len(data["grid"])
                  for a, b in zip(data["offsets"][:-1], data["offsets"][1:])]
        for ident, columns in extra_columns.items():
            if program.nodes[ident].op != "dvf":
                continue
            starts = firsts
            if daily_periods is not None and program.nodes[ident].clock == f"named:{daily_periods[0]}":
                owner = np.append(daily_periods[2], len(daily_periods[1]))
                starts = [int(owner[first]) if owner[first] >= 0 else len(daily_periods[1]) for first in firsts]
            elif columns.shape[1] != len(data["grid"]):  # a Daily column over intraday rows: the day of the first bar
                days = pd.DatetimeIndex(pd.to_datetime(bar_days(grid_starts, BAR_MS.get(timeframe, _DAY_MS)), unit="ms"))
                unique_days = days.unique()
                if columns.shape[1] != len(unique_days):
                    raise RustUnsupported("a producer lag or window over Data value file values on a coarser clock")
                day_of_row = np.append(unique_days.get_indexer(days), len(unique_days))
                starts = day_of_row[firsts]
            if any(np.isfinite(columns[j, :first]).any() for j, first in enumerate(starts)):
                # a producer lag or window reads the file's values before the symbol lists ([PY]'s producer holds
                # them; the core's symbol slice starts at its first bar)
                raise RustUnsupported("a producer lag or window over Data value file values before a symbol lists")
    # The engine's long input omits leading/trailing rows for each symbol: a base-clock DVF goes in that layout.
    base_dvf_ids = [ident for ident in extra_columns
                    if program.nodes[ident].op == "dvf" and not program.nodes[ident].clock]
    if base_dvf_ids:
        owner = np.repeat(np.arange(len(data["symbols"]), dtype=np.int32), np.diff(data["offsets"]))
        for ident in base_dvf_ids:
            columns = extra_columns[ident]
            extra_columns[ident] = np.ascontiguousarray(columns[owner, data["rows"]], dtype=np.float64)
        del owner
    learned_notes: list[str] = []
    learned_report = None
    if learn_names:
        # Every refusal the glue checks has passed: run.py's preparation fits and returns the forecasts (one code
        # path for both cores), dense on its dates and symbols like a provider's outputs.
        from photontest.engine import run as run_module

        learned = run_module._run_backtest_scheduled(*learn_call, learn_only=True)
        for name in learned["outputs"]:
            data[name] = _prepared_column(learned, name, data)
        learned_notes = list(learned["notes"])
        learned_report = learned.get("report")
        del learned
    for ident, node in enumerate(program.nodes):
        if node.op == "input":
            extra_columns[ident] = data[node.attr]
    if slim_result:
        spec_obj["trade_columns"] = True  # the trades as arrays, not one dict each
    try:
        raw = photon_rust_core.run_backtest(
            program.to_json(), json.dumps(spec_obj), data["offsets"], data["rows"], len(data["grid"]), data["t"],
            data["O"], data["H"], data["L"], data["C"], data["V"], BAR_MS[timeframe],
            symbol_names=data["symbols"], extra_columns=extra_columns)
    except ValueError as exc:  # the core refuses what it does not implement
        raise RustUnsupported(str(exc)) from None
    except BaseException as exc:
        # A Rust panic reaches Python as pyo3's PanicException, a BaseException: it would skip the fallback and
        # kill a pool worker (multiprocessing catches only Exception). Make it a refusal with the reason.
        if type(exc).__name__ != "PanicException":
            raise
        raise RustUnsupported(f"Rust core internal error (a bug): {exc}") from None
    finally:
        extra_columns.clear()
    if orders_capture is not None:
        starts = list(data.get("dates", pd.DatetimeIndex(data["grid"])))
        managed = [row["scheduled"] and sessions.context is not None for row in spec_obj["strategies"]]
        roll_attribution = _roll_attribution(norm.strategies, norm.options, roll_results.get("_trade_matrices"))
        seed = _orders_seed(raw["orders_export"], raw, norm.strategies, spec_obj["strategies"], data,
                            spec_obj.get("dividend_node") is not None,
                            any(spec_obj.get("symbol_margin") or ())
                            or any("futures_margin" in row["fields"] for row in spec_obj["strategies"]),
                            lambda record: _python_trade(
                                dict(record), norm.strategies, data, norm.options, managed, BAR_MS[timeframe], starts,
                                roll_attribution), seed_continuation)
        _record_orders_export(orders_capture, raw["orders_export"], norm.strategies, spec_obj["strategies"],
                              data, program, pending_bar, close_report)
        orders_capture.seed = seed
        if provider:
            orders_mode.record_feature_values(provider["dates"], provider["symbols"], provider["outputs"])
    raw.update(roll_results)
    if currency:  # the account's money for one point of each symbol at the end
        raw["_money_now"] = np.asarray([point * currency["rates"][k][-1] for point, k in zip(spec_obj["point_values"], currency["rate_of"])])
    if seed_continuation is not None:
        raw["_seed_continuation"] = seed_continuation
    # [PY] runs a runtime exit stop, limit or rule that FlatExpr cannot hold with eval_scalar, which skips a
    # non-finite value without the warning (lower.exit_level_on_ast)
    silent = {(si, kind) for si, flags in enumerate(program.silent_levels) for kind, on in zip((5, 6, 0), flags) if on}
    raw["runtime_warnings"] = [w for w in raw.get("runtime_warnings") or () if (w[0], w[4]) not in silent]
    maintenance_enabled = spec_obj["futures_margin"] > 0 or spec_obj["maintenance_action_mode"] != "warn_only"
    raw["owner_flows"] = spec_obj["owner_flows"]
    raw["maintenance_decisions"] = economics.maintenance_results(raw.get("maintenance_decisions")) if maintenance_enabled else None
    # Use the same clock contract as the engine for execution-source timestamps.
    # Row 37: [PY]'s legacy Weekly/Monthly clocks of a Daily test (no clock context) are not clock-managed there:
    # no execution timestamps
    managed = [row["scheduled"] and sessions.context is not None for row in spec_obj["strategies"]]
    from photontest.engine.rust.sessions import clock_warnings, shadow_warnings
    from photontest.columns import full_history_notes
    from photontest.engine.run import _causal_check_off_notes
    from photontest.feature_providers import normalize_feature_provider_specs
    group_notes: list[dict[str, Any]] = []
    _stats_groups(norm.strategies, norm.options, group_notes)  # compiler.py's membership warnings, after Learn
    # run.py emits the causal_check_off line after its clock and shadow lines, then the Learn notes, then the endings
    warnings = (clock_warnings(df_or_cache, norm.strategies, resolved, sessions.context)
                + shadow_warnings(df_or_cache, norm.strategies, norm.options)
                + (_causal_check_off_notes(normalize_feature_provider_specs(options), live=live_step) if has_provider
                   else [])
                + (full_history_notes(normalize_feature_provider_specs(options)) if has_provider else [])
                + (_slot_notes(normalize_feature_provider_specs(options)) if has_provider and not live_step else [])
                + (_split_weights_notes(normalize_feature_provider_specs(options), data)
                   if has_provider and action_nodes["split_node"] is not None else [])
                + learned_notes + group_notes  # compiler.py's, then driver.py's rebalance parse, before the endings
                + rebalance_warnings)
    events = [str(st.name) for st in norm.strategies if getattr(st, "target_events", None) is not None]
    if events:
        # W6: a backtest's close event decides on the bar's final close, a research approximation of the forming bar
        events = [str(st.name) for st in norm.strategies
                  if str(st.name) in events and not getattr(st, "is_tracker", False)] or events
        warnings.append({"stage": "info", "handler": "target_events_final_close", "exception_type": "Info",
                         "fallback_action": "approximation",
                         "message": (", ".join(f"'{name}'" for name in events) + ": this backtest decides on each bar's "
                                     "final close. What it trades at the close fills at that same close, what it trades at "
                                     "the open at the next open. Live decides its trades at the close a little earlier, on "
                                     "the unfinished bar")})
    if orders_capture is None and not event_holdings:
        if events or has_provider:
            warnings += _asked_weights_notes(norm.strategies, raw, data, resolved,
                                             normalize_feature_provider_specs(options) if has_provider else ())
        warnings += _dollar_cap_notes(norm.strategies, initial_capital, resolved)
        warnings += [{"stage": "info", "handler": "data_notice", "exception_type": "Info", "fallback_action": "none",
                      "message": note} for note in currency_notes]
        if has_provider:
            warnings += _vol_target_notes(normalize_feature_provider_specs(options), data)
    is_multi = isinstance(strategies, (list, tuple)) and len(strategies) > 1
    if item_row:
        return {"item_row": {"symbols": [str(symbol) for symbol in data["symbols"]], "values": raw["item_row"]}}
    if event_holdings:
        # A model run (a script part): no trades, curves or statistics are built. Rows: the grid, without the
        # synthetic row when _event_next_timestamp added one (its dry-run open is the last real row's `open`).
        rows = len(data["grid"]) - (event_next is not None)
        dates = pd.DatetimeIndex(data.get("dates", pd.DatetimeIndex(data["grid"])))[:rows]
        return {"event_holdings": {"close": raw["event_close"][:rows], "open": raw["event_open"][:rows],
                                   "dry_rows": raw["event_dry_rows"], "dates": dates, "symbols": list(data["symbols"]),
                                   "trades": len(raw.get("trades") or ())},
                "equity": np.asarray(raw["equity_curves"], dtype=float)[:rows, 0], "bar_dates": dates,
                "engine_warnings": warnings, "runtime_warnings": list(raw.get("runtime_warnings") or ())}
    if orders_capture is not None and live_step:
        # A live step or its replay (run option _live_step, set only by the live cycle): the capture holds the orders,
        # book and seed; the result keeps what the live cycle reads, without the trades, curves, statistics, target
        # payload and timeframe contract. Every other run returns the full result.
        portfolio = is_multi or bool(norm.options.get("return_portfolio"))
        row = _slim_step_result(raw, norm.strategies, data, norm.options, warnings, source_warnings.details,
                                symbol_endings, portfolio)
        if norm.options.get("include_refused_entries"):  # a live preview asks; an event never does
            _attach_refused_entries([row], raw["refused_entries"], raw["refused_entries_omitted"], norm.strategies, data,
                                    norm.options)
        return [row] if portfolio else row
    if slim_result:
        _result_warnings(raw, norm.strategies, data, norm.options, warnings, source_warnings.details,
                         *symbol_endings)  # for what it refuses, such as a cost that nothing charges
        return _slim_results(raw, norm.strategies, data, initial_capital, norm.options,
                             start_row if norm.options.get("analysis_start") else 0)
    # The result records are millions of small dicts on a long run: the cyclic collector would rescan the growing
    # heap many times while they are built, and none of them form cycles. Paused for the assembly only.
    collecting = gc.isenabled()
    gc.disable()
    try:
        results = assemble(raw, norm.strategies, data, initial_capital, norm.options, managed, BAR_MS[timeframe],
                           warnings, selector_snapshots=selector_snapshots, source_warnings=source_warnings.details,
                           symbol_endings=symbol_endings,
                           include_portfolio_records=is_multi or bool(norm.options.get("return_portfolio")))
    finally:
        if collecting:
            gc.enable()
    if norm.options.get("include_pnl_attribution"):
        _attach_pnl_attribution(results, raw, norm.strategies, data, norm.options, initial_capital,
                                spec_obj)
    if capture and capture.get("investment_requested"):
        capture["investment"] = np.asarray(raw["exposure_notional"], dtype=float)
    if capture:
        _rts_capture_outputs(capture, raw, norm.strategies, data)
    from photontest.engine.run import _attach_timeframe_result_contract
    from photontest.timeframe import make_timeframe_config

    prev_timing = ("previous_completed_bar" if bool(norm.options.get("use_prev_bar_for_entries", True))
                   else "current_bar")
    cfg = make_timeframe_config(timeframe=timeframe, market=str(norm.options.get("market", "equity")),
                                bars_per_session=norm.options.get("bars_per_session"),
                                trading_days_per_year=int(norm.options.get("trading_days_per_year", 252)))
    _attach_timeframe_result_contract(results, timeframe_config=cfg, bar_dates=dates, rts_capture=capture,
                                     output_start_idx=start_row if norm.options.get("analysis_start") else 0,
                                     market=str(norm.options.get("market", "equity")),
                                     session_boundary_time=norm.options.get("session_boundary_time"),
                                     calendar=norm.options.get("calendar"),
                                     session_bar_label=norm.options.get("bar_label"),
                                     bar_offset_minutes=norm.options.get("bar_offset_minutes"),
                                     capital_factor=norm.options.get("capital_factor"),
                                     fixed_sizing_capital=norm.options.get("fixed_sizing_capital"),
                                     bar_label=str(norm.options.get("bar_label", "close")),
                                     # Same timing contract as the Python engine (engine/run.py).
                                     signal_timing=prev_timing, decision_timing=prev_timing,
                                     order_timing=str(norm.options.get("order_timing", "candidate_bar")),
                                     fill_timing=str(norm.options.get(
                                         "fill_timing", "next_bar_open_or_intrabar_order_touch")))
    # Execution-source provenance, as engine/run.py publishes it (primary rows or supplied coarse Daily rows).
    source_symbols = (getattr(df_or_cache, "attrs", None) or {}).get("source_symbols")
    coarse = data.get("coarse")
    coarse_names = ({data["symbols"][int(j)] for j in coarse.symbol_indices} if coarse is not None else set())
    execution_sources = {
        "declared_primary_source_membership": [str(x) for x in source_symbols]
        if isinstance(source_symbols, (list, tuple, set)) else [],
        "symbols": {symbol: ({"timeframe": "1d", "source": "tf_data.1d", "open_close_timing": "known_session_boundary",
                              "range_timing": "modeled_first_eligible_fine_event"} if symbol in coarse_names
                             else {"timeframe": str(norm.options.get("timeframe") or timeframe), "source": "primary",
                                   "timing": "observed_interval"})
                    for symbol in data["symbols"]},
    }
    # What allocator_mode=realtest switched, as engine/run.py lists it (the resolved option record).
    from photontest.engine.options import validate_photon_options
    realtest_bundle = validate_photon_options(dict(norm.options)).get("realtest_bundle")
    for result in results:
        result.setdefault("execution_sources", execution_sources)
        contract = dict(result.get("temporal_contract") or {})
        contract.setdefault("execution_sources", dict(result["execution_sources"]))
        result["temporal_contract"] = contract
        if learned_report is not None:
            result["learn"] = learned_report  # one block on every row, as run.py attaches it
        if realtest_bundle:
            result["realtest_bundle"] = dict(realtest_bundle)
        if currency:
            result["currency"] = currency_block
    if start_row and norm.options.get("analysis_start"):
        for result in results:
            if "account_interest_curve" in result:
                result["account_interest_curve"] = result["account_interest_curve"][start_row:]
    if norm.options.get("idle_cash") is not None:
        from photontest.metrics.risk_metrics import sharpe_above_rate
        whole = is_multi or norm.options.get("return_portfolio")  # else the one strategy's row stands for the account
        book = next((row for row in results if whole and row.get("strategy_name") == "PORTFOLIO"), results[0])
        paid = np.multiply(spec_obj["balance_interest"]["cash_rates"], spec_obj["balance_interest"]["years"])
        book["idle_cash_sharpe"] = sharpe_above_rate(book, paid[-len(book["equity_curve"]):])
    return results if is_multi or norm.options.get("return_portfolio") else results[0]
