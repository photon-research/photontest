"""Engine options schema: validation, sanitization, and defaults.

This module is the single source of truth for `engine_options` across:
- GUI forms
- MCP tool validation (`validate_engine_options`, `get_engine_options_schema`)
- run-spec building (portfolio snapshots + per-run overrides)

Gotchas / invariants:
- Values must be JSON-serializable (MCP + persisted snapshots).
- Adapter-routing keys like `flexdata_universe` live here too (they are not engine internals).
- Cross-key validation matters (e.g. `flexdata_universe` vs `flexdata_universe_kwargs`).
- We avoid injecting keys whose default is `None` into sanitized outputs to keep configs minimal.
"""
from __future__ import annotations
from datetime import date
from typing import Any, Literal
from dataclasses import dataclass
import json

from photontest.timeframe import make_timeframe_config
from photontest.engine.setup_scheduler import setup_options
from photontest.engine.options import drop_removed_engine_options as _drop_removed_engine_options
from photontest.engine.rt_native_compare import _OPTION, _validate_comparison_option

# Allowed public engine values.
#
# Important gotcha: `portfolio_deprecated` is intentionally not part of the
# public enum anymore. Historical artifacts may still carry it explicitly, but
# those flows must opt into compatibility handling rather than inheriting it
# from the normal public validation path.
ENGINES = ("photon", "advanced_fast")
LEGACY_ENGINES = ("portfolio_deprecated",)
# The V1 engine was removed 2026-07-30; its names are refused at validation rather than
# normalized, because normalizing them onto the V3 alias would silently reroute a request
# for a removed engine (docs/specs/CLEANUP_PLAN_2026-07-30.md).
REMOVED_ENGINES = ("v1", "legacy")
ENGINE_DEPRECATED: dict[str, str] = {}
DEFAULT_ENGINE = "photon"

# Allocator modes (the old realtest_like* spellings are a removed-option error)
ALLOCATOR_MODES = ("fast", "realtest")
DEFAULT_ALLOCATOR_MODE = "fast"

# Price on market
PRICE_ON_MARKET = ("open", "close")
DEFAULT_PRICE_ON_MARKET = "open"
TIME_INDEX_GUARDS = ("off", "warn", "strict")

# Source-clock metadata is explicit caller context.  Keep the accepted bar-label
# aliases here because source-clock resolution consumes the same meaning, while
# preserving the alias in the sanitized payload for result/provenance callers.
CLOCK_BAR_LABELS = ("start", "open", "end", "close")


@dataclass
class OptionSpec:
    """Specification for a single engine option."""
    key: str
    type: type | tuple[type, ...]
    default: Any
    enum: tuple | None = None
    deprecated_aliases: dict | None = None
    description: str = ""
    ui_field: str | None = None  # "dropdown", "toggle", "number", "text", None (hidden)
    reserved: bool = False  # If True, user cannot edit (set by launcher)

# Schema definition: all allowed engine options
ENGINE_OPTIONS_SCHEMA: dict[str, OptionSpec] = {
    # Core engine selection
    "engine": OptionSpec(
        key="engine",
        type=str,
        default=DEFAULT_ENGINE,
        enum=ENGINES,
        deprecated_aliases=ENGINE_DEPRECATED,
        description="Backtest engine to use",
        ui_field="dropdown",
    ),
    # Allocator mode
    "allocator_mode": OptionSpec(
        key="allocator_mode",
        type=str,
        default=DEFAULT_ALLOCATOR_MODE,
        enum=ALLOCATOR_MODES,
        description="Allocation semantics: 'fast' (simple) or 'realtest' (full RT parity)",
        ui_field="dropdown",
    ),
    # Native imports retain the existing engine's explicit execution choices.
    "selector_mode": OptionSpec(
        key="selector_mode", type=str, default=None,
        enum=("sequential", "turns", "global", "realtest"),
        description="Explicit candidate selection mode",
    ),
    "rt_selection_mode": OptionSpec(
        key="rt_selection_mode", type=str, default=None,
        enum=("default", "turns"), description="RealTest selector turn policy",
    ),
    "ambiguity_mode": OptionSpec(
        key="ambiguity_mode", type=str, default=None,
        enum=("default", "stop", "target", "neither"),
        description="Same-bar stop and target ambiguity policy",
    ),
    "qty_round_step": OptionSpec(
        key="qty_round_step", type=float, default=None,
        description="Share rounding increment; zero allows fractional quantities",
    ),
    "fill_price_round_step": OptionSpec(
        key="fill_price_round_step", type=float, default=None,
        description="Default final-fill price increment when no strategy PriceRound is specified",
    ),
    "use_combined_equity": OptionSpec(
        key="use_combined_equity", type=bool, default=None,
        description="Size strategies from the combined marked portfolio equity",
    ),
    "bar_core": OptionSpec(
        key="bar_core", type=str, default=None,
        enum=("off", "auto"),
        description="Without effect: it chose the Numba bar core before 0.12.0",
    ),
    "core": OptionSpec(
        key="core", type=str, default=None,
        enum=("python", "rust", "rust_only"),
        description="Backtest core: rust (default for backtests, sweeps and optimizations; much faster) or python "
        "(the reference; always used for live trading, Orders, scans and step sessions). A run the Rust core cannot "
        "do exactly falls back to python for the whole run, with a warning, and the result says so. rust_only runs "
        "on Rust or stops with an error, never falling back",
    ),
    "incremental_preparation": OptionSpec(
        key="incremental_preparation", type=bool, default=None,
        description="Inside a step session (live, refresh), extend prepared formulas from stored rows; results are identical",
    ),
    "strat_data": OptionSpec(
        key="strat_data", type=dict, default=None,
        description="End-of-test-period per-scope stored formulas; loop path, native evidence pending",
    ),
    "stats_groups": OptionSpec(
        key="stats_groups", type=(dict, list), default=None,
        description="Named strategy groups and their shared execution constraints",
    ),
    "rt_group_caps": OptionSpec(
        key="rt_group_caps", type=bool, default=False,
        description="Apply imported RealTest group-cap semantics",
    ),
    "rt_default_tick": OptionSpec(
        key="rt_default_tick", type=bool, default=False,
        description="Imported RTS without PriceRound or tick metadata: round strategies without their own "
                    "PriceRound to RealTest's default TickSize (0.01 at or above 1, 0.0001 below)",
    ),
    "max_symbol_exposure": OptionSpec(
        key="max_symbol_exposure", type=float, default=None,
        description="Maximum absolute per-symbol portfolio exposure as a fraction of equity",
    ),
    # Shared cash for multi-strategy
    "shared_cash": OptionSpec(
        key="shared_cash",
        type=bool,
        default=True,
        description="Share capital across strategies (multi-strategy)",
        ui_field="toggle",
    ),
    "allow_negative_free_cash": OptionSpec(
        key="allow_negative_free_cash",
        type=bool,
        default=None,
        description="Allow research sizing to use authored exposure beyond available cash",
        ui_field=None,
    ),
    "setupskip_netexp_source": OptionSpec(
        key="setupskip_netexp_source", type=str, default=None, enum=("portfolio", "order_only"),
        description="SetupSkip NetExp: open positions plus orders, or the candidate's orders only "
                    "(imported OrderSum(Side * FillFraction) alias)",
    ),
    # Imported RealTest account settings (AccountType, MinFreeCash, *IntPct).
    "account_type": OptionSpec(
        key="account_type", type=str, default=None, enum=("cash", "margin"),
        description="Account type; margin permits borrowing beyond cash",
    ),
    "min_free_cash": OptionSpec(
        key="min_free_cash", type=(int, float), default=None,
        description="Cash floor that entries may not draw below",
    ),
    "account_interest_model": OptionSpec(
        key="account_interest_model", type=str, default=None, enum=("off", "balances_v1"),
        description="Interest on cash and borrowed balances; balances_v1 uses calendar days / 365.25",
    ),
    "idle_cash": OptionSpec(
        key="idle_cash", type=(str, int, float), default=None,
        description="PhotonTest extension (Settings IdleCash, Rust core): what cash no position uses earns in a test: "
                    "TBill (the 13-week US Treasury bill), TBill - 0.5 or a percent a year such as 4",
    ),
    "risk_free_rate_series": OptionSpec(
        key="risk_free_rate_series", type=dict, default=None,
        description="Dated annual-percent reference rate {date: rate}; cash/margin rates become spreads over it (balances_v1)",
    ),
    "_risk_free_rate_symbol": OptionSpec(
        key="_risk_free_rate_symbol", type=str, default=None,
        description="Imported RiskFreeRateSym data symbol, removed from trading data at load",
    ),
    "cash_interest_rate_annual": OptionSpec(
        key="cash_interest_rate_annual", type=(int, float), default=None,
        description="Annual rate earned on positive cash (balances_v1)",
    ),
    "margin_interest_rate_annual": OptionSpec(
        key="margin_interest_rate_annual", type=(int, float), default=None,
        description="Annual rate charged on borrowed cash (balances_v1)",
    ),
    "short_borrow_interest_rate_annual": OptionSpec(
        key="short_borrow_interest_rate_annual", type=(int, float), default=None,
        description="Annual stock-loan rate on short market value (balances_v1)",
    ),
    "short_proceeds_interest_rate_annual": OptionSpec(
        key="short_proceeds_interest_rate_annual", type=(int, float), default=None,
        description="Annual rate earned on short-sale proceeds (balances_v1)",
    ),
    # Keys the engine reads (engine/options.py allowlist) that the research
    # presets set; default None keeps every run that omits them unchanged.
    "exposure_mode": OptionSpec(
        key="exposure_mode", type=str, default=None, enum=("absolute", "weight"),
        description="Read exposure caps as absolute notional or as weights of equity",
    ),
    "max_gross_exposure": OptionSpec(
        key="max_gross_exposure", type=(int, float), default=None,
        description="Admission cap on gross exposure",
    ),
    "max_net_exposure": OptionSpec(
        key="max_net_exposure", type=(int, float), default=None,
        description="Admission cap on net exposure",
    ),
    "enable_leverage": OptionSpec(
        key="enable_leverage", type=bool, default=None,
        description="Allow exposure above equity up to max_leverage",
    ),
    "max_leverage": OptionSpec(
        key="max_leverage", type=(int, float), default=None,
        description="Leverage limit when enable_leverage is on",
    ),
    "target_policy": OptionSpec(
        key="target_policy", type=dict, default=None,
        description="Target-weight rebalance thresholds (min_delta_weight, min_trade_value, drift_band)",
    ),
    "point_value": OptionSpec(
        key="point_value", type=(int, float), default=None,
        description="Default contract point value for symbols without metadata",
    ),
    "open_slip_bps": OptionSpec(
        key="open_slip_bps", type=(int, float), default=None,
        description="Slippage in bp for market fills, at the open and at the close",
    ),
    "close_slip_bps": OptionSpec(
        key="close_slip_bps", type=(int, float), default=None,
        description="Slippage in bp for positions closed because the data end",
    ),
    "stop_slip_bps": OptionSpec(
        key="stop_slip_bps", type=(int, float), default=None,
        description="Slippage in bp for stop fills",
    ),
    "limit_slip_bps": OptionSpec(
        key="limit_slip_bps", type=(int, float), default=None,
        description="Slippage in bp for limit fills",
    ),
    "block_same_bar_reentry": OptionSpec(
        key="block_same_bar_reentry", type=bool, default=None,
        description="Refuse a new entry in a symbol on the bar it was exited (engine default on)",
    ),
    "qty_lot_size": OptionSpec(
        key="qty_lot_size", type=(int, float), default=None,
        description="Quantity lot size for fractional instruments",
    ),
    "accrue_funding": OptionSpec(
        key="accrue_funding", type=bool, default=None,
        description="Accrue perpetual funding from a funding_rate column (on by default for Binance USD-M data)",
    ),
    "liquidate_on_end": OptionSpec(
        key="liquidate_on_end",
        type=bool,
        default=False,
        description="Close remaining positions on the final executable bar",
        ui_field="toggle",
    ),
    "realtest_cost_semantics": OptionSpec(
        key="realtest_cost_semantics", type=bool, default=False,
        description="RealTest cent-rounded commissions",
        ui_field=None,
    ),
    "rt_source_lifecycle": OptionSpec(
        key="rt_source_lifecycle",
        type=bool,
        default=None,
        description="Imported RealTest missing-quote valuation and clock-specific terminal settlement",
        ui_field=None,
    ),
    "use_available_bars": OptionSpec(
        key="use_available_bars", type=bool, default=None,
        description="Permit available-bar indicator startup windows", ui_field=None,
    ),
    "rt_execution_warmup": OptionSpec(
        key="rt_execution_warmup", type=bool, default=None,
        description="Strict indicator windows delay the first executable bar (False: imported RTS, every bar runs)",
        ui_field=None,
    ),
    "rt_library_use_available_bars": OptionSpec(
        key="rt_library_use_available_bars", type=bool, default=None,
        description="Available-bar windows for imported Data and Library indicators", ui_field=None,
    ),
    "rt_ema_precision_pct": OptionSpec(
        key="rt_ema_precision_pct", type=(int, float), default=None,
        description="PhotonTest extension: EMA precision percent for imported inline EMA/ATR/RSI/ADX "
                    "windows (RealTest's 0.005 when unset; 0 = full history). Read at RTS import.",
        ui_field=None,
    ),
    "shrink_to_fit": OptionSpec(
        key="shrink_to_fit", type=(int, float), default=None,
        description="PhotonTest extension (Settings ShrinkToFit, Rust core): an entry that would breach a Combined "
                    "exposure cap is cut to the room left instead of refused; the value is the smallest kept "
                    "fraction of the intended size (None: refuse whole, as RealTest).",
        ui_field=None,
    ),
    "currency": OptionSpec(
        key="currency", type=(str, type(None)), default=None, ui_field="text",
        description="Settings Currency (Rust core): the money the account counts in, such as EUR; None converts nothing"),
    "comm_currency": OptionSpec(
        key="comm_currency", type=(str, type(None)), default=None, enum=("instrument", "account"), ui_field=None,
        description="With currency: the money a commission counts in, the symbol's (default) or the account's"),
    "currency_cost_bps": OptionSpec(
        key="currency_cost_bps", type=(int, float, type(None)), default=None, ui_field=None,
        description="With currency: the cost of changing money, in basis points of each amount changed"),
    # Price timing
    "price_on_market": OptionSpec(
        key="price_on_market",
        type=str,
        default=DEFAULT_PRICE_ON_MARKET,
        enum=PRICE_ON_MARKET,
        description="Price used for market orders",
        ui_field="dropdown",
    ),
    # MOC (market-on-close) semantics: when False, entry/exit signals
    # evaluate on the current bar and execute at the same bar's close
    # instead of the next bar's open.
    "use_prev_bar_for_entries": OptionSpec(
        key="use_prev_bar_for_entries",
        type=bool,
        default=True,
        description="When False, enables MOC (same-bar close) entry/exit semantics",
        ui_field="toggle",
    ),
    # Shared indicators (performance)
    "shared_indicators": OptionSpec(
        key="shared_indicators",
        type=bool,
        default=True,
        description="Share indicator cache across strategies",
        ui_field=None,  # Advanced/hidden
    ),
    # Parallel indicators
    "parallel_indicators": OptionSpec(
        key="parallel_indicators",
        type=bool,
        default=True,
        description="Prepare indicators and formulas on several cores (same results)",
        ui_field=None,
    ),
    "max_workers": OptionSpec(
        key="max_workers",
        type=(int, type(None)),
        default=None,
        description="Setup worker threads (None = up to 4 physical cores; 1 inside pooled research workers)",
        ui_field=None,
    ),
    "setup_memory_fraction": OptionSpec(
        key="setup_memory_fraction",
        type=(int, float),
        default=0.5,
        description="Share of available memory that concurrent setup tasks may use",
        ui_field=None,
    ),
    "use_library_data_block": OptionSpec(
        key="use_library_data_block",
        type=bool,
        default=False,
        description="Library data-block mode: RealTest ranks and SetupSkip exposure guards for the realtest allocator",
        ui_field=None,
    ),
    "strict_exceptions": OptionSpec(
        key="strict_exceptions",
        type=bool,
        default=False,
        description="Raise on structured build, compile, and runtime fallback failures instead of only recording warnings",
        ui_field=None,
    ),
    "check_columns": OptionSpec(
        key="check_columns", type=bool, default=None,
        description="Look-ahead check: run every script column and weights book again on cut and changed data; one that "
                    "reads the future stops the run and is named",
    ),
    # Optional data enrichments
    "include_funding_rates": OptionSpec(
        key="include_funding_rates",
        type=bool,
        default=None,
        description="Load available cached Binance USD-M funding by default. True requires all symbols, False skips funding.",
        ui_field=None,
    ),
    # TWEQ (per-strategy curves)
    "tweq_enabled": OptionSpec(
        key="tweq_enabled",
        type=bool,
        default=True,
        description="Enable per-strategy equity tracking",
        ui_field=None,
    ),
    # Return portfolio (multi-strategy)
    "return_portfolio": OptionSpec(
        key="return_portfolio",
        type=bool,
        default=False,
        description="Return combined portfolio result",
        ui_field=None,
    ),
    # Read only by the Python-strategy protocol path (float32 when omitted); the Photon engine
    # does not read it, so it is never filled in as a default.
    "dtype": OptionSpec(
        key="dtype",
        type=str,
        default=None,
        enum=("float32", "float64"),
        description="NumPy dtype for Python-strategy indicator calculations",
        ui_field=None,
    ),
    # Analysis start date
    "analysis_start": OptionSpec(
        key="analysis_start",
        type=(str, type(None)),
        default=None,
        description="Start date for analysis (ISO format)",
        ui_field=None,
    ),
    "timeframe": OptionSpec(
        key="timeframe",
        type=str,
        default="1d",
        description="Canonical bar timeframe (for example 1d, 1h, or 5m)",
        ui_field="text",
    ),
    "market": OptionSpec(
        key="market",
        type=str,
        default="equity",
        description="Session/annualization market identity (equity, crypto, or custom)",
        ui_field="text",
    ),
    "bars_per_session": OptionSpec(
        key="bars_per_session",
        type=(int, type(None)),
        default=None,
        description="Expected bars in a normal session; required for custom timeframe/market pairs",
        ui_field="number",
    ),
    "trading_days_per_year": OptionSpec(
        key="trading_days_per_year",
        type=int,
        default=252,
        description="Annualization sessions per year",
        ui_field="number",
    ),
    "time_index_guard": OptionSpec(
        key="time_index_guard",
        type=str,
        default="warn",
        enum=TIME_INDEX_GUARDS,
        description="Input chronology/session validation policy",
        ui_field="dropdown",
    ),
    "analysis_end": OptionSpec(
        key="analysis_end",
        type=(str, type(None)),
        default=None,
        description="End date for analysis (ISO format, inclusive for date-only values)",
        ui_field=None,
    ),
    # Source-clock context (optional; absent values remain absent).
    "calendar": OptionSpec(
        key="calendar",
        type=(str, type(None)),
        default=None,
        description="Declared exchange calendar used to resolve source sessions",
        ui_field="text",
    ),
    "timezone": OptionSpec(
        key="timezone",
        type=(str, type(None)),
        default=None,
        description="Declared timezone for source timestamps and sessions",
        ui_field="text",
    ),
    "bar_label": OptionSpec(
        key="bar_label",
        type=(str, type(None)),
        default=None,
        enum=CLOCK_BAR_LABELS,
        description="Whether source-bar timestamps identify starts/opens or ends/closes",
        ui_field="text",
    ),
    # Benchmark (optional; used by analysis page to compute buy-and-hold curve)
    "benchmark_source": OptionSpec(
        key="benchmark_source",
        type=(str, type(None)),
        default=None,
        description="Optional benchmark source like 'yfinance:SPY' (used for comparison curves)",
        ui_field=None,
    ),
    # Data filtering (optional; useful for large datasets and agent-driven subset runs)
    "symbols_include": OptionSpec(
        key="symbols_include",
        type=(list, type(None)),
        default=None,
        description="Optional list of symbols to include (others excluded)",
        ui_field=None,
    ),
    "symbols_exclude": OptionSpec(
        key="symbols_exclude",
        type=(list, type(None)),
        default=None,
        description="Optional list of symbols to exclude",
        ui_field=None,
    ),
    # FlexData adapter routing (used by GUI/MCP adapter when data_source starts with 'flexdata')
    "flexdata_universe": OptionSpec(
        key="flexdata_universe",
        type=(str, dict, type(None)),
        default=None,
        description="FlexData first-class universe spec (e.g. 'sp500' or dict); used only with data_source='flexdata...'",
        ui_field=None,
    ),
    "flexdata_universe_kwargs": OptionSpec(
        key="flexdata_universe_kwargs",
        type=(dict, type(None)),
        default=None,
        description="Legacy FlexData universe kwargs (routes to fd.universe(**kwargs)); mutually exclusive with flexdata_universe",
        ui_field=None,
    ),
    "flexdata_kwargs": OptionSpec(
        key="flexdata_kwargs",
        type=(dict, type(None)),
        default=None,
        description="Passthrough kwargs to flexdata fd.get(...) / load_flexdata (e.g. sync, membership, universe_provider). Null treated as {}.",
        ui_field=None,
    ),
    "flexdata_timeframe": OptionSpec(
        key="flexdata_timeframe",
        type=(str, type(None)),
        default=None,
        description="FlexData timeframe override (adapter-level; default is 1d when omitted)",
        ui_field=None,
    ),
    "flexdata_market": OptionSpec(
        key="flexdata_market",
        type=(str, type(None)),
        default=None,
        description="FlexData market override (e.g. futures/crypto); not used for equity index universes",
        ui_field=None,
    ),
    "flexdata_realtime": OptionSpec(
        key="flexdata_realtime",
        type=bool,
        default=False,
        description="Append partial 'today' bar when supported (disable for reproducible research)",
        ui_field=None,
    ),
    "adjustment_policy": OptionSpec(
        key="adjustment_policy",
        type=str,
        default="unspecified",
        description="Price adjustment basis recorded in the run data contract",
        ui_field=None,
    ),
    "corporate_action_policy": OptionSpec(
        key="corporate_action_policy",
        type=(str, type(None)),
        default=None,
        enum=(None, "none", "separate_actions", "separate_cash_actions", "raw_with_separate_actions"),
        description="Explicit activation contract for dividend cash and split matrices",
        ui_field=None,
    ),
    "dividend_policy": OptionSpec(
        key="dividend_policy",
        type=(str, type(None)),
        default=None,
        description="Dividend treatment recorded in the run data contract",
        ui_field=None,
    ),
    "split_policy": OptionSpec(
        key="split_policy",
        type=(str, type(None)),
        default=None,
        description="Split treatment recorded in the run data contract",
        ui_field=None,
    ),
    "symbol_lifecycle_policy": OptionSpec(
        key="symbol_lifecycle_policy",
        type=(str, type(None)),
        default=None,
        description="Symbol lifecycle/delisting/contract-roll policy",
        ui_field=None,
    ),
    "selection_method": OptionSpec(
        key="selection_method",
        type=(str, type(None)),
        default=None,
        description="Universe selection method recorded in the run data contract",
        ui_field=None,
    ),
    "data_contract": OptionSpec(
        key="data_contract",
        type=(dict, type(None)),
        default=None,
        description="Explicit validated data/economics contract overrides",
        ui_field=None,
    ),
    "data_definitions": OptionSpec(
        key="data_definitions",
        type=(dict, type(None)),
        default=None,
        description="Ordered RealTest Data producer definitions carried from portfolio import",
        ui_field=None,
    ),
    "tf_data": OptionSpec(
        key="tf_data",
        type=(dict, type(None)),
        default=None,
        description="Optional JSON data-source descriptors for additional timeframe history",
        ui_field=None,
    ),
    "sessions": OptionSpec(
        key="sessions",
        type=(dict, type(None)),
        default=None,
        description="Named local-clock session declarations carried from portfolio import",
        ui_field=None,
    ),
    "realtest_data_bindings": OptionSpec(
        key="realtest_data_bindings", type=dict, default=None,
        description="Imported RealTest metadata, event and list bindings",
    ),
    "dataset_columns": OptionSpec(
        key="dataset_columns", type=(list, tuple, type(None)), default=None,
        description="StoreValue dataset columns bound to the data; each is known only at the bar's close",
    ),
    "dataset_prices": OptionSpec(
        key="dataset_prices", type=(str, type(None)), default=None,
        description="Prices: the catalog dataset whose open/high/low/close replaced the bars' O H L C",
    ),
    "min_order": OptionSpec(
        key="min_order", type=(str, type(None)), default=None,
        description="MinOrder: specs: entries below the bound exchange minimum (specs dataset) are refused",
    ),
    "include_lists": OptionSpec(
        key="include_lists",
        type=(dict, type(None)),
        default=None,
        description="Static named-session list memberships carried from portfolio import",
        ui_field=None,
    ),
    "track_excursions": OptionSpec(
        key="track_excursions",
        type=bool,
        default=False,
        description="Track per-trade MAE/MFE excursions (adds runtime and memory work)",
        ui_field="toggle",
    ),
    "allow_exit_rule_on_entry_bar": OptionSpec(
        key="allow_exit_rule_on_entry_bar",
        type=bool,
        default=True,
        description="Whether exit_rule is evaluated on the same bar as entry. Set False for RealTest-like behavior.",
        ui_field=None,
    ),
    "exit_time": OptionSpec(
        key="exit_time",
        type=str,
        default="next_open",
        enum=("this_close", "next_open"),
        description="When market exit rules execute: next_open or this_close. Default changed 2026-07-30 for RealTest parity.",
        ui_field=None,
    ),
    "exit_order_expr_timing": OptionSpec(
        key="exit_order_expr_timing",
        type=str,
        default="prior_bar",
        enum=("current_bar", "prior_bar"),
        description="Bar used for ExitStop/ExitLimit level and timed-order qualification formulas. Default changed 2026-07-31 for RealTest parity; restore with current_bar.",
        ui_field=None,
    ),
    "entry_require_flat_prev_close": OptionSpec(
        key="entry_require_flat_prev_close",
        type=bool,
        default=False,
        description="Require symbol to be flat at prior close before allowing entry",
        ui_field=None,
    ),
    "allow_opposite_same_sym": OptionSpec(
        key="allow_opposite_same_sym",
        type=bool,
        default=False,
        description="Allow opposite-side positions in the same symbol across strategies",
        ui_field=None,
    ),
    "fee_model": OptionSpec(
        key="fee_model",
        type=str,
        default="price_impact",
        enum=("commission", "price_impact"),
        description="Fee application model",
        ui_field=None,
    ),
    "entry_fee_rate": OptionSpec(
        key="entry_fee_rate",
        type=(int, float),
        default=0.0,
        description="Entry-side commission in basis points of fill notional",
        ui_field=None,
    ),
    "exit_fee_rate": OptionSpec(
        key="exit_fee_rate",
        type=(int, float),
        default=0.0,
        description="Exit-side commission in basis points of fill notional",
        ui_field=None,
    ),
    "slippage_bps": OptionSpec(
        key="slippage_bps",
        type=(int, float),
        default=0.0,
        description="Slippage in basis points applied on fills",
        ui_field=None,
    ),
    "commission_fixed": OptionSpec(
        key="commission_fixed",
        type=(int, float),
        default=0.0,
        description="Fixed commission charged per fill",
        ui_field=None,
    ),
    "commission_rate": OptionSpec(
        key="commission_rate",
        type=(int, float),
        default=0.0,
        description="Legacy alias setting entry and exit commission basis points",
        ui_field=None,
    ),
    "instrument_metadata_by_symbol": OptionSpec(
        key="instrument_metadata_by_symbol",
        type=dict,
        default=None,
        description=(
            "Per-symbol price currency and point-value metadata required by "
            "the selected account model"
        ),
        ui_field=None,
    ),
    "asset_class": OptionSpec(
        key="asset_class", type=str, default=None,
        enum=("equity", "futures", "future", "crypto", "crypto_spot", "crypto_linear_perp"),
        description="Instrument class checked against the configured account model",
    ),
    # Reserved keys (set by run launcher, not user-editable)
    "use_portfolio_config": OptionSpec(
        key="use_portfolio_config",
        type=bool,
        default=True,
        description="Use portfolio config for strategies",
        ui_field=None,
        reserved=True,
    ),
    "portfolio_config_json": OptionSpec(
        key="portfolio_config_json",
        type=(str, type(None)),
        default=None,
        description="Frozen portfolio config snapshot (JSON)",
        ui_field=None,
        reserved=True,
    ),
    "portfolio_config_path": OptionSpec(
        key="portfolio_config_path",
        type=(str, type(None)),
        default=None,
        description="Path to portfolio config artifact file",
        ui_field=None,
        reserved=True,
    ),
    # Universe metadata (for reproducibility with dynamic symbol selection)
    "universe_definition": OptionSpec(
        key="universe_definition",
        type=(dict, type(None)),
        default=None,
        description="Recipe dict for dynamic universe selection (score_by, top_n, etc.)",
        ui_field=None,
        reserved=True,
    ),
    "universe_source": OptionSpec(
        key="universe_source",
        type=(dict, type(None)),
        default=None,
        description="Data source info for universe calculation (data_source, lookback range)",
        ui_field=None,
        reserved=True,
    ),
    "universe_symbols_path": OptionSpec(
        key="universe_symbols_path",
        type=(str, type(None)),
        default=None,
        description="Path to artifact file containing resolved symbol list (for large universes)",
        ui_field=None,
        reserved=True,
    ),
}

RESERVED_KEYS = frozenset(k for k, v in ENGINE_OPTIONS_SCHEMA.items() if v.reserved)
EDITABLE_KEYS = frozenset(k for k, v in ENGINE_OPTIONS_SCHEMA.items() if not v.reserved)
UI_VISIBLE_KEYS = frozenset(k for k, v in ENGINE_OPTIONS_SCHEMA.items() if v.ui_field is not None)

# Quick access to enum options for UI dropdowns
ENGINE_OPTION_ENUMS = {
    "engine": ENGINES,
    "allocator_mode": ALLOCATOR_MODES,
    "price_on_market": PRICE_ON_MARKET,
    "time_index_guard": TIME_INDEX_GUARDS,
    "dtype": ("float32", "float64"),
}

def drop_removed_engine_options(options: dict) -> tuple[dict, list[str]]:
    """Return ``options`` without removed keys, and a migration error per non-droppable value.

    ``dtype="float32"`` is dropped too: the schema used to fill it in, Photon refuses it under
    strict_exceptions, and it is the default of the Python-strategy path that reads it.
    """
    clean = dict(options)
    if clean.get("dtype") == "float32":
        clean.pop("dtype")
    return _drop_removed_engine_options(clean)

def _is_json_serializable(val: Any) -> bool:
    """Check if value is JSON-serializable primitive."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return True
    if isinstance(val, (list, tuple)):
        return all(_is_json_serializable(v) for v in val)
    if isinstance(val, dict):
        return all(isinstance(k, str) and _is_json_serializable(v) for k, v in val.items())
    return False


_TF_DATA_LOADER_OPTION_KEYS = frozenset(
    {
        "realtest_source",
        # Shared source metadata consumed by the existing loader/normalizer.
        "timezone",
        "calendar",
        "session",
        "bar_label",
        "adjustment",
        "adjustment_policy",
        # Source-specific controls currently forwarded by the FlexData loader.
        "market",
        "source",
        "provider",
        "sync",
        "realtime",
        "membership",
        "membership_column",
        "universe_provider",
        "point_in_time",
        # Existing adapter-level FlexData routing controls. The timeframe is
        # supplied by the mapping key and injected by the managed loader.
        "flexdata_kwargs",
        "flexdata_universe",
        "flexdata_universe_kwargs",
        "flexdata_market",
        "flexdata_realtime",
    }
)
_TF_DATA_FLEXDATA_OPTION_KEYS = frozenset(
    {
        "timezone",
        "calendar",
        "session",
        "bar_label",
        "adjustment",
        "adjustment_policy",
        "sync",
        "realtime",
        "membership",
        "membership_column",
        "universe_provider",
        "source",
        "provider",
    }
)


def _normalize_iso_date(value: Any, *, field_name: str) -> tuple[str | None, str | None]:
    """Return a canonical ISO calendar date or a field-specific error."""
    if not isinstance(value, str) or not value.strip():
        return None, f"'{field_name}' must be an ISO date string"
    candidate = value.strip()
    try:
        parsed = date.fromisoformat(candidate)
    except ValueError:
        return None, f"'{field_name}' must be an ISO date (YYYY-MM-DD); got {value!r}"
    if parsed.isoformat() != candidate:
        return None, f"'{field_name}' must be an ISO date (YYYY-MM-DD); got {value!r}"
    return candidate, None


def _normalize_tf_data_options(
    raw: Any,
    *,
    field_name: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate source-only options carried by one managed descriptor."""
    if raw is None:
        return None, []
    if not isinstance(raw, dict):
        return None, [f"'{field_name}' must be a JSON object of loader options"]

    errors: list[str] = []
    normalized: dict[str, Any] = {}
    for raw_key, value in raw.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            errors.append(f"'{field_name}' option names must be non-empty strings")
            continue
        option_key = raw_key.strip()
        option_path = f"{field_name}.{option_key}"
        if option_key not in _TF_DATA_LOADER_OPTION_KEYS:
            if option_key == "tf_data":
                errors.append(
                    f"'{option_path}' is not allowed; nested tf_data descriptors are unsupported"
                )
            elif option_key in ENGINE_OPTIONS_SCHEMA:
                errors.append(
                    f"'{option_path}' is not allowed in a secondary source descriptor; "
                    "account and trading options belong to the parent run"
                )
            else:
                errors.append(
                    f"'{option_path}' is not a supported secondary-source loader option"
                )
            continue
        if option_key in {"flexdata_kwargs", "flexdata_universe_kwargs"}:
            if not isinstance(value, dict):
                errors.append(f"'{option_path}' must be a JSON object")
                continue
            unknown = set(value).difference(_TF_DATA_FLEXDATA_OPTION_KEYS)
            if unknown:
                for nested_key in sorted(map(str, unknown)):
                    nested_path = f"{option_path}.{nested_key}"
                    if nested_key == "tf_data":
                        errors.append(
                            f"'{nested_path}' is not allowed; nested tf_data descriptors are unsupported"
                        )
                    else:
                        errors.append(
                            f"'{nested_path}' is not a supported secondary-source loader option"
                        )
                continue
            if not _is_json_serializable(value):
                errors.append(f"'{option_path}' must be JSON-serializable")
                continue
        if not _is_json_serializable(value):
            errors.append(f"'{option_path}' must be JSON-serializable")
            continue
        normalized[option_key] = value
    return (normalized if not errors else None), errors


def normalize_tf_data_descriptors(
    raw: Any,
    *,
    field_name: str = "tf_data",
) -> tuple[dict[str, dict[str, Any] | str] | None, list[str]]:
    """Validate managed timeframe source descriptors without loading them.

    Direct Python engine calls may still provide DataFrames or the historical
    ``flexdata`` sentinel. Managed configuration retains descriptors only, so
    every saved source has explicit range and loader identity.
    """
    if raw is None:
        return None, []
    if not isinstance(raw, dict):
        return None, [f"'{field_name}' must be a mapping of timeframe keys to descriptors"]

    from photontest.engine.strategy_clock import _normalize_timeframe_code

    normalized: dict[str, dict[str, Any] | str] = {}
    original_keys: dict[str, str] = {}
    errors: list[str] = []
    for raw_timeframe, descriptor in raw.items():
        raw_path = f"{field_name}.{raw_timeframe}"
        if not isinstance(raw_timeframe, str) or not raw_timeframe.strip():
            errors.append(f"'{raw_path}' timeframe key must be a non-empty string")
            continue
        try:
            timeframe = _normalize_timeframe_code(
                raw_timeframe,
                field_name=f"{field_name}[{raw_timeframe!r}]",
            )
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if timeframe in original_keys:
            errors.append(
                f"'{field_name}' has duplicate timeframe aliases "
                f"{original_keys[timeframe]!r} and {raw_timeframe!r}; both normalize to {timeframe!r}"
            )
            continue
        original_keys[timeframe] = raw_timeframe

        if not isinstance(descriptor, dict):
            errors.append(
                f"'{raw_path}' must be an explicit source descriptor mapping; "
                "managed tf_data does not accept the 'flexdata' sentinel"
            )
            continue
        unknown = set(descriptor).difference(
            {"data_source", "start_date", "end_date", "options"}
        )
        if unknown:
            errors.append(
                f"'{raw_path}' has unknown key(s): {', '.join(sorted(map(str, unknown)))}"
            )
            continue

        data_source = descriptor.get("data_source")
        if not isinstance(data_source, str) or not data_source.strip():
            errors.append(f"'{raw_path}.data_source' must be a non-empty string")
            continue
        start_date, start_error = _normalize_iso_date(
            descriptor.get("start_date"), field_name=f"{raw_path}.start_date"
        )
        end_date, end_error = _normalize_iso_date(
            descriptor.get("end_date"), field_name=f"{raw_path}.end_date"
        )
        if start_error:
            errors.append(start_error)
        if end_error:
            errors.append(end_error)
        if start_date is not None and end_date is not None and start_date > end_date:
            errors.append(
                f"'{raw_path}' start_date must be on or before end_date "
                f"(got {start_date!r} > {end_date!r})"
            )
        options, option_errors = _normalize_tf_data_options(
            descriptor.get("options"), field_name=f"{raw_path}.options"
        )
        errors.extend(option_errors)
        if start_error or end_error or option_errors or (
            start_date is not None and end_date is not None and start_date > end_date
        ):
            continue

        clean_descriptor: dict[str, Any] = {
            "data_source": data_source.strip(),
            "start_date": start_date,
            "end_date": end_date,
        }
        if "options" in descriptor:
            clean_descriptor["options"] = options if options is not None else {}
        normalized[timeframe] = clean_descriptor
    return (normalized if not errors else None), errors


def normalize_data_definitions(
    raw: Any,
    *,
    field_name: str = "data_definitions",
) -> tuple[dict[str, dict[str, str]] | None, list[str]]:
    """Validate and canonicalize imported Data producer descriptors."""
    if raw is None:
        return None, []
    if not isinstance(raw, dict):
        return None, [f"'{field_name}' must be a mapping of names to descriptors"]

    from photontest.engine.strategy_clock import normalize_decision_timeframe

    normalized: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    for name, descriptor in raw.items():
        path = f"{field_name}.{name}"
        if not isinstance(name, str) or not name.strip():
            errors.append(f"'{path}' name must be a non-empty string")
            continue
        if not isinstance(descriptor, dict):
            errors.append(f"'{path}' must be a mapping")
            continue
        unknown = set(descriptor).difference({"expression", "bar_size", "session", "value_file"})
        if unknown:
            errors.append(f"'{path}' has unknown key(s): {', '.join(sorted(map(str, unknown)))}")
            continue
        expression = descriptor.get("expression")
        if not isinstance(expression, str) or not expression.strip():
            errors.append(f"'{path}.expression' must be a non-empty string")
            continue
        if "bar_size" not in descriptor or descriptor.get("bar_size") is None:
            errors.append(f"'{path}.bar_size' is required")
            continue
        try:
            bar_size = normalize_decision_timeframe(descriptor.get("bar_size"))
        except ValueError as exc:
            errors.append(f"'{path}.bar_size' {exc}")
            continue
        normalized[name] = {
            "expression": expression,
            "bar_size": bar_size or "1d",
        }
        if "value_file" in descriptor:
            value_file = descriptor["value_file"]
            if not isinstance(value_file, str) or not value_file.strip():
                errors.append(f"'{path}.value_file' must be a non-empty path")
                normalized.pop(name, None)
                continue
            normalized[name]["value_file"] = value_file
        if "session" in descriptor:
            session = descriptor.get("session")
            if not isinstance(session, str) or not session.strip():
                errors.append(f"'{path}.session' must be a non-empty named-session reference")
                normalized.pop(name, None)
                continue
            normalized[name]["session"] = session.strip()
    return (normalized if not errors else None), errors

def normalize_engine_name(
    raw_engine: Any,
    default: str = DEFAULT_ENGINE,
    *,
    allow_legacy_engine: bool = False,
) -> str:
    """Normalize engine names to canonical stored/runtime values.

    Public validation should keep ``allow_legacy_engine=False`` so new user
    flows cannot silently select the deprecated compatibility engine.
    Historical artifact loaders may opt in when they need to reopen a saved
    run or portfolio that explicitly requested that engine.
    """
    if raw_engine is None:
        return default
    engine = str(raw_engine).strip().lower()
    if not engine:
        return default
    if engine in REMOVED_ENGINES:
        raise ValueError(
            f"engine {engine!r} was removed on 2026-07-30; results are produced by Photon "
            "V3 — omit `engine` or use 'photon' (see docs/reference/ENGINE_ARCHITECTURE.md)"
        )
    engine = ENGINE_DEPRECATED.get(engine, engine)
    if engine in LEGACY_ENGINES and not allow_legacy_engine:
        return engine
    return engine

def sanitize_engine_options(
    raw: dict | None,
    fill_defaults: bool = True,
    strip_reserved: bool = True,
    *,
    allow_legacy_engine: bool = False,
) -> tuple[dict, list[str], list[str]]:
    """Validate and sanitize engine options dict.
    
    Args:
        raw: Input engine options (may contain invalid keys/values)
        fill_defaults: If True, fill missing keys with schema defaults
        strip_reserved: If True, remove reserved keys from result
        allow_legacy_engine: If True, accept explicit historical
            `engine="portfolio_deprecated"` requests. Keep this False for
            public create/edit validation so the deprecated engine is not part
            of new-choice surfaces.
    
    Returns:
        (clean_dict, warnings, errors)
        - clean_dict: Sanitized options (usable if errors is empty)
        - warnings: Non-fatal issues (deprecated aliases, etc.)
        - errors: Fatal issues (invalid types, unknown keys, etc.)
    """
    raw, errors = drop_removed_engine_options(raw or {})
    clean: dict = {}
    warnings: list[str] = []
    # The comparison runner's context-local option never enters the public schema.
    if _OPTION in raw:
        try:
            _validate_comparison_option(raw)
            clean[_OPTION] = raw[_OPTION]
        except ValueError as exc:
            errors.append(str(exc))
        raw = {key: value for key, value in raw.items() if key != _OPTION}
    if raw.get("flexdata_universe") is not None and raw.get("flexdata_universe_kwargs") is not None:
        errors.append("Provide only one of: flexdata_universe or flexdata_universe_kwargs")
    
    # Check for unknown keys
    for key in raw:
        if key not in ENGINE_OPTIONS_SCHEMA:
            errors.append(f"Unknown engine option: '{key}'")
    
    # Process each schema key
    for key, spec in ENGINE_OPTIONS_SCHEMA.items():
        if spec.reserved and strip_reserved:
            continue  # Skip reserved keys
        
        if key in raw:
            val = raw[key]
            if key in {"calendar", "timezone", "bar_label"}:
                if val is not None and not isinstance(val, str):
                    errors.append(
                        f"'{key}' must be a non-empty string or None, got {type(val).__name__}"
                    )
                    continue
                if isinstance(val, str):
                    val = val.strip()
                    if not val:
                        errors.append(f"'{key}' must be a non-empty string or None")
                        continue
                    if key == "bar_label":
                        val = val.lower()
            if key == "engine":
                original_engine = str(val).strip().lower() if isinstance(val, str) else val
                try:
                    val = normalize_engine_name(val, allow_legacy_engine=allow_legacy_engine)
                except ValueError as exc:
                    # Removed engine names become a validation ERROR, never an uncaught
                    # service-layer exception and never a silent reroute.
                    errors.append(str(exc))
                    continue
                if spec.deprecated_aliases and original_engine in spec.deprecated_aliases:
                    warnings.append(f"'{key}={original_engine}' is deprecated, using '{val}'")
            # Handle deprecated aliases
            elif spec.deprecated_aliases and val in spec.deprecated_aliases:
                new_val = spec.deprecated_aliases[val]
                warnings.append(f"'{key}={val}' is deprecated, using '{new_val}'")
                val = new_val
            # Type check
            expected_types = spec.type if isinstance(spec.type, tuple) else (spec.type,)
            if not isinstance(val, expected_types):
                errors.append(f"'{key}' must be {spec.type.__name__ if not isinstance(spec.type, tuple) else '/'.join(t.__name__ for t in spec.type)}, got {type(val).__name__}")
                continue
            # Enum check
            if key == "engine" and val in LEGACY_ENGINES and not allow_legacy_engine:
                errors.append(
                    "'engine=portfolio_deprecated' is legacy-only and no longer available in public selectors; "
                    "reopen the historical artifact through the compatibility path or migrate it to a modern engine"
                )
                continue
            if key == "engine" and val in LEGACY_ENGINES and allow_legacy_engine:
                pass
            elif spec.enum and val not in spec.enum and val is not None:
                errors.append(f"'{key}' must be one of {spec.enum}, got '{val}'")
                continue
            # Key-specific validation
            if key in ("symbols_include", "symbols_exclude") and val is not None:
                if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                    errors.append(f"'{key}' must be a list of strings")
                    continue
            if key == "flexdata_kwargs":
                if val is None:
                    warnings.append("'flexdata_kwargs' was null; using {}")
                    val = {}
            if key == "data_definitions" and val is not None:
                val, definition_errors = normalize_data_definitions(val)
                if definition_errors:
                    errors.extend(definition_errors)
                    continue
            if key == "tf_data" and val is not None:
                val, source_errors = normalize_tf_data_descriptors(val)
                if source_errors:
                    errors.extend(source_errors)
                    continue
            if key == "sessions" and val is not None:
                from photontest.realtest_source_models import normalize_session_definitions

                val, session_errors = normalize_session_definitions(val, field_name="sessions")
                if session_errors:
                    errors.extend(session_errors)
                    continue
            if key == "include_lists" and val is not None:
                from photontest.realtest_source_models import normalize_include_lists

                val, include_list_errors = normalize_include_lists(
                    val, field_name="include_lists"
                )
                if include_list_errors:
                    errors.extend(include_list_errors)
                    continue
            # JSON serializable check
            if not _is_json_serializable(val):
                errors.append(f"'{key}' value is not JSON-serializable")
                continue
            clean[key] = val
        elif fill_defaults and not spec.reserved and spec.default is not None:
            clean[key] = spec.default

    # commission_rate sets both fee rates unless they are given (engine/options.py); a filled-in 0.0
    # default for them would silently zero it (L2, 2026-11-16).
    if "commission_rate" in raw:
        for fee_key in ("entry_fee_rate", "exit_fee_rate"):
            if fee_key not in raw:
                clean.pop(fee_key, None)

    for positive_key in ("bars_per_session", "trading_days_per_year"):
        value = clean.get(positive_key)
        if value is not None and (isinstance(value, bool) or int(value) <= 0):
            errors.append(f"'{positive_key}' must be an integer > 0")
    if not errors:
        try:
            make_timeframe_config(
                timeframe=str(clean.get("timeframe", "1d")),
                market=str(clean.get("market", "equity")),
                bars_per_session=clean.get("bars_per_session"),
                trading_days_per_year=int(clean.get("trading_days_per_year", 252)),
                strict=True,
            )
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))

    if not errors:
        try:
            setup_options(clean)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
    
    return clean, warnings, errors

def merge_engine_options(base: dict | None, override: dict | None) -> dict:
    """Merge base options with overrides (override wins)."""
    result = dict(base or {})
    result.update(override or {})
    return result

def get_schema_defaults() -> dict:
    """Get default values for all editable options."""
    return {
        k: v.default
        for k, v in ENGINE_OPTIONS_SCHEMA.items()
        if not v.reserved
    }

def get_ui_fields() -> list[dict]:
    """Get list of UI-visible fields with their specs for GUI rendering."""
    fields = []
    for key, spec in ENGINE_OPTIONS_SCHEMA.items():
        if spec.ui_field:
            if key == "engine" and spec.enum:
                # Keep stored values stable but present friendlier labels in UI.
                opts = {}
                for v in spec.enum:
                    if v == "photon":
                        opts[v] = "photon (default)"
                    elif v == "advanced_fast":
                        opts[v] = "advanced_fast (legacy V1)"
                    elif v == "portfolio_deprecated":
                        opts[v] = "portfolio (compatibility)"
                    else:
                        opts[v] = str(v)
            else:
                opts = list(spec.enum) if spec.enum else None
            fields.append({
                "key": key,
                "type": spec.ui_field,
                "default": spec.default,
                "options": opts,
                "description": spec.description,
            })
    return fields

def explain_engine_options(opts: dict | None) -> str:
    """Human-readable explanation of engine options."""
    opts = opts or {}
    lines = ["Engine Options:"]
    for key, spec in ENGINE_OPTIONS_SCHEMA.items():
        if spec.reserved:
            continue
        val = opts.get(key, spec.default)
        is_default = val == spec.default
        marker = "" if is_default else " (custom)"
        lines.append(f"  {key}: {val}{marker} - {spec.description}")
    return "\n".join(lines)
