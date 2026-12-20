"""Portfolio configuration model shared by GUI, loader, and adapters.

Important gotchas:
- Strategy fields stay permissive so imported configs do not silently lose newer
    order-state controls.
- Order-expression strings are stored raw here; compile-time semantics are owned
    by the engine compiler and runtime.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any, Optional
import json
import warnings
from datetime import datetime

from photontest.config_schema import (
    PORTFOLIO_SCHEMA_VERSION,
    ConfigError,
    require_supported_portfolio_schema,
    validate_portfolio_dict,
)
from photontest.reduce import validate_strategy_reduce

@dataclass
class LiveHints:
    """Optional live-trading metadata embedded in a PortfolioConfig.

    Ignored during backtests; used by the deployment wizard to pre-fill
    broker schedule, data source, and lookback settings.
    """
    asset_class: str = "equity"    # equity | crypto | futures
    schedule: str = ""             # e.g. equities_pre_open | crypto_daily | manual
    universe_source: str = ""      # hint for live market data provider, e.g. "bybit" or "yfinance"
    lookback_days: int = 252       # how much history to fetch for indicators

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LiveHints":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

@dataclass
class StrategyConfig:
    """Configuration for a single strategy within a portfolio."""
    name: str
    position_mode: str = "orders"
    side: str = "long"  # long, short
    symbols: Optional[list[str]] = None
    entry_setup: str = "C > ma_20"
    exit_rule: str = "C < ma_20"
    daily_setup: Optional[str] = field(default=None, kw_only=True)
    setup_score: Optional[str] = None  # Ranking expression
    max_positions: int = 5
    max_setups: Optional[int | str] = None
    max_per_turn: Optional[int] = None
    qty_type: str = "percent"  # percent, fraction, money, shares
    quantity: float = 0.2
    qty_price: Optional[str] = field(default=None, kw_only=True)
    qty_round: Optional[str | float] = field(default=None, kw_only=True)
    price_round: Optional[str | float] = field(default=None, kw_only=True)
    allow_missing_bar: Optional[bool] = field(default=None, kw_only=True)
    allow_no_volume: Optional[bool] = field(default=None, kw_only=True)
    slippage: Optional[str] = None
    open_slip: Optional[str] = None
    close_slip: Optional[str] = None
    limit_slip: Optional[str] = None
    stop_slip: Optional[str] = None
    ignore_dividends: bool = False
    owner_fees_in_out: Optional[list] = None  # Dated signed FeesList amounts.
    owner_cash_in_out: Optional[list] = None  # Dated signed CashList deposits/withdrawals.
    commission: Optional[str] = None
    futures_margin: Optional[str] = field(default=None, kw_only=True)
    roll_cost: Optional[str] = field(default=None, kw_only=True)
    commission_fixed: Optional[float] = None
    commission_rate: Optional[float] = None
    entry_commission_rate: Optional[float] = None
    exit_commission_rate: Optional[float] = None
    indicators: list[str] = field(default_factory=lambda: ["ma"])
    strategy_type: str = "dsl"  # dsl | python
    python_class: Optional[str] = None
    python_strategy_id: Optional[str] = None
    python_parameters: dict[str, Any] = field(default_factory=dict)
    vars: Optional[dict[str, str]] = None
    selector: Optional[dict[str, Any]] = None
    selector_ref: Optional[str] = None
    # Step 2: subgroup membership (optional)
    group: Optional[str] = None
    strategy_score: float = 0.0
    reduce: bool | float | str = False
    exclude_from_core_pnl: bool = False
    is_tracker: bool = False
    allocation: float = 0.0
    # Advanced order types (Phase 10)
    entry_limit: Optional[str] = None   # Limit price expression for entry (e.g., "C * 0.99")
    entry_stop: Optional[str] = None    # Stop price expression for entry (e.g., "H + 0.01")
    entry_time: Optional[str] = None
    exit_limit: Optional[str] = None    # Limit price for exit (profit target, e.g., "fill_price * 1.05")
    exit_stop: Optional[str] = None     # Stop price for exit (stop loss, e.g., "fill_price * 0.95")
    exit_time: Optional[str] = None     # Market-exit timing: this_close, next_open, next_close
    exit_limit_time: Optional[str] = None  # ExitLimit timing: this_close, intraday, next_open, next_close
    exit_stop_time: Optional[str] = None   # ExitStop timing: this_close, intraday, next_open, next_close
    bar_size: Optional[str] = None         # None = the data's timeframe; daily | weekly | monthly calendar clock
    category: Optional[str] = None          # Pure integer-valued category expression
    max_same_cat: Optional[int] = None      # None=unlimited; zero is a real cap
    limit_extra: Optional[str] = None   # Extra intraday excursion required for limit fills
    quantity_expr: Optional[str] = None # Dynamic quantity expression (overrides qty_type/quantity)
    # Event-timed targets: {"next_open": formula, "this_close": formula} (target mode, Rust core, backtests)
    target_events: Optional[dict] = field(default=None, kw_only=True)
    exit_qty: Optional[str] = None      # Fraction of current position to exit (0..1)
    exit_limit_qty: Optional[str] = None
    exit_stop_qty: Optional[str] = None
    entry_score: Optional[str] = None    # Post-allocation fill priority
    qty_final: Optional[str] = None      # Final absolute entry shares
    setup_skip: Optional[str] = None
    entry_skip: Optional[str] = None
    entry_skip_each_bar: bool = field(default=False, kw_only=True)
    entry_trade_value: Optional[str] = field(default=None, kw_only=True)
    exit_trade_value: Optional[str] = field(default=None, kw_only=True)
    _selector_contract: Optional[dict[str, Any]] = field(default=None, repr=False)
    decision_timeframe: Optional[str] = field(default=None, kw_only=True)
    session: Optional[str] = field(default=None, kw_only=True)
    entry_order_tif: Optional[str] = field(default=None, kw_only=True)
    exit_limit_tif: Optional[str] = field(default=None, kw_only=True)
    exit_stop_tif: Optional[str] = field(default=None, kw_only=True)
    # RealTest Allocation formula basis (combined | own | start) and its constant factor
    allocation_basis: Optional[str] = field(default=None, kw_only=True)
    allocation_scale: float = field(default=1.0, kw_only=True)
    realtest_compounded: Optional[bool] = field(default=None, kw_only=True)
    realtest_drawdown_compounded: Optional[bool] = field(default=None, kw_only=True)
    # DECISIONS 196: IBKR execution algo for the market and limit entries (live only)
    exec: Optional[dict] = field(default=None, kw_only=True)

    def __post_init__(self):
        self.reduce = validate_strategy_reduce(self.reduce)
        for field_name in ("allow_missing_bar", "allow_no_volume"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{field_name} must be True, False, or None")
        from photontest.engine.strategy_clock import normalize_strategy_clock
        self.bar_size, self.decision_timeframe = normalize_strategy_clock(self.bar_size, self.decision_timeframe)
        if self.decision_timeframe is not None:
            if str(self.strategy_type).lower() == "python":
                raise ValueError("explicit decision clocks require the V3 declarative strategy path")
        if self.session is not None:
            session = str(self.session).strip()
            if not session:
                raise ValueError("session must be a non-empty named-session reference")
            self.session = session
        from photontest.order_timing import normalize_order_tif

        self.entry_order_tif = normalize_order_tif(
            self.entry_order_tif, field_name="entry_order_tif"
        )
        self.exit_limit_tif = normalize_order_tif(
            self.exit_limit_tif, field_name="exit_limit_tif"
        )
        self.exit_stop_tif = normalize_order_tif(
            self.exit_stop_tif, field_name="exit_stop_tif"
        )
    
    def to_dict(self) -> dict:
        result = {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__
            if not field_name.startswith("_")
        }
        for name in (
            "futures_margin", "roll_cost",
            "bar_size",
            "decision_timeframe",
            "daily_setup",
            "qty_price",
            "qty_round",
            "price_round",
            "open_slip",
            "close_slip",
            "limit_slip",
            "stop_slip",
            "owner_fees_in_out",
            "owner_cash_in_out",
            "allow_missing_bar",
            "allow_no_volume",
            "session",
            "entry_order_tif",
            "exit_limit_tif",
            "exit_stop_tif",
            "allocation_basis",
            "realtest_compounded",
            "realtest_drawdown_compounded",
            "entry_trade_value", "exit_trade_value",
            "ignore_dividends",
            "entry_skip_each_bar",
            "exec",
            "target_events",
        ):
            if result.get(name) is None or (
                name in ("ignore_dividends", "entry_skip_each_bar") and result[name] is False
            ):
                result.pop(name, None)
        if result.get("allocation_scale") == 1.0:
            result.pop("allocation_scale")
        # `bar` is the existing omitted/default lifetime.  Do not add it to
        # serialized configs, preserving legacy identity for explicit defaults.
        for name in ("entry_order_tif", "exit_limit_tif", "exit_stop_tif"):
            if result.get(name) == "bar":
                result.pop(name, None)
        if result.get("position_mode") == "orders":
            result.pop("position_mode")
        else:
            for field_name in ("side", "entry_setup", "exit_rule", "max_positions"):
                result.pop(field_name, None)
        return result
    
    @classmethod
    def from_dict(cls, d: dict) -> "StrategyConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
    
    def has_advanced_orders(self) -> bool:
        """Check if this strategy uses any advanced order types."""
        return any([
            self.entry_limit,
            self.entry_stop,
            self.exit_limit,
            self.exit_stop,
            self.exit_time,
            self.exit_limit_time,
            self.exit_stop_time,
            self.limit_extra,
            self.quantity_expr,
            self.exit_qty,
            self.exit_limit_qty,
            self.exit_stop_qty,
            self.entry_score,
            self.qty_final,
            self.qty_round,
            self.price_round,
        ])

@dataclass
class PortfolioConfig:
    """Configuration for a complete portfolio (can have multiple strategies)."""
    name: str
    description: str = ""
    strategies: list[StrategyConfig] = field(default_factory=list)
    selectors: dict[str, dict[str, Any]] = field(default_factory=dict)
    groups: list[dict] = field(default_factory=list)
    reporting_groups: list[dict] = field(default_factory=list)
    library: dict[str, str] = field(default_factory=dict)
    data_definitions: Optional[dict[str, dict[str, str]]] = field(default=None, kw_only=True)
    sessions: Optional[dict[str, str]] = field(default=None, kw_only=True)
    include_lists: Optional[dict[str, list[str]]] = field(default=None, kw_only=True)
    parameters: dict[str, Any] = field(default_factory=dict)
    realtest_source: Optional[dict[str, Any]] = None
    # StoreValue reads (data_sources.datasets.DatasetBinding.to_dict()), bound after the data loads
    datasets: Optional[dict[str, Any]] = None
    # Portfolio-level settings
    initial_capital: float = 100000.0
    account_model: str = "usd_cash_equities"
    data_source: str = "demo_etf"
    data_provenance: Optional[dict[str, Any]] = None
    start_date: str = "2020-01-01"
    end_date: str = "2024-01-01"
    # Step 2: default benchmark for comparisons (optional)
    benchmark_source: Optional[str] = None  # e.g. "yfinance:SPY"
    # Engine options (portfolio-level defaults)
    engine_options: dict = field(default_factory=dict)
    # Live trading hints (optional; ignored during backtest)
    live_hints: Optional[LiveHints] = None
    # Metadata
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    _normalized_selectors: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    
    def __post_init__(self):
        # Preserve timestamps when loading from disk; only set defaults when missing.
        now = datetime.now().isoformat()
        if self.created_at is None:
            self.created_at = now
        if self.updated_at is None:
            self.updated_at = now
        if self.sessions is not None:
            from photontest.realtest_source_models import normalize_session_definitions

            normalized, errors = normalize_session_definitions(self.sessions)
            if errors:
                raise ValueError("; ".join(errors))
            self.sessions = normalized
        if self.include_lists is not None:
            from photontest.realtest_source_models import normalize_include_lists

            normalized, errors = normalize_include_lists(self.include_lists)
            if errors:
                raise ValueError("; ".join(errors))
            self.include_lists = normalized
    
    def to_dict(self) -> dict:
        d = {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__
            if not field_name.startswith("_")
        }
        if d.get("data_definitions") is None:
            d.pop("data_definitions", None)
        if d.get("sessions") is None:
            d.pop("sessions", None)
        if d.get("include_lists") is None:
            d.pop("include_lists", None)
        if d.get("datasets") is None:
            d.pop("datasets", None)
        d["schema_version"] = PORTFOLIO_SCHEMA_VERSION
        d["strategies"] = [s.to_dict() if isinstance(s, StrategyConfig) else s for s in self.strategies]
        if self.live_hints is not None:
            d["live_hints"] = self.live_hints.to_dict()
        return d
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_dict(cls, d: dict) -> "PortfolioConfig":
        # Unknown keys are dropped below, which would silently run a holdout on the full range.
        holdout_fields = [key for key in ("holdout_start", "open_holdout", "reopen") if key in d]
        if holdout_fields:
            raise ConfigError(
                f"{', '.join(holdout_fields)} is not a portfolio field and cannot be honoured here; "
                "pass holdout_start to the research CLI or to optimize_portfolio / "
                "walk_forward_optimize_portfolio instead"
            )
        require_supported_portfolio_schema(d)
        if d.get("schema_version") is not None:
            d, notes = validate_portfolio_dict(
                d, strict=True, source="PortfolioConfig.from_dict"
            )
            structural_errors = [
                note
                for note in notes
                if note.level == "error" and note.message.startswith("unknown ")
            ]
            if structural_errors:
                details = "; ".join(
                    f"[{note.path}] {note.message}"
                    for note in structural_errors
                )
                raise ConfigError(f"Invalid versioned portfolio config: {details}")
        strategies = [StrategyConfig.from_dict(s) if isinstance(s, dict) else s 
                     for s in d.get("strategies", [])]
        lh_raw = d.get("live_hints")
        live_hints = LiveHints.from_dict(lh_raw) if isinstance(lh_raw, dict) else None
        return cls(
            name=d["name"],
            description=d.get("description", ""),
            strategies=strategies,
            selectors=dict(d.get("selectors", {}) or {}),
            groups=list(d.get("groups", []) or []),
            reporting_groups=list(d.get("reporting_groups", []) or []),
            library=dict(d.get("library", {}) or {}),
            data_definitions=(
                {
                    str(name): dict(definition)
                    for name, definition in (d.get("data_definitions") or {}).items()
                }
                if isinstance(d.get("data_definitions"), dict)
                else None
            ),
            sessions=(
                {str(name): str(declaration) for name, declaration in d.get("sessions", {}).items()}
                if isinstance(d.get("sessions"), dict)
                else None
            ),
            include_lists=(
                {
                    str(name): [str(symbol) for symbol in symbols]
                    for name, symbols in d.get("include_lists", {}).items()
                }
                if isinstance(d.get("include_lists"), dict)
                else None
            ),
            parameters=dict(d.get("parameters", {}) or {}),
            realtest_source=(
                dict(d["realtest_source"])
                if isinstance(d.get("realtest_source"), dict)
                else None
            ),
            datasets=dict(d["datasets"]) if isinstance(d.get("datasets"), dict) else None,
            initial_capital=d.get("initial_capital", 100000.0),
            account_model=d.get("account_model", "usd_cash_equities"),
            data_source=d.get("data_source", "demo_etf"),
            data_provenance=dict(d["data_provenance"]) if isinstance(d.get("data_provenance"), dict) else None,
            start_date=d.get("start_date", "2020-01-01"),
            end_date=d.get("end_date", "2024-01-01"),
            benchmark_source=d.get("benchmark_source"),
            engine_options=d.get("engine_options", {}),
            live_hints=live_hints,
            created_at=d.get("created_at"),
            updated_at=d.get("updated_at"),
            tags=d.get("tags", []),
            _normalized_selectors=dict(d.get("_normalized_selectors", {}) or {}),
        )
    
    @classmethod
    def from_json(cls, json_str: str) -> "PortfolioConfig":
        return cls.from_dict(json.loads(json_str))


def get_portfolio_expression_symbols(config: PortfolioConfig) -> set[str]:
    """Return user-defined expression symbols that travel with a portfolio."""
    symbols: set[str] = set()
    for key in (getattr(config, "library", None) or {}).keys():
        if isinstance(key, str) and key:
            symbols.add(key)
    return symbols

def _load_shared_domain_demo(name: str) -> PortfolioConfig:
    from photontest.examples.catalog import example_resource

    payload = json.loads(example_resource("strategy_library_presets.json").read_text(encoding="utf-8"))
    return PortfolioConfig.from_dict(payload["domain_demos"][name])


# Demo keys remain stable while their configs come from the shared starter catalog.
DEMO_PORTFOLIOS = {
    "MomentumDemo": _load_shared_domain_demo("MomentumDemo"),
    "MeanReversionDemo": _load_shared_domain_demo("MeanReversionDemo"),
}

def _load_strategy_library_presets() -> dict[str, PortfolioConfig]:
    """Load strategy library presets as PortfolioConfig objects."""
    try:
        from examples.strategy_library import STRATEGY_LIBRARY_PRESETS
        presets = {}
        for name, config_dict in STRATEGY_LIBRARY_PRESETS.items():
            strategies = [StrategyConfig.from_dict(s) for s in config_dict.get("strategies", [])]
            presets[name] = PortfolioConfig(
                name=config_dict["name"],
                description=config_dict.get("description", ""),
                account_model=config_dict.get("account_model", "usd_cash_equities"),
                strategies=strategies,
                groups=list(config_dict.get("groups", []) or []),
                reporting_groups=list(config_dict.get("reporting_groups", []) or []),
                library=dict(config_dict.get("library", {}) or {}),
                data_source=config_dict.get("data_source", "demo_etf"),
                data_provenance=(
                    dict(config_dict["data_provenance"])
                    if isinstance(config_dict.get("data_provenance"), dict)
                    else None
                ),
                start_date=config_dict.get("start_date", "2015-01-01"),
                end_date=config_dict.get("end_date", "2024-01-01"),
                initial_capital=config_dict.get("initial_capital", 100000.0),
                benchmark_source=config_dict.get("benchmark_source"),
                engine_options=config_dict.get("engine_options", {}),
                tags=list(config_dict.get("tags", []) or []),
            )
        return presets
    except ModuleNotFoundError as exc:
        # ``examples`` is intentionally source-only and absent from installed wheels.
        if exc.name == "examples" or str(exc.name or "").startswith("examples."):
            return {}
        warnings.warn(
            f"Strategy library presets unavailable: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return {}
    except ImportError as exc:
        warnings.warn(
            f"Strategy library presets unavailable: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return {}

# Strategy library portfolios (loaded on demand)
STRATEGY_LIBRARY_PORTFOLIOS: dict[str, PortfolioConfig] = {}

def get_all_builtin_portfolios() -> dict[str, PortfolioConfig]:
    """Get all built-in portfolios (demos + strategy library)."""
    global STRATEGY_LIBRARY_PORTFOLIOS
    if not STRATEGY_LIBRARY_PORTFOLIOS:
        STRATEGY_LIBRARY_PORTFOLIOS = _load_strategy_library_presets()
    return {**DEMO_PORTFOLIOS, **STRATEGY_LIBRARY_PORTFOLIOS}

def is_builtin_portfolio(name: str) -> bool:
    """Check if a portfolio name is a built-in (read-only)."""
    return name in get_all_builtin_portfolios()
