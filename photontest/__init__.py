# SPDX-License-Identifier: MIT
"""
PhotonTest - High-performance backtesting framework with declarative strategies
"""

__version__ = "0.12.2"

# Import available modules
from . import data
from .data import load_csv, load_yfinance, load_yfinance_multiple, prepare_multiindex_data, load_crypto_csv, load_multi_symbol_csv, load_flexdata
from .advanced_strategy import AdvancedStrategy
from .shared_cache import SharedDataCache
from .python_strategy import PythonParameter, PythonStrategy, PythonStrategyContractError
from .python_strategy_registry import (
    create_python_strategy,
    discover_python_strategies,
    list_python_strategies,
    python_strategy_load_errors,
    register_python_strategy,
)
from .result_helpers import summary, trades_frame

# Import metrics module
from . import metrics
from .metrics import (
    calculate_metrics,
    calculate_portfolio_metrics,
    MetricsCalculator,
    calculate_stats,
    PortfolioReport,
    build_portfolio_report,
    show_portfolio_report,
)

# --- Lazy public attributes (PEP 562) -------------------------------------------
#
# These names stay part of the public API and behave identically; they are simply
# resolved on first access instead of at import time.
#
# Eagerly importing them cost about 4 s of an 8.94 s `import photontest`
# (PERF-B1/PERF-B2):
#   * (historical) the removed V0 `engine_advanced` chained through the legacy engines at
#     roughly 1.93 s per import, so every caller paid for an engine nobody ran;
#   * `charts` pulls the plotting stack, which most programmatic callers never touch.
#
# Keep this mapping in step with `__all__`; `tests/test_lazy_public_api.py` enforces
# that they agree and that each name still resolves.

_LAZY_ATTRS: dict[str, str] = {
    # attribute name -> submodule providing it
    "run_backtest": "engine_advanced_fast",
    "run_backtest_advanced_fast": "engine_advanced_fast",  # the older name of run_backtest
    "run_rts": "realtest_execution",
    "robust": "research.robust",
    "signal": "research.signal_report",
    "data_check": "app_services.services.data_quality",
    "run_backtest_protocol": "engine.python_portfolio",
    "backtest_weights": "weights_backtest",
    "create_equity_chart": "charts",
    "create_drawdown_chart": "charts",
    "create_returns_chart": "charts",
    "create_trade_chart": "charts",
    "create_risk_chart": "charts",
    "create_portfolio_chart": "charts",
    "create_dashboard": "charts",
    "create_portfolio_equity_percent": "charts",
    "Column": "columns",
    "column": "columns",
    "Learn": "learn.spec",
    "latest_weights": "tree",
    "weights": "tree",
    "write_series_value": "series",
    "write_report": "cli_results",
    "compare_trades": "research.compare_trades",
}

#: Submodules reachable as attributes without being imported eagerly.
_LAZY_SUBMODULES = frozenset(
    {"charts", "engine_advanced_fast", "tree"}
)


def __getattr__(name: str):
    """Resolve heavy public attributes on first use."""
    import importlib

    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in {"run_backtest_advanced", "engine_advanced"}:
        # Tombstone, not silence: the V0 reference engine was removed with V1 on 2026-07-30.
        from photontest.engine_advanced_fast import V1_REMOVED_MESSAGE

        raise AttributeError(f"photontest.{name} was removed: {V1_REMOVED_MESSAGE}")
    submodule = _LAZY_ATTRS.get(name)
    if submodule is not None:
        value = getattr(importlib.import_module(f".{submodule}", __name__), name)
        globals()[name] = value  # cache so later access is a plain global lookup
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _LAZY_SUBMODULES)

__all__ = [
    "data", 
    "load_csv", 
    "load_yfinance", 
    "load_yfinance_multiple", 
    "prepare_multiindex_data",
    "load_crypto_csv",
    "load_multi_symbol_csv",
    "load_flexdata",
    "AdvancedStrategy",
    "run_backtest",
    "run_backtest_advanced_fast",
    "run_rts",
    "SharedDataCache",
    "PythonStrategy",
    "PythonParameter",
    "PythonStrategyContractError",
    "register_python_strategy",
    "create_python_strategy",
    "discover_python_strategies",
    "list_python_strategies",
    "python_strategy_load_errors",
    "run_backtest_protocol",
    "backtest_weights",
    "robust",
    "signal",
    "data_check",
    "summary",
    "trades_frame",
    "write_report",
    "compare_trades",
    "metrics",
    "calculate_metrics",
    "calculate_stats",
    "calculate_portfolio_metrics", 
    "MetricsCalculator",
    "PortfolioReport",
    "build_portfolio_report",
    "show_portfolio_report",
    "charts",
    "create_equity_chart",
    "create_drawdown_chart", 
    "create_returns_chart",
    "create_trade_chart",
    "create_risk_chart",
    "create_portfolio_chart",
    "create_dashboard",
    "create_portfolio_equity_percent",
    "Column",
    "column",
    "Learn",
    "tree",
    "weights",
    "latest_weights",
    "write_series_value",
]
