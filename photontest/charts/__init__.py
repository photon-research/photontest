"""
PhotonTest Charts Module - Professional financial visualization.

Chart implementations depend on the optional ``plot`` extra. This package keeps
the public chart API importable from the base install and loads Plotly-backed
modules only when a chart class or convenience creator is actually used.
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORTS = {
    "ChartEngine": (".core", "ChartEngine"),
    "ChartTheme": (".core", "ChartTheme"),
    "set_default_chart_theme": (".core", "set_default_chart_theme"),
    "EquityCurveChart": (".equity_curves", "EquityCurveChart"),
    "DrawdownChart": (".drawdown_analysis", "DrawdownChart"),
    "ReturnsChart": (".returns_analysis", "ReturnsChart"),
    "TradeChart": (".trade_analysis", "TradeChart"),
    "RiskChart": (".risk_analysis", "RiskChart"),
    "PortfolioChart": (".portfolio_charts", "PortfolioChart"),
    "PerformanceDashboard": (".dashboard", "PerformanceDashboard"),
}

__all__ = [
    "ChartEngine",
    "ChartTheme",
    "set_default_chart_theme",
    "EquityCurveChart",
    "DrawdownChart",
    "ReturnsChart",
    "TradeChart",
    "RiskChart",
    "PortfolioChart",
    "PerformanceDashboard",
    "create_equity_chart",
    "create_drawdown_chart",
    "create_returns_chart",
    "create_trade_chart",
    "create_risk_chart",
    "create_portfolio_chart",
    "create_dashboard",
    "create_portfolio_equity_percent",
    "create_portfolio_equity_percent_rtstats",
]


def _raise_plot_extra(exc: ModuleNotFoundError) -> None:
    missing = (exc.name or "").split(".", 1)[0]
    if missing == "plotly":
        raise ImportError(
            "PhotonTest charting requires the optional plot dependencies. "
            "Install with `pip install 'photontest[plot]'`."
        ) from exc
    raise exc


def _load_export(name: str) -> Any:
    module_name, attr = _EXPORTS[name]
    try:
        module = importlib.import_module(module_name, __name__)
    except ModuleNotFoundError as exc:
        _raise_plot_extra(exc)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return _load_export(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def create_equity_chart(results, metrics=None, **kwargs):
    """Create equity curve chart from backtest results."""
    chart = _load_export("EquityCurveChart")()
    return chart.create(results, metrics, **kwargs)


def create_drawdown_chart(results, metrics=None, **kwargs):
    """Create drawdown analysis chart from backtest results."""
    chart = _load_export("DrawdownChart")()
    return chart.create(results, metrics, **kwargs)


def create_returns_chart(results, metrics=None, **kwargs):
    """Create returns analysis chart from backtest results."""
    chart = _load_export("ReturnsChart")()
    return chart.create(results, metrics, **kwargs)


def create_trade_chart(results, metrics=None, **kwargs):
    """Create trade analysis chart from backtest results."""
    chart = _load_export("TradeChart")()
    return chart.create(results, metrics, **kwargs)


def create_risk_chart(results, metrics=None, **kwargs):
    """Create risk analysis chart from backtest results."""
    chart = _load_export("RiskChart")()
    return chart.create(results, metrics, **kwargs)


def create_portfolio_chart(portfolio_results, portfolio_metrics=None, **kwargs):
    """Create portfolio comparison chart."""
    chart = _load_export("PortfolioChart")()
    return chart.create(portfolio_results, portfolio_metrics, **kwargs)


def create_dashboard(results, metrics=None, **kwargs):
    """Create comprehensive performance dashboard."""
    dashboard = _load_export("PerformanceDashboard")()
    return dashboard.create(results, metrics, **kwargs)


def create_portfolio_equity_percent(
    strategy_results,
    portfolio_result=None,
    show_components: bool = True,
    weight_mode: str = "standalone",
    **kwargs,
):
    """Create multi-strategy equity chart in percentage space."""
    chart = _load_export("EquityCurveChart")()
    return chart.create_multi_strategy_percent(
        strategy_results,
        portfolio_result=portfolio_result,
        show_components=show_components,
        weight_mode=weight_mode,
        **kwargs,
    )


def create_portfolio_equity_percent_rtstats(
    strategy_results,
    portfolio_result=None,
    show_components: bool = True,
    weight_mode: str = "standalone",
    **kwargs,
):
    """Create multi-strategy equity chart from RealTest-style stats equity."""
    chart = _load_export("EquityCurveChart")()
    return chart.create_multi_strategy_percent_rtstats(
        strategy_results,
        portfolio_result=portfolio_result,
        show_components=show_components,
        weight_mode=weight_mode,
        **kwargs,
    )
