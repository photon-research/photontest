"""
PhotonTest Metrics Submodule - Comprehensive performance analysis and statistics

Provides RealTest-compatible metrics calculation for all PhotonTest engine outputs.
Supports single strategy, portfolio, and sub-portfolio analysis.
"""

from .calculator import MetricsCalculator
from .basic_metrics import BasicMetrics
from .risk_metrics import RiskMetrics
from .trade_metrics import TradeMetrics
from .advanced_metrics import AdvancedMetrics
from .portfolio_metrics import PortfolioMetrics
from .reporting import (
    calculate_metrics as _calculate_metrics_impl,
    calculate_portfolio_metrics as _calculate_portfolio_metrics_impl,
    calculate_stats,
    PortfolioReport,
    build_portfolio_report,
    show_portfolio_report,
)

__all__ = [
    'MetricsCalculator',
    'BasicMetrics',
    'RiskMetrics',
    'TradeMetrics',
    'AdvancedMetrics',
    'PortfolioMetrics',
    'calculate_metrics',
    'calculate_portfolio_metrics',
    'calculate_stats',
    'PortfolioReport',
    'build_portfolio_report',
    'show_portfolio_report',
]


def calculate_metrics(results, risk_free_rate=0.0, periods_per_year=None):
    """
    Backwards-compatible wrapper for comprehensive metrics calculation.

    The actual implementation lives in ``reporting.calculate_metrics`` to
    avoid circular imports.
    """
    return _calculate_metrics_impl(
        results,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )


def calculate_portfolio_metrics(portfolio_results, risk_free_rate=0.0, periods_per_year=None, *, portfolio_result=None):
    """
    Backwards-compatible wrapper for portfolio-level metrics calculation.

    The actual implementation lives in ``reporting.calculate_portfolio_metrics``.
    """
    return _calculate_portfolio_metrics_impl(
        portfolio_results,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
        portfolio_result=portfolio_result,
    )
