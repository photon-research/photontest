"""
Risk Metrics - Volatility, Sharpe, Sortino, VaR and other risk measures

Invariants / gotchas:
- Returns are proportional (decimal) returns; risk_free_rate is annual **fraction** (0.05 = 5%).
- Sortino uses downside deviation of **excess** returns with RMS: sqrt(E[min(0, r_excess)^2]).
- Intraday results should be daily-aggregated upstream (MetricsCalculator) before risk metrics.
"""
import numpy as np
from typing import Dict, Any


def population_skew(values) -> float:
    """Biased (population) skewness, equivalent to ``scipy.stats.skew`` defaults.

    Defined locally because importing ``scipy.stats`` costs about 3.07 s and this was
    its only use in the package, which put a third of ``import photontest``'s 8.94 s
    behind a single moment calculation (PERF-B1/PERF-B2).

    ``g1 = m3 / m2**1.5`` over the mean-centred moments. Equivalence with SciPy is
    pinned by test rather than assumed.
    """
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return float("nan")
    deviations = x - x.mean()
    m2 = np.mean(deviations ** 2)
    if m2 == 0:
        # SciPy yields 0 for a constant sample rather than dividing by zero.
        return 0.0
    m3 = np.mean(deviations ** 3)
    return float(m3 / m2 ** 1.5)


def realtest_sharpe(returns, periods_per_year: float) -> float:
    """RealTest accounting's Sharpe (the testlist's, Wave D2): the period returns from the first
    entry, stored to six decimals as RealTest's statistics (half away from zero, S.NetPct), population
    deviation, no risk-free rate. One calculation for the testlist, PhotonDesk and sweeps; native
    testlist receipts show the six-decimal returns (54.99, not 54.98 unrounded)."""
    returns = np.asarray(returns, dtype=float)
    if not len(returns):
        return float("nan")
    returns = np.copysign(np.floor(np.abs(returns) * 1e6 + .5), returns) * 1e-6
    deviation = float(np.std(returns))
    return float(np.sqrt(periods_per_year) * np.mean(returns) / deviation) if deviation else 0.0


class RiskMetrics:
    """Risk and volatility metrics calculation"""
    
    def __init__(self, calculator):
        self.calc = calculator
    
    def calculate(self) -> Dict[str, Any]:
        """Calculate all risk metrics"""
        metrics = {}
        
        # Volatility measures
        metrics['Volatility'] = self._volatility()
        metrics['Volatility_1Y'] = self._volatility_1y()
        
        # Sharpe ratio
        metrics['Sharpe'] = self._sharpe_ratio()
        metrics['Sharpe_1y'] = self._sharpe_ratio_1y()
        
        # Sortino ratio
        metrics['Sortino'] = self._sortino_ratio()
        metrics['Sortino_1y'] = self._sortino_ratio_1y()
        
        # Value at Risk
        metrics['VaR99'] = self._var_99()
        metrics['VaR99_1Y'] = self._var_99_1y()
        
        # Skewness
        metrics['Skew'] = self._skewness()
        
        # Ulcer Index and ROR to Ulcer ratio
        metrics['_UlcerIndex_Overall'] = self._ulcer_index()
        metrics['RorToUlcerIndex'] = self._ror_to_ulcer()
        metrics['_UlcerIndex_1y'] = self._ulcer_index_1y()
        metrics['RorToUlcerIndex_1y'] = self._ror_to_ulcer_1y()
        
        return metrics
    
    def _volatility(self) -> float:
        """Annualized volatility in percent (uses proportional returns internally)."""
        if len(self.calc.returns) <= 1:
            return 0.0
        std_dev = np.std(self.calc.returns, ddof=1)
        return std_dev * np.sqrt(self.calc.periods_per_year) * 100.0
    
    def _volatility_1y(self) -> float:
        """1-year rolling volatility in percent (uses proportional returns internally)."""
        if len(self.calc.returns) <= 1:
            return 0.0
        per_1y = min(self.calc.periods_per_year, len(self.calc.returns))
        recent_returns = self.calc.returns[-per_1y:]
        if len(recent_returns) <= 1:
            return 0.0
        std_dev = np.std(recent_returns, ddof=1)
        return std_dev * np.sqrt(self.calc.periods_per_year) * 100.0
    
    def _sharpe_ratio(self) -> float:
        """Sharpe ratio calculation"""
        if self.calc.results.get("realtest_compounded") is not None:
            import pandas as pd
            first_date = self.calc.results.get("realtest_first_entry_date")
            dates = self.calc.results.get("realtest_period_dates", self.calc.results.get("bar_dates"))
            if first_date is None or dates is None or not len(dates):
                return float("nan")
            first = int(pd.DatetimeIndex(dates).searchsorted(pd.Timestamp(first_date)))
            return realtest_sharpe(self.calc.returns[first:], self.calc.periods_per_year)
        if len(self.calc.net_pct) <= 1:
            return 0.0
        
        # Use proportional returns for Sharpe to avoid unit mismatch with risk-free (fraction)
        std_dev = np.std(self.calc.returns, ddof=1)
        if std_dev == 0:
            return 0.0
        
        risk_free_rate_per_period = self.calc.risk_free_rate / self.calc.periods_per_year
        excess_returns = self.calc.returns - risk_free_rate_per_period
        avg_excess_return = np.mean(excess_returns)
        
        return np.sqrt(self.calc.periods_per_year) * avg_excess_return / std_dev
    
    def _sharpe_ratio_1y(self) -> float:
        """1-year Sharpe ratio"""
        if len(self.calc.net_pct) <= 1:
            return 0.0
        
        per_1y = min(self.calc.periods_per_year, len(self.calc.returns))
        recent_returns = self.calc.returns[-per_1y:]
        
        if len(recent_returns) <= 1:
            return 0.0
        
        std_dev = np.std(recent_returns, ddof=1)
        if std_dev == 0:
            return 0.0
        
        risk_free_rate_per_period = self.calc.risk_free_rate / self.calc.periods_per_year
        excess_returns = recent_returns - risk_free_rate_per_period
        avg_excess_return = np.mean(excess_returns)
        
        return np.sqrt(self.calc.periods_per_year) * avg_excess_return / std_dev
    
    def _sortino_ratio(self) -> float:
        """Sortino ratio (using downside deviation)"""
        if len(self.calc.net_pct) <= 1:
            return 0.0
        risk_free_rate_per_period = self.calc.risk_free_rate / self.calc.periods_per_year
        excess_returns = self.calc.returns - risk_free_rate_per_period
        downside = np.minimum(0.0, excess_returns)
        downside_dev = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        if downside_dev == 0.0:
            return 0.0 if float(np.mean(excess_returns)) <= 0.0 else float("inf")
        avg_excess = float(np.mean(excess_returns))
        return float(np.sqrt(self.calc.periods_per_year) * avg_excess / downside_dev)
    
    def _sortino_ratio_1y(self) -> float:
        """1-year Sortino ratio"""
        if len(self.calc.net_pct) <= 1:
            return 0.0
        
        per_1y = min(self.calc.periods_per_year, len(self.calc.returns))
        recent_returns = self.calc.returns[-per_1y:]
        
        if len(recent_returns) <= 1:
            return 0.0
        
        risk_free_rate_per_period = self.calc.risk_free_rate / self.calc.periods_per_year
        excess_returns = recent_returns - risk_free_rate_per_period
        downside = np.minimum(0.0, excess_returns)
        downside_dev = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        if downside_dev == 0.0:
            return 0.0 if float(np.mean(excess_returns)) <= 0.0 else float("inf")
        avg_excess = float(np.mean(excess_returns))
        return float(np.sqrt(self.calc.periods_per_year) * avg_excess / downside_dev)
    
    def _var_99(self) -> float:
        """Value at Risk 99% (1st percentile) using proportional returns"""
        if len(self.calc.returns) == 0:
            return 0.0
        return -np.percentile(self.calc.returns, 1)
    
    def _var_99_1y(self) -> float:
        """1-year Value at Risk 99% using proportional returns"""
        if len(self.calc.returns) == 0:
            return 0.0
        per_1y = min(self.calc.periods_per_year, len(self.calc.returns))
        recent_returns = self.calc.returns[-per_1y:]
        if len(recent_returns) == 0:
            return 0.0
        return -np.percentile(recent_returns, 1)
    
    def _skewness(self) -> float:
        """Return distribution skewness"""
        if len(self.calc.net_pct) <= 2:
            return 0.0
        
        return population_skew(self.calc.net_pct)
    
    def _ulcer_index(self) -> float:
        """Ulcer Index - RMS of drawdowns"""
        if len(self.calc.drawdown_pct) == 0:
            return 0.0
        
        # Convert to positive values for calculation
        dd_positive = -self.calc.drawdown_pct
        sum_sq = np.sum(dd_positive ** 2)
        return np.sqrt(sum_sq / len(dd_positive))
    
    def _ulcer_index_1y(self) -> float:
        """1-year Ulcer Index"""
        if len(self.calc.drawdown_pct) == 0:
            return 0.0
        
        per_1y = min(self.calc.periods_per_year, len(self.calc.drawdown_pct))
        recent_dd = self.calc.drawdown_pct[-per_1y:]
        
        if len(recent_dd) == 0:
            return 0.0
        
        # Convert to positive values for calculation
        dd_positive = -recent_dd
        sum_sq = np.sum(dd_positive ** 2)
        return np.sqrt(sum_sq / len(dd_positive))
    
    def _ror_to_ulcer(self) -> float:
        """ROR to Ulcer Index ratio"""
        ulcer = self._ulcer_index()
        if ulcer == 0:
            return 0.0

        if self.calc.results.get("realtest_compounded") is not None:
            from .basic_metrics import BasicMetrics
            basic = BasicMetrics(self.calc)
            return basic._calculate_ror(basic._calculate_years()) / (ulcer / 100.0)
        
        # Get ROR from basic metrics calculation
        years = float(self.calc.periods) / float(self.calc.periods_per_year)
        if years <= 0.0 or self.calc.initial_capital <= 0:
            return 0.0

        total_return = float(self.calc.final_equity) / float(self.calc.initial_capital) - 1.0
        base = 1.0 + total_return
        if years >= 1.0:
            if base <= 0.0:
                ror = -1.0
            else:
                ror = base ** (1.0 / years) - 1.0
        else:
            ror = total_return / years
        
        return ror / (ulcer / 100.0)
    
    def _ror_to_ulcer_1y(self) -> float:
        """1-year ROR to Ulcer Index ratio"""
        ulcer_1y = self._ulcer_index_1y()
        if ulcer_1y == 0:
            return 0.0

        if self.calc.results.get("realtest_compounded") is not None:
            from .basic_metrics import BasicMetrics
            return BasicMetrics(self.calc)._calculate_ror_1y() / (ulcer_1y / 100.0)
        
        # Calculate 1-year ROR
        if self.calc.periods < self.calc.periods_per_year:
            years = float(self.calc.periods) / float(self.calc.periods_per_year)
            total_return = float(self.calc.final_equity) / float(self.calc.initial_capital) - 1.0
            base = 1.0 + total_return
            if years <= 0.0:
                ror_1y = 0.0
            elif base <= 0.0:
                ror_1y = -1.0
            else:
                ror_1y = total_return / years
        else:
            per_1y = min(self.calc.periods_per_year, self.calc.periods - 1)
            equity_1y_ago = self.calc.equity_curve[-per_1y - 1]
            current_equity = self.calc.equity_curve[-1]
            ror_1y = (current_equity / equity_1y_ago) - 1 if equity_1y_ago > 0 else 0.0
        
        return ror_1y / (ulcer_1y / 100.0)
