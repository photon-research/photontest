"""
Basic Performance Metrics - Core backtesting statistics
"""
import numpy as np
from typing import Dict, Any

from .calculator import start_money

class BasicMetrics:
    """Basic performance metrics calculation"""
    
    def __init__(self, calculator):
        self.calc = calculator
    
    def calculate(self) -> Dict[str, Any]:
        """Calculate all basic metrics"""
        metrics = {}
        
        # Core period and time calculations
        metrics['Periods'] = self.calc.periods
        metrics['PeriodsPerYear'] = self.calc.periods_per_year  # annualization basis: 252, or 365 on 24/7 data
        metrics['NetProfit'] = self._net_profit()
        
        # Time-based calculations
        years = self._calculate_years()
        metrics['_years'] = years
        
        # Return calculations
        metrics['ROR'] = self._calculate_ror(years)
        metrics['ROR_1y'] = self._calculate_ror_1y()
        
        # Drawdown metrics
        metrics['MaxDD'] = -self.calc.max_dd_pct
        metrics['MaxDD_1y'] = self._calculate_max_dd_1y()
        
        # MAR (Return/Drawdown ratio)
        metrics['MAR'] = self._calculate_mar(metrics['ROR'], metrics['MaxDD'])
        metrics['MAR_1y'] = self._calculate_mar(metrics['ROR_1y'], metrics['MaxDD_1y'])
        
        # Exposure metrics
        metrics['AvgExp'] = self._avg_exposure()
        metrics['AvgExp_1y'] = self._avg_exposure_1y()
        metrics['MaxExp'] = self._max_exposure()
        
        return metrics
    
    def _net_profit(self) -> float:
        """Net profit calculation"""
        if self.calc.results.get("realtest_compounded") is not None:
            return float(np.sum(self.calc.results["realtest_period_profit"]))
        return self.calc.net_profit
    
    def _calculate_years(self) -> float:
        """Calculate years in backtest period"""
        if self.calc.results.get("realtest_compounded") is not None:
            import pandas as pd
            first = self.calc.results.get("realtest_first_entry_date")
            # Intraday RealTest accounting reports per session (intraday_aggregation): its session dates.
            dates = self.calc.results.get("realtest_period_dates", self.calc.results.get("bar_dates"))
            if first is None or dates is None or not len(dates):
                return float("nan")
            return round((pd.Timestamp(dates[-1]) - pd.Timestamp(first)).total_seconds() / (86400 * 365.25), 6)
        if self.calc.periods <= 1:
            return 1.0 / self.calc.periods_per_year
        return self.calc.periods / self.calc.periods_per_year
    
    def _calculate_ror(self, years: float) -> float:
        """Rate of Return (annualized)"""
        if self.calc.results.get("realtest_compounded") is not None:
            if not np.isfinite(years) or years < 0:
                return float("nan")
            if years == 0:
                return 0.0  # Native final_entry: a fill on test end has zero ROR.
            start = start_money(self.calc.results)
            if start <= 0:
                return 0.0
            import pandas as pd
            dates = pd.DatetimeIndex(self.calc.results.get("realtest_period_dates", self.calc.results["bar_dates"]))
            first_date = pd.Timestamp(self.calc.results["realtest_first_entry_date"])
            first = int(dates.searchsorted(first_date))
            if not self.calc.results["realtest_compounded"]:  # from the first trade day on, as the years: interest may come before
                return float(np.sum(self.calc.results["realtest_period_profit"][first:])) / start / years
            # Growth runs from the first entry bar's close; a window opening on a held position
            # (first entry before its bars) keeps its first bar's return.
            if len(dates) == 0 or first_date >= dates[0]:
                first += 1
            growth = float(np.prod(1.0 + self.calc.returns[first:]))
            return -1.0 if growth <= 0.0 else growth ** (1.0 / years) - 1.0
        if years <= 0 or self.calc.initial_capital <= 0:
            return 0.0

        # Use float() to avoid numpy scalar propagation into complex when
        # raising negative values to fractional powers.
        total_return = float(self.calc.final_equity) / float(self.calc.initial_capital) - 1.0
        base = 1.0 + total_return

        # If the account went to or below zero, CAGR is not defined in the
        # usual sense; clamp to -100% rather than returning complex values.
        if base <= 0.0:
            return -1.0

        if years >= 1.0:
            # Compound annual growth rate
            return base ** (1.0 / years) - 1.0
        else:
            # Annualized simple return for periods < 1 year
            return total_return / years
    
    def _calculate_ror_1y(self) -> float:
        """1-year rolling return"""
        if self.calc.periods < self.calc.periods_per_year:
            return self._calculate_ror(self._calculate_years())
        
        # Get equity from 1 year ago
        per_1y = min(self.calc.periods_per_year, self.calc.periods - 1)
        if self.calc.results.get("realtest_compounded") is not None:
            start = start_money(self.calc.results)
            if start <= 0:
                return 0.0
            if not self.calc.results["realtest_compounded"]:
                profits = np.asarray(self.calc.results["realtest_period_profit"], dtype=float)
                return float(np.sum(profits[-per_1y:])) / start
            return float(np.prod(1.0 + self.calc.returns[-per_1y:])) - 1.0
        equity_1y_ago = self.calc.equity_curve[-per_1y - 1]
        current_equity = self.calc.equity_curve[-1]
        
        if equity_1y_ago <= 0:
            return 0.0
        
        return (current_equity / equity_1y_ago) - 1
    
    def _calculate_max_dd_1y(self) -> float:
        """Maximum drawdown over last 1 year"""
        if self.calc.periods < self.calc.periods_per_year:
            return -self.calc.max_dd_pct
        
        per_1y = min(self.calc.periods_per_year, len(self.calc.drawdown_pct))
        recent_dd = self.calc.drawdown_pct[-per_1y:]
        return -np.min(recent_dd)
    
    def _calculate_mar(self, ror: float, max_dd: float) -> float:
        """MAR ratio with fractional return and percentage-point drawdown inputs."""
        if max_dd <= 0:
            return 0.0 if ror <= 0 else float('inf')
        return ror / (max_dd / 100.0)
    
    def _avg_exposure(self) -> float:
        """Average exposure over entire period"""
        if len(self.calc.exposure) == 0:
            return 0.0
        return np.mean(self.calc.exposure) * 100
    
    def _avg_exposure_1y(self) -> float:
        """Average exposure over last 1 year"""
        if len(self.calc.exposure) == 0:
            return 0.0
        
        per_1y = min(self.calc.periods_per_year, len(self.calc.exposure))
        recent_exposure = self.calc.exposure[-per_1y:]
        if self.calc.results.get("gross_exposure_frac_bars") is not None:
            from .intraday_aggregation import _aligned_session_labels

            dates = self.calc.results["bar_dates"]
            cache = self.calc._session_cache
            labels = (_aligned_session_labels(self.calc.results, dates) if cache is None else
                      cache.align(self.calc.results, dates)[1])
            sessions = self.calc.results["daily_dates"][-self.calc.periods_per_year:]
            recent_exposure = self.calc.exposure[np.isin(labels, sessions)]
        return np.mean(recent_exposure) * 100
    
    def _max_exposure(self) -> float:
        """Maximum exposure during backtest"""
        if len(self.calc.exposure) == 0:
            return 0.0
        return np.max(self.calc.exposure) * 100
