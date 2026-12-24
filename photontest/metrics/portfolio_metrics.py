"""
Portfolio Metrics - Aggregated metrics for multi-strategy portfolios
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Union
from .calculator import MetricsCalculator, calendar_periods_per_year

class PortfolioMetrics:
    """Portfolio-level metrics aggregation"""
    
    def __init__(self, portfolio_results: Union[List[Dict], Dict], 
                 risk_free_rate: float = 0.0, periods_per_year: Optional[int] = None,
                 *, portfolio_result: Dict[str, Any] | None = None):
        """
        Initialize portfolio metrics calculator
        
        Args:
            portfolio_results: List of strategy results or portfolio engine results
            portfolio_result: Required authoritative portfolio result when passing a list
            risk_free_rate: Annual risk-free rate
            periods_per_year: Explicit annualization basis; None lets each result use its
                data calendar (MetricsCalculator)
        """
        self.risk_free_rate = risk_free_rate
        
        # Handle different input formats
        if isinstance(portfolio_results, dict):
            # Single portfolio result
            self.portfolio_result = portfolio_results
            self.strategy_results = []
        elif isinstance(portfolio_results, list):
            # List of individual strategy results
            self.strategy_results = [
                result for result in portfolio_results if not result.get("is_tracker", False)
            ]
            if portfolio_result is None:
                raise ValueError("portfolio_result is required for strategy lists; equity curves cannot be aligned by position")
            self.portfolio_result = portfolio_result
        else:
            raise ValueError("portfolio_results must be dict or list of dicts")

        # None: each result annualizes on its own data calendar; the attribute reports the book's basis.
        self._explicit_periods_per_year = periods_per_year
        base = self.portfolio_result or (self.strategy_results[0] if self.strategy_results else {})
        self.periods_per_year = (int(periods_per_year) if periods_per_year is not None else calendar_periods_per_year(
            base.get("bar_dates"), base.get("trading_days_per_year"), base.get("session_labels")))

        # Create individual calculators for each strategy
        self.strategy_calculators = [
            MetricsCalculator(result, risk_free_rate, periods_per_year) for result in self.strategy_results
        ]
    
    def calculate_all(self) -> Dict[str, Any]:
        """Calculate comprehensive portfolio metrics"""
        return self._calculate_unified_portfolio()
    
    def _calculate_unified_portfolio(self) -> Dict[str, Any]:
        """Calculate metrics for unified portfolio result"""
        # Use standard calculator for unified portfolio
        calc = MetricsCalculator(self.portfolio_result, self.risk_free_rate, self._explicit_periods_per_year)
        metrics = calc.calculate_all()
        
        # Add portfolio-specific metrics
        metrics.update(self._strategy_aggregation_metrics())
        metrics.update(self._portfolio_specific_metrics(calc))
        
        return metrics
    
    def _strategy_aggregation_metrics(self) -> Dict[str, Any]:
        """Calculate aggregated metrics across strategies"""
        metrics = {}
        
        if not self.strategy_calculators:
            return metrics
        
        # Strategy count
        metrics['StrategyCount'] = len(self.strategy_calculators)
        
        # Individual strategy metrics
        strategy_metrics = []
        for calc in self.strategy_calculators:
            strat_metrics = calc.calculate_all()
            strat_metrics['strategy_name'] = calc.strategy_name
            strategy_metrics.append(strat_metrics)
        
        metrics['StrategyMetrics'] = strategy_metrics
        
        # Aggregated statistics
        rors = [sm.get('ROR', 0) for sm in strategy_metrics]
        sharpes = [sm.get('Sharpe', 0) for sm in strategy_metrics]
        max_dds = [sm.get('MaxDD', 0) for sm in strategy_metrics]
        
        metrics['AvgStrategyROR'] = np.mean(rors) if rors else 0.0
        metrics['MedianStrategyROR'] = np.median(rors) if rors else 0.0
        metrics['AvgStrategySharpe'] = np.mean(sharpes) if sharpes else 0.0
        metrics['WorstStrategyDD'] = np.max(max_dds) if max_dds else 0.0
        metrics['BestStrategyROR'] = np.max(rors) if rors else 0.0
        
        # Strategy correlation matrix (simplified)
        metrics['StrategyCorrelations'] = self._calculate_strategy_correlations()
        
        return metrics
    
    def _calculate_strategy_correlations(self) -> Dict[str, Any]:
        """Calculate correlation matrix between strategies"""
        if len(self.strategy_calculators) < 2:
            return {}
        
        # Get returns for each strategy
        strategy_returns = {}
        min_length = float('inf')
        
        for calc in self.strategy_calculators:
            if len(calc.returns) > 0:
                strategy_returns[calc.strategy_name] = calc.returns
                min_length = min(min_length, len(calc.returns))
        
        if min_length == float('inf') or min_length < 2:
            return {}
        
        # Truncate to common length
        truncated_returns = {}
        for name, returns in strategy_returns.items():
            truncated_returns[name] = returns[-min_length:]
        
        # Calculate correlation matrix
        df = pd.DataFrame(truncated_returns)
        corr_matrix = df.corr().replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
        if corr_matrix.shape[0] >= 1:
            for i in range(corr_matrix.shape[0]):
                corr_matrix.iloc[i, i] = 1.0
        upper = corr_matrix.values[np.triu_indices_from(corr_matrix.values, 1)]
        avg = float(np.nanmean(upper)) if upper.size else 0.0
        
        return {
            'correlation_matrix': corr_matrix.to_dict(),
            'avg_correlation': avg
        }
    
    def _portfolio_specific_metrics(self, portfolio_calc) -> Dict[str, Any]:
        """Calculate portfolio-specific metrics"""
        metrics = {}
        
        # Diversification metrics
        if hasattr(self, 'strategy_calculators') and len(self.strategy_calculators) > 1:
            metrics['DiversificationRatio'] = self._diversification_ratio(portfolio_calc)
        
        # Risk contribution analysis
        metrics.update(self._risk_contribution_analysis())
        
        return metrics
    
    def _diversification_ratio(self, portfolio_calc) -> float:
        """Calculate diversification ratio"""
        if len(self.strategy_calculators) < 2:
            return 1.0
        
        # Weighted average of individual volatilities
        total_capital = sum(calc.capital for calc in self.strategy_calculators)
        if total_capital <= 0:
            return 1.0
        weighted_vol = 0.0
        
        for calc in self.strategy_calculators:
            # Returns on the account already carry the strategy's share of it.
            weight = (calc.initial_capital / portfolio_calc.initial_capital if calc.has_percent_curve
                      else calc.capital / total_capital)
            individual_vol = np.std(calc.returns, ddof=1) * np.sqrt(calc.periods_per_year) if len(calc.returns) > 1 else 0.0
            weighted_vol += weight * individual_vol
        
        # Portfolio volatility
        portfolio_vol = np.std(portfolio_calc.returns, ddof=1) * np.sqrt(portfolio_calc.periods_per_year) if len(portfolio_calc.returns) > 1 else 0.0
        
        return weighted_vol / portfolio_vol if portfolio_vol > 0 else 1.0
    
    def _risk_contribution_analysis(self) -> Dict[str, Any]:
        """Report each strategy variance as a share of the sum of variances."""
        if len(self.strategy_calculators) < 2:
            return {}
        
        # These are standalone variance shares, not covariance-aware risk contributions.
        total_var = 0.0
        strategy_vars = {}
        
        for calc in self.strategy_calculators:
            if len(calc.returns) > 1:
                var = np.var(calc.returns, ddof=1)
                strategy_vars[calc.strategy_name] = var
                total_var += var
        
        if total_var == 0:
            return {}
        
        risk_contributions = {}
        for name, var in strategy_vars.items():
            risk_contributions[name] = var / total_var
        
        return {
            'StrategyVarianceShares': risk_contributions,
            'StrategyVarianceConcentration': max(risk_contributions.values()) if risk_contributions else 0.0
        }
