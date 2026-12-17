"""
Test suite for RiskMetrics calculations
"""
import pytest
import numpy as np
from photontest.metrics.calculator import MetricsCalculator
from photontest.metrics.risk_metrics import RiskMetrics

class TestRiskMetrics:
    """Test RiskMetrics calculations"""
    
    def test_volatility_calculation(self):
        """Test volatility calculation"""
        # Create returns with known volatility
        np.random.seed(42)
        returns = np.random.normal(0, 0.02, 252)  # 2% daily vol
        equity_curve = [100000]
        for ret in returns:
            equity_curve.append(equity_curve[-1] * (1 + ret))
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1]
        }
        
        calc = MetricsCalculator(results, periods_per_year=252)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # Annualized volatility should be approximately 2% * sqrt(252) ≈ 31.7%
        expected_vol = 2.0 * np.sqrt(252)
        assert abs(metrics['Volatility'] - expected_vol) < 5.0  # Allow some variance
        
    def test_sharpe_ratio_calculation(self):
        """Test Sharpe ratio calculation"""
        # Create returns with known Sharpe ratio
        np.random.seed(42)
        daily_excess_return = 0.0008  # ~20% annual excess return
        daily_vol = 0.015  # ~24% annual volatility
        
        returns = np.random.normal(daily_excess_return, daily_vol, 252)
        equity_curve = [100000]
        for ret in returns:
            equity_curve.append(equity_curve[-1] * (1 + ret))
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1]
        }
        
        calc = MetricsCalculator(results, risk_free_rate=0.02, periods_per_year=252)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # Sharpe should be positive and reasonable
        assert metrics['Sharpe'] > 0
        assert metrics['Sharpe'] < 3.0  # Reasonable upper bound
        
    def test_sortino_ratio_calculation(self):
        """Test Sortino ratio calculation"""
        # Create asymmetric returns (more upside than downside)
        returns = []
        for i in range(252):
            if i % 3 == 0:  # 1/3 negative days
                returns.append(np.random.normal(-0.01, 0.005))
            else:  # 2/3 positive days
                returns.append(np.random.normal(0.008, 0.01))
        
        equity_curve = [100000]
        for ret in returns:
            equity_curve.append(equity_curve[-1] * (1 + ret))
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1]
        }
        
        calc = MetricsCalculator(results, periods_per_year=252)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # Sortino should be higher than Sharpe for asymmetric positive returns
        assert metrics['Sortino'] > 0
        assert metrics['Sortino'] > metrics['Sharpe']
        
    def test_var_calculation(self):
        """Test Value at Risk calculation"""
        # Create normal returns
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 1000)  # 1000 observations
        equity_curve = [100000]
        for ret in returns:
            equity_curve.append(equity_curve[-1] * (1 + ret))
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1]
        }
        
        calc = MetricsCalculator(results)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # VaR99 should be positive (worst 1% loss)
        assert metrics['VaR99'] > 0
        # Should be reasonable for 2% daily vol (roughly 4-5% for 99% VaR)
        assert metrics['VaR99'] < 10.0
        
    def test_skewness_calculation(self):
        """Test skewness calculation"""
        # Create positively skewed returns
        returns = np.concatenate([
            np.random.normal(-0.01, 0.005, 100),  # Many small losses
            np.random.normal(0.05, 0.01, 20)      # Few large gains
        ])
        np.random.shuffle(returns)
        
        equity_curve = [100000]
        for ret in returns:
            equity_curve.append(equity_curve[-1] * (1 + ret))
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1]
        }
        
        calc = MetricsCalculator(results)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # Should detect positive skew
        assert metrics['Skew'] > 0
        
    def test_ulcer_index_calculation(self):
        """Test Ulcer Index calculation"""
        # Create equity curve with known drawdowns
        equity_curve = [100000, 110000, 105000, 115000, 108000, 120000]
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': 120000
        }
        
        calc = MetricsCalculator(results)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # Ulcer Index should be positive
        assert metrics['_UlcerIndex_Overall'] > 0
        
        # ROR to Ulcer ratio should be calculated
        assert 'RorToUlcerIndex' in metrics
        assert metrics['RorToUlcerIndex'] > 0
        
    def test_rolling_metrics_1y(self):
        """Test 1-year rolling metrics"""
        # Create 2 years of data
        np.random.seed(42)
        returns = np.random.normal(0.0008, 0.015, 504)  # 2 years
        equity_curve = [100000]
        for ret in returns:
            equity_curve.append(equity_curve[-1] * (1 + ret))
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1]
        }
        
        calc = MetricsCalculator(results, periods_per_year=252)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # 1-year metrics should exist and be different from overall
        assert 'Volatility_1Y' in metrics
        assert 'Sharpe_1y' in metrics
        assert 'Sortino_1y' in metrics
        assert 'VaR99_1Y' in metrics
        
        # Values should be positive and reasonable
        assert metrics['Volatility_1Y'] > 0
        assert metrics['Volatility_1Y'] < 100  # Less than 100%

    def test_rolling_sharpe_uses_proportional_returns_units(self):
        """Sharpe_1y should use proportional returns (and match risk-free units)."""
        np.random.seed(123)
        returns = np.random.normal(0.0005, 0.01, 504)  # 2 years
        equity_curve = [100000.0]
        for ret in returns:
            equity_curve.append(equity_curve[-1] * (1 + float(ret)))
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000.0,
            'final_equity': equity_curve[-1],
        }
        rf = 0.05
        calc = MetricsCalculator(results, risk_free_rate=rf, periods_per_year=252)
        risk = RiskMetrics(calc)
        m = risk.calculate()
        recent = calc.returns[-252:]
        std = np.std(recent, ddof=1)
        rf_pp = rf / 252
        expected = 0.0 if std == 0 else (np.sqrt(252) * np.mean(recent - rf_pp) / std)
        assert np.isfinite(m['Sharpe_1y'])
        assert abs(m['Sharpe_1y'] - expected) < 1e-10
        
    def test_zero_volatility_handling(self):
        """Test handling of zero volatility scenarios"""
        # Constant equity curve (no volatility)
        equity_curve = [100000] * 100
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': 100000
        }
        
        calc = MetricsCalculator(results)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        assert metrics['Volatility'] == 0.0
        assert metrics['Sharpe'] == 0.0
        assert metrics['VaR99'] == 0.0
        
    def test_insufficient_data_handling(self):
        """Test handling of insufficient data"""
        # Single period
        results = {
            'trades': [],
            'equity_curve': [100000],
            'initial_capital': 100000,
            'final_equity': 100000
        }
        
        calc = MetricsCalculator(results)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # Should return zero values without errors
        assert metrics['Volatility'] == 0.0
        assert metrics['Sharpe'] == 0.0
        assert metrics['Sortino'] == 0.0
        assert metrics['VaR99'] == 0.0
        assert metrics['Skew'] == 0.0
        
    def test_extreme_returns_handling(self):
        """Test handling of extreme returns"""
        # Include some extreme returns
        returns = [0.001] * 100 + [-0.5, 2.0, -0.3, 1.5]  # Extreme returns
        
        equity_curve = [100000]
        for ret in returns:
            equity_curve.append(max(0.01, equity_curve[-1] * (1 + ret)))  # Prevent negative equity
        
        results = {
            'trades': [],
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1]
        }
        
        calc = MetricsCalculator(results)
        risk = RiskMetrics(calc)
        metrics = risk.calculate()
        
        # Should handle extreme values without errors
        assert isinstance(metrics['Volatility'], (int, float))
        assert isinstance(metrics['Sharpe'], (int, float))
        assert isinstance(metrics['VaR99'], (int, float))
        assert not np.isnan(metrics['Volatility'])
        assert not np.isnan(metrics['Sharpe'])
