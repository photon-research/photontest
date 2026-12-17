"""
Integration tests for metrics module with actual PhotonTest engines
"""
import pytest
import numpy as np
import pandas as pd
from photontest.metrics import calculate_metrics, calculate_portfolio_metrics
from photontest.metrics.calculator import MetricsCalculator

class TestMetricsIntegration:
    """Integration tests with PhotonTest engines"""
    
    def create_sample_backtest_results(self):
        """Create sample backtest results similar to engine outputs"""
        np.random.seed(42)
        
        # Generate realistic equity curve
        equity_curve = [100000]
        for i in range(252):  # 1 year of daily data
            daily_return = np.random.normal(0.0008, 0.015)
            equity_curve.append(equity_curve[-1] * (1 + daily_return))
        
        # Generate sample trades
        trades = []
        for i in range(30):  # 30 trades
            entry_date = i * 8
            exit_date = entry_date + np.random.randint(1, 10)
            entry_price = 50 + np.random.normal(0, 5)
            exit_price = entry_price * (1 + np.random.normal(0.02, 0.08))
            shares = 100
            pnl = (exit_price - entry_price) * shares
            
            trades.append({
                'entry_date': entry_date,
                'exit_date': exit_date,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'shares': shares,
                'pnl': pnl,
                'bars_held': exit_date - entry_date,
                'side': 'long'
            })
        
        return {
            'trades': trades,
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1],
            'strategy_name': 'TestStrategy'
        }
    
    def test_calculate_metrics_function(self):
        """Test the main calculate_metrics function"""
        results = self.create_sample_backtest_results()
        
        metrics = calculate_metrics(results, risk_free_rate=0.02, periods_per_year=252)
        
        # Verify all major metric categories are present
        basic_metrics = ['Periods', 'NetProfit', 'ROR', 'MaxDD', 'MAR']
        risk_metrics = ['Volatility', 'Sharpe', 'Sortino', 'VaR99']
        trade_metrics = ['Exits', 'PctWins', 'Expectancy', 'ProfitFactor']
        advanced_metrics = ['Calmar', 'TharpSQN', 'R2']
        
        for metric in basic_metrics + risk_metrics + trade_metrics + advanced_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
        
        # Verify reasonable values
        assert metrics['Periods'] == len(results['equity_curve'])
        assert metrics['Exits'] == len(results['trades'])
        assert isinstance(metrics['ROR'], (int, float))
        assert isinstance(metrics['Sharpe'], (int, float))
        
    def test_portfolio_metrics_single_strategy(self):
        """Test portfolio metrics with single strategy"""
        results = self.create_sample_backtest_results()
        
        portfolio_metrics = calculate_portfolio_metrics([results], portfolio_result=results)
        
        # Should contain all individual metrics plus portfolio-specific ones
        assert 'StrategyCount' in portfolio_metrics
        assert portfolio_metrics['StrategyCount'] == 1
        assert 'StrategyMetrics' in portfolio_metrics
        
    def test_portfolio_metrics_multiple_strategies(self):
        """Test portfolio metrics with multiple strategies"""
        # Create multiple strategy results
        strategies = []
        for i in range(3):
            results = self.create_sample_backtest_results()
            results['strategy_name'] = f'Strategy_{i+1}'
            # Modify seed for different performance
            np.random.seed(42 + i)
            strategies.append(results)
        
        portfolio_metrics = calculate_portfolio_metrics(strategies, portfolio_result=results)
        
        # Portfolio-specific metrics
        assert portfolio_metrics['StrategyCount'] == 3
        assert 'AvgStrategyROR' in portfolio_metrics
        assert 'MedianStrategyROR' in portfolio_metrics
        assert 'WorstStrategyDD' in portfolio_metrics
        assert 'BestStrategyROR' in portfolio_metrics
        
        # Strategy correlations
        assert 'StrategyCorrelations' in portfolio_metrics
        
        # Individual strategy metrics
        assert len(portfolio_metrics['StrategyMetrics']) == 3
        for i, strat_metrics in enumerate(portfolio_metrics['StrategyMetrics']):
            assert strat_metrics['strategy_name'] == f'Strategy_{i+1}'
            assert 'ROR' in strat_metrics
            assert 'Sharpe' in strat_metrics
    
    def test_engine_compatibility_basic(self):
        """Test compatibility with basic engine output format"""
        # Simulate the normalized backtest result format
        basic_results = {
            'trades': [
                {'entry_date': 0, 'exit_date': 5, 'pnl': 500, 'bars_held': 5},
                {'entry_date': 10, 'exit_date': 12, 'pnl': -200, 'bars_held': 2}
            ],
            'equity_curve': [100000, 101000, 102000, 101500, 102500],
            'initial_capital': 100000,
            'final_equity': 102500
        }
        
        metrics = calculate_metrics(basic_results)
        
        assert metrics['Exits'] == 2
        assert metrics['NetProfit'] == 2500
        assert metrics['PctWins'] == 0.5  # 1 win out of 2 trades
        
    def test_engine_compatibility_enhanced(self):
        """Test compatibility with enhanced engine output format"""
        # Simulate engine_enhanced.py output
        enhanced_results = {
            'trades': [
                {'entry_date': 0, 'exit_date': 5, 'pnl': 1000, 'bars_held': 5, 'side': 'long'}
            ],
            'equity_curve': [100000, 101000, 102000],
            'initial_capital': 100000,
            'final_equity': 102000,
            'strategy_name': 'EnhancedStrategy'
        }
        
        metrics = calculate_metrics(enhanced_results)
        
        assert metrics['Exits'] == 1
        assert metrics['NetProfit'] == 2000
        
    def test_engine_compatibility_portfolio(self):
        """Test compatibility with portfolio engine output format"""
        # Simulate engine_portfolio.py output
        portfolio_results = {
            'trades': [
                {'entry_date': 0, 'exit_date': 5, 'pnl': 800, 'symbol': 'AAPL'},
                {'entry_date': 3, 'exit_date': 8, 'pnl': 300, 'symbol': 'MSFT'}
            ],
            'equity_curve': [100000, 101000, 102000, 102500],
            'position_history': [0, 0.5, 0.8, 0.3],
            'initial_capital': 100000,
            'final_equity': 102500,
            'strategy_name': 'PortfolioStrategy',
            'symbols_traded': ['AAPL', 'MSFT']
        }
        
        metrics = calculate_metrics(portfolio_results)
        
        assert metrics['Exits'] == 2
        assert metrics['NetProfit'] == 2500
        # Should handle position_history for exposure calculations
        assert 'AvgExp' in metrics
        
    def test_empty_results_handling(self):
        """Test handling of empty or minimal results"""
        empty_results = {
            'trades': [],
            'equity_curve': [100000],
            'initial_capital': 100000,
            'final_equity': 100000
        }
        
        metrics = calculate_metrics(empty_results)
        
        # Should not crash and return sensible defaults
        assert metrics['Exits'] == 0
        assert metrics['NetProfit'] == 0
        assert np.isnan(metrics['PctWins'])
        assert metrics['ROR'] == 0.0
        
    def test_cryptocurrency_periods_per_year(self):
        """Test metrics with cryptocurrency data (365 days/year)"""
        results = self.create_sample_backtest_results()
        
        # Calculate with crypto periods per year
        crypto_metrics = calculate_metrics(results, periods_per_year=365)
        stock_metrics = calculate_metrics(results, periods_per_year=252)
        
        # Volatility should be different due to different annualization
        assert crypto_metrics['Volatility'] != stock_metrics['Volatility']
        # Crypto should have lower annualized volatility (sqrt(365) vs sqrt(252))
        assert crypto_metrics['Volatility'] > stock_metrics['Volatility']
        
    def test_comprehensive_real_world_scenario(self):
        """Test comprehensive scenario with realistic market data simulation"""
        np.random.seed(42)
        
        # Simulate 3 years of daily returns with realistic characteristics
        n_days = 252 * 3
        
        # Market regimes: bull, bear, sideways
        regime_returns = [0.0012, -0.0008, 0.0002]  # Daily means
        regime_vols = [0.012, 0.025, 0.008]         # Daily vols
        regime_lengths = [252, 126, 252 + 126]      # Lengths
        
        all_returns = []
        for i, (mean_ret, vol, length) in enumerate(zip(regime_returns, regime_vols, regime_lengths)):
            returns = np.random.normal(mean_ret, vol, length)
            all_returns.extend(returns)
        
        # Build equity curve
        equity_curve = [100000]
        for ret in all_returns[:n_days]:
            equity_curve.append(equity_curve[-1] * (1 + ret))
        
        # Generate realistic trades
        trades = []
        for i in range(100):  # 100 trades over 3 years
            entry_date = i * (n_days // 100)
            hold_period = np.random.randint(1, 20)
            exit_date = min(entry_date + hold_period, n_days - 1)
            
            # Simulate trade P&L with some skill (positive expectancy)
            base_return = np.sum(all_returns[entry_date:exit_date])
            skill_factor = np.random.normal(1.2, 0.5)  # 20% skill on average
            trade_return = base_return * skill_factor
            pnl = equity_curve[entry_date] * 0.1 * trade_return  # 10% position size
            
            trades.append({
                'entry_date': entry_date,
                'exit_date': exit_date,
                'pnl': pnl,
                'bars_held': exit_date - entry_date,
                'entry_price': 50 + np.random.normal(0, 5),
                'exit_price': 50 + np.random.normal(0, 5),
                'shares': 100
            })
        
        results = {
            'trades': trades,
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1],
            'strategy_name': 'RealWorldStrategy'
        }
        
        # Calculate comprehensive metrics
        metrics = calculate_metrics(results, risk_free_rate=0.02, periods_per_year=252)
        
        # Verify all metrics are calculated and reasonable
        assert metrics['Periods'] == len(equity_curve)
        assert metrics['Exits'] == 100
        assert -1.0 <= metrics['ROR'] <= 5.0  # Reasonable range
        assert -5.0 <= metrics['Sharpe'] <= 5.0  # Reasonable range
        assert 0 <= metrics['MaxDD'] <= 100  # Percentage
        assert 0 <= metrics['Volatility'] <= 200  # Percentage
        assert 0 <= metrics['PctWins'] <= 1.0  # Percentage as decimal
        
        # Advanced metrics should be calculated
        assert 'Calmar' in metrics
        assert 'TharpSQN' in metrics
        assert '_UlcerIndex_Overall' in metrics
        
        print(f"Comprehensive test results:")
        print(f"ROR: {metrics['ROR']:.2%}")
        print(f"Sharpe: {metrics['Sharpe']:.2f}")
        print(f"Max DD: {metrics['MaxDD']:.2%}")
        print(f"Win Rate: {metrics['PctWins']:.2%}")
        print(f"Profit Factor: {metrics['ProfitFactor']:.2f}")
