"""Tests for Monte Carlo simulation and robustness analysis."""
import pytest
import numpy as np
from photontest.app_services.domain.models import ResultModel
from photontest.app_services.services.monte_carlo import (
    run_trade_shuffle_monte_carlo,
    run_returns_bootstrap_monte_carlo,
    calculate_sensitivity_analysis,
    calculate_probability_of_target,
    MonteCarloResult,
    SensitivityResult,
)


@pytest.fixture
def sample_result():
    """Create a sample ResultModel for testing."""
    n_days = 252  # One year
    initial = 100000
    
    # Generate random equity curve with positive drift
    np.random.seed(42)
    returns = np.random.normal(0.0005, 0.015, n_days)  # ~12% annual return, 24% vol
    equity = [initial]
    for r in returns:
        equity.append(equity[-1] * (1 + r))
    
    # Calculate drawdowns
    equity_arr = np.array(equity)
    running_max = np.maximum.accumulate(equity_arr)
    drawdowns = ((equity_arr - running_max) / running_max).tolist()
    
    # Generate sample trades
    trades = []
    for i in range(50):
        pnl = np.random.normal(200, 1000)  # Average $200 profit, $1000 std
        trades.append({
            "symbol": f"SYM{i % 10}",
            "pnl": pnl,
            "entry_date": i * 5,
            "exit_date": i * 5 + 3,
            "bars_held": 3,
        })
    
    dates = [f"2023-{(i//21)+1:02d}-{(i%21)+1:02d}" for i in range(n_days + 1)]
    
    return ResultModel(
        run_id="test_mc_001",
        portfolio_metrics={"CAGR": 0.12, "Sharpe": 0.5, "MaxDD": -0.15},
        strategy_metrics=[],
        equity_curves={"Combined": equity},
        equity_dates=dates,
        drawdowns={"Combined": drawdowns},
        trades=trades,
    )


@pytest.fixture
def empty_result():
    """Create an empty ResultModel for edge case testing."""
    return ResultModel(
        run_id="empty_001",
        portfolio_metrics={},
        strategy_metrics=[],
        equity_curves={"Combined": [100000]},
        equity_dates=["2023-01-01"],
        drawdowns={"Combined": [0]},
        trades=[],
    )


class TestTradeShuffleMonteCarlo:
    """Tests for trade shuffle Monte Carlo."""
    
    def test_basic_run(self, sample_result):
        """Test basic Monte Carlo run."""
        mc = run_trade_shuffle_monte_carlo(sample_result, n_simulations=100, seed=42)
        
        assert isinstance(mc, MonteCarloResult)
        assert mc.n_simulations == 100
        assert mc.method == "trade_shuffle"
        assert len(mc.final_equities) == 100
        assert len(mc.equity_median) == len(sample_result.trades) + 1
    
    def test_percentiles_ordered(self, sample_result):
        """Test that percentiles are correctly ordered."""
        mc = run_trade_shuffle_monte_carlo(sample_result, n_simulations=200, seed=42)
        
        assert mc.pct_5 <= mc.pct_25
        assert mc.pct_25 <= mc.median_final
        assert mc.median_final <= mc.pct_75
        assert mc.pct_75 <= mc.pct_95
    
    def test_robustness_metrics_range(self, sample_result):
        """Test that robustness metrics are in valid ranges."""
        mc = run_trade_shuffle_monte_carlo(sample_result, n_simulations=100, seed=42)
        
        assert 0 <= mc.pct_profitable <= 100
        assert 0 <= mc.pct_beat_original <= 100
        assert 0 <= mc.prob_of_ruin <= 100
    
    def test_empty_trades(self, empty_result):
        """Test with no trades."""
        mc = run_trade_shuffle_monte_carlo(empty_result, n_simulations=10)
        
        assert mc.n_simulations == 10
        assert mc.pct_profitable == 0
    
    def test_seed_reproducibility(self, sample_result):
        """Test that same seed gives same results."""
        mc1 = run_trade_shuffle_monte_carlo(sample_result, n_simulations=50, seed=123)
        mc2 = run_trade_shuffle_monte_carlo(sample_result, n_simulations=50, seed=123)
        
        assert mc1.median_final == mc2.median_final
        assert mc1.final_equities == mc2.final_equities


class TestReturnsBootstrapMonteCarlo:
    """Tests for returns bootstrap Monte Carlo."""
    
    def test_basic_run(self, sample_result):
        """Test basic Monte Carlo run."""
        mc = run_returns_bootstrap_monte_carlo(sample_result, n_simulations=100, seed=42)
        
        assert isinstance(mc, MonteCarloResult)
        assert mc.n_simulations == 100
        assert mc.method == "returns_bootstrap"
        assert len(mc.final_equities) == 100
    
    def test_percentiles_ordered(self, sample_result):
        """Test that percentiles are correctly ordered."""
        mc = run_returns_bootstrap_monte_carlo(sample_result, n_simulations=200, seed=42)
        
        assert mc.pct_5 <= mc.pct_25
        assert mc.pct_25 <= mc.median_final
        assert mc.median_final <= mc.pct_75
        assert mc.pct_75 <= mc.pct_95
    
    def test_short_equity(self):
        """Test with very short equity curve."""
        result = ResultModel(
            run_id="short_001",
            portfolio_metrics={},
            strategy_metrics=[],
            equity_curves={"Combined": [100000]},  # Only one value
            equity_dates=["2023-01-01"],
            drawdowns={"Combined": [0]},
            trades=[],
        )
        
        mc = run_returns_bootstrap_monte_carlo(result, n_simulations=10)
        assert mc.n_simulations == 10


class TestSensitivityAnalysis:
    """Tests for sensitivity analysis."""
    
    def test_basic_analysis(self, sample_result):
        """Test basic sensitivity analysis."""
        sens = calculate_sensitivity_analysis(sample_result)
        
        assert isinstance(sens, SensitivityResult)
        assert sens.original_pnl != 0  # Should have some P&L
        assert len(sens.removal_impact) > 0
    
    def test_contributions_sum(self, sample_result):
        """Test that contributions make sense."""
        sens = calculate_sensitivity_analysis(sample_result)
        
        # Top trade contribution should be <= top 3 <= top 10
        assert abs(sens.top_trade_contribution) <= abs(sens.top_3_contribution) + 1e-6
        assert abs(sens.top_3_contribution) <= abs(sens.top_10_contribution) + 1e-6
    
    def test_removal_impact_structure(self, sample_result):
        """Test structure of removal impact data."""
        sens = calculate_sensitivity_analysis(sample_result)
        
        for item in sens.removal_impact:
            assert "type" in item
            assert "n" in item
            assert "new_pnl" in item
            assert "change" in item
            assert "change_pct" in item
    
    def test_sharpe_uses_the_runs_annualization(self, sample_result):
        """A 365-day run must not be annualized on 252 days."""
        base = calculate_sensitivity_analysis(sample_result)
        sample_result.temporal_contract = {"trading_days_per_year": 365}
        crypto = calculate_sensitivity_analysis(sample_result)

        assert crypto.original_sharpe == pytest.approx(base.original_sharpe * np.sqrt(365 / 252))

    def test_empty_trades(self, empty_result):
        """Test with no trades."""
        sens = calculate_sensitivity_analysis(empty_result)
        
        assert sens.original_pnl == 0
        assert len(sens.removal_impact) == 0


class TestProbabilityOfTarget:
    """Tests for target return probability calculation."""
    
    def test_zero_target(self, sample_result):
        """Test probability of 0% return (break even)."""
        mc = run_trade_shuffle_monte_carlo(sample_result, n_simulations=100, seed=42)
        prob = calculate_probability_of_target(mc, 0, 100000)
        
        # Should be the same as pct_profitable
        assert abs(prob - mc.pct_profitable) < 0.1
    
    def test_high_target(self, sample_result):
        """Test probability of very high return."""
        mc = run_trade_shuffle_monte_carlo(sample_result, n_simulations=100, seed=42)
        prob = calculate_probability_of_target(mc, 1000, 100000)  # 1000% return
        
        # Very unlikely to hit 1000% return
        assert prob < 10
    
    def test_negative_target(self, sample_result):
        """Test probability of negative target."""
        mc = run_trade_shuffle_monte_carlo(sample_result, n_simulations=100, seed=42)
        prob = calculate_probability_of_target(mc, -50, 100000)  # -50% return
        
        # Most simulations should beat -50%
        assert prob > 50


class TestMonteCarloResultDataclass:
    """Tests for MonteCarloResult dataclass."""
    
    def test_dataclass_fields(self, sample_result):
        """Test that all expected fields are present."""
        mc = run_trade_shuffle_monte_carlo(sample_result, n_simulations=10, seed=42)
        
        assert hasattr(mc, 'n_simulations')
        assert hasattr(mc, 'method')
        assert hasattr(mc, 'final_equities')
        assert hasattr(mc, 'median_final')
        assert hasattr(mc, 'pct_5')
        assert hasattr(mc, 'pct_95')
        assert hasattr(mc, 'original_final')
        assert hasattr(mc, 'equity_median')
        assert hasattr(mc, 'dates')
        assert hasattr(mc, 'pct_profitable')
        assert hasattr(mc, 'prob_of_ruin')
        assert hasattr(mc, 'expected_max_dd')


class TestSensitivityResultDataclass:
    """Tests for SensitivityResult dataclass."""
    
    def test_dataclass_fields(self, sample_result):
        """Test that all expected fields are present."""
        sens = calculate_sensitivity_analysis(sample_result)
        
        assert hasattr(sens, 'original_pnl')
        assert hasattr(sens, 'original_sharpe')
        assert hasattr(sens, 'original_max_dd')
        assert hasattr(sens, 'pnl_without_top_1')
        assert hasattr(sens, 'pnl_without_bottom_1')
        assert hasattr(sens, 'top_trade_contribution')
        assert hasattr(sens, 'removal_impact')
