"""
Test suite for MetricsCalculator core functionality
"""
import pytest
import numpy as np
import pandas as pd
from photontest.metrics.calculator import MetricsCalculator

class TestMetricsCalculator:
    """Test MetricsCalculator core functionality"""
    
    def test_simple_results_normalization(self):
        """Test basic results normalization"""
        results = {
            'trades': [],
            'equity_curve': [100000, 105000, 110000, 108000, 112000],
            'initial_capital': 100000,
            'final_equity': 112000
        }
        
        calc = MetricsCalculator(results)
        
        assert calc.initial_capital == 100000
        assert calc.final_equity == 112000
        assert len(calc.equity_curve) == 5
        assert calc.periods == 5
        
    def test_returns_calculation(self):
        """Test returns calculation"""
        results = {
            'trades': [],
            'equity_curve': [100000, 110000, 105000, 115000],
            'initial_capital': 100000,
            'final_equity': 115000
        }
        
        calc = MetricsCalculator(results)
        
        # Expected returns: 0.1, -0.045454, 0.095238
        expected_returns = np.array([0.1, -0.045454545, 0.095238095])
        np.testing.assert_array_almost_equal(calc.returns, expected_returns, decimal=5)
        
    def test_drawdown_calculation(self):
        """Test drawdown calculation"""
        results = {
            'trades': [],
            'equity_curve': [100000, 110000, 105000, 115000, 112000],
            'initial_capital': 100000,
            'final_equity': 112000
        }
        
        calc = MetricsCalculator(results)
        
        # Peak progression: 100000, 110000, 110000, 115000, 115000
        # Drawdowns: 0, 0, -4.545%, 0, -2.608%
        assert calc.drawdown_pct[0] == 0.0  # No drawdown at start
        assert calc.drawdown_pct[1] == 0.0  # New peak
        assert abs(calc.drawdown_pct[2] - (-4.545454)) < 0.01  # Drawdown from 110k to 105k
        assert calc.drawdown_pct[3] == 0.0  # New peak
        assert abs(calc.drawdown_pct[4] - (-2.608695)) < 0.01  # Drawdown from 115k to 112k
        
    def test_empty_equity_curve(self):
        """Test handling of empty equity curve"""
        results = {
            'trades': [],
            'equity_curve': [],
            'initial_capital': 100000,
            'final_equity': 100000
        }
        
        calc = MetricsCalculator(results)
        
        assert len(calc.equity_curve) == 1
        assert calc.equity_curve[0] == 100000
        assert len(calc.returns) == 1
        assert calc.returns[0] == 0.0
        
    def test_single_period_equity(self):
        """Test handling of single period equity"""
        results = {
            'trades': [],
            'equity_curve': [105000],
            'initial_capital': 100000,
            'final_equity': 105000
        }
        
        calc = MetricsCalculator(results)
        
        assert len(calc.returns) == 1
        assert calc.returns[0] == 0.0  # No returns calculation possible
        
    def test_trade_data_conversion(self):
        """Test trade data DataFrame conversion"""
        trades = [
            {'entry_date': 0, 'exit_date': 5, 'pnl': 1000, 'shares': 100},
            {'entry_date': 10, 'exit_date': 15, 'pnl': -500, 'shares': 50}
        ]
        
        results = {
            'trades': trades,
            'equity_curve': [100000, 101000, 100500],
            'initial_capital': 100000,
            'final_equity': 100500
        }
        
        calc = MetricsCalculator(results)
        trade_df = calc.get_trade_data()
        
        assert len(trade_df) == 2
        assert 'pnl' in trade_df.columns
        assert trade_df['pnl'].iloc[0] == 1000
        assert trade_df['pnl'].iloc[1] == -500
        
    def test_different_engine_formats(self):
        """Test handling of different engine output formats"""
        # Test portfolio engine format
        portfolio_results = {
            'trades': [],
            'equity_curve': [100000, 105000],
            'position_history': [0, 1],
            'initial_capital': 100000,
            'final_equity': 105000,
            'strategy_name': 'TestStrategy',
            'symbols_traded': ['AAPL']
        }
        
        calc = MetricsCalculator(portfolio_results)
        
        assert calc.strategy_name == 'TestStrategy'
        assert calc.symbols_traded == ['AAPL']
        assert len(calc.position_history) == 2
        
    def test_risk_free_rate_parameter(self):
        """Test risk-free rate parameter handling"""
        results = {
            'trades': [],
            'equity_curve': [100000, 105000],
            'initial_capital': 100000,
            'final_equity': 105000
        }
        
        calc = MetricsCalculator(results, risk_free_rate=0.03, periods_per_year=365)
        
        assert calc.risk_free_rate == 0.03
        assert calc.periods_per_year == 365

    def test_default_annualization_uses_result_trading_days_per_year(self):
        results = {
            "trades": [],
            "equity_curve": [100000, 101000, 102000],
            "initial_capital": 100000,
            "final_equity": 102000,
            "trading_days_per_year": 365,
        }

        assert MetricsCalculator(results).periods_per_year == 365
        assert MetricsCalculator(results, periods_per_year=252).periods_per_year == 252

    def test_exposure_skips_datetime_trade_indices_without_crashing(self):
        results = {
            "trades": [
                {
                    "entry_date": pd.Timestamp("2024-01-02"),
                    "exit_date": pd.Timestamp("2024-01-05"),
                    "pnl": 100.0,
                }
            ],
            "equity_curve": [100000.0, 100100.0, 100050.0, 100200.0],
            "initial_capital": 100000.0,
            "final_equity": 100200.0,
        }
        calc = MetricsCalculator(results)
        assert len(calc.exposure) == len(calc.equity_curve)
        assert np.isfinite(calc.exposure).all()

    def test_exposure_does_not_treat_position_counts_as_exposure_fraction(self):
        results = {
            "trades": [],
            "equity_curve": [100000.0, 100100.0, 100050.0, 100200.0],
            # Counts (0..5) must not be interpreted as exposure fractions.
            "position_history": [0, 1, 2, 5],
            "initial_capital": 100000.0,
            "final_equity": 100200.0,
        }
        calc = MetricsCalculator(results)
        assert len(calc.exposure) == len(calc.equity_curve)
        assert float(np.max(calc.exposure)) <= 1.0
        metrics = calc.calculate_all()
        assert metrics["MaxExp"] <= 100.0

    def test_trade_pct_uses_pnl_over_trade_notional_for_shorts(self):
        results = {
            "trades": [
                {
                    "side": "short",
                    "entry_price": 10.0,
                    "exit_price": 8.0,
                    "shares": 100.0,
                    "pnl": 200.0,
                }
            ],
            "equity_curve": [10000.0, 10200.0],
            "initial_capital": 10000.0,
            "final_equity": 10200.0,
        }
        calc = MetricsCalculator(results)
        df = calc.get_trade_data()
        assert float(df["trade_pct"].iloc[0]) == 20.0
        
    def test_comprehensive_calculation(self):
        """Test comprehensive metrics calculation"""
        # Create realistic test data
        np.random.seed(42)  # For reproducible results
        equity_curve = [100000]
        for i in range(252):  # 1 year of daily data
            daily_return = np.random.normal(0.0008, 0.02)  # 20% annual vol, 20% annual return
            equity_curve.append(equity_curve[-1] * (1 + daily_return))
        
        trades = []
        for i in range(50):  # 50 trades
            pnl = np.random.normal(200, 500)  # Average $200 profit, $500 std
            trades.append({
                'entry_date': i * 5,
                'exit_date': i * 5 + 3,
                'pnl': pnl,
                'bars_held': 3,
                'shares': 100
            })
        
        results = {
            'trades': trades,
            'equity_curve': equity_curve,
            'initial_capital': 100000,
            'final_equity': equity_curve[-1]
        }
        
        calc = MetricsCalculator(results)
        metrics = calc.calculate_all()
        
        # Verify key metrics exist and are reasonable
        assert 'ROR' in metrics
        assert 'Sharpe' in metrics
        assert 'MaxDD' in metrics
        assert 'Exits' in metrics
        assert 'Trades' in metrics
        assert 'PctWins' in metrics
        assert 'Volatility' in metrics
        
        # Basic sanity checks
        assert metrics['Exits'] == 50
        assert metrics['Trades'] == 50
        assert metrics['Periods'] == len(equity_curve)
        assert isinstance(metrics['ROR'], (int, float))
        assert isinstance(metrics['Sharpe'], (int, float))


# --- P1: turnover and cost-drag metrics (additions only) -------------------------------------

COST_KEYS = ("Turnover", "TotalCosts", "CostDragPctYr")


def _two_trade_result(**extra_trade_fields):
    # Four flat bars at four periods per year: one year, mean equity 1000.
    trades = [
        {"pnl": 20.0, "entry_price": 100.0, "exit_price": 110.0, "shares": 2.0,
         "point_value": 1.0, "direct_costs": 3.0, "slippage": -2.0, **extra_trade_fields},
        {"pnl": 10.0, "entry_price": 50.0, "exit_price": 40.0, "shares": 1.0, "side": "short"},
    ]
    return {"trades": trades, "equity_curve": [1000.0] * 4,
            "initial_capital": 1000.0, "final_equity": 1000.0}


def test_turnover_on_hand_computed_two_trade_case():
    metrics = MetricsCalculator(_two_trade_result(), periods_per_year=4).calculate_all()
    # fill notional: 2*(100+110) + 1*(50+40) = 510 over one year, mean equity 1000
    assert metrics["Turnover"] == pytest.approx(0.51)


def test_adverse_slippage_counts_as_cost_not_credit():
    # The trade record stores slippage as its signed PnL effect: -2 is a 2.00 adverse fill.
    metrics = MetricsCalculator(_two_trade_result(), periods_per_year=4).calculate_all()
    assert metrics["TotalCosts"] == pytest.approx(5.0)       # 3 commission + 2 adverse slippage
    assert metrics["CostDragPctYr"] == pytest.approx(0.5)    # 5 / 1000 equity / 1 year, in %


def test_point_value_scales_turnover():
    metrics = MetricsCalculator(_two_trade_result(point_value=10.0),
                                periods_per_year=4).calculate_all()
    assert metrics["Turnover"] == pytest.approx((2 * 210 * 10 + 90) / 1000.0)


def test_no_trades_means_zero_turnover_and_costs():
    metrics = MetricsCalculator({"trades": [], "equity_curve": [1000.0, 1010.0],
                                 "initial_capital": 1000.0}).calculate_all()
    assert all(metrics[key] == 0.0 for key in COST_KEYS)


def test_cost_metrics_leave_every_existing_metric_bit_identical(monkeypatch):
    from photontest.metrics.trade_metrics import TradeMetrics

    results = [
        _two_trade_result(),
        {"trades": [], "equity_curve": [100000, 105000, 110000, 108000, 112000],
         "initial_capital": 100000, "final_equity": 112000},
        {"trades": [{"pnl": float(p), "entry_price": 100.0, "exit_price": 100.0 + p,
                     "shares": 3.0, "bars_held": 2} for p in (5, -3, 8, -1)],
         "equity_curve": [1000.0, 1005.0, 1002.0, 1010.0, 1009.0], "initial_capital": 1000.0},
    ]
    with_costs = [MetricsCalculator(r).calculate_all() for r in results]
    monkeypatch.setattr(TradeMetrics, "_cost_metrics", lambda self: {})
    without = [MetricsCalculator(r).calculate_all() for r in results]
    for new, old in zip(with_costs, without):
        assert set(new) - set(old) == set(COST_KEYS)
        for key, value in old.items():
            assert repr(new[key]) == repr(value), key


# --- Review fixes: protocol cost shape and open positions ------------------------------------

def _one_year(trades, **extra):
    return {"trades": trades, "equity_curve": [1000.0] * 4, "initial_capital": 1000.0,
            "final_equity": 1000.0, **extra}


def test_protocol_trade_shape_costs_are_positive_and_include_commission():
    # Protocol trades store slippage as a positive cost plus `commission` (no direct_costs).
    # 10 shares, 1.00 adverse slippage per side, 1.00 commission per fill: 20 + 2 = 22.
    protocol = {"pnl": 78.0, "entry_price": 101.0, "exit_price": 109.0, "shares": 10.0,
                "slippage": 20.0, "commission": 2.0}
    metrics = MetricsCalculator(_one_year([protocol]), periods_per_year=4).calculate_all()
    assert metrics["TotalCosts"] == pytest.approx(22.0)
    assert metrics["CostDragPctYr"] == pytest.approx(2.2)


def test_advanced_trade_shape_costs_match_the_same_hand_case():
    # Same fills in the advanced shape: signed slippage -20, direct_costs 2.
    advanced = {"pnl": 78.0, "entry_price": 101.0, "exit_price": 109.0, "shares": 10.0,
                "point_value": 1.0, "direct_costs": 2.0, "slippage": -20.0}
    metrics = MetricsCalculator(_one_year([advanced]), periods_per_year=4).calculate_all()
    assert metrics["TotalCosts"] == pytest.approx(22.0)


def test_open_position_entry_counts_in_turnover_and_costs():
    open_position = {"symbol": "AAA", "fill_price": 101.0, "shares": 10.0,
                     "entry_commission": 1.0, "entry_slippage": 10.0}
    metrics = MetricsCalculator(_one_year([], open_positions=[open_position]),
                                periods_per_year=4).calculate_all()
    assert metrics["Turnover"] == pytest.approx(1.01)        # 10 * 101 entry notional / 1000
    assert metrics["TotalCosts"] == pytest.approx(11.0)
    assert metrics["Trades"] == 0                            # trade statistics unchanged


class _TenSharesSlipOne:
    """Buy 10 shares after bar 1, never exit; 1.00 adverse slippage per fill."""

    def __new__(cls):
        from photontest.python_strategy import PythonStrategy

        class Strategy(PythonStrategy):
            name = "ten_shares"
            side = "long"
            max_positions = 1
            qty_type = "money"
            quantity = 1000.0

            def compile_entries(self, cache):
                sig = np.zeros(cache.C.shape, dtype=bool)
                sig[1, 0] = True
                return sig

            def compile_scores(self, cache):
                return np.ones_like(cache.C, dtype=np.float32)

            def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
                return False

            def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
                return 1.0

        return Strategy()


def _protocol_run(**options):
    import pandas as pd
    from photontest.engine.python_portfolio import run_backtest_protocol

    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    # Entry fills at bar 2's open 99 + 1.00 slippage = 100.00: 1000 money buys 10 shares.
    frame = pd.DataFrame([{"date": d, "symbol": "AAA", "O": o, "H": max(o, c) + 1, "L": min(o, c) - 1,
                           "C": c, "V": 1e6}
                          for d, (o, c) in zip(dates, ((100.0, 100.0), (100.0, 100.0), (99.0, 105.0),
                                                       (110.0, 110.0)))]).set_index(["date", "symbol"])
    frame.attrs.update(account_model="usd_cash_equities", python_worker_boundary="diagnostic_in_process",
                       instrument_metadata_by_symbol={"AAA": {"price_currency": "USD", "point_value": 1}})
    return run_backtest_protocol(_TenSharesSlipOne(), frame, initial_capital=100_000.0,
                                 options={"fee_model": "commission", "commission_fixed": 1.0, **options})


def test_protocol_engine_round_trip_costs_22():
    out = _protocol_run(liquidate_on_end=True)
    assert len(out["trades"]) == 1
    assert MetricsCalculator(out).calculate_all()["TotalCosts"] == pytest.approx(22.0)


def test_protocol_engine_open_position_costs_are_not_counted():
    # Engine results (DSL and Python alike) list closed trades only, so a position still open at
    # the end adds no turnover or cost (the removed Python order loop reported open positions).
    out = _protocol_run()
    assert out["trades"] == [] and "open_positions" not in out
    metrics = MetricsCalculator(out).calculate_all()
    assert metrics["TotalCosts"] == 0.0
