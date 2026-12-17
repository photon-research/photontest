import numpy as np

from photontest.metrics import MetricsCalculator


def _make_results_with_trades(trades, initial_capital: float = 100000.0):
    # Minimal results dict for MetricsCalculator
    equity_curve = [initial_capital] * (len(trades) + 1)
    final_equity = initial_capital + sum(t.get("pnl", 0.0) or 0.0 for t in trades)
    results = {
        "trades": trades,
        "equity_curve": equity_curve,
        "initial_capital": initial_capital,
        "final_equity": final_equity,
        "strategy_name": "test",
    }
    return results


def test_expectancy_uses_trade_capital_in_percent():
    # Two trades, each +10% on capital used
    trades = [
        {"pnl": 10.0, "entry_price": 100.0, "shares": 1, "bars_held": 1},
        {"pnl": 10.0, "entry_price": 50.0, "shares": 2, "bars_held": 1},
    ]
    results = _make_results_with_trades(trades)
    calc = MetricsCalculator(results)
    metrics = calc.calculate_all()
    # Expectancy should be +10% (average of 10%, 10%)
    assert np.isclose(metrics["Expectancy"], 10.0, atol=1e-6)


def test_expectancy_1y_uses_recent_trades_and_capital():
    # Three trades: +10%, +10%, -20% on capital used. With 4 bars and 2 bars per year the
    # last year is bars 2..3, where the last two trades exited (MET-01: by exit bar).
    trades = [
        {"pnl": 10.0, "entry_price": 100.0, "shares": 1, "bars_held": 1, "exit_date": 0},   # +10%
        {"pnl": 10.0, "entry_price": 50.0, "shares": 2, "bars_held": 1, "exit_date": 2},    # +10%
        {"pnl": -20.0, "entry_price": 100.0, "shares": 1, "bars_held": 1, "exit_date": 3},  # -20%
    ]
    results = _make_results_with_trades(trades)
    calc = MetricsCalculator(results, periods_per_year=2)
    metrics = calc.calculate_all()
    # Trades exited in the last year: +10%, -20% => average -5%
    assert np.isclose(metrics["Expectancy_1Y"], -5.0, atol=1e-6)

