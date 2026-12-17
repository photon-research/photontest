import numpy as np

from photontest.metrics.calculator import MetricsCalculator
from photontest.metrics.advanced_metrics import AdvancedMetrics
from photontest.metrics.portfolio_metrics import PortfolioMetrics


def _result_from_returns(returns, initial_capital=100.0, name="s"):
    eq = [float(initial_capital)]
    for r in returns:
        eq.append(eq[-1] * (1.0 + float(r)))
    return {"strategy_name": name, "equity_curve": eq, "initial_capital": initial_capital, "final_equity": eq[-1], "trades": []}


def test_advanced_metrics_omit_benchmark_dependent_ratios_without_a_benchmark():
    res = _result_from_returns([0.02, 0.00, 0.03, -0.01, 0.01], name="s")
    calc = MetricsCalculator(res, risk_free_rate=0.10, periods_per_year=10)
    metrics = AdvancedMetrics(calc).calculate()

    assert "InformationRatio" not in metrics
    assert "TreynorRatio" not in metrics


def test_calmar_uses_compatible_return_and_drawdown_units():
    res = _result_from_returns([0.10, -0.20, 0.10, 0.05], name="s")
    calc = MetricsCalculator(res, periods_per_year=4)
    metrics = AdvancedMetrics(calc).calculate()

    expected = metrics["_Car3Y"] / (metrics["_MDD3Y"] / 100.0)
    assert np.isclose(metrics["Calmar"], expected, atol=1e-12)


def test_portfolio_metrics_strategy_correlations_constant_returns_are_finite():
    s1 = _result_from_returns([0.0, 0.0, 0.0, 0.0], initial_capital=100.0, name="s1")
    s2 = _result_from_returns([0.0, 0.0, 0.0, 0.0], initial_capital=100.0, name="s2")
    pm = PortfolioMetrics([s1, s2], portfolio_result=s1)
    metrics = pm.calculate_all()
    corrs = metrics.get("StrategyCorrelations") or {}
    if corrs:
        assert np.isfinite(corrs.get("avg_correlation", 0.0))
