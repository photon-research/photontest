from photontest.charts import PortfolioChart


def test_portfolio_chart_does_not_crash_on_zero_start_equity():
    chart = PortfolioChart()
    s1 = {"strategy_name": "s1", "equity_curve": [0.0, 1.0, 2.0], "trades": []}
    s2 = {"strategy_name": "s2", "equity_curve": [100.0, 101.0, 102.0], "trades": []}
    fig = chart.create([s1, s2])
    assert fig is not None


def test_portfolio_chart_adds_correlation_heatmap_when_possible():
    chart = PortfolioChart()
    s1 = {"strategy_name": "s1", "equity_curve": [100.0, 101.0, 102.0, 101.0], "trades": []}
    s2 = {"strategy_name": "s2", "equity_curve": [100.0, 99.0, 98.0, 99.0], "trades": []}
    fig = chart.create([s1, s2])
    assert any(t.type == "heatmap" for t in fig.data)
