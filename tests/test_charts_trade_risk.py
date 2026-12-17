from photontest.charts import TradeChart, RiskChart
import pandas as pd


def test_trade_chart_returns_empty_on_no_trades():
    chart = TradeChart()
    fig = chart.create({"strategy_name": "s", "equity_curve": [100.0, 101.0], "trades": []})
    assert fig is not None
    assert len(fig.data) == 0
    assert any("No trades" in (a.text or "") for a in (fig.layout.annotations or []))


def test_risk_chart_smoke():
    chart = RiskChart()
    fig = chart.create({"strategy_name": "s", "equity_curve": [100.0, 101.0], "trades": []})
    assert fig is not None


def test_trade_chart_timing_handles_datetime_entry_dates():
    chart = TradeChart()
    trades = []
    for i in range(12):
        d = pd.Timestamp("2024-01-02") + pd.Timedelta(days=i)
        trades.append(
            {
                "entry_date": d,
                "exit_date": d + pd.Timedelta(days=1),
                "pnl": 10.0 if i % 2 == 0 else -5.0,
            }
        )
    fig = chart.create_trade_timing(
        {"strategy_name": "s", "equity_curve": [100.0, 101.0], "trades": trades}
    )
    assert fig is not None
    assert len(fig.data) > 0
