from photontest.charts import ReturnsChart
from photontest.charts.core import ChartEngine
import pandas as pd


def test_returns_chart_create_smoke():
    # Needs >=10 periods of returns; equity length is returns+1
    equity_curve = [100000.0]
    for i in range(15):
        equity_curve.append(equity_curve[-1] * 1.001)
    chart = ReturnsChart()
    fig = chart.create({"strategy_name": "s", "equity_curve": equity_curve, "trades": []})
    assert fig is not None
    assert len(fig.data) > 0


def test_returns_chart_uses_daily_dates_axis_when_provided():
    equity_curve = [100000.0]
    for i in range(15):
        equity_curve.append(equity_curve[-1] * 1.001)
    daily_dates = pd.bdate_range("2024-01-02", periods=len(equity_curve)).date.tolist()
    chart = ReturnsChart()
    fig = chart.create({
        "strategy_name": "s",
        "equity_curve": equity_curve,
        "daily_dates": daily_dates,
        "trades": [],
    })
    # Returns length is equity length - 1, so x-axis should match dates[1:]
    expected_first = pd.Timestamp(daily_dates[1]).strftime("%Y-%m-%d")
    expected_last = pd.Timestamp(daily_dates[-1]).strftime("%Y-%m-%d")
    returns_trace = fig.data[2]  # returns over time trace
    assert str(returns_trace.x[0]) == expected_first
    assert str(returns_trace.x[-1]) == expected_last


def test_chart_engine_create_date_axis_handles_intraday_timestamps():
    engine = ChartEngine()
    dates = pd.date_range("2024-01-02 09:30", periods=3, freq="1h")
    axis = engine.create_date_axis(3, dates=list(dates))
    assert axis == ["2024-01-02 09:30", "2024-01-02 10:30", "2024-01-02 11:30"]


def test_returns_chart_intraday_uses_metric_daily_dates_not_raw_bar_dates():
    chart = ReturnsChart()
    bdays = pd.bdate_range("2024-01-02", periods=12)
    bar_dates = []
    equity = [100000.0]
    for i, d in enumerate(bdays):
        for t in ("09:30:00", "15:30:00"):
            bar_dates.append(pd.Timestamp(f"{d.date()} {t}"))
            equity.append(equity[-1] * (1.0005 if (i % 2 == 0) else 0.9995))
    # Keep equity length equal to bar_dates length
    equity = equity[:len(bar_dates)]
    fig = chart.create(
        {
            "strategy_name": "intraday_s",
            "equity_curve": equity,
            "bar_dates": bar_dates,
            "session_labels": [timestamp.date() for timestamp in bar_dates],
            "is_intraday": True,
            "trading_days_per_year": 252,
            "trades": [],
        }
    )
    returns_trace = fig.data[2]  # returns-over-time trace
    # If raw bar dates were used, timestamps would include HH:MM.
    # Metric daily dates should format as YYYY-MM-DD only.
    assert " " not in str(returns_trace.x[0])


def test_the_monthly_and_the_distribution_chart_are_drawn():
    dates = pd.bdate_range("2024-01-02", periods=60)
    result = {"strategy_name": "s", "equity_curve": [100000.0 * (1.001 if i % 2 else 0.9995) ** i for i in range(60)],
              "daily_dates": dates.date.tolist(), "bar_dates": list(dates), "trades": []}
    chart = ReturnsChart()
    assert len(chart.create_monthly_returns_heatmap(result).data) == 1
    assert [trace.name for trace in chart.create_returns_distribution(result).data][-1] == "Normal Distribution"
