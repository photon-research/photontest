import numpy as np
import pandas as pd

from photontest.charts import DrawdownChart, EquityCurveChart, create_drawdown_chart


def test_equity_curve_drawdown_axis_tickformat_is_numeric_percent():
    chart = EquityCurveChart()
    fig = chart.create({"strategy_name": "s", "equity_curve": [100000.0, 90000.0, 110000.0]})
    # Subplots: row1=yaxis, row2=yaxis2
    assert fig.layout.yaxis2.tickformat == ".1f"


def test_equity_curve_drawdown_is_finite_when_equity_hits_zero():
    chart = EquityCurveChart()
    fig = chart.create({"strategy_name": "zero", "equity_curve": [0.0, 0.0, 10.0]})
    # No benchmark provided -> traces: equity, drawdown
    assert len(fig.data) >= 2
    dd = np.asarray(fig.data[-1].y, dtype=float)
    assert np.isfinite(dd).all()


def test_equity_curve_rolling_performance_smoke():
    chart = EquityCurveChart()
    eq = [100000.0]
    for i in range(30):
        eq.append(eq[-1] * (1.0 + (0.001 if i % 2 == 0 else -0.0005)))
    fig = chart.create_rolling_performance({"strategy_name": "s", "equity_curve": eq, "trades": []}, window=5)
    assert fig is not None
    assert len(fig.data) > 0


def test_equity_curve_rolling_performance_intraday_uses_daily_metric_dates():
    chart = EquityCurveChart()
    bdays = pd.bdate_range("2024-01-02", periods=15)
    bar_dates = []
    equity = [100000.0]
    for i, d in enumerate(bdays):
        for t in ("09:30:00", "15:30:00"):
            bar_dates.append(pd.Timestamp(f"{d.date()} {t}"))
            equity.append(equity[-1] * (1.001 if i % 2 == 0 else 0.999))
    equity = equity[:len(bar_dates)]
    fig = chart.create_rolling_performance(
        {
            "strategy_name": "intraday_s",
            "equity_curve": equity,
            "bar_dates": bar_dates,
            "session_labels": [timestamp.date() for timestamp in bar_dates],
            "is_intraday": True,
            "trading_days_per_year": 252,
            "trades": [],
        },
        window=5,
    )
    assert fig is not None
    assert len(fig.data) > 0
    # Rolling metrics should align to metric daily dates, not raw intraday timestamps.
    assert " " not in str(fig.data[0].x[-1])


def test_drawdown_rolling_intraday_uses_daily_metric_dates():
    chart = DrawdownChart()
    bdays = pd.bdate_range("2024-01-02", periods=15)
    bar_dates = []
    equity = [100000.0]
    for i, d in enumerate(bdays):
        for t in ("09:30:00", "15:30:00"):
            bar_dates.append(pd.Timestamp(f"{d.date()} {t}"))
            equity.append(equity[-1] * (1.0015 if i % 2 == 0 else 0.9985))
    equity = equity[:len(bar_dates)]
    fig = chart.create_rolling_drawdown(
        {
            "strategy_name": "intraday_s",
            "equity_curve": equity,
            "bar_dates": bar_dates,
            "session_labels": [timestamp.date() for timestamp in bar_dates],
            "is_intraday": True,
            "trading_days_per_year": 252,
            "trades": [],
        },
        window=5,
    )
    assert fig is not None
    assert len(fig.data) > 0
    assert " " not in str(fig.data[0].x[-1])


def test_drawdown_chart_draws_the_last_high():
    fig = create_drawdown_chart({"strategy_name": "s", "equity_curve": [100.0, 110.0, 99.0, 120.0]})
    assert [list(trace.y) for trace in fig.data if trace.name == "Peak"] == [[100.0, 110.0, 110.0, 120.0]]


def test_drawdown_underwater_no_negative_drawdown_does_not_crash():
    chart = DrawdownChart()
    fig = chart.create_underwater_chart(
        {"strategy_name": "up_only", "equity_curve": [100.0, 101.0, 102.0, 103.0]}
    )
    assert fig is not None
    assert len(fig.data) > 0


def test_drawdown_rolling_handles_zero_equity_without_inf():
    chart = DrawdownChart()
    fig = chart.create_rolling_drawdown(
        {"strategy_name": "zero", "equity_curve": [0.0, 0.0, 0.0, 1.0, 2.0, 1.0]},
        window=2,
    )
    assert fig is not None
    assert len(fig.data) > 0
    dd = np.asarray(fig.data[0].y, dtype=float)
    assert np.isfinite(dd).all()

def test_equity_chart_labels_the_fall_and_the_yearly_return_as_they_are():
    fig = EquityCurveChart().create({"strategy_name": "s", "equity_curve": [100000.0, 90000.0, 110000.0]})
    words = [note.text for note in fig.layout.annotations]
    assert "Max Drawdown: 10.00%" in words
    assert any(word.startswith("Annual Return: ") for word in words) and not any(word.startswith("Total Return") for word in words)
