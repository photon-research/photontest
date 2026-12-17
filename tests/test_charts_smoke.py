from __future__ import annotations

import pandas as pd

from photontest.charts import PerformanceDashboard, TradeChart


def test_dashboard_and_trade_analysis_figures_construct_with_plotly_6():
    dates = list(pd.date_range("2024-01-01", periods=16, freq="D"))
    result = {
        "strategy_name": "smoke",
        "initial_capital": 100_000.0,
        "final_equity": 100_250.0,
        "equity_curve": [100_000.0 + 25.0 * i for i in range(16)],
        "bar_dates": dates,
        "trades": [
            {"entry_date": 1, "exit_date": 3, "pnl": 100.0, "bars_held": 2},
            {"entry_date": 5, "exit_date": 8, "pnl": -40.0, "bars_held": 3},
        ],
    }

    trade_chart = TradeChart()
    figures = [
        PerformanceDashboard().create(result),
        trade_chart.create(result),
        trade_chart.create_pnl_distribution(result),
        trade_chart.create_trade_sequence(result),
    ]

    assert all(figure is not None for figure in figures)
