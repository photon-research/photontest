"""Reporting wrappers preserve the selected curve's canonical metric meaning."""

import pytest

from photontest.metrics import PortfolioReport, calculate_stats


@pytest.mark.parametrize("open_profit", [20., -20.])
def test_report_net_profit_includes_open_pnl_like_direct_metrics(open_profit):
    result = {
        "strategy_name": "Example", "initial_capital": 100000.,
        "final_equity": 100010. + open_profit,
        "equity_curve": [100000., 100010., 100010. + open_profit],
        "dates": ["2025-01-06", "2025-01-07", "2025-01-08"],
        "trades": [{"pnl": 10., "entry_price": 100., "exit_price": 110.,
                    "shares": 1., "bars_held": 1}],
    }
    direct = calculate_stats(result, metric_keys=["NetProfit"])
    report = PortfolioReport(
        [result], portfolio_result=result, metric_keys=["NetProfit"],
        use_tweq_equity=False, use_weighted_metrics=False,
    ).calculate_stats()
    assert report.loc["Example", "NetProfit"] == direct["NetProfit"]
    assert report.loc["PORTFOLIO", "NetProfit"] == direct["NetProfit"]
