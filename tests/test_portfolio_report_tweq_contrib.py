import numpy as np
import pandas as pd

from photontest.metrics import PortfolioReport


def test_portfolio_report_contrib_netprofit_matches_portfolio():
    # Synthetic per-strategy results with consistent NetProfit and weights
    initial_capital = 1000.0

    # s1: +20 NetProfit, weight 0.2
    s1_results = {
        "strategy_name": "s1",
        "trades": [
            {"pnl": 20.0, "entry_price": 100.0, "shares": 1, "bars_held": 1},
        ],
        "equity_curve": [initial_capital, initial_capital + 20.0],
        "initial_capital": initial_capital,
        "final_equity": initial_capital + 20.0,
        "equity_curve_tweq": [initial_capital * 0.2, initial_capital * 0.2 + 20.0],
        "tweq_weight": 0.2,
    }

    # s2: +10 NetProfit, weight 0.8
    s2_results = {
        "strategy_name": "s2",
        "trades": [
            {"pnl": 10.0, "entry_price": 100.0, "shares": 1, "bars_held": 1},
        ],
        "equity_curve": [initial_capital, initial_capital + 10.0],
        "initial_capital": initial_capital,
        "final_equity": initial_capital + 10.0,
        "equity_curve_tweq": [initial_capital * 0.8, initial_capital * 0.8 + 10.0],
        "tweq_weight": 0.8,
    }

    # Portfolio result consistent with contributions:
    # NetProfit_contrib = 0.2*20 + 0.8*10 = 12
    portfolio_equity = [initial_capital, initial_capital + 12.0]
    portfolio_result = {
        "strategy_name": "PORTFOLIO",
        "equity_curve": portfolio_equity,
        "initial_capital": initial_capital,
        "final_equity": initial_capital + 12.0,
        "trades": [],  # not needed for this assertion
    }

    report = PortfolioReport(
        per_strategy_results=[s1_results, s2_results],
        portfolio_result=portfolio_result,
        use_tweq_equity=True,
        use_weighted_metrics=True,
    )
    stats = report.calculate_stats()

    # Check contribution columns exist
    assert "NetProfit_contrib" in stats.columns
    assert "ROR_contrib" in stats.columns

    # Sum of per-strategy NetProfit_contrib should match portfolio NetProfit
    contrib_sum = float(stats.loc[["s1", "s2"], "NetProfit_contrib"].sum())
    portfolio_np = float(stats.loc["PORTFOLIO", "NetProfit"])
    assert np.isclose(contrib_sum, portfolio_np, atol=1e-6)
