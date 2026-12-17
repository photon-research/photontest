import pytest
import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.metrics import PortfolioReport

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*allocator_mode=.*deprecated.*:DeprecationWarning"
)


def _make_simple_df():
    dates = pd.date_range("2021-01-01", periods=5, freq="D")
    rows = []
    for d in dates:
        c = 100.0 + (dates.get_loc(d) * 1.0)
        rows.append((d, "AAA", c - 0.5, c + 0.5, c - 1.0, c, 1000))
    df = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"]).sort_index()
    return df


def test_portfolio_report_uses_tweq_equity_and_produces_weighted_columns():
    df = _make_simple_df()
    s1 = AdvancedStrategy(
        name="s1",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    s2 = AdvancedStrategy(
        name="s2",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    res_list = run_backtest_advanced_fast(
        [s1, s2],
        df,
        initial_capital=10000.0,
        options={
            "use_arrays_multi": True,
            "shared_cash": True,
            "allocator_mode": "realtest",
        },
    )
    portfolio = next(result for result in res_list if result["name"] == "PORTFOLIO")
    per_strategy = [result for result in res_list if result is not portfolio]
    report = PortfolioReport(per_strategy, portfolio_result=portfolio, use_tweq_equity=True)
    stats = report.calculate_stats()
    # Expect contribution columns to be present for strategies (not necessarily for portfolio row)
    assert "ROR_contrib" in stats.columns
    assert "NetProfit_contrib" in stats.columns
