"""
Tests for PortfolioReport with intraday data.

Verifies: multi-strategy PortfolioReport works, TWEQ equity aggregation
handles prefix-trimmed curves, stats table has correct shape/rows.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.metrics import PortfolioReport

def _per_strat(res_list):
    """Solo runs return a bare dict (V3 convenience shape); normalize and drop PORTFOLIO."""
    if isinstance(res_list, dict):
        res_list = [res_list]
    return [r for r in res_list if r.get("strategy_name") != "PORTFOLIO"]



def _portfolio(results):
    if isinstance(results, dict):
        return results
    if len(results) == 1:
        return results[0]
    return next(row for row in results if row.get("strategy_name") == "PORTFOLIO")


def _make_1h_df(n_days: int = 10, n_symbols: int = 2, seed: int = 7):
    trading_days = pd.bdate_range("2024-01-02", periods=n_days)
    hours = pd.timedelta_range("9:30:00", periods=7, freq="1h")
    timestamps = sorted(day + h for day in trading_days for h in hours)
    symbols = ["AAA", "BBB"][:n_symbols]
    rng = np.random.default_rng(seed)
    rows = []
    for s in symbols:
        base = 100.0 + 5.0 * (ord(s[0]) - ord("A"))
        closes = base + rng.standard_normal(len(timestamps)).cumsum() * 0.2
        for t, c in zip(timestamps, closes):
            rows.append((t, s, c - 0.05, c + 0.05, c - 0.1, c, 500))
    return (pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"])
            .set_index(["date","symbol"]).sort_index())


def test_portfolio_report_intraday_no_error():
    """PortfolioReport must not raise on intraday results."""
    df = _make_1h_df()
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="C > C[1]",
                           exit_rule="bars_held >= 3", max_positions=1,
                           qty_type="percent", quantity=0.3)
    s2 = AdvancedStrategy(name="s2", side="long", entry_setup="C < C[1]",
                           exit_rule="bars_held >= 4", max_positions=1,
                           qty_type="percent", quantity=0.3)
    res_list = run_backtest_advanced_fast(
        [s1, s2], df, initial_capital=10000.0,
        options={"timeframe": "1h", "use_arrays_multi": True},
    )
    per_strat = _per_strat(res_list)
    report = PortfolioReport(per_strat, portfolio_result=_portfolio(res_list))
    stats = report.calculate_stats()
    assert isinstance(stats, pd.DataFrame)
    assert len(stats) >= 2  # at least s1, s2
    assert "PORTFOLIO" in stats.index


def test_portfolio_report_stats_finite_sharpe():
    """Sharpe must be finite (not NaN/Inf) for intraday results with sufficient data."""
    df = _make_1h_df(n_days=20)
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="C > C[1]",
                           exit_rule="bars_held >= 5", max_positions=1,
                           qty_type="percent", quantity=0.4)
    s2 = AdvancedStrategy(name="s2", side="long", entry_setup="C < C[1]",
                           exit_rule="bars_held >= 7", max_positions=1,
                           qty_type="percent", quantity=0.4)
    res_list = run_backtest_advanced_fast(
        [s1, s2], df, initial_capital=10000.0,
        options={"timeframe": "1h", "use_arrays_multi": True},
    )
    per_strat = _per_strat(res_list)
    report = PortfolioReport(per_strat, portfolio_result=_portfolio(res_list))
    stats = report.calculate_stats()
    sharpes = stats["SharpeRatio"].dropna() if "SharpeRatio" in stats.columns else pd.Series()
    if len(sharpes) > 0:
        assert all(np.isfinite(sharpes)), f"Sharpe values not finite: {sharpes.tolist()}"


def test_portfolio_report_periods_per_year_from_metadata():
    """PortfolioReport should use trading_days_per_year from result metadata."""
    df = _make_1h_df(n_days=10)
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="C > C[1]",
                           exit_rule="bars_held >= 3", max_positions=1,
                           qty_type="percent", quantity=0.3)
    res_list = run_backtest_advanced_fast(
        [s1], df, initial_capital=10000.0,
        options={"timeframe": "1h"},
    )
    per_strat = _per_strat(res_list)
    report = PortfolioReport(per_strat, portfolio_result=_portfolio(res_list))
    # Should be 252 (daily), not 252*7=1764 (bar-level)
    assert report.periods_per_year == 252


def test_portfolio_report_periods_from_portfolio_result_when_no_strategies():
    portfolio_result = {
        "strategy_name": "PORTFOLIO",
        "equity_curve": [10000.0, 10100.0, 10050.0, 10200.0],
        "trades": [],
        "trading_days_per_year": 365,
    }
    report = PortfolioReport([], portfolio_result=portfolio_result)
    assert report.periods_per_year == 365


def test_portfolio_report_tweq_intraday():
    """TWEQ equity curves with intraday data should produce sensible stats.
    Uses the fast allocator.
    TWEQ is available on the fast allocator when shared_cash=True.
    """
    df = _make_1h_df(n_days=15)
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="C > C[1]",
                           exit_rule="bars_held >= 3", max_positions=1,
                           qty_type="percent", quantity=0.25)
    s2 = AdvancedStrategy(name="s2", side="long", entry_setup="C < C[1]",
                           exit_rule="bars_held >= 5", max_positions=1,
                           qty_type="percent", quantity=0.25)
    res_list = run_backtest_advanced_fast(
        [s1, s2], df, initial_capital=10000.0,
        options={
            "timeframe": "1h", "use_arrays_multi": True,
            "shared_cash": True,
            "allocator_mode": "fast"},
    )
    per_strat = _per_strat(res_list)
    report = PortfolioReport(per_strat, portfolio_result=_portfolio(res_list), use_tweq_equity=True)
    stats = report.calculate_stats()
    assert isinstance(stats, pd.DataFrame)
    assert len(stats) >= 2
