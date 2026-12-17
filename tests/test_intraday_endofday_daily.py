"""
Tests for EndOfDay expression variable behavior on both daily and intraday data.

Daily: EndOfDay must always be 1.0 (every daily bar IS end of day).
Intraday: EndOfDay=1 only on the last bar of each session; mid-session bars=0.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _make_daily_df(n_bars: int = 10):
    dates = pd.bdate_range("2024-01-02", periods=n_bars)
    closes = np.linspace(100.0, 110.0, n_bars)
    rows = [(d, "AAA", c - 0.1, c + 0.1, c - 0.2, c, 1000)
            for d, c in zip(dates, closes)]
    return (pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"])
            .set_index(["date","symbol"]).sort_index())


def _make_1h_df(n_days: int = 3):
    trading_days = pd.bdate_range("2024-01-02", periods=n_days)
    hours = pd.timedelta_range("9:30:00", periods=7, freq="1h")
    timestamps = sorted(day + h for day in trading_days for h in hours)
    closes = np.linspace(100.0, 102.0, len(timestamps))
    rows = [(t, "AAA", c - 0.05, c + 0.05, c - 0.1, c, 500)
            for t, c in zip(timestamps, closes)]
    return (pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"])
            .set_index(["date","symbol"]).sort_index())


def test_endofday_always_1_on_daily_data():
    """
    On daily data, every bar close IS end-of-day.
    exit_rule="EndOfDay" should exit on every bar → bars_held=1 for all trades.
    Edge-case guard: even with use_arrays_single=True, engine should auto-route
    to arrays when EndOfDay is present (reference path lacks EndOfDay context).
    """
    df = _make_daily_df(n_bars=10)
    strat = AdvancedStrategy(
        name="s", side="long",
        entry_setup="C > 0",   # always enter
        exit_rule="EndOfDay",  # exit every bar
        max_positions=1, qty_type="percent", quantity=0.5,
    )
    # use_arrays_single=True would previously early-return to the reference engine
    # and EndOfDay was undefined there. Engine now auto-routes this expression.
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"use_arrays_single": True})
    trades = res.get("trades") or []
    assert len(trades) > 0
    bars_held = [t.get("bars_held") for t in trades]
    assert all(bh == 1 for bh in bars_held if bh is not None), (
        f"On daily data, EndOfDay exit should produce bars_held=1; got {bars_held}"
    )


def test_endofday_valid_in_expression_with_daily_data():
    """EndOfDay in combined expression should work without errors on daily data."""
    df = _make_daily_df(n_bars=15)
    strat = AdvancedStrategy(
        name="s", side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 10 | EndOfDay",  # EndOfDay=1 → exits every bar after entry
        max_positions=1, qty_type="percent", quantity=0.5,
    )
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"use_arrays_single": True})
    assert isinstance(res, dict)
    assert "equity_curve" in res


def test_endofday_1_on_last_bar_of_session_intraday():
    """
    On 1h data with 7 bars/day, EndOfDay should be 1 on bar 7 (15:30) of each day
    and 0 on bars 1–6 (09:30–14:30).

    We test indirectly: a strategy that exits on EndOfDay should hold at most 7 bars.
    """
    df = _make_1h_df(n_days=5)
    strat = AdvancedStrategy(
        name="s", side="long",
        entry_setup="C > 0",   # always enter
        exit_rule="EndOfDay",  # exit at session close
        max_positions=1, qty_type="percent", quantity=0.3,
    )
    # timeframe="1h" forces arrays engine which has calendar vars in exit context
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h", "use_arrays_multi": True})
    trades = res.get("trades") or []
    assert len(trades) > 0
    bars_held = [t.get("bars_held") for t in trades if t.get("bars_held") is not None]
    # Each intraday trade can last at most 7 bars (one full session)
    assert all(bh <= 7 for bh in bars_held), (
        f"EndOfDay intraday trades should be <=7 bars; got max={max(bars_held)}"
    )


def test_endofday_combined_exit_intraday():
    """exit_rule='bars_held >= 3 | EndOfDay' exits at bar 3 or session end."""
    df = _make_1h_df(n_days=5)
    strat = AdvancedStrategy(
        name="s", side="long",
        entry_setup="C > 0",
        exit_rule="bars_held >= 3 | EndOfDay",
        max_positions=1, qty_type="percent", quantity=0.3,
    )
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h", "use_arrays_multi": True})
    trades = res.get("trades") or []
    assert len(trades) > 0
    bars_held = [t.get("bars_held") for t in trades if t.get("bars_held") is not None]
    assert all(bh <= 7 for bh in bars_held), (
        f"bars_held should be <=7; got {bars_held}"
    )


def test_endofday_metadata_in_daily_result():
    """Daily EndOfDay run should include intraday/timeframe metadata."""
    df = _make_daily_df(n_bars=8)
    strat = AdvancedStrategy(
        name="s", side="long",
        entry_setup="C > 0",
        exit_rule="EndOfDay",
        max_positions=1, qty_type="percent", quantity=0.5,
    )
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"use_arrays_single": True})
    assert "equity_curve" in res
    assert len(res["equity_curve"]) == 8
    assert res.get("timeframe") == "1d"
    assert res.get("is_intraday") is False
    assert "bar_dates" in res
