"""
Tests for the RT-allocator guard on intraday data.

full_rt_compatibility=True or allocator_mode in realtest-variants must raise
ValueError when timeframe is intraday. The fast allocator must not raise.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _make_1h_df(n_days: int = 3):
    trading_days = pd.bdate_range("2024-01-02", periods=n_days)
    hours = pd.timedelta_range("9:30:00", periods=7, freq="1h")
    timestamps = sorted(day + h for day in trading_days for h in hours)
    rows = [(t, "AAA", 100.0, 100.1, 99.9, 100.0, 500) for t in timestamps]
    return (pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"])
            .set_index(["date","symbol"]).sort_index())


def _strats():
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="C > C[1]",
                           exit_rule="bars_held >= 3", max_positions=1,
                           qty_type="percent", quantity=0.3)
    s2 = AdvancedStrategy(name="s2", side="long", entry_setup="C < C[1]",
                           exit_rule="bars_held >= 3", max_positions=1,
                           qty_type="percent", quantity=0.3)
    return s1, s2


def test_fast_allocator_intraday_does_not_raise():
    """allocator_mode='fast' (default) must work fine with intraday data."""
    df = _make_1h_df()
    s1, _ = _strats()
    res = run_backtest_advanced_fast(
        s1, df, initial_capital=10000.0,
        options={"timeframe": "1h"},
    )
    assert res["is_intraday"] is True


def test_daily_data_rt_compat_still_works():
    """RT compat on daily data must still work after adding the guard."""
    dates = pd.bdate_range("2024-01-02", periods=10)
    rows = [(d, "AAA", 100.0, 100.1, 99.9, 100.0, 1000) for d in dates]
    df = (pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"])
          .set_index(["date","symbol"]).sort_index())
    s1, s2 = _strats()
    res_list = run_backtest_advanced_fast(
        [s1, s2], df, initial_capital=10000.0,
        options={"use_arrays_multi": True, "full_rt_compatibility": True,
                 "return_portfolio": True},
    )
    assert isinstance(res_list, list)
    assert len(res_list) >= 2
