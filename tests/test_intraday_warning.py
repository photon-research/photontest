"""
What a run says when intraday data comes without timeframe='...' in the options.

Nothing said: one line names the bar size read from the times. timeframe='1d' on such bars: a warning.
If timeframe is correctly specified, no warning.
"""
import warnings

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


def _simple_strat():
    return AdvancedStrategy(
        name="s", side="long",
        entry_setup="C > C[1]", exit_rule="bars_held >= 3",
        max_positions=1, qty_type="percent", quantity=0.3,
    )


def test_intraday_data_without_timeframe_warns():
    df = _make_1h_df()
    strat = _simple_strat()
    with pytest.warns(UserWarning, match="read from the bars' times: a bar is 1h long"):
        run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                   options={})
    with pytest.warns(UserWarning, match="the bars come several times a day, but the run takes each for a day"):
        run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                   options={"timeframe": "1d"})


def test_intraday_data_without_timeframe_warns_on_reference_parity_path():
    """
    Even if use_arrays_single=True triggers the single-strategy reference parity
    early-return path, the bar size read from the times is still said.
    """
    df = _make_1h_df()
    strat = _simple_strat()
    with pytest.warns(UserWarning, match="read from the bars' times: a bar is 1h long"):
        run_backtest_advanced_fast(
            strat, df, initial_capital=10000.0, options={"use_arrays_single": True}
        )


def test_intraday_data_with_correct_timeframe_no_warning():
    """When timeframe='1h' is set, no UserWarning about intraday detection."""
    df = _make_1h_df()
    strat = _simple_strat()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                   options={"timeframe": "1h"})
    intraday_warns = [x for x in w if "bar" in str(x.message)]
    assert len(intraday_warns) == 0


def test_daily_data_no_intraday_warning():
    """Daily data never triggers the intraday detection warning."""
    dates = pd.bdate_range("2024-01-02", periods=10)
    rows = [(d, "AAA", 100.0, 100.1, 99.9, 100.0, 1000) for d in dates]
    df = (pd.DataFrame(rows, columns=["date","symbol","O","H","L","C","V"])
          .set_index(["date","symbol"]).sort_index())
    strat = _simple_strat()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                   options={})
    intraday_warns = [x for x in w if "bar" in str(x.message)]
    assert len(intraday_warns) == 0


def test_reference_parity_path_injects_timeframe_metadata():
    dates = pd.bdate_range("2024-01-02", periods=10)
    rows = [(d, "AAA", 100.0, 100.1, 99.9, 100.0, 1000) for d in dates]
    df = (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
          .set_index(["date", "symbol"]).sort_index())
    strat = _simple_strat()
    res = run_backtest_advanced_fast(
        strat, df, initial_capital=10000.0, options={"use_arrays_single": True}
    )
    assert "bar_dates" in res
    assert res.get("timeframe") == "1d"
    assert res.get("is_intraday") is False


def test_reference_parity_path_respects_analysis_start_for_bar_dates():
    dates = pd.bdate_range("2024-01-02", periods=10)
    rows = [(d, "AAA", 100.0, 100.1, 99.9, 100.0, 1000) for d in dates]
    df = (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
          .set_index(["date", "symbol"]).sort_index())
    strat = _simple_strat()
    res = run_backtest_advanced_fast(
        strat,
        df,
        initial_capital=10000.0,
        options={"use_arrays_single": True, "analysis_start": "2024-01-08"},
    )
    first_bar = pd.Timestamp(res["bar_dates"][0])
    assert first_bar >= pd.Timestamp("2024-01-08")
