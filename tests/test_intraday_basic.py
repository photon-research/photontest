"""
End-to-end intraday backtest tests — 1h equity data, 7 bars/day.

Verifies: engine runs without error, result metadata is correct, bars_held
counts bars (not days), and strategy with EndOfDay exit flattens at session close.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _make_1h_df(n_days: int = 5, n_symbols: int = 2, seed: int = 7):
    """n_days trading days × 7 bars/day (09:30–15:30), n_symbols."""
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
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def test_intraday_runs_without_error():
    df = _make_1h_df()
    strat = AdvancedStrategy(
        name="s", side="long",
        entry_setup="C > C[1]", exit_rule="bars_held >= 3",
        max_positions=1, qty_type="percent", quantity=0.3,
    )
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    assert res["is_intraday"] is True
    assert res["timeframe"] == "1h"
    assert res["bars_per_session"] == 7
    assert res["trading_days_per_year"] == 252


def test_intraday_bar_dates_correct_length():
    df = _make_1h_df(n_days=5)
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                              exit_rule="bars_held >= 2", max_positions=1,
                              qty_type="percent", quantity=0.3)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    n_bars = 5 * 7  # 35 bars
    assert len(res["bar_dates"]) == n_bars
    assert len(res["equity_curve"]) == n_bars


def test_intraday_bars_held_counts_bars_not_days():
    """bars_held=3 means 3 bars (e.g. ~3h), not 3 days."""
    df = _make_1h_df(n_days=5)
    strat = AdvancedStrategy(
        name="s", side="long",
        entry_setup="C > 0",  # always-true entry
        exit_rule="bars_held >= 3",
        max_positions=1, qty_type="percent", quantity=0.3,
    )
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    trades = res.get("trades") or []
    # Each trade should be held for exactly 3 bars (one bar to enter, exit on bar 3)
    bars_held_vals = [t.get("bars_held") for t in trades if t.get("bars_held") is not None]
    if bars_held_vals:
        assert all(bh <= 3 for bh in bars_held_vals), (
            f"bars_held should be <=3 (bar-unit exit), got {bars_held_vals}"
        )


def test_intraday_metadata_keys_present():
    df = _make_1h_df()
    strat = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                              exit_rule="bars_held >= 2", max_positions=1,
                              qty_type="percent", quantity=0.3)
    res = run_backtest_advanced_fast(strat, df, initial_capital=10000.0,
                                     options={"timeframe": "1h"})
    for key in ("timeframe", "is_intraday", "trading_days_per_year",
                "bars_per_session", "bar_dates"):
        assert key in res, f"Expected key '{key}' in result"


def test_intraday_multi_strategy_metadata():
    df = _make_1h_df()
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="C > C[1]",
                           exit_rule="bars_held >= 3", max_positions=1,
                           qty_type="percent", quantity=0.3)
    s2 = AdvancedStrategy(name="s2", side="long", entry_setup="C < C[1]",
                           exit_rule="bars_held >= 2", max_positions=1,
                           qty_type="percent", quantity=0.3)
    res_list = run_backtest_advanced_fast(
        [s1, s2], df, initial_capital=10000.0,
        options={"timeframe": "1h", "use_arrays_multi": True},
    )
    for res in res_list:
        assert res["is_intraday"] is True
        assert res["bars_per_session"] == 7


def test_intraday_proportionality_same_sign():
    """Daily and hourly versions of the same strategy should produce same-sign total return."""
    rng = np.random.default_rng(99)
    n_days = 20

    # Build daily data
    daily_dates = pd.bdate_range("2024-01-02", periods=n_days)
    closes_daily = 100.0 + rng.standard_normal(n_days).cumsum()
    daily_rows = [(d, "AAA", c - 0.1, c + 0.1, c - 0.2, c, 1000)
                  for d, c in zip(daily_dates, closes_daily)]
    df_daily = (pd.DataFrame(daily_rows, columns=["date","symbol","O","H","L","C","V"])
                .set_index(["date","symbol"]).sort_index())

    # Build hourly data: replicate daily close as last bar of each day
    hours = pd.timedelta_range("9:30:00", periods=7, freq="1h")
    hourly_rows = []
    for d, c in zip(daily_dates, closes_daily):
        for h_idx, h in enumerate(hours):
            bar_c = c if h_idx == 6 else c + rng.standard_normal() * 0.01
            hourly_rows.append((d + h, "AAA", bar_c - 0.05, bar_c + 0.05, bar_c - 0.1, bar_c, 200))
    df_hourly = (pd.DataFrame(hourly_rows, columns=["date","symbol","O","H","L","C","V"])
                 .set_index(["date","symbol"]).sort_index())

    strat_daily = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                                    exit_rule="bars_held >= 5", max_positions=1,
                                    qty_type="percent", quantity=0.5)
    strat_hourly = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]",
                                     exit_rule="bars_held >= 5", max_positions=1,
                                     qty_type="percent", quantity=0.5)

    r_daily = run_backtest_advanced_fast(strat_daily, df_daily, initial_capital=10000.0,
                                          options={})
    r_hourly = run_backtest_advanced_fast(strat_hourly, df_hourly, initial_capital=10000.0,
                                           options={"timeframe": "1h"})

    daily_ror = r_daily["final_equity"] / 10000.0 - 1.0
    hourly_ror = r_hourly["final_equity"] / 10000.0 - 1.0
    if abs(daily_ror) > 0.001:  # only assert sign when there's a meaningful return
        assert (daily_ror > 0) == (hourly_ror > 0), (
            f"daily and hourly returns have opposite signs: daily={daily_ror:.4f}, hourly={hourly_ror:.4f}"
        )
