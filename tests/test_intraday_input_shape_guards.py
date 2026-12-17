import pandas as pd
import pytest
import warnings

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _simple_strat() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="s",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=0.3,
    )


def _make_1h_df(n_days: int = 3, bars_per_day: int = 7) -> pd.DataFrame:
    trading_days = pd.bdate_range("2024-01-02", periods=n_days)
    hours = pd.timedelta_range("9:30:00", periods=bars_per_day, freq="1h")
    timestamps = sorted(day + h for day in trading_days for h in hours)
    rows = [(t, "AAA", 100.0, 100.1, 99.9, 100.0, 500) for t in timestamps]
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def _make_1h_df_tz(n_days: int = 3, bars_per_day: int = 7, tz: str = "America/New_York") -> pd.DataFrame:
    trading_days = pd.bdate_range("2024-01-02", periods=n_days)
    hours = pd.timedelta_range("9:30:00", periods=bars_per_day, freq="1h")
    timestamps = sorted((day + h).tz_localize(tz) for day in trading_days for h in hours)
    rows = [(t, "AAA", 100.0, 100.1, 99.9, 100.0, 500) for t in timestamps]
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def test_unsorted_timestamp_index_raises_by_default():
    """Photon's data contract fails closed on non-monotonic dates; the old warn-by-default
    behavior belonged to the removed V1 path."""
    df = _make_1h_df()
    df_unsorted = df.sample(frac=1.0, random_state=123)
    with pytest.raises(ValueError, match="non-monotonic"):
        run_backtest_advanced_fast(
            _simple_strat(),
            df_unsorted,
            initial_capital=10000.0,
            options={"timeframe": "1h"},
        )


def test_unsorted_timestamp_index_strict_raises():
    df = _make_1h_df().sample(frac=1.0, random_state=321)
    with pytest.raises(ValueError, match="not sorted ascending"):
        run_backtest_advanced_fast(
            _simple_strat(),
            df,
            initial_capital=10000.0,
            options={"timeframe": "1h", "time_index_guard": "strict"},
        )


def test_duplicate_index_rows_strict_raises():
    df = _make_1h_df()
    # Duplicate one exact (date, symbol) row.
    dup_row = df.iloc[[0]]
    df_dup = pd.concat([df, dup_row]).sort_index()
    with pytest.raises(ValueError, match="duplicate index rows"):
        run_backtest_advanced_fast(
            _simple_strat(),
            df_dup,
            initial_capital=10000.0,
            options={"timeframe": "1h", "time_index_guard": "strict"},
        )


def test_missing_intraday_bars_warns():
    # 1h equity expects 7 bars/session; provide 6 bars/day.
    df = _make_1h_df(bars_per_day=6)
    with pytest.warns(UserWarning, match="bar count != expected 7") as rec:
        run_backtest_advanced_fast(
            _simple_strat(),
            df,
            initial_capital=10000.0,
            options={"timeframe": "1h"},
        )
    assert len(rec) == 1


def test_time_index_guard_off_suppresses_irregular_bar_warnings():
    df = _make_1h_df(bars_per_day=6)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run_backtest_advanced_fast(
            _simple_strat(),
            df,
            initial_capital=10000.0,
            options={"timeframe": "1h", "time_index_guard": "off"},
        )
    assert len(w) == 0


def test_timezone_aware_intraday_index_passes_strict_guard():
    df = _make_1h_df_tz(n_days=2, bars_per_day=7)
    res = run_backtest_advanced_fast(
        _simple_strat(),
        df,
        initial_capital=10000.0,
        options={"timeframe": "1h", "time_index_guard": "strict"},
    )
    assert isinstance(res, dict)
    assert res["is_intraday"] is True


def test_invalid_time_index_guard_falls_back_to_warn_mode():
    df = _make_1h_df(bars_per_day=6)
    with pytest.warns(UserWarning, match="bar count != expected 7"):
        run_backtest_advanced_fast(
            _simple_strat(),
            df,
            initial_capital=10000.0,
            options={"timeframe": "1h", "time_index_guard": "invalid_mode"},
        )
