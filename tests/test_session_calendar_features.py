import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
import photontest.engine_advanced_fast as eng
from photontest.bar_context import build_bar_context_vectors
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _make_df_from_timestamps(timestamps: list[pd.Timestamp]) -> pd.DataFrame:
    closes = np.linspace(100.0, 101.5, len(timestamps))
    rows = [(t, "AAA", c - 0.05, c + 0.1, c - 0.1, c, 1000.0) for t, c in zip(timestamps, closes)]
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def _simple_strat(entry_setup: str = "C > 0", exit_rule: str = "bars_held >= 2") -> AdvancedStrategy:
    return AdvancedStrategy(
        name="s",
        side="long",
        entry_setup=entry_setup,
        exit_rule=exit_rule,
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )


def test_session_boundary_relabels_endofday_for_overnight_sessions():
    ts = [
        pd.Timestamp("2024-01-02 19:00:00"),
        pd.Timestamp("2024-01-03 10:00:00"),
        pd.Timestamp("2024-01-03 16:00:00"),
        pd.Timestamp("2024-01-03 19:00:00"),
        pd.Timestamp("2024-01-04 10:00:00"),
        pd.Timestamp("2024-01-04 16:00:00"),
    ]
    # Three-bar sessions are declared: EndOfDay falls on a session's third bar, never on a
    # bar made last only by the next session's first bar (Q6).
    default_ctx = build_bar_context_vectors(np.array(ts), bars_per_session=3)
    overnight_ctx = build_bar_context_vectors(np.array(ts), session_boundary_time="18:00", bars_per_session=3)
    assert np.where(default_ctx["EndOfDay"] == 1.0)[0].tolist() == [3]
    assert np.where(overnight_ctx["EndOfDay"] == 1.0)[0].tolist() == [2, 5]


def test_bartime_and_session_identifiers_work_in_strategy_expressions():
    days = pd.bdate_range("2024-01-02", periods=4)
    offsets = [pd.Timedelta(hours=9, minutes=30), pd.Timedelta(hours=12, minutes=30), pd.Timedelta(hours=15, minutes=30)]
    ts = [d + off for d in days for off in offsets]
    df = _make_df_from_timestamps(ts)
    strat = _simple_strat(
        entry_setup="BarTime >= 930 & SessionHigh >= SessionOpen",
        exit_rule="BarTime >= 1530 | C <= SessionLow",
    )
    res = run_backtest_advanced_fast(
        strat,
        df,
        initial_capital=10000.0,
        options={"timeframe": "1h", "bars_per_session": 3, "time_index_guard": "strict"},
    )
    trades = res.get("trades") or []
    assert len(trades) > 0
    assert all((t.get("bars_held") or 0) <= 3 for t in trades)


def test_half_day_session_warns_with_custom_session_boundary():
    ts = [
        pd.Timestamp("2024-01-02 19:00:00"),
        pd.Timestamp("2024-01-03 10:00:00"),
        pd.Timestamp("2024-01-03 16:00:00"),  # full session (3 bars)
        pd.Timestamp("2024-01-03 19:00:00"),
        pd.Timestamp("2024-01-04 10:00:00"),  # half-day session (2 bars)
    ]
    df = _make_df_from_timestamps(ts)
    with pytest.warns(UserWarning, match="bar count != expected 3"):
        run_backtest_advanced_fast(
            _simple_strat(),
            df,
            initial_capital=10000.0,
            options={
                "timeframe": "1h",
                "bars_per_session": 3,
                "session_boundary_time": "18:00",
                "time_index_guard": "warn",
                },
        )


def test_dst_calendar_with_timezone_aware_bars_passes_strict_guard():
    session_days = pd.DatetimeIndex(["2024-03-08", "2024-03-11"])  # spans US DST switch weekend
    offsets = [pd.Timedelta(hours=9, minutes=30), pd.Timedelta(hours=10, minutes=30), pd.Timedelta(hours=11, minutes=30)]
    ts = [(d + off).tz_localize("America/New_York") for d in session_days for off in offsets]
    df = _make_df_from_timestamps(ts)
    res = run_backtest_advanced_fast(
        _simple_strat(entry_setup="BarTime >= 930", exit_rule="EndOfDay"),
        df,
        initial_capital=10000.0,
        options={
            "timeframe": "1h",
            "bars_per_session": 3,
            "time_index_guard": "strict",
            "session_boundary_time": "00:00",
            },
    )
    assert isinstance(res, dict)
    assert res["is_intraday"] is True


def test_session_identifier_forces_arrays_path_on_daily_single_strategy():
    days = pd.bdate_range("2024-01-02", periods=8)
    ts = [d for d in days]
    df = _make_df_from_timestamps(ts)
    strat = _simple_strat(entry_setup="C > 0", exit_rule="SessionOpen > 0")
    res = run_backtest_advanced_fast(
        strat,
        df,
        initial_capital=10000.0,
        options={"use_arrays_single": True},
    )
    trades = res.get("trades") or []
    assert len(trades) > 0
    assert all((t.get("bars_held") or 0) == 1 for t in trades)


def test_invalid_session_boundary_time_raises():
    days = pd.bdate_range("2024-01-02", periods=2)
    df = _make_df_from_timestamps([d + pd.Timedelta(hours=9, minutes=30) for d in days])
    with pytest.raises(ValueError, match="session_boundary_time"):
        run_backtest_advanced_fast(
            _simple_strat(),
            df,
            initial_capital=10000.0,
            options={"timeframe": "1h", "session_boundary_time": "24:00"},
        )


