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




# Two 1m sessions, two symbols: (H, L, C, V) per bar, None = no bar (a quiet minute). Typical price (H+L+C)/3.
_VWAP_BARS = {
    "2024-01-02 09:31": {"A": (11., 9., 10., 100.), "B": (21., 19., 20., 0.)},
    "2024-01-02 09:32": {"A": (13., 11., 12., 300.), "B": (22., 20., 21., 50.)},
    "2024-01-02 09:33": {"A": None, "B": (25., 23., 24., 150.)},
    "2024-01-02 09:34": {"A": (15., 13., 14., 0.), "B": (26., 24., 25., 100.)},
    "2024-01-03 09:31": {"A": (21., 19., 20., 100.), "B": (31., 29., 30., 0.)},
    "2024-01-03 09:32": {"A": (22., 20., 21., 100.), "B": (32., 30., 31., 10.)},
}
# By hand: sum(TP x V) / sum(V) since the session start, zero-volume and missing bars skipped, NaN until the first
# volume, reset at the next session.
_VWAP_WANT = {
    "A": [10., 11.5, 11.5, 11.5, 20., 20.5],
    "B": [np.nan, 21., 23.25, (1050. + 3600. + 2500.) / 300., np.nan, 31.],
}


def vwap_frame() -> pd.DataFrame:
    rows = [(pd.Timestamp(stamp), symbol, c, h, l, c, v)
            for stamp, bars in _VWAP_BARS.items() for symbol, bar in bars.items() if bar is not None
            for h, l, c, v in [bar]]
    return (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"]).sort_index())


def test_session_vwap_matrix_hand_values():
    from photontest.bar_context import build_session_vwap_matrix

    frame = vwap_frame()
    mats = {name: frame[name].unstack("symbol").to_numpy() for name in ("H", "L", "C", "V")}
    session_id = np.array([int(pd.Timestamp(stamp).strftime("%Y%m%d")) for stamp in _VWAP_BARS])
    got = build_session_vwap_matrix(mats["H"], mats["L"], mats["C"], mats["V"], session_id, dtype=np.float64)
    want = np.column_stack([_VWAP_WANT["A"], _VWAP_WANT["B"]])
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_session_vwap_reads_in_a_strategy():
    strat = _simple_strat(entry_setup="SessionVWAP > 11.4 & SessionVWAP < 11.6", exit_rule="bars_held >= 1")
    res = run_backtest_advanced_fast(strat, vwap_frame(), initial_capital=10000.0,
                                     options={"timeframe": "1m", "bars_per_session": 4, "time_index_guard": "off"})
    # only A's VWAP is ever near 11.5 (09:32 to 09:34 of the first session)
    assert res["trades"] and {t["symbol"] for t in res["trades"]} == {"A"}


@pytest.mark.parametrize("core", ["python", "rust"])
def test_this_close_exit_on_an_intraday_clock_warns_once(core):
    # W1-1 1.7: no live order fills at an intraday bar's close; the backtest says so once per run.
    import warnings

    from photontest.engine.run import run_backtest

    if core == "rust":
        pytest.importorskip("photon_rust_core")
    strategies = [_simple_strat(exit_rule="bars_held >= 1"), _simple_strat(exit_rule="bars_held >= 2")]
    strategies[1].name = "t"
    for strategy in strategies:
        strategy.exit_time = "this_close"
    daily = _make_df_from_timestamps(list(pd.bdate_range("2024-01-02", periods=6)))
    for frame, timeframe, want in ((vwap_frame(), "1m", 1), (daily, "1d", 0)):
        options = {"timeframe": timeframe, "time_index_guard": "off", "core": core}
        if timeframe == "1m":
            options["bars_per_session"] = 4
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_backtest(strategies, frame, 10000.0, options)
        hits = [w for w in caught if "this_close" in str(w.message) and "intraday clock" in str(w.message)]
        assert len(hits) == want, [str(w.message) for w in caught]
