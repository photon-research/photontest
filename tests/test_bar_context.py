import numpy as np
import pandas as pd

from photontest.bar_context import build_bar_context_vectors, build_period_selected_mask, build_session_ohl_matrices, parse_session_boundary_minutes


def _legacy_vectors(all_dates: np.ndarray) -> dict[str, np.ndarray]:
    dt = pd.to_datetime(all_dates)
    d_len = len(dt)
    out = {
        "BarNum": np.arange(1, d_len + 1, dtype=np.int32),
        "BarDate": np.zeros(d_len, dtype=np.int32),
        "DayOfWeek": np.zeros(d_len, dtype=np.int8),
        "DateMonth": np.zeros(d_len, dtype=np.int8),
        "DateYear": np.zeros(d_len, dtype=np.int16),
        "Day": np.zeros(d_len, dtype=np.int8),
        "EndOfDay": np.zeros(d_len, dtype=np.float32),
        "EndOfMonth": np.zeros(d_len, dtype=np.float32),
        "EndOfQuarter": np.zeros(d_len, dtype=np.float32),
    }
    for r in range(d_len):
        d = pd.Timestamp(dt[r])
        out["BarDate"][r] = int(d.strftime("%Y%m%d"))
        out["DayOfWeek"][r] = d.weekday() + 1
        out["DateMonth"][r] = d.month
        out["DateYear"][r] = d.year
        out["Day"][r] = d.day
        if r + 1 < d_len:
            nd = pd.Timestamp(dt[r + 1])
            out["EndOfDay"][r] = 1.0 if nd.date() != d.date() else 0.0
            out["EndOfMonth"][r] = 1.0 if nd.month != d.month else 0.0
            out["EndOfQuarter"][r] = 1.0 if (nd.month - 1) // 3 != (d.month - 1) // 3 else 0.0
        else:
            out["EndOfDay"][r] = 1.0
            out["EndOfMonth"][r] = 1.0
            out["EndOfQuarter"][r] = 1.0
    return out


def test_bar_context_daily_parity_with_legacy():
    dates = pd.bdate_range("2024-01-02", periods=8).to_numpy()
    new_ctx = build_bar_context_vectors(dates)
    old_ctx = _legacy_vectors(dates)
    for key in ("BarNum", "BarDate", "DayOfWeek", "DateMonth", "DateYear", "Day"):
        np.testing.assert_array_equal(new_ctx[key], old_ctx[key])
    for key in ("EndOfDay", "EndOfMonth", "EndOfQuarter"):
        # The legacy rule ended every period at the data's last bar; the next
        # session is unknown there, so 2024-01-11 ends only its day (Q6).
        np.testing.assert_allclose(new_ctx[key][:-1], old_ctx[key][:-1], rtol=0.0, atol=0.0)
    assert (new_ctx["EndOfDay"][-1], new_ctx["EndOfMonth"][-1], new_ctx["EndOfQuarter"][-1]) == (1.0, 0.0, 0.0)


def test_bar_context_intraday_parity_with_legacy():
    days = pd.bdate_range("2024-01-02", periods=3)
    hours = pd.timedelta_range("9:30:00", periods=7, freq="1h")
    dates = np.array(sorted(day + h for day in days for h in hours))
    new_ctx = build_bar_context_vectors(dates, timeframe="1h")
    old_ctx = _legacy_vectors(dates)
    for key in ("BarNum", "BarDate", "DayOfWeek", "DateMonth", "DateYear", "Day"):
        np.testing.assert_array_equal(new_ctx[key], old_ctx[key])
    for key in ("EndOfDay", "EndOfMonth", "EndOfQuarter"):
        np.testing.assert_allclose(new_ctx[key][:-1], old_ctx[key][:-1], rtol=0.0, atol=0.0)
    assert (new_ctx["EndOfDay"][-1], new_ctx["EndOfMonth"][-1]) == (1.0, 0.0)


def test_bar_context_intraday_session_end_without_a_schedule_is_unplaceable():
    from photontest.bar_context import refuse_unplaceable_calendar_reads
    import pytest

    dates = pd.to_datetime(["2024-01-02 09:30", "2024-01-02 10:30", "2024-01-03 09:30"])
    ctx = build_bar_context_vectors(dates)
    assert np.isnan(ctx["EndOfDay"]).all() and np.isnan(ctx["BarsLeft"]).all()
    refuse_unplaceable_calendar_reads(ctx, {"BarDate", "DayOfWeek"})
    with pytest.raises(ValueError, match="EndOfDay needs a declared session end"):
        refuse_unplaceable_calendar_reads(ctx, {"endofday"})


def test_session_boundary_parser_validation():
    assert parse_session_boundary_minutes("18:00") == 18 * 60
    assert parse_session_boundary_minutes("00:00") == 0
    for invalid in ("24:00", "11:60", "abc", "1800"):
        try:
            parse_session_boundary_minutes(invalid)
            assert False, f"expected ValueError for {invalid}"
        except ValueError:
            pass


def test_session_ohl_matrices_reset_by_session():
    o = np.array([[10.0], [11.0], [12.0], [20.0], [19.0]], dtype=np.float64)
    h = np.array([[10.5], [11.5], [12.5], [20.5], [21.5]], dtype=np.float64)
    l = np.array([[9.5], [10.5], [11.5], [19.5], [18.5]], dtype=np.float64)
    session_id = np.array([1, 1, 1, 2, 2], dtype=np.int32)
    s_open, s_high, s_low = build_session_ohl_matrices(o, h, l, session_id, dtype=np.float64)
    np.testing.assert_allclose(s_open[:, 0], np.array([10.0, 10.0, 10.0, 20.0, 20.0]))
    np.testing.assert_allclose(s_high[:, 0], np.array([10.5, 11.5, 12.5, 20.5, 21.5]))
    np.testing.assert_allclose(s_low[:, 0], np.array([9.5, 9.5, 9.5, 19.5, 18.5]))


def test_bar_context_datebars_and_barsleft_intraday():
    days = pd.bdate_range("2024-01-02", periods=2)
    hours = pd.to_timedelta(["09:30:00", "10:30:00", "11:30:00"])
    dates = np.array(sorted(day + h for day in days for h in hours))
    ctx = build_bar_context_vectors(dates, timeframe="1h", bars_per_session=3)
    np.testing.assert_array_equal(ctx["DateBars"], np.array([3, 3, 3, 3, 3, 3], dtype=np.int32))
    np.testing.assert_array_equal(ctx["BarsLeft"], np.array([2, 1, 0, 2, 1, 0], dtype=np.int32))


def test_bar_context_barsleft_uses_scheduled_session_size_when_configured():
    dates = pd.to_datetime([
        "2024-01-02 09:30:00",
        "2024-01-02 10:30:00",
        "2024-01-02 11:30:00",
    ])
    ctx = build_bar_context_vectors(dates, timeframe="1h", market="equity")
    np.testing.assert_array_equal(ctx["DateBars"], np.array([7, 7, 7], dtype=np.int32))
    np.testing.assert_array_equal(ctx["BarsLeft"], np.array([6, 5, 4], dtype=np.int32))
    np.testing.assert_array_equal(ctx["EndOfDay"], np.array([0.0, 0.0, 0.0], dtype=np.float32))


def test_bar_context_barsleft_respects_explicit_bars_per_session_override():
    dates = pd.to_datetime([
        "2024-01-02 09:30:00",
        "2024-01-02 10:30:00",
        "2024-01-02 11:30:00",
    ])
    ctx = build_bar_context_vectors(dates, timeframe="1h", bars_per_session=3)
    np.testing.assert_array_equal(ctx["DateBars"], np.array([3, 3, 3], dtype=np.int32))
    np.testing.assert_array_equal(ctx["BarsLeft"], np.array([2, 1, 0], dtype=np.int32))
    np.testing.assert_array_equal(ctx["EndOfDay"], np.array([0.0, 0.0, 1.0], dtype=np.float32))


def test_bar_context_end_of_week_and_year_flags():
    dates = pd.to_datetime(["2022-12-29", "2022-12-30", "2023-01-02", "2023-01-03"])
    ctx = build_bar_context_vectors(dates)
    # 2023-01-03 is the data's last bar: its week and year are not over (Q6).
    np.testing.assert_array_equal(ctx["EndOfWeek"], np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(ctx["EndOfYear"], np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))


def test_bar_context_trading_day_of_month_counts_sessions():
    days = pd.bdate_range("2024-01-30", periods=4)
    hours = pd.to_timedelta(["09:30:00", "10:30:00"])
    dates = np.array(sorted(day + h for day in days for h in hours))
    ctx = build_bar_context_vectors(dates)
    np.testing.assert_array_equal(ctx["TradingDayOfMonth"], np.array([1, 1, 2, 2, 1, 1, 2, 2], dtype=np.int32))


def test_period_selected_mask_uses_analysis_window_and_date_only_end_inclusively():
    dates = pd.to_datetime([
        "2024-01-02 09:30:00",
        "2024-01-02 10:30:00",
        "2024-01-03 09:30:00",
        "2024-01-03 10:30:00",
        "2024-01-04 09:30:00",
    ])
    mask = build_period_selected_mask(dates, analysis_start="2024-01-03", analysis_end="2024-01-03")
    np.testing.assert_array_equal(mask, np.array([False, False, True, True, False]))


def test_bar_context_period_selected_defaults_true_without_window():
    dates = pd.bdate_range("2024-01-02", periods=3)
    ctx = build_bar_context_vectors(dates)
    np.testing.assert_array_equal(ctx["PeriodSelected"], np.array([True, True, True]))

