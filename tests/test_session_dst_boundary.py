"""Sessions across a clock change follow real instants, never wall-clock time of day."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from photontest.bar_context import compute_session_ids, session_start_instants
from photontest.engine.mtf import resolve_mtf
from photontest.engine.source_clock import _first_observed_sessions_complete

NY = "America/New_York"


def _wall_clock_ids(dates, boundary_minutes):
    """Wall-clock rule: a bar before the boundary's time of day belongs to the previous wall date."""
    dt = pd.DatetimeIndex(dates)
    dt = dt.tz_localize(None) if dt.tz is not None else dt
    minute = dt.hour.to_numpy() * 60 + dt.minute.to_numpy()
    shifted = dt - pd.to_timedelta((minute < boundary_minutes).astype(np.int64), unit="D")
    return shifted.strftime("%Y%m%d").astype(np.int32).to_numpy()


def _fall_back_cache():
    utc = pd.date_range("2026-10-30 04:00", "2026-11-02 12:00", freq="5min", tz="UTC")
    dates = utc.tz_convert(NY)
    n = len(dates)
    high = np.full((n, 1), 100.0)
    close = np.full((n, 1), 99.0)
    # 01:15 EST and 01:25 EST: the repeated hour, after the 01:30 EDT boundary.
    high[utc == pd.Timestamp("2026-11-01 06:15", tz="UTC")] = 500.0
    close[utc == pd.Timestamp("2026-11-01 06:25", tz="UTC")] = 450.0
    cache = SimpleNamespace(dates=list(dates), symbols=["X"], O=close.copy(), H=high,
                            L=close.copy(), C=close, V=np.ones((n, 1)))
    return utc, dates, cache


def test_fall_back_repeated_hour_belongs_to_the_session_that_started():
    utc, dates, _ = _fall_back_cache()
    sid = compute_session_ids(dates, "01:30")
    first = (utc >= pd.Timestamp("2026-11-01 05:00", tz="UTC")) & (utc < pd.Timestamp("2026-11-01 05:30", tz="UTC"))
    after = (utc >= pd.Timestamp("2026-11-01 05:30", tz="UTC")) & (utc < pd.Timestamp("2026-11-02 05:30", tz="UTC"))
    assert set(sid[first]) == {20261031}  # 01:00-01:25 EDT
    assert set(sid[after]) == {20261101}  # from 01:30 EDT, the repeated 01:00-01:25 EST included
    assert np.all(np.diff(sid) >= 0)


def test_completed_daily_at_fall_back_boundary_has_no_later_bar():
    utc, _, cache = _fall_back_cache()
    strategy = SimpleNamespace(name="s", entry_setup="Daily(H, 1) > 0 and Daily(C, 1) > 0",
                               exit_rule="", score="", entry_filter="")
    _, _, injected, var_map = resolve_mtf([strategy], {}, cache, base_tf="5m",
                                          session_boundary_time="01:30", market="crypto")
    daily_high = injected[var_map["1d:H:1"]][:, 0]
    daily_close = injected[var_map["1d:C:1"]][:, 0]
    nov1 = (utc >= pd.Timestamp("2026-11-01 05:30", tz="UTC")) & (utc < pd.Timestamp("2026-11-02 06:30", tz="UTC"))
    # The completed Oct 31 session read through Nov 1 ends at 01:25 EDT.
    assert np.all(daily_high[nov1] == 100.0)
    assert np.all(daily_close[nov1] == 99.0)
    # Nov 1 (holding the EST bars) is read once it completes, from Nov 2 01:30 EST.
    nov2 = utc >= pd.Timestamp("2026-11-02 06:30", tz="UTC")
    assert np.all(daily_high[nov2] == 500.0)


def test_spring_forward_boundary_in_the_skipped_hour_starts_at_the_first_real_instant():
    starts = session_start_instants(pd.DatetimeIndex(["2026-03-08"]), 150, NY)
    assert starts[0] == pd.Timestamp("2026-03-08 03:00", tz=NY)
    utc = pd.date_range("2026-03-07 12:00", "2026-03-09 12:00", freq="5min", tz="UTC")
    dates = utc.tz_convert(NY)
    sid = compute_session_ids(dates, "02:30")
    assert sid[dates == pd.Timestamp("2026-03-08 01:55", tz=NY)][0] == 20260307
    assert sid[dates == pd.Timestamp("2026-03-08 03:00", tz=NY)][0] == 20260308
    # The night after: subtracting 24 real hours used to land on Mar 7, two days back.
    assert set(sid[(dates >= pd.Timestamp("2026-03-09 00:00", tz=NY))
                   & (dates < pd.Timestamp("2026-03-09 02:30", tz=NY))]) == {20260308}
    assert np.all(np.diff(sid) >= 0)
    np.testing.assert_array_equal(sid, _wall_clock_ids(dates, 150))


def test_ordinary_days_keep_the_wall_clock_sessions():
    for boundary, minutes in ((None, 0), ("01:30", 90), ("17:00", 1020), ("09:30", 570)):
        summer = pd.date_range("2026-06-01", "2026-06-20", freq="5min", tz=NY)
        utc = pd.date_range("2025-12-01", "2027-01-10", freq="15min", tz="UTC")
        naive = pd.date_range("2026-10-25", "2026-11-05", freq="5min")
        for dates in (summer, utc, naive):
            np.testing.assert_array_equal(compute_session_ids(dates, boundary), _wall_clock_ids(dates, minutes))


def test_first_observed_completion_at_an_ambiguous_boundary():
    windows = pd.DataFrame({
        "session_id": [20261031],
        "start": [pd.Timestamp("2026-10-31 01:30", tz=NY)],
        "end": [pd.Timestamp("2026-11-01 05:30", tz="UTC").tz_convert(NY)],
        "bars": [1],
    })
    assert _first_observed_sessions_complete(windows, "01:30", None).tolist() == [True]


def test_half_hour_spring_forward_starts_at_the_clock_change():
    # Lord Howe jumps 02:00 -> 02:30 on 2026-10-04: a 02:15 boundary starts at 02:30.
    zone = "Australia/Lord_Howe"
    assert session_start_instants(pd.DatetimeIndex(["2026-10-04"]), 135, zone)[0] == \
        pd.Timestamp("2026-10-04 02:30", tz=zone)
    # Kathmandu jumped 00:00 -> 00:15 on 1986-01-01.
    assert session_start_instants(pd.DatetimeIndex(["1986-01-01"]), 0, "Asia/Kathmandu")[0] == \
        pd.Timestamp("1986-01-01 00:15", tz="Asia/Kathmandu")
    dates = pd.date_range("2026-10-03 12:00", "2026-10-04 12:00", freq="5min", tz="UTC").tz_convert(zone)
    sid = compute_session_ids(dates, "02:15")
    assert sid[dates == pd.Timestamp("2026-10-04 01:55", tz=zone)][0] == 20261003
    assert set(sid[(dates >= pd.Timestamp("2026-10-04 02:30", tz=zone))
                   & (dates < pd.Timestamp("2026-10-04 03:00", tz=zone))]) == {20261004}


def test_orders_next_bar_inside_the_repeated_hour():
    from photontest.engine.orders_mode import next_bar_timestamp

    dates = pd.date_range("2026-11-01 04:00", "2026-11-01 05:55", freq="5min", tz="UTC").tz_convert(NY)
    assert dates[-1] == pd.Timestamp("2026-11-01 05:55", tz="UTC")  # 01:55 EDT
    stamp, rule, _ = next_bar_timestamp(dates, timeframe="5m", bars_per_session=288,
                                        session_boundary_time="01:30")
    assert rule == "same_session"
    assert stamp == pd.Timestamp("2026-11-01 06:00", tz="UTC")  # 01:00 EST


def test_supplied_daily_rows_follow_the_declared_timezone_boundary():
    utc = pd.date_range("2026-01-01 00:00", "2026-01-03 12:00", freq="5min", tz="UTC")
    n = len(utc)
    cache = SimpleNamespace(dates=list(utc), symbols=["X"], O=np.ones((n, 1)), H=np.ones((n, 1)),
                            L=np.ones((n, 1)), C=np.ones((n, 1)), V=np.ones((n, 1)))
    days = pd.to_datetime(["2025-12-31", "2026-01-01", "2026-01-02"])
    daily = pd.DataFrame({"O": 1.0, "H": [10.0, 20.0, 30.0], "L": 1.0, "C": 1.0, "V": 1.0},
                         index=pd.MultiIndex.from_product([days, ["X"]], names=["date", "symbol"]))
    strategy = SimpleNamespace(name="s", entry_setup="Daily(H, 1) > 0", exit_rule="", score="", entry_filter="")
    _, _, injected, var_map = resolve_mtf([strategy], {}, cache, base_tf="5m", tf_data={"1d": daily},
                                          session_boundary_time="01:30", timezone=NY, market="crypto")
    high = injected[var_map["1d:H:1"]][:, 0]
    # The New York Jan 1 session runs to 01:30 EST on Jan 2 (06:30 UTC).
    inside_jan1 = (utc >= pd.Timestamp("2026-01-01 06:30", tz="UTC")) & (utc < pd.Timestamp("2026-01-02 06:30", tz="UTC"))
    assert np.all(high[inside_jan1] == 10.0)
    inside_jan2 = (utc >= pd.Timestamp("2026-01-02 06:30", tz="UTC")) & (utc < pd.Timestamp("2026-01-03 06:30", tz="UTC"))
    assert np.all(high[inside_jan2] == 20.0)


def test_source_timezone_declared_in_frame_attrs():
    from photontest.engine.source_clock import resolve_source_timezone

    utc = pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC")
    frame = pd.DataFrame({"C": 1.0}, index=pd.MultiIndex.from_product([utc, ["X"]], names=["date", "symbol"]))
    assert resolve_source_timezone(frame, {}) == ("UTC", "index.timezone")
    frame.attrs["timezone"] = NY
    assert resolve_source_timezone(frame, {}) == (NY, "attrs.timezone")
    assert resolve_source_timezone(frame, {"timezone": "Europe/Prague"}) == ("Europe/Prague", "options.timezone")


def test_supplied_weekly_rows_keep_the_index_weeks_with_a_declared_timezone():
    utc = pd.date_range("2026-01-02 00:00", "2026-01-06 00:00", freq="1h", tz="UTC")
    n = len(utc)
    cache = SimpleNamespace(dates=list(utc), symbols=["X"], O=np.ones((n, 1)), H=np.ones((n, 1)),
                            L=np.ones((n, 1)), C=np.ones((n, 1)), V=np.ones((n, 1)))
    weeks = pd.to_datetime(["2026-01-04", "2026-01-18"])
    weekly = pd.DataFrame({"O": 1.0, "H": [40.0, 60.0], "L": 1.0, "C": 1.0, "V": 1.0},
                          index=pd.MultiIndex.from_product([weeks, ["X"]], names=["date", "symbol"]))
    strategy = SimpleNamespace(name="s", entry_setup="Weekly(H, 1) > 0", exit_rule="", score="", entry_filter="")
    highs = []
    for timezone in (None, NY):
        _, _, injected, var_map = resolve_mtf([strategy], {}, cache, base_tf="1h", tf_data={"1w": weekly},
                                              timezone=timezone, market="crypto")
        highs.append(injected[var_map["1w:H:1"]][:, 0])
    np.testing.assert_array_equal(highs[1], highs[0])
    assert highs[1][utc == pd.Timestamp("2026-01-05 01:00", tz="UTC")][0] == 40.0
