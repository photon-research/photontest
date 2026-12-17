"""Tests for photontest.timeframe module (TimeframeConfig, detect_intraday, daily_bars)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.timeframe import (
    BARS_PER_SESSION,
    TimeframeConfig,
    daily_bars,
    detect_intraday,
    infer_market_from_index,
    make_timeframe_config,
    validate_time_index_shape,
)


# ── TimeframeConfig construction ─────────────────────────────────────────────

@pytest.mark.parametrize("tf,market,bps,is_intraday", [
    ("1d",  "equity", 1,   False),
    ("1d",  "crypto", 1,   False),
    ("4h",  "equity", 2,   True),
    ("4h",  "crypto", 6,   True),
    ("1h",  "equity", 7,   True),
    ("1h",  "crypto", 24,  True),
    ("15m", "equity", 26,  True),
    ("15m", "crypto", 96,  True),
    ("5m",  "equity", 78,  True),
    ("5m",  "crypto", 288, True),
])
def test_make_timeframe_config_known_combos(tf, market, bps, is_intraday):
    cfg = make_timeframe_config(tf, market=market)
    assert cfg.timeframe == tf
    assert cfg.bars_per_session == bps
    assert cfg.is_intraday is is_intraday
    assert cfg.trading_days_per_year == 252


def test_make_timeframe_config_crypto_trading_days():
    cfg = make_timeframe_config("1h", trading_days_per_year=365, market="crypto")
    assert cfg.trading_days_per_year == 365
    assert cfg.periods_per_year == 365 * 24


def test_make_timeframe_config_periods_per_year():
    cfg = make_timeframe_config("1h", trading_days_per_year=252, market="equity")
    assert cfg.periods_per_year == 252 * 7


def test_make_timeframe_config_unknown_warns_and_falls_back():
    with pytest.warns(UserWarning, match="Unknown timeframe"):
        cfg = make_timeframe_config("2h", market="equity")
    assert cfg.is_intraday is False
    assert cfg.bars_per_session == 1


def test_make_timeframe_config_normalizes_case():
    cfg = make_timeframe_config("1H", market="Equity")
    assert cfg.timeframe == "1h"
    assert cfg.bars_per_session == 7


def test_make_timeframe_config_bars_per_session_override():
    cfg = make_timeframe_config("1h", bars_per_session=13)
    assert cfg.bars_per_session == 13
    assert cfg.is_intraday is True


def test_make_timeframe_config_override_takes_precedence_over_lookup():
    # Normally 1h equity = 7 bars; override to 9 (e.g. extended hours)
    cfg = make_timeframe_config("1h", market="equity", bars_per_session=9)
    assert cfg.bars_per_session == 9


@pytest.mark.parametrize("kwargs", [
    {"trading_days_per_year": 0},
    {"trading_days_per_year": -1},
    {"bars_per_session": 0},
    {"bars_per_session": -5},
])
def test_make_timeframe_config_invalid_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        make_timeframe_config("1h", **kwargs)


def test_timeframe_config_frozen():
    cfg = make_timeframe_config("1d")
    with pytest.raises((AttributeError, TypeError)):
        cfg.timeframe = "1h"  # type: ignore[misc]


# ── detect_intraday ───────────────────────────────────────────────────────────

def test_detect_intraday_empty():
    assert detect_intraday(np.array([])) is False


def test_detect_intraday_single_bar():
    arr = np.array([np.datetime64("2024-01-02T09:30:00")])
    assert detect_intraday(arr) is False


def test_detect_intraday_daily_dates():
    dates = pd.bdate_range("2024-01-02", periods=20).values
    assert detect_intraday(dates) is False


def test_detect_intraday_hourly_equity():
    trading_days = pd.bdate_range("2024-01-02", periods=5)
    hours = pd.timedelta_range("9:30:00", periods=7, freq="1h")
    timestamps = sorted(day + h for day in trading_days for h in hours)
    arr = np.array([pd.Timestamp(t).to_datetime64() for t in timestamps])
    assert detect_intraday(arr) is True


def test_detect_intraday_crypto_continuous():
    # Crypto: 48 continuous hourly bars = 2 calendar days
    arr = pd.date_range("2024-01-01", periods=48, freq="1h").values
    assert detect_intraday(arr) is True


def test_detect_intraday_one_bar_per_day_returns_false():
    # Exactly one bar per day — not intraday
    dates = np.array([
        pd.Timestamp("2024-01-02T09:30:00").to_datetime64(),
        pd.Timestamp("2024-01-03T09:30:00").to_datetime64(),
        pd.Timestamp("2024-01-04T09:30:00").to_datetime64(),
    ])
    assert detect_intraday(dates) is False


def test_detect_intraday_finds_duplicate_day_beyond_first_200():
    # Regression guard: intraday bars may appear after long daily warmup segment.
    daily = pd.bdate_range("2024-01-02", periods=250)
    tail = pd.to_datetime(["2025-01-02 09:30:00", "2025-01-02 15:30:00"])
    arr = np.concatenate([daily.values, tail.values])
    assert detect_intraday(arr) is True


# ── daily_bars ────────────────────────────────────────────────────────────────

def test_daily_bars_hourly_equity():
    assert daily_bars(20, "1h") == 140      # 20 × 7


def test_daily_bars_5m_crypto():
    assert daily_bars(1, "5m", "crypto") == 288


def test_daily_bars_daily():
    assert daily_bars(10, "1d") == 10


def test_daily_bars_unknown_fallback():
    # Unknown timeframe: falls back to 1 bar/day
    assert daily_bars(5, "2h") == 5


def test_daily_bars_negative_period_raises():
    with pytest.raises(ValueError):
        daily_bars(-1, "1h")


def test_daily_bars_15m_equity():
    assert daily_bars(4, "15m") == 104     # 4 × 26


# ── BARS_PER_SESSION completeness ────────────────────────────────────────────

def test_bars_per_session_all_equity_entries_positive():
    for (tf, market), bps in BARS_PER_SESSION.items():
        assert bps >= 1, f"bps must be >= 1 for ({tf}, {market})"


@pytest.mark.parametrize("market", ["um", "cm", "spot", "crypto"])
def test_crypto_market_aliases_have_24_hour_intraday_sessions(market):
    for (timeframe, canonical_market), bars in BARS_PER_SESSION.items():
        if canonical_market == "crypto" and timeframe != "1d":
            assert BARS_PER_SESSION[(timeframe, market)] == bars


def test_infer_market_from_continuous_weekend_index_and_validate_hourly_data():
    index = pd.date_range("2024-01-05", periods=72, freq="1h")
    assert infer_market_from_index(index) == "crypto"

    data = pd.DataFrame({"C": 1.0}, index=index)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_time_index_shape(data, make_timeframe_config("1h", market="crypto"))
    assert not caught


def test_infer_market_from_index_rejects_weekend_bars_with_daily_gap():
    index = pd.DatetimeIndex([
        *pd.date_range("2024-01-05", periods=12, freq="1h"),
        *pd.date_range("2024-01-07 12:00", periods=24, freq="1h"),
    ])
    assert infer_market_from_index(index) is None


def test_infer_market_from_index_rejects_weekend_daily_bars():
    index = pd.date_range("2024-01-05", periods=5, freq="1D")
    assert infer_market_from_index(index) is None


def test_infer_market_from_index_rejects_weekend_sessions_with_overnight_gaps():
    index = pd.DatetimeIndex([
        day + pd.Timedelta(hours=hour)
        for day in pd.date_range("2024-01-05", periods=3, freq="1D")
        for hour in range(9, 16)
    ])
    assert infer_market_from_index(index) is None


def test_infer_market_tolerates_a_rare_outage_in_24_7_data():
    dates = pd.date_range("2024-01-01", periods=24 * 14, freq="1h")
    assert infer_market_from_index(dates.delete([100, 101, 102])) == "crypto"


def test_infer_market_from_multiindex_uses_unique_date_level():
    dates = pd.date_range("2024-01-05", periods=72, freq="1h")
    index = pd.MultiIndex.from_product([dates, ["A", "B"]])
    assert infer_market_from_index(index) == "crypto"


def test_equity_missing_hourly_bar_remains_uninferred_and_warns():
    index = pd.DatetimeIndex([
        day + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(hours=hour)
        for day in pd.bdate_range("2024-01-02", periods=3)
        for hour in range(7)
    ]).delete(4)
    assert infer_market_from_index(index) is None

    data = pd.DataFrame({"C": 1.0}, index=index)
    with pytest.warns(UserWarning, match="missing intraday bars"):
        validate_time_index_shape(data, make_timeframe_config("1h", market="equity"))


def test_daily_timeframes_not_intraday():
    for market in ("equity", "crypto"):
        cfg = make_timeframe_config("1d", market=market)
        assert not cfg.is_intraday


@pytest.mark.parametrize("tf,equity,crypto", [
    ("1m", 390, 1440), ("2m", 195, 720), ("10m", 39, 144),
    ("20m", 20, 72), ("30m", 13, 48), ("8h", 1, 3),
])
def test_mixed_clock_durations_have_stable_market_defaults(tf, equity, crypto):
    for market, count in (("equity", equity), ("crypto", crypto)):
        config = make_timeframe_config(tf, market=market, strict=True)
        assert config.bars_per_session == count
        assert config.is_intraday


def test_explicit_intraday_duration_is_not_daily_when_session_has_one_bar():
    assert make_timeframe_config("1h", bars_per_session=1).is_intraday


def _cme_hours() -> pd.DatetimeIndex:
    # CME equity futures, start-labelled hourly bars: Sunday 17:00 CT opens Monday's session,
    # 16:00-17:00 CT is the daily halt. Each session holds 23 bars.
    stamps = pd.date_range("2025-01-12 23:00", "2025-01-17 21:00", freq="1h", tz="UTC")
    day, hour = stamps.day_of_week, stamps.hour
    return stamps[(hour != 22) & (day != 5) & ~((day == 6) & (hour < 23)) & ~((day == 4) & (hour > 22))]


def test_overnight_calendar_sessions_are_counted_per_engine_session():
    pytest.importorskip("pandas_market_calendars")
    data = pd.DataFrame({"C": 1.0}, index=_cme_hours())
    config = make_timeframe_config("1h", market="equity")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_time_index_shape(data, config, calendar="CME_Equity", bar_label="start")
    assert not [w for w in caught if "bar count" in str(w.message)]
    # Civil-date counting (no calendar) splits every overnight session in two.
    with pytest.warns(UserWarning, match="bar count != expected 7"):
        validate_time_index_shape(data, config)


def test_missing_bar_in_overnight_session_warns_against_calendar_length():
    pytest.importorskip("pandas_market_calendars")
    index = _cme_hours().delete(30)
    data = pd.DataFrame({"C": 1.0}, index=index)
    with pytest.warns(UserWarning, match=r"1 session\(s\).*CME_Equity session length.*2025-01-14=22/23"):
        validate_time_index_shape(
            data, make_timeframe_config("1h", market="equity"), calendar="CME_Equity", bar_label="start"
        )
