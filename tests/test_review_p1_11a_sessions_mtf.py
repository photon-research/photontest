"""Review P1-11a: causal multi-timeframe lag 0 and supplied-source gaps.

GMT-00, GMT-01, GMT-02, GMT-03, GMT-06, GMT-07. (MET-05 is deferred: it needs
the session-dating convention settled first.)
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.mtf import resolve_mtf
from photontest.shared_cache import SharedDataCache


def _resolve(df, entry, tf_data=None):
    cache = SharedDataCache.from_df(df, dtype="float32", validation_mode="off")
    strategy = AdvancedStrategy(name="w", side="long", entry_setup=entry, exit_rule="bars_held >= 1")
    _, _, injected, var_map = resolve_mtf([strategy], {}, cache, base_tf="1h", tf_data=tf_data)
    return cache, {key.lower(): injected[name] for key, name in var_map.items()}


def _hourly(days, symbols=("A",), hours=range(10, 16), skip=()):
    rows = []
    for i, day in enumerate(days):
        for h in hours:
            for k, symbol in enumerate(symbols):
                if (day, symbol) in skip:
                    continue
                c = 10.0 + i + h / 100.0 + k
                rows.append({"date": day + pd.Timedelta(hours=h), "symbol": symbol,
                             "O": c, "H": c + 1.0, "L": c - 1.0, "C": c, "V": 100.0})
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


# --- GMT-00 -------------------------------------------------------------------

@pytest.mark.parametrize("field", ["EndOfMonth", "EndOfWeek", "BarsLeft", "DateBars"])
def test_lag0_daily_calendar_forecast_is_refused(field):
    df = _hourly(pd.bdate_range("2024-01-24", "2024-02-06"))
    with pytest.raises(ValueError, match=f"(?i){field} requires declared calendar boundaries"):
        _resolve(df, f"Daily({field}, 0) > -1")


# --- GMT-07 / GMT-01 / GMT-03 -------------------------------------------------

def _prefix_mismatches(df, entry, tf_data=None):
    cache, full = _resolve(df, entry, tf_data)
    dates = pd.DatetimeIndex(cache.all_dates)
    bad = {}
    for r in range(len(dates)):
        cut = df[df.index.get_level_values("date") <= dates[r]]
        cut_tf = None
        if tf_data is not None:
            cut_tf = {tf: frame[frame.index.get_level_values("date") <= dates[r].normalize()]
                      for tf, frame in tf_data.items()}
        prefix_cache, prefix = _resolve(cut, entry, cut_tf)
        for key, values in full.items():
            for j, symbol in enumerate(cache.symbols):
                a = values[r, j]
                b = (prefix[key][-1, prefix_cache.symbols.index(symbol)]
                     if symbol in prefix_cache.symbols else np.nan)
                if not np.array_equal(a, b, equal_nan=True):
                    bad.setdefault(key, []).append(f"{dates[r]} {symbol}")
    return bad


@pytest.mark.parametrize("entry", [
    "Daily(C, 0) > -1 and Daily(MA(C, 3), 0) > -1",
    "Weekly(C, 1) > -1 and Weekly(H, 0) > -1",
    "Daily(BarNum, 0) > -1 and Daily(BarNum) > -1",
])
def test_wrappers_are_prefix_invariant(entry):
    df = _hourly(pd.bdate_range("2024-01-25", "2024-02-06"), symbols=("A", "NEW"), hours=(10, 13),
                 skip={(d, "NEW") for d in pd.bdate_range("2024-01-25", "2024-01-30")})
    assert _prefix_mismatches(df, entry) == {}


def test_lag0_extra_column_is_not_the_completed_day_value():
    days = pd.bdate_range("2024-01-02", "2024-01-05")
    df = _hourly(days, hours=(10, 13))
    daily = df.groupby([df.index.get_level_values("date").normalize(), "symbol"]).agg(
        O=("O", "first"), H=("H", "max"), L=("L", "min"), C=("C", "last"), V=("V", "sum"))
    daily.index.names = ["date", "symbol"]
    daily["UnadjC"] = 300.0 + np.arange(len(daily))
    cache, out = _resolve(df, "Daily(UnadjC, 0) > -1 and Daily(UnadjC, 1) > -1", {"1d": daily})
    lag0, lag1 = out["1d:unadjc:0"][:, 0], out["1d:unadjc:1"][:, 0]
    assert np.isnan(lag0).all()  # the forming day's extra value is unknown
    daily["InfoShares"] = 1000.0
    _, out = _resolve(df, "Daily(C * InfoShares, 0) > -1", {"1d": daily})
    (values,) = out.values()
    assert np.isfinite(values[:, 0]).all()  # static metadata stays known
    np.testing.assert_array_equal(lag1[2:], np.repeat(300.0 + np.arange(3), 2).astype(np.float32))


def test_lag0_barnum_counts_own_bars():
    days = pd.bdate_range("2024-01-02", "2024-01-05")
    df = _hourly(days, symbols=("AAA", "NEW"), hours=(10, 11),
                 skip={(days[0], "NEW"), (days[1], "NEW")})
    cache, out = _resolve(df, "Daily(BarNum, 0) > 0 and Daily(BarNum) > 0")
    new = cache.symbols.index("NEW")
    lag0, lag1 = out["1d:barnum:0"][:, new], out["1d:barnum:1"][:, new]
    np.testing.assert_array_equal(lag0, [np.nan] * 4 + [1, 1, 2, 2])
    np.testing.assert_array_equal(lag1, [np.nan] * 6 + [1, 1])


# --- GMT-02 -------------------------------------------------------------------

def test_missing_daily_row_uses_previous_row():
    days = pd.bdate_range("2024-01-02", "2024-01-08")
    df = _hourly(days, hours=(10, 13))
    daily = df.groupby([df.index.get_level_values("date").normalize(), "symbol"]).agg(
        O=("O", "first"), H=("H", "max"), L=("L", "min"), C=("C", "last"), V=("V", "sum"))
    daily.index.names = ["date", "symbol"]
    daily = daily.drop(index=(pd.Timestamp("2024-01-04"), "A"))
    cache, out = _resolve(df, "Daily(C) > -1 and Daily(C, 2) > -1", {"1d": daily})
    dates = pd.DatetimeIndex(cache.all_dates)
    on_missing_day = dates.normalize() == pd.Timestamp("2024-01-04")
    c = daily["C"].to_numpy()
    # On Jan 4 the last completed daily row is Jan 3, the one before it Jan 2.
    np.testing.assert_array_equal(out["1d:c:1"][on_missing_day, 0], np.float32([c[1], c[1]]))
    np.testing.assert_array_equal(out["1d:c:2"][on_missing_day, 0], np.float32([c[0], c[0]]))
    after = dates.normalize() == pd.Timestamp("2024-01-05")
    np.testing.assert_array_equal(out["1d:c:1"][after, 0], np.float32([c[1], c[1]]))  # Jan 4 has no row
    # Days after the source's last row stay NaN, so a stale source shows.
    _, out = _resolve(df, "Daily(C) > -1", {"1d": daily[daily.index.get_level_values("date") <= "2024-01-03"]})
    assert np.isnan(out["1d:c:1"][dates.normalize() >= pd.Timestamp("2024-01-05"), 0]).all()


# --- GMT-06 -------------------------------------------------------------------

def test_lag0_fast_and_indicator_paths_agree_when_a_symbol_has_no_daily_row():
    # The supplied daily source lacks A's Jan 4 row while B has it: both lag-0
    # paths write A's running bar into the forming row (the indicator path used
    # to skip it and read NaN).
    days = pd.bdate_range("2024-01-02", "2024-01-05")
    df = _hourly(days, symbols=("A", "B"), hours=(10, 13))
    daily = df.groupby([df.index.get_level_values("date").normalize(), "symbol"]).agg(
        O=("O", "first"), H=("H", "max"), L=("L", "min"), C=("C", "last"), V=("V", "sum"))
    daily.index.names = ["date", "symbol"]
    daily = daily.drop(index=(pd.Timestamp("2024-01-04"), "A"))
    cache, out = _resolve(df, "Daily(C, 0) > -1 and Daily(MA(C, 2), 0) > -1", {"1d": daily})
    a = cache.symbols.index("A")
    on_jan4 = pd.DatetimeIndex(cache.all_dates).normalize() == pd.Timestamp("2024-01-04")
    running = cache.C[on_jan4, a]
    np.testing.assert_array_equal(out["1d:c:0"][on_jan4, a], running)
    jan3 = daily.loc[(pd.Timestamp("2024-01-03"), "A"), "C"]
    np.testing.assert_allclose(out["1d:ma(c, 2):0"][on_jan4, a], (running + np.float32(jan3)) / 2, rtol=1e-6)
