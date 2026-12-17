import numpy as np
import pandas as pd
import pytest

from photontest.offset_bars import aggregate_offset_daily, fold_bars


def _bars(opens, *, symbol=None, columns=None):
    # Same fixture builder as tests/test_offset_bars.py.
    values = {
        "open": range(len(opens)),
        "high": [value + 100 for value in range(len(opens))],
        "low": [-value for value in range(len(opens))],
        "close": [value + 0.5 for value in range(len(opens))],
        "volume": [1.0] * len(opens),
    }
    frame = pd.DataFrame(values, index=pd.DatetimeIndex(opens))
    if symbol is not None:
        frame.index = pd.MultiIndex.from_arrays([frame.index, [symbol] * len(frame)], names=["date", "symbol"])
    if columns is not None:
        frame.columns = columns
    return frame


def _range(start, periods, freq="5min"):
    return pd.date_range(start, periods=periods, freq=freq, tz="UTC")


def _fixtures():
    day = _range("2026-01-01 23:20", 288)
    yield "two_days", _bars(_range("2026-01-01 23:20", 576))
    yield "one_day", _bars(day)
    yield "missing", _bars(day.delete(100))
    yield "wrong_day", _bars(day.delete(100).insert(100, day[100] + pd.Timedelta(days=1)))
    yield "gap_day", _bars(day.append(_range("2026-01-02 23:20", 100)).append(_range("2026-01-03 23:20", 288)))
    yield "partial_leading", _bars(_range("2026-01-01 23:20", 100).append(_range("2026-01-02 23:20", 288)))
    yield "uppercase", _bars(day, columns=["O", "H", "L", "C", "V"])
    yield "multi", pd.concat([_bars(day, symbol="BTCUSDT"), _bars(day, symbol="ETHUSDT")])
    yield "multi_partial", pd.concat([_bars(_range("2026-01-01 23:20", 100), symbol="BTCUSDT"),
                                      _bars(_range("2026-01-02 23:20", 288), symbol="ETHUSDT")])


@pytest.mark.parametrize("name,frame", list(_fixtures()))
def test_daily_fold_reproduces_aggregate_offset_daily(name, frame):
    expected = aggregate_offset_daily(frame, -40)
    result = fold_bars(frame, -40, "1d")
    if expected.empty:
        assert result.empty
        return
    pd.testing.assert_frame_equal(result, expected)
    assert result.attrs == {"timeframe": "1d", "bar_label": "end", "bar_offset_minutes": -40}


@pytest.mark.parametrize("offset,close", [(-10, "23:50"), (-20, "23:40"), (-40, "23:20")])
def test_daily_offsets_close_on_their_minute(offset, close):
    frame = _bars(_range("2026-01-01 00:00", 288 * 4), symbol="X")
    result = fold_bars(frame, offset, "1d")
    stamps = result.index.get_level_values("date")
    assert {stamp.strftime("%H:%M") for stamp in stamps} == {close}
    assert (result["base_bar_count"] == 288).all()
    # the first bucket (opens from 00:00 to the shifted close) is incomplete and dropped
    assert stamps[0] == pd.Timestamp(f"2026-01-02 {close}", tz="UTC")


def test_hourly_ohlcv_by_hand():
    frame = _bars(_range("2026-01-01 00:00", 36), symbol="X")  # opens 00:00 .. 02:55
    result = fold_bars(frame, -20, "1h")
    # -20 minutes off the round hour: bars close at :40; 00:40 (8 bars) and 02:40.. edge buckets are incomplete
    assert result.index.get_level_values("date").tolist() == [
        pd.Timestamp("2026-01-01 01:40", tz="UTC"), pd.Timestamp("2026-01-01 02:40", tz="UTC")]
    first = result.iloc[0]
    # opens 00:40 .. 01:35 are rows 8 .. 19
    assert (first["O"], first["H"], first["L"], first["C"], first["V"]) == (8, 119, -19, 19.5, 12.0)
    assert result["base_bar_count"].tolist() == [12, 12]
    assert result.attrs == {"timeframe": "1h", "bar_label": "end", "bar_offset_minutes": -20}


def test_end_label_matches_start_label_shifted_by_one_fine_bar():
    opens = _range("2026-01-01 00:00", 288 * 3)
    start = fold_bars(_bars(opens, symbol="X"), -20, "1h", label="start")
    end = fold_bars(_bars(opens + pd.Timedelta(minutes=5), symbol="X"), -20, "1h", label="end")
    pd.testing.assert_frame_equal(start, end)


def test_ten_minute_fine_bars_and_split_refusal():
    frame = _bars(_range("2026-01-01 00:00", 144 * 3, freq="10min"), symbol="X")
    result = fold_bars(frame, -20, "1d")
    assert (result["base_bar_count"] == 144).all()
    with pytest.raises(ValueError, match="splits"):
        fold_bars(frame, -15, "1d")
    with pytest.raises(ValueError, match="splits"):
        fold_bars(frame, -45, "1h")


def test_refusals():
    opens = _range("2026-01-01 00:00", 288 * 2)
    frame = _bars(opens, symbol="X")
    with pytest.raises(ValueError, match="unique"):
        fold_bars(pd.concat([frame, frame.iloc[:1]]), -20, "1d")
    off_grid = _bars(opens.delete(100).insert(100, opens[100] + pd.Timedelta(minutes=1)), symbol="X")
    with pytest.raises(ValueError, match="grid"):
        fold_bars(off_grid, -20, "1d")
    with pytest.raises(ValueError):
        fold_bars(frame, -20, "4h")
    with pytest.raises(ValueError):
        fold_bars(frame, -20, "1d", label="middle")
    with pytest.raises(ValueError):
        fold_bars(_bars(pd.date_range("2026-01-01", periods=10, freq="5min")), -20, "1d")


def test_funding_rides_with_the_fine_bar_that_holds_it():
    opens = _range("2026-01-01 00:00", 12 * 4)  # 00:00 .. 03:55
    frame = _bars(opens, symbol="X")
    frame["funding_rate"] = 0.0
    # a settlement at 01:40:00.001 is on the fine bar that opens at 01:40; that bar's prices fold into the bar
    # closing 02:40 at offset -20, and so does its funding (the same bucket as the prices, not the raw stamp)
    frame.loc[(pd.Timestamp("2026-01-01 01:40", tz="UTC"), "X"), "funding_rate"] = 0.01
    frame.loc[(pd.Timestamp("2026-01-01 01:45", tz="UTC"), "X"), "funding_rate"] = 0.02
    frame.loc[(pd.Timestamp("2026-01-01 02:40", tz="UTC"), "X"), "funding_rate"] = 0.04
    result = fold_bars(frame, -20, "1h")
    funding = result["funding_rate"].droplevel("symbol")
    assert funding[pd.Timestamp("2026-01-01 01:40", tz="UTC")] == 0.0
    assert funding[pd.Timestamp("2026-01-01 02:40", tz="UTC")] == pytest.approx(0.03)
    assert funding[pd.Timestamp("2026-01-01 03:40", tz="UTC")] == pytest.approx(0.04)
    assert list(result.columns) == ["O", "H", "L", "C", "V", "base_bar_count", "funding_rate"]
    # label "end": the bar stamped 01:45 (01:40-01:45] holds the 01:40:00.001 settlement; it closes in 02:40 too
    ends = frame.copy()
    ends.index = ends.index.set_levels(ends.index.levels[0] + pd.Timedelta(minutes=5), level=0)
    pd.testing.assert_frame_equal(fold_bars(ends, -20, "1h", label="end"), result)


def test_data_provenance_is_carried_over():
    frame = _bars(_range("2026-01-01 00:00", 288 * 2), symbol="X")
    frame.attrs = {"data_provenance": {"provider": "binance_vision", "market": "um"}, "timeframe": "5m"}
    result = fold_bars(frame, -20, "1d")
    assert result.attrs["data_provenance"] == {"provider": "binance_vision", "market": "um"}
    assert result.attrs["timeframe"] == "1d"


def test_chunk_size_does_not_change_the_fold():
    opens = _range("2026-01-01 00:00", 288 * 3)
    frame = pd.concat([_bars(opens[k * 7:], symbol=f"S{k}") for k in range(5)])
    frame["funding_rate"] = np.where(frame.index.get_level_values("date").minute == 0, 0.001, 0.0)
    shuffled = frame.sample(frac=1.0, random_state=1)
    default = fold_bars(shuffled, -20, "1h")
    pd.testing.assert_frame_equal(fold_bars(shuffled, -20, "1h", chunk_symbols=1), default)
    pd.testing.assert_frame_equal(fold_bars(shuffled, -20, "1h", chunk_symbols=2), default)


def test_declared_fine_minutes_padding_and_null_symbols():
    opens = _range("2026-01-01 00:00", 288 * 2)
    # every other bar missing: inferred as 10-minute bars, refused when the caller says 5
    sparse = _bars(opens[::2], symbol="X")
    assert (fold_bars(sparse, -20, "1h")["base_bar_count"] == 6).all()
    with pytest.raises(ValueError, match="not the declared 5 minutes"):
        fold_bars(sparse, -20, "1h", fine_minutes=5)
    assert fold_bars(_bars(opens, symbol="X"), -20, "1h", fine_minutes=5).equals(
        fold_bars(_bars(opens, symbol="X"), -20, "1h"))
    # an all-NaN O/H/L/C row is padding, not a bar: the hour that holds it shows 11 bars, not a complete 12
    padded = _bars(opens, symbol="X")
    padded.iloc[12, :4] = np.nan
    result = fold_bars(padded, 0, "1h").droplevel("symbol")
    assert result.loc[pd.Timestamp("2026-01-01 02:00", tz="UTC"), "base_bar_count"] == 11
    nulls = pd.concat([_bars(opens, symbol="A"), _bars(opens, symbol=None).set_axis(
        pd.MultiIndex.from_arrays([opens, [None] * len(opens)], names=["date", "symbol"]))])
    with pytest.raises(ValueError, match="null symbol"):
        fold_bars(nulls, -20, "1h")


def test_symbols_fold_independently_and_sort_by_time_then_symbol():
    opens = _range("2026-01-01 00:00", 288 * 3)
    frame = pd.concat([_bars(opens[50:], symbol="B"), _bars(opens, symbol="A")])
    result = fold_bars(frame.sample(frac=1.0, random_state=0), -20, "1h")
    keys = list(result.index)
    assert keys == sorted(keys, key=lambda key: (key[0], key[1]))
    counts = result["base_bar_count"]
    assert (counts == 12).all()
    assert result.xs("B", level="symbol").index[0] > result.xs("A", level="symbol").index[0]
    assert np.isfinite(result[["O", "H", "L", "C", "V"]].to_numpy(dtype=float)).all()


def test_an_hourly_offset_is_m00_to_m55_everywhere():
    # -60 used to alias m00 and -65 to alias m05: an hour's phase repeats every 60 minutes, so an offset
    # past m55 names a bar that already has a name. Only the RTS parser refused it, so a direct caller and
    # an offset set did not. The range belongs to the one validator every entry point calls.
    frame = _bars(_range("2026-01-01 00:00", 288 * 2), symbol="X")
    for offset in (-60, -65, -1435):
        with pytest.raises(ValueError, match="m00 to m55"):
            fold_bars(frame, offset, "1h")
    # the daily range is unchanged, and an hourly m55 still folds
    assert not fold_bars(frame, -1435, "1d").empty
    assert not fold_bars(frame, -55, "1h").empty


def test_validate_bar_offset_keeps_its_daily_default():
    from photontest.offset_bars import validate_bar_offset

    for offset in (0, -5, -40, -1435):
        assert validate_bar_offset(offset) == offset
        assert validate_bar_offset(offset, bar="1d") == offset
    with pytest.raises(ValueError, match="m00 to m55"):
        validate_bar_offset(-60, bar="1h")
    with pytest.raises(ValueError, match="negative multiple of 5"):
        validate_bar_offset(-1440, bar="1d")


def test_the_day_inside_an_hourly_offset_book_is_the_shifted_day():
    # An offset daily bar inside an offset hourly book needs no mechanism of its own: the folded hours are
    # stamped at their real close, and the engine's day is the close stamp's date, so the day for date D runs
    # 23:20 (D-1) to 23:20 (D) at m40. Grouping the hours that way gives the m40 daily fold exactly.
    from photontest.bar_context import engine_session_ids

    frame = _bars(_range("2026-01-01 00:00", 288 * 4), symbol="X")
    hours = fold_bars(frame, -40, "1h")
    daily = fold_bars(frame, -40, "1d").droplevel("symbol")
    stamps = hours.index.get_level_values("date")
    sessions = engine_session_ids(stamps)
    whole = [session for session in sorted(set(sessions.tolist()))
             if (sessions == session).sum() == 24]
    assert whole, "no whole shifted day in the fixture"
    for session in whole:
        rows = hours[sessions == session]
        close = rows.index.get_level_values("date").max()
        assert close.strftime("%H:%M") == "23:20"
        assert close.strftime("%Y%m%d") == str(session)
        day = daily.loc[close]
        assert (rows["O"].iloc[0], rows["H"].max(), rows["L"].min(), rows["C"].iloc[-1], rows["V"].sum()) == (
            day["O"], day["H"], day["L"], day["C"], day["V"])
    # The fixture's fine bars start at 00:00, so m40's first hourly bucket (23:20 the day before to 00:20) is
    # incomplete and dropped: the first day holds 23 hours and has no daily bar of its own.
    first = sorted(set(sessions.tolist()))[0]
    assert (sessions == first).sum() == 23
    assert pd.Timestamp(f"{first} 23:20", tz="UTC") not in daily.index
