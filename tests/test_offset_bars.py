from datetime import date

import pandas as pd
import pytest

from photontest.offset_bars import (
    aggregate_offset_daily,
    entered_session_date,
    latest_shifted_boundary,
    shifted_session_date,
    validate_bar_offset,
)


def _bars(opens, *, symbol=None, columns=None):
    values = {
        "open": range(len(opens)),
        "high": [value + 100 for value in range(len(opens))],
        "low": [-value for value in range(len(opens))],
        "close": [value + 0.5 for value in range(len(opens))],
        "volume": [1.0] * len(opens),
    }
    frame = pd.DataFrame(values, index=pd.DatetimeIndex(opens))
    if symbol is not None:
        frame.index = pd.MultiIndex.from_arrays(
            [frame.index, [symbol] * len(frame)], names=["date", "symbol"]
        )
    if columns is not None:
        frame.columns = columns
    return frame


def test_validate_rejects_bad_values():
    for bad in (40, -3, -1440, "40", 2.5, True, False):
        with pytest.raises(ValueError):
            validate_bar_offset(bad)

    assert validate_bar_offset(-40) == -40
    assert validate_bar_offset(0) == 0


def test_membership_half_open_boundary():
    opens = pd.date_range("2026-01-01 23:20", periods=576, freq="5min", tz="UTC")
    result = aggregate_offset_daily(_bars(opens), -40)

    assert list(result.index) == [
        pd.Timestamp("2026-01-02 23:20", tz="UTC"),
        pd.Timestamp("2026-01-03 23:20", tz="UTC"),
    ]
    assert result["base_bar_count"].tolist() == [288, 288]
    assert shifted_session_date(pd.Timestamp("2026-01-02 23:15", tz="UTC"), -40) == date(2026, 1, 2)
    # Right-closed: the exact boundary instant belongs to the day that just closed.
    assert shifted_session_date(pd.Timestamp("2026-01-02 23:20", tz="UTC"), -40) == date(2026, 1, 2)
    assert shifted_session_date(pd.Timestamp("2026-01-02 23:21", tz="UTC"), -40) == date(2026, 1, 3)


def test_full_day_288_and_close_stamp():
    opens = pd.date_range("2026-01-01 23:20", periods=288, freq="5min", tz="UTC")
    result = aggregate_offset_daily(_bars(opens), -40)

    assert result.index.tolist() == [pd.Timestamp("2026-01-02 23:20", tz="UTC")]
    assert result.iloc[0]["base_bar_count"] == 288


def test_288_rows_with_an_off_grid_minute_are_not_a_complete_session():
    opens = pd.date_range("2026-01-01 23:20", periods=288, freq="5min", tz="UTC")
    malformed = opens.delete(100).insert(100, opens[100] + pd.Timedelta(minutes=1))

    result = aggregate_offset_daily(_bars(malformed), -40)

    assert result.empty


@pytest.mark.parametrize("malformation", ["missing", "duplicate", "disorder", "wrong_day"])
def test_malformed_5_minute_grids_are_not_complete_sessions(malformation):
    opens = pd.date_range("2026-01-01 23:20", periods=288, freq="5min", tz="UTC")
    if malformation == "missing":
        malformed = opens.delete(100)
    elif malformation == "duplicate":
        malformed = opens.delete(100).insert(100, opens[99])
    elif malformation == "disorder":
        values = list(opens)
        values[99], values[100] = values[100], values[99]
        malformed = pd.DatetimeIndex(values)
    else:
        malformed = opens.delete(100).insert(100, opens[100] + pd.Timedelta(days=1))

    result = aggregate_offset_daily(_bars(malformed), -40)

    assert result.empty


def test_fold_ohlcv_correctness():
    opens = pd.date_range("2026-01-01 23:20", periods=288, freq="5min", tz="UTC")
    result = aggregate_offset_daily(_bars(opens), -40)
    row = result.iloc[0]

    assert row["O"] == 0
    assert row["H"] == 387
    assert row["L"] == -287
    assert row["C"] == pytest.approx(287.5)
    assert row["V"] == pytest.approx(288.0)


def test_gap_day_kept_partials_dropped():
    first = pd.date_range("2026-01-01 23:20", periods=288, freq="5min", tz="UTC")
    interior = pd.date_range("2026-01-02 23:20", periods=100, freq="5min", tz="UTC")
    last = pd.date_range("2026-01-03 23:20", periods=288, freq="5min", tz="UTC")
    result = aggregate_offset_daily(_bars(first.append(interior).append(last)), -40)

    assert result.index.tolist() == [
        pd.Timestamp("2026-01-02 23:20", tz="UTC"),
        pd.Timestamp("2026-01-03 23:20", tz="UTC"),
        pd.Timestamp("2026-01-04 23:20", tz="UTC"),
    ]
    assert result["base_bar_count"].tolist() == [288, 100, 288]

    partial_leading = pd.date_range("2026-01-01 23:20", periods=100, freq="5min", tz="UTC")
    first_later = pd.date_range("2026-01-02 23:20", periods=288, freq="5min", tz="UTC")
    result = aggregate_offset_daily(_bars(partial_leading.append(first_later)), -40)
    assert result.index.tolist() == [pd.Timestamp("2026-01-03 23:20", tz="UTC")]


def test_column_aliases_and_canonical_output():
    opens = pd.date_range("2026-01-01 23:20", periods=288, freq="5min", tz="UTC")
    lowercase = aggregate_offset_daily(_bars(opens), -40)
    uppercase = aggregate_offset_daily(
        _bars(opens, columns=["O", "H", "L", "C", "V"]), -40
    )

    assert list(lowercase.columns) == ["O", "H", "L", "C", "V", "base_bar_count"]
    pd.testing.assert_frame_equal(lowercase, uppercase)

    with pytest.raises(ValueError):
        aggregate_offset_daily(_bars(opens, columns=["open", "high", "low", "close", "V"]), -40)


def test_naive_timestamps_rejected():
    opens = pd.date_range("2026-01-01 23:20", periods=288, freq="5min")
    with pytest.raises(ValueError):
        aggregate_offset_daily(_bars(opens), -40)
    with pytest.raises(ValueError):
        shifted_session_date(pd.Timestamp("2026-01-02 23:20"), -40)


def test_multiindex_and_attrs():
    opens = pd.date_range("2026-01-01 23:20", periods=288, freq="5min", tz="UTC")
    frame = pd.concat([_bars(opens, symbol="BTCUSDT"), _bars(opens, symbol="ETHUSDT")])
    result = aggregate_offset_daily(frame, -40)

    assert isinstance(result.index, pd.MultiIndex)
    assert result.index.names == ["date", "symbol"]
    assert result.index.tolist() == [
        (pd.Timestamp("2026-01-02 23:20", tz="UTC"), "BTCUSDT"),
        (pd.Timestamp("2026-01-02 23:20", tz="UTC"), "ETHUSDT"),
    ]
    assert result.attrs == {"timeframe": "1d", "bar_offset_minutes": -40}

    partial = pd.date_range("2026-01-01 23:20", periods=100, freq="5min", tz="UTC")
    late = pd.date_range("2026-01-02 23:20", periods=288, freq="5min", tz="UTC")
    frame = pd.concat([_bars(partial, symbol="BTCUSDT"), _bars(late, symbol="ETHUSDT")])
    result = aggregate_offset_daily(frame, -40)
    assert result.index.tolist() == [
        (pd.Timestamp("2026-01-03 23:20", tz="UTC"), "ETHUSDT"),
    ]


def test_session_math_edges():
    assert entered_session_date(pd.Timestamp("2026-01-02 23:22", tz="UTC"), -40) == date(2026, 1, 3)
    assert entered_session_date(pd.Timestamp("2026-01-02 23:10", tz="UTC"), -40) == date(2026, 1, 2)
    assert entered_session_date(pd.Timestamp("2026-01-03 00:05", tz="UTC"), 0) == date(2026, 1, 3)
    assert entered_session_date(pd.Timestamp("2025-12-31 23:22", tz="UTC"), -40) == date(2026, 1, 1)
    assert entered_session_date(pd.Timestamp("2024-02-29 23:10", tz="UTC"), -40) == date(2024, 2, 29)
    # Right-closed: the exact boundary instant belongs to the day that just closed.
    assert shifted_session_date(pd.Timestamp("2026-01-02 23:20", tz="UTC"), -40) == date(2026, 1, 2)
    assert shifted_session_date(pd.Timestamp("2026-01-02 23:21", tz="UTC"), -40) == date(2026, 1, 3)
    assert entered_session_date(pd.Timestamp("2026-01-02 23:20", tz="UTC"), -40) == date(2026, 1, 3)


@pytest.mark.parametrize(
    ("asof", "offset_minutes", "expected"),
    [
        ("2026-01-02 23:19:59+00:00", -40, "2026-01-01 23:20:00+00:00"),
        ("2026-01-02 23:20:00+00:00", -40, "2026-01-02 23:20:00+00:00"),
        ("2026-01-02 23:22:00+00:00", -40, "2026-01-02 23:20:00+00:00"),
        ("2026-01-03 00:05:00+00:00", 0, "2026-01-03 00:00:00+00:00"),
    ],
)
def test_latest_shifted_boundary_is_latest_boundary_at_or_before_asof(
    asof, offset_minutes, expected
):
    boundary = latest_shifted_boundary(pd.Timestamp(asof), offset_minutes)

    assert boundary == pd.Timestamp(expected)
    assert str(boundary.tz) == "UTC"
