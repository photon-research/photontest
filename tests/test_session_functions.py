"""Pure SameBar/RelVol sampling over an observed session grid."""

from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.session_functions import (
    relative_volume,
    same_bar,
)


def _grid(*, missing: tuple[tuple[int, int], ...] = ()):
    ids: list[int] = []
    elapsed: list[int] = []
    values: list[float] = []
    volume: list[float] = []
    missing_set = set(missing)
    for day in range(4):
        for minute, value in ((0, 101.0), (60, 102.0), (120, 103.0)):
            if (day, minute) in missing_set:
                continue
            ids.append(20250106 + day)
            elapsed.append(540 + minute)
            values.append(value + 100.0 * day)
            volume.append(10.0 * (day + 1))
    return (
        np.asarray(ids),
        np.asarray(elapsed),
        np.asarray(values)[:, None],
        np.asarray(volume)[:, None],
    )


def test_explicit_native_session_vectors_preserve_elapsed_gaps() -> None:
    ids, elapsed, _values, _volume = _grid(missing=((1, 60),))

    assert ids.tolist() == [20250106] * 3 + [20250107] * 2 + [20250108] * 3 + [20250109] * 3
    assert elapsed.tolist() == [540, 600, 660, 540, 660, 540, 600, 660, 540, 600, 660]


def test_same_bar_full_history_matches_native_controls() -> None:
    ids, elapsed, values, volume = _grid()

    expected = {
        "avg": [np.nan] * 6 + [151.0, 152.0, 153.0, 251.0, 252.0, 253.0],
        "sum": [np.nan] * 6 + [302.0, 304.0, 306.0, 502.0, 504.0, 506.0],
        "min": [np.nan] * 6 + [101.0, 102.0, 103.0, 201.0, 202.0, 203.0],
        "max": [np.nan] * 6 + [201.0, 202.0, 203.0, 301.0, 302.0, 303.0],
        "med": [np.nan] * 6 + [151.0, 152.0, 153.0, 251.0, 252.0, 253.0],
    }
    for aggregation, flat_expected in expected.items():
        actual = same_bar(values, ids, elapsed, 2, aggregation)
        np.testing.assert_allclose(actual[:, 0], flat_expected, equal_nan=True)
        assert np.isnan(actual[:6]).all()  # two complete prior sessions are required

    relative = relative_volume(volume, ids, elapsed, 2)
    assert np.isnan(relative[:6]).all()  # insufficient prior-session history
    np.testing.assert_allclose(
        relative[:, 0], [np.nan] * 6 + [2.0] * 3 + [1.6] * 3, equal_nan=True
    )


def test_missing_same_bar_match_is_nan_but_relvol_carries_cumulative_volume() -> None:
    ids, elapsed, values, volume = _grid(missing=((1, 60),))

    same = same_bar(values, ids, elapsed, 2, "avg")[:, 0]
    relative = relative_volume(volume, ids, elapsed, 2)[:, 0]
    # Day 3 at 10:00 has no exact day-2 sample; RelVol carries day-2's 09:00
    # cumulative volume through the missing interior bar.
    assert np.isnan(same[6])
    assert relative[5:8].tolist() == pytest.approx([2.0, 3.0, 90.0 / 35.0])


def test_short_historical_session_carries_relvol_beyond_its_endpoint() -> None:
    ids, elapsed, values, volume = _grid(missing=((1, 120),))

    same = same_bar(values, ids, elapsed, 2, "avg")[:, 0]
    relative = relative_volume(volume, ids, elapsed, 2)[:, 0]
    assert np.isnan(same[7])
    assert relative[7] == pytest.approx(90.0 / 35.0)


def test_late_open_historical_session_has_zero_cumulative_volume_before_first_bar() -> None:
    ids, elapsed, values, volume = _grid(missing=((1, 0),))

    same = same_bar(values, ids, elapsed, 2, "avg")[:, 0]
    relative = relative_volume(volume, ids, elapsed, 2)[:, 0]
    # At the third session's open, the second session has not printed yet:
    # RelVol uses mean(10, 0), while SameBar has no exact historical match.
    assert np.isnan(same[5])
    assert relative[5] == pytest.approx(6.0)


def test_per_symbol_missing_same_bar_sample_only_invalidates_that_symbol() -> None:
    ids, elapsed, values, volume = _grid()
    values = np.column_stack([values[:, 0], values[:, 0] + 1.0])
    values[4, 0] = np.nan  # day 2 at 10:00, symbol 0 only
    volume = np.column_stack([volume[:, 0], volume[:, 0]])

    same = same_bar(values, ids, elapsed, 2, "avg")
    assert np.isnan(same[7, 0])
    assert same[7, 1] == pytest.approx(153.0)


def test_future_mutation_cannot_change_an_observed_prefix() -> None:
    ids, elapsed, values, volume = _grid()
    before_same = same_bar(values, ids, elapsed, 2, "avg")
    before_relative = relative_volume(volume, ids, elapsed, 2)

    values[9:, 0] = -999.0
    volume[9:, 0] = 999.0
    after_same = same_bar(values, ids, elapsed, 2, "avg")
    after_relative = relative_volume(volume, ids, elapsed, 2)

    np.testing.assert_array_equal(after_same[:9], before_same[:9])
    np.testing.assert_array_equal(after_relative[:9], before_relative[:9])


def test_zero_historical_volume_is_unavailable_not_infinite() -> None:
    ids, elapsed, _values, volume = _grid()
    volume[:6] = 0.0

    relative = relative_volume(volume, ids, elapsed, 2)
    assert np.isnan(relative[6:9, 0]).all()
    assert relative[9:, 0].tolist() == pytest.approx([120.0 / 45.0] * 3)


def test_lookback_and_shape_validation() -> None:
    ids, elapsed, values, volume = _grid()
    with pytest.raises(ValueError, match="lookback"):
        same_bar(values, ids, elapsed, 0, "avg")
    with pytest.raises(ValueError, match="aggregation"):
        same_bar(values, ids, elapsed, 2, "mode")
    with pytest.raises(ValueError, match="same length"):
        relative_volume(volume, ids[:-1], elapsed, 2)
