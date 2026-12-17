"""The compiled rolling extrema retain Photon/RealTest missing-bar semantics."""

import numpy as np
import pytest

from photontest.indicators_v2 import _roll_max_2d, _roll_min_2d


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("window", [1, 2, 7, 30])
def test_rolling_extrema_match_direct_window_reference(dtype, available, window):
    rng = np.random.default_rng(5041)
    values = rng.integers(-10, 11, size=(42, 5)).astype(dtype)
    values[0, 2] = np.nan
    values[:9, 3] = np.nan
    values[13, 0] = np.inf
    values[24, 1] = -np.inf
    values[29:32, 4] = np.nan

    for function, reducer in ((_roll_min_2d, np.min), (_roll_max_2d, np.max)):
        actual = function(values, window, dtype, use_available_bars=available)
        expected = np.full(values.shape, np.nan, dtype=dtype)
        if window <= 1:
            expected[:] = values
        else:
            for row in range(len(values)):
                history = values[max(0, row - window + 1) : row + 1]
                for column in range(values.shape[1]):
                    finite = history[:, column][np.isfinite(history[:, column])]
                    if len(finite) and (available or len(finite) == window):
                        expected[row, column] = reducer(finite)
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_rolling_extrema_empty_input():
    empty = np.empty((0, 3), dtype=np.float64)
    np.testing.assert_array_equal(_roll_min_2d(empty, 5, np.float64), empty)
    np.testing.assert_array_equal(_roll_max_2d(empty, 5, np.float64), empty)
