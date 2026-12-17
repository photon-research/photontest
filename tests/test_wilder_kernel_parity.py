"""Wilder smoothing seed and missing-bar behavior at the compiled boundary."""

import numpy as np
import pytest

from photontest.indicators_v2 import _wilder_ema_2d


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("available", [False, True])
def test_wilder_seed_and_missing_values(dtype, available: bool) -> None:
    values = np.array(
        [[np.nan, 1], [2, np.nan], [4, 3], [np.nan, 5], [8, np.nan], [10, 7]],
        dtype=dtype,
    )
    expected = np.array(
        [
            [np.nan, 1 if available else np.nan],
            [2 if available else np.nan, 1 if available else np.nan],
            [3 if available else np.nan, 2],
            [3, 3],
            [14 / 3, 3],
            [58 / 9, 13 / 3],
        ],
        dtype=dtype,
    )
    result = _wilder_ema_2d(values, 3, dtype, use_available_bars=available)
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=0, equal_nan=True)


def test_wilder_all_missing_and_period_one() -> None:
    values = np.array([[np.nan, 1], [np.nan, 2], [np.nan, 3]], dtype=np.float64)
    result = _wilder_ema_2d(values, 3, np.float64, use_available_bars=True)
    assert np.isnan(result[:, 0]).all()
    np.testing.assert_array_equal(
        _wilder_ema_2d(values, 1, np.float64), values, strict=True,
    )
