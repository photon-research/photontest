from __future__ import annotations

import numpy as np

from photontest.indicators_v2 import _mean_abs_dev_2d as v2_mean_abs_dev


def _reference_mean_abs_dev(arr: np.ndarray, means: np.ndarray, window: int,
                            use_available_bars: bool) -> np.ndarray:
    d, n = arr.shape
    out = np.full((d, n), np.nan, dtype=np.float64)
    for j in range(n):
        for i in range(d):
            start = i - window + 1
            if start < 0:
                if not use_available_bars:
                    continue
                start = 0
            mean_ij = means[i, j]
            if not np.isfinite(mean_ij):
                continue
            window_vals = arr[start : i + 1, j]
            valid = window_vals[np.isfinite(window_vals)]
            if valid.size == 0:
                continue
            out[i, j] = np.mean(np.abs(valid - mean_ij))
    return out


def test_v2_mean_abs_dev_matches_reference_full_window():
    arr = np.asarray(
        [
            [2.0, 20.0],
            [4.0, 22.0],
            [6.0, 18.0],
            [8.0, 16.0],
        ],
        dtype=np.float32,
    )
    means = np.asarray(
        [
            [np.nan, np.nan],
            [3.0, 21.0],
            [5.0, 20.0],
            [7.0, 17.0],
        ],
        dtype=np.float32,
    )
    expected = _reference_mean_abs_dev(arr.astype(np.float64), means.astype(np.float64), 2, False)
    actual = v2_mean_abs_dev(arr, means, 2, use_available_bars=False)
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_v2_mean_abs_dev_matches_reference_partial_window():
    arr = np.asarray(
        [
            [3.0],
            [5.0],
            [9.0],
        ],
        dtype=np.float32,
    )
    means = np.asarray(
        [
            [3.0],
            [4.0],
            [17.0 / 3.0],
        ],
        dtype=np.float32,
    )
    expected = _reference_mean_abs_dev(arr.astype(np.float64), means.astype(np.float64), 4, True)
    actual = v2_mean_abs_dev(arr, means, 4, use_available_bars=True)
    np.testing.assert_allclose(actual, expected, equal_nan=True)