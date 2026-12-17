"""
Regression tests for RealTest-style indicator semantics.

These tests validate that our shared indicator helpers expose current-bar
inclusive values with partial-window behavior that matches RealTest's MA,
HIGHEST, and LOWEST functions. They catch subtle off-by-one regressions that
directly affect exit timing for equity-book backtest alignment work.
"""
import numpy as np
import numpy.testing as npt

from photontest.indicators_v2 import _sma_2d, _roll_max_2d, _roll_min_2d


def _col(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


def test_sma_partial_window_is_current_bar_inclusive():
    """First few bars should use available samples instead of outputting NaN."""
    closes = _col([1.0, 2.0, 3.0, 4.0, 5.0])
    result = _sma_2d(closes, 3, np.float64)[:, 0]
    expected = np.array([1.0, 1.5, 2.0, 3.0, 4.0], dtype=np.float64)
    npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)


def test_sma_partial_window_uses_actual_bar_count():
    """Windows larger than history should divide by actual count of populated bars."""
    closes = _col([10.0, 12.0, 14.0, 16.0])
    result = _sma_2d(closes, 5, np.float64)[:, 0]
    expected = np.array([10.0, 11.0, 12.0, 13.0], dtype=np.float64)
    npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)


def test_highest_uses_partial_window_and_current_bar():
    highs = _col([1.0, 3.0, 2.0, 5.0, 4.0])
    result = _roll_max_2d(highs, 3, np.float64)[:, 0]
    expected = np.array([1.0, 3.0, 3.0, 5.0, 5.0], dtype=np.float64)
    npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)


def test_lowest_uses_partial_window_and_current_bar():
    lows = _col([5.0, 4.0, 6.0, 3.0, 2.0])
    result = _roll_min_2d(lows, 4, np.float64)[:, 0]
    expected = np.array([5.0, 4.0, 4.0, 3.0, 2.0], dtype=np.float64)
    npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)
