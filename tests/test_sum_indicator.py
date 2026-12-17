"""
Tests for Sum(x, n) rolling sum indicator.

Validates RealTest-style Sum semantics:
- Sum(C, n) returns the rolling sum of the last n values
- Returns NaN for rows before the full window is available
- Handles NaN values in input correctly
"""
import numpy as np
import numpy.testing as npt
from photontest.indicators_v2 import _roll_sum_2d
from photontest.expr_analysis import collect_indicator_requests


def _col(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


class TestRollSum2D:
    def test_basic_sum(self):
        """Sum(C, 3) should return rolling sum of last 3 values."""
        closes = _col([1.0, 2.0, 3.0, 4.0, 5.0])
        result = _roll_sum_2d(closes, 3, np.float64)[:, 0]
        # First 2 bars don't have full window, should be NaN
        # Bar 2: 1+2+3 = 6, Bar 3: 2+3+4 = 9, Bar 4: 3+4+5 = 12
        expected = np.array([np.nan, np.nan, 6.0, 9.0, 12.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)

    def test_sum_window_1(self):
        """Sum(C, 1) should equal C."""
        closes = _col([5.0, 10.0, 15.0])
        result = _roll_sum_2d(closes, 1, np.float64)[:, 0]
        expected = np.array([5.0, 10.0, 15.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)

    def test_sum_window_larger_than_data(self):
        """Sum with window larger than data should return NaN throughout."""
        closes = _col([1.0, 2.0, 3.0])
        result = _roll_sum_2d(closes, 10, np.float64)[:, 0]
        expected = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
        assert np.all(np.isnan(result))

    def test_sum_with_nan_input(self):
        """Sum should return NaN if any value in window is NaN."""
        closes = _col([1.0, np.nan, 3.0, 4.0, 5.0])
        result = _roll_sum_2d(closes, 3, np.float64)[:, 0]
        # Bar 2: includes NaN -> NaN, Bar 3: includes NaN -> NaN
        # Bar 4: 3+4+5 = 12
        expected = np.array([np.nan, np.nan, np.nan, np.nan, 12.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)

    def test_sum_multiple_columns(self):
        """Sum should work on 2D arrays with multiple columns."""
        arr = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float64)
        result = _roll_sum_2d(arr, 2, np.float64)
        expected = np.array([[np.nan, np.nan], [3.0, 30.0], [5.0, 50.0]], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)


class TestSumExprAnalysis:
    def test_sum_base_collected(self):
        """collect_indicator_requests should detect Sum(C, n) patterns."""
        class MockStrategy:
            entry_setup = "Sum(C, 10) > 100"
        req = collect_indicator_requests([MockStrategy()])
        assert "sum_base" in req
        assert "C" in req["sum_base"]
        assert 10 in req["sum_base"]["C"]

    def test_sum_multiple_bases(self):
        """Should detect Sum with different OHLCV bases."""
        class MockStrategy:
            entry_setup = "Sum(H, 5) > Sum(L, 5)"
        req = collect_indicator_requests([MockStrategy()])
        assert "H" in req["sum_base"]
        assert 5 in req["sum_base"]["H"]
        assert "L" in req["sum_base"]
        assert 5 in req["sum_base"]["L"]

