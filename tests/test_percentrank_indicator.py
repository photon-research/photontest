"""
Tests for PercentRank(expr, n) historical percentile indicator.

Validates RealTest-style PercentRank semantics:
- PercentRank(C, n) returns percent rank of current value among last n values
- Highest value = 100, lowest value = 0
- Formula: 100 / (count-1) * (count-rank) where rank=1 for highest
- Returns NaN for rows before the full window is available
- Matches Excel's PERCENTRANK function
"""
import numpy as np
import numpy.testing as npt
import pytest
from photontest.indicators_v2 import _percentrank_2d


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("window", [1, 2, 7, 25])
def test_percentrank_compiled_kernel_matches_window_reference(dtype, window):
    rng = np.random.default_rng(119)
    values = rng.integers(-4, 5, size=(36, 4)).astype(dtype)
    values[:3, 1] = np.nan
    values[17, 2] = np.nan
    values[23, 0] = np.inf
    expected = np.full(values.shape, np.nan, dtype=dtype)
    if window == 1:
        expected[~np.isnan(values)] = 100.0
    else:
        # Windows run over each column's own bars; a missing (NaN) bar is skipped.
        for column in range(values.shape[1]):
            rows = np.flatnonzero(~np.isnan(values[:, column]))
            own = values[rows, column].astype(np.float64)
            for k in range(window - 1, len(own)):
                sample = own[k - window + 1 : k + 1]
                rank = 1 + np.sum(sample > sample[-1])
                expected[rows[k], column] = 100.0 / (window - 1) * (window - rank)
    np.testing.assert_array_equal(_percentrank_2d(values, window, dtype), expected, strict=True)
from photontest.expr_analysis import collect_indicator_requests


def _col(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


class TestPercentRank2D:
    def test_basic_percentrank_3_values(self):
        """For 3 values, PercentRank should be 0, 50, or 100."""
        # Window of 3: [1, 2, 3] -> rank(3)=1 -> 100, rank(2)=2 -> 50, rank(1)=3 -> 0
        closes = _col([1.0, 2.0, 3.0, 4.0, 5.0])
        result = _percentrank_2d(closes, 3, np.float64)[:, 0]
        # Bar 0,1: NaN (not enough data)
        # Bar 2: values [1,2,3], current=3 (highest) -> rank=1 -> 100
        # Bar 3: values [2,3,4], current=4 (highest) -> rank=1 -> 100
        # Bar 4: values [3,4,5], current=5 (highest) -> rank=1 -> 100
        expected = np.array([np.nan, np.nan, 100.0, 100.0, 100.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)

    def test_percentrank_lowest_value(self):
        """Current value is lowest in window should return 0."""
        # [5, 4, 3] -> rank(3)=3 -> 0
        closes = _col([5.0, 4.0, 3.0])
        result = _percentrank_2d(closes, 3, np.float64)[:, 0]
        expected = np.array([np.nan, np.nan, 0.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)

    def test_percentrank_middle_value(self):
        """Current value in middle should return intermediate percentile."""
        # [1, 3, 2] -> values sorted: 3,2,1 -> rank(2)=2 -> 100/2*(3-2)=50
        closes = _col([1.0, 3.0, 2.0])
        result = _percentrank_2d(closes, 3, np.float64)[:, 0]
        expected = np.array([np.nan, np.nan, 50.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)

    def test_percentrank_4_values(self):
        """For 4 values, PercentRank should be 0, 33.33, 66.66, or 100."""
        # [1, 2, 3, 4] -> current=4 (highest) -> 100
        # [2, 3, 4, 3] -> current=3, rank=2 (tie: 4>3) -> 100/3*(4-2)=66.67
        closes = _col([1.0, 2.0, 3.0, 4.0, 3.0])
        result = _percentrank_2d(closes, 4, np.float64)[:, 0]
        # Bar 3: window [1,2,3,4], current=4 -> rank=1 -> 100
        # Bar 4: window [2,3,4,3], current=3, count higher=[4], rank=2 -> 100/3*(4-2)=66.67
        expected = np.array([np.nan, np.nan, np.nan, 100.0, 66.66666667], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-6, equal_nan=True)

    def test_percentrank_window_1(self):
        """PercentRank with window=1 should always return 100."""
        closes = _col([5.0, 10.0, 15.0])
        result = _percentrank_2d(closes, 1, np.float64)[:, 0]
        expected = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)

    def test_percentrank_with_nan_input(self):
        """A missing bar is NaN and is skipped: windows use the symbol's own bars."""
        closes = _col([1.0, np.nan, 3.0, 4.0, 5.0])
        result = _percentrank_2d(closes, 3, np.float64)[:, 0]
        # Bar 3: own bars [1,3,4] -> current=4 -> 100
        # Bar 4: [3,4,5] -> current=5 -> 100
        expected = np.array([np.nan, np.nan, np.nan, 100.0, 100.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)

    def test_percentrank_multiple_columns(self):
        """PercentRank should work on 2D arrays with multiple columns."""
        arr = np.array([[1.0, 10.0], [2.0, 5.0], [3.0, 15.0]], dtype=np.float64)
        result = _percentrank_2d(arr, 3, np.float64)
        # Col 0: [1,2,3] -> current=3 (highest) -> 100
        # Col 1: [10,5,15] -> current=15 (highest) -> 100
        expected = np.array([[np.nan, np.nan], [np.nan, np.nan], [100.0, 100.0]], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)


class TestPercentRankExprAnalysis:
    def test_percentrank_base_collected(self):
        """collect_indicator_requests should detect PercentRank(C, n) patterns."""
        class MockStrategy:
            entry_setup = "PercentRank(C, 20) > 80"
        req = collect_indicator_requests([MockStrategy()])
        assert "percentrank_base" in req
        assert "C" in req["percentrank_base"]
        assert 20 in req["percentrank_base"]["C"]

    def test_percentrank_multiple_bases(self):
        """Should detect PercentRank with different OHLCV bases."""
        class MockStrategy:
            entry_setup = "PercentRank(H, 10) > PercentRank(L, 10)"
        req = collect_indicator_requests([MockStrategy()])
        assert "H" in req["percentrank_base"]
        assert 10 in req["percentrank_base"]["H"]
        assert "L" in req["percentrank_base"]
        assert 10 in req["percentrank_base"]["L"]
