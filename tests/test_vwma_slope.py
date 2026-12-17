"""Tests for VWMA, Slope, Correl, and Median indicators."""
import numpy as np
import pytest
from photontest.indicators_v2 import _correl_2d, _slope_2d, _vwma_2d, roll_median_2d


class TestVWMA2D:
    """Tests for _vwma_2d: Volume-Weighted Moving Average."""

    def test_vwma_basic(self):
        """VWMA = Sum(C*V, n) / Sum(V, n)."""
        C = np.array([[10.0, 20.0], [11.0, 21.0], [12.0, 22.0], [13.0, 23.0]])
        V = np.array([[100.0, 200.0], [200.0, 100.0], [100.0, 200.0], [200.0, 100.0]])
        result = _vwma_2d(C, V, 2, np.float64)
        # Manual: row 1, col 0: (10*100 + 11*200) / (100+200) = 3200/300 = 10.6667
        # row 2, col 0: (11*200 + 12*100) / (200+100) = 3400/300 = 11.3333
        assert np.isnan(result[0, 0])
        assert result[1, 0] == pytest.approx(10.6667, rel=1e-3)
        assert result[2, 0] == pytest.approx(11.3333, rel=1e-3)

    def test_vwma_window3(self):
        """VWMA with window=3."""
        C = np.array([[10.0], [11.0], [12.0], [13.0], [14.0]])
        V = np.array([[100.0], [100.0], [100.0], [100.0], [100.0]])
        result = _vwma_2d(C, V, 3, np.float64)
        # Equal volumes: VWMA = SMA
        assert np.isnan(result[0, 0])
        assert np.isnan(result[1, 0])
        assert result[2, 0] == pytest.approx(11.0, rel=1e-6)  # (10+11+12)/3
        assert result[3, 0] == pytest.approx(12.0, rel=1e-6)  # (11+12+13)/3
        assert result[4, 0] == pytest.approx(13.0, rel=1e-6)  # (12+13+14)/3

    def test_vwma_with_nan(self):
        """A missing bar is NaN and skipped: windows use the symbol's own bars."""
        C = np.array([[10.0], [np.nan], [12.0], [13.0]])
        V = np.array([[100.0], [100.0], [100.0], [100.0]])
        result = _vwma_2d(C, V, 2, np.float64)
        assert np.isnan(result[0, 0])
        assert np.isnan(result[1, 0])  # missing bar
        assert result[2, 0] == pytest.approx(11.0, rel=1e-6)  # (10+12)/2
        assert result[3, 0] == pytest.approx(12.5, rel=1e-6)  # (12+13)/2


class TestSlope2D:
    """Tests for _slope_2d: Linear regression slope."""

    def test_slope_basic_uptrend(self):
        """Slope of perfectly linear uptrend."""
        arr = np.array([[10.0], [12.0], [14.0], [16.0], [18.0]])
        result = _slope_2d(arr, 3, np.float64)
        # Perfect uptrend: slope = 2.0 per bar
        assert np.isnan(result[0, 0])
        assert np.isnan(result[1, 0])
        assert result[2, 0] == pytest.approx(2.0, rel=1e-6)
        assert result[3, 0] == pytest.approx(2.0, rel=1e-6)
        assert result[4, 0] == pytest.approx(2.0, rel=1e-6)

    def test_slope_downtrend(self):
        """Slope of perfectly linear downtrend."""
        arr = np.array([[20.0], [18.0], [16.0], [14.0]])
        result = _slope_2d(arr, 3, np.float64)
        # Perfect downtrend: slope = -2.0 per bar
        assert result[2, 0] == pytest.approx(-2.0, rel=1e-6)
        assert result[3, 0] == pytest.approx(-2.0, rel=1e-6)

    def test_slope_flat(self):
        """Slope of flat series."""
        arr = np.array([[10.0], [10.0], [10.0], [10.0]])
        result = _slope_2d(arr, 3, np.float64)
        assert result[2, 0] == pytest.approx(0.0, abs=1e-10)
        assert result[3, 0] == pytest.approx(0.0, abs=1e-10)

    def test_slope_with_nan(self):
        """A missing bar is NaN and skipped: windows use the symbol's own bars."""
        arr = np.array([[10.0], [np.nan], [14.0], [16.0], [18.0]])
        result = _slope_2d(arr, 3, np.float64)
        assert np.isnan(result[1, 0])  # missing bar
        assert np.isnan(result[2, 0])  # two own bars
        assert result[3, 0] == pytest.approx(3.0, rel=1e-6)  # [10, 14, 16]
        assert result[4, 0] == pytest.approx(2.0, rel=1e-6)

    def test_slope_window2(self):
        """Slope with minimal window of 2."""
        arr = np.array([[10.0], [15.0], [20.0]])
        result = _slope_2d(arr, 2, np.float64)
        assert np.isnan(result[0, 0])
        assert result[1, 0] == pytest.approx(5.0, rel=1e-6)  # (15-10)/1
        assert result[2, 0] == pytest.approx(5.0, rel=1e-6)  # (20-15)/1


class TestCorrel2D:
    """Tests for _correl_2d: Pearson correlation coefficient."""

    def test_correl_perfect_positive(self):
        """Perfect positive correlation = 1.0."""
        arr1 = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        arr2 = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
        result = _correl_2d(arr1, arr2, 3, np.float64)
        assert result[2, 0] == pytest.approx(1.0, rel=1e-6)
        assert result[4, 0] == pytest.approx(1.0, rel=1e-6)

    def test_correl_perfect_negative(self):
        """Perfect negative correlation = -1.0."""
        arr1 = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        arr2 = np.array([[50.0], [40.0], [30.0], [20.0], [10.0]])
        result = _correl_2d(arr1, arr2, 3, np.float64)
        assert result[2, 0] == pytest.approx(-1.0, rel=1e-6)
        assert result[4, 0] == pytest.approx(-1.0, rel=1e-6)

    def test_correl_zero(self):
        """No correlation = 0.0."""
        arr1 = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        arr2 = np.array([[1.0], [0.0], [1.0], [0.0], [1.0]])  # Uncorrelated pattern
        result = _correl_2d(arr1, arr2, 3, np.float64)
        # Should be close to 0 (weak or no correlation)
        assert abs(result[2, 0]) < 0.5
        assert abs(result[4, 0]) < 0.5

    def test_correl_with_nan(self):
        """A missing bar is NaN and skipped: windows use the symbol's own bars."""
        arr1 = np.array([[1.0], [np.nan], [3.0], [4.0], [5.0]])
        arr2 = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
        result = _correl_2d(arr1, arr2, 3, np.float64)
        assert np.isnan(result[1, 0])  # missing bar
        assert np.isnan(result[2, 0])  # two own bars
        assert result[3, 0] == pytest.approx(1.0, rel=1e-6)  # [1,3,4] vs [10,30,40]
        assert result[4, 0] == pytest.approx(1.0, rel=1e-6)


class TestMedian2D:
    """Tests for roll_median_2d: Rolling median (the Median family)."""

    def test_median_basic(self):
        """Rolling median of sorted values."""
        arr = np.array([[1.0], [3.0], [2.0], [5.0], [4.0]])
        result = roll_median_2d(arr, 3, np.float64)
        # Window [1,3,2]: median=2, [3,2,5]: median=3, [2,5,4]: median=4
        assert result[2, 0] == pytest.approx(2.0, rel=1e-6)
        assert result[3, 0] == pytest.approx(3.0, rel=1e-6)
        assert result[4, 0] == pytest.approx(4.0, rel=1e-6)

    def test_median_even_window(self):
        """Rolling median with even window size."""
        arr = np.array([[1.0], [2.0], [3.0], [4.0]])
        result = roll_median_2d(arr, 2, np.float64)
        # Window [1,2]: median=1.5, [2,3]: median=2.5, [3,4]: median=3.5
        assert result[1, 0] == pytest.approx(1.5, rel=1e-6)
        assert result[2, 0] == pytest.approx(2.5, rel=1e-6)
        assert result[3, 0] == pytest.approx(3.5, rel=1e-6)

    def test_median_with_nan(self):
        """A missing bar is NaN and skipped: windows use the symbol's own bars."""
        arr = np.array([[1.0], [np.nan], [3.0], [4.0]])
        result = roll_median_2d(arr, 2, np.float64)
        assert np.isnan(result[1, 0])  # missing bar
        assert result[2, 0] == pytest.approx(2.0, rel=1e-6)  # [1, 3]
        assert result[3, 0] == pytest.approx(3.5, rel=1e-6)


