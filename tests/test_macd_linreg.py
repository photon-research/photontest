"""Tests for MACD and LinReg indicators."""
import numpy as np
import pytest
from types import SimpleNamespace

from photontest.indicators_v2 import IndicatorCacheV2, _ema_2d, _linreg_2d


def _family(name, spec, C):
    """One MACD-family matrix of the indicator cache (float64)."""
    cache = SimpleNamespace(O=C, H=C, L=C, C=C, V=C)
    family = name.split("_")[0]
    return IndicatorCacheV2.from_cache(cache, {family: {spec}}, dtype=np.float64).matrices[name]


def _macd_2d(C, fast, slow, dtype):
    return _family(f"macd_{fast}_{slow}", (fast, slow), C)


def _macds_2d(C, fast, slow, signal, dtype):
    return _family(f"macds_{fast}_{slow}_{signal}", (fast, slow, signal), C)


def _macdh_2d(C, fast, slow, signal, dtype):
    return _family(f"macdh_{fast}_{slow}_{signal}", (fast, slow, signal), C)


class TestMACD2D:
    """Tests for _macd_2d: MACD indicator."""

    def test_macd_basic(self):
        """MACD = EMA(fast) - EMA(slow)."""
        # Create rising price series
        C = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [16.0], [17.0], [18.0], [19.0],
                      [20.0], [21.0], [22.0], [23.0], [24.0]])
        macd = _macd_2d(C, 3, 6, np.float64)
        # Verify MACD = EMA(3) - EMA(6)
        ema3 = _ema_2d(C, 3, np.float64)
        ema6 = _ema_2d(C, 6, np.float64)
        expected = ema3 - ema6
        np.testing.assert_array_almost_equal(macd, expected, decimal=10)

    def test_macd_uptrend_positive(self):
        """In uptrend, faster EMA > slower EMA, so MACD should be positive."""
        C = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [16.0], [17.0], [18.0], [19.0],
                      [20.0], [21.0], [22.0], [23.0], [24.0]])
        macd = _macd_2d(C, 3, 6, np.float64)
        # After sufficient warmup, MACD should be positive in uptrend
        assert macd[-1, 0] > 0

    def test_macd_downtrend_negative(self):
        """In downtrend, faster EMA < slower EMA, so MACD should be negative."""
        C = np.array([[24.0], [23.0], [22.0], [21.0], [20.0], [19.0], [18.0], [17.0], [16.0], [15.0],
                      [14.0], [13.0], [12.0], [11.0], [10.0]])
        macd = _macd_2d(C, 3, 6, np.float64)
        # After sufficient warmup, MACD should be negative in downtrend
        assert macd[-1, 0] < 0


class TestMACDS2D:
    """Tests for _macds_2d: MACD Signal Line."""

    def test_macds_is_ema_of_macd(self):
        """MACDS = EMA(MACD, signal_len)."""
        C = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [16.0], [17.0], [18.0], [19.0],
                      [20.0], [21.0], [22.0], [23.0], [24.0]])
        macds = _macds_2d(C, 3, 6, 2, np.float64)
        # Verify MACDS = EMA(MACD, 2)
        macd = _macd_2d(C, 3, 6, np.float64)
        expected = _ema_2d(macd, 2, np.float64)
        np.testing.assert_array_almost_equal(macds, expected, decimal=10)


class TestMACDH2D:
    """Tests for _macdh_2d: MACD Histogram."""

    def test_macdh_is_macd_minus_signal(self):
        """MACDH = MACD - MACDS."""
        C = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [16.0], [17.0], [18.0], [19.0],
                      [20.0], [21.0], [22.0], [23.0], [24.0]])
        macdh = _macdh_2d(C, 3, 6, 2, np.float64)
        # Verify MACDH = MACD - MACDS
        macd = _macd_2d(C, 3, 6, np.float64)
        macds = _macds_2d(C, 3, 6, 2, np.float64)
        expected = macd - macds
        np.testing.assert_array_almost_equal(macdh, expected, decimal=10)


class TestLinReg2D:
    """Tests for _linreg_2d: Linear regression endpoint."""

    def test_linreg_perfect_line(self):
        """LinReg of perfect linear series equals last value."""
        arr = np.array([[10.0], [12.0], [14.0], [16.0], [18.0]])
        result = _linreg_2d(arr, 3, np.float64)
        # Perfect line: LinReg endpoint should equal actual value
        assert result[2, 0] == pytest.approx(14.0, rel=1e-6)
        assert result[3, 0] == pytest.approx(16.0, rel=1e-6)
        assert result[4, 0] == pytest.approx(18.0, rel=1e-6)

    def test_linreg_noisy_data(self):
        """LinReg smooths noisy data."""
        arr = np.array([[10.0], [13.0], [11.0], [14.0], [12.0]])
        result = _linreg_2d(arr, 3, np.float64)
        # Should be defined after warmup
        assert not np.isnan(result[2, 0])
        assert not np.isnan(result[3, 0])
        assert not np.isnan(result[4, 0])

    def test_linreg_with_nan(self):
        """A missing bar is NaN and skipped: windows use the symbol's own bars."""
        arr = np.array([[10.0], [np.nan], [14.0], [16.0], [18.0]])
        result = _linreg_2d(arr, 3, np.float64)
        assert np.isnan(result[1, 0])  # missing bar
        assert np.isnan(result[2, 0])  # two own bars
        assert result[3, 0] == pytest.approx(49.0 / 3.0, rel=1e-6)  # fit of [10, 14, 16]
        assert result[4, 0] == pytest.approx(18.0, rel=1e-6)


