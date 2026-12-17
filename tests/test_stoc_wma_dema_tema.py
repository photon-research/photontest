"""Tests for STOC, WMA, DEMA, TEMA indicators."""
import numpy as np
import pytest
from photontest.indicators_v2 import _ema_2d, _sma_2d, _wma_2d, dema_2d, stoch_2d, tema_2d


class TestSTOC2D:
    """Tests for stoch_2d: Stochastic Oscillator."""

    def test_stoc_basic(self):
        """STOC at extremes."""
        # Price at top of range -> 100
        H = np.array([[12.0], [13.0], [14.0], [15.0], [16.0]])
        L = np.array([[10.0], [11.0], [12.0], [13.0], [14.0]])
        C = np.array([[12.0], [13.0], [14.0], [15.0], [16.0]])  # Close at high
        result = stoch_2d(H, L, C, 3, 1)
        # Window [2,3,4]: HH=16, LL=12, C=16 -> (16-12)/(16-12) = 100
        assert result[4, 0] == pytest.approx(100.0, rel=1e-6)

    def test_stoc_at_low(self):
        """STOC when close at lowest point of the range."""
        # Flat range: H=20, L=10 for all bars, close at 10 (the low)
        H = np.array([[20.0], [20.0], [20.0], [20.0], [20.0]])
        L = np.array([[10.0], [10.0], [10.0], [10.0], [10.0]])
        C = np.array([[10.0], [10.0], [10.0], [10.0], [10.0]])  # Close at lowest low
        result = stoch_2d(H, L, C, 3, 1)
        # HH=20, LL=10, C=10 -> (10-10)/(20-10) = 0
        assert result[4, 0] == pytest.approx(0.0, rel=1e-6)

    def test_stoc_middle(self):
        """STOC when close at middle of range."""
        H = np.array([[20.0], [20.0], [20.0], [20.0], [20.0]])
        L = np.array([[10.0], [10.0], [10.0], [10.0], [10.0]])
        C = np.array([[15.0], [15.0], [15.0], [15.0], [15.0]])  # Close at middle
        result = stoch_2d(H, L, C, 3, 1)
        # (15-10)/(20-10) = 50%
        assert result[4, 0] == pytest.approx(50.0, rel=1e-6)

    def test_stoc_with_smoothing(self):
        """STOC with avg > 1 (smoothed)."""
        H = np.array([[12.0], [13.0], [14.0], [15.0], [16.0], [17.0]])
        L = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0]])
        C = np.array([[11.0], [12.0], [13.0], [14.0], [15.0], [16.0]])
        result = stoch_2d(H, L, C, 3, 2)
        # Should be smoothed - verify it's defined
        assert not np.isnan(result[5, 0])


class TestWMA2D:
    """Tests for _wma_2d: Weighted Moving Average."""

    def test_wma_basic(self):
        """WMA with linearly increasing weights."""
        # [10, 20, 30] with weights [1, 2, 3]
        # WMA = (1*10 + 2*20 + 3*30) / (1+2+3) = (10+40+90)/6 = 140/6 = 23.33
        arr = np.array([[10.0], [20.0], [30.0]])
        result = _wma_2d(arr, 3, np.float64)
        assert result[2, 0] == pytest.approx(23.333, rel=1e-2)

    def test_wma_equal_values(self):
        """WMA of constant series equals that constant."""
        arr = np.array([[10.0], [10.0], [10.0], [10.0], [10.0]])
        result = _wma_2d(arr, 3, np.float64)
        assert result[4, 0] == pytest.approx(10.0, rel=1e-6)

    def test_wma_more_weight_recent(self):
        """WMA should weight recent values more."""
        # Rising values - WMA should be higher than SMA
        arr = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
        wma = _wma_2d(arr, 3, np.float64)
        sma = _sma_2d(arr, 3, np.float64)
        # WMA[4] should be higher than SMA[4] for uptrend
        assert wma[4, 0] > sma[4, 0]


class TestDEMA2D:
    """Tests for dema_2d: Double Exponential Moving Average."""

    def test_dema_formula(self):
        """DEMA = 2*EMA - EMA(EMA)."""
        arr = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [16.0], [17.0], [18.0], [19.0]])
        dema = dema_2d(arr, 3, np.float64)
        # Verify manually: DEMA = 2*EMA1 - EMA2
        ema1 = _ema_2d(arr, 3, np.float64)
        ema2 = _ema_2d(ema1, 3, np.float64)
        expected = 2.0 * ema1 - ema2
        np.testing.assert_array_almost_equal(dema, expected, decimal=10)

    def test_dema_less_lag_than_ema(self):
        """DEMA should have less lag than EMA in uptrend."""
        arr = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [16.0], [17.0], [18.0], [19.0]])
        dema = dema_2d(arr, 3, np.float64)
        ema = _ema_2d(arr, 3, np.float64)
        # DEMA should be closer to current price than EMA
        assert dema[-1, 0] > ema[-1, 0]


class TestTEMA2D:
    """Tests for tema_2d: Triple Exponential Moving Average."""

    def test_tema_formula(self):
        """TEMA = 3*EMA - 3*EMA(EMA) + EMA(EMA(EMA))."""
        arr = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [16.0], [17.0], [18.0], [19.0]])
        tema = tema_2d(arr, 3, np.float64)
        # Verify manually
        ema1 = _ema_2d(arr, 3, np.float64)
        ema2 = _ema_2d(ema1, 3, np.float64)
        ema3 = _ema_2d(ema2, 3, np.float64)
        expected = 3.0 * ema1 - 3.0 * ema2 + ema3
        np.testing.assert_array_almost_equal(tema, expected, decimal=10)

    def test_tema_less_lag_than_dema(self):
        """TEMA should have less lag than DEMA in uptrend."""
        arr = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [15.0], [16.0], [17.0], [18.0], [19.0]])
        tema = tema_2d(arr, 3, np.float64)
        dema = dema_2d(arr, 3, np.float64)
        # TEMA should be closer to current price than DEMA
        assert tema[-1, 0] > dema[-1, 0]


