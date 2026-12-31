"""Tests for PDI, MDI (Directional Index) and OBV (On Balance Volume) indicators."""
import numpy as np
import pytest
from photontest.indicators_v2 import adx_2d, obv_2d


class TestADXComponentsComputed:
    """Verify that ADX computation produces di_plus and di_minus."""

    def test_adx_produces_three_components(self):
        """ADX function returns (adx, di_plus, di_minus)."""
        # Create simple price data
        H = np.array([[12.0], [13.0], [14.0], [15.0], [16.0], [15.0], [14.0], [15.0]])
        L = np.array([[10.0], [11.0], [12.0], [13.0], [14.0], [13.0], [12.0], [13.0]])
        C = np.array([[11.0], [12.0], [13.0], [14.0], [15.0], [14.0], [13.0], [14.0]])
        adx, di_plus, di_minus = adx_2d(H, L, C, 3, dtype=np.float64)
        # All three should be 2D arrays with same shape
        assert adx.shape == (8, 1)
        assert di_plus.shape == (8, 1)
        assert di_minus.shape == (8, 1)
        # After warmup, values should be defined
        assert not np.isnan(adx[-1, 0])
        assert not np.isnan(di_plus[-1, 0])
        assert not np.isnan(di_minus[-1, 0])


class TestOBV2D:
    """Tests for obv_2d: On Balance Volume indicator."""

    def test_obv_all_up(self):
        """OBV with all up bars (after first bar)."""
        C = np.array([[10.0], [11.0], [12.0], [13.0], [14.0]])
        V = np.array([[100.0], [100.0], [100.0], [100.0], [100.0]])
        result = obv_2d(C, V, 3, np.float64)
        # Window [0,1,2]: directions=[flat,up,up] -> [0,100,100] = 200; vol=300; OBV=66.67%
        # Window [2,3,4]: directions=[up,up,up] -> [100,100,100] = 300; vol=300; OBV=100%
        assert result[2, 0] == pytest.approx(66.667, rel=1e-2)
        assert result[4, 0] == pytest.approx(100.0, rel=1e-6)

    def test_obv_all_down(self):
        """OBV with all down bars (after first bar)."""
        C = np.array([[14.0], [13.0], [12.0], [11.0], [10.0]])
        V = np.array([[100.0], [100.0], [100.0], [100.0], [100.0]])
        result = obv_2d(C, V, 3, np.float64)
        # Window [0,1,2]: directions=[flat,down,down] -> [0,-100,-100] = -200; vol=300; OBV=-66.67%
        # Window [2,3,4]: directions=[down,down,down] -> [-100,-100,-100] = -300; vol=300; OBV=-100%
        assert result[2, 0] == pytest.approx(-66.667, rel=1e-2)
        assert result[4, 0] == pytest.approx(-100.0, rel=1e-6)

    def test_obv_mixed(self):
        """OBV with mixed up/down bars."""
        C = np.array([[10.0], [11.0], [10.0], [11.0]])  # flat, up, down, up
        V = np.array([[100.0], [100.0], [100.0], [100.0]])
        result = obv_2d(C, V, 3, np.float64)
        # Bars 1,2,3: directions=[up,down,up] -> [100,-100,100] = 100; total vol = 300
        # OBV = 100 * (100/300) = 33.33%
        assert result[3, 0] == pytest.approx(33.333, rel=1e-2)

    def test_obv_with_nan(self):
        """A missing bar is no bar: the window runs over the bars that are there."""
        C = np.array([[10.0], [np.nan], [12.0], [13.0], [14.0]])
        V = np.array([[100.0], [100.0], [100.0], [100.0], [100.0]])
        result = obv_2d(C, V, 3, np.float64)
        # Without the missing bar: closes 10, 12, 13, 14, directions flat, up, up, up
        assert np.isnan(result[1, 0])  # no bar, no value
        assert np.isnan(result[2, 0])  # the second bar: the window of three is not full
        assert result[3, 0] == pytest.approx(200 / 3)
        assert result[4, 0] == pytest.approx(100.0)


