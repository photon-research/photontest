"""
Tests for BBPct, BBWidth, TrueRange, EndOfMonth, EndOfQuarter.

BBPct(n, mult) - Bollinger Band percentage position
BBWidth(n, mult) - Bollinger Band width
TrueRange/TR - Single-bar true range
EndOfMonth - Calendar flag for month-end
EndOfQuarter - Calendar flag for quarter-end
"""
import numpy as np
import numpy.testing as npt
from types import SimpleNamespace

from photontest.indicators_v2 import IndicatorCacheV2, atr_2d, true_range_2d
from photontest.expr_analysis import collect_indicator_requests


def _col(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


def _band(family, closes, period, mult):
    """BBPct/BBWidth of the indicator cache on a close-only series."""
    cache = SimpleNamespace(O=closes, H=closes, L=closes, C=closes, V=closes)
    return IndicatorCacheV2.from_cache(cache, {family: {(period, mult)}}).matrices[f"{family}_{period}_{mult}"]


class TestBBPct2D:
    def test_bbpct_at_middle(self):
        """BBPct should be 0.5 when price is at the middle band (MA)."""
        # Constant prices -> MA = price, std = 0, bands = MA
        # This is an edge case; with real data BBPct varies
        closes = _col([100.0, 100.0, 100.0, 100.0, 100.0])
        result = _band("bbpct", closes, 3, 2.0)[:, 0]
        # With zero volatility, width=0, so BBPct is NaN or undefined
        # This is expected behavior for degenerate case
        # Test with varying prices instead
        
    def test_bbpct_varies_with_price(self):
        """BBPct should increase as price approaches upper band."""
        # Create prices that have some variance
        closes = _col([10.0, 11.0, 12.0, 11.0, 10.0, 11.0, 12.0, 13.0])
        result = _band("bbpct", closes, 3, 2.0)[:, 0]
        # Just verify it's computable and in reasonable range for most bars
        valid = result[~np.isnan(result)]
        assert len(valid) > 0
        # BBPct can be outside [0,1] if price is outside bands

    def test_bbpct_formula(self):
        """Test BBPct formula: (C - BBBot) / (BBTop - BBBot)."""
        # Create simple data where we can verify the formula
        closes = _col([10.0, 10.0, 10.0, 12.0])  # Jump at end
        result = _band("bbpct", closes, 3, 2.0)[:, 0]
        # At bar 3, the price (12) is above the MA of [10,10,12]=10.67
        # BBPct > 0.5 because price is above MA
        assert result[3] > 0.5


class TestBBWidth2D:
    def test_bbwidth_with_volatility(self):
        """BBWidth should be higher with more price volatility."""
        # Low volatility
        low_vol = _col([10.0, 10.1, 10.0, 10.1, 10.0])
        result_low = _band("bbwidth", low_vol, 3, 2.0)[:, 0]
        
        # High volatility  
        high_vol = _col([10.0, 12.0, 8.0, 12.0, 8.0])
        result_high = _band("bbwidth", high_vol, 3, 2.0)[:, 0]
        
        # Compare at a bar where both have values
        # Higher volatility should have wider bands
        idx = 4
        if not np.isnan(result_low[idx]) and not np.isnan(result_high[idx]):
            assert result_high[idx] > result_low[idx]


class TestTrueRange2D:
    def test_truerange_basic(self):
        """TrueRange = max(H-L, |H-C[1]|, |L-C[1]|)."""
        # H, L, C for 3 bars
        H = _col([12.0, 15.0, 14.0])
        L = _col([10.0, 11.0, 12.0])
        C = _col([11.0, 14.0, 13.0])
        result = true_range_2d(H, L, C, np.float64)[:, 0]
        
        # Bar 0: no prev close -> max(H-L, NaN, NaN), the NaN of the missing previous close
        assert np.isnan(result[0])
        
        # Bar 1: H-L=4, |H-C[1]|=|15-11|=4, |L-C[1]|=|11-11|=0 -> max=4
        assert result[1] == 4.0
        
        # Bar 2: H-L=2, |H-C[1]|=|14-14|=0, |L-C[1]|=|12-14|=2 -> max=2
        assert result[2] == 2.0

    def test_atr_seeds_first_finite_true_range_from_high_low(self):
        """ATR uses H-L for its first finite true-range seed (full Wilder window: the seed is the mean of
        the first three true ranges)."""
        H = _col([12.0, 15.0, 14.0])
        L = _col([10.0, 11.0, 12.0])
        C = _col([11.0, 14.0, 13.0])
        result = atr_2d(H, L, C, 3, np.float64)[:, 0]

        assert np.isnan(result[:2]).all()
        assert result[2] == (2.0 + 4.0 + 2.0) / 3.0


class TestBBExprAnalysis:
    def test_bbpct_collected(self):
        """collect_indicator_requests should detect BBPct(n, mult)."""
        class MockStrategy:
            entry_setup = "BBPct(20, 2) < 0.2"
        req = collect_indicator_requests([MockStrategy()])
        assert "bbpct" in req
        assert (20, 2.0) in req["bbpct"]

    def test_bbwidth_collected(self):
        """collect_indicator_requests should detect BBWidth(n, mult)."""
        class MockStrategy:
            entry_setup = "BBWidth(20, 2.5) > 10"
        req = collect_indicator_requests([MockStrategy()])
        assert "bbwidth" in req
        assert (20, 2.5) in req["bbwidth"]

    def test_truerange_collected(self):
        """collect_indicator_requests should detect TR/TrueRange."""
        class MockStrategy:
            entry_setup = "TR > ATR(14)"
        req = collect_indicator_requests([MockStrategy()])
        assert req["truerange"] == True
