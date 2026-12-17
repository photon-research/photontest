"""
Tests for CountTrue(cond, n) and DayOfWeek indicators.

CountTrue(C < C[1], n) - count of down days in lookback window (the down_days family)
CountTrue(C > C[1], n) - count of up days in lookback window
DayOfWeek - day of week (1=Monday, 7=Sunday)
"""
import numpy as np
import numpy.testing as npt
from types import SimpleNamespace

from photontest.indicators_v2 import IndicatorCacheV2
from photontest.expr_analysis import collect_indicator_requests


def _col(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


def _days(family, closes, window):
    """The library's down_days/up_days family on full windows (CountTrue(C < C[1], n) / (C > C[1]))."""
    cache = SimpleNamespace(O=closes, H=closes, L=closes, C=closes, V=closes)
    return IndicatorCacheV2.from_cache(cache, {family: {window}}, use_available_bars=False,
                                       dtype=np.float64).matrices[f"{family}_{window}"]


class TestDownDays2D:
    def test_down_days_basic(self):
        """down_days should count C < C[1] in window."""
        # Closes: 10, 9, 8, 11, 10
        # Down: -, T, T, F, T (comparing to prev)
        closes = _col([10.0, 9.0, 8.0, 11.0, 10.0])
        result = _days("down_days", closes, 3)[:, 0]
        # Bar 2: down on bar 1,2 (but bar 0 has no prev) -> down=[T,T] in [0,1,2] = 2
        # Bar 3: window [1,2,3] -> down on 1,2 but not 3 -> 2
        # Bar 4: window [2,3,4] -> down on 2,4 but not 3 -> 2
        # Actually: bars 1,2 are down, bar 3 up, bar 4 down
        # Window at bar 2: includes bars 0,1,2. Bar 1 down, bar 2 down = 2
        # Window at bar 3: includes bars 1,2,3. Bar 1 down, bar 2 down, bar 3 up = 2
        # Window at bar 4: includes bars 2,3,4. Bar 2 down, bar 3 up, bar 4 down = 2
        expected = np.array([np.nan, np.nan, 2.0, 2.0, 2.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)

    def test_down_days_all_down(self):
        """down_days with consecutive down days."""
        closes = _col([10.0, 9.0, 8.0, 7.0])
        result = _days("down_days", closes, 3)[:, 0]
        # All bars after first are down
        expected = np.array([np.nan, np.nan, 2.0, 3.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)


class TestUpDays2D:
    def test_up_days_basic(self):
        """up_days should count C > C[1] in window."""
        closes = _col([10.0, 11.0, 12.0, 10.0])
        result = _days("up_days", closes, 3)[:, 0]
        # Bars 1,2 are up, bar 3 is down
        expected = np.array([np.nan, np.nan, 2.0, 2.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9, equal_nan=True)


class TestCountTrueExprAnalysis:
    def test_down_days_collected(self):
        """collect_indicator_requests should detect CountTrue(C < C[1], n)."""
        class MockStrategy:
            entry_setup = "CountTrue(C < C[1], 5) >= 3"
        req = collect_indicator_requests([MockStrategy()])
        assert "down_days" in req
        assert 5 in req["down_days"]

    def test_up_days_collected(self):
        """collect_indicator_requests should detect CountTrue(C > C[1], n)."""
        class MockStrategy:
            entry_setup = "CountTrue(C > C[1], 10) >= 7"
        req = collect_indicator_requests([MockStrategy()])
        assert "up_days" in req
        assert 10 in req["up_days"]

