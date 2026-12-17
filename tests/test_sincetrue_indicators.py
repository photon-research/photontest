"""
Tests for the SinceHigh and SinceLow indicators (SinceTrue is the expression evaluator's).

SinceHigh(n) - bars since highest high in window
SinceLow(n) - bars since lowest low in window
"""
import numpy as np
import numpy.testing as npt
from photontest.indicators_v2 import _bars_since_high_2d, _bars_since_low_2d
from photontest.expr_analysis import collect_indicator_requests


def _col(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


class TestBarsSinceHigh2D:
    def test_since_high_at_current(self):
        """SinceHigh returns 0 when current bar is the high."""
        highs = _col([10.0, 11.0, 12.0, 11.0, 10.0])
        result = _bars_since_high_2d(highs, 5, np.float64)[:, 0]
        # Bar 2 is highest -> 0 at bar 2
        # Bar 3: high was at bar 2 -> 1
        # Bar 4: high was at bar 2 -> 2
        assert result[2] == 0.0
        assert result[3] == 1.0
        assert result[4] == 2.0

    def test_since_high_at_start(self):
        """SinceHigh when high is at start of window."""
        highs = _col([15.0, 10.0, 11.0, 12.0])
        result = _bars_since_high_2d(highs, 4, np.float64)[:, 0]
        # Bar 0 is highest
        # Bar 3: high was at bar 0 -> 3
        assert result[3] == 3.0


class TestBarsSinceLow2D:
    def test_since_low_at_current(self):
        """SinceLow returns 0 when current bar is the low."""
        lows = _col([10.0, 9.0, 8.0, 9.0, 10.0])
        result = _bars_since_low_2d(lows, 5, np.float64)[:, 0]
        # Bar 2 is lowest -> 0 at bar 2
        # Bar 3: low was at bar 2 -> 1
        # Bar 4: low was at bar 2 -> 2
        assert result[2] == 0.0
        assert result[3] == 1.0
        assert result[4] == 2.0


class TestSinceHighLowExprAnalysis:
    def test_sincehigh_collected(self):
        """collect_indicator_requests should detect SinceHigh(n)."""
        class MockStrategy:
            entry_setup = "SinceHigh(20) < 3"
        req = collect_indicator_requests([MockStrategy()])
        assert "since_high" in req
        assert 20 in req["since_high"]

    def test_sincelow_collected(self):
        """collect_indicator_requests should detect SinceLow(n)."""
        class MockStrategy:
            entry_setup = "SinceLow(50) < 5"
        req = collect_indicator_requests([MockStrategy()])
        assert "since_low" in req
        assert 50 in req["since_low"]

