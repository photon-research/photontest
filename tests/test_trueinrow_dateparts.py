"""
Tests for TrueInRow(cond, n) and date component functions.

TrueInRow(C < C[1], n) - count of consecutive down days
TrueInRow(C > C[1], n) - count of consecutive up days
DateMonth, DateYear, Day - date component functions
"""
import numpy as np
import numpy.testing as npt
from photontest.indicators_v2 import _trueinrow_2d, _down_days_in_row_2d, _up_days_in_row_2d
from photontest.expr_analysis import collect_indicator_requests


def _col(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


class TestTrueInRow2D:
    def test_trueinrow_basic(self):
        """TrueInRow should count consecutive true values from current bar."""
        # Pattern: F, T, T, T, F, T
        cond = _col([0.0, 1.0, 1.0, 1.0, 0.0, 1.0])
        result = _trueinrow_2d(cond, 10, np.float64)[:, 0]
        # Bar 0: false -> 0
        # Bar 1: true (1 in a row) -> 1
        # Bar 2: true, prev true (2 in a row) -> 2
        # Bar 3: true, prev 2 true (3 in a row) -> 3
        # Bar 4: false -> 0
        # Bar 5: true (1 in a row) -> 1
        expected = np.array([0.0, 1.0, 2.0, 3.0, 0.0, 1.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)

    def test_trueinrow_all_true(self):
        """TrueInRow with all true should count up."""
        cond = _col([1.0, 1.0, 1.0, 1.0])
        result = _trueinrow_2d(cond, 10, np.float64)[:, 0]
        expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)

    def test_trueinrow_all_false(self):
        """TrueInRow with all false should be 0."""
        cond = _col([0.0, 0.0, 0.0, 0.0])
        result = _trueinrow_2d(cond, 10, np.float64)[:, 0]
        expected = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)

    def test_trueinrow_limited_window(self):
        """TrueInRow should respect window limit."""
        cond = _col([1.0, 1.0, 1.0, 1.0, 1.0])
        result = _trueinrow_2d(cond, 3, np.float64)[:, 0]
        # Window=3 limits count to max 3
        expected = np.array([1.0, 2.0, 3.0, 3.0, 3.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)


class TestDownDaysInRow2D:
    def test_down_days_in_row_basic(self):
        """down_days_in_row should count consecutive C < C[1]."""
        # Closes: 10, 9, 8, 7, 10, 9
        # Down:   -, T, T, T, F, T
        closes = _col([10.0, 9.0, 8.0, 7.0, 10.0, 9.0])
        result = _down_days_in_row_2d(closes, 10, np.float64)[:, 0]
        # Bar 0: no prev, down=nan treated as false -> 0
        # Bar 1: down (1) -> 1
        # Bar 2: down (2) -> 2
        # Bar 3: down (3) -> 3
        # Bar 4: up -> 0
        # Bar 5: down (1) -> 1
        expected = np.array([0.0, 1.0, 2.0, 3.0, 0.0, 1.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)

    def test_three_down_days(self):
        """Common pattern: TrueInRow(C < C[1], 3) == 3 for 3 down days in a row."""
        closes = _col([10.0, 9.0, 8.0, 7.0, 6.0])
        result = _down_days_in_row_2d(closes, 5, np.float64)[:, 0]
        # Should be 0, 1, 2, 3, 4
        expected = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)


class TestUpDaysInRow2D:
    def test_up_days_in_row_basic(self):
        """up_days_in_row should count consecutive C > C[1]."""
        closes = _col([10.0, 11.0, 12.0, 13.0, 10.0])
        result = _up_days_in_row_2d(closes, 10, np.float64)[:, 0]
        expected = np.array([0.0, 1.0, 2.0, 3.0, 0.0], dtype=np.float64)
        npt.assert_allclose(result, expected, atol=1e-9)


class TestTrueInRowExprAnalysis:
    def test_down_days_in_row_collected(self):
        """collect_indicator_requests should detect TrueInRow(C < C[1], n)."""
        class MockStrategy:
            entry_setup = "TrueInRow(C < C[1], 3) == 3"
        req = collect_indicator_requests([MockStrategy()])
        assert "down_days_in_row" in req
        assert 3 in req["down_days_in_row"]

    def test_up_days_in_row_collected(self):
        """collect_indicator_requests should detect TrueInRow(C > C[1], n)."""
        class MockStrategy:
            entry_setup = "TrueInRow(C > C[1], 5) >= 3"
        req = collect_indicator_requests([MockStrategy()])
        assert "up_days_in_row" in req
        assert 5 in req["up_days_in_row"]

