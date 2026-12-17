"""
Tests for the StdDev(x, n) standard deviation kernels (population).

(Cross(a, b) is the expression evaluator's; its unused 2D kernel left with shared_indicators.)
"""
import numpy as np
import numpy.testing as npt
from photontest.indicators_v2 import _stddev_2d, _roll_std_2d
from photontest.expr_analysis import collect_indicator_requests


def _col(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


class TestStdDev2D:
    def test_basic_stddev(self):
        """StdDev should compute rolling population standard deviation."""
        # [1, 2, 3] -> mean=2, stddev = sqrt(((1-2)^2 + (2-2)^2 + (3-2)^2)/3) = sqrt(2/3)
        closes = _col([1.0, 2.0, 3.0, 4.0, 5.0])
        result = _stddev_2d(closes, 3, np.float64)[:, 0]
        # Bar 2: window [1,2,3] -> stddev = sqrt(2/3) ≈ 0.8165
        expected_bar2 = np.sqrt(2/3)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        npt.assert_allclose(result[2], expected_bar2, atol=1e-4)

    def test_stddev_constant_values(self):
        """StdDev of constant values should be 0."""
        closes = _col([5.0, 5.0, 5.0, 5.0])
        result = _stddev_2d(closes, 3, np.float64)[:, 0]
        npt.assert_allclose(result[2], 0.0, atol=1e-9)
        npt.assert_allclose(result[3], 0.0, atol=1e-9)


class TestStdDevExprAnalysis:
    def test_stddev_base_collected(self):
        """collect_indicator_requests should detect StdDev(C, n) patterns."""
        class MockStrategy:
            entry_setup = "C > StdDev(C, 20) * 2"
        req = collect_indicator_requests([MockStrategy()])
        assert "stddev_base" in req
        assert "C" in req["stddev_base"]
        assert 20 in req["stddev_base"]["C"]

