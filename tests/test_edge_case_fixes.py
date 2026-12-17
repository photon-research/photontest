"""Edge case regression tests for production hardening fixes.

Each test targets a specific bug fix to prevent regressions.
"""

import math

import numpy as np
import pytest

from photontest.indicators_v2 import _rsi_wilder_2d


class TestRsiEdgeCases:
    """RSI must handle pure uptrend, pure downtrend, and flat price series."""

    def test_pure_uptrend_rsi_is_100(self):
        close = np.arange(1.0, 30.0).reshape(-1, 1)
        rsi = _rsi_wilder_2d(close, 14, np.float64)
        last = rsi[-1, 0]
        assert np.isfinite(last)
        assert last == pytest.approx(100.0)

    def test_pure_downtrend_rsi_is_0(self):
        close = np.arange(30.0, 1.0, -1.0).reshape(-1, 1)
        rsi = _rsi_wilder_2d(close, 14, np.float64)
        last = rsi[-1, 0]
        assert np.isfinite(last)
        assert last == pytest.approx(0.0)

    def test_flat_prices_rsi_is_50(self):
        close = np.full((30, 1), 100.0, dtype=np.float64)
        rsi = _rsi_wilder_2d(close, 14, np.float64)
        last = rsi[-1, 0]
        assert np.isfinite(last)
        assert last == pytest.approx(50.0)

    def test_rsi_first_bar_is_nan(self):
        close = np.arange(1.0, 30.0).reshape(-1, 1)
        rsi = _rsi_wilder_2d(close, 14, np.float64)
        assert np.isnan(rsi[0, 0])

    def test_rsi_normal_range(self):
        rng = np.random.RandomState(42)
        close = np.cumsum(rng.randn(100, 3), axis=0) + 100
        rsi = _rsi_wilder_2d(close, 14, np.float64)
        valid = rsi[np.isfinite(rsi)]
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 100.0)


class TestScalarDivision:
    """Scalar division by zero gives zero, as native RealTest (w3_expr/div_zero), not a crash."""

    def test_positive_div_zero(self):
        from photontest.expr_eval import divide_values
        assert divide_values(1.0, 0.0) == 0.0

    def test_negative_div_zero(self):
        from photontest.expr_eval import divide_values
        assert divide_values(-1.0, 0.0) == 0.0

    def test_zero_div_zero_is_zero(self):
        from photontest.expr_eval import divide_values
        assert divide_values(0.0, 0.0) == 0.0

    def test_normal_div(self):
        from photontest.expr_eval import divide_values
        assert divide_values(10.0, 4.0) == pytest.approx(2.5)

    def test_mod_zero_is_nan(self):
        from photontest.expr_eval import _safe_scalar_mod
        assert math.isnan(_safe_scalar_mod(5.0, 0.0))


class TestVecRoundDefault:
    """round() with one arg must default to 0 decimal places, not crash."""

    def test_round_one_arg(self):
        from photontest.expr_eval import _VEC_FUNCTIONS
        result = _VEC_FUNCTIONS["round"](np.array([3.7, 2.3]))
        np.testing.assert_array_equal(result, [4.0, 2.0])

    def test_round_two_args(self):
        from photontest.expr_eval import _VEC_FUNCTIONS
        result = _VEC_FUNCTIONS["round"](np.array([3.14159]), 2)
        np.testing.assert_array_almost_equal(result, [3.14])


class TestUnaryPlusFlatExpr:
    """Unary + must not crash in flatten_expr."""

    def test_unary_plus_compiles(self):
        from photontest.expr_parser import parse_expression
        from photontest.engine.compiler import flatten_expr, build_matrix_index
        ast = parse_expression("+C")
        mats = {"C": np.ones((10, 2))}
        idx = build_matrix_index(mats)
        flat = flatten_expr(ast, idx)
        assert flat is not None


class TestCciDivByZero:
    """CCI must return 0 (not inf) when all prices in window are equal."""

    def test_flat_cci_is_zero(self):
        d, n = 30, 2
        flat = np.full((d, n), 100.0, dtype=np.float64)
        from photontest.indicators_v2 import cci_2d
        cci = cci_2d(flat, flat, flat, 14, dtype=np.float64)
        valid = cci[np.isfinite(cci)]
        assert valid.size and np.all(valid == 0.0)
