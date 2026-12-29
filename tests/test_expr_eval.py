"""Comprehensive tests for the AST-based expression evaluator (expr_eval).

Covers:
- Row (vectorised) evaluation via eval_row / RowContext
- Scalar evaluation via eval_scalar / BarContext
- Error handling
- Integration tests (parse + eval end-to-end)
"""
from __future__ import annotations

import math
from unittest.mock import MagicMock

import numpy as np
import pytest

from photontest.expr_ast import (
    BinOp,
    Compare,
    CrossAgg,
    FuncCall,
    Number,
    Offset,
    String,
    UnaryOp,
    Variable,
)
from photontest.expr_eval import (
    BarContext,
    ExpressionError,
    RowContext,
    eval_row,
    eval_scalar,
)
from photontest.expr_parser import parse_expression


@pytest.mark.parametrize("expression, expected", [
    ("7 MOD 3", 1), ("-7 MOD 3", -1), ("7 MOD -3", 1),
    ("7.5 MOD 2", 1.5), ("-7.5 MOD 2", -1.5), ("-7 MOD -3", -1),
    ("2 + 7 mod 3 * 4", 6), ("20 / 2 MoD 3 * 4", 4),
])
def test_native_mod_across_evaluators(expression, expected):
    # Native receipt: tt_rules/mod; unlike %, MOD follows the dividend's sign.
    ast = parse_expression(expression)
    assert eval_scalar(ast, BarContext({})) == expected
    np.testing.assert_array_equal(eval_row(ast, RowContext({"C": np.ones(1)})), [expected])
    assert _eval_compiled_scalar(expression, {"C": 1.0}) == expected


def test_mod_preserves_percent_and_identifier_names():
    assert eval_scalar(parse_expression("-7 % 3"), BarContext({})) == 2
    assert parse_expression("model + mod_value") == BinOp(
        "+", Variable("model"), Variable("mod_value")
    )


def _eval_compiled_scalar(expression: str, values: dict[str, float]) -> float:
    from photontest.engine.compiler import flatten_expr
    from photontest.engine.exits import eval_flatexpr_scalar

    matrix_names = sorted(values)
    matrix_ids = {name: index for index, name in enumerate(matrix_names)}
    matrix_stack = np.asarray(
        [[[values[name]]] for name in matrix_names], dtype=np.float64
    )
    flat = flatten_expr(parse_expression(expression), matrix_ids)
    return float(
        eval_flatexpr_scalar(
            flat.node_ops,
            flat.node_values,
            flat.node_children,
            flat.node_matrix_ids,
            0,
            0,
            0,
            0.0,
            matrix_stack,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            0.0,
            0.0,
            0.0,
        )
    )


class MetadataLessContext:
    data_arrays = None
    bar = None

    def get(self, name, default=None):
        return default

    def eval_extern(self, symbol, inner_expr):
        raise ExpressionError("Extern unavailable")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def basic_row_ctx():
    """Row context with typical OHLCV + indicator data (4 elements)."""
    data = {
        "C": np.array([100, 105, 98, 110], dtype=np.float32),
        "O": np.array([99, 104, 100, 108], dtype=np.float32),
        "H": np.array([102, 107, 101, 112], dtype=np.float32),
        "L": np.array([97, 103, 96, 107], dtype=np.float32),
        "V": np.array([1000, 1200, 800, 1500], dtype=np.float32),
        "ma_20": np.array([102, 103, 101, 104], dtype=np.float32),
        "rsi_14": np.array([45, 55, 25, 65], dtype=np.float32),
        "roc_20": np.array([5, -3, 2, 8], dtype=np.float32),
        "volume_ratio": np.array([1.2, 0.8, 1.6, 1.1], dtype=np.float32),
    }
    return RowContext(data=data)


@pytest.fixture
def row_ctx_with_offset():
    """Row context configured for offset access (C[1], etc.)."""
    # all_data holds full time-series as 2-D arrays: (bars, symbols)
    # 5 bars, 4 symbols
    all_C = np.array(
        [
            [90, 91, 92, 93],
            [95, 96, 97, 98],
            [100, 105, 98, 110],
            [102, 108, 99, 115],
            [105, 110, 101, 120],
        ],
        dtype=np.float32,
    )
    all_data = {"C": all_C}
    # Current bar is index 2
    data = {"C": all_C[2]}
    return RowContext(data=data, bar=2, all_data=all_data)


@pytest.fixture
def basic_bar_ctx():
    """Scalar bar context with typical exit-rule variables."""
    data = {
        "C": 105.0,
        "bars_held": 7.0,
        "fill_price": 100.0,
        "pnl": 5.0,
    }
    return BarContext(data=data)


# ===========================================================================
# Row (vectorised) evaluation tests
# ===========================================================================


class TestRowSimpleVariable:
    """1. Simple variable access."""

    def test_variable_returns_array(self, basic_row_ctx):
        node = Variable("C")
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, basic_row_ctx.data["C"])

    def test_variable_returns_correct_values(self, basic_row_ctx):
        node = Variable("ma_20")
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [102, 103, 101, 104])


class TestRowArithmetic:
    """2. Arithmetic operators."""

    def test_add_scalar(self, basic_row_ctx):
        node = BinOp("+", Variable("C"), Number(1))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [101, 106, 99, 111])

    def test_multiply_scalar(self, basic_row_ctx):
        node = BinOp("*", Variable("C"), Number(2))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [200, 210, 196, 220])

    def test_subtract_arrays(self, basic_row_ctx):
        node = BinOp("-", Variable("C"), Variable("ma_20"))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [-2, 2, -3, 6])

    def test_divide_scalar(self, basic_row_ctx):
        node = BinOp("/", Variable("C"), Number(100))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [1.0, 1.05, 0.98, 1.10])

    def test_modulo(self, basic_row_ctx):
        # roc_20 = [5, -3, 2, 8]; 5%3=2, -3%3=0, 2%3=2, 8%3=2
        node = BinOp("%", Variable("roc_20"), Number(3))
        result = eval_row(node, basic_row_ctx)
        expected = np.array([5, -3, 2, 8], dtype=np.float32) % 3
        np.testing.assert_array_almost_equal(result, expected)


class TestRowComparisons:
    """3. Comparison operators."""

    def test_greater_than(self, basic_row_ctx):
        node = Compare(">", Variable("C"), Variable("ma_20"))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [False, True, False, True])

    def test_less_than(self, basic_row_ctx):
        node = Compare("<", Variable("rsi_14"), Number(30))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [False, False, True, False])

    def test_greater_equal(self, basic_row_ctx):
        node = Compare(">=", Variable("C"), Number(100))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [True, True, False, True])

    def test_less_equal(self, basic_row_ctx):
        # C = [100, 105, 98, 110]; 100<=100=T, 105<=100=F, 98<=100=T, 110<=100=F
        node = Compare("<=", Variable("C"), Number(100))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [True, False, True, False])

    def test_equal(self, basic_row_ctx):
        node = Compare("==", Variable("C"), Number(100))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [True, False, False, False])

    def test_categorical_metadata_compares_to_string_literal(self):
        ctx = RowContext(data={"sector": np.array(["Technology", "Energy"], dtype=object)})
        result = eval_row(parse_expression('?Sector == "Technology"'), ctx)
        np.testing.assert_array_equal(result, [True, False])


def test_scalar_string_literal_comparison() -> None:
    ctx = BarContext(data={"sector": "Energy"})
    assert eval_scalar(parse_expression('?Sector == "Energy"'), ctx) is True

    def test_not_equal(self, basic_row_ctx):
        node = Compare("!=", Variable("C"), Number(100))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [False, True, True, True])

    def test_strict_thresholds_preserve_below_equal_above_nextafter(self):
        threshold = 20.0
        values = np.array(
            [
                np.nextafter(threshold, -np.inf),
                threshold,
                np.nextafter(threshold, np.inf),
            ],
            dtype=np.float64,
        )
        ctx = RowContext(data={"value": values})

        np.testing.assert_array_equal(
            eval_row(Compare("<", Variable("value"), Number(threshold)), ctx),
            [True, False, False],
        )
        np.testing.assert_array_equal(
            eval_row(Compare(">", Variable("value"), Number(threshold)), ctx),
            [False, False, True],
        )


class TestRowBooleanLogic:
    """4. Boolean logic operators."""

    def test_and(self, basic_row_ctx):
        # C > ma_20: [F, T, F, T] & rsi_14 < 30: [F, F, T, F] => [F, F, F, F]
        left = Compare(">", Variable("C"), Variable("ma_20"))
        right = Compare("<", Variable("rsi_14"), Number(30))
        node = BinOp("&", left, right)
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [False, False, False, False])

    def test_or(self, basic_row_ctx):
        # C > ma_20: [F, T, F, T] | rsi_14 < 30: [F, F, T, F] => [F, T, T, T]
        left = Compare(">", Variable("C"), Variable("ma_20"))
        right = Compare("<", Variable("rsi_14"), Number(30))
        node = BinOp("|", left, right)
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [False, True, True, True])

    def test_not(self, basic_row_ctx):
        # rsi_14 < 30: [F, F, T, F] => ~: [T, T, F, T]
        inner = Compare("<", Variable("rsi_14"), Number(30))
        node = UnaryOp("~", inner)
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [True, True, False, True])


class TestRowBuiltinFunctions:
    """5. Built-in functions (vectorised)."""

    def test_if_function(self, basic_row_ctx):
        # if(C > 100, C, 0)
        cond = Compare(">", Variable("C"), Number(100))
        node = FuncCall("if", (cond, Variable("C"), Number(0)))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [0, 105, 0, 110])

    @pytest.mark.parametrize("function_name", ["min", "max"])
    @pytest.mark.parametrize(
        "expression, values",
        [
            ("{function_name}(x, y)", {"x": np.nan, "y": 2.0}),
            ("{function_name}(x, y)", {"x": 2.0, "y": np.nan}),
        ],
    )
    def test_nan_semantics_match_vector_scalar_and_compiled_paths(
        self, function_name, expression, values
    ):
        expression = expression.format(function_name=function_name)
        node = parse_expression(expression)

        vector_result = eval_row(
            node,
            RowContext(
                data={
                    name: np.asarray([value], dtype=np.float64)
                    for name, value in values.items()
                }
            ),
        )
        scalar_result = eval_scalar(node, BarContext(data=values))
        compiled_result = _eval_compiled_scalar(expression, values)

        assert vector_result[0] == 2.0
        assert scalar_result == 2.0
        assert compiled_result == 2.0

    def test_clamp_nan_semantics_match_vector_and_scalar_paths(self):
        node = parse_expression("clamp(x, 0, 1)")

        vector_result = eval_row(
            node, RowContext(data={"x": np.asarray([np.nan], dtype=np.float64)})
        )
        scalar_result = eval_scalar(node, BarContext(data={"x": np.nan}))

        assert np.isnan(vector_result[0])
        assert np.isnan(scalar_result)

    @pytest.mark.parametrize("function_name", ["min", "max"])
    def test_all_nan_min_max_stays_nan_in_every_path(self, function_name):
        expression = f"{function_name}(x, y)"
        values = {"x": np.nan, "y": np.nan}
        node = parse_expression(expression)

        vector_result = eval_row(
            node,
            RowContext(
                data={
                    name: np.asarray([value], dtype=np.float64)
                    for name, value in values.items()
                }
            ),
        )
        scalar_result = eval_scalar(node, BarContext(data=values))
        compiled_result = _eval_compiled_scalar(expression, values)

        assert np.isnan(vector_result[0])
        assert np.isnan(scalar_result)
        assert np.isnan(compiled_result)

    def test_not_function_alias(self, basic_row_ctx):
        # RealTest accepts function-style not(x), not only keyword/unary not.
        cond = Compare("<", Variable("rsi_14"), Number(30))
        node = FuncCall("not", (cond,))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, [True, True, False, True])

    def test_min_function(self, basic_row_ctx):
        node = FuncCall("min", (Variable("C"), Variable("ma_20")))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [100, 103, 98, 104])

    def test_max_function(self, basic_row_ctx):
        node = FuncCall("max", (Variable("C"), Variable("ma_20")))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [102, 105, 101, 110])

    def test_abs_function(self, basic_row_ctx):
        # abs(roc_20) where roc_20 = [5, -3, 2, 8]
        node = FuncCall("abs", (Variable("roc_20"),))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [5, 3, 2, 8])

    def test_round_function(self):
        data = {"x": np.array([3.14159, 2.71828, 1.41421, 0.57721], dtype=np.float32)}
        ctx = RowContext(data=data)
        node = FuncCall("round", (Variable("x"), Number(1)))
        result = eval_row(node, ctx)
        np.testing.assert_array_almost_equal(result, [3.1, 2.7, 1.4, 0.6])

    def test_sqrt_function(self):
        data = {"x": np.array([4, 9, 16, 25], dtype=np.float32)}
        ctx = RowContext(data=data)
        node = FuncCall("sqrt", (Variable("x"),))
        result = eval_row(node, ctx)
        np.testing.assert_array_almost_equal(result, [2, 3, 4, 5])

    def test_log_function(self):
        data = {"x": np.array([1, math.e, math.e**2, math.e**3], dtype=np.float32)}
        ctx = RowContext(data=data)
        node = FuncCall("log", (Variable("x"),))
        result = eval_row(node, ctx)
        np.testing.assert_array_almost_equal(result, [0, 1, 2, 3], decimal=4)

    def test_cdf_function(self):
        data = {"x": np.array([-1.0, 0.0, 1.0, np.nan], dtype=np.float32)}
        ctx = RowContext(data=data)
        node = FuncCall("cdf", (Variable("x"),))
        result = eval_row(node, ctx)
        np.testing.assert_allclose(result[:3], [0.15865525, 0.5, 0.84134475], rtol=1e-6, atol=1e-6)
        assert np.isnan(result[3])

    def test_icdf_function(self):
        data = {"x": np.array([0.15865525, 0.5, 0.84134475, np.nan], dtype=np.float32)}
        ctx = RowContext(data=data)
        node = FuncCall("icdf", (Variable("x"),))
        result = eval_row(node, ctx)
        np.testing.assert_allclose(result[:3], [-1.0, 0.0, 1.0], rtol=1e-5, atol=1e-5)
        assert np.isnan(result[3])

    def test_minn_function(self, basic_row_ctx):
        node = FuncCall("minn", (Number(2), Variable("C"), Variable("O"), Variable("H")))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [100, 105, 100, 110])


class TestRowUnaryOperators:
    """6. Unary operators."""

    def test_negate(self, basic_row_ctx):
        node = UnaryOp("-", Variable("rsi_14"))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [-45, -55, -25, -65])

    def test_unary_plus(self, basic_row_ctx):
        node = UnaryOp("+", Variable("rsi_14"))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [45, 55, 25, 65])

    def test_boolean_not(self, basic_row_ctx):
        cond = Compare(">", Variable("C"), Number(100))
        node = UnaryOp("~", cond)
        result = eval_row(node, basic_row_ctx)
        # C > 100: [F, T, F, T] => ~: [T, F, T, F]
        np.testing.assert_array_equal(result, [True, False, True, False])


class TestRowOffsetAccess:
    """7. Offset access: C[1] returns previous bar."""

    def test_offset_one_bar_back(self, row_ctx_with_offset):
        # C[1] at bar=2 should return bar 1 values: [95, 96, 97, 98]
        node = Offset(Variable("C"), Number(1))
        result = eval_row(node, row_ctx_with_offset)
        np.testing.assert_array_almost_equal(result, [95, 96, 97, 98])

    def test_offset_two_bars_back(self, row_ctx_with_offset):
        # C[2] at bar=2 should return bar 0 values: [90, 91, 92, 93]
        node = Offset(Variable("C"), Number(2))
        result = eval_row(node, row_ctx_with_offset)
        np.testing.assert_array_almost_equal(result, [90, 91, 92, 93])

    def test_offset_beyond_data_returns_nan(self, row_ctx_with_offset):
        # C[5] at bar=2 should return NaN (bar -3 < 0)
        node = Offset(Variable("C"), Number(5))
        result = eval_row(node, row_ctx_with_offset)
        assert np.all(np.isnan(result))


class TestRowFuncToIndicator:
    """8. Function-to-indicator resolution."""

    def test_ma_resolves_to_indicator(self, basic_row_ctx):
        # ma(C, 20) should resolve to ma_20 when it exists in context
        node = FuncCall("ma", (Variable("C"), Number(20)))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, basic_row_ctx.data["ma_20"])

    def test_rsi_resolves_to_indicator(self, basic_row_ctx):
        node = FuncCall("rsi", (Variable("C"), Number(14)))
        result = eval_row(node, basic_row_ctx)
        np.testing.assert_array_equal(result, basic_row_ctx.data["rsi_14"])

    def test_missing_indicator_falls_through_to_func(self, basic_row_ctx):
        # ma(C, 50) -- no ma_50 in data, so it should try to call the function
        node = FuncCall("ma", (Variable("C"), Number(50)))
        with pytest.raises(ExpressionError, match="Unknown function"):
            eval_row(node, basic_row_ctx)

    def test_cross_uses_current_and_prior_bar(self, row_ctx_with_offset):
        node = FuncCall("Cross", (Variable("C"), Number(97)))
        result = eval_row(node, row_ctx_with_offset)
        np.testing.assert_array_equal(result, [True, True, True, False])


class TestRowSpecialNames:
    """9. Special names: nan, true, false, inf."""

    def test_nan_produces_nan_array(self, basic_row_ctx):
        node = Variable("nan")
        result = eval_row(node, basic_row_ctx)
        assert result.shape == (4,)
        assert np.all(np.isnan(result))

    def test_true_produces_bool_array(self, basic_row_ctx):
        node = Variable("true")
        result = eval_row(node, basic_row_ctx)
        assert result.dtype == bool
        np.testing.assert_array_equal(result, [True, True, True, True])

    def test_false_produces_bool_array(self, basic_row_ctx):
        node = Variable("false")
        result = eval_row(node, basic_row_ctx)
        assert result.dtype == bool
        np.testing.assert_array_equal(result, [False, False, False, False])

    def test_inf_produces_inf_array(self, basic_row_ctx):
        node = Variable("inf")
        result = eval_row(node, basic_row_ctx)
        assert np.all(np.isinf(result))


class TestRowCrossAggDispatch:
    """10. Cross-aggregation dispatch."""

    def test_cross_agg_calls_handler(self, basic_row_ctx):
        mock_handler = MagicMock(
            return_value=np.array([3, 1, 4, 2], dtype=np.float32)
        )
        basic_row_ctx.cross_agg_handler = mock_handler

        node = CrossAgg("rank", (Variable("roc_20"),))
        result = eval_row(node, basic_row_ctx)

        mock_handler.assert_called_once()
        call_args = mock_handler.call_args
        assert call_args[0][0] == "rank"  # first positional arg: func name
        np.testing.assert_array_equal(result, [3, 1, 4, 2])

    def test_cross_agg_passes_evaluated_args(self, basic_row_ctx):
        captured_args = {}

        def handler(func, args):
            captured_args["func"] = func
            captured_args["args"] = args
            return args[0]  # identity

        basic_row_ctx.cross_agg_handler = handler
        node = CrossAgg("rank", (Variable("roc_20"),))
        eval_row(node, basic_row_ctx)

        assert captured_args["func"] == "rank"
        np.testing.assert_array_equal(
            captured_args["args"][0], basic_row_ctx.data["roc_20"]
        )


class TestRowShapeConsistency:
    """11. Shape consistency."""

    def test_number_has_correct_shape(self, basic_row_ctx):
        node = Number(42)
        result = eval_row(node, basic_row_ctx)
        assert result.shape == (4,)

    def test_arithmetic_preserves_shape(self, basic_row_ctx):
        node = BinOp("+", Variable("C"), Number(1))
        result = eval_row(node, basic_row_ctx)
        assert result.shape == (4,)

    def test_comparison_preserves_shape(self, basic_row_ctx):
        node = Compare(">", Variable("C"), Variable("ma_20"))
        result = eval_row(node, basic_row_ctx)
        assert result.shape == (4,)

    def test_function_preserves_shape(self, basic_row_ctx):
        node = FuncCall("abs", (Variable("roc_20"),))
        result = eval_row(node, basic_row_ctx)
        assert result.shape == (4,)


class TestRowTypeHandling:
    """12. Type handling."""

    def test_comparison_returns_bool(self, basic_row_ctx):
        node = Compare(">", Variable("C"), Variable("ma_20"))
        result = eval_row(node, basic_row_ctx)
        assert result.dtype == bool

    def test_arithmetic_returns_float(self, basic_row_ctx):
        node = BinOp("+", Variable("C"), Number(1))
        result = eval_row(node, basic_row_ctx)
        assert np.issubdtype(result.dtype, np.floating)

    def test_number_uses_context_dtype(self, basic_row_ctx):
        node = Number(42)
        result = eval_row(node, basic_row_ctx)
        assert result.dtype == np.float32

    def test_boolean_not_returns_bool(self, basic_row_ctx):
        node = UnaryOp("~", Compare(">", Variable("C"), Number(100)))
        result = eval_row(node, basic_row_ctx)
        assert result.dtype == bool


# ===========================================================================
# Scalar evaluation tests
# ===========================================================================


class TestScalarSimpleVariable:
    """13. Simple variable access in scalar context."""

    def test_variable_returns_float(self, basic_bar_ctx):
        node = Variable("C")
        result = eval_scalar(node, basic_bar_ctx)
        assert result == 105.0

    def test_variable_returns_correct_value(self, basic_bar_ctx):
        node = Variable("bars_held")
        result = eval_scalar(node, basic_bar_ctx)
        assert result == 7.0


class TestScalarArithmetic:
    """14. Arithmetic in scalar context."""

    def test_add(self, basic_bar_ctx):
        node = BinOp("+", Variable("C"), Number(1))
        result = eval_scalar(node, basic_bar_ctx)
        assert result == 106.0

    def test_multiply(self, basic_bar_ctx):
        node = BinOp("*", Variable("bars_held"), Number(2))
        result = eval_scalar(node, basic_bar_ctx)
        assert result == 14.0

    def test_subtract(self, basic_bar_ctx):
        node = BinOp("-", Variable("C"), Variable("fill_price"))
        result = eval_scalar(node, basic_bar_ctx)
        assert result == 5.0

    def test_divide(self, basic_bar_ctx):
        node = BinOp("/", Variable("pnl"), Variable("fill_price"))
        result = eval_scalar(node, basic_bar_ctx)
        assert result == pytest.approx(0.05)


class TestScalarComparisons:
    """15. Comparisons in scalar context."""

    def test_greater_than(self, basic_bar_ctx):
        node = Compare(">", Variable("bars_held"), Number(5))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is True

    def test_less_than(self, basic_bar_ctx):
        node = Compare("<", Variable("fill_price"), Number(100))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is False

    def test_equal(self, basic_bar_ctx):
        node = Compare("==", Variable("fill_price"), Number(100))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is True

    def test_not_equal(self, basic_bar_ctx):
        node = Compare("!=", Variable("fill_price"), Number(100))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is False

    def test_greater_equal(self, basic_bar_ctx):
        node = Compare(">=", Variable("bars_held"), Number(7))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is True

    def test_less_equal(self, basic_bar_ctx):
        node = Compare("<=", Variable("bars_held"), Number(7))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is True


class TestScalarCross:
    def test_cross_uses_prior_bar(self):
        ctx = BarContext(
            data={"C": 105.0},
            data_arrays={"C": np.array([95.0, 105.0, 110.0], dtype=np.float64)},
            bar=1,
        )
        node = FuncCall("Cross", (Variable("C"), Number(100)))
        assert eval_scalar(node, ctx) is True


class TestScalarBoolean:
    """16. Boolean operators in scalar context."""

    def test_and_true(self, basic_bar_ctx):
        left = Compare(">", Variable("bars_held"), Number(5))
        right = Compare(">", Variable("fill_price"), Number(90))
        node = BinOp("&", left, right)
        result = eval_scalar(node, basic_bar_ctx)
        assert result is True

    def test_and_false(self, basic_bar_ctx):
        left = Compare(">", Variable("bars_held"), Number(5))
        right = Compare("<", Variable("fill_price"), Number(90))
        node = BinOp("&", left, right)
        result = eval_scalar(node, basic_bar_ctx)
        assert result is False

    def test_or(self, basic_bar_ctx):
        left = Compare("<", Variable("bars_held"), Number(5))
        right = Compare(">", Variable("fill_price"), Number(90))
        node = BinOp("|", left, right)
        result = eval_scalar(node, basic_bar_ctx)
        assert result is True


class TestScalarFunctions:
    """17. Functions in scalar context."""

    def test_if_true_branch(self, basic_bar_ctx):
        cond = Compare(">", Variable("bars_held"), Number(5))
        node = FuncCall(
            "if",
            (
                cond,
                BinOp("*", Variable("fill_price"), Number(0.95)),
                BinOp("*", Variable("fill_price"), Number(0.90)),
            ),
        )
        result = eval_scalar(node, basic_bar_ctx)
        assert result == pytest.approx(95.0)

    def test_if_false_branch(self):
        ctx = BarContext(data={"bars_held": 3.0, "fill_price": 100.0})
        cond = Compare(">", Variable("bars_held"), Number(5))
        node = FuncCall(
            "if",
            (
                cond,
                BinOp("*", Variable("fill_price"), Number(0.95)),
                BinOp("*", Variable("fill_price"), Number(0.90)),
            ),
        )
        result = eval_scalar(node, ctx)
        assert result == pytest.approx(90.0)

    def test_not_function_alias(self, basic_bar_ctx):
        cond = Compare(">", Variable("bars_held"), Number(5))
        node = FuncCall("not", (cond,))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is False

    def test_min(self, basic_bar_ctx):
        node = FuncCall("min", (Variable("C"), Variable("fill_price")))
        result = eval_scalar(node, basic_bar_ctx)
        assert result == 100.0

    def test_max(self, basic_bar_ctx):
        node = FuncCall("max", (Variable("C"), Variable("fill_price")))
        result = eval_scalar(node, basic_bar_ctx)
        assert result == 105.0

    def test_abs(self):
        ctx = BarContext(data={"x": -5.0})
        node = FuncCall("abs", (Variable("x"),))
        result = eval_scalar(node, ctx)
        assert result == 5.0

    def test_sqrt(self):
        ctx = BarContext(data={"x": 16.0})
        node = FuncCall("sqrt", (Variable("x"),))
        result = eval_scalar(node, ctx)
        assert result == 4.0

    def test_sqrt_invalid_domain_returns_nan(self):
        ctx = BarContext(data={"x": -1.0})
        node = FuncCall("sqrt", (Variable("x"),))
        result = eval_scalar(node, ctx)
        assert math.isnan(result)

    def test_log_invalid_domain_returns_nan(self):
        ctx = BarContext(data={"x": 0.0})
        node = FuncCall("log", (Variable("x"),))
        result = eval_scalar(node, ctx)
        assert math.isnan(result)

    def test_round(self):
        ctx = BarContext(data={"x": 3.14159})
        node = FuncCall("round", (Variable("x"), Number(2)))
        result = eval_scalar(node, ctx)
        assert result == pytest.approx(3.14)

    def test_pow(self):
        ctx = BarContext(data={"x": 3.0})
        node = parse_expression("x ** 2")
        result = eval_scalar(node, ctx)
        assert result == 9.0

    def test_floor_div(self):
        ctx = BarContext(data={"x": 7.0})
        node = parse_expression("x // 2")
        result = eval_scalar(node, ctx)
        assert result == 3.0

    def test_clamp(self):
        ctx = BarContext(data={"x": 12.0})
        node = FuncCall("clamp", (Variable("x"), Number(0), Number(10)))
        result = eval_scalar(node, ctx)
        assert result == 10.0

    def test_nz(self):
        ctx = BarContext(data={"x": float("nan")})
        node = FuncCall("nz", (Variable("x"), Number(5)))
        result = eval_scalar(node, ctx)
        assert result == 5.0

    def test_cdf(self):
        ctx = BarContext(data={"x": 0.0})
        node = FuncCall("cdf", (Variable("x"),))
        result = eval_scalar(node, ctx)
        assert result == pytest.approx(0.5)

    def test_icdf(self):
        ctx = BarContext(data={"x": 0.5})
        node = FuncCall("icdf", (Variable("x"),))
        result = eval_scalar(node, ctx)
        assert result == pytest.approx(0.0)

    def test_minn(self):
        ctx = BarContext(data={"a": 7.0, "b": 3.0, "c": 5.0})
        node = FuncCall("minn", (Number(2), Variable("a"), Variable("b"), Variable("c")))
        result = eval_scalar(node, ctx)
        assert result == pytest.approx(5.0)


class TestScalarUnary:
    """18. Unary operators in scalar context."""

    def test_negate(self, basic_bar_ctx):
        node = UnaryOp("-", Variable("bars_held"))
        result = eval_scalar(node, basic_bar_ctx)
        assert result == -7.0

    def test_boolean_not_true(self, basic_bar_ctx):
        node = UnaryOp("~", Compare(">", Variable("bars_held"), Number(5)))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is False

    def test_boolean_not_false(self, basic_bar_ctx):
        node = UnaryOp("~", Compare("<", Variable("bars_held"), Number(5)))
        result = eval_scalar(node, basic_bar_ctx)
        assert result is True

    def test_unary_plus(self, basic_bar_ctx):
        node = UnaryOp("+", Variable("bars_held"))
        result = eval_scalar(node, basic_bar_ctx)
        assert result == 7.0


# ===========================================================================
# Error cases
# ===========================================================================


class TestErrorUnknownVariable:
    """19. Unknown variable raises ExpressionError."""

    def test_row_unknown_variable(self, basic_row_ctx):
        node = Variable("nonexistent")
        with pytest.raises(ExpressionError, match="Unknown variable"):
            eval_row(node, basic_row_ctx)

    def test_scalar_unknown_variable(self, basic_bar_ctx):
        node = Variable("nonexistent")
        with pytest.raises(ExpressionError, match="Unknown variable"):
            eval_scalar(node, basic_bar_ctx)


class TestVectorMathDomainHandling:
    def test_row_sqrt_invalid_domain_returns_nan(self):
        ctx = RowContext(data={"x": np.array([4.0, -1.0], dtype=np.float32)})
        node = FuncCall("sqrt", (Variable("x"),))
        result = eval_row(node, ctx)
        assert result[0] == pytest.approx(2.0)
        assert np.isnan(result[1])

    def test_row_log_invalid_domain_returns_nan(self):
        ctx = RowContext(data={"x": np.array([1.0, 0.0, -1.0], dtype=np.float32)})
        node = FuncCall("log", (Variable("x"),))
        result = eval_row(node, ctx)
        assert result[0] == pytest.approx(0.0)
        assert np.isnan(result[1])
        assert np.isnan(result[2])

    def test_row_clamp(self):
        ctx = RowContext(data={"x": np.array([-1.0, 5.0, 12.0], dtype=np.float32)})
        node = FuncCall("clamp", (Variable("x"), Number(0), Number(10)))
        result = eval_row(node, ctx)
        assert np.allclose(result, np.array([0.0, 5.0, 10.0], dtype=np.float64))

    def test_row_nz(self):
        ctx = RowContext(data={"x": np.array([1.0, np.nan, 3.0], dtype=np.float32)})
        node = FuncCall("nz", (Variable("x"), Number(7)))
        result = eval_row(node, ctx)
        assert np.allclose(result, np.array([1.0, 7.0, 3.0], dtype=np.float64))

    def test_row_floor_div(self):
        ctx = RowContext(data={"x": np.array([7.0, 8.0, 9.0], dtype=np.float32)})
        node = parse_expression("x // 2")
        result = eval_row(node, ctx)
        assert np.allclose(result, np.array([3.0, 4.0, 4.0], dtype=np.float64))


class TestErrorUnknownFunction:
    """20. Unknown function raises ExpressionError."""

    def test_row_unknown_function(self, basic_row_ctx):
        node = FuncCall("bogus_func", (Variable("C"),))
        with pytest.raises(ExpressionError, match="Unknown function"):
            eval_row(node, basic_row_ctx)

    def test_scalar_unknown_function(self, basic_bar_ctx):
        node = FuncCall("bogus_func", (Variable("C"),))
        with pytest.raises(ExpressionError, match="Unknown function"):
            eval_scalar(node, basic_bar_ctx)


class TestErrorOffsetWithoutAllData:
    """21. Offset without all_data raises ExpressionError."""

    def test_offset_without_all_data(self, basic_row_ctx):
        node = Offset(Variable("C"), Number(1))
        with pytest.raises(ExpressionError, match="Offset access requires"):
            eval_row(node, basic_row_ctx)


class TestErrorCrossAggWithoutHandler:
    """22. Cross-agg without handler raises ExpressionError."""

    def test_cross_agg_no_handler(self, basic_row_ctx):
        node = CrossAgg("rank", (Variable("C"),))
        with pytest.raises(ExpressionError, match="Cross-aggregation.*not available"):
            eval_row(node, basic_row_ctx)


class TestErrorOffsetInScalar:
    """23. Offset in scalar context raises ExpressionError."""

    def test_offset_in_scalar_without_data_arrays(self, basic_bar_ctx):
        """Offset on a BarContext without data_arrays raises."""
        node = Offset(Variable("C"), Number(1))
        with pytest.raises(ExpressionError, match="data_arrays"):
            eval_scalar(node, basic_bar_ctx)


class TestErrorCrossAggInScalar:
    """24. Cross-agg in scalar context raises ExpressionError."""

    def test_cross_agg_in_scalar(self, basic_bar_ctx):
        node = CrossAgg("rank", (Variable("C"),))
        with pytest.raises(ExpressionError, match="not supported in scalar"):
            eval_scalar(node, basic_bar_ctx)


# ===========================================================================
# Integration tests (parse + eval)
# ===========================================================================


class TestIntegrationRowParseAndEval:
    """25. Parse real expressions and evaluate with realistic data."""

    def test_entry_signal_multi_condition(self, basic_row_ctx):
        """C > ma_20 & rsi_14 < 30"""
        ast = parse_expression("C > ma_20 & rsi_14 < 30")
        result = eval_row(ast, basic_row_ctx)
        # C > ma_20:   [F, T, F, T]
        # rsi_14 < 30: [F, F, T, F]
        # &:           [F, F, F, F]
        np.testing.assert_array_equal(result, [False, False, False, False])

    def test_negated_indicator(self, basic_row_ctx):
        """-rsi_14"""
        ast = parse_expression("-rsi_14")
        result = eval_row(ast, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [-45, -55, -25, -65])

    def test_triple_condition(self, basic_row_ctx):
        """(rsi_14 < 30) & (C < ma_20) & (volume_ratio > 1.5)"""
        ast = parse_expression("(rsi_14 < 30) & (C < ma_20) & (volume_ratio > 1.5)")
        result = eval_row(ast, basic_row_ctx)
        # rsi_14 < 30:       [F, F, T, F]
        # C < ma_20:          [T, F, T, F]
        # volume_ratio > 1.5: [F, F, T, F]
        # &:                  [F, F, T, F]
        np.testing.assert_array_equal(result, [False, False, True, False])

    def test_cross_agg_with_mock_handler(self, basic_row_ctx):
        """#rank(roc_20) with mock handler"""
        basic_row_ctx.cross_agg_handler = lambda func, args: np.argsort(
            np.argsort(args[0])
        ).astype(np.float32) + 1

        ast = parse_expression("#rank(roc_20)")
        result = eval_row(ast, basic_row_ctx)
        # roc_20 = [5, -3, 2, 8] => ranks [3, 1, 2, 4]
        np.testing.assert_array_equal(result, [3, 1, 2, 4])

    def test_arithmetic_expression_parsed(self, basic_row_ctx):
        """C - ma_20"""
        ast = parse_expression("C - ma_20")
        result = eval_row(ast, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [-2, 2, -3, 6])

    def test_if_function_parsed(self, basic_row_ctx):
        """if(C > 100, C, 0)"""
        ast = parse_expression("if(C > 100, C, 0)")
        result = eval_row(ast, basic_row_ctx)
        np.testing.assert_array_almost_equal(result, [0, 105, 0, 110])

    def test_offset_expression_parsed(self, row_ctx_with_offset):
        """C[1]"""
        ast = parse_expression("C[1]")
        result = eval_row(ast, row_ctx_with_offset)
        np.testing.assert_array_almost_equal(result, [95, 96, 97, 98])

    def test_complex_arithmetic_parsed(self, basic_row_ctx):
        """(C - ma_20) / ma_20 * 100"""
        ast = parse_expression("(C - ma_20) / ma_20 * 100")
        result = eval_row(ast, basic_row_ctx)
        expected = (
            (basic_row_ctx.data["C"] - basic_row_ctx.data["ma_20"])
            / basic_row_ctx.data["ma_20"]
            * 100
        )
        np.testing.assert_array_almost_equal(result, expected, decimal=3)


class TestIntegrationScalarParseAndEval:
    """Parse + eval in scalar context."""

    def test_exit_rule_if(self, basic_bar_ctx):
        """if(bars_held > 5, fill_price * 0.95, fill_price * 0.90)"""
        ast = parse_expression(
            "if(bars_held > 5, fill_price * 0.95, fill_price * 0.90)"
        )
        result = eval_scalar(ast, basic_bar_ctx)
        assert result == pytest.approx(95.0)

    def test_exit_rule_comparison(self, basic_bar_ctx):
        """bars_held > 5"""
        ast = parse_expression("bars_held > 5")
        result = eval_scalar(ast, basic_bar_ctx)
        assert result is True

    def test_compound_scalar(self, basic_bar_ctx):
        """(bars_held > 5) & (C > fill_price)"""
        ast = parse_expression("(bars_held > 5) & (C > fill_price)")
        result = eval_scalar(ast, basic_bar_ctx)
        assert result is True

    def test_scalar_arithmetic(self, basic_bar_ctx):
        """fill_price * 1.05"""
        ast = parse_expression("fill_price * 1.05")
        result = eval_scalar(ast, basic_bar_ctx)
        assert result == pytest.approx(105.0)


class TestIntegrationSpecialNames:
    """Parse + eval special names."""

    def test_nan_parsed(self, basic_row_ctx):
        ast = parse_expression("nan")
        result = eval_row(ast, basic_row_ctx)
        assert np.all(np.isnan(result))

    def test_true_parsed(self, basic_row_ctx):
        ast = parse_expression("true")
        result = eval_row(ast, basic_row_ctx)
        assert result.dtype == bool
        assert np.all(result)

    def test_false_parsed(self, basic_row_ctx):
        ast = parse_expression("false")
        result = eval_row(ast, basic_row_ctx)
        assert result.dtype == bool
        assert not np.any(result)


class TestIntegrationUserFunctions:
    """User-registered functions work in both contexts."""

    def test_row_custom_function(self, basic_row_ctx):
        basic_row_ctx.functions = {
            "zscore": lambda x, m, s: (x - m) / s,
        }
        ast = parse_expression("zscore(C, ma_20, rsi_14)")
        result = eval_row(ast, basic_row_ctx)
        expected = (basic_row_ctx.data["C"] - basic_row_ctx.data["ma_20"]) / basic_row_ctx.data["rsi_14"]
        np.testing.assert_array_almost_equal(result, expected)

    def test_scalar_custom_function(self):
        ctx = BarContext(
            data={"x": 10.0, "y": 3.0},
            functions={"clip": lambda v, lo, hi: max(lo, min(v, hi))},
        )
        ast = parse_expression("clip(x, 0, 5)")
        result = eval_scalar(ast, ctx)
        assert result == 5.0


# ===========================================================================
# Parametrised tests
# ===========================================================================


@pytest.mark.parametrize(
    "expr_text, expected",
    [
        ("C + 1", np.array([101, 106, 99, 111], dtype=np.float32)),
        ("C - 1", np.array([99, 104, 97, 109], dtype=np.float32)),
        ("C * 2", np.array([200, 210, 196, 220], dtype=np.float32)),
        ("C / 2", np.array([50, 52.5, 49, 55], dtype=np.float32)),
    ],
    ids=["add", "sub", "mul", "div"],
)
def test_parametrised_row_arithmetic(basic_row_ctx, expr_text, expected):
    """Parametrised arithmetic tests."""
    ast = parse_expression(expr_text)
    result = eval_row(ast, basic_row_ctx)
    np.testing.assert_array_almost_equal(result, expected)


@pytest.mark.parametrize(
    "expr_text, expected",
    [
        ("C > 100", [False, True, False, True]),
        ("C >= 100", [True, True, False, True]),
        ("C < 100", [False, False, True, False]),
        ("C <= 100", [True, False, True, False]),
        ("C == 100", [True, False, False, False]),
        ("C != 100", [False, True, True, True]),
    ],
    ids=["gt", "ge", "lt", "le", "eq", "ne"],
)
def test_parametrised_row_comparisons(basic_row_ctx, expr_text, expected):
    """Parametrised comparison tests."""
    ast = parse_expression(expr_text)
    result = eval_row(ast, basic_row_ctx)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "expr_text, ctx_data, expected",
    [
        ("x + 1", {"x": 10.0}, 11.0),
        ("x * 2", {"x": 5.0}, 10.0),
        ("x - y", {"x": 10.0, "y": 3.0}, 7.0),
        ("x / y", {"x": 10.0, "y": 4.0}, 2.5),
        ("x > y", {"x": 10.0, "y": 5.0}, True),
        ("x < y", {"x": 3.0, "y": 5.0}, True),
        ("x == y", {"x": 5.0, "y": 5.0}, True),
    ],
    ids=["add", "mul", "sub", "div", "gt", "lt", "eq"],
)
def test_parametrised_scalar(expr_text, ctx_data, expected):
    """Parametrised scalar evaluation tests."""
    ctx = BarContext(data=ctx_data)
    ast = parse_expression(expr_text)
    result = eval_scalar(ast, ctx)
    if isinstance(expected, bool):
        assert result is expected
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "expr_text, error_match",
    [
        ("unknown_var", "Unknown variable"),
        ("bogus_func(C)", "Unknown function"),
    ],
    ids=["unknown_var", "unknown_func"],
)
def test_parametrised_row_errors(basic_row_ctx, expr_text, error_match):
    """Parametrised error cases for row evaluation."""
    ast = parse_expression(expr_text)
    with pytest.raises(ExpressionError, match=error_match):
        eval_row(ast, basic_row_ctx)


# ---------------------------------------------------------------------------
# FuncCall / expression offset tests (Phase 2)
# ---------------------------------------------------------------------------

class TestExpressionOffset:
    """Verify offset access works on non-Variable nodes (FuncCall, BinOp, parens)."""

    @pytest.fixture
    def offset_ctx(self):
        """Context with full 2D data for offset evaluation."""
        D, N = 5, 3
        all_C = np.array([
            [10, 20, 30],
            [11, 21, 31],
            [12, 22, 32],
            [13, 23, 33],
            [14, 24, 34],
        ], dtype=np.float32)
        all_H = all_C + 2
        data = {"C": all_C[3], "H": all_H[3]}
        def _max_func(*args):
            return np.maximum(*args)
        return RowContext(
            data=data, bar=3, all_data={"C": all_C, "H": all_H},
            dtype=np.float32, functions={"max": _max_func},
        )

    def test_variable_offset(self, offset_ctx):
        """Baseline: C[1] at bar=3 → bar 2 data."""
        ast = parse_expression("C[1]")
        result = eval_row(ast, offset_ctx)
        np.testing.assert_array_equal(result, np.array([12, 22, 32], dtype=np.float32))

    def test_funccall_offset(self, offset_ctx):
        """max(C, H)[1] should evaluate max(C,H) at bar 2."""
        ast = parse_expression("max(C, H)[1]")
        result = eval_row(ast, offset_ctx)
        expected = np.maximum(
            np.array([12, 22, 32], dtype=np.float32),
            np.array([14, 24, 34], dtype=np.float32),
        )
        np.testing.assert_array_equal(result, expected)

    def test_binop_offset(self, offset_ctx):
        """(C + H)[2] should evaluate C+H at bar 1."""
        ast = parse_expression("(C + H)[2]")
        result = eval_row(ast, offset_ctx)
        c_bar1 = np.array([11, 21, 31], dtype=np.float32)
        h_bar1 = np.array([13, 23, 33], dtype=np.float32)
        np.testing.assert_array_equal(result, c_bar1 + h_bar1)

    def test_expression_offset_out_of_bounds(self, offset_ctx):
        """(C + H)[10] at bar=3 → NaN (target_bar < 0)."""
        ast = parse_expression("(C + H)[10]")
        result = eval_row(ast, offset_ctx)
        assert np.all(np.isnan(result))

    def test_nested_offset(self, offset_ctx):
        """max(C, H)[1] matches manually computed value."""
        ast = parse_expression("max(C, H)[1]")
        result = eval_row(ast, offset_ctx)
        # At bar 2: C=[12,22,32], H=[14,24,34] → max = [14,24,34]
        np.testing.assert_array_equal(result, np.array([14, 24, 34], dtype=np.float32))


class TestScalarDynamicRuntimeFamilies:
    def test_highestbars_returns_zero_on_current_bar_extreme(self):
        ast = parse_expression("HighestBars(H, 3)")
        data_arrays = {
            "H": np.array([10.0, 11.0, 15.0, 14.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"H": 15.0},
            data_arrays=data_arrays,
            bar=2,
        )
        result = eval_scalar(ast, ctx)
        assert result == pytest.approx(0.0)

    def test_lowestbars_prefers_most_recent_tie(self):
        ast = parse_expression("LowestBars(L, 4)")
        data_arrays = {
            "L": np.array([8.0, 6.0, 7.0, 6.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"L": 6.0},
            data_arrays=data_arrays,
            bar=3,
        )
        result = eval_scalar(ast, ctx)
        assert result == pytest.approx(0.0)

    def test_highestbars_dynamic_period_expr(self):
        ast = parse_expression("HighestBars(H, bars_held + 1)")
        data_arrays = {
            "H": np.array([10.0, 15.0, 12.0, 14.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"H": 14.0, "bars_held": 2.0},
            data_arrays=data_arrays,
            bar=3,
        )
        result = eval_scalar(ast, ctx)
        assert result == pytest.approx(2.0)

    def test_highestbars_row_context_uses_bar_history(self):
        ast = parse_expression("HighestBars(H, 3)")
        all_h = np.array(
            [
                [10.0, 12.0],
                [14.0, 11.0],
                [13.0, 15.0],
                [12.0, 14.0],
            ],
            dtype=np.float64,
        )
        ctx = RowContext(
            data={"H": all_h[3]},
            bar=3,
            all_data={"H": all_h},
            dtype=np.float64,
        )
        result = eval_row(ast, ctx)
        np.testing.assert_array_equal(result, np.array([2.0, 1.0], dtype=np.float64))

    def test_counttrue_dynamic_period_expr(self):
        ast = parse_expression("CountTrue(cond, bars_held + 1)")
        data_arrays = {
            "cond": np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"cond": 0.0, "bars_held": 2.0},
            data_arrays=data_arrays,
            bar=2,
        )
        result = eval_scalar(ast, ctx)
        assert result == pytest.approx(2.0)

    def test_trueinrow_dynamic_period_expr(self):
        ast = parse_expression("TrueInRow(cond, bars_held + 1)")
        data_arrays = {
            "cond": np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"cond": 0.0, "bars_held": 1.0},
            data_arrays=data_arrays,
            bar=1,
        )
        result = eval_scalar(ast, ctx)
        assert result == pytest.approx(2.0)

    def test_avg_dynamic_period_expr(self):
        ast = parse_expression("Avg(C, bars_held + 1)")
        data_arrays = {
            "C": np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"C": 30.0, "bars_held": 2.0},
            data_arrays=data_arrays,
            bar=2,
        )
        result = eval_scalar(ast, ctx)
        # window: [10, 20, 30], mean = 20.0
        assert result == pytest.approx(20.0)

    def test_sma_single_arg_defaults_to_close(self):
        ast = parse_expression("SMA(bars_held + 1)")
        data_arrays = {
            "C": np.array([10.0, 20.0, 30.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"C": 20.0, "bars_held": 1.0},
            data_arrays=data_arrays,
            bar=1,
        )
        result = eval_scalar(ast, ctx)
        # window: [10, 20], mean = 15.0
        assert result == pytest.approx(15.0)

    def test_stddev_dynamic_period_expr(self):
        ast = parse_expression("StdDev(C, bars_held + 1)")
        data_arrays = {
            "C": np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"C": 30.0, "bars_held": 2.0},
            data_arrays=data_arrays,
            bar=2,
        )
        result = eval_scalar(ast, ctx)
        # window: [10, 20, 30], a runtime count's StdDev is the population formula (native RealTest)
        assert result == pytest.approx(np.std([10.0, 20.0, 30.0]))

    def test_stddev_single_element_returns_nan(self):
        ast = parse_expression("StdDev(C, 1)")
        data_arrays = {
            "C": np.array([10.0, 20.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"C": 20.0, "bars_held": 0.0},
            data_arrays=data_arrays,
            bar=1,
        )
        result = eval_scalar(ast, ctx)
        assert math.isnan(result)

    def test_ref_dynamic_offset_expr(self):
        ast = parse_expression("Ref(C, bars_held)")
        data_arrays = {
            "C": np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"C": 120.0, "bars_held": 2.0},
            data_arrays=data_arrays,
            bar=2,
        )
        result = eval_scalar(ast, ctx)
        # bar=2, offset=2, target=0 -> C[0] = 100.0
        assert result == pytest.approx(100.0)

    def test_ref_out_of_bounds_returns_nan(self):
        ast = parse_expression("Ref(C, 5)")
        data_arrays = {
            "C": np.array([100.0, 110.0, 120.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"C": 120.0, "bars_held": 0.0},
            data_arrays=data_arrays,
            bar=2,
        )
        result = eval_scalar(ast, ctx)
        assert math.isnan(result)

    def test_ref_negative_offset_rejected(self):
        ast = parse_expression("Ref(C, -1)")
        data_arrays = {
            "C": np.array([100.0, 110.0, 120.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"C": 110.0, "bars_held": 1.0},
            data_arrays=data_arrays,
            bar=1,
        )
        with pytest.raises(ExpressionError, match="non-negative integer"):
            eval_scalar(ast, ctx)

    def test_ref_fractional_offset_rejected(self):
        ast = parse_expression("Ref(C, 1.5)")
        data_arrays = {
            "C": np.array([100.0, 110.0, 120.0], dtype=np.float64),
        }
        ctx = BarContext(
            data={"C": 120.0, "bars_held": 0.0},
            data_arrays=data_arrays,
            bar=2,
        )
        with pytest.raises(ExpressionError, match="non-negative integer"):
            eval_scalar(ast, ctx)


class TestScalarOffsetSafety:
    def test_negative_offset_lookup_rejected(self):
        ast = parse_expression("C[-1]")
        ctx = BarContext(
            data={"C": 110.0},
            data_arrays={"C": np.array([100.0, 110.0, 120.0], dtype=np.float64)},
            bar=1,
        )
        with pytest.raises(ExpressionError, match="negative lookahead"):
            eval_scalar(ast, ctx)


def test_aggregate_callbacks_without_metadata_raise_expression_error() -> None:
    ast = parse_expression("PositionSum(1)")
    ctx = MetadataLessContext()

    with pytest.raises(ExpressionError, match="PositionSum"):
        eval_row(ast, ctx)  # type: ignore[arg-type]

    with pytest.raises(ExpressionError, match="PositionSum"):
        eval_scalar(ast, ctx)  # type: ignore[arg-type]


@pytest.mark.parametrize("count", [float("nan"), float("inf")])
def test_scalar_offset_with_a_non_finite_count_reads_nan(count):
    # FF-5: C[Lookback] on a row where Lookback is missing used to raise (int(nan),
    # int(inf)); a count that is not a number reads NaN, like a count past the history.
    ctx = BarContext(
        data={"C": 105.0, "Lookback": count},
        data_arrays={"C": np.array([95.0, 105.0, 110.0]), "Lookback": np.full(3, count)},
        bar=2,
    )
    assert math.isnan(eval_scalar(parse_expression("C[Lookback]"), ctx))


@pytest.mark.parametrize("expr, expected", [
    ("(C > O) - (C < O)", [1.0, 1.0, -1.0, 1.0]),
    ("(C > O) + (C > 99)", [2.0, 2.0, 0.0, 2.0]),
    ("-(C > O)", [-1.0, -1.0, 0.0, -1.0]),
])
def test_row_arithmetic_on_comparisons_counts_them_as_numbers(basic_row_ctx, expr, expected):
    # CAT-11: NumPy refuses bool - bool and unary -bool (TypeError) and adds two bools as
    # a logical OR; comparisons are 1/0 numbers in arithmetic, as in the scalar evaluator.
    node = parse_expression(expr)
    np.testing.assert_array_equal(np.asarray(eval_row(node, basic_row_ctx), dtype=np.float64), expected)
    for k in range(4):
        row = {name: float(values[k]) for name, values in basic_row_ctx.data.items()}
        assert float(eval_scalar(node, BarContext(data=row))) == expected[k]
    from photontest.engine.library import eval_vectorized_static_ast

    matrices = {name: values[None, :] for name, values in basic_row_ctx.data.items()}
    whole = eval_vectorized_static_ast(node, matrices)
    np.testing.assert_array_equal(np.asarray(whole, dtype=np.float64)[0], expected)


def test_a_plain_column_in_a_window_is_read_at_once(monkeypatch):
    """An exit rule reads its windows again on every bar, so a bar by bar read costs the square of the history."""
    import photontest.expr_eval as module
    from photontest.expr_ast import Variable
    from photontest.expr_parser import parse_expression

    close = np.array([3.0, np.nan, 5.0, 4.0, 6.0], dtype=np.float32)
    context = module.BarContext(data={}, data_arrays={"C": close, "true": close, "Flag": close > 4}, bar=4)
    slow = [module._eval_expr_over_scalar_bars(parse_expression(text), context) for text in ("C + 0", "true", "Flag + 0")]
    calls = []
    real = module.eval_scalar
    monkeypatch.setattr(module, "eval_scalar", lambda *args: calls.append(1) or real(*args))
    fast = [module._eval_expr_over_scalar_bars(Variable(name), context) for name in ("C", "true", "Flag")]
    assert len(calls) == 5  # only for "true": a special name keeps its own meaning
    for one, other in zip(slow, fast):
        np.testing.assert_array_equal(one, other)
        assert other.dtype == np.float64 and other.shape == (5, 1)
