from __future__ import annotations

import numpy as np

from photontest.expr_ast import FuncCall, Number, Variable
from photontest.expr_eval import BarContext, RowContext, eval_row, eval_scalar


def test_nonan_vec():
    ctx = RowContext(data={"x": np.array([1.0, np.nan, -2.5], dtype=np.float64)})
    node = FuncCall("nonan", (Variable("x"),))
    result = eval_row(node, ctx)
    np.testing.assert_array_equal(result, np.array([1.0, 0.0, -2.5], dtype=np.float64))


def test_nonan_vec_with_replacement():
    ctx = RowContext(
        data={
            "x": np.array([1.0, np.nan, -2.5], dtype=np.float64),
            "y": np.array([9.0, 1.5, 8.0], dtype=np.float64),
        }
    )
    node = FuncCall("nonan", (Variable("x"), Variable("y")))
    result = eval_row(node, ctx)
    np.testing.assert_array_equal(result, np.array([1.0, 1.5, -2.5], dtype=np.float64))


def test_nonan_scalar():
    assert eval_scalar(FuncCall("nonan", (Variable("x"),)), BarContext(data={"x": float("nan")})) == 0.0
    assert eval_scalar(FuncCall("nonan", (Variable("x"),)), BarContext(data={"x": 5.0})) == 5.0


def test_nonan_scalar_with_replacement():
    node = FuncCall("nonan", (Variable("x"), Variable("y")))
    assert eval_scalar(node, BarContext(data={"x": np.float64("nan"), "y": 1.5})) == 1.5
    assert eval_scalar(node, BarContext(data={"x": 5.0, "y": 1.5})) == 5.0


def test_isnan_vec():
    ctx = RowContext(data={"x": np.array([1.0, np.nan, np.inf], dtype=np.float64)})
    node = FuncCall("isnan", (Variable("x"),))
    result = eval_row(node, ctx)
    np.testing.assert_array_equal(result, np.array([False, True, False], dtype=bool))


def test_isnan_scalar():
    assert eval_scalar(FuncCall("isnan", (Variable("x"),)), BarContext(data={"x": float("nan")})) is True
    assert eval_scalar(FuncCall("isnan", (Variable("x"),)), BarContext(data={"x": 5.0})) is False


def test_sqr_vec():
    ctx = RowContext(data={"x": np.array([2.0, 3.0, -4.0], dtype=np.float64)})
    node = FuncCall("sqr", (Variable("x"),))
    result = eval_row(node, ctx)
    np.testing.assert_array_equal(result, np.array([4.0, 9.0, 16.0], dtype=np.float64))


def test_sqr_scalar():
    assert eval_scalar(FuncCall("sqr", (Variable("x"),)), BarContext(data={"x": 5.0})) == 25.0
    assert eval_scalar(FuncCall("sqr", (Variable("x"),)), BarContext(data={"x": -3.0})) == 9.0


def test_isnan_and_nonan_handle_inf():
    ctx = RowContext(data={"x": np.array([np.inf], dtype=np.float64)})
    assert eval_row(FuncCall("isnan", (Variable("x"),)), ctx)[0] == np.False_
    assert eval_row(FuncCall("nonan", (Variable("x"),)), ctx)[0] == np.inf


def test_sqr_composes_inside_expression():
    ctx = RowContext(data={"x": np.array([2.0, -3.0], dtype=np.float64)})
    node = FuncCall("if", (FuncCall("isnan", (Variable("x"),)), Number(0), FuncCall("sqr", (Variable("x"),))))
    result = eval_row(node, ctx)
    np.testing.assert_array_equal(result, np.array([4.0, 9.0], dtype=np.float64))
