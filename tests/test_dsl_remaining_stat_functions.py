from __future__ import annotations

import numpy as np
import pytest

from photontest.expr_ast import FuncCall, Number, Variable
from photontest.expr_eval import BarContext, RowContext, eval_row, eval_scalar


def test_cdf_vec():
    ctx = RowContext(data={"x": np.array([0.0], dtype=np.float64)})
    result = eval_row(FuncCall("cdf", (Variable("x"),)), ctx)
    assert result[0] == pytest.approx(0.5)


def test_icdf_vec():
    ctx = RowContext(data={"x": np.array([0.5], dtype=np.float64)})
    result = eval_row(FuncCall("icdf", (Variable("x"),)), ctx)
    assert result[0] == pytest.approx(0.0)


def test_minn_vec():
    ctx = RowContext(
        data={
            "a": np.array([5.0, 9.0], dtype=np.float64),
            "b": np.array([1.0, 4.0], dtype=np.float64),
            "c": np.array([3.0, 7.0], dtype=np.float64),
        }
    )
    result = eval_row(FuncCall("minn", (Number(2), Variable("a"), Variable("b"), Variable("c"))), ctx)
    np.testing.assert_allclose(result, np.array([3.0, 7.0], dtype=np.float64))


def test_cdf_scalar():
    assert eval_scalar(FuncCall("cdf", (Number(0.0),)), BarContext(data={})) == pytest.approx(0.5)


def test_icdf_scalar():
    assert eval_scalar(FuncCall("icdf", (Number(0.5),)), BarContext(data={})) == pytest.approx(0.0)


def test_minn_scalar():
    result = eval_scalar(FuncCall("minn", (Number(2), Number(5), Number(1), Number(3))), BarContext(data={}))
    assert result == pytest.approx(3.0)