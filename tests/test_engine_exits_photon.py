from __future__ import annotations

import numpy as np

from photontest.engine.compiler import flatten_expr
from photontest.engine.exits import eval_flatexpr_scalar, truthy
from photontest.expr_parser import parse_expression


def _stack(*mats):
    return np.stack(mats, axis=0)


def _eval(flat, *, bar: int, j: int, matrix_stack, bars_held: int = 0, fill_price: float = 0.0) -> float:
    return float(
        eval_flatexpr_scalar(
            flat.node_ops,
            flat.node_values,
            flat.node_children,
            flat.node_matrix_ids,
            bar,
            j,
            bars_held,
            fill_price,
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


def test_truthy_nan_is_false():
    assert truthy(np.nan) is False
    assert truthy(0.0) is False
    assert truthy(1.0) is True


def test_eval_flatexpr_lookup_returns_correct_value():
    c = np.asarray([[10.0], [20.0], [30.0], [40.0]], dtype=np.float64)
    flat = flatten_expr(parse_expression("C"), {"C": 0})
    out = _eval(flat, bar=2, j=0, matrix_stack=_stack(c))
    assert out == 30.0


def test_eval_flatexpr_lookup_offset_uses_bar_minus_offset():
    c = np.asarray([[10.0], [20.0], [30.0], [40.0]], dtype=np.float64)
    flat = flatten_expr(parse_expression("C[1]"), {"C": 0})
    out = _eval(flat, bar=3, j=0, matrix_stack=_stack(c))
    assert out == 30.0


def test_eval_flatexpr_runtime_vars_bars_held_and_fill_price():
    flat_bh = flatten_expr(parse_expression("bars_held"), {"C": 0})
    out_bh = _eval(flat_bh, bar=0, j=0, matrix_stack=_stack(np.zeros((1, 1), dtype=np.float64)), bars_held=7, fill_price=0.0)
    assert out_bh == 7.0
    flat_fp = flatten_expr(parse_expression("fill_price"), {"C": 0})
    out_fp = _eval(flat_fp, bar=0, j=0, matrix_stack=_stack(np.zeros((1, 1), dtype=np.float64)), bars_held=0, fill_price=123.45)
    assert out_fp == 123.45


def test_eval_flatexpr_power_operator_uses_runtime_inputs():
    flat = flatten_expr(parse_expression("bars_held ** 2"), {"C": 0})
    out = _eval(flat, bar=0, j=0, matrix_stack=_stack(np.zeros((1, 1), dtype=np.float64)), bars_held=4)
    assert out == 16.0


def test_eval_flatexpr_floor_division_operator_uses_runtime_inputs():
    flat = flatten_expr(parse_expression("bars_held // 2"), {"C": 0})
    out = _eval(flat, bar=0, j=0, matrix_stack=_stack(np.zeros((1, 1), dtype=np.float64)), bars_held=5)
    assert out == 2.0


def test_eval_flatexpr_runtime_var_core_pnl():
    flat = flatten_expr(parse_expression("core_pnl"), {"C": 0})
    out = float(
        eval_flatexpr_scalar(
            flat.node_ops,
            flat.node_values,
            flat.node_children,
            flat.node_matrix_ids,
            0,
            0,
            0,
            0.0,
            _stack(np.zeros((1, 1), dtype=np.float64)),
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            0.0,
            0.0,
            42.0,
        )
    )
    assert out == 42.0
