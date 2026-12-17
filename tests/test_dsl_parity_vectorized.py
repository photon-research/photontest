"""Focused tests for the library vectorized evaluation fast path.

These tests compare the new full-matrix evaluator against the existing bar-loop
path on vectorizable expressions so semantic drift is caught quickly.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.library import _ast_is_vectorizable, _eval_library_expr, eval_vectorized_static_ast
from photontest.expr_eval import ExpressionError
from photontest.expr_parser import parse_expression
from photontest.indicators_v2 import _rsi_wilder_2d


def _base_mats() -> dict[str, np.ndarray]:
    c = np.array(
        [
            [10.0, 20.0, 30.0],
            [11.0, np.nan, 29.0],
            [13.0, 18.0, np.nan],
            [12.0, 17.0, 28.0],
        ],
        dtype=np.float64,
    )
    v = np.array(
        [
            [100.0, 50.0, 75.0],
            [120.0, 0.0, 80.0],
            [130.0, 60.0, 0.0],
            [110.0, 40.0, 90.0],
        ],
        dtype=np.float64,
    )
    mats = {
        "C": c,
        "V": v,
        "rsi_2": _rsi_wilder_2d(c, 2, np.float64, use_available_bars=True),
        "BarNum": np.array(
            [
                [1.0, 1.0, 1.0],
                [2.0, 2.0, 2.0],
                [3.0, 3.0, 3.0],
                [4.0, 4.0, 4.0],
            ],
            dtype=np.float64,
        ),
    }
    return mats


def _assert_same(actual: np.ndarray, expected: np.ndarray) -> None:
    if actual.dtype == bool or expected.dtype == bool:
        np.testing.assert_array_equal(actual, expected)
        return
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("expression", ["1", "true", "Min(1)"])
def test_vectorized_literal_result_remains_writable(expression):
    result = eval_vectorized_static_ast(parse_expression(expression), _base_mats())
    assert result is not None
    assert result.shape == (4, 3)
    assert result.flags.writeable
    assert result.flags.c_contiguous
    before = result[0, 1]
    result[0, 0] = 0
    assert result[0, 1] == before


@pytest.mark.parametrize(
    "expr",
    [
        "C + V",
        "#avg(C)",
        "#sum(C)",
        "#count(C)",
        "#std(C)",
        "#median(C)",
        "#rank(C)",
        "#denserank(C)",
        "#highest(C)",
        "#lowest(C)",
        "#pctrank(C)",
        "#zscore(C)",
        "#percentile(C, true, 50)",
        "RSI(C, 2) / 100",
        "C[1] + V",
    ],
)
def test_vectorized_matches_bar_loop(expr):
    mats = _base_mats()
    ast = parse_expression(expr)

    fast = _eval_library_expr(
        expr,
        mats,
        symbols=["AAA", "BBB", "CCC"],
        rank_mode="realtest",
        pre_parsed=ast,
        dtype=np.float64,
    )
    slow = _eval_library_expr(
        expr,
        mats,
        symbols=["AAA", "BBB", "CCC"],
        rank_mode="realtest",
        pre_parsed=ast,
        allow_vectorized=False,
        dtype=np.float64,
    )

    _assert_same(fast, slow)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("C + V", True),
        ("RSI(C, 2)", True),
        ("#avg(C)", True),
        ("round(C, 2)", True),
        ("round(C, BarNum)", False),
        ("C[1] + V", True),
        ("Extern(BTCUSDT, C)", False),
        ("CountTrue(C > C[1], 3)", False),
        ("Bogus(C)", False),
        ("#bogus(C)", False),
    ],
)
def test_ast_vectorizable_detection(expr, expected):
    assert _ast_is_vectorizable(parse_expression(expr)) is expected


def test_ast_vectorizable_rejects_unknown_func_and_crossagg():
    assert _ast_is_vectorizable(parse_expression("UnknownFunc(C)")) is False
    assert _ast_is_vectorizable(parse_expression("#UnknownAgg(C)")) is False


def test_percentile_requires_constant_p_vectorized():
    with pytest.raises(ExpressionError, match="percentile p must be a constant"):
        _eval_library_expr(
            "#percentile(C, true, BarNum)",
            _base_mats(),
            symbols=["AAA", "BBB", "CCC"],
            rank_mode="default",
            dtype=np.float64,
        )


@pytest.mark.parametrize("expr", ["#avg(C)", "#sum(C)", "#std(C)", "#count(C)", "#rank(C)", "#denserank(C)", "#highest(C)", "#lowest(C)", "#pctrank(C)"])
def test_vectorized_all_nan_and_empty_filter_behavior(expr):
    mats = _base_mats()
    mats["C"] = np.array(
        [
            [np.nan, np.nan, np.nan],
            [10.0, 20.0, 30.0],
            [1.0, np.nan, 5.0],
        ],
        dtype=np.float64,
    )
    mats["is_in_universe"] = np.array(
        [
            [False, False, False],
            [False, False, False],
            [True, False, True],
        ],
        dtype=bool,
    )

    fast = _eval_library_expr(expr, mats, symbols=["AAA", "BBB", "CCC"], rank_mode="default", dtype=np.float64)
    slow = _eval_library_expr(
        expr,
        mats,
        symbols=["AAA", "BBB", "CCC"],
        rank_mode="default",
        allow_vectorized=False,
        dtype=np.float64,
    )

    _assert_same(fast, slow)


def test_percentile_p_must_be_constant_both_paths():
    expr = "#percentile(C, true, BarNum)"
    mats = _base_mats()

    with pytest.raises(ExpressionError, match="percentile p must be a constant"):
        _eval_library_expr(expr, mats, symbols=["AAA", "BBB", "CCC"], rank_mode="default", dtype=np.float64)

    with pytest.raises(ExpressionError, match="percentile p must be a constant"):
        _eval_library_expr(
            expr,
            mats,
            symbols=["AAA", "BBB", "CCC"],
            rank_mode="default",
            allow_vectorized=False,
            dtype=np.float64,
        )


def test_percentile_2arg_form_matches_3arg():
    """#percentile(C, 50) should equal #percentile(C, true, 50) — 2-arg form
    treats the second argument as the percentile value, not a filter.
    """
    mats = _base_mats()
    syms = ["AAA", "BBB", "CCC"]
    two_arg = _eval_library_expr(
        "#percentile(C, 50)",
        mats,
        symbols=syms,
        rank_mode="default",
        dtype=np.float64,
    )
    three_arg = _eval_library_expr(
        "#percentile(C, true, 50)",
        mats,
        symbols=syms,
        rank_mode="default",
        dtype=np.float64,
    )
    _assert_same(two_arg, three_arg)


def test_percentile_2arg_vectorized_matches_bar_loop():
    """Vectorized and bar-loop paths should agree for 2-arg #percentile."""
    mats = _base_mats()
    syms = ["AAA", "BBB", "CCC"]
    ast = parse_expression("#percentile(C, 75)")
    fast = _eval_library_expr("", mats, symbols=syms, rank_mode="default", pre_parsed=ast, dtype=np.float64)
    slow = _eval_library_expr("", mats, symbols=syms, rank_mode="default", pre_parsed=ast, allow_vectorized=False, dtype=np.float64)
    _assert_same(fast, slow)
