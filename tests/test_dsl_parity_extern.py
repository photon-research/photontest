"""Focused tests for Extern semantics in the DSL evaluator and library resolver."""

from __future__ import annotations

import numpy as np
import pytest

from photontest.expr_eval import ExpressionError, RowContext, eval_row
from photontest.expr_parser import parse_expression
from photontest.engine.library import resolve_library


def _extern_mats() -> dict[str, np.ndarray]:
    c = np.array(
        [
            [9.0, 10.0, 11.0],
            [8.0, 15.0, 10.0],
            [7.0, 12.0, 9.0],
        ],
        dtype=np.float64,
    )
    o = c - 0.5
    h = c + 0.5
    l = c - 1.0
    v = np.array(
        [
            [100.0, 200.0, 300.0],
            [110.0, 210.0, 290.0],
            [120.0, 220.0, 280.0],
        ],
        dtype=np.float64,
    )
    return {"O": o, "H": h, "L": l, "C": c, "V": v}


def test_eval_row_extern_uses_single_symbol_context_before_broadcast():
    mats = _extern_mats()
    expr = parse_expression("Extern(BTCUSDT, C > C[1])")
    ctx = RowContext(
        data={key: value[2] for key, value in mats.items()},
        bar=2,
        all_data=mats,
        symbols=["ETHUSDT", "BTCUSDT", "SOLUSDT"],
    )

    result = eval_row(expr, ctx)
    expected = np.array([False, False, False], dtype=bool)
    np.testing.assert_array_equal(result, expected)


def test_eval_row_extern_missing_symbol_returns_nan_vector():
    mats = _extern_mats()
    expr = parse_expression("Extern(MISSING, C)")
    ctx = RowContext(
        data={key: value[1] for key, value in mats.items()},
        bar=1,
        all_data=mats,
        symbols=["ETHUSDT", "BTCUSDT", "SOLUSDT"],
    )

    result = eval_row(expr, ctx)
    assert result.shape == (3,)
    assert np.isnan(result).all()


def test_eval_row_extern_nested_is_rejected():
    mats = _extern_mats()
    expr = parse_expression("Extern(BTCUSDT, Extern(ETHUSDT, C))")
    ctx = RowContext(
        data={key: value[1] for key, value in mats.items()},
        bar=1,
        all_data=mats,
        symbols=["ETHUSDT", "BTCUSDT", "SOLUSDT"],
    )

    with pytest.raises(ExpressionError, match="Nested Extern"):
        eval_row(expr, ctx)


def test_eval_row_extern_cross_section_agg_is_rejected():
    mats = _extern_mats()
    expr = parse_expression("Extern(BTCUSDT, #rank(C))")
    ctx = RowContext(
        data={key: value[1] for key, value in mats.items()},
        bar=1,
        all_data=mats,
        symbols=["ETHUSDT", "BTCUSDT", "SOLUSDT"],
    )

    with pytest.raises(ExpressionError, match="Cross-aggregation"):
        eval_row(expr, ctx)


def test_resolve_library_extern_bool_preserves_bool_dtype_and_broadcasts():
    mats = _extern_mats()
    out = resolve_library(
        {"btc_up": "Extern(BTCUSDT, C > C[1])"},
        mats,
        symbols=["ETHUSDT", "BTCUSDT", "SOLUSDT"],
    )

    # The first bar compares with a missing C[1], so it is missing (native w3_expr/cmp_nan).
    expected = np.array(
        [
            [np.nan, np.nan, np.nan],
            [True, True, True],
            [False, False, False],
        ],
    )
    np.testing.assert_array_equal(out["btc_up"], expected)
