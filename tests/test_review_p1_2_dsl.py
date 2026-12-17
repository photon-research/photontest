"""Review batch P1-2: the expression evaluators agree (DSL-00/01/02/04/05/08/12)."""
import warnings

import numpy as np
import pytest

from photontest.engine.compiler import compile_static
from photontest.engine.library import eval_vectorized_static_ast
from photontest.expr_analysis import collect_indicator_requests
from photontest.expr_eval import (
    BarContext,
    ExpressionError,
    RowContext,
    eval_row,
    eval_scalar,
)
from photontest.expr_parser import Number, Variable, parse_expression
from photontest.vars_substitute import substitute_vars

C = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])


def _row_ctx(k_row):
    return RowContext(data={"C": C[3], "k": np.asarray(k_row, dtype=float)}, bar=3, all_data={"C": C})


def test_per_symbol_offset_uses_each_symbols_count():
    # DSL-00: symbol B's k=2 used to be ignored (symbol A's k=0 applied to both, giving 40).
    # Each symbol reads its own count, truncated like int(), as the compiled kernel does.
    for k_row in ([0.0, 2.0], [2.0, 0.0], [0.0, 2.9], [3.0, 1.0]):
        out = eval_row(parse_expression("C[k]"), _row_ctx(k_row))
        scalar = [eval_scalar(parse_expression("C[k]"),
                              BarContext(data={"C": C[3, j], "k": k}, data_arrays={"C": C[:, j]}, bar=3))
                  for j, k in enumerate(k_row)]
        assert out.tolist() == scalar == [C[3 - int(k), j] for j, k in enumerate(k_row)]
    # a nested inner expression reads the shifted bar per symbol too
    assert eval_row(parse_expression("(C * 2)[k]"), _row_ctx([0.0, 2.0])).tolist() == [8.0, 40.0]
    with pytest.raises(ExpressionError, match="negative"):
        eval_row(parse_expression("C[k]"), _row_ctx([0.0, -1.0]))
    # the full-matrix paths agree bar by bar, out-of-range bars read NaN
    K = np.array([[0.0, 2.0]] * 4)
    expected = [[1.0, np.nan], [2.0, np.nan], [3.0, 10.0], [4.0, 20.0]]
    for compile_ in (compile_static, eval_vectorized_static_ast):
        assert np.allclose(compile_(parse_expression("C[k]"), {"C": C, "k": K}), expected, equal_nan=True)
    with pytest.raises(ExpressionError, match="negative"):
        eval_vectorized_static_ast(parse_expression("C[k]"), {"C": C, "k": np.array([[0.0, -1.0]] * 4)})


def test_row_constant_offset_still_works():
    assert eval_row(parse_expression("C[k]"), _row_ctx([2.0, 2.0])).tolist() == [2.0, 20.0]
    K = np.full((4, 2), 1.0)
    out = compile_static(parse_expression("C - C[k]"), {"C": C, "k": K})
    assert np.allclose(out[1:], [[1.0, 10.0]] * 3)


def test_nan_offset_gives_nan_not_crash():
    # DSL-05: a NaN count (C[Lookback] on a gap) is NaN for that symbol, as on the scalar path.
    out = eval_row(parse_expression("C[k]"), _row_ctx([np.nan, 1.0]))
    assert np.isnan(out[0]) and out[1] == 30.0
    assert np.isnan(eval_row(parse_expression("C[k]"), _row_ctx([np.nan, np.nan]))).all()
    K = np.array([[np.nan, 1.0]] * 4)
    for compile_ in (compile_static, eval_vectorized_static_ast):
        out = compile_(parse_expression("C[k]"), {"C": C, "k": K})
        assert np.isnan(out[:, 0]).all() and np.isnan(out[0, 1]) and out[1:, 1].tolist() == [10.0, 20.0, 30.0]
    scalar = BarContext(data={"C": 4.0, "k": float("nan")}, data_arrays={"C": C[:, 0]}, bar=3)
    assert np.isnan(eval_scalar(parse_expression("C[k]"), scalar))


def test_analysis_does_not_request_close_roc_cci_for_other_series():
    # DSL-01: analysis no longer asks for close-based roc/cci for another series.
    requests = collect_indicator_requests(["ROC(O,5) > 0", "CCI(H,7) > 0"])
    assert 5 not in requests.get("roc", set())
    assert 7 not in requests.get("cci", set())


def test_vars_value_is_parenthesized():
    # DSL-02: `rng / C` with rng: H - L must divide the whole range.
    text = substitute_vars("rng / C > 0.02", {"rng": "H - L"})
    data = {"H": 12.0, "L": 10.0, "C": 50.0}
    assert text == "(H - L) / C > 0.02"
    assert bool(eval_scalar(parse_expression(text), BarContext(data=data)))
    # Single names and numbers stay bare so canonical rewrites such as MA(C,20) still match.
    assert substitute_vars("MA(C, len)", {"len": "20"}) == "MA(C, 20)"
    assert substitute_vars("sig > 0", {"sig": "ma_20"}) == "ma_20 > 0"


def _scalar(text, **data):
    return eval_scalar(parse_expression(text), BarContext(data=data))


def test_scalar_pow_negative_base_is_nan():
    # DSL-04: python's x ** y returned a complex number here.
    assert np.isnan(_scalar("pow(x, 0.5)", x=-8.0))
    assert np.isnan(_scalar("x ** 0.5", x=-8.0))
    assert _scalar("0 ** -1") == float("inf")
    assert _scalar("pow(2, 3)") == 8.0


def test_exp_overflow_is_inf():
    assert _scalar("exp(1000)") == float("inf")
    assert _scalar("exp(0)") == 1.0


def test_leading_dot_number_parses():
    # DSL-12
    assert parse_expression(".5") == Number(0.5)
    assert parse_expression("C > .5 * x") == parse_expression("C > 0.5 * x")


def test_double_slash_comment_warns():
    # DSL-08: `//` followed by a word parses as floor division; say so.
    parse_expression.cache_clear()
    with pytest.warns(UserWarning, match="floor division"):
        parse_expression("C > O // close")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parse_expression("BarNum // 5")
    assert parse_expression("x // 2") == parse_expression("x//2")
    assert isinstance(parse_expression("x"), Variable)
