"""Only route Offset trees whose completed TF outputs equal the row loop byte for byte."""

import numpy as np
import pandas as pd
import pytest

from photontest import tf_resolve
from photontest.engine import library
from photontest.engine.session import StepSession
from photontest.expr_ast import BinOp, Compare, Number, Offset, UnaryOp, Variable, ast_to_string
from photontest.expr_eval import eval_row
from photontest.expr_parser import parse_expression


CRYPTO_FORMULAS = (
    "(C > C[1])",
    "(C < C[1])",
    "(C > H[1])",
    "(C < (highest_h_30_avail[1] - (X * 0.5)))",
    "((A & (B <= -0.35)) & (~(A[1] & (B[1] <= -0.35))))",
    "A & (B <= -0.35) & (C > H[1]) & (C[1] > C[2]) & (X >= 0) & true",
)


def row_output(expression, matrices, dtype):
    shape = matrices["C"].shape
    out = np.empty(shape, dtype=dtype)
    for bar in range(shape[0]):
        # Completed TF's row path supplies the same own-bar index as matrix evaluation.
        out[bar] = eval_row(expression, library._make_row_context(
            {key: value[bar] for key, value in matrices.items()},
            all_data=matrices, bar=bar, dtype=np.dtype(dtype),
            symbols=None, rank_mode="default",
        ))
    return out


def assert_bytes(actual, expected, expression):
    assert actual.dtype == expected.dtype, ast_to_string(expression)
    assert actual.shape == expected.shape, ast_to_string(expression)
    assert actual.tobytes() == expected.tobytes(), ast_to_string(expression)


def assert_values_and_nan_positions(actual, expected, expression):
    # Numeric (non-predicate) trees already took the whole-matrix path before this change; which NaN
    # payload a SIMD loop propagates may differ from the row loop, everything else must match.
    assert actual.dtype == expected.dtype, ast_to_string(expression)
    nan = np.isnan(expected)
    assert np.array_equal(np.isnan(actual), nan), ast_to_string(expression)
    assert actual[~nan].tobytes() == expected[~nan].tobytes(), ast_to_string(expression)


def matrices_for(dtype, seed=4, layout="C"):
    rng = np.random.default_rng(seed)
    shape = (9, 5)
    edge = np.array([np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0, 1., -1., 0.35, -0.35], dtype=dtype)
    matrices = {}
    for name in ("C", "H", "X", "B", "highest_h_30_avail"):
        value = rng.normal(size=shape).astype(dtype)
        value.ravel()[rng.choice(value.size, edge.size, replace=False)] = edge
        matrices[name] = value
    matrices["A"] = rng.choice(np.array([0., -0., 1., np.nan], dtype=dtype), size=shape)
    for name, value in matrices.items():
        if layout == "strided":
            backing = np.empty((shape[0], shape[1] * 2), dtype=dtype)
            backing[:, ::2] = value
            matrices[name] = backing[:, ::2]
        else:
            matrices[name] = np.array(value, order=layout)
    return matrices


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_crypto_formulas_use_matrix_path_and_match_row_bytes(monkeypatch, dtype):
    matrices = matrices_for(dtype)
    dates = pd.date_range("2026-01-01", periods=9, freq="h")
    symbols = list("ABCDE")
    panel = pd.DataFrame(
        {key: np.full(9 * len(symbols), 10.) for key in ("O", "H", "L", "C", "V")},
        index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]),
    )
    expressions = {str(i): parse_expression(source) for i, source in enumerate(CRYPTO_FORMULAS)}
    attempted = []
    original = library.eval_vectorized_static_ast

    def observe(expression, *args, **kwargs):
        matrix = original(expression, *args, **kwargs)
        if matrix is not None:
            attempted.append(expression)
        return matrix

    monkeypatch.setattr(library, "eval_vectorized_static_ast", observe)
    with np.errstate(all="ignore"):
        actual = tf_resolve.evaluate_tf_expressions(
            panel, expressions, symbols, dtype=dtype, strict=True, extra_matrices=matrices,
        )
        assert attempted == list(expressions.values())
        for key, expression in expressions.items():
            assert_bytes(actual[key], row_output(expression, matrices, dtype), expression)


def random_tree(rng, depth, *, numeric=False):
    if depth == 0 or rng.random() < 0.25:
        if rng.random() < 0.65:
            return Variable(str(rng.choice(["C", "h", "X", "A", "B"])))
        return Number(float(rng.choice([np.nan, np.inf, -np.inf, 0., -0., 1., -1., 0.5, -0.35])))
    kind = int(rng.integers(3 if numeric else 6))
    if kind == 0:
        return Offset(random_tree(rng, depth - 1, numeric=True), Number(float(rng.integers(4))))
    if kind == 1:
        return BinOp(str(rng.choice(["+", "-", "*", "/", "%"])),
                     random_tree(rng, depth - 1, numeric=True),
                     random_tree(rng, depth - 1, numeric=True))
    if kind == 2:
        return UnaryOp(str(rng.choice(["+", "-"])), random_tree(rng, depth - 1, numeric=True))
    if kind == 3:
        return Compare(str(rng.choice([">", "<", ">=", "<=", "==", "!="])),
                       random_tree(rng, depth - 1), random_tree(rng, depth - 1))
    if kind == 4:
        return BinOp(str(rng.choice(["&", "|"])), random_tree(rng, depth - 1),
                     Variable(str(rng.choice(["true", "false"]))) if rng.random() < 0.3
                     else random_tree(rng, depth - 1))
    return UnaryOp("~", random_tree(rng, depth - 1))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("seed", [13, 71, 904])
@pytest.mark.parametrize("layout", ["C", "F", "strided"])
def test_random_accepted_trees_match_row_bytes(dtype, seed, layout):
    rng = np.random.default_rng(seed)
    matrices = matrices_for(dtype, seed, layout)
    accepted = 0
    with np.errstate(all="ignore"):
        for case in range(80):
            # Every tree includes an Offset, even if its random subtree is just a leaf.
            expression = BinOp(str(rng.choice(["&", "|"])), random_tree(rng, 4),
                               Compare(">", Variable("C"), Offset(Variable("C"), Number(float(rng.integers(4))))))
            if case % 2 == 0:
                expression = Offset(random_tree(rng, 4, numeric=True), Number(float(rng.integers(4))))
            if not tf_resolve._matrix_offset_expression(expression, matrices, dtype):
                assert case % 2 == 0  # only unproven numeric outputs may be rejected
                continue
            accepted += 1
            actual = library.eval_vectorized_static_ast(expression, matrices, dtype=dtype)
            assert actual is not None
            # TF stores completed results in the configured dtype, regardless of bool intermediates.
            check = assert_values_and_nan_positions if case % 2 == 0 else assert_bytes
            check(np.asarray(actual, dtype=dtype), row_output(expression, matrices, dtype), expression)
    assert accepted >= 40


@pytest.mark.parametrize("source", [
    "(C > H)[1]", "(A & B)[1]", "(~A)[1]", "true[1]", "false[0]", "nan[1]", "inf[1]",
    "(C > H) + C[1]", "C[1] * (A | B)", "-(C > H) + C[1]", "C[1.5]", "C[-1]",
    "C[X]", "MA(C, 2) > C[1]", "#rank(C) > C[1]",
])
def test_unproven_trees_stay_on_row_path(source):
    matrices = matrices_for("float32")
    assert not tf_resolve._matrix_offset_expression(parse_expression(source), matrices, "float32")


@pytest.mark.parametrize("input_dtype", ["bool", "int64", "float64"])
def test_mismatched_matrix_dtype_stays_on_row_path(input_dtype):
    matrices = {"C": np.ones((5, 3), dtype=input_dtype)}
    assert not tf_resolve._matrix_offset_expression(parse_expression("C > C[1]"), matrices, "float32")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_arithmetic_on_boolean_intermediates_can_change_bytes(dtype):
    # A missing row widens the whole-matrix predicate to float64; other rows stay bool in eval_row.
    matrices = {"C": np.array([[np.nan], [1.], [np.nan], [1.]], dtype=dtype),
                "X": np.full((4, 1), 1e8, dtype=dtype)}
    # NumPy bool % bool returns integer zero for 1 % 0; float % float returns NaN.
    source = "(C > 0) % (C < 0)" if dtype == "float64" else "((C > 0) + X) - X"
    expression = parse_expression(source)
    with np.errstate(all="ignore"):
        vectorized = library.eval_vectorized_static_ast(expression, matrices, dtype=dtype)
        expected = row_output(expression, matrices, dtype)
    assert np.asarray(vectorized, dtype=dtype).tobytes() != expected.tobytes()
    assert not tf_resolve._matrix_offset_expression(expression, matrices, dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("width", [1, 3, 5, 8, 9])
def test_numeric_shifts_and_finite_literal_arithmetic_match_bytes(dtype, width):
    # Include distinct NaN payloads as well as their signs and signed zeros.
    bits = [0x7FC00001, 0xFFC00002] if dtype == "float32" else [0x7FF8000000000001, 0xFFF8000000000002]
    payloads = np.array(bits, dtype="uint32" if dtype == "float32" else "uint64").view(dtype)
    values = np.concatenate((payloads, np.array([0., -0., np.inf, -np.inf, 1., -1.], dtype=dtype)))
    matrices = {"C": np.resize(values, (7, width))}
    expressions = ["C[0]", "C[1]", "-C[3]", "+C[2]", "(C[1])[3]", "(nan + 1)[1]"]
    expressions += [source for op in ("+", "-", "*", "/", "%")
                    for source in (f"C[1] {op} 0.5", f"0.5 {op} C[1]")]
    with np.errstate(all="ignore"):
        for source in expressions:
            expression = parse_expression(source)
            assert tf_resolve._matrix_offset_expression(expression, matrices, dtype), source
            actual = library.eval_vectorized_static_ast(expression, matrices, dtype=dtype)
            assert_bytes(np.asarray(actual, dtype=dtype), row_output(expression, matrices, dtype), expression)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_ambiguous_numeric_nan_propagation_is_exact_under_a_predicate(dtype):
    matrices = {"C": np.full((4, 5), -np.nan, dtype=dtype),
                "H": np.full((4, 5), np.nan, dtype=dtype)}
    numeric = parse_expression("C[0] * H[0]")
    # Which NaN payload wins can depend on the SIMD loop and array shape; a predicate hides it.
    predicate = Compare(">", numeric, Number(0.))
    assert tf_resolve._matrix_offset_expression(predicate, matrices, dtype)
    actual = library.eval_vectorized_static_ast(predicate, matrices, dtype=dtype)
    assert_bytes(np.asarray(actual, dtype=dtype), row_output(predicate, matrices, dtype), predicate)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_new_matrix_keys_extend_and_follow_matrix_cache_retention(monkeypatch, dtype):
    import photontest.engine.window_cache as window_cache

    matrices = matrices_for(dtype)
    symbols = list("ABCDE")
    dates = pd.date_range("2026-01-01", periods=9, freq="h")
    expressions = {str(i): parse_expression(source) for i, source in enumerate(CRYPTO_FORMULAS)}

    def evaluate(rows, incremental):
        return tf_resolve.evaluate_tf_expressions(
            pd.DataFrame(
                {key: np.full(rows * len(symbols), 10.) for key in ("O", "H", "L", "C", "V")},
                index=pd.MultiIndex.from_product([dates[:rows], symbols], names=["date", "symbol"]),
            ), expressions, symbols, dtype=dtype, strict=True,
            extra_matrices={key: value[:rows] for key, value in matrices.items()},
            _session_cache_scope="rowvec", incremental=incremental,
        )

    monkeypatch.setattr(window_cache, "STORE_MIN_SECONDS_PER_GB", 0.)
    session = StepSession(lambda rows: evaluate(rows, True), reuse_preparation=True)
    for rows in (6, 7, 9):
        session.advance(rows)
        expected = evaluate(rows, False)
        for key, expression in expressions.items():
            assert_bytes(session.result[key], expected[key], expression)
    assert set(session._expression_cache.report["extended"]) == set(expressions)
    assert session._expression_cache.report["fallbacks"] == {}

    monkeypatch.setattr(window_cache, "STORE_MIN_SECONDS_PER_GB", 1e15)
    session = StepSession(lambda rows: evaluate(rows, True), reuse_preparation=True)
    session.advance(6)
    (entry,) = session._expression_cache._entries.values()
    assert not entry.outputs
    ordinary = StepSession(lambda rows: evaluate(rows, False), reuse_preparation=True)
    ordinary.advance(6)
    assert not ordinary._expression_cache._entries
