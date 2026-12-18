"""Frozen pre-fusion NumPy operators are the dtype and bit-value oracle."""
from typing import Any, Callable

import numpy as np
import pytest

from photontest import expr_eval as ev
from photontest.expr_eval import CMP_EQ, CMP_GE, CMP_LE

def old_vec_and(a: Any, b: Any) -> Any:
    a, b = np.asarray(a), np.asarray(b)
    missing = np.isnan(a) | ((a != 0.0) & np.isnan(b))
    result = np.logical_and(a, b)
    return np.where(missing, np.nan, result) if np.any(missing) else result

def old_vec_or(a: Any, b: Any) -> Any:
    a, b = np.asarray(a), np.asarray(b)
    missing = np.isnan(a) | ((a == 0.0) & np.isnan(b))
    result = np.logical_or(a, b)
    return np.where(missing, np.nan, result) if np.any(missing) else result

def old_vec_divide(a: Any, b: Any) -> Any:
    """divide_values over arrays, keeping NumPy's result dtype."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.divide(a, b)
    zero = np.asarray(b) == 0
    return np.where(zero, np.zeros((), dtype=np.result_type(out)), out) if np.any(zero) else out

def old__vec_compare(fn: Callable, code: int) -> Callable:
    """compare_values over arrays; plain NumPy where no side is missing or infinite."""
    infinite_result = code in (CMP_EQ, CMP_GE, CMP_LE)

    def compare(a: Any, b: Any) -> Any:
        result = fn(a, b)
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf" or "f" not in a.dtype.kind + b.dtype.kind:
            return result
        infinite = np.isinf(a) | np.isinf(b)
        if np.any(infinite):
            result = np.where(infinite, infinite_result, result)
        missing = np.isnan(a) | np.isnan(b)
        return np.where(missing, np.nan, result) if np.any(missing) else result

    return compare

OPS = [
    ("and", old_vec_and, ev.vec_and),
    ("or", old_vec_or, ev.vec_or),
    ("divide", old_vec_divide, ev.vec_divide),
] + [(op, old__vec_compare(fn, code), ev._VEC_COMPOPS[op]) for op, fn, code in [
    (">", np.greater, ev.CMP_GT), ("<", np.less, ev.CMP_LT),
    (">=", np.greater_equal, ev.CMP_GE), ("<=", np.less_equal, ev.CMP_LE),
    ("==", np.equal, ev.CMP_EQ), ("!=", np.not_equal, ev.CMP_NE),
]]


def assert_identical(old, new, a, b):
    with np.errstate(all="ignore"):
        expected, actual = np.asarray(old(a, b)), np.asarray(new(a, b))
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.flags.c_contiguous == expected.flags.c_contiguous
    assert actual.flags.f_contiguous == expected.flags.f_contiguous
    np.testing.assert_array_equal(actual, expected)
    # NaN payloads are not specified; every other bit, including signed zero, is.
    if actual.dtype.kind == "f":
        valid = ~np.isnan(expected)
        assert actual[valid].tobytes() == expected[valid].tobytes()


DTYPES = [np.bool_, np.float32, np.float64]


# Every dtype pair runs inside one test per operator and case (405 separate tests until 2026-12-18, same checks).
@pytest.mark.parametrize("name,old,new", OPS, ids=[op[0] for op in OPS])
@pytest.mark.parametrize("case", ["finite", "special", "ties", "suppressed", "infinite"])
def test_random_matrices(name, old, new, case):
    rng = np.random.default_rng(381)
    a, b = rng.normal(size=(2, 19, 23))
    if case == "special":
        # Include every ordered pair in the CMP-05 truth table.
        values = np.array([np.nan, np.inf, -np.inf, 0., -0., 1., -2.])
        a.flat[:49] = np.repeat(values, 7)
        b.flat[:49] = np.tile(values, 7)
    elif case == "ties":
        b = a.copy()
        a.flat[:4] = b.flat[:4] = [0., -0., np.finfo(np.float32).tiny, np.finfo(np.float32).max]
    elif case == "suppressed":
        a[:] = 0. if name == "and" else 1.
        b[:] = np.nan
    elif case == "infinite":
        a.flat[:3] = [np.inf, -np.inf, np.inf]
        b.flat[:3] = [-np.inf, np.inf, 1.]
    for left_dtype in DTYPES:
        for right_dtype in DTYPES:
            assert_identical(old, new, a.astype(left_dtype), b.astype(right_dtype))


LAYOUTS = ["fortran", "mixed", "strided", "reversed", "readonly", "constant_left", "constant_right", "constant_c_left",
           "constant_c_right", "constant_both", "empty_rows", "empty_columns"]


# Every layout runs inside one test per operator (108 separate tests until 2026-12-18, same checks).
@pytest.mark.parametrize("name,old,new", OPS, ids=[op[0] for op in OPS])
def test_matrix_layouts(name, old, new):
    for layout in LAYOUTS:
        assert_identical(old, new, *layout_pair(layout))


def layout_pair(layout):
    a = np.arange(120., dtype=np.float64).reshape(10, 12) - 40.
    b = a.copy()
    b.flat[::7] = np.nan
    if layout == "fortran":
        a, b = np.asfortranarray(a), np.asfortranarray(b)
    elif layout == "mixed":
        a = np.asfortranarray(a)
    elif layout == "strided":
        a, b = a[::2, ::2], b[::2, ::2]
    elif layout == "reversed":
        a, b = a[::-1, ::-1], b[::-1, ::-1]
    elif layout == "readonly":
        a.flags.writeable = b.flags.writeable = False
    elif layout == "constant_left":
        a, b = np.broadcast_to(0., b.shape), np.asfortranarray(b)
    elif layout == "constant_right":
        a, b = np.asfortranarray(a), np.broadcast_to(np.nan, a.shape)
    elif layout == "constant_c_left":
        a = np.broadcast_to(0., b.shape)
    elif layout == "constant_c_right":
        b = np.broadcast_to(np.nan, a.shape)
    elif layout == "constant_both":
        a, b = np.broadcast_to(0., a.shape), np.broadcast_to(np.nan, b.shape)
    elif layout == "empty_rows":
        a, b = a[:0], b[:0]
    elif layout == "empty_columns":
        a, b = a[:, :0], b[:, :0]
    return a, b


@pytest.mark.parametrize("name,old,new", OPS, ids=[op[0] for op in OPS])
@pytest.mark.parametrize("scalar", [0., -0., 1., np.nan, np.inf, np.float32(1.5), True])
def test_scalar_broadcast_and_rows(name, old, new, scalar):
    a = np.array([[0., 1., np.nan], [np.inf, -2., -0.]], dtype=np.float32)
    for left, right in [(a, scalar), (scalar, a), (a[0], scalar), (scalar, a[0]),
                        (np.asarray(scalar), np.asarray(1.)), (a, a[:1]), (a[:, :1], a)]:
        assert_identical(old, new, left, right)


@pytest.mark.parametrize("name,old,new", OPS, ids=[op[0] for op in OPS])
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float16, np.complex128, ">f8"])
def test_other_dtypes(name, old, new, dtype):
    if dtype == np.complex128 and name in ("and", "or"):
        # Existing logical NumPy path supports complex truth and missing values.
        a = np.array([[0j, 1j], [complex(np.nan, 0), 2j]])
    else:
        a = np.array([[0, 1], [-2, 3]], dtype=dtype)
    assert_identical(old, new, a, a.copy())


@pytest.mark.parametrize("op", [">", "<", ">=", "<=", "==", "!="])
def test_object_comparison(op):
    old = next(old for name, old, _ in OPS if name == op)
    a = np.array([["a", "b"]], dtype=object)
    assert_identical(old, ev._VEC_COMPOPS[op], a, a[:, ::-1])


@pytest.mark.parametrize("name,old,new", OPS, ids=[op[0] for op in OPS])
def test_matrix_path_does_not_scan_numpy_masks(name, old, new, monkeypatch):
    a = np.array([[0., 1., np.nan], [np.inf, -2., -0.]])
    b = a.copy()
    new(a, b)  # compile before patching NumPy

    def reject_mask_scan(*args, **kwargs):
        pytest.fail("matrix operator still scans a NumPy mask")

    with monkeypatch.context() as patch:
        patch.setattr(np, "any", reject_mask_scan)
        new(a, b)


@pytest.mark.parametrize("name,old,new", OPS, ids=[op[0] for op in OPS])
@pytest.mark.parametrize("dtype,bits", [(np.float32, np.uint32), (np.float64, np.uint64)])
def test_random_float_bits(name, old, new, dtype, bits):
    rng = np.random.default_rng(137)
    a, b = rng.integers(0, np.iinfo(bits).max, size=(2, 19, 23), dtype=bits).view(dtype)
    tiny = np.nextafter(dtype(0), dtype(1))
    a.flat[:8] = [tiny, -tiny, np.finfo(dtype).max, np.finfo(dtype).tiny, 0., -0., np.inf, np.nan]
    b.flat[:8] = [2., 2., tiny, np.finfo(dtype).max, -2., 2., 0., -0.]
    assert_identical(old, new, a, b)
