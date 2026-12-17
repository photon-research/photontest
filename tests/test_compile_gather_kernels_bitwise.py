"""Compiled compile-phase gathers and boolify write the same bytes as the former NumPy code."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine import compiler
from photontest.engine.strategy_clock import ClockRows


def _boolify_reference(arr):
    if arr.dtype == bool:
        return arr
    a = np.asarray(arr, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        a = np.where(np.isfinite(a), a, 0.0)
    return np.asarray(a, dtype=bool)


def _values(rng, shape, dtype):
    x = rng.normal(size=shape) * 3
    x[rng.random(shape) < 0.15] = 0.0
    x[rng.random(shape) < 0.05] = -0.0
    if np.dtype(dtype).kind == "f":
        x[rng.random(shape) < 0.1] = np.nan
        x[rng.random(shape) < 0.05] = np.inf
        x[rng.random(shape) < 0.05] = -np.inf
        return x.astype(dtype)
    if np.dtype(dtype) == np.bool_:
        return x > 0
    return np.round(x * 1e6).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.int32, np.uint8, np.float16])
@pytest.mark.parametrize("layout", ["C", "F", "strided", "1d"])
def test_boolify_matches_reference(dtype, layout):
    rng = np.random.default_rng(3)
    base = _values(rng, (37, 23), dtype)
    arr = {"C": base, "F": np.asfortranarray(base), "strided": base[::2, ::3], "1d": base.ravel()}[layout]
    got, want = compiler._boolify_matrix(arr), _boolify_reference(arr)
    assert got.dtype == want.dtype == np.bool_
    assert got.shape == want.shape
    assert got.flags.c_contiguous == want.flags.c_contiguous
    assert got.flags.f_contiguous == want.flags.f_contiguous
    assert np.array_equal(got, want)


def _clock(rng, d, n, dtype):
    events = int(rng.integers(1, d + 1))
    values = _values(rng, (events, n), dtype)
    bar_to_row = np.sort(rng.integers(0, events, d)).astype(np.int64)
    return ClockRows(values=values, bar_to_row=bar_to_row)


def _sources(rng, d, n):
    rows = rng.integers(-1, d, (d, n)).astype(np.int64)
    rows[rng.random((d, n)) < 0.2] = -1
    return rows


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.bool_])
def test_scheduled_row_block_clock_rows_matches_reference(dtype):
    rng = np.random.default_rng(11)
    d, n = 41, 9
    clock = _clock(rng, d, n, dtype)
    sources = _sources(rng, d, n)
    for fill in (np.nan, 0.0, -1, 2.5):
        got = np.full((d, n), 123.0)
        want = got.copy()
        block = slice(5, 33) if fill != 0.0 else slice(None)  # callers also pass open-ended blocks
        compiler._gather_scheduled_row_block(clock, sources, fill, got, block)
        rows, target = sources[block], want[block]
        np.copyto(target, fill, casting="unsafe")
        valid = rows >= 0
        columns = np.broadcast_to(np.arange(n), rows.shape)
        target[valid] = clock[rows[valid], columns[valid]]
        assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("kind", ["clock_f64", "clock_f32", "clock_bool", "f64", "f32", "bool", "i64"])
def test_gather_symbol_rows_matches_reference(kind):
    rng = np.random.default_rng(5)
    d, n = 41, 9
    if kind.startswith("clock"):
        matrix = _clock(rng, d, n, {"clock_f64": np.float64, "clock_f32": np.float32, "clock_bool": np.bool_}[kind])
    else:
        matrix = _values(rng, (d, n), {"f64": np.float64, "f32": np.float32, "bool": np.bool_, "i64": np.int64}[kind])
    sources = _sources(rng, d, n)
    got = np.full((d, n), 7.0)
    want = got.copy()
    for block in (slice(3, 40), slice(None, 20), slice(None)):
        compiler._gather_symbol_rows(matrix, sources, got, block)
        rows, target = sources[block], want[block]
        target[...] = np.nan
        valid = rows >= 0
        columns = np.broadcast_to(np.arange(n), rows.shape)
        target[valid] = matrix[rows[valid], columns[valid]]
        assert got.tobytes() == want.tobytes()


def test_clock_gather_out_of_range_raises():
    rng = np.random.default_rng(1)
    clock = _clock(rng, 10, 3, np.float64)
    sources = np.full((10, 3), 10, dtype=np.int64)
    with pytest.raises(IndexError):
        compiler._gather_symbol_rows(clock, sources, np.empty((10, 3)), slice(0, 10))
