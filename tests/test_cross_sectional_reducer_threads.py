"""Matrix reducers preserve their values without changing other threads' warnings."""
from concurrent.futures import ThreadPoolExecutor
import threading
import warnings

import numpy as np
import pytest

from photontest.engine.library import _eval_cross_sectional_2d, eval_vectorized_static_ast
from photontest.expr_parser import parse_expression


REDUCERS = {"avg": np.nanmean, "sum": np.nansum, "count": None,
            "std": np.nanstd, "median": np.nanmedian,
            "highest": np.nanmax, "lowest": np.nanmin}


def _old_reducer(op, values, mask):
    filt = np.isfinite(values) if mask is None else np.asarray(mask, dtype=bool) & np.isfinite(values)
    x = np.where(filt, values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        raw = (np.isfinite(x).sum(axis=1, keepdims=True).astype(np.float64)
               if op == "count" else REDUCERS[op](x, axis=1, keepdims=True))
    raw = np.where(np.isfinite(x).any(axis=1, keepdims=True), raw, np.nan)
    return np.broadcast_to(raw, values.shape).copy()


# Every dtype and memory order runs inside one test (224 separate tests until 2026-12-18, same checks).
@pytest.mark.parametrize("op", REDUCERS)
@pytest.mark.parametrize("shape", [(6, 8), (0, 8), (3, 0), (0, 0)])
@pytest.mark.parametrize("filtered", [False, True])
def test_reducers_are_bit_identical_to_previous_implementation(op, shape, filtered):
    for dtype in (np.float32, np.float64):
        for order in ("C", "F"):
            values = np.array([[np.nan] * 8, [1., np.nan, 3., -0., np.nan, 5., np.nan, 9.],
                               [0., -0., 1e-15, 1e15, 0., 0., 0., 0.],
                               [np.inf, -np.inf, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                               [4., 4., np.nan, 4., 1., 0., 0., 0.],
                               [1e16, 1., -1e16, 3., 0., 0., 0., 0.]],
                              dtype=dtype, order=order)[:shape[0], :shape[1]]
            mask = (np.array(np.arange(values.size).reshape(values.shape) % 3 != 0, order=order)
                    if filtered else None)
            if shape[1] == 0 and op in {"highest", "lowest"}:
                with pytest.raises(ValueError):
                    _old_reducer(op, values, mask)
                with pytest.raises(ValueError):
                    _eval_cross_sectional_2d(op, values, mask)
                continue
            expected = _old_reducer(op, values, mask)
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                actual = _eval_cross_sectional_2d(op, values, mask)
            assert actual.dtype == expected.dtype and actual.shape == expected.shape, (dtype, order)
            assert actual.tobytes() == expected.tobytes(), (dtype, order)


def test_overlapping_reducer_does_not_suppress_arithmetic_warning(monkeypatch):
    started, release = threading.Event(), threading.Event()
    original = np.nanmean

    def paused_mean(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "nanmean", paused_mean)
    values = np.array([[np.nan, np.nan], [1., 2.]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with ThreadPoolExecutor(1) as pool:
            reducer = pool.submit(_eval_cross_sectional_2d, "avg", values, None)
            try:
                assert started.wait(5)
                with np.errstate(divide="warn"), pytest.raises(RuntimeWarning, match="divide by zero"):
                    eval_vectorized_static_ast(parse_expression("pow(C - 1, -1)"), {"C": np.ones((2, 2))})
            finally:
                release.set()
            np.testing.assert_array_equal(reducer.result(), [[np.nan, np.nan], [1.5, 1.5]])
