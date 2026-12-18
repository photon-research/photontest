"""The resumable Wilder RMA core: bit-identical full runs, and resuming from a captured state
reproduces the full run exactly."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.indicators_v2 import (
    RMA_STATE_SIZE,
    _wilder_rma_available_bars_col,
    _wilder_rma_col,
    rma_resume_2d,
)
from tests._reference_wilder_kernels import ref_wilder_rma_available_bars_col, ref_wilder_rma_col


def series(seed: int, length: int, missing: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(10, 3, length)
    x[rng.random(length) < missing] = np.nan
    if seed % 3 == 0:
        x[: rng.integers(0, max(1, length // 2))] = np.nan  # leading missing bars
    return x


# One test per series shape; the missing-share and period grid runs inside it (720 cases were separate tests until
# 2026-12-18, same checks).
@pytest.mark.parametrize("length", (1, 5, 40, 300))
@pytest.mark.parametrize("seed", range(12))
def test_full_runs_are_bit_identical_to_the_previous_kernels(seed, length):
    for missing in (0.0, 0.2, 0.7):
        x = series(seed, length, missing)
        for period in (1, 2, 3, 14, 60):
            case = f"missing={missing} period={period}"
            np.testing.assert_array_equal(_wilder_rma_col(x, period), ref_wilder_rma_col(x.copy(), period), case)
            np.testing.assert_array_equal(_wilder_rma_available_bars_col(x, period),
                                          ref_wilder_rma_available_bars_col(x.copy(), period), case)


def fresh(n: int) -> np.ndarray:
    states = np.zeros((n, RMA_STATE_SIZE))
    states[:, 3] = np.nan
    return states


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("period", [2, 5, 30])
@pytest.mark.parametrize("missing", [0.0, 0.3, 0.8])
def test_resuming_from_a_captured_state_equals_one_run(available, period, missing):
    rng = np.random.default_rng(period * 7 + int(missing * 10))
    x = np.column_stack([series(seed, 200, missing) for seed in range(6)])
    full = rma_resume_2d(x, period, available, fresh(6), -1, fresh(6))
    for split in (0, 1, period - 1, period, period + 1, 57, 199):
        states, captured = fresh(6), fresh(6)
        head = rma_resume_2d(x[: split + 1], period, available, states, split, captured)
        np.testing.assert_array_equal(captured, states)  # the state after the last row of the head
        tail = rma_resume_2d(x[split + 1:], period, available, captured.copy(), -1, fresh(6))
        np.testing.assert_array_equal(np.vstack([head, tail]), full)
    assert rng is not None


def test_a_capture_inside_the_slice_is_the_state_after_that_row():
    x = np.column_stack([series(1, 50, 0.2), series(2, 50, 0.0)])
    states, captured = fresh(2), fresh(2)
    rma_resume_2d(x, 4, False, states, 29, captured)
    head_states, head_captured = fresh(2), fresh(2)
    rma_resume_2d(x[:30], 4, False, head_states, -1, head_captured)
    np.testing.assert_array_equal(captured, head_states)


from photontest.indicators_v2 import (  # noqa: E402
    ADX_SMOOTHINGS, adx_2d, adx_rows, atr_2d, atr_realtest_2d, atr_rows, blank_first_finite, rma_states,
)
from tests._reference_wilder_kernels import ref_adx_2d, ref_atr_2d, ref_atr_realtest_2d  # noqa: E402
from tests.depth import seeds


def ohlc(seed: int, rows: int = 120, n: int = 5, missing: float = 0.1):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, (rows, n)), axis=0)
    high = close + rng.uniform(0, 2, (rows, n))
    low = close - rng.uniform(0, 2, (rows, n))
    gaps = rng.random((rows, n)) < missing
    gaps[: rng.integers(0, 15), 0] = True  # a late-starting symbol
    for array in (high, low, close):
        array[gaps] = np.nan
    return high, low, close


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("seed", seeds(6))
@pytest.mark.parametrize("missing", [0.0, 0.15])
def test_atr_and_adx_full_runs_are_bit_identical(dtype, seed, missing):
    H, L, C = ohlc(seed, missing=missing)
    for window in (1, 3, 14):
        np.testing.assert_array_equal(atr_2d(H, L, C, window, dtype), ref_atr_2d(H, L, C, window, dtype))
        np.testing.assert_array_equal(atr_realtest_2d(H, L, C, window, dtype), ref_atr_realtest_2d(H, L, C, window, dtype))
        for uab in (False, True):
            for seed_mode in (False, True):
                new = adx_2d(H, L, C, window, uab, seed_mode, dtype)
                old = ref_adx_2d(H, L, C, window, uab, seed_mode, dtype)
                for a, b in zip(new, old):
                    assert a.dtype == b.dtype
                    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("uab,seed_mode", [(False, False), (True, True), (True, False)])
def test_atr_and_adx_resume_from_a_split_equal_one_run(dtype, uab, seed_mode):
    H, L, C = ohlc(11, missing=0.12)
    n = C.shape[1]
    window = 9
    full_atr = atr_realtest_2d(H, L, C, window, dtype)
    full_adx = adx_2d(H, L, C, window, uab, seed_mode, dtype)
    for split in (0, 5, 8, 9, 10, 40, 118):
        # head: rows 0..split, capturing the state after row split
        states, captured, seen = rma_states(n), rma_states(n), np.zeros(n, dtype=bool)
        head = atr_rows(H[: split + 1], L[: split + 1], C[: split + 1], window, dtype,
                        np.full(n, np.nan), states, split, captured)
        blank_first_finite(head, seen)
        tail = atr_rows(H[split + 1:], L[split + 1:], C[split + 1:], window, dtype, C[split], captured)
        blank_first_finite(tail, seen)
        np.testing.assert_array_equal(np.vstack([head, tail]), full_atr)

        none = np.full(n, np.nan)
        astates = {k: rma_states(n) for k in ADX_SMOOTHINGS}
        acaptured = {k: rma_states(n) for k in ADX_SMOOTHINGS}
        head = adx_rows(H[: split + 1], L[: split + 1], C[: split + 1], window, uab, seed_mode, dtype,
                        {"H": none, "L": none, "C": none}, astates, split, acaptured)
        tail = adx_rows(H[split + 1:], L[split + 1:], C[split + 1:], window, uab, seed_mode, dtype,
                        {"H": H[split], "L": L[split], "C": C[split]}, acaptured)
        for whole, a, b in zip(full_adx, head, tail):
            np.testing.assert_array_equal(np.vstack([a, b]), whole)
