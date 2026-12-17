"""Frozen pre-F3b implementations: output and resumable-state identity."""
from __future__ import annotations

import functools
from typing import Tuple

import numba as nb
import numpy as np
import pytest

from photontest.indicators_v2 import ADX_SMOOTHINGS, RMA_STATE_SIZE, adx_2d, adx_rows, rma_states
from photontest.indicators_v2 import _percentrank_2d

@nb.njit(cache=True, nogil=True)
def _reference_rma_stream(x: np.ndarray, period: int, available: bool, state: np.ndarray,
                capture: int, captured: np.ndarray) -> np.ndarray:
    """Wilder RMA of ``x`` continuing from ``state`` (updated in place); the state after row
    ``capture`` (-1: none) is copied into ``captured``. The one implementation of both warmups:

    * ``available=False``: seed = mean of the first ``period`` non-NaN values, output starts there;
    * ``available=True``: RealTest available-bars warmup, the running mean until ``period`` values.

    After seeding RMA_t = (RMA_{t-1} * (p-1) + x_t) / p; a NaN input carries the previous value.
    """
    D = x.shape[0]
    out = np.empty(D, dtype=np.float64)
    out[:] = np.nan
    phase = state[0]
    total = state[1]
    count = state[2]
    prev = state[3]
    p_minus_1 = float(period - 1)
    p_f = float(period)
    for t in range(D):
        xv = x[t]
        if phase == 2.0:
            if np.isnan(xv):
                out[t] = prev
            else:
                prev = (prev * p_minus_1 + xv) / p_f
                out[t] = prev
        elif available:
            if not np.isnan(xv):
                total += xv
                count += 1.0
                phase = 1.0
            if count > 0.0:
                out[t] = total / count
                prev = out[t]
            if count >= p_f:
                phase = 2.0
        elif not np.isnan(xv):
            total += xv
            count += 1.0
            phase = 1.0
            if count == p_f:
                prev = total / p_f
                out[t] = prev
                phase = 2.0
        if t == capture:
            captured[0] = phase
            captured[1] = total
            captured[2] = count
            captured[3] = prev
    state[0] = phase
    state[1] = total
    state[2] = count
    state[3] = prev
    return out


@nb.njit(cache=True, nogil=True)
def _reference_rma_fresh_state() -> np.ndarray:
    state = np.zeros(RMA_STATE_SIZE, dtype=np.float64)
    state[3] = np.nan
    return state


@nb.njit(cache=True, nogil=True)
def _referencerma_resume_2d(x64: np.ndarray, period: int, available: bool, states: np.ndarray,
                  capture: int, captured: np.ndarray) -> np.ndarray:
    """``_reference_rma_stream`` per column of a (rows, N) float64 slice: ``states`` (N, 4) is the state
    before the slice and is updated in place; ``captured`` (N, 4) receives the state after row
    ``capture`` of the slice (-1: none). ``period > 1``."""
    rows, n = x64.shape
    out = np.empty((rows, n), dtype=np.float64)
    for j in range(n):
        out[:, j] = _reference_rma_stream(np.ascontiguousarray(x64[:, j]), period, available, states[j], capture, captured[j])
    return out


def _referencerma_states(n: int) -> np.ndarray:
    """Fresh resumable Wilder states for ``n`` columns (see ``_reference_rma_stream``)."""
    states = np.zeros((n, RMA_STATE_SIZE), dtype=np.float64)
    states[:, 3] = np.nan
    return states


def _reference_rma_rows(values: np.ndarray, period: int, available: bool, dtype, states: np.ndarray,
              capture: int, captured: np.ndarray) -> np.ndarray:
    """``rma_2d``/``wilder_rma_2d`` arithmetic on a slice that continues from ``states``: the input
    is cast to ``dtype`` and back to float64, the output to ``dtype``, as the full kernels do."""
    if period <= 1 or values.shape[0] == 0:
        return values.astype(dtype, copy=True)
    x64 = values.astype(dtype).astype(np.float64)
    return _referencerma_resume_2d(x64, period, available, states, capture, captured).astype(dtype)


def _referenceadx_rows(
    H, L, C, period: int, use_available_bars: bool, realtest_seed: bool, dtype,
    prev: dict[str, np.ndarray], states: dict[str, np.ndarray],
    capture: int = -1, captured: dict[str, np.ndarray] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ADX + DI+/DI- on rows of a slice. ``prev`` holds the bar before the slice ("H", "L", "C"
    (N,), NaN: none); ``states`` the four Wilder smoothings before it (``ADX_SMOOTHINGS``, updated
    in place), whose states after row ``capture`` go to ``captured``. With NaN ``prev`` and fresh
    states this is ``_referenceadx_2d``."""
    D, N = C.shape
    captured = {name: _referencerma_states(N) for name in ADX_SMOOTHINGS} if captured is None else captured
    prev_h = np.asarray(prev["H"], dtype=np.float64).reshape(1, N)
    prev_l = np.asarray(prev["L"], dtype=np.float64).reshape(1, N)
    # Each (D, N) intermediate is released after its last use (same arithmetic).
    prev_c = np.vstack(
        [np.asarray(prev["C"], dtype=np.float64).reshape(1, N), C[:-1, :].astype(np.float64)]
    )
    h64, l64 = H.astype(np.float64), L.astype(np.float64)
    high_low = h64 - l64
    tr_with_prev = np.maximum(
        high_low, np.maximum(np.abs(h64 - prev_c), np.abs(l64 - prev_c))
    )
    tr = (
        np.where(np.isfinite(prev_c), tr_with_prev, high_low)
        if realtest_seed
        else tr_with_prev
    )
    del prev_c, high_low, tr_with_prev
    atr_s = _reference_rma_rows(tr, period, use_available_bars, dtype, states["atr"], capture,
                      captured["atr"]).astype(np.float64)
    del tr
    up_move = np.vstack([h64[:1, :] - prev_h, h64[1:, :] - h64[:-1, :]])
    down_move = np.vstack([prev_l - l64[:1, :], l64[:-1, :] - l64[1:, :]])
    valid_current = np.isfinite(h64) & np.isfinite(l64)
    valid_movement = valid_current
    if realtest_seed:
        valid_previous = np.vstack(
            [np.isfinite(prev_h) & np.isfinite(prev_l), valid_current[:-1, :]]
        )
        valid_movement = valid_current & valid_previous
    plus_dm = np.full_like(h64, np.nan)
    minus_dm = np.full_like(h64, np.nan)
    del h64, l64
    plus_dm[valid_movement] = 0.0
    minus_dm[valid_movement] = 0.0
    plus_mask = valid_movement & (up_move > down_move) & (up_move > 0)
    minus_mask = valid_movement & (down_move > up_move) & (down_move > 0)
    plus_dm[plus_mask] = up_move[plus_mask]
    minus_dm[minus_mask] = down_move[minus_mask]
    del up_move, down_move, plus_mask, minus_mask
    pdm_s = _reference_rma_rows(plus_dm, period, use_available_bars, dtype, states["plus_dm"], capture,
                      captured["plus_dm"]).astype(np.float64)
    del plus_dm
    mdm_s = _reference_rma_rows(minus_dm, period, use_available_bars, dtype, states["minus_dm"], capture,
                      captured["minus_dm"]).astype(np.float64)
    del minus_dm
    with np.errstate(invalid="ignore", divide="ignore"):
        di_plus = 100.0 * (pdm_s / atr_s)
        di_minus = 100.0 * (mdm_s / atr_s)
        del pdm_s, mdm_s, atr_s
        dx = 100.0 * np.abs(di_plus - di_minus) / (di_plus + di_minus)
    adx = _reference_rma_rows(dx, period, use_available_bars, dtype, states["adx"], capture, captured["adx"])
    del dx
    return adx, di_plus.astype(dtype), di_minus.astype(dtype)


def _referenceadx_2d(
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    period: int,
    use_available_bars: bool = False,
    realtest_seed: bool = False,
    dtype=np.float32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ADX + DI+/DI- using Wilder smoothing. Returns (adx, di_plus, di_minus).
    Matches V1 _adx_2d exactly by default; RealTest available-bars warmup is opt-in."""
    N = C.shape[1]
    none = np.full(N, np.nan)
    return _referenceadx_rows(H, L, C, period, use_available_bars, realtest_seed, dtype,
                    {"H": none, "L": none, "C": none}, {name: _referencerma_states(N) for name in ADX_SMOOTHINGS})


def _reference_on_own_bars(kernel, *arrays: np.ndarray) -> np.ndarray:
    """Run a rolling ``kernel(*arrays)`` on each symbol's own bars, as rt_ma does.

    A row where any input is NaN is a missing bar for that symbol: it is
    skipped instead of blanking every window that spans it, and stays NaN in
    the output. Gap-free columns keep the kernel's union-calendar result.
    """
    present = np.logical_and.reduce([~np.isnan(a) for a in arrays])
    gappy = ~present.all(axis=0)
    if not gappy.any():
        return kernel(*arrays)
    full = kernel(*(a[:, ~gappy] for a in arrays))
    out = np.full(arrays[0].shape, np.nan, dtype=full.dtype)
    out[:, ~gappy] = full
    for j in np.flatnonzero(gappy):
        rows = np.flatnonzero(present[:, j])
        if rows.size:
            out[rows, j] = kernel(*(a[rows, j][:, None] for a in arrays))[:, 0]
    return out


def _reference_own_bars(inputs: int):
    """Decorate ``kernel(array_1, ..., array_inputs, *params)`` with _reference_on_own_bars."""
    def decorate(kernel):
        @functools.wraps(kernel)
        def run(*args, **kwargs):
            arrays = [np.asarray(a) for a in args[:inputs]]
            return _reference_on_own_bars(lambda *bars: kernel(*bars, *args[inputs:], **kwargs), *arrays)
        return run
    return decorate


@_reference_own_bars(1)
def _reference_percentrank_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
    """RealTest-style PercentRank: percent rank of current value in lookback window.
    
    Formula: 100 / (count-1) * (count-rank), where rank=1 for highest value.
    Returns 100 for highest value, 0 for lowest, NaN if window incomplete.
    Matches Excel's PERCENTRANK and RealTest's PercentRank function.
    """
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w <= 0:
        return out
    if w == 1:
        return np.full((D, N), 100.0, dtype=dtype)
    _reference_percentrank_kernel(np.asarray(arr), int(w), out)
    return out


@nb.njit(cache=True, nogil=True)
def _reference_percentrank_kernel(arr: np.ndarray, window: int, out: np.ndarray) -> None:
    d, n = arr.shape
    for j in range(n):
        for i in range(window - 1, d):
            current = arr[i, j]
            greater = 0
            missing = False
            for k in range(i - window + 1, i + 1):
                value = arr[k, j]
                if np.isnan(value):
                    missing = True
                    break
                if value > current:
                    greater += 1
            if not missing:
                rank = 1 + greater
                out[i, j] = 100.0 / (window - 1) * (window - rank)


def _assert_identical(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.array_equal(actual, expected, equal_nan=True)
    # Also compare finite bits, including signed zero, without constraining NaN payloads.
    keep = ~np.isnan(expected)
    assert actual[keep].tobytes() == expected[keep].tobytes()


def _prices(input_dtype, nonfinite):
    rng = np.random.default_rng(7381)
    c = rng.lognormal(3, 0.5, (97, 7)).astype(input_dtype)
    h = c + rng.random(c.shape).astype(input_dtype)
    l = c - rng.random(c.shape).astype(input_dtype)
    for a in (h, l, c):
        a[30:45, 1] = 7  # constant runs
        a[rng.random(a.shape) < 0.07] = np.nan  # independent input gaps
        a[:4, 2] = np.nan
        a[:, 3] = np.nan
        a[60:65, 4] = 0.0
        if nonfinite:
            a[12, 5], a[36, 6] = np.inf, -np.inf
    return h, l, c


@pytest.mark.parametrize("input_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("seed", [False, True])
@pytest.mark.parametrize("nonfinite", [False, True])
def test_adx_bitwise(input_dtype, dtype, available, seed, nonfinite):
    h, l, c = _prices(input_dtype, nonfinite)
    with np.errstate(all="ignore"):
        for period in (0, 1, 2, 7, 14, 240):
            actual = adx_2d(h, l, c, period, available, seed, dtype)
            expected = _referenceadx_2d(h, l, c, period, available, seed, dtype)
            for a, e in zip(actual, expected):
                _assert_identical(a, e)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("seed", [False, True])
def test_adx_resumable_states_bitwise(dtype, available, seed):
    h, l, c = _prices(np.float64, True)
    for period in (1, 2, 7, 200):
        states = {name: rma_states(c.shape[1]) for name in ADX_SMOOTHINGS}
        reference_states = {name: a.copy() for name, a in states.items()}
        for start, stop, capture in ((0, 1, 0), (1, 5, 1), (5, 19, 8), (19, 97, -1)):
            prev = {key: a[start - 1] if start else np.full(c.shape[1], np.nan)
                    for key, a in zip(("H", "L", "C"), (h, l, c))}
            captured = {name: rma_states(c.shape[1]) for name in ADX_SMOOTHINGS}
            expected_captured = {name: a.copy() for name, a in captured.items()}
            with np.errstate(all="ignore"):
                actual = adx_rows(h[start:stop], l[start:stop], c[start:stop], period,
                                  available, seed, dtype, prev, states, capture, captured)
                expected = _referenceadx_rows(h[start:stop], l[start:stop], c[start:stop], period,
                                              available, seed, dtype, prev, reference_states,
                                              capture, expected_captured)
            for a, e in zip(actual, expected):
                _assert_identical(a, e)
            for name in ADX_SMOOTHINGS:
                _assert_identical(states[name], reference_states[name])
                _assert_identical(captured[name], expected_captured[name])


@pytest.mark.parametrize("input_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gappy", [False, True])
def test_percentrank_bitwise(input_dtype, dtype, gappy):
    rng = np.random.default_rng(9381)
    x = rng.integers(-4, 5, (310, 8)).astype(input_dtype)
    x[:, 0] = rng.normal(size=len(x))
    x[20:45, 1] = 2
    x[2, 2], x[120, 2] = np.inf, -np.inf
    x[30:50, 4] = -0.0
    if gappy:
        x[rng.random(x.shape) < 0.15] = np.nan
        x[:12, 5] = np.nan
        x[:, 6] = np.nan
    for a in (x, x[::-1], x[:0], x[:, :0]):
        for window in (-1, 0, 1, 2, 7, 14, 240, 400):
            _assert_identical(_percentrank_2d(a, window, dtype),
                              _reference_percentrank_2d(a, window, dtype))
