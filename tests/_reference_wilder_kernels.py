"""The Wilder RMA kernels as they were before the resumable core (2026-11-11), kept to prove the
refactored kernels are bit-identical. Plain Python: test-sized inputs only."""
from typing import Tuple

import numpy as np


def ref_wilder_rma_col(x: np.ndarray, period: int) -> np.ndarray:
    """Wilder RMA for a single column.

    Seed = mean of first `period` non-NaN values. V1 _wilder_ema_2d (full-window
    mode) seeds from the first `period` rows instead, so the two differ when the
    warmup has missing bars.
    Recursive: RMA_t = (RMA_{t-1} * (p-1) + x_t) / p
    NaN inputs → carry forward previous value.
    """
    D = x.shape[0]
    out = np.empty(D, dtype=np.float64)
    out[:] = np.nan
    if period <= 1:
        for i in range(D):
            out[i] = x[i]
        return out
    # find first non-NaN, accumulate initial window
    start = -1
    for i in range(D):
        if not np.isnan(x[i]):
            start = i
            break
    if start < 0:
        return out
    s = 0.0
    cnt = 0
    first = -1
    for i in range(start, D):
        xv = x[i]
        if np.isnan(xv):
            continue
        s += xv
        cnt += 1
        if cnt == period:
            first = i
            break
    if first < 0:
        return out
    initial = s / float(period)
    out[first] = initial
    p_minus_1 = float(period - 1)
    p_f = float(period)
    prev = initial
    for t in range(first + 1, D):
        xv = x[t]
        if np.isnan(xv):
            out[t] = prev
        else:
            prev = (prev * p_minus_1 + xv) / p_f
            out[t] = prev
    return out


def ref_wilder_rma_available_bars_col(x: np.ndarray, period: int) -> np.ndarray:
    """Wilder RMA for a single column with RealTest available-bars warmup."""
    D = x.shape[0]
    out = np.empty(D, dtype=np.float64)
    out[:] = np.nan
    if period <= 1:
        for i in range(D):
            out[i] = x[i]
        return out
    start = -1
    for i in range(D):
        if not np.isnan(x[i]):
            start = i
            break
    if start < 0:
        return out
    running_sum = 0.0
    count = 0
    seeded = False
    prev = np.nan
    p_minus_1 = float(period - 1)
    p_f = float(period)
    for t in range(start, D):
        xv = x[t]
        if not seeded:
            if not np.isnan(xv):
                running_sum += xv
                count += 1
            if count > 0:
                out[t] = running_sum / count
                prev = out[t]
            if count >= period:
                seeded = True
            continue
        if np.isnan(xv):
            out[t] = prev
        else:
            prev = (prev * p_minus_1 + xv) / p_f
            out[t] = prev
    return out


def ref_wilder_rma_2d(arr: np.ndarray, period: int, dtype=np.float32) -> np.ndarray:
    """Wilder RMA over 2D array (D,N). Numba-accelerated per column."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 1 or D == 0:
        return arr.astype(dtype, copy=True)
    x64 = arr.astype(np.float64)
    for j in range(N):
        out[:, j] = ref_wilder_rma_col(x64[:, j], period).astype(dtype)
    return out


def ref_rma_2d(arr: np.ndarray, period: int, use_available_bars: bool = True, dtype=np.float32) -> np.ndarray:
    """Public RMA helper with RealTest-style available-bars warmup by default."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 1 or D == 0:
        return arr.astype(dtype, copy=True)
    x64 = arr.astype(np.float64)
    for j in range(N):
        if use_available_bars:
            out[:, j] = ref_wilder_rma_available_bars_col(x64[:, j], period).astype(
                dtype
            )
        else:
            out[:, j] = ref_wilder_rma_col(x64[:, j], period).astype(dtype)
    return out


def ref_atr_2d(H: np.ndarray, L: np.ndarray, C: np.ndarray, window: int, dtype=np.float32) -> np.ndarray:
    """ATR using Wilder's smoothing of True Range. Matches V1 _atr_wilder_2d."""
    D, N = C.shape
    prev_c = np.vstack(
        [np.full((1, N), np.nan, dtype=np.float64), C[:-1, :].astype(np.float64)]
    )
    h64, l64 = H.astype(np.float64), L.astype(np.float64)
    high_low = h64 - l64
    tr_with_prev = np.maximum(
        high_low, np.maximum(np.abs(h64 - prev_c), np.abs(l64 - prev_c))
    )
    tr = np.where(np.isfinite(prev_c), tr_with_prev, high_low)
    return ref_wilder_rma_2d(tr.astype(dtype), window, dtype)


def ref_atr_realtest_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, window: int, dtype=np.float32
) -> np.ndarray:
    """RealTest-facing ATR matrix with first full seed bar suppressed."""
    out = ref_atr_2d(H, L, C, window, dtype).astype(dtype, copy=True)
    _, N = out.shape
    for j in range(N):
        finite = np.where(np.isfinite(out[:, j]))[0]
        if finite.size:
            out[int(finite[0]), j] = np.nan
    return out


def ref_adx_2d(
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
    D, N = C.shape
    # Each (D, N) intermediate is released after its last use (same arithmetic).
    prev_c = np.vstack(
        [np.full((1, N), np.nan, dtype=np.float64), C[:-1, :].astype(np.float64)]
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
    atr_s = ref_rma_2d(
        tr.astype(dtype), period, use_available_bars=use_available_bars, dtype=dtype
    ).astype(np.float64)
    del tr
    up_move = np.vstack([np.full((1, N), np.nan), h64[1:, :] - h64[:-1, :]])
    down_move = np.vstack([np.full((1, N), np.nan), l64[:-1, :] - l64[1:, :]])
    valid_current = np.isfinite(h64) & np.isfinite(l64)
    valid_movement = valid_current
    if realtest_seed:
        valid_previous = np.vstack(
            [np.zeros((1, N), dtype=bool), valid_current[:-1, :]]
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
    pdm_s = ref_rma_2d(
        plus_dm.astype(dtype), period, use_available_bars=use_available_bars, dtype=dtype
    ).astype(np.float64)
    del plus_dm
    mdm_s = ref_rma_2d(
        minus_dm.astype(dtype), period, use_available_bars=use_available_bars, dtype=dtype
    ).astype(np.float64)
    del minus_dm
    with np.errstate(invalid="ignore", divide="ignore"):
        di_plus = 100.0 * (pdm_s / atr_s)
        di_minus = 100.0 * (mdm_s / atr_s)
        del pdm_s, mdm_s, atr_s
        dx = 100.0 * np.abs(di_plus - di_minus) / (di_plus + di_minus)
    adx = ref_rma_2d(dx.astype(dtype), period, use_available_bars=use_available_bars, dtype=dtype)
    del dx
    return adx, di_plus.astype(dtype), di_minus.astype(dtype)
