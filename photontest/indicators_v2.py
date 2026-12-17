"""PhotonTest's indicator library: numba + bottleneck core, pandas-ta-classic tier.

Tiers of indicator implementation:
  Tier 1 (numba @njit): Sequential indicators — wilder_rma, ema, rsi, atr, adx, stoch
  Tier 2 (bottleneck): Rolling window ops — sma, roll_min, roll_max, roll_sum, stddev
  Tier 3 (numpy):       Derived from OHLCV — roc, log_return, true_range, obv
  Tier 4 (pandas-ta-classic): indicators not in Tiers 1-3, via the maintained
                        pandas-ta-classic package (see _import_pandas_ta). Connors
                        RSI (crsi) is implemented natively as the classic fork lacks it.
  Window, statistic and own-bar kernels (the end of this module): WMA, VWMA, Slope,
                        LinReg, Correl, Beta, Spearman, StdErr, RSquared, Kurtosis, ...
                        and the single-series kernels of the post-process path
                        (indicator_registry), each with an explicit output dtype.

IndicatorCacheV2 routes requests from collect_indicator_requests() to the
appropriate kernel and produces (D,N) matrices under the names the compiler
and lowering look up.

Gotchas:
  - Outputs are float32 (D,N) arrays by default; FLOAT64_FAMILIES also support
    float64 for strategy-clock builds
  - use_available_bars controls rolling partial-window behavior; ADX inherits
    it unless adx_use_available_bars selects a separate Wilder warmup mode
  - Matrix naming MUST stay stable (e.g. "ma_50", "rsi_14", "highest_H_252")
    because the compiler and the live adapter look up these names in the cache
  - numba functions use cache=True for fast subsequent runs after JIT warmup
  - Wilder seeds differ when the warmup has missing bars: _wilder_rma_col seeds
    from the first `period` non-NaN values, the post-process _wilder_ema_2d
    (full-window mode) from the non-NaN values among the first `period` rows.
    They agree on gap-free warmups only.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Set, Tuple
import functools

import numpy as np
import numba as nb
import bottleneck as bn
import pandas as pd

# Single source of truth for the Tier-4 technical-analysis module
# (pandas-ta-classic). See photontest/_pandas_ta_compat.py.
from photontest._pandas_ta_compat import load_pandas_ta as _import_pandas_ta
from photontest.own_bars import on_own_rows, own_rows_of
from photontest.realtest_indicators import realtest_ema_2d, realtest_obv_2d
from photontest.ta_namespace import compute_ta_matrix

# ═══════════════════════════════════════════════════════════════════════════════
# Tier 1 — Numba JIT indicators (sequential, can't vectorize easily)
# ═══════════════════════════════════════════════════════════════════════════════


# Wilder RMA state per column, carried by resumable runs (live steps): [phase, sum, count, prev] with
# phase 0 = no value yet, 1 = seeding (sum/count of the first values), 2 = seeded (prev = RMA).
RMA_STATE_SIZE = 4


@nb.njit(cache=True, nogil=True)
def _rma_stream(x: np.ndarray, period: int, available: bool, state: np.ndarray,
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
def _rma_fresh_state() -> np.ndarray:
    state = np.zeros(RMA_STATE_SIZE, dtype=np.float64)
    state[3] = np.nan
    return state


@nb.njit(cache=True, nogil=True)
def _wilder_rma_col(x: np.ndarray, period: int) -> np.ndarray:
    """Wilder RMA for a single column (seed = mean of the first ``period`` non-NaN values).

    _wilder_ema_2d (full-window mode) seeds from the first ``period`` rows instead, so the two
    differ when the warmup has missing bars. NaN inputs carry the previous value.
    """
    if period <= 1:
        return x.copy()
    return _rma_stream(x, period, False, _rma_fresh_state(), -1, _rma_fresh_state())


def wilder_rma_2d(arr: np.ndarray, period: int, dtype=np.float32) -> np.ndarray:
    """Wilder RMA over 2D array (D,N). Numba-accelerated per column."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 1 or D == 0:
        return arr.astype(dtype, copy=True)
    x64 = arr.astype(np.float64)
    for j in range(N):
        out[:, j] = _wilder_rma_col(x64[:, j], period).astype(dtype)
    return out


@nb.njit(cache=True, nogil=True)
def _wilder_rma_available_bars_col(x: np.ndarray, period: int) -> np.ndarray:
    """Wilder RMA for a single column with RealTest available-bars warmup."""
    if period <= 1:
        return x.copy()
    return _rma_stream(x, period, True, _rma_fresh_state(), -1, _rma_fresh_state())


@nb.njit(cache=True, nogil=True)
def rma_resume_2d(x64: np.ndarray, period: int, available: bool, states: np.ndarray,
                  capture: int, captured: np.ndarray) -> np.ndarray:
    """``_rma_stream`` per column of a (rows, N) float64 slice: ``states`` (N, 4) is the state
    before the slice and is updated in place; ``captured`` (N, 4) receives the state after row
    ``capture`` of the slice (-1: none). ``period > 1``."""
    rows, n = x64.shape
    out = np.empty((rows, n), dtype=np.float64)
    for j in range(n):
        out[:, j] = _rma_stream(np.ascontiguousarray(x64[:, j]), period, available, states[j], capture, captured[j])
    return out


def rma_2d(arr: np.ndarray, period: int, use_available_bars: bool = True, dtype=np.float32) -> np.ndarray:
    """Public RMA helper with RealTest-style available-bars warmup by default."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 1 or D == 0:
        return arr.astype(dtype, copy=True)
    x64 = arr.astype(np.float64)
    for j in range(N):
        if use_available_bars:
            out[:, j] = _wilder_rma_available_bars_col(x64[:, j], period).astype(
                dtype
            )
        else:
            out[:, j] = _wilder_rma_col(x64[:, j], period).astype(dtype)
    return out


def ema_2d(arr: np.ndarray, window: int, dtype=np.float32) -> np.ndarray:
    """Standard EMA over 2D array, alpha = 2/(window+1); the one EMA rule (``_ema_2d``)."""
    if window <= 1 or arr.shape[0] == 0:
        return arr.astype(dtype, copy=True)
    return _ema_2d(np.asarray(arr, dtype=np.float64), window, dtype)


def rsi_2d(close: np.ndarray, window: int, dtype=np.float32) -> np.ndarray:
    """RSI using Wilder's RMA smoothing (seeded by the first ``window`` own-bar moves)."""
    D, N = close.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    gains, losses = own_bar_gains_losses(close)
    for j in range(N):
        gain, loss = gains[:, j], losses[:, j]
        avg_gain = _wilder_rma_col(gain, window)
        avg_loss = _wilder_rma_col(loss, window)
        with np.errstate(invalid="ignore", divide="ignore"):
            rs = np.divide(
                avg_gain,
                avg_loss,
                out=np.full_like(avg_gain, np.inf),
                where=avg_loss != 0,
            )
            rsi = 100.0 - (100.0 / (1.0 + rs))
            rsi = np.where((avg_gain == 0) & (avg_loss == 0), 50.0, rsi)
        out[:, j] = rsi.astype(dtype)
    return out


def rma_states(n: int) -> np.ndarray:
    """Fresh resumable Wilder states for ``n`` columns (see ``_rma_stream``)."""
    states = np.zeros((n, RMA_STATE_SIZE), dtype=np.float64)
    states[:, 3] = np.nan
    return states


def _rma_rows(values: np.ndarray, period: int, available: bool, dtype, states: np.ndarray,
              capture: int, captured: np.ndarray) -> np.ndarray:
    """``rma_2d``/``wilder_rma_2d`` arithmetic on a slice that continues from ``states``: the input
    is cast to ``dtype`` and back to float64, the output to ``dtype``, as the full kernels do."""
    if period <= 1 or values.shape[0] == 0:
        return values.astype(dtype, copy=True)
    x64 = values.astype(dtype).astype(np.float64)
    return rma_resume_2d(x64, period, available, states, capture, captured).astype(dtype)


def atr_rows(H, L, C, window: int, dtype, prev_close: np.ndarray, states: np.ndarray,
             capture: int = -1, captured: np.ndarray | None = None) -> np.ndarray:
    """ATR on rows of a slice. ``prev_close`` (N,) is the close before the slice (NaN: none) and
    ``states`` the smoothing state before it (updated in place); the state after row ``capture``
    goes to ``captured``. With a NaN ``prev_close`` and fresh states this is ``atr_2d``."""
    D, N = C.shape
    prev_c = np.vstack([np.asarray(prev_close, dtype=np.float64).reshape(1, N),
                        C[:-1, :].astype(np.float64)])
    h64, l64 = H.astype(np.float64), L.astype(np.float64)
    high_low = h64 - l64
    tr_with_prev = np.maximum(
        high_low, np.maximum(np.abs(h64 - prev_c), np.abs(l64 - prev_c))
    )
    tr = np.where(np.isfinite(prev_c), tr_with_prev, high_low)
    return _rma_rows(tr, window, False, dtype, states, capture,
                     rma_states(N) if captured is None else captured)


def atr_2d(H: np.ndarray, L: np.ndarray, C: np.ndarray, window: int, dtype=np.float32) -> np.ndarray:
    """ATR using Wilder's smoothing of True Range."""
    N = C.shape[1]
    return atr_rows(H, L, C, window, dtype, np.full(N, np.nan), rma_states(N))


def blank_first_finite(out: np.ndarray, seen: np.ndarray) -> None:
    """RealTest ATR: suppress each column's first finite value; ``seen`` (N,) marks columns that
    already had one before these rows and is updated in place."""
    for j in range(out.shape[1]):
        if seen[j]:
            continue
        finite = np.where(np.isfinite(out[:, j]))[0]
        if finite.size:
            out[int(finite[0]), j] = np.nan
            seen[j] = True


def atr_realtest_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, window: int, dtype=np.float32
) -> np.ndarray:
    """RealTest-facing ATR matrix with first full seed bar suppressed."""
    out = atr_2d(H, L, C, window, dtype).astype(dtype, copy=True)
    blank_first_finite(out, np.zeros(out.shape[1], dtype=bool))
    return out


ADX_SMOOTHINGS = ("atr", "plus_dm", "minus_dm", "adx")


def adx_rows(
    H, L, C, period: int, use_available_bars: bool, realtest_seed: bool, dtype,
    prev: dict[str, np.ndarray], states: dict[str, np.ndarray],
    capture: int = -1, captured: dict[str, np.ndarray] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ADX + DI+/DI- on rows of a slice. ``prev`` holds the bar before the slice ("H", "L", "C"
    (N,), NaN: none); ``states`` the four Wilder smoothings before it (``ADX_SMOOTHINGS``, updated
    in place), whose states after row ``capture`` go to ``captured``. With NaN ``prev`` and fresh
    states this is ``adx_2d``."""
    D, N = C.shape
    captured = {name: rma_states(N) for name in ADX_SMOOTHINGS} if captured is None else captured
    out = tuple(np.empty((D, N), dtype=dtype) for _ in range(3))
    _adx_rows_kernel(
        H, L, C, period, use_available_bars, realtest_seed,
        np.asarray(prev["H"], dtype=np.float64).reshape(N),
        np.asarray(prev["L"], dtype=np.float64).reshape(N),
        np.asarray(prev["C"], dtype=np.float64).reshape(N),
        states["atr"], states["plus_dm"], states["minus_dm"], states["adx"],
        capture, captured["atr"], captured["plus_dm"], captured["minus_dm"], captured["adx"],
        *out,
    )
    return out


@nb.njit(cache=True, nogil=True, error_model="numpy")
def _adx_rows_kernel(H, L, C, period, available, realtest_seed, prev_h, prev_l, prev_c,
                     atr_state, plus_state, minus_state, adx_state, capture,
                     atr_captured, plus_captured, minus_captured, adx_captured,
                     adx_out, plus_out, minus_out):
    """Fuse each column's intermediates, retaining every former dtype round trip.

    Smoothing stays in the shared resumable RMA stream. Temporary vectors store
    the requested output dtype, just as _rma_rows did before smoothing and after it.
    No fastmath: DI and DX must retain NumPy's order of operations and IEEE division.
    """
    d, n = C.shape
    for j in range(n):
        tr = np.empty(d, dtype=adx_out.dtype)
        plus = np.empty(d, dtype=adx_out.dtype)
        minus = np.empty(d, dtype=adx_out.dtype)
        ph, pl, pc = prev_h[j], prev_l[j], prev_c[j]
        for i in range(d):
            h, l = np.float64(H[i, j]), np.float64(L[i, j])
            high_low = h - l
            with_prev = np.maximum(high_low, np.maximum(abs(h - pc), abs(l - pc)))
            tr[i] = high_low if realtest_seed and not np.isfinite(pc) else with_prev
            up, down = h - ph, pl - l
            valid = np.isfinite(h) and np.isfinite(l)
            if realtest_seed:
                valid = valid and np.isfinite(ph) and np.isfinite(pl)
            plus[i] = (up if up > down and up > 0 else 0.0) if valid else np.nan
            minus[i] = (down if down > up and down > 0 else 0.0) if valid else np.nan
            ph, pl, pc = h, l, np.float64(C[i, j])
        if period > 1:
            tr[:] = _rma_stream(tr.astype(np.float64), period, available,
                                atr_state[j], capture, atr_captured[j])
            plus[:] = _rma_stream(plus.astype(np.float64), period, available,
                                  plus_state[j], capture, plus_captured[j])
            minus[:] = _rma_stream(minus.astype(np.float64), period, available,
                                   minus_state[j], capture, minus_captured[j])
        dx = np.empty(d, dtype=adx_out.dtype)
        for i in range(d):
            a = np.float64(tr[i])
            dp = 100.0 * (np.float64(plus[i]) / a)
            dm = 100.0 * (np.float64(minus[i]) / a)
            dx[i] = 100.0 * abs(dp - dm) / (dp + dm)
            plus_out[i, j], minus_out[i, j] = dp, dm
        if period > 1:
            adx_out[:, j] = _rma_stream(dx.astype(np.float64), period, available,
                                       adx_state[j], capture, adx_captured[j])
        else:
            adx_out[:, j] = dx


def adx_2d(
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    period: int,
    use_available_bars: bool = False,
    realtest_seed: bool = False,
    dtype=np.float32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ADX + DI+/DI- using Wilder smoothing. Returns (adx, di_plus, di_minus).
    Full-window Wilder warmup by default; RealTest available-bars warmup is opt-in."""
    N = C.shape[1]
    none = np.full(N, np.nan)
    return adx_rows(H, L, C, period, use_available_bars, realtest_seed, dtype,
                    {"H": none, "L": none, "C": none}, {name: rma_states(N) for name in ADX_SMOOTHINGS})


def stoch_2d(
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    length: int,
    avg: int,
    use_available_bars: bool = True,
) -> np.ndarray:
    """Stochastic %K (optionally averaged).
    Returns single (D,N) array of %K values (0-100)."""
    ll = lowest_2d(L, length, use_available_bars)
    hh = highest_2d(H, length, use_available_bars)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw_k = np.where(
            hh != ll, (C.astype(np.float32) - ll) / (hh - ll) * 100.0, 50.0
        )
    if avg > 1:
        return sma_2d(raw_k, avg, use_available_bars)
    return raw_k.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# Tier 2 — Bottleneck rolling window ops
# ═══════════════════════════════════════════════════════════════════════════════


def _own_rolling(kernel, values: np.ndarray, period: int, own, *settings) -> np.ndarray:
    """A prepared rolling family: gappy columns (``own``) run over their own bars."""
    return on_own_rows(lambda bars: kernel(bars, period, *settings), values, own, period)


def sma_2d(arr: np.ndarray, window: int, use_available_bars: bool = True, dtype=np.float32) -> np.ndarray:
    """Simple moving average via bottleneck.move_mean.

    use_available_bars=True: partial windows allowed (min_count=1)
    use_available_bars=False: require full window (min_count=window) — RealTest default
    """
    if window <= 1:
        return arr.astype(dtype, copy=True)
    if arr.shape[0] == 0 or (window > arr.shape[0] and not use_available_bars):
        return np.full(arr.shape, np.nan, dtype=dtype)
    effective_window = min(window, arr.shape[0])
    mc = 1 if use_available_bars else effective_window
    return bn.move_mean(
        arr.astype(np.float64), window=effective_window, min_count=mc, axis=0
    ).astype(dtype)


def lowest_2d(
    arr: np.ndarray, window: int, use_available_bars: bool = True, dtype=np.float32
) -> np.ndarray:
    """Rolling min via bottleneck.move_min."""
    if window <= 1:
        return arr.astype(dtype, copy=True)
    if arr.shape[0] == 0 or (window > arr.shape[0] and not use_available_bars):
        return np.full(arr.shape, np.nan, dtype=dtype)
    effective_window = min(window, arr.shape[0])
    mc = 1 if use_available_bars else effective_window
    return bn.move_min(
        np.asarray(arr, dtype=np.float64), window=effective_window, min_count=mc, axis=0
    ).astype(dtype, copy=False)


def highest_2d(
    arr: np.ndarray, window: int, use_available_bars: bool = True, dtype=np.float32
) -> np.ndarray:
    """Rolling max via bottleneck.move_max."""
    if window <= 1:
        return arr.astype(dtype, copy=True)
    if arr.shape[0] == 0 or (window > arr.shape[0] and not use_available_bars):
        return np.full(arr.shape, np.nan, dtype=dtype)
    effective_window = min(window, arr.shape[0])
    mc = 1 if use_available_bars else effective_window
    return bn.move_max(
        np.asarray(arr, dtype=np.float64), window=effective_window, min_count=mc, axis=0
    ).astype(dtype, copy=False)


def roll_sum_2d(
    arr: np.ndarray, window: int, use_available_bars: bool = True, dtype=np.float32
) -> np.ndarray:
    """Rolling sum via bottleneck.move_sum."""
    if window <= 1:
        return arr.astype(dtype, copy=True)
    if arr.shape[0] == 0 or (window > arr.shape[0] and not use_available_bars):
        return np.full(arr.shape, np.nan, dtype=dtype)
    effective_window = min(window, arr.shape[0])
    mc = 1 if use_available_bars else effective_window
    return bn.move_sum(
        arr.astype(np.float64), window=effective_window, min_count=mc, axis=0
    ).astype(dtype)


def stddev_2d(
    arr: np.ndarray, window: int, use_available_bars: bool = True, dtype=np.float32
) -> np.ndarray:
    """Rolling standard deviation via bottleneck.move_std."""
    if window <= 1:
        return np.zeros_like(arr, dtype=dtype)
    if arr.shape[0] == 0 or (window > arr.shape[0] and not use_available_bars):
        return np.full(arr.shape, np.nan, dtype=dtype)
    effective_window = min(window, arr.shape[0])
    mc = 2 if use_available_bars else effective_window
    return bn.move_std(
        arr.astype(np.float64), window=effective_window, min_count=mc, axis=0, ddof=0
    ).astype(dtype)


def roll_median_2d(arr: np.ndarray, window: int, dtype=np.float32, use_available_bars: bool = True) -> np.ndarray:
    """Rolling median via bottleneck.move_median, over each symbol's own bars.

    RealTest's rule (guide: Median, UseAvailableBars): with ``use_available_bars`` False it is missing until the
    symbol has ``window`` own bars; with True it is the median of the bars so far (a window longer than the
    symbol's bars included).
    """
    if window <= 1:
        return arr.astype(dtype, copy=True)

    def kernel(bars: np.ndarray) -> np.ndarray:
        if bars.shape[0] == 0 or (window > bars.shape[0] and not use_available_bars):
            return np.full(bars.shape, np.nan, dtype=dtype)
        effective = min(window, bars.shape[0])
        return bn.move_median(
            bars.astype(np.float64), window=effective, min_count=1 if use_available_bars else effective, axis=0
        ).astype(dtype)

    return _on_own_bars(kernel, np.asarray(arr))


# ═══════════════════════════════════════════════════════════════════════════════
# Tier 3 — Numpy derived indicators
# ═══════════════════════════════════════════════════════════════════════════════


def _roc_from_first_bar(out: np.ndarray, arr: np.ndarray, period: int, dtype) -> None:
    """Available bars: with fewer than ``period`` earlier bars, ROC reads from the symbol's first bar (native)."""
    finite = np.isfinite(arr)
    first = finite.argmax(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        for j in np.flatnonzero(finite.any(axis=0)):
            start, stop = int(first[j]) + 1, min(int(first[j]) + period, arr.shape[0])
            base = float(arr[start - 1, j])
            if stop > start and base != 0:
                out[start:stop, j] = ((arr[start:stop, j].astype(np.float64) - base) / base * 100.0).astype(dtype)


def roc_2d(arr: np.ndarray, period: int, dtype=np.float32, use_available_bars: bool = False) -> np.ndarray:
    """Rate of change: (arr[t] - arr[t-p]) / arr[t-p] * 100."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 0 or D == 0:
        return out
    if D > period:
        cur = arr[period:, :].astype(np.float64)
        prev = arr[:-period, :].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[period:, :] = np.where(
                prev != 0, (cur - prev) / prev * 100.0, np.nan
            ).astype(dtype)
    if use_available_bars:
        _roc_from_first_bar(out, arr, period, dtype)
    return out


def log_return_2d(arr: np.ndarray, period: int = 1) -> np.ndarray:
    """Log return: ln(arr[t] / arr[t-p])."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    if period <= 0 or D <= period:
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        out[period:, :] = np.log(
            arr[period:, :].astype(np.float64) / arr[:-period, :].astype(np.float64)
        ).astype(np.float32)
    return out


def true_range_2d(H: np.ndarray, L: np.ndarray, C: np.ndarray, dtype=np.float32) -> np.ndarray:
    """True Range: max(H-L, |H-prevC|, |L-prevC|)."""
    D, N = C.shape
    prev_c = np.vstack(
        [np.full((1, N), np.nan, dtype=np.float64), C[:-1, :].astype(np.float64)]
    )
    h64, l64 = H.astype(np.float64), L.astype(np.float64)
    return np.maximum(
        h64 - l64, np.maximum(np.abs(h64 - prev_c), np.abs(l64 - prev_c))
    ).astype(dtype)


def obv_2d(C: np.ndarray, V: np.ndarray, window: int, dtype=np.float32) -> np.ndarray:
    """RealTest's windowed signed-volume percentage."""
    return realtest_obv_2d(C, V, window, dtype)


def cci_2d(
    H: np.ndarray,
    L: np.ndarray,
    C: np.ndarray,
    period: int,
    use_available_bars: bool = True,
    dtype=np.float32,
) -> np.ndarray:
    """Commodity Channel Index."""
    tp = (
        (H.astype(np.float64) + L.astype(np.float64) + C.astype(np.float64)) / 3.0
    ).astype(dtype)
    tp_sma = sma_2d(tp, period, use_available_bars, dtype)
    tp_mad = _mean_abs_dev_2d(tp, tp_sma, period, use_available_bars)
    with np.errstate(invalid="ignore", divide="ignore"):
        cci = np.where(tp_mad != 0, (tp - tp_sma) / (0.015 * tp_mad), 0.0)
    return cci.astype(dtype)


@nb.njit(cache=True, nogil=True)
def _mean_abs_dev_2d_numba(
    arr: np.ndarray, means: np.ndarray, window: int, use_available_bars: bool
) -> np.ndarray:
    """Numba core for mean absolute deviation over trailing windows."""
    D, N = arr.shape
    out = np.empty((D, N), dtype=np.float64)
    out[:] = np.nan
    if window <= 0 or D == 0:
        return out
    for j in range(N):
        for i in range(D):
            start = i - window + 1
            if start < 0:
                if not use_available_bars:
                    continue
                start = 0
            mean_ij = means[i, j]
            if np.isnan(mean_ij):
                continue
            total = 0.0
            count = 0
            for k in range(start, i + 1):
                x = arr[k, j]
                if np.isnan(x):
                    continue
                total += abs(x - mean_ij)
                count += 1
            if count > 0:
                out[i, j] = total / count
    return out


def _mean_abs_dev_2d(
    arr: np.ndarray, means: np.ndarray, window: int, use_available_bars: bool = True
) -> np.ndarray:
    """Mean absolute deviation using a Numba-backed rolling window implementation."""
    out = _mean_abs_dev_2d_numba(
        arr.astype(np.float64),
        means.astype(np.float64),
        window,
        bool(use_available_bars),
    )
    return out


def dema_2d(arr: np.ndarray, window: int, dtype=np.float32) -> np.ndarray:
    """Double Exponential Moving Average: 2*EMA - EMA(EMA)."""
    e1 = ema_2d(arr, window, dtype)
    e2 = ema_2d(_missing_like(arr, e1), window, dtype)
    return (2.0 * e1 - e2).astype(dtype)


def tema_2d(arr: np.ndarray, window: int, dtype=np.float32) -> np.ndarray:
    """Triple Exponential Moving Average: 3*EMA - 3*EMA(EMA) + EMA(EMA(EMA))."""
    e1 = ema_2d(arr, window, dtype)
    e2 = ema_2d(_missing_like(arr, e1), window, dtype)
    e3 = ema_2d(_missing_like(arr, e2), window, dtype)
    return (3.0 * e1 - 3.0 * e2 + e3).astype(dtype)


def vol_rank_2d(vol: np.ndarray, window: int, dtype=np.float32) -> np.ndarray:
    """Volume rank: percentile rank of the bar's volume within its trailing window."""
    return _vol_rank_2d(vol, window, dtype)


def _series_to_float32(result: Any, *, column: int = 0) -> np.ndarray | None:
    if result is None:
        return None
    if isinstance(result, pd.DataFrame):
        if result.empty or column >= result.shape[1]:
            return None
        arr = np.asarray(result.iloc[:, column], dtype=np.float32)
        arr[~np.isfinite(arr)] = np.nan
        return arr
    if isinstance(result, pd.Series):
        arr = np.asarray(result, dtype=np.float32)
        arr[~np.isfinite(arr)] = np.nan
        return arr
    arr = np.asarray(result, dtype=np.float32)
    arr[~np.isfinite(arr)] = np.nan
    return arr if arr.ndim == 1 else None


def _ta_result(fn, *series: pd.Series) -> Any:
    """One column's pandas-ta result; None when the column is too short.

    pandas-ta returns None for a series shorter than its length, but its
    EMA-seeded indicators (ZLMA, TSI, TRIX, NATR, KC, ...) raise IndexError
    instead. Any other error is a library or call problem and raises.
    """
    try:
        return fn(*series)
    except IndexError:
        return None


def _apply_close_series_indicator(arr: np.ndarray, fn) -> np.ndarray:
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    for j in range(N):
        series = pd.Series(arr[:, j].astype(np.float64))
        values = _series_to_float32(_ta_result(fn, series))
        if values is not None and values.shape[0] == D:
            out[:, j] = values
    return out


def hma_2d(C: np.ndarray, period: int) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_close_series_indicator(
        C, lambda series: ta.hma(series, length=period)
    )


def kama_2d(C: np.ndarray, period: int) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_close_series_indicator(
        C, lambda series: ta.kama(series, length=period)
    )


def zlema_2d(C: np.ndarray, period: int) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_close_series_indicator(
        C, lambda series: ta.zlma(series, length=period, mamode="ema")
    )


def aema_2d(C: np.ndarray, period: int) -> np.ndarray:
    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    if period <= 1:
        return C.astype(np.float32, copy=True)
    alpha_base = 2.0 / (period + 1.0)
    for j in range(N):
        x = C[:, j].astype(np.float64)
        y = np.full(D, np.nan, dtype=np.float64)
        prev = np.nan
        for i in range(D):
            xv = x[i]
            if np.isnan(xv):
                continue
            if np.isnan(prev):
                prev = xv
                y[i] = prev
                continue
            start = max(0, i - period)
            window = x[start : i + 1]
            if window.size < 2:
                prev = xv
                y[i] = prev
                continue
            first = window[0]
            change = abs(xv - first) if np.isfinite(first) else 0.0
            volatility = float(np.nansum(np.abs(np.diff(window))))
            er = change / volatility if volatility > 0 else 0.0
            alpha = min(1.0, max(0.0, alpha_base * er))
            prev = alpha * xv + (1.0 - alpha) * prev
            y[i] = prev
        out[:, j] = y.astype(np.float32)
    return out


def _streak_2d(C: np.ndarray) -> np.ndarray:
    """Up/down streak series per column (Connors RSI component).

    +k after k consecutive higher closes, -k after k consecutive lower closes,
    0 on an unchanged close. Each close is compared with the symbol's previous
    own close; its first bar is 0 and missing bars are NaN.
    """
    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=np.float64)
    c64 = C.astype(np.float64)
    for j in range(N):
        prev_streak = 0.0
        prev = np.nan
        for t in range(D):
            cur = c64[t, j]
            if np.isnan(cur):
                continue
            if np.isnan(prev):
                prev_streak = 0.0
            elif cur > prev:
                prev_streak = prev_streak + 1.0 if prev_streak > 0 else 1.0
            elif cur < prev:
                prev_streak = prev_streak - 1.0 if prev_streak < 0 else -1.0
            else:
                prev_streak = 0.0
            out[t, j] = prev_streak
            prev = cur
    return out


def _percent_rank_2d(arr: np.ndarray, length: int) -> np.ndarray:
    """Connors PercentRank: pct of the prior `length` values strictly below the
    current value, in [0, 100]. Uses the trailing window excluding the current bar.
    """
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=np.float64)
    a = arr.astype(np.float64)
    if length <= 0:
        return out
    for j in range(N):
        col = a[:, j]
        for t in range(length, D):
            cur = col[t]
            if not np.isfinite(cur):
                continue
            window = col[t - length : t]
            finite = window[np.isfinite(window)]
            if finite.size == 0:
                continue
            out[t, j] = 100.0 * np.count_nonzero(finite < cur) / float(finite.size)
    return out


def crsi_2d(
    C: np.ndarray, rsi_length: int, streak_length: int, rank_length: int
) -> np.ndarray:
    """Connors RSI — native implementation (no external pandas-ta dependency).

    CRSI = mean of three components:
      1. RSI(close, rsi_length)
      2. RSI(updown_streak, streak_length)
      3. PercentRank(1-day percent return, rank_length)

    Native because the only external source carrying Connors RSI is the abandoned
    ``pandas_ta`` package; the maintained ``pandas-ta-classic`` does not provide it.
    Reuses the engine's own Wilder-RSI so it stays deterministic and dependency-free.
    """
    rsi_close = rsi_2d(C, rsi_length).astype(np.float64)
    rsi_streak = rsi_2d(_streak_2d(C).astype(np.float32), streak_length).astype(
        np.float64
    )
    pct_rank = _on_own_bars(lambda bars: _percent_rank_2d(roc_2d(bars, 1), rank_length), C)
    with np.errstate(invalid="ignore"):
        crsi = (rsi_close + rsi_streak + pct_rank) / 3.0
    return crsi.astype(np.float32)


def stochrsi_2d(
    C: np.ndarray, length: int, rsi_length: int, k: int, d: int
) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_close_series_indicator(
        C,
        lambda series: ta.stochrsi(
            close=series,
            length=length,
            rsi_length=rsi_length,
            k=k,
            d=d,
        ),
    )


def _apply_hlc_indicator(H: np.ndarray, L: np.ndarray, C: np.ndarray, fn) -> np.ndarray:
    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    for j in range(N):
        high = pd.Series(H[:, j].astype(np.float64))
        low = pd.Series(L[:, j].astype(np.float64))
        close = pd.Series(C[:, j].astype(np.float64))
        values = _series_to_float32(_ta_result(fn, high, low, close))
        if values is not None and values.shape[0] == D:
            out[:, j] = values
    return out


def _apply_hlcv_indicator(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray, fn
) -> np.ndarray:
    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    for j in range(N):
        high = pd.Series(H[:, j].astype(np.float64))
        low = pd.Series(L[:, j].astype(np.float64))
        close = pd.Series(C[:, j].astype(np.float64))
        volume = pd.Series(V[:, j].astype(np.float64))
        values = _series_to_float32(_ta_result(fn, high, low, close, volume))
        if values is not None and values.shape[0] == D:
            out[:, j] = values
    return out


def mfi_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray, period: int
) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_hlcv_indicator(
        H,
        L,
        C,
        V,
        lambda high, low, close, volume: ta.mfi(
            high=high, low=low, close=close, volume=volume, length=period
        ),
    )


def willr_2d(H: np.ndarray, L: np.ndarray, C: np.ndarray, period: int) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_hlc_indicator(
        H,
        L,
        C,
        lambda high, low, close: ta.willr(
            high=high, low=low, close=close, length=period
        ),
    )


def cmo_2d(C: np.ndarray, period: int) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_close_series_indicator(
        C, lambda series: ta.cmo(close=series, length=period)
    )


def tsi_2d(
    C: np.ndarray, slow: int, fast: int, signal: int | None = None
) -> np.ndarray:
    ta = _import_pandas_ta()

    signal_period = fast if signal is None else signal
    return _apply_close_series_indicator(
        C,
        lambda series: ta.tsi(close=series, slow=slow, fast=fast, signal=signal_period),
    )


def trix_2d(C: np.ndarray, length: int, signal: int | None = None) -> np.ndarray:
    ta = _import_pandas_ta()

    signal_period = 9 if signal is None else signal
    return _apply_close_series_indicator(
        C, lambda series: ta.trix(close=series, length=length, signal=signal_period)
    )


def ppo_2d(
    C: np.ndarray, fast: int, slow: int, signal: int | None = None
) -> np.ndarray:
    ta = _import_pandas_ta()

    signal_period = 9 if signal is None else signal
    return _apply_close_series_indicator(
        C,
        lambda series: ta.ppo(close=series, fast=fast, slow=slow, signal=signal_period),
    )


def uo_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, fast: int, medium: int, slow: int
) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_hlc_indicator(
        H,
        L,
        C,
        lambda high, low, close: ta.uo(
            high=high, low=low, close=close, fast=fast, medium=medium, slow=slow
        ),
    )


@nb.njit(cache=True, nogil=True)
def _natr_column(h, l, c, w):
    """pandas-ta-classic NATR of one dense column as pandas 2 computes it (rust_core funcs.rs ``natr``).

    100 / close * ATR; ATR is pandas-ta's EMA of the true range: an SMA seed of its first ``w`` values, then
    ``ewm(span=w, adjust=False)`` with ignore_na=False. pandas 3 weighs the first value after a missing one
    differently (no renormalization), so the recursion is written out here, version-independent.
    """
    n = c.size
    out = np.full(n, np.nan)
    if n < w:  # verify_series: shorter than the length
        return out
    rng = h - l
    zero = False
    for i in range(n):
        if rng[i] == 0.0:
            zero = True
    if zero:  # non_zero_range
        rng = rng + 2.220446049250313e-16
    tr = np.full(n, np.nan)
    for i in range(1, n):  # the first row has no previous close: blank (true_range drift)
        m = np.nan
        for v in (abs(rng[i]), abs(h[i] - c[i - 1]), abs(c[i - 1] - l[i])):
            if not np.isnan(v) and (np.isnan(m) or v > m):
                m = v
        tr[i] = m
    first = -1
    for i in range(n):
        if not np.isnan(tr[i]):
            first = i
            break
    if first < 0 or first + w > n:  # pandas-ta raises IndexError: no value
        return out
    total, count = 0.0, 0
    for i in range(first, first + w):
        if not np.isnan(tr[i]):
            total += tr[i]
            count += 1
    seed = total / count
    tr[:first + w - 1] = np.nan
    tr[first + w - 1] = seed
    alpha = 1.0 / (1.0 + (w - 1.0) / 2.0)
    weighted, old_wt = tr[0], 1.0
    atr = np.full(n, np.nan)
    atr[0] = weighted
    for i in range(1, n):
        cur = tr[i]
        if not np.isnan(weighted):
            old_wt *= 1.0 - alpha
            if not np.isnan(cur):
                if weighted != cur:
                    weighted = old_wt * weighted + alpha * cur
                    weighted /= old_wt + alpha
                old_wt = 1.0
        elif not np.isnan(cur):
            weighted = cur
        atr[i] = weighted
    for i in range(n):
        out[i] = (100.0 / c[i]) * atr[i]
    return out


def natr_2d(H: np.ndarray, L: np.ndarray, C: np.ndarray, period: int) -> np.ndarray:
    """pandas-ta-classic ``natr`` (EMA ATR) per column, float32, non-finite values missing."""
    period = int(period) if period and period > 0 else 14
    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    for j in range(N):
        values = _natr_column(np.ascontiguousarray(H[:, j], dtype=np.float64),
                              np.ascontiguousarray(L[:, j], dtype=np.float64),
                              np.ascontiguousarray(C[:, j], dtype=np.float64), period).astype(np.float32)
        values[~np.isfinite(values)] = np.nan
        out[:, j] = values
    return out


def cmf_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray, period: int
) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_hlcv_indicator(
        H,
        L,
        C,
        V,
        lambda high, low, close, volume: ta.cmf(
            high=high, low=low, close=close, volume=volume, length=period
        ),
    )


def adl_2d(H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_hlcv_indicator(
        H,
        L,
        C,
        V,
        lambda high, low, close, volume: ta.ad(
            high=high, low=low, close=close, volume=volume
        ),
    )


def pvt_2d(C: np.ndarray, V: np.ndarray) -> np.ndarray:
    ta = _import_pandas_ta()

    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    for j in range(N):
        close = pd.Series(C[:, j].astype(np.float64))
        volume = pd.Series(V[:, j].astype(np.float64))
        values = _series_to_float32(_ta_result(lambda: ta.pvt(close=close, volume=volume)))
        if values is not None and values.shape[0] == D:
            out[:, j] = values
    return out


def athc_2d(C: np.ndarray, dtype=np.float32) -> np.ndarray:
    # fmax skips missing bars; rows before the first close stay NaN.
    return np.fmax.accumulate(C.astype(np.float64), axis=0).astype(dtype)


def ker_2d(C: np.ndarray, period: int) -> np.ndarray:
    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    if period <= 0 or D == 0:
        return out
    prev = np.vstack(
        [np.full((1, N), np.nan, dtype=np.float64), C[:-1, :].astype(np.float64)]
    )
    abs_change = np.abs(C.astype(np.float64) - prev)
    path = roll_sum_2d(
        abs_change.astype(np.float32), period, use_available_bars=False
    ).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        net = np.abs(
            C[period:, :].astype(np.float64) - C[:-period, :].astype(np.float64)
        )
        out[period:, :] = np.where(
            path[period:, :] != 0.0, net / path[period:, :], np.nan
        ).astype(np.float32)
    return out


def eom_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray, period: int
) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_hlcv_indicator(
        H,
        L,
        C,
        V,
        lambda high, low, close, volume: ta.eom(
            high=high, low=low, close=close, volume=volume, length=period
        ),
    )


def vo_2d(V: np.ndarray, fast: int, slow: int) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_close_series_indicator(
        V, lambda series: ta.pvo(volume=series, fast=fast, slow=slow, signal=9)
    )


def chaikinosc_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, V: np.ndarray, fast: int, slow: int
) -> np.ndarray:
    ta = _import_pandas_ta()

    return _apply_hlcv_indicator(
        H,
        L,
        C,
        V,
        lambda high, low, close, volume: ta.adosc(
            high=high, low=low, close=close, volume=volume, fast=fast, slow=slow
        ),
    )


def hvol_2d(C: np.ndarray, period: int, use_available_bars: bool = True) -> np.ndarray:
    returns = log_return_2d(C, 1)
    scale = np.float32(np.sqrt(252.0) * 100.0)
    return (stddev_2d(returns, period, use_available_bars) * scale).astype(np.float32)


def chaikinvol_2d(H: np.ndarray, L: np.ndarray, period: int) -> np.ndarray:
    hl_range = (H - L).astype(np.float32)
    ema_range = ema_2d(hl_range, period)
    out = np.full_like(ema_range, np.nan, dtype=np.float32)
    if period <= 0:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        out[period:, :] = 100.0 * (ema_range[period:, :] / ema_range[:-period, :] - 1.0)
    return out.astype(np.float32)


def variance_2d(
    C: np.ndarray, period: int, use_available_bars: bool = True
) -> np.ndarray:
    std = stddev_2d(C, period, use_available_bars)
    return np.square(std, dtype=np.float32)


def esd_2d(C: np.ndarray, period: int) -> np.ndarray:
    mean = ema_2d(C, period).astype(np.float32)
    sq_diff = np.square(C - mean, dtype=np.float32)
    exp_var = ema_2d(sq_diff, period).astype(np.float32)
    with np.errstate(invalid="ignore"):
        return np.sqrt(exp_var).astype(np.float32)


def bbtrend_2d(
    C: np.ndarray, len1: int, len2: int, mult: float, use_available_bars: bool = True
) -> np.ndarray:
    ma1 = sma_2d(C, len1, use_available_bars)
    sd1 = stddev_2d(C, len1, use_available_bars)
    top1 = ma1 + mult * sd1
    bot1 = ma1 - mult * sd1

    ma2 = sma_2d(C, len2, use_available_bars)
    sd2 = stddev_2d(C, len2, use_available_bars)
    top2 = ma2 + mult * sd2
    bot2 = ma2 - mult * sd2

    lower = np.abs(bot1 - bot2)
    upper = np.abs(top1 - top2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ma1 != 0, (lower - upper) / ma1, np.nan).astype(np.float32)


def supertrend_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, period: int, multiplier: float
) -> np.ndarray:
    ta = _import_pandas_ta()

    out = _apply_hlc_indicator(
        H,
        L,
        C,
        lambda high, low, close: ta.supertrend(
            high=high, low=low, close=close, length=period, multiplier=multiplier
        ),
    )
    # pandas_ta_classic's SUPERT column emits a degenerate leading value (0.0) at bar 0,
    # BEFORE the genuine warmup NaNs (e.g. [0.0, NaN, NaN, ..., <first real value>]). A 0.0
    # supertrend level on a positive-price series is non-physical and can trigger false
    # crossovers/comparisons downstream. Null any finite entries that precede the first
    # warmup NaN so the series is NaN until its genuine first finite value (its real warmup,
    # not the sentinel seed).
    D, N = out.shape
    for j in range(N):
        col = out[:, j]
        isfin = np.isfinite(col)
        if not isfin.any() or isfin.all():
            continue
        first_nan = int(np.argmax(~isfin))
        if first_nan > 0:
            col[:first_nan] = np.nan
    return out


def sar_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, af: float, max_af: float
) -> np.ndarray:
    ta = _import_pandas_ta()

    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=np.float32)
    for j in range(N):
        high = pd.Series(H[:, j].astype(np.float64))
        low = pd.Series(L[:, j].astype(np.float64))
        close = pd.Series(C[:, j].astype(np.float64))
        frame = _ta_result(lambda: ta.psar(
            high=high, low=low, close=close, af0=af, af=af, max_af=max_af
        ))
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        long_side = np.asarray(frame.iloc[:, 0], dtype=np.float32)
        short_side = (
            np.asarray(frame.iloc[:, 1], dtype=np.float32)
            if frame.shape[1] > 1
            else np.full(D, np.nan, dtype=np.float32)
        )
        out[:, j] = np.where(np.isfinite(long_side), long_side, short_side)
    return out


def kc_2d(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, period: int, multiplier: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ta = _import_pandas_ta()

    D, N = C.shape
    lower = np.full((D, N), np.nan, dtype=np.float32)
    mid = np.full((D, N), np.nan, dtype=np.float32)
    upper = np.full((D, N), np.nan, dtype=np.float32)
    for j in range(N):
        high = pd.Series(H[:, j].astype(np.float64))
        low = pd.Series(L[:, j].astype(np.float64))
        close = pd.Series(C[:, j].astype(np.float64))
        frame = _ta_result(lambda: ta.kc(
            high=high, low=low, close=close, length=period, scalar=multiplier
        ))
        if not isinstance(frame, pd.DataFrame) or frame.shape[1] < 3:
            continue
        lower[:, j] = np.asarray(frame.iloc[:, 0], dtype=np.float32)
        mid[:, j] = np.asarray(frame.iloc[:, 1], dtype=np.float32)
        upper[:, j] = np.asarray(frame.iloc[:, 2], dtype=np.float32)
    return lower, mid, upper


def donchian_2d(
    H: np.ndarray, L: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ta = _import_pandas_ta()

    D, N = H.shape
    lower = np.full((D, N), np.nan, dtype=np.float32)
    mid = np.full((D, N), np.nan, dtype=np.float32)
    upper = np.full((D, N), np.nan, dtype=np.float32)
    for j in range(N):
        high = pd.Series(H[:, j].astype(np.float64))
        low = pd.Series(L[:, j].astype(np.float64))
        frame = _ta_result(lambda: ta.donchian(
            high=high, low=low, lower_length=period, upper_length=period
        ))
        if not isinstance(frame, pd.DataFrame) or frame.shape[1] < 3:
            continue
        lower[:, j] = np.asarray(frame.iloc[:, 0], dtype=np.float32)
        mid[:, j] = np.asarray(frame.iloc[:, 1], dtype=np.float32)
        upper[:, j] = np.asarray(frame.iloc[:, 2], dtype=np.float32)
    return lower, mid, upper


# ═══════════════════════════════════════════════════════════════════════════════
# IndicatorCacheV2 — the router
# ═══════════════════════════════════════════════════════════════════════════════


# Families buildable in float64 (``dtype=np.float64``). Strategy clocks build these in their
# float64 evaluator dtype (tf_resolve.evaluate_tf_expressions); every other family, and every
# base-clock build, is float32. The pandas-ta families and the float32-arithmetic ones
# (variance, ESD, HVol, ChaikinVol, KER, BBPct, BBWidth, BBTrend, Stoc) are float32 only.
FLOAT64_FAMILIES = frozenset({
    "highest_base", "lowest_base", "ma", "roc", "ma_dollar", "atr", "adx", "cci",
    "rsi", "ema", "rtema", "rma", "vol_rank", "lowest", "highest", "ma_volume", "sum", "stddev",
    "sum_base", "stddev_base", "percentrank_base", "median_base", "truerange", "obv", "athc", "bb",
    "macd", "macds", "macdh", "dema", "tema", "down_days", "up_days",
    "sumsq_base", "kurtosis_base", "skewness_base", "stderr_base", "stderr_pair_base", "rsquared_base",
    "slope_base", "linreg_base", "correl_base", "beta_base", "spearman_base", "wma", "vwma",
    "since_high", "since_low", "down_days_in_row", "up_days_in_row", "ta_names",
})


@dataclass
class IndicatorCacheV2:
    """The indicator library's cache: routes each requested family to its kernel.

    Invariant: all matrices are float32 (D,N) (float64 when built with that
    dtype) under the names the compiler and lowering look up (``ma_50``,
    ``rsi_14``, ``highest_H_252``, ...).
    The matrices dict is injected into SharedDataCache via with_extra() before
    the strategies are compiled.
    """

    D: int
    N: int
    matrices: Dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_cache(
        cls,
        data_cache: Any,
        requests: dict,
        use_available_bars: bool = True,
        adx_use_available_bars: bool | None = None,
        adx_realtest_seed: bool = False,
        dtype=np.float32,
        own_bar_ma: bool = False,
        *,
        roc_use_available_bars: bool = False,
    ) -> "IndicatorCacheV2":
        """Build indicator matrices from requests dict (from collect_indicator_requests).

        Only the requested families are built. ``dtype=np.float64`` keeps the
        inputs and outputs in float64; only the families in ``FLOAT64_FAMILIES``
        support it.
        """
        if np.dtype(dtype) != np.float32:
            other = sorted(key for key, value in requests.items() if value and key not in FLOAT64_FAMILIES)
            if np.dtype(dtype) != np.float64 or other:
                raise ValueError(f"dtype {np.dtype(dtype)} is not supported for {other or 'these families'}")
            C, O, H, L, V = (
                np.asarray(x, dtype=np.float64)
                for x in (data_cache.C, data_cache.O, data_cache.H, data_cache.L, data_cache.V)
            )
            raw = {"O": O, "H": H, "L": L, "C": C, "V": V}
        else:
            C = data_cache.C.astype(np.float32)
            O = data_cache.O.astype(np.float32)
            H = data_cache.H.astype(np.float32)
            L = data_cache.L.astype(np.float32)
            V = data_cache.V.astype(np.float32)
            # The window/statistic families below Tier 3 read the cache's own arrays.
            raw = {name: np.asarray(getattr(data_cache, name)) for name in ("O", "H", "L", "C", "V")}
        D, N = C.shape
        own = own_rows_of(raw["C"])
        matrices: Dict[str, np.ndarray] = {}
        uab = use_available_bars
        adx_uab = uab if adx_use_available_bars is None else bool(adx_use_available_bars)

        # --- Tier 1: Numba core ---
        for period in requests.get("rsi", set()):
            matrices[f"rsi_{period}"] = rsi_2d(C, period, dtype)
        for period in requests.get("atr", set()):
            matrices[f"atr_{period}"] = atr_realtest_2d(H, L, C, period, dtype)
        for period in requests.get("ema", set()):
            matrices[f"ema_{period}"] = ema_2d(C, period, dtype)
        for period in requests.get("rtema", set()):
            matrices[f"rtema_{period}"] = realtest_ema_2d(C, period, dtype)
        for period in requests.get("adx", set()):
            adx_arr, dip, dim = adx_2d(
                H,
                L,
                C,
                period,
                use_available_bars=adx_uab,
                realtest_seed=adx_realtest_seed,
                dtype=dtype,
            )
            matrices[f"adx_{period}"] = adx_arr
            matrices[f"pdi_{period}"] = dip
            matrices[f"mdi_{period}"] = dim
        for period in requests.get("vol_rank", set()):
            matrices[f"vol_rank_{period}"] = vol_rank_2d(V, period, dtype)

        # --- Tier 2: Bottleneck rolling ---
        # ``own_bar_ma``: the *_avail aliases, native's MA over a min(BarNum, n) count of the symbol's own bars.
        ma_2d = (lambda x, n, avail, dt: _own_rolling(sma_2d, x, n, own, avail, dt)) if own_bar_ma else sma_2d
        for period in requests.get("ma", set()):
            matrices[f"ma_{period}"] = ma_2d(C, period, uab, dtype)
        for period in requests.get("lowest", set()):
            matrices[f"lowest_{period}"] = _own_rolling(lowest_2d, L, period, own, uab, dtype)
        for period in requests.get("highest", set()):
            matrices[f"highest_{period}"] = _own_rolling(highest_2d, H, period, own, uab, dtype)
        for period in requests.get("sum", set()):
            matrices[f"sum_{period}"] = roll_sum_2d(C, period, uab, dtype)
        for period in requests.get("stddev", set()):
            matrices[f"stddev_{period}"] = _own_rolling(stddev_2d, C, period, own, uab, dtype)

        # base families: {"H": {252}, "L": {50}, ...}
        base_map = {"O": O, "H": H, "L": L, "C": C, "V": V}
        for col, periods in (requests.get("highest_base", {}) or {}).items():
            arr = base_map.get(col)
            if arr is not None:
                for p in periods:
                    matrices[f"highest_{col}_{p}"] = _own_rolling(highest_2d, arr, p, own, uab, dtype)
        for col, periods in (requests.get("lowest_base", {}) or {}).items():
            arr = base_map.get(col)
            if arr is not None:
                for p in periods:
                    matrices[f"lowest_{col}_{p}"] = _own_rolling(lowest_2d, arr, p, own, uab, dtype)
        for col, periods in (requests.get("sum_base", {}) or {}).items():
            arr = base_map.get(col)
            if arr is not None:
                for p in periods:
                    matrices[f"sum_{col}_{p}"] = roll_sum_2d(arr, p, uab, dtype)
        for col, periods in (requests.get("stddev_base", {}) or {}).items():
            arr = base_map.get(col, matrices.get(col))
            if arr is not None:
                for p in periods:
                    matrices[f"stddev_{col}_{p}"] = _own_rolling(stddev_2d, arr, p, own, uab, dtype)
        for col, periods in (requests.get("percentrank_base", {}) or {}).items():
            arr = base_map.get(col)
            if arr is not None:
                for p in periods:
                    matrices[f"percentrank_{col}_{p}"] = _percentrank_2d(arr, p, dtype)
        for col, periods in (requests.get("median_base", {}) or {}).items():
            arr = base_map.get(col)
            if arr is not None:
                for p in periods:
                    matrices[f"median_{col}_{p}"] = roll_median_2d(arr, p, dtype, uab)

        # volume/dollar MAs
        for period in requests.get("ma_volume", set()):
            matrices[f"ma_volume_{period}"] = ma_2d(V, period, uab, dtype)
        for period in requests.get("ma_dollar", set()):
            dollar_vol = (C * V).astype(dtype)
            matrices[f"ma_dollar_{period}"] = ma_2d(dollar_vol, period, uab, dtype)
        for period in requests.get("rma", set()):
            matrices[f"rma_{period}"] = rma_2d(C, period, use_available_bars=True, dtype=dtype)

        # --- Tier 3: Numpy derived ---
        for period in requests.get("roc", set()):
            matrices[f"roc_{period}"] = on_own_rows(
                lambda bars: roc_2d(bars, period, dtype, roc_use_available_bars), C, own
            )

        if requests.get("truerange", False):
            tr = true_range_2d(H, L, C, dtype)
            matrices["truerange"] = tr
            matrices["TrueRange"] = tr
            matrices["TR"] = tr

        for period in requests.get("obv", set()):
            matrices[f"obv_{period}"] = obv_2d(C, V, period, dtype)
        for period in requests.get("hma", set()):
            matrices[f"hma_{period}"] = hma_2d(C, period)
        for period in requests.get("kama", set()):
            matrices[f"kama_{period}"] = kama_2d(C, period)
        for period in requests.get("aema", set()):
            matrices[f"aema_{period}"] = aema_2d(C, period)
        for period in requests.get("zlema", set()):
            matrices[f"zlema_{period}"] = zlema_2d(C, period)
        for period in requests.get("mfi", set()):
            matrices[f"mfi_{period}"] = mfi_2d(H, L, C, V, period)
        for period in requests.get("willr", set()):
            matrices[f"willr_{period}"] = willr_2d(H, L, C, period)
        for period in requests.get("cmo", set()):
            matrices[f"cmo_{period}"] = cmo_2d(C, period)
        for params in requests.get("tsi", set()):
            if len(params) == 2:
                slow, fast = params
                matrices[f"tsi_{slow}_{fast}"] = tsi_2d(C, slow, fast)
            elif len(params) == 3:
                slow, fast, signal = params
                matrices[f"tsi_{slow}_{fast}_{signal}"] = tsi_2d(C, slow, fast, signal)
        for params in requests.get("trix", set()):
            if len(params) == 1:
                (length,) = params
                matrices[f"trix_{length}"] = trix_2d(C, length)
            elif len(params) == 2:
                length, signal = params
                matrices[f"trix_{length}_{signal}"] = trix_2d(C, length, signal)
        for params in requests.get("ppo", set()):
            if len(params) == 2:
                fast, slow = params
                matrices[f"ppo_{fast}_{slow}"] = ppo_2d(C, fast, slow)
            elif len(params) == 3:
                fast, slow, signal = params
                matrices[f"ppo_{fast}_{slow}_{signal}"] = ppo_2d(C, fast, slow, signal)
        for params in requests.get("uo", set()):
            if len(params) == 3:
                fast, medium, slow = params
                matrices[f"uo_{fast}_{medium}_{slow}"] = uo_2d(
                    H, L, C, fast, medium, slow
                )
        for period in requests.get("natr", set()):
            matrices[f"natr_{period}"] = natr_2d(H, L, C, period)
        for period in requests.get("cmf", set()):
            matrices[f"cmf_{period}"] = cmf_2d(H, L, C, V, period)
        for period in requests.get("hvol", set()):
            matrices[f"hvol_{period}"] = hvol_2d(C, period, uab)
        for period in requests.get("chaikinvol", set()):
            matrices[f"chaikinvol_{period}"] = chaikinvol_2d(H, L, period)
        for base, periods in requests.get("variance_base", {}).items():
            source = {"O": O, "H": H, "L": L, "C": C, "V": V}.get(base)
            if source is None:
                continue
            for period in periods:
                matrices[f"variance_{base}_{period}"] = variance_2d(source, period, uab)
        for base, periods in requests.get("esd_base", {}).items():
            source = {"O": O, "H": H, "L": L, "C": C, "V": V}.get(base)
            if source is None:
                continue
            for period in periods:
                matrices[f"esd_{base}_{period}"] = esd_2d(source, period)
        if requests.get("adl", False):
            matrices["adl"] = adl_2d(H, L, C, V)
        if requests.get("pvt", False):
            matrices["pvt"] = pvt_2d(C, V)
        if requests.get("athc", False):
            matrices["athc"] = athc_2d(C, dtype)
        for period in requests.get("ker", set()):
            matrices[f"ker_{period}"] = ker_2d(C, period)
        for period in requests.get("eom", set()):
            matrices[f"eom_{period}"] = eom_2d(H, L, C, V, period)
        for params in requests.get("vo", set()):
            if len(params) == 2:
                fast, slow = params
                matrices[f"vo_{fast}_{slow}"] = vo_2d(V, fast, slow)
        for params in requests.get("chaikinosc", set()):
            if len(params) == 2:
                fast, slow = params
                matrices[f"chaikinosc_{fast}_{slow}"] = chaikinosc_2d(
                    H, L, C, V, fast, slow
                )
        for period in requests.get("dctop", set()):
            lower, mid, upper = donchian_2d(H, L, period)
            matrices[f"dctop_{period}"] = upper
            matrices.setdefault(f"dcbot_{period}", lower)
            matrices.setdefault(f"dcmid_{period}", mid)
        for period in requests.get("dcbot", set()):
            lower, mid, upper = donchian_2d(H, L, period)
            matrices.setdefault(f"dctop_{period}", upper)
            matrices[f"dcbot_{period}"] = lower
            matrices.setdefault(f"dcmid_{period}", mid)
        for period in requests.get("dcmid", set()):
            lower, mid, upper = donchian_2d(H, L, period)
            matrices.setdefault(f"dctop_{period}", upper)
            matrices.setdefault(f"dcbot_{period}", lower)
            matrices[f"dcmid_{period}"] = mid
        for period, mult in requests.get("kc", set()):
            lower, mid, upper = kc_2d(H, L, C, int(period), float(mult))
            matrices[f"kctop_{period}_{mult}"] = upper
            matrices[f"kcbot_{period}_{mult}"] = lower
            matrices[f"kcmid_{period}_{mult}"] = mid
        for period, mult in requests.get("supertrend", set()):
            matrices[f"supertrend_{period}_{mult}"] = supertrend_2d(
                H, L, C, int(period), float(mult)
            )
        for af, max_af in requests.get("sar", set()):
            matrices[f"sar_{af}_{max_af}"] = sar_2d(H, L, C, float(af), float(max_af))
        for rsi_len, streak_len, rank_len in requests.get("crsi", set()):
            matrices[f"crsi_{rsi_len}_{streak_len}_{rank_len}"] = crsi_2d(
                C, rsi_len, streak_len, rank_len
            )
        for length, rsi_length, k, d in requests.get("stochrsi", set()):
            matrices[f"stochrsi_{length}_{rsi_length}_{k}_{d}"] = stochrsi_2d(
                C, length, rsi_length, k, d
            )

        # Bollinger Bands
        for period, k in requests.get("bb", set()):
            ma = sma_2d(C, period, uab, dtype)
            sd = stddev_2d(C, period, uab, dtype)
            matrices[f"bbmid_{period}_{k}"] = ma
            matrices[f"bbtop_{period}_{k}"] = (ma + k * sd).astype(dtype)
            matrices[f"bbbot_{period}_{k}"] = (ma - k * sd).astype(dtype)
        for period, k in requests.get("bbpct", set()):
            if f"bbtop_{period}_{k}" not in matrices:
                ma = sma_2d(C, period, uab)
                sd = stddev_2d(C, period, uab)
                matrices[f"bbtop_{period}_{k}"] = (ma + k * sd).astype(np.float32)
                matrices[f"bbbot_{period}_{k}"] = (ma - k * sd).astype(np.float32)
            top = matrices[f"bbtop_{period}_{k}"]
            bot = matrices[f"bbbot_{period}_{k}"]
            with np.errstate(invalid="ignore", divide="ignore"):
                matrices[f"bbpct_{period}_{k}"] = np.where(
                    top != bot, (C - bot) / (top - bot), 0.5
                ).astype(np.float32)
        for period, k in requests.get("bbwidth", set()):
            if f"bbtop_{period}_{k}" not in matrices:
                ma = sma_2d(C, period, uab)
                sd = stddev_2d(C, period, uab)
                matrices[f"bbtop_{period}_{k}"] = (ma + k * sd).astype(np.float32)
                matrices[f"bbbot_{period}_{k}"] = (ma - k * sd).astype(np.float32)
                matrices[f"bbmid_{period}_{k}"] = ma
            top = matrices[f"bbtop_{period}_{k}"]
            bot = matrices[f"bbbot_{period}_{k}"]
            mid = matrices.get(f"bbmid_{period}_{k}", sma_2d(C, period, uab))
            with np.errstate(invalid="ignore", divide="ignore"):
                matrices[f"bbwidth_{period}_{k}"] = np.where(
                    mid != 0, (top - bot) / mid, 0.0
                ).astype(np.float32)
        for len1, len2, mult in requests.get("bbtrend", set()):
            matrices[f"bbtrend_{len1}_{len2}_{mult}"] = bbtrend_2d(
                C, len1, len2, mult, uab
            )

        # --- Tier 1 extended: stoch, dema, tema ---
        for length, avg in requests.get("stoc", set()):
            matrices[f"stoc_{length}_{avg}"] = stoch_2d(H, L, C, length, avg, uab)

        for period in requests.get("cci", set()):
            matrices[f"cci_{period}"] = cci_2d(H, L, C, period, uab, dtype)

        for period in requests.get("dema", set()):
            matrices[f"dema_{period}"] = dema_2d(C, period, dtype)

        for period in requests.get("tema", set()):
            matrices[f"tema_{period}"] = tema_2d(C, period, dtype)

        # MACD family
        for fast, slow in requests.get("macd", set()):
            ema_fast = ema_2d(C, fast, dtype)
            ema_slow = ema_2d(C, slow, dtype)
            matrices[f"macd_{fast}_{slow}"] = (ema_fast - ema_slow).astype(dtype)
        for fast, slow, signal in requests.get("macds", set()):
            key = f"macd_{fast}_{slow}"
            if key not in matrices:
                matrices[key] = (ema_2d(C, fast, dtype) - ema_2d(C, slow, dtype)).astype(dtype)
            matrices[f"macds_{fast}_{slow}_{signal}"] = ema_2d(_missing_like(C, matrices[key]), signal, dtype)
        for fast, slow, signal in requests.get("macdh", set()):
            macd_key = f"macd_{fast}_{slow}"
            macds_key = f"macds_{fast}_{slow}_{signal}"
            if macd_key not in matrices:
                matrices[macd_key] = (ema_2d(C, fast, dtype) - ema_2d(C, slow, dtype)).astype(dtype)
            if macds_key not in matrices:
                matrices[macds_key] = ema_2d(_missing_like(C, matrices[macd_key]), signal, dtype)
            matrices[f"macdh_{fast}_{slow}_{signal}"] = (
                matrices[macd_key] - matrices[macds_key]
            ).astype(dtype)

        # --- Counting/streak indicators ---
        for period in requests.get("down_days", set()):
            delta = np.zeros_like(C, dtype=dtype)
            delta[1:] = np.where(C[1:] < C[:-1], 1.0, 0.0).astype(dtype)
            matrices[f"down_days_{period}"] = roll_sum_2d(delta, period, uab, dtype)
        for period in requests.get("up_days", set()):
            delta = np.zeros_like(C, dtype=dtype)
            delta[1:] = np.where(C[1:] > C[:-1], 1.0, 0.0).astype(dtype)
            matrices[f"up_days_{period}"] = roll_sum_2d(delta, period, uab, dtype)

        # --- Window, statistic and own-bar families ---
        for period in requests.get("wma", set()):
            matrices[f"wma_{period}"] = _wma_2d(raw["C"], period, dtype)
        for period in requests.get("vwma", set()):
            matrices[f"vwma_{period}"] = _vwma_2d(raw["C"], raw["V"], period, dtype)
        for period in requests.get("since_high", set()):
            matrices[f"since_high_{period}"] = _bars_since_high_2d(raw["H"], period, dtype)
        for period in requests.get("since_low", set()):
            matrices[f"since_low_{period}"] = _bars_since_low_2d(raw["L"], period, dtype)
        for period in requests.get("down_days_in_row", set()):
            matrices[f"down_days_in_row_{period}"] = _down_days_in_row_2d(raw["C"], period, dtype)
        for period in requests.get("up_days_in_row", set()):
            matrices[f"up_days_in_row_{period}"] = _up_days_in_row_2d(raw["C"], period, dtype)
        single_base = {
            "sumsq_base": ("sumsq", lambda a, p: _sumsq_2d(a, p, dtype, use_available_bars=uab)),
            "kurtosis_base": ("kurtosis", lambda a, p: _kurtosis_2d(a, p, dtype, use_available_bars=uab)),
            "skewness_base": ("skewness", lambda a, p: _skewness_2d(a, p, dtype, use_available_bars=uab)),
            "stderr_base": ("stderr", lambda a, p: _stderr_2d(a, p, dtype)),
            "rsquared_base": ("rsquared", lambda a, p: _rsquared_2d(a, p, dtype)),
            "slope_base": ("slope", lambda a, p: _slope_2d(a, p, dtype)),
            "linreg_base": ("linreg", lambda a, p: _linreg_2d(a, p, dtype)),
        }
        for family, (prefix, kernel) in single_base.items():
            for base, periods in (requests.get(family, {}) or {}).items():
                if base in raw:
                    for p in periods:
                        matrices[f"{prefix}_{base}_{p}"] = kernel(raw[base], p)
        pair_base = {
            "correl_base": ("correl", _correl_2d),
            "beta_base": ("beta", _beta_2d),
            "stderr_pair_base": ("stderr", _stderr_pair_2d),
            "spearman_base": ("spearman", _spearman_2d),
        }
        for family, (prefix, kernel) in pair_base.items():
            for (b1, b2), periods in (requests.get(family, {}) or {}).items():
                if b1 in raw and b2 in raw:
                    for p in periods:
                        matrices[f"{prefix}_{b1}_{b2}_{p}"] = kernel(raw[b1], raw[b2], p, dtype)
        for ta_name in requests.get("ta_names", set()) or set():
            matrices[ta_name] = compute_ta_matrix(
                ta_name, O=raw["O"], H=raw["H"], L=raw["L"], C=raw["C"], V=raw["V"], np_dtype=np.dtype(dtype),
            )

        # Bare names collect_indicator_requests maps onto these families.
        if 14 in requests.get("rsi", set()):
            matrices["rsi"] = matrices["rsi_14"]
        if 20 in requests.get("ma_volume", set()):
            with np.errstate(invalid="ignore", divide="ignore"):
                matrices["volume_ratio"] = (V / matrices["ma_volume_20"]).astype(dtype)
        for period in requests.get("lowest", set()):
            matrices[f"LOW_{period}"] = matrices[f"lowest_{period}"]
        for period in requests.get("highest", set()):
            matrices[f"HIGH_{period}"] = matrices[f"highest_{period}"]
        for period in requests.get("vol_rank", set()):
            matrices[f"VolRank_{period}"] = matrices[f"vol_rank_{period}"]
        for period, k in requests.get("bb", set()):
            if float(k) == 2.0:
                matrices[f"bb_middle_{period}"] = matrices[f"bbmid_{period}_{k}"]
                matrices[f"bb_upper_{period}"] = matrices[f"bbtop_{period}_{k}"]
                matrices[f"bb_lower_{period}"] = matrices[f"bbbot_{period}_{k}"]

        return cls(D=D, N=N, matrices=matrices)


# ═══════════════════════════════════════════════════════════════════════════════
# Window, statistic and own-bar kernels
# ═══════════════════════════════════════════════════════════════════════════════
# These take an explicit output ``dtype``. The registry's single-series post-process path
# (indicator_registry), rt_funcs and the cache's window/statistic families use them.


def _sma_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = True) -> np.ndarray:
    """Current-bar inclusive SMA.

    - When use_available_bars=True (legacy PhotonTest behaviour): compute the mean
      over available finite values in the trailing window.
    - When use_available_bars=False (RealTest default): require a full window of
      finite values; otherwise return NaN.
    """
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if window <= 1:
        return arr.astype(dtype, copy=True)
    w = int(window)
    idx = np.arange(D, dtype=np.int32)
    for j in range(N):
        x = np.asarray(arr[:, j], dtype=np.float64)
        if x.size == 0:
            continue
        valid = ~np.isnan(x)
        if not np.any(valid):
            continue
        filled = np.where(valid, x, 0.0)
        csum = np.cumsum(filled)
        ccount = np.cumsum(valid.astype(np.float64))
        start_idx = np.maximum(0, idx - w + 1)
        prev_idx = start_idx - 1
        prev_sum = np.zeros(D, dtype=np.float64)
        prev_cnt = np.zeros(D, dtype=np.float64)
        valid_prev = prev_idx >= 0
        if np.any(valid_prev):
            prev_sum[valid_prev] = csum[prev_idx[valid_prev]]
            prev_cnt[valid_prev] = ccount[prev_idx[valid_prev]]
        window_sum = csum - prev_sum
        window_cnt = ccount - prev_cnt
        with np.errstate(invalid="ignore", divide="ignore"):
            if use_available_bars:
                vals = np.where(window_cnt > 0, window_sum / window_cnt, np.nan)
            else:
                vals = np.where(window_cnt == w, window_sum / window_cnt, np.nan)
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _ema_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if window <= 1:
        return arr.astype(dtype, copy=True)
    alpha = 2.0 / (window + 1.0)
    y = np.full((D, N), np.nan, dtype=np.float64)
    _ema_kernel(np.asarray(arr), float(alpha), int(window), y)
    out[:] = y.astype(dtype, copy=False)
    return out


@nb.njit(cache=True, nogil=True)
def _ema_kernel(arr: np.ndarray, alpha: float, period: int, y: np.ndarray) -> None:
    """EMA seeded like RealTest's measured EMA (tt_rules/a): the running mean of a symbol's first
    ``period`` values, then the recursion. From the period-th value on it equals the SMA-seeded EMA;
    the earlier bars use the bars available, as the Wilder smoothings do. A first-value seed biased
    EMA(200) for about 200 bars (Wave D16)."""
    d, n = arr.shape
    for j in range(n):
        count = 0
        total = 0.0
        prev = np.nan
        for t in range(d):
            xv = float(arr[t, j])
            # A missing bar carries the previous value, as realtest_ema_2d does.
            if np.isnan(xv):
                y[t, j] = prev
                continue
            if count < period:
                total += xv
                count += 1
                prev = total / count
            else:
                prev = alpha * xv + (1.0 - alpha) * prev
            y[t, j] = prev


def _missing_like(source: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` with NaN wherever ``source`` has a missing bar.

    A second EMA level (DEMA, TEMA, MACD signal) must skip the bars the first
    level carried over, so it updates on the symbol's own bars only.
    """
    return np.where(np.isnan(source), np.nan, values)


def own_bar_gains_losses(close: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """RSI gains and losses from each symbol's own bars (float64).

    Each close is compared with the symbol's previous own close, so a missing
    bar neither counts as a zero move nor hides the move across it. Missing
    bars are NaN (the Wilder average carries over them); a symbol's first bar
    is a zero move, as row 0 always was.
    """
    c = np.asarray(close, dtype=np.float64)
    present = ~np.isnan(c)
    rows = np.where(present, np.arange(c.shape[0])[:, None], -1)
    last = np.maximum.accumulate(rows, axis=0)
    prev_row = np.vstack([np.full((1, c.shape[1]), -1), last[:-1]])
    prev = np.take_along_axis(c, np.maximum(prev_row, 0), axis=0)
    delta = np.where(prev_row >= 0, c - prev, 0.0)
    gain = np.where(present, np.where(delta > 0, delta, 0.0), np.nan)
    loss = np.where(present, np.where(delta < 0, -delta, 0.0), np.nan)
    return gain, loss


def _roc_2d(arr: np.ndarray, period: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 0 or D == 0:
        return out
    p = period
    with np.errstate(invalid="ignore", divide="ignore"):
        out[p:, :] = (arr[p:, :] / arr[:-p, :] - 1.0) * 100.0
    if use_available_bars:
        _roc_from_first_bar(out, arr, period, dtype)
    return out


def _athc_2d(arr: np.ndarray, dtype) -> np.ndarray:
    # fmax skips missing bars; rows before the first close stay NaN.
    out = np.fmax.accumulate(np.asarray(arr, dtype=np.float64), axis=0)
    return out.astype(dtype, copy=False)


def _ker_2d(arr: np.ndarray, period: int, dtype) -> np.ndarray:
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 0 or D == 0:
        return out
    prev = np.vstack([np.full((1, N), np.nan, dtype=np.float64), arr[:-1, :].astype(np.float64)])
    abs_change = np.abs(arr.astype(np.float64) - prev)
    path = _roll_sum_2d(abs_change, period, np.float64, use_available_bars=False)
    with np.errstate(invalid="ignore", divide="ignore"):
        net = np.abs(arr[period:, :].astype(np.float64) - arr[:-period, :].astype(np.float64))
        out[period:, :] = np.where(path[period:, :] != 0.0, net / path[period:, :], np.nan)
    return out.astype(dtype, copy=False)


def _rsi_wilder_2d(close: np.ndarray, window: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    """RSI using Wilder's RMA smoothing for gains and losses."""
    avg_gain, avg_loss = _rsi_wilder_avgs_2d(close, window, use_available_bars=use_available_bars)
    # When avg_loss==0 and avg_gain>0 → RSI=100 (pure uptrend).
    # When both==0 → RSI=50 (no movement).
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(
            avg_loss != 0,
            100.0 - (100.0 / (1.0 + avg_gain / avg_loss)),
            np.where(avg_gain > 0, 100.0, 50.0),
        )
    return rsi.astype(dtype, copy=False)


def _rsi_wilder_avgs_2d(close: np.ndarray, window: int, use_available_bars: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    gain, loss = own_bar_gains_losses(close)
    avg_gain = _wilder_ema_2d(gain, window, np.float64, use_available_bars=use_available_bars)
    avg_loss = _wilder_ema_2d(loss, window, np.float64, use_available_bars=use_available_bars)
    return avg_gain, avg_loss


def _rrsi_2d(close: np.ndarray, period: int, level: np.ndarray | float, dtype, use_available_bars: bool = True) -> np.ndarray:
    """Reverse RSI target price using the prior Wilder RSI state over close."""
    c = np.asarray(close, dtype=np.float64)
    out = np.full(c.shape, np.nan, dtype=np.float64)
    if c.size == 0:
        return out.astype(dtype, copy=False)

    lvl = np.asarray(level, dtype=np.float64)
    if lvl.shape != c.shape:
        if lvl.ndim == 0:
            lvl = np.full(c.shape, float(lvl), dtype=np.float64)
        else:
            lvl = np.broadcast_to(lvl, c.shape).astype(np.float64, copy=False)

    avg_gain, avg_loss = _rsi_wilder_avgs_2d(c, period, use_available_bars=use_available_bars)
    scale = float(int(period) - 1)

    for i in range(1, c.shape[0]):
        prev_close = c[i - 1, :]
        prev_gain = avg_gain[i - 1, :] * scale
        prev_loss = avg_loss[i - 1, :] * scale
        target = lvl[i, :]

        valid = (
            np.isfinite(prev_close)
            & np.isfinite(prev_gain)
            & np.isfinite(prev_loss)
            & np.isfinite(target)
        )
        if not np.any(valid):
            continue

        prev_close_row = prev_close[valid]
        prev_gain_row = prev_gain[valid]
        prev_loss_row = prev_loss[valid]
        target_row = target[valid]
        out_row = np.full(target_row.shape, np.nan, dtype=np.float64)

        finite_targets = (target_row > 0.0) & (target_row < 100.0)
        if np.any(finite_targets):
            close_f = prev_close_row[finite_targets]
            gain_f = prev_gain_row[finite_targets]
            loss_f = prev_loss_row[finite_targets]
            target_f = target_row[finite_targets]
            prices = np.full(target_f.shape, np.nan, dtype=np.float64)

            flat_state = np.isclose(gain_f, 0.0) & np.isclose(loss_f, 0.0)
            flat_match = flat_state & np.isclose(target_f, 50.0)
            prices[flat_match] = close_f[flat_match]

            dynamic = ~flat_state
            if np.any(dynamic):
                close_d = close_f[dynamic]
                gain_d = prev_gain_row[finite_targets][dynamic]
                loss_d = prev_loss_row[finite_targets][dynamic]
                target_d = target_f[dynamic]
                rs_target = target_d / (100.0 - target_d)
                up_delta = rs_target * loss_d - gain_d
                down_delta = loss_d - (gain_d / rs_target)
                use_up = up_delta >= 0.0
                delta = np.where(use_up, up_delta, down_delta)
                valid_delta = np.where(use_up, up_delta >= 0.0, down_delta <= 0.0)
                prices[dynamic] = np.where(valid_delta, close_d + delta, np.nan)

            out_row[finite_targets] = prices

        out[i, valid] = out_row

    return out.astype(dtype, copy=False)


def _roll_min_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = True) -> np.ndarray:
    """Rolling min via monotonic deque per column (O(D)).

    If use_available_bars=False, require a full window of finite values; otherwise
    return NaN (RealTest default).
    """
    if window <= 1:
        return arr.astype(dtype, copy=True)
    out = np.full(arr.shape, np.nan, dtype=dtype)
    _roll_extrema_kernel(np.asarray(arr), int(window), use_available_bars, False, out)
    return out


def _roll_max_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = True) -> np.ndarray:
    """Rolling max via monotonic deque per column (O(D)).

    If use_available_bars=False, require a full window of finite values; otherwise
    return NaN (RealTest default).
    """
    if window <= 1:
        return arr.astype(dtype, copy=True)
    out = np.full(arr.shape, np.nan, dtype=dtype)
    _roll_extrema_kernel(np.asarray(arr), int(window), use_available_bars, True, out)
    return out


@nb.njit(cache=True, nogil=True)
def _roll_extrema_kernel(
    arr: np.ndarray,
    window: int,
    use_available_bars: bool,
    maximum: bool,
    out: np.ndarray,
) -> None:
    """Monotonic index queue with the existing finite/full-window rules."""
    d, n = arr.shape
    for j in range(n):
        indices = np.empty(d, dtype=np.int64)
        head = 0
        tail = 0
        valid_count = 0
        for i in range(d):
            leaving = i - window
            if leaving >= 0 and np.isfinite(arr[leaving, j]):
                valid_count -= 1
            while head < tail and indices[head] <= leaving:
                head += 1
            value = arr[i, j]
            if np.isfinite(value):
                valid_count += 1
                while head < tail:
                    previous = arr[indices[tail - 1], j]
                    if (previous <= value) if maximum else (previous >= value):
                        tail -= 1
                    else:
                        break
                indices[tail] = i
                tail += 1
            if head < tail and (use_available_bars or valid_count == window):
                out[i, j] = arr[indices[head], j]


def _roll_sum_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    """Rolling sum using cumulative sums per column (O(D)).

    RealTest-style Sum(x, n) semantics: sum of last n values.
    Returns NaN for rows where the full window is not yet available unless
    ``use_available_bars`` is enabled.
    """
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w <= 0:
        return out
    if w == 1:
        return arr.astype(dtype, copy=True)
    x = np.asarray(arr, dtype=np.float64)
    isnan = np.isnan(x)
    x_filled = np.where(isnan, 0.0, x)
    csum = np.empty((D + 1, N), dtype=np.float64)
    csum[0, :] = 0.0
    np.cumsum(x_filled, axis=0, out=csum[1:, :])
    ccount = np.empty((D + 1, N), dtype=np.int32)
    ccount[0, :] = 0
    np.cumsum((~isnan).astype(np.int32), axis=0, out=ccount[1:, :])
    if use_available_bars:
        end_idx = np.arange(1, D + 1)
        start_idx = np.maximum(0, end_idx - w)
        sums = csum[end_idx, :] - csum[start_idx, :]
        counts = ccount[end_idx, :] - ccount[start_idx, :]
        np.copyto(out, sums, where=counts > 0)
    elif D >= w:
        sums = csum[w:, :] - csum[:-w, :]
        counts = ccount[w:, :] - ccount[:-w, :]
        np.copyto(out[w - 1:, :], sums, where=counts == w)
    return out


def _sumsq_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    """Rolling sum of squared values over the lookback window."""
    x = np.asarray(arr, dtype=np.float64)
    return _roll_sum_2d(x * x, window, dtype, use_available_bars=use_available_bars)


def _stddev_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    """RealTest-style StdDev: rolling standard deviation (population).
    
    Wrapper around _roll_std_2d for expression compatibility.
    """
    return _roll_std_2d(arr, window, dtype, use_available_bars=use_available_bars)


def _bars_since_high_2d(H: np.ndarray, window: int, dtype) -> np.ndarray:
    """Helper: bars since highest high in window (SinceHigh pattern).
    
    Returns how many bars ago the highest high occurred.
    """
    D, N = H.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window if window > 0 else D
    for j in range(N):
        x = H[:, j]
        vals = np.empty(D, dtype=np.float64)
        for i in range(D):
            start = max(0, i - w + 1)
            window_vals = x[start:i + 1]
            if np.all(np.isnan(window_vals)):
                vals[i] = np.nan
                continue
            # Find index of max (most recent if tie)
            valid_mask = ~np.isnan(window_vals)
            if not np.any(valid_mask):
                vals[i] = np.nan
                continue
            max_val = np.nanmax(window_vals)
            # Find last occurrence of max
            for k in range(len(window_vals) - 1, -1, -1):
                if window_vals[k] == max_val:
                    vals[i] = float(len(window_vals) - 1 - k)
                    break
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _bars_since_low_2d(L: np.ndarray, window: int, dtype) -> np.ndarray:
    """Helper: bars since lowest low in window (SinceLow pattern).
    
    Returns how many bars ago the lowest low occurred.
    """
    D, N = L.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window if window > 0 else D
    for j in range(N):
        x = L[:, j]
        vals = np.empty(D, dtype=np.float64)
        for i in range(D):
            start = max(0, i - w + 1)
            window_vals = x[start:i + 1]
            if np.all(np.isnan(window_vals)):
                vals[i] = np.nan
                continue
            valid_mask = ~np.isnan(window_vals)
            if not np.any(valid_mask):
                vals[i] = np.nan
                continue
            min_val = np.nanmin(window_vals)
            # Find last occurrence of min
            for k in range(len(window_vals) - 1, -1, -1):
                if window_vals[k] == min_val:
                    vals[i] = float(len(window_vals) - 1 - k)
                    break
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _trueinrow_2d(cond: np.ndarray, window: int, dtype) -> np.ndarray:
    """RealTest-style TrueInRow: count of consecutive bars where condition was true.
    
    TrueInRow(condition, count) - counts consecutive true bars from current backwards.
    - Evaluates from current bar backwards
    - Stops when FALSE is found or count bars checked
    - Returns 0 if condition is currently false
    - Returns 1 if only current bar is true
    
    If window=0 or None, checks all previous bars (no limit).
    """
    D, N = cond.shape
    out = np.full((D, N), 0.0, dtype=dtype)
    w = window if window > 0 else D
    # Convert condition to boolean (treat NaN as False)
    cond_bool = np.where(np.isnan(cond), False, cond != 0)
    for j in range(N):
        x = cond_bool[:, j]
        vals = np.zeros(D, dtype=np.float64)
        for i in range(D):
            # Count backwards from current bar
            count = 0
            limit = max(0, i - w + 1)
            for k in range(i, limit - 1, -1):
                if x[k]:
                    count += 1
                else:
                    break
            vals[i] = float(count)
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _down_days_in_row_2d(C: np.ndarray, window: int, dtype) -> np.ndarray:
    """Helper: consecutive down days (C < C[1]) from current bar.
    
    Precomputed helper for common pattern: TrueInRow(C < C[1], n)
    """
    D, N = C.shape
    # C < C[1] comparison
    C_prev = np.vstack([np.full((1, N), np.nan), C[:-1, :]])
    down = (C < C_prev).astype(np.float64)
    return _trueinrow_2d(down, window, dtype)


def _up_days_in_row_2d(C: np.ndarray, window: int, dtype) -> np.ndarray:
    """Helper: consecutive up days (C > C[1]) from current bar.
    
    Precomputed helper for common pattern: TrueInRow(C > C[1], n)
    """
    D, N = C.shape
    # C > C[1] comparison
    C_prev = np.vstack([np.full((1, N), np.nan), C[:-1, :]])
    up = (C > C_prev).astype(np.float64)
    return _trueinrow_2d(up, window, dtype)


def _bollinger_stats_2d(series: np.ndarray, period: int, *, use_available_bars: bool = False) -> tuple[np.ndarray, np.ndarray]:
    mean = _sma_2d(series, period, np.float64, use_available_bars=use_available_bars)
    std = _roll_std_2d(series, period, np.float64, use_available_bars=use_available_bars)
    return mean, std


def _bbtopf_2d(series: np.ndarray, period: int, mult: float, dtype,
               use_available_bars: bool = False) -> np.ndarray:
    mean, std = _bollinger_stats_2d(series, period, use_available_bars=use_available_bars)
    return (mean + float(mult) * std).astype(dtype, copy=False)


def _bbbotf_2d(series: np.ndarray, period: int, mult: float, dtype,
               use_available_bars: bool = False) -> np.ndarray:
    mean, std = _bollinger_stats_2d(series, period, use_available_bars=use_available_bars)
    return (mean - float(mult) * std).astype(dtype, copy=False)


def _bbpctf_2d(series: np.ndarray, period: int, mult: float, dtype,
               use_available_bars: bool = False) -> np.ndarray:
    """RealTest-style BBPctF over an arbitrary series."""
    bb_top = _bbtopf_2d(series, period, mult, np.float64, use_available_bars=use_available_bars)
    bb_bot = _bbbotf_2d(series, period, mult, np.float64, use_available_bars=use_available_bars)
    width = bb_top - bb_bot
    with np.errstate(divide='ignore', invalid='ignore'):
        bbpct = np.where(width > 0, (series - bb_bot) / width, np.nan)
    return bbpct.astype(dtype, copy=False)


def _bbwidthf_2d(series: np.ndarray, period: int, mult: float, dtype,
                 use_available_bars: bool = False) -> np.ndarray:
    """RealTest-style BBWidthF over an arbitrary series."""
    mean, _ = _bollinger_stats_2d(series, period, use_available_bars=use_available_bars)
    bb_top = _bbtopf_2d(series, period, mult, np.float64, use_available_bars=use_available_bars)
    bb_bot = _bbbotf_2d(series, period, mult, np.float64, use_available_bars=use_available_bars)
    width = bb_top - bb_bot
    with np.errstate(divide='ignore', invalid='ignore'):
        bbwidth = np.where(mean != 0, 100.0 * width / mean, np.nan)
    return bbwidth.astype(dtype, copy=False)


def _bbtrendf_2d(series: np.ndarray, len1: int, len2: int, mult: float, dtype,
                 use_available_bars: bool = False) -> np.ndarray:
    """RealTest-style BBTrendF over an arbitrary series."""
    mean1, _ = _bollinger_stats_2d(series, len1, use_available_bars=use_available_bars)
    top1 = _bbtopf_2d(series, len1, mult, np.float64, use_available_bars=use_available_bars)
    bot1 = _bbbotf_2d(series, len1, mult, np.float64, use_available_bars=use_available_bars)

    top2 = _bbtopf_2d(series, len2, mult, np.float64, use_available_bars=use_available_bars)
    bot2 = _bbbotf_2d(series, len2, mult, np.float64, use_available_bars=use_available_bars)

    lower = np.abs(bot1 - bot2)
    upper = np.abs(top1 - top2)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.where(mean1 != 0, (lower - upper) / mean1, np.nan)
    return out.astype(dtype, copy=False)


def _variance_2d(arr: np.ndarray, window: int, dtype,
                 use_available_bars: bool = False) -> np.ndarray:
    """Population rolling variance using the same window semantics as StdDev."""
    std = _roll_std_2d(arr, window, np.float64, use_available_bars=use_available_bars)
    return np.square(std, dtype=np.float64).astype(dtype, copy=False)


def _esd_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
    """Exponential standard deviation using EMA for mean and squared deviations."""
    arr64 = np.asarray(arr, dtype=np.float64)
    mean = _ema_2d(arr64, window, np.float64)
    sq_diff = np.square(arr64 - mean, dtype=np.float64)
    exp_var = _ema_2d(sq_diff, window, np.float64)
    with np.errstate(invalid='ignore'):
        return np.sqrt(exp_var).astype(dtype, copy=False)


def _aesd_2d(arr: np.ndarray, factor: np.ndarray, dtype) -> np.ndarray:
    """Adaptive exponential standard deviation using a bar-by-bar count factor.

    The factor input is interpreted as an EMA-style count, so each bar uses
    ``alpha = 2 / (count + 1)`` for both the mean and squared-difference EMA.
    """
    arr64 = np.asarray(arr, dtype=np.float64)
    factor64 = np.asarray(factor, dtype=np.float64)
    if arr64.shape != factor64.shape:
        raise ValueError("AESD factor matrix must match the source series shape")

    D, N = arr64.shape
    out = np.full((D, N), np.nan, dtype=np.float64)
    for j in range(N):
        x = arr64[:, j]
        counts = factor64[:, j]
        prev_mean = np.nan
        prev_var = np.nan
        for i in range(D):
            xv = x[i]
            count = counts[i]
            if not np.isfinite(xv):
                continue
            if np.isnan(prev_mean):
                prev_mean = xv
                prev_var = 0.0
                out[i, j] = 0.0
                continue
            if not np.isfinite(count) or count <= 0:
                continue
            alpha = 2.0 / (count + 1.0)
            alpha = min(1.0, max(0.0, alpha))
            prev_mean = prev_mean + alpha * (xv - prev_mean)
            sq_diff = (xv - prev_mean) ** 2
            prev_var = prev_var + alpha * (sq_diff - prev_var)
            out[i, j] = np.sqrt(prev_var) if prev_var >= 0 else np.nan
    return out.astype(dtype, copy=False)


def _on_own_bars(kernel, *arrays: np.ndarray) -> np.ndarray:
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


def _own_bars(inputs: int):
    """Decorate ``kernel(array_1, ..., array_inputs, *params)`` with _on_own_bars."""
    def decorate(kernel):
        @functools.wraps(kernel)
        def run(*args, **kwargs):
            arrays = [np.asarray(a) for a in args[:inputs]]
            return _on_own_bars(lambda *bars: kernel(*bars, *args[inputs:], **kwargs), *arrays)
        return run
    return decorate


@_own_bars(2)
def _vwma_2d(C: np.ndarray, V: np.ndarray, window: int, dtype) -> np.ndarray:
    """RealTest-style VWMA: Volume-Weighted Moving Average.
    
    VWMA = Sum(C * V, n) / Sum(V, n)
    
    Uses efficient rolling sum approach.
    """
    D, N = C.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w <= 0:
        return out
    # Compute C * V
    cv = C.astype(np.float64) * V.astype(np.float64)
    v = V.astype(np.float64)
    for j in range(N):
        cv_col = cv[:, j]
        v_col = v[:, j]
        # Handle NaNs
        cv_filled = np.where(np.isnan(cv_col), 0.0, cv_col)
        v_filled = np.where(np.isnan(v_col), 0.0, v_col)
        cv_isnan = np.isnan(cv_col) | np.isnan(v_col)
        # Cumulative sums
        cv_csum = np.cumsum(cv_filled)
        v_csum = np.cumsum(v_filled)
        valid = (~cv_isnan).astype(np.int32)
        ccount = np.cumsum(valid)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            cv_sum = cv_csum[i] - (cv_csum[i - w] if i - w >= 0 else 0.0)
            v_sum = v_csum[i] - (v_csum[i - w] if i - w >= 0 else 0.0)
            cnt = ccount[i] - (ccount[i - w] if i - w >= 0 else 0)
            if cnt == w and v_sum > 0:
                vals[i] = cv_sum / v_sum
        out[:, j] = vals.astype(dtype, copy=False)
    return out


@_own_bars(1)
def _slope_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
    """RealTest-style Slope: Linear regression slope over lookback window.
    
    Returns the slope of the least-squares regression line fit to the last n values.
    Slope is in units of value change per bar.
    """
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 2:
        return out
    # Precompute x values (0, 1, 2, ..., w-1)
    x = np.arange(w, dtype=np.float64)
    x_mean = x.mean()
    x_var = np.sum((x - x_mean) ** 2)
    for j in range(N):
        y_col = arr[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            y = y_col[i - w + 1: i + 1]
            if np.any(np.isnan(y)):
                continue
            y_mean = y.mean()
            cov = np.sum((x - x_mean) * (y - y_mean))
            slope = cov / x_var if x_var > 0 else 0.0
            vals[i] = slope
        out[:, j] = vals.astype(dtype, copy=False)
    return out


@_own_bars(2)
def _correl_2d(arr1: np.ndarray, arr2: np.ndarray, window: int, dtype) -> np.ndarray:
    """Pearson's correlation coefficient between two series over a rolling window.
    
    Correl = Cov(X,Y) / (Std(X) * Std(Y))
    """
    D, N = arr1.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 2:
        return out
    for j in range(N):
        x_col = arr1[:, j].astype(np.float64)
        y_col = arr2[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            x = x_col[i - w + 1: i + 1]
            y = y_col[i - w + 1: i + 1]
            if np.any(np.isnan(x)) or np.any(np.isnan(y)):
                continue
            x_mean = x.mean()
            y_mean = y.mean()
            cov = np.sum((x - x_mean) * (y - y_mean))
            std_x = np.sqrt(np.sum((x - x_mean) ** 2))
            std_y = np.sqrt(np.sum((y - y_mean) ** 2))
            # A flat window is undefined and stays NaN, as native RealTest Correl.
            if std_x > 0 and std_y > 0:
                vals[i] = cov / (std_x * std_y)
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _average_ranks_1d(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg_rank = (float(start + 1) + float(end)) / 2.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


@_own_bars(2)
def _spearman_2d(arr1: np.ndarray, arr2: np.ndarray, window: int, dtype) -> np.ndarray:
    """Spearman rank correlation between two series over a rolling window."""
    D, N = arr1.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 2:
        return out
    for j in range(N):
        x_col = arr1[:, j].astype(np.float64)
        y_col = arr2[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            x = x_col[i - w + 1: i + 1]
            y = y_col[i - w + 1: i + 1]
            if np.any(np.isnan(x)) or np.any(np.isnan(y)):
                continue
            x_rank = _average_ranks_1d(x)
            y_rank = _average_ranks_1d(y)
            x_dev = x_rank - x_rank.mean()
            y_dev = y_rank - y_rank.mean()
            denom = np.sqrt(np.sum(x_dev * x_dev) * np.sum(y_dev * y_dev))
            if denom > 0:
                vals[i] = np.sum(x_dev * y_dev) / denom
            else:
                vals[i] = 0.0
        out[:, j] = vals.astype(dtype, copy=False)
    return out


@_own_bars(2)
def _beta_2d(arr1: np.ndarray, arr2: np.ndarray, window: int, dtype) -> np.ndarray:
    """Rolling regression beta of arr1 against arr2 over a trailing window."""
    D, N = arr1.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 2:
        return out
    for j in range(N):
        x_col = arr1[:, j].astype(np.float64)
        y_col = arr2[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            x = x_col[i - w + 1: i + 1]
            y = y_col[i - w + 1: i + 1]
            if np.any(np.isnan(x)) or np.any(np.isnan(y)):
                continue
            x_mean = x.mean()
            y_mean = y.mean()
            y_dev = y - y_mean
            denom = np.sum(y_dev * y_dev)
            if denom > 0:  # a flat benchmark window stays NaN, like Correl
                vals[i] = np.sum((x - x_mean) * y_dev) / denom
        out[:, j] = vals.astype(dtype, copy=False)
    return out


@_own_bars(1)
def _rsquared_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
    """Rolling linear-regression R-squared of a series against time."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 2:
        return out
    x = np.arange(w, dtype=np.float64)
    x_mean = x.mean()
    x_dev = x - x_mean
    x_var = np.sum(x_dev * x_dev)
    if x_var <= 0.0:
        return out
    x_std = np.sqrt(x_var)
    for j in range(N):
        y_col = arr[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            y = y_col[i - w + 1: i + 1]
            if np.any(np.isnan(y)):
                continue
            y_mean = y.mean()
            y_dev = y - y_mean
            y_var = np.sum(y_dev * y_dev)
            if y_var <= 0.0:  # a flat window stays NaN, like Correl
                continue
            corr = np.sum(x_dev * y_dev) / (x_std * np.sqrt(y_var))
            vals[i] = corr * corr
        out[:, j] = vals.astype(dtype, copy=False)
    return out


@_own_bars(1)
def _stderr_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
    """Rolling regression standard error of a series against time."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 3:
        return out
    x = np.arange(w, dtype=np.float64)
    x_mean = x.mean()
    x_dev = x - x_mean
    x_var = np.sum(x_dev * x_dev)
    if x_var <= 0.0:
        return out
    for j in range(N):
        y_col = arr[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            y = y_col[i - w + 1 : i + 1]
            if np.any(np.isnan(y)):
                continue
            y_mean = y.mean()
            slope = np.sum(x_dev * (y - y_mean)) / x_var
            intercept = y_mean - slope * x_mean
            resid = y - (intercept + slope * x)
            vals[i] = np.sqrt(np.sum(resid * resid) / float(w - 2))
        out[:, j] = vals.astype(dtype, copy=False)
    return out


@_own_bars(2)
def _stderr_pair_2d(arr1: np.ndarray, arr2: np.ndarray, window: int, dtype) -> np.ndarray:
    """Rolling regression standard error of arr1 against arr2."""
    D, N = arr1.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 3:
        return out
    for j in range(N):
        y_col = arr1[:, j].astype(np.float64)
        x_col = arr2[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            y = y_col[i - w + 1 : i + 1]
            x = x_col[i - w + 1 : i + 1]
            if np.any(np.isnan(y)) or np.any(np.isnan(x)):
                continue
            x_mean = x.mean()
            y_mean = y.mean()
            x_dev = x - x_mean
            x_var = np.sum(x_dev * x_dev)
            if x_var <= 0.0:
                vals[i] = 0.0
                continue
            slope = np.sum(x_dev * (y - y_mean)) / x_var
            intercept = y_mean - slope * x_mean
            resid = y - (intercept + slope * x)
            vals[i] = np.sqrt(np.sum(resid * resid) / float(w - 2))
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _skewness_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    """Rolling population skewness, matching native RealTest and Excel SKEW.P."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 2:
        return out
    for j in range(N):
        col = arr[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(D):
            start = max(0, i - w + 1)
            x = col[start : i + 1]
            finite = x[np.isfinite(x)]
            cnt = finite.size
            if cnt < 2:
                continue
            if not use_available_bars and cnt != w:
                continue
            mean = float(np.mean(finite))
            centered = finite - mean
            m2 = float(np.mean(centered * centered))
            if m2 <= 0.0:
                continue
            m3 = float(np.mean(centered * centered * centered))
            g1 = m3 / (m2 ** 1.5)
            vals[i] = g1
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _kurtosis_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    """Rolling population excess kurtosis of a series over a lookback window."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 2:
        return out
    for j in range(N):
        col = arr[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(D):
            start = max(0, i - w + 1)
            x = col[start : i + 1]
            finite = x[np.isfinite(x)]
            cnt = finite.size
            if cnt < 2:
                continue
            if not use_available_bars and cnt != w:
                continue
            mean = float(np.mean(finite))
            centered = finite - mean
            m2 = float(np.mean(centered * centered))
            if m2 <= 0.0:
                vals[i] = 0.0
                continue
            m4 = float(np.mean(centered * centered * centered * centered))
            vals[i] = (m4 / (m2 * m2)) - 3.0
        out[:, j] = vals.astype(dtype, copy=False)
    return out


@_own_bars(1)
def _linreg_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
    """Linear regression endpoint value over lookback window.
    
    Returns the Y value of the regression line at the current bar (the endpoint).
    LinReg = intercept + slope * (window - 1)
    """
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 2:
        return out
    # Precompute x values (0, 1, 2, ..., w-1)
    x = np.arange(w, dtype=np.float64)
    x_mean = x.mean()
    x_var = np.sum((x - x_mean) ** 2)
    for j in range(N):
        y_col = arr[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            y = y_col[i - w + 1: i + 1]
            if np.any(np.isnan(y)):
                continue
            y_mean = y.mean()
            cov = np.sum((x - x_mean) * (y - y_mean))
            slope = cov / x_var if x_var > 0 else 0.0
            intercept = y_mean - slope * x_mean
            # Endpoint is at x = w - 1
            vals[i] = intercept + slope * (w - 1)
        out[:, j] = vals.astype(dtype, copy=False)
    return out


@_own_bars(1)
def _wma_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
    """Weighted Moving Average.
    
    WMA = Sum(i * arr[i], i=1..n) / Sum(i, i=1..n)
    Most recent bar has weight n, next has weight n-1, etc.
    """
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w < 1:
        return out
    # Weights: [1, 2, 3, ..., w] (most recent gets weight w)
    weights = np.arange(1, w + 1, dtype=np.float64)
    weight_sum = weights.sum()
    for j in range(N):
        col = arr[:, j].astype(np.float64)
        vals = np.empty(D, dtype=np.float64)
        vals[:] = np.nan
        for i in range(w - 1, D):
            x = col[i - w + 1: i + 1]
            if np.any(np.isnan(x)):
                continue
            vals[i] = np.sum(weights * x) / weight_sum
        out[:, j] = vals.astype(dtype, copy=False)
    return out


def _percentrank_2d(arr: np.ndarray, window: int, dtype) -> np.ndarray:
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
        return np.where(np.isnan(arr), np.nan, 100.0).astype(dtype)
    _percentrank_kernel(np.asarray(arr), int(w), out)
    return out


@nb.njit(cache=True, nogil=True)
def _percentrank_kernel(arr: np.ndarray, window: int, out: np.ndarray) -> None:
    """Sorted rolling window over each column's non-NaN bars in one call.

    The ring identifies the outgoing value; binary searches locate its removal
    and the new value's right insertion point (ties receive the highest rank).
    Skipping NaNs here preserves _on_own_bars semantics without Python column calls.
    """
    d, n = arr.shape
    if window > d:
        return
    for j in range(n):
        ordered = np.empty(window, dtype=arr.dtype)
        ring = np.empty(window, dtype=arr.dtype)
        count, slot = 0, 0
        for i in range(d):
            current = arr[i, j]
            if np.isnan(current):
                continue
            if count == window:
                outgoing = ring[slot]
                lo, hi = 0, count
                while lo < hi:
                    mid = (lo + hi) // 2
                    if ordered[mid] < outgoing:
                        lo = mid + 1
                    else:
                        hi = mid
                remove = lo
            lo, hi = 0, count
            while lo < hi:
                mid = (lo + hi) // 2
                if ordered[mid] <= current:
                    lo = mid + 1
                else:
                    hi = mid
            if count == window:
                # Remove and insert with one shift of the intervening segment.
                insert = lo - 1 if remove < lo else lo
                if remove < insert:
                    for k in range(remove, insert):
                        ordered[k] = ordered[k + 1]
                else:
                    for k in range(remove, insert, -1):
                        ordered[k] = ordered[k - 1]
            else:
                insert = lo
                for k in range(count, insert, -1):
                    ordered[k] = ordered[k - 1]
                count += 1
            ordered[insert] = current
            ring[slot] = current
            slot = (slot + 1) % window
            if count == window:
                rank = window - insert
                out[i, j] = 100.0 / (window - 1) * (window - rank)


def _roll_std_2d(arr: np.ndarray, window: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    """Rolling std (population) using cumulative sums per column (O(D))."""
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w <= 1 or D < w:
        return out
    x = arr.astype(np.float64)
    # Replace NaNs with 0 for sums; track count to adjust
    isnan = np.isnan(x)
    x_filled = np.where(isnan, 0.0, x)
    # cumsum along axis 0 accumulates each column sequentially, exactly as the
    # former per-column loop did.
    csum = np.cumsum(x_filled, axis=0)
    csum2 = np.cumsum(x_filled * x_filled, axis=0)
    ccount = np.cumsum((~isnan).astype(np.int32), axis=0)
    cnt = ccount.copy()
    cnt[w:] = ccount[w:] - ccount[:-w]
    keep = (cnt == w) | ((cnt >= 2) if use_available_bars else False)
    s = csum.copy()
    s2 = csum2.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        s[w:] = csum[w:] - csum[:-w]
        s2[w:] = csum2[w:] - csum2[:-w]
        mean = s / cnt
        var = (s2 / cnt) - (mean * mean)
    var = np.where(var > 0.0, var, 0.0)
    vals = np.where(keep, np.sqrt(var), np.nan)
    out[:] = vals.astype(dtype, copy=False)
    return out


def _wilder_ema_2d(arr: np.ndarray, period: int, dtype, use_available_bars: bool = False) -> np.ndarray:
    """Wilder-style RMA over 2D arrays.

    RealTest semantics for exponential smoothing:
    - When use_available_bars=True (RT default for exponentials — always on regardless
      of the UseAvailableBars setting): output expanding SMA for bars 0..period-2,
      then standard Wilder (SMA-seeded) from bar period-1 onwards.  This produces
      identical values to the standard calculation from bar period-1; early bars get
      an SMA estimate instead of NaN.  RT docs: "exponential calculations use however
      many bars are available" and "the length parameter (denominator) does not change."
    - When use_available_bars=False (legacy PhotonTest): require a full `period` of
      non-NaN inputs for the SMA seed before outputting.
    """
    D, N = arr.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    if period <= 1 or D == 0:
        return arr.astype(dtype, copy=True)
    p = int(period)
    seeds = np.full(N, np.nan, dtype=np.float64)
    if use_available_bars:
        starts = _first_valid_rows(arr if arr.dtype in (np.float32, np.float64) else arr.astype(np.float64))
    else:
        starts = np.full(N, -1, dtype=np.int64)
        for j in range(N):
            x = arr[:, j].astype(np.float64)
            valid_idx = np.where(~np.isnan(x))[0]
            if valid_idx.size == 0:
                continue
            start = int(valid_idx[0])
            first = start + p - 1
            if first >= D:
                continue
            window = x[start : first + 1]
            mask = ~np.isnan(window)
            if not mask.any():
                continue
            starts[j] = first
            seeds[j] = float(window[mask].mean())
    _wilder_ema_kernel(arr, out, p, starts, seeds, use_available_bars)
    return out


@nb.njit(cache=True, nogil=True)
def _first_valid_rows(arr: np.ndarray) -> np.ndarray:
    """Each column's first non-NaN row, -1 when it has none."""
    d, n = arr.shape
    starts = np.full(n, -1, dtype=np.int64)
    for j in range(n):
        for t in range(d):
            if not np.isnan(arr[t, j]):
                starts[j] = t
                break
    return starts


@nb.njit(cache=True, nogil=True)
def _wilder_ema_kernel(
    arr: np.ndarray, out: np.ndarray, period: int,
    starts: np.ndarray, seeds: np.ndarray, use_available_bars: bool,
) -> None:
    d, n = arr.shape
    fp = float(period)
    for j in range(n):
        start = starts[j]
        if start < 0:
            continue
        if use_available_bars:
            running_sum = 0.0
            count = 0
            prev = np.nan
            sma_end = min(start + period, d)
            for t in range(start, sma_end):
                xv = float(arr[t, j])
                if np.isnan(xv):
                    prev = running_sum / count if count > 0 else np.nan
                else:
                    running_sum += xv
                    count += 1
                    prev = running_sum / count
                out[t, j] = prev
            for t in range(sma_end, d):
                xv = float(arr[t, j])
                if np.isnan(prev):
                    prev = running_sum / count if count > 0 else 0.0
                if not np.isnan(xv):
                    prev = (prev * (period - 1) + xv) / fp
                out[t, j] = prev
        else:
            prev = seeds[j]
            out[start, j] = prev
            for t in range(start + 1, d):
                xv = float(arr[t, j])
                if np.isnan(prev):
                    prev = seeds[j]
                if not np.isnan(xv):
                    prev = (prev * (period - 1) + xv) / fp
                out[t, j] = prev


def _rma_2d(arr: np.ndarray, period: int, dtype, use_available_bars: bool = True) -> np.ndarray:
    return _wilder_ema_2d(arr, period, dtype, use_available_bars=use_available_bars)


@_own_bars(1)
def _vol_rank_2d(vol: np.ndarray, window: int, dtype) -> np.ndarray:
    D, N = vol.shape
    out = np.full((D, N), np.nan, dtype=dtype)
    w = window
    if w <= 1:
        return out
    # For each symbol independently, compute percentile rank of current volume
    # within the trailing window of its own bars (max-rank behaviour of a
    # right-side insertion into the sorted window). A missing bar is NaN.
    ranks = np.full((D, N), np.nan, dtype=np.float64)
    _vol_rank_kernel(np.asarray(vol), int(w), ranks)
    out[:] = ranks.astype(dtype, copy=False)
    return out


@nb.njit(cache=True, nogil=True)
def _vol_rank_kernel(vol: np.ndarray, w: int, ranks: np.ndarray) -> None:
    d, n = vol.shape
    for j in range(n):
        for r in range(w - 1, d):
            cur = vol[r, j]
            if np.isnan(cur):
                continue
            idx = 0
            for k in range(r - w + 1, r + 1):
                if vol[k, j] <= cur:
                    idx += 1
            ranks[r, j] = (idx / float(w)) * 100.0
