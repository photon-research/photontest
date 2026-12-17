from __future__ import annotations

import numpy as np

from photontest.own_bars import bar_rows
from photontest.indicators_v2 import _beta_2d, _correl_2d, _own_bars, _spearman_2d, _stderr_pair_2d


def _order_statistic_2d(arr, *, k_small, window, physical=None):
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("order statistic expects a 2D (D,N) array")
    out = np.full_like(x, np.nan)
    w = int(window)
    if w <= 0 or k_small is None:
        return out
    for j in range(x.shape[1]):
        rows = (np.arange(len(x)) if physical is None
                else np.flatnonzero(bar_rows(physical[:, j])))
        values = x[rows, j]
        for i in range(w - 1, len(rows)):
            win = values[i - w + 1:i + 1]
            if np.isfinite(win).all():
                out[rows[i], j] = np.partition(win, k_small)[k_small]
    return out


def percentrankn_2d(arr: np.ndarray, *, pctl: float, window: int,
                    physical: np.ndarray | None = None) -> np.ndarray:
    """Native lower percentile order statistic, without interpolation.

    ``physical`` is Close: missing market bars are skipped; a NaN operand on
    a physical bar invalidates the window. [1,2,3,4] -> p50=2 and p25=1.
    """
    p = float(pctl)
    w = int(window)
    k = int(np.floor(p * (w - 1) / 100.0)) if w > 0 and np.isfinite(p) and 0 <= p <= 100 else None
    return _order_statistic_2d(arr, k_small=k, window=w, physical=physical)


def rankn_2d(arr: np.ndarray, *, rank: float, window: int,
             physical: np.ndarray | None = None) -> np.ndarray:
    """Native descending rank; non-integral or out-of-range ranks return NaN."""
    r = float(rank)
    w = int(window)
    k = w - int(r) if np.isfinite(r) and r.is_integer() and 1 <= r <= w else None
    return _order_statistic_2d(arr, k_small=k, window=w, physical=physical)


def beta_2d(left: np.ndarray, right: np.ndarray, *, window: int) -> np.ndarray:
    """Rolling regression beta of ``left`` against ``right`` over time, per symbol.

    Beta semantics follow the linear-regression slope coefficient:
    ``beta = Cov(left, right) / Var(right)`` over each trailing window.
    """
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("beta_2d expects 2D (D,N) arrays")
    if x.shape != y.shape:
        raise ValueError("beta_2d requires left/right arrays with identical shape")
    return _beta_2d(x, y, int(window), np.float64)


def correl_2d(left: np.ndarray, right: np.ndarray, *, window: int) -> np.ndarray:
    """Use the established Photon rolling Pearson implementation."""
    return _correl_2d(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
        int(window),
        np.float64,
    )


def spearman_2d(left: np.ndarray, right: np.ndarray, *, window: int) -> np.ndarray:
    """Rolling Spearman rank correlation of ``left`` and ``right`` over time."""
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("spearman_2d expects 2D (D,N) arrays")
    if x.shape != y.shape:
        raise ValueError("spearman_2d requires left/right arrays with identical shape")
    return _spearman_2d(x, y, int(window), np.float64)


def stderr_2d(left: np.ndarray, right: np.ndarray, *, window: int) -> np.ndarray:
    """Rolling regression standard error of left against right over time."""
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("stderr_2d expects 2D (D,N) arrays")
    if x.shape != y.shape:
        raise ValueError("stderr_2d requires left/right arrays with identical shape")
    return _stderr_pair_2d(x, y, int(window), np.float64)


__all__ = ["beta_2d", "percentrankn_2d", "rankn_2d", "spearman_2d", "stderr_2d"]
