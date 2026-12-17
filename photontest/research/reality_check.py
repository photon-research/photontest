"""White's Reality Check (2000) + Hansen's SPA (2005) via the stationary bootstrap.

Tests whether the best of many competing models/configs beats a benchmark by more than data
mining would produce by chance. Operates on a `loss_matrix` of per-period model performances
(columns = models/configs, higher = better); a benchmark column (default 0).

Math contract (the acceptance surface):
- Excess performance d_k = perf_k - benchmark; per-model mean d̄_k.
- White RC observed (un-studentized): rc_stat = V_n = max_k sqrt(T)·d̄_k.
- Hansen SPA observed (studentized): spa_stat = max_k sqrt(T)·d̄_k / ω̂_k, where ω̂_k is the
  per-model bootstrap std of sqrt(T)·d̄*_k (models with ω̂_k=0 are excluded, never inf).
- Stationary bootstrap (Politis–Romano 1994): geometric block lengths with mean `block_size`,
  wrap-around continuation.
- White RC bootstrap centers on d̄_k: V* = max_k sqrt(T)·(d̄*_k - d̄_k).
- Hansen recentering (power recovery): models with d̄_k < -sqrt(ω̂_k²/T)·sqrt(2 log log T) are
  recentered to 0 in the SPA bootstrap centering (NOT dropped from White RC).
- p-value = fraction of bootstrap stats ≥ the observed statistic.

Pure numpy; one local rng = np.random.default_rng(seed) so a fixed seed reproduces bit-identically.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def _stationary_bootstrap_indices(
    T: int, block_size: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis–Romano stationary-bootstrap index array of length T.

    Block lengths are geometric with mean `block_size`: at each step, with probability
    1/block_size start a new block at a uniformly random origin, else continue the current
    block (index + 1 mod T, i.e. wrap-around).
    """
    if T <= 0:
        return np.empty(0, dtype=np.intp)
    p = 1.0 / float(block_size) if block_size and block_size > 0 else 1.0
    idx = np.empty(T, dtype=np.intp)
    cur = int(rng.integers(0, T))
    for t in range(T):
        if t == 0 or rng.random() < p:
            cur = int(rng.integers(0, T))
        else:
            cur = (cur + 1) % T
        idx[t] = cur
    return idx


def reality_check_spa(
    loss_matrix,
    *,
    benchmark_col: Optional[int] = None,
    n_boot: int = 1000,
    block_size: float = 10,
    seed: int = 0,
) -> dict:
    """White's Reality Check + Hansen's SPA on the stationary bootstrap.

    Parameters
    ----------
    loss_matrix : array-like [T, N]
        Per-period performances (higher = better) for N competing models.
    benchmark_col : int | None
        If int, this column is the benchmark: d_k = perf_k - perf_benchmark and the benchmark
        column is excluded from the competing set. If None, benchmark = 0 (excess = raw perf).
    n_boot, block_size, seed : bootstrap controls.

    Returns
    -------
    dict with status, reality_check_p, spa_p, rc_stat, spa_stat, n_models, n_periods, n_boot,
    best_model. On insufficient data: {"status":"insufficient_data","reality_check_p":None,
    "spa_p":None}.
    """
    insufficient = {
        "status": "insufficient_data",
        "reality_check_p": None,
        "spa_p": None,
    }

    loss = np.asarray(loss_matrix, dtype=np.float64)
    if loss.ndim != 2:
        return dict(insufficient)
    T_full, N_full = loss.shape
    if T_full < 2 or N_full < 1 or np.isnan(loss).any():
        return dict(insufficient)

    # Excess performance d[:, k] = perf_k - benchmark; exclude the benchmark column.
    # `orig_cols` maps competing-set index -> original loss_matrix column index.
    if benchmark_col is not None:
        bench = loss[:, benchmark_col]
        orig_cols = [c for c in range(N_full) if c != benchmark_col]
        d = loss[:, orig_cols] - bench[:, None]
    else:
        orig_cols = list(range(N_full))
        d = loss

    T, N = d.shape
    if N < 1:
        return dict(insufficient)

    rng = np.random.default_rng(seed)

    sqrtT = np.sqrt(T)
    d_bar = d.mean(axis=0)                      # [N]
    scaled_obs = sqrtT * d_bar                  # sqrt(T)·d̄_k

    # White RC observed: max over competing models (un-studentized).
    rc_stat = float(np.max(scaled_obs))
    best_model = int(orig_cols[int(np.argmax(d_bar))])

    # Bootstrap: collect sqrt(T)·d̄*_k for every resample to derive ω̂_k and the null dists.
    boot_scaled = np.empty((n_boot, N), dtype=np.float64)   # sqrt(T)·d̄*_k
    for b in range(n_boot):
        idx = _stationary_bootstrap_indices(T, block_size, rng)
        d_bar_star = d[idx, :].mean(axis=0)
        boot_scaled[b, :] = sqrtT * d_bar_star

    # Per-model bootstrap std ω̂_k of sqrt(T)·d̄*_k.
    omega = boot_scaled.std(axis=0, ddof=0)     # [N]
    pos = omega > 0.0                           # models with non-zero variance

    # --- White RC p-value: center bootstrap on observed mean, then max over all models. ---
    rc_boot_centered = boot_scaled - scaled_obs[None, :]        # sqrt(T)·(d̄*_k - d̄_k)
    rc_boot_max = rc_boot_centered.max(axis=1)
    reality_check_p = float(np.mean(rc_boot_max >= rc_stat))

    # --- Hansen SPA. ---
    # Studentize over models with ω̂_k > 0; zero-variance terms are EXCLUDED (never inf).
    if pos.any():
        # Standard case: at least one model carries bootstrap variance.
        spa_terms = scaled_obs[pos] / omega[pos]
        spa_stat = float(np.max(spa_terms))

        # Hansen recentering: g_k = d̄_k unless d̄_k is badly inferior, then g_k = 0 (power recovery).
        # Threshold per model: -sqrt(ω̂_k²/T)·sqrt(2 log log T).
        loglogT = max(np.log(np.log(T)) if T > np.e else 0.0, 0.0)
        thresh = -np.sqrt((omega ** 2) / T) * np.sqrt(2.0 * loglogT)   # [N], <= 0
        recenter_keep = d_bar >= thresh        # True => keep subtracting d̄_k; False => recenter to 0
        g = np.where(recenter_keep, d_bar, 0.0)
        scaled_center = sqrtT * g              # sqrt(T)·g_k

        # Bootstrap SPA stat: max over positive-variance models of sqrt(T)·(d̄*_k - g_k)/ω̂_k.
        spa_boot_terms = (boot_scaled[:, pos] - scaled_center[None, pos]) / omega[None, pos]
        spa_boot_max = spa_boot_terms.max(axis=1)
        spa_p = float(np.mean(spa_boot_max >= spa_stat))
    else:
        # Degenerate: every column has zero bootstrap variance (e.g. temporally-constant data).
        # No term can be studentized, so fall back to the un-studentized White RC scale for a
        # finite spa_stat, and reuse the (also-degenerate) White RC null for the p-value.
        spa_stat = rc_stat
        spa_p = reality_check_p

    return {
        "status": "ok",
        "reality_check_p": reality_check_p,
        "spa_p": spa_p,
        "rc_stat": rc_stat,
        "spa_stat": spa_stat,
        "n_models": int(N),
        "n_periods": int(T),
        "n_boot": int(n_boot),
        "best_model": best_model,
    }
