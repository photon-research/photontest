"""P3-D3: backtest-overfitting statistics (recon-neutral; pure functions on returns/trial sets).

Implements Bailey & Lopez de Prado's Probabilistic / Deflated Sharpe Ratio and the Probability of
Backtest Overfitting (PBO) via Combinatorially Symmetric Cross-Validation (CSCV). Consumes the
per-config return series / Sharpes produced by the D1 optimizer (or any trial set). NO engine
calls, NO new dependency (normal CDF via math.erf; inverse-CDF via Acklam's approximation) so it
cannot affect recon and runs anywhere headless.

All Sharpe inputs are PER-PERIOD (not annualized) and must be in consistent units across a call.
"""
from __future__ import annotations

import itertools
import math
from typing import Optional, Sequence

import numpy as np

_GAMMA = 0.5772156649015328606  # Euler-Mascheroni constant


# --------------------------- normal CDF / inverse-CDF (no scipy) ---------------------------

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation, |err| < ~1.2e-9)."""
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= phigh:
        q = p - 0.5
        r = q*q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


# --------------------------- moments / per-period Sharpe ---------------------------

def _clean(returns: Sequence[float]) -> np.ndarray:
    r = np.asarray(list(returns), dtype=np.float64)
    return r[np.isfinite(r)]


def _per_period_sharpe(r: np.ndarray) -> Optional[float]:
    if r.size < 2:
        return None
    sd = float(np.std(r, ddof=1))
    if sd <= 0.0:
        return None
    return float(np.mean(r) / sd)


def _skew_kurt(r: np.ndarray) -> tuple[float, float]:
    """Sample skewness and (non-excess, Pearson) kurtosis; normal => skew 0, kurt 3."""
    n = r.size
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=0))
    if sd <= 0.0 or n < 1:
        return 0.0, 3.0
    z = (r - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    return skew, kurt


# --------------------------- PSR / DSR ---------------------------

def probabilistic_sharpe_ratio(returns: Sequence[float], sr_benchmark: float = 0.0) -> Optional[float]:
    """PSR(SR*) = P(true per-period Sharpe > sr_benchmark), adjusting for sample length, skew and
    kurtosis (Bailey & Lopez de Prado). Returns a probability in [0,1], or None if undefined."""
    r = _clean(returns)
    if r.size < 3:
        return None
    sr = _per_period_sharpe(r)
    if sr is None:
        return None
    skew, kurt = _skew_kurt(r)
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom <= 0.0:
        return None
    z = (sr - float(sr_benchmark)) * math.sqrt(r.size - 1) / math.sqrt(denom)
    return _norm_cdf(z)


def expected_max_sharpe(trial_sharpes: Sequence[float], n_trials: Optional[int] = None) -> float:
    """Expected MAXIMUM per-period Sharpe across N independent trials under the null (no skill),
    given the cross-trial variance of Sharpes (Bailey & Lopez de Prado). 0.0 if undetermined."""
    s = _clean(trial_sharpes)
    n = int(n_trials) if n_trials else int(s.size)
    if n < 2 or s.size < 2:
        return 0.0
    var = float(np.var(s, ddof=1))
    if var <= 0.0:
        return 0.0
    sd = math.sqrt(var)
    e = math.e
    return sd * ((1.0 - _GAMMA) * _norm_ppf(1.0 - 1.0 / n) + _GAMMA * _norm_ppf(1.0 - 1.0 / (n * e)))


def deflated_sharpe_ratio(returns: Sequence[float], trial_sharpes: Sequence[float],
                          n_trials: Optional[int] = None) -> Optional[float]:
    """DSR = PSR with the benchmark set to the expected-MAX Sharpe across the trial set, so a high
    observed Sharpe found among many trials is penalized for multiple testing / selection bias.
    trial_sharpes must be PER-PERIOD (same units as the returns' Sharpe).

    Near copies raise it (they shrink the spread between the trials), so do not use it on a parameter sweep:
    ``photontest.research.tries.luck_sharpe`` reads only the number of tries."""
    sr_star = expected_max_sharpe(trial_sharpes, n_trials)
    return probabilistic_sharpe_ratio(returns, sr_benchmark=sr_star)


# --------------------------- PBO via CSCV ---------------------------

def _sharpe_per_column(mat: np.ndarray) -> np.ndarray:
    """Per-period Sharpe of each column (config) over the given rows. Zero-variance (a setting that
    never traded there) => -inf: no score, so it is never picked as IS-best and not ranked."""
    mu = np.mean(mat, axis=0)
    sd = np.std(mat, axis=0, ddof=1)
    out = np.full(mat.shape[1], -np.inf, dtype=np.float64)
    nz = sd > 0
    out[nz] = mu[nz] / sd[nz]
    return out


def probability_of_backtest_overfitting(returns_matrix, n_splits: int = 16,
                                        max_combinations: int = 20000) -> dict:
    """PBO via CSCV (Bailey, Borwein, Lopez de Prado, Zhu). returns_matrix is [T periods x N configs]
    of per-period returns. Split the T rows into S even contiguous blocks; over every way to choose
    S/2 blocks as in-sample (the rest out-of-sample), pick the IS-best config and measure its OOS
    relative rank; PBO = fraction of splits where the IS-best lands at/below the OOS median (logit<=0).

    High PBO (~0.5) => the selection process overfits (IS-best is no better than chance OOS); low PBO
    (~0) => the winner generalizes.

    The OOS relative rank is rank/N (MET-00). Under pure noise the IS-best's OOS rank is uniform on
    1..N, so the null PBO is floor(N/2)/N: 0.5 for even N but 1/3, 0.4, 0.43 for N = 3, 5, 7 (odd N
    reads less overfit than it is). N counts the configs with a score in the split's OOS half: one that
    never trades beats nobody and is beaten by nobody. rank/(N+1) is biased by the same amount the other way (2/3,
    0.6, 0.57), so neither is changed to; a 2,000-draw null simulation for N = 2..8 confirmed both.
    Returns a dict (JSON-safe); status='insufficient_data' if too small."""
    M = np.asarray(returns_matrix, dtype=np.float64)
    if M.ndim != 2:
        return {"status": "insufficient_data", "pbo": None, "reason": "returns_matrix must be 2-D [T,N]"}
    T, N = M.shape
    S = int(n_splits) - (int(n_splits) % 2)  # force even
    if S < 2 or N < 2 or T < S:
        return {"status": "insufficient_data", "pbo": None, "n_periods": T, "n_configs": N, "n_splits": S}
    blocks = np.array_split(np.arange(T), S)
    half = S // 2
    combos = list(itertools.combinations(range(S), half))
    truncated = False
    if len(combos) > max_combinations:
        combos = combos[:max_combinations]
        truncated = True
    logits: list[float] = []
    for is_sets in combos:
        is_set = set(is_sets)
        is_rows = np.concatenate([blocks[k] for k in is_sets])
        oos_rows = np.concatenate([blocks[k] for k in range(S) if k not in is_set])
        is_perf = _sharpe_per_column(M[is_rows])
        oos_perf = _sharpe_per_column(M[oos_rows])
        if not np.any(np.isfinite(is_perf)):
            continue
        n_star = int(np.nanargmax(np.where(np.isfinite(is_perf), is_perf, -np.inf)))
        scored = oos_perf[np.isfinite(oos_perf)]
        if not np.isfinite(oos_perf[n_star]) or scored.size < 2:
            continue
        # relative OOS rank of the IS-best config in (0,1), among the configs with a score there
        rank = float(np.sum(scored <= oos_perf[n_star])) / float(scored.size)
        rank = min(max(rank, 1e-9), 1.0 - 1e-9)
        logits.append(math.log(rank / (1.0 - rank)))
    if not logits:
        return {"status": "insufficient_data", "pbo": None, "n_periods": T, "n_configs": N, "n_splits": S}
    pbo = float(np.mean([1.0 if lam <= 0.0 else 0.0 for lam in logits]))
    return {
        "status": "ok",
        "pbo": pbo,
        "n_periods": int(T),
        "n_configs": int(N),
        "n_splits": int(S),
        "n_combinations": len(logits),
        "median_logit": float(np.median(logits)),
        "truncated": truncated,
    }
