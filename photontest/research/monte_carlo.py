# SPDX-License-Identifier: MIT
"""Headless Monte-Carlo robustness kernels (§4.c).

Two independent resamplers, each returning the SAME ``MonteCarloResult`` schema so PhotonDesk's MC
service (Task 8) can route every method through this core:

- ``monte_carlo_trades``  — per-trade pnl resample. ``method="shuffle"`` permutes the realized trade
  sequence (order risk; the multiset — hence final compounded equity — is invariant), ``"bootstrap"``
  draws trades with replacement (samples the pnl DISTRIBUTION; final equity varies).
- ``monte_carlo_returns`` — circular block bootstrap with a FIXED block length over a per-period
  RETURN series (not the random-length stationary bootstrap of Politis–Romano).
  ``block_size=1`` ≡ iid; larger blocks preserve serial structure (autocorrelation, vol
  clustering), so the curve fan is honest for path-dependent strategies.
DETERMINISM (§4.c): every resampler owns a LOCAL ``np.random.default_rng(seed)`` (never the global
RNG); a given (inputs, n_sims, seed) reproduces exactly, and distinct seeds differ. Per §4.c the
CALLER feeds the OOS / stitched-WFO curve (not the IS curve) so the fan is reported out-of-sample by
default; this module is curve-agnostic and just resamples whatever it is handed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .types import SampleDescriptor

# Percentile fan reported for the equity curve / max-DD distributions (the §4.c schema).
_PCTL_KEYS = ("p5", "p25", "p50", "p75", "p95")
_PCTL_Q = (5.0, 25.0, 50.0, 75.0, 95.0)
DEFAULT_RUIN_THRESHOLDS = (0.25, 0.5)


@dataclass
class MonteCarloResult:
    method: str
    n_sims: int
    seed: int
    equity_percentiles: dict          # {"p5":[...],"p25":[...],...} final-bar fan over time
    max_dd_percentiles: dict          # {"mean","std","p5",...,"p95"} per-sim max drawdown
    final_return_dist: dict           # {"mean","std","p5","p25","p50","p75","p95"} final return
    max_dd_distribution: list[float]  # raw positive drawdown magnitudes, one per simulation
    final_return_distribution: list[float]
    risk_of_ruin: dict                # {str(thr): P(max drawdown >= thr)} over sims
    lag1_autocorr_mean: float         # mean lag-1 autocorr of the resampled return series across sims
    sample_kind: str                   # "trade" | "return" | "residual" | "entry"
    transformation: str               # exact resampling transform applied
    sample_descriptor: dict           # role/range/lineage/run/data identity
    dates: Optional[list] = None      # optional x-axis labels aligned to the equity fan


# --------------------------------------------------------------------------------------------------
# pnl/return extraction helpers
# --------------------------------------------------------------------------------------------------
def _trade_contribution(trade: Any, initial_capital: float | None = None) -> float:
    """Account-return contribution realized by one trade.

    A trade's instrument return is not a portfolio return. Persisted trade dictionaries therefore
    use dollar ``pnl / initial_capital``. Bare numbers and explicitly named contribution fields are
    already account-return contributions. Ambiguous ``pnl_pct``-only dictionaries fail closed.
    """
    if isinstance(trade, dict):
        for key in ("portfolio_return", "contribution_return"):
            if key in trade and trade[key] is not None:
                return float(trade[key])
        if trade.get("pnl") is not None:
            if initial_capital is None or float(initial_capital) <= 0.0:
                raise ValueError("trade dictionaries with dollar pnl require positive initial_capital")
            return float(trade["pnl"]) / float(initial_capital)
        raise ValueError(
            "trade dictionary needs dollar pnl or an explicit portfolio_return/contribution_return"
        )
    try:
        return float(trade)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid trade contribution {trade!r}") from exc


def _as_pnl_array(
    trades: Sequence[Any], initial_capital: float | None = None
) -> np.ndarray:
    return np.asarray(
        [_trade_contribution(t, initial_capital) for t in trades], dtype=float
    )


def _as_return_array(returns: Sequence[Any]) -> np.ndarray:
    return np.asarray([float(r) for r in returns], dtype=float)


# --------------------------------------------------------------------------------------------------
# equity / drawdown / autocorrelation primitives
# --------------------------------------------------------------------------------------------------
def _equity_curve(rets: np.ndarray) -> np.ndarray:
    """Compounded equity (start = 1.0) from a per-period return series: prepend 1, then cumprod."""
    if rets.size == 0:
        return np.array([1.0])
    return np.concatenate(([1.0], np.cumprod(1.0 + rets)))


def _contribution_curve(contributions: np.ndarray) -> np.ndarray:
    """Additive account-equity path from realized dollar-PnL contributions."""
    if contributions.size == 0:
        return np.array([1.0])
    return np.concatenate(([1.0], 1.0 + np.cumsum(contributions)))


def _max_drawdown(curve: np.ndarray) -> float:
    """Max drawdown as a positive fraction (peak-to-trough on the running max). 0.0 if monotone up."""
    if curve.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(curve)
    dd = (running_max - curve) / running_max
    return float(np.max(dd)) if dd.size else 0.0


def _lag1_autocorr(x: np.ndarray) -> float:
    """Lag-1 Pearson autocorrelation of a series; 0.0 when undefined (too short / zero variance)."""
    if x.size < 2:
        return 0.0
    a = x[:-1]
    b = x[1:]
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _build_result(
    method: str,
    n_sims: int,
    seed: int,
    final_curves: list[np.ndarray],
    max_dds: list[float],
    final_returns: list[float],
    ruin_thresholds: Sequence[float],
    lag1_vals: list[float],
    sample_kind: str,
    transformation: str,
    sample_descriptor: SampleDescriptor | dict | None,
    dates: Optional[list] = None,
) -> MonteCarloResult:
    """Assemble the shared §4.c schema from per-sim curves / drawdowns / final returns."""
    # Equity fan over time: align curves to the shortest length, then percentile per time step.
    if final_curves:
        min_len = min(len(c) for c in final_curves)
        stacked = np.vstack([c[:min_len] for c in final_curves])  # (n_sims, min_len)
        eq_pctls = np.percentile(stacked, _PCTL_Q, axis=0)        # (5, min_len)
        equity_percentiles = {k: eq_pctls[i].tolist() for i, k in enumerate(_PCTL_KEYS)}
    else:
        equity_percentiles = {k: [] for k in _PCTL_KEYS}

    dd_arr = np.asarray(max_dds, dtype=float)
    if dd_arr.size:
        dd_pctls = np.percentile(dd_arr, _PCTL_Q)
        max_dd_percentiles = {k: float(dd_pctls[i]) for i, k in enumerate(_PCTL_KEYS)}
        max_dd_percentiles["mean"] = float(np.mean(dd_arr))
        max_dd_percentiles["std"] = float(np.std(dd_arr))
    else:
        max_dd_percentiles = {k: 0.0 for k in _PCTL_KEYS}
        max_dd_percentiles.update({"mean": 0.0, "std": 0.0})

    fr = np.asarray(final_returns, dtype=float)
    if fr.size:
        final_return_dist = {
            "mean": float(np.mean(fr)),
            "std": float(np.std(fr)),
            "p5": float(np.percentile(fr, 5.0)),
            "p25": float(np.percentile(fr, 25.0)),
            "p50": float(np.percentile(fr, 50.0)),
            "p75": float(np.percentile(fr, 75.0)),
            "p95": float(np.percentile(fr, 95.0)),
        }
    else:
        final_return_dist = {
            "mean": 0.0,
            "std": 0.0,
            "p5": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p95": 0.0,
        }

    # Risk of ruin: P(max drawdown breaches threshold). A smaller threshold is easier to breach, so
    # risk_of_ruin is (weakly) monotone DECREASING in the threshold.
    risk_of_ruin = {}
    n = max(len(max_dds), 1)
    for thr in ruin_thresholds:
        breaches = sum(1 for d in max_dds if d >= float(thr))
        risk_of_ruin[str(thr)] = breaches / n

    lag1_autocorr_mean = float(np.mean(lag1_vals)) if lag1_vals else 0.0

    if sample_descriptor is None:
        descriptor = SampleDescriptor(
            role="monte_carlo",
            start=str(dates[0]) if dates else None,
            end=str(dates[-1]) if dates else None,
            lineage=f"{sample_kind}:{transformation}",
            transformation=transformation,
        )
    elif isinstance(sample_descriptor, SampleDescriptor):
        descriptor = sample_descriptor
    else:
        descriptor = SampleDescriptor(**sample_descriptor)
    if descriptor.role != "monte_carlo":
        raise ValueError("Monte Carlo sample descriptor role must be 'monte_carlo'")
    if descriptor.transformation not in (None, transformation):
        raise ValueError("Monte Carlo sample descriptor transformation does not match the resampler")

    return MonteCarloResult(
        method=method,
        n_sims=n_sims,
        seed=seed,
        equity_percentiles=equity_percentiles,
        max_dd_percentiles=max_dd_percentiles,
        final_return_dist=final_return_dist,
        max_dd_distribution=[float(value) for value in max_dds],
        final_return_distribution=[float(value) for value in final_returns],
        risk_of_ruin=risk_of_ruin,
        lag1_autocorr_mean=lag1_autocorr_mean,
        sample_kind=sample_kind,
        transformation=transformation,
        sample_descriptor=descriptor.to_dict(),
        dates=dates,
    )


# --------------------------------------------------------------------------------------------------
# public resamplers
# --------------------------------------------------------------------------------------------------
def monte_carlo_trades(
    trades: Sequence[Any],
    *,
    method: str = "shuffle",
    n_sims: int = 1000,
    seed: int = 0,
    ruin_thresholds: Sequence[float] = DEFAULT_RUIN_THRESHOLDS,
    dates: Optional[list] = None,
    sample_descriptor: SampleDescriptor | dict | None = None,
    initial_capital: float | None = None,
) -> MonteCarloResult:
    """Resample the realized trade sequence (§4.c).

    ``method="shuffle"`` permutes the trades (``rng.permutation``): trade ORDER varies but the multiset
    is invariant, so final compounded equity is identical across sims (final-return std ≈ 0) while the
    path — and hence max drawdown — varies. ``method="bootstrap"`` draws trades WITH replacement
    (``rng.choice``): this samples the contribution distribution, so final equity varies. Trade
    dictionaries are converted from dollar PnL to account contributions using ``initial_capital``.
    Contributions accumulate additively, matching the realized account ledger rather than treating
    every trade as if it independently used the entire account."""
    if method not in ("shuffle", "bootstrap"):
        raise ValueError(f"monte_carlo_trades method must be 'shuffle' or 'bootstrap', got {method!r}")
    pnls = _as_pnl_array(trades, initial_capital)
    rng = np.random.default_rng(seed)
    n = pnls.size

    final_curves: list[np.ndarray] = []
    max_dds: list[float] = []
    final_returns: list[float] = []
    lag1_vals: list[float] = []

    for _ in range(int(n_sims)):
        if n == 0:
            sample = pnls
        elif method == "shuffle":
            sample = rng.permutation(pnls)
        else:  # bootstrap
            sample = rng.choice(pnls, size=n, replace=True)
        curve = _contribution_curve(sample)
        final_curves.append(curve)
        max_dds.append(_max_drawdown(curve))
        final_returns.append(float(curve[-1] - 1.0))
        lag1_vals.append(_lag1_autocorr(sample))

    return _build_result(
        method=method, n_sims=int(n_sims), seed=seed,
        final_curves=final_curves, max_dds=max_dds, final_returns=final_returns,
        ruin_thresholds=ruin_thresholds, lag1_vals=lag1_vals,
        sample_kind="trade",
        transformation=(
            "trade_pnl_contribution_order_permutation"
            if method == "shuffle"
            else "trade_pnl_contribution_bootstrap"
        ),
        sample_descriptor=sample_descriptor,
        dates=dates,
    )


def _block_bootstrap_indices(rng: np.random.Generator, n: int, block_size: int) -> np.ndarray:
    """Circular block-bootstrap index draw (fixed block length) for a length-``n`` series.

    Draw random block START positions, take ``block_size`` consecutive indices each (wrapping around
    the end with modulo so every position is equally likely), concatenate until length ``n`` is
    reached, then truncate. ``block_size=1`` reduces to an iid draw with replacement."""
    if n == 0:
        return np.array([], dtype=int)
    block_size = max(1, min(int(block_size), n))
    n_blocks = math.ceil(n / block_size)
    starts = rng.integers(0, n, size=n_blocks)
    offsets = np.arange(block_size)
    idx = (starts[:, None] + offsets[None, :]).reshape(-1) % n
    return idx[:n]


def monte_carlo_returns(
    returns: Sequence[Any],
    *,
    block_size: Optional[int] = None,
    n_sims: int = 1000,
    seed: int = 0,
    ruin_thresholds: Sequence[float] = DEFAULT_RUIN_THRESHOLDS,
    dates: Optional[list] = None,
    sample_kind: str = "return",
    sample_descriptor: SampleDescriptor | dict | None = None,
) -> MonteCarloResult:
    """Circular block bootstrap (fixed block length) over a per-period RETURN series (§4.c).

    Resamples blocks of consecutive returns with wraparound so serial structure (autocorrelation, vol
    clustering) survives: ``block_size=1`` ≡ iid (destroys serial structure), larger blocks preserve
    it. ``block_size=None`` defaults to ``round(sqrt(len))`` (a standard rule of thumb). Reconstructs a
    compounded equity curve per sim and reports the shared schema plus ``lag1_autocorr_mean`` (mean
    lag-1 autocorr of the resampled series across sims) — the calibration signal that block bootstrap
    retains more autocorrelation than iid."""
    if sample_kind not in ("return", "residual"):
        raise ValueError("monte_carlo_returns sample_kind must be 'return' or 'residual'")
    rets = _as_return_array(returns)
    n = rets.size
    if block_size is None:
        block_size = int(round(math.sqrt(n))) if n > 0 else 1
    rng = np.random.default_rng(seed)

    final_curves: list[np.ndarray] = []
    max_dds: list[float] = []
    final_returns: list[float] = []
    lag1_vals: list[float] = []

    for _ in range(int(n_sims)):
        if n == 0:
            sample = rets
        else:
            idx = _block_bootstrap_indices(rng, n, block_size)
            sample = rets[idx]
        curve = _equity_curve(sample)
        final_curves.append(curve)
        max_dds.append(_max_drawdown(curve))
        final_returns.append(float(curve[-1] - 1.0))
        lag1_vals.append(_lag1_autocorr(sample))

    return _build_result(
        method=f"block_bootstrap(block_size={int(block_size)})", n_sims=int(n_sims), seed=seed,
        final_curves=final_curves, max_dds=max_dds, final_returns=final_returns,
        ruin_thresholds=ruin_thresholds, lag1_vals=lag1_vals,
        sample_kind=sample_kind,
        transformation=(
            "iid_return_bootstrap" if int(block_size) == 1
            else "block_return_bootstrap"
        ) if sample_kind == "return" else (
            "iid_residual_bootstrap" if int(block_size) == 1
            else "block_residual_bootstrap"
        ),
        sample_descriptor=sample_descriptor,
        dates=dates,
    )
