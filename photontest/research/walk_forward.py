"""P3-D2: true walk-forward optimization (nests the D1 optimizer; recon-neutral).

For each OOS window: optimize parameters on the in-sample window (D1 optimize), FREEZE the winner,
then run it forward on the out-of-sample window — with pre-window WARMUP bars so indicators are warm
at OOS start — and score ONLY the within-window OOS bars. Each window is an independent diagnostic:
holdings, cash, orders, and switching costs do not carry between winners. Non-overlapping windows may
also produce a hypothetical compounded index; overlapping windows retain their individual evidence
but have no combined investment history or aggregate candidate-return matrix.

Recon-neutral: builds a fresh SharedDataCache per window by date-slicing the source DataFrame and
calls the engine as a black box; no engine edits. Daily assumption: one equity point per date
(OOS scoring takes the last n_oos equity points, robust to warmup-count off-by-one).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import numpy as np

from .optimizer import _select_portfolio_result, optimize
from .provenance import identity
from .result_slicing import slice_economic_result
from .types import SampleDescriptor

logger = logging.getLogger(__name__)

# P2.4: default pre-window warmup so each OOS forward run starts with WARM indicator state. With a
# cold start (warmup_bars=0) the first OOS bars run on indicators with no history (NaN / no signal),
# which biases the stitched OOS curve. 60 covers common lookbacks (SMA-50, RSI-14, ATR-14, ...) with
# margin; ``warm_start = max(0, oos_start - warmup_bars)`` clamps it to whatever prior data exists,
# so short series are harmless and the scored OOS window (last n_oos points) is unchanged.
DEFAULT_WFO_WARMUP_BARS = 60


class WFOWindowError(RuntimeError):
    """A walk-forward window failed (no IS winner or empty OOS) under the default fail-closed
    ``error_policy="raise"``. Carries the offending window's 1-based ``index`` and ``status``."""

    def __init__(self, index: int, status: str, detail: str = ""):
        self.window_index = index
        self.status = status
        msg = f"WFO window {index} failed: {status}"
        if detail:
            msg += f" ({detail})"
        msg += "; set error_policy='skip' to record+count failed windows instead of raising"
        super().__init__(msg)


@dataclass
class WFOWindow:
    index: int
    is_date_range: tuple
    oos_date_range: tuple
    best_config: Optional[dict]
    is_objective: Optional[float]
    n_is_trials: int
    oos_equity: list           # OOS-only equity (within window)
    oos_dates: list
    oos_return: Optional[float]
    status: str                # "ok" | "no_is_winner" | "empty_oos" | "oos_alignment"
    is_metrics: Optional[dict] = None   # §5.1: full IS metric dict for the frozen winner
    oos_metrics: Optional[dict] = None  # §5.1: full OOS metric dict for the frozen winner
    wfe: Optional[float] = None         # walk-forward efficiency = OOS objective / IS objective
    training_sample: Optional[dict] = None
    oos_sample: Optional[dict] = None
    oos_opening_equity: Optional[float] = None


@dataclass
class WFOResult:
    windows: list
    param_history: list        # best_config per OK window (in order)
    oos_equity: list           # hypothetical independent-window index; empty when unavailable
    oos_dates: list
    n_windows: int
    anchored: bool
    mean_wfe: Optional[float] = None   # mean of finite per-window WFE across OK windows
    # P1.5b: non-overlapping candidate x period OOS-return matrix for RC/SPA/PBO over the
    # REAL candidate set (each searched config evaluated OOS on every window, stitched per config),
    # NOT windows-as-models. Bounded memory: stores RETURN series only, never full result dicts.
    # {"matrix": [T x N], "n_candidates": int, "configs": [dict, ...]} or None.
    candidate_oos_returns: Optional[dict] = None
    # P2.2: per-status counts of windows that FAILED (e.g. {"empty_oos": 2, "no_is_winner": 1}).
    # Only populated under error_policy="skip" (the default "raise" never returns a failed window).
    # Persisted so a caller can SEE how many windows were dropped instead of the failure being
    # silently averaged away over the surviving windows.
    error_counts: dict = field(default_factory=dict)
    # P2.9: the EXACT integer index windows the run actually used, in order. Each entry is
    # {"is_idx": (lo, hi), "oos_idx": (lo, hi)} (inclusive bounds into the unique-date timeline).
    # Always populated — for both the legacy ``n_windows`` equal-split AND the explicit bar-count
    # path — so a caller can SEE the windows that produced the result (the GUI's RealTest-style
    # in_sample_bars/oos_bars/step_bars are no longer silently dropped; the windows used are
    # persisted alongside the result).
    windows_used: Optional[list] = None
    cancelled: bool = False
    interpretation: str = "independent_window_diagnostic"
    aggregate_status: str = "hypothetical_independent_window_index"
    aggregate_reason: Optional[str] = None
    aggregate_opening_equity: Optional[float] = None

    @property
    def n_errors(self) -> int:
        """Total number of windows recorded as a failure (sum of ``error_counts``)."""
        return int(sum(self.error_counts.values()))


def wfo_window_receipt(window: WFOWindow) -> dict[str, Any]:
    """Project one complete terminal window into the journal's authoritative receipt."""
    return {
        "window_index": int(window.index),
        "status": window.status,
        "is_date_range": [str(value) for value in window.is_date_range],
        "oos_date_range": [str(value) for value in window.oos_date_range],
        "best_config": dict(window.best_config) if window.best_config is not None else None,
        "is_objective": window.is_objective,
        "n_is_trials": int(window.n_is_trials),
        "oos_equity": list(window.oos_equity),
        "oos_dates": [str(value) for value in window.oos_dates],
        "oos_return": window.oos_return,
        "is_metrics": dict(window.is_metrics or {}),
        "oos_metrics": dict(window.oos_metrics or {}),
        "wfe": window.wfe,
        "training_sample": dict(window.training_sample or {}),
        "oos_sample": dict(window.oos_sample or {}),
        "oos_opening_equity": window.oos_opening_equity,
    }


def wfo_window_from_receipt(receipt: Mapping[str, Any]) -> WFOWindow:
    """Rehydrate a validated journal receipt for deterministic WFO reconstruction."""
    return WFOWindow(
        index=int(receipt["window_index"]),
        is_date_range=tuple(receipt["is_date_range"]),
        oos_date_range=tuple(receipt["oos_date_range"]),
        best_config=(dict(receipt["best_config"]) if receipt.get("best_config") is not None else None),
        is_objective=receipt.get("is_objective"),
        n_is_trials=int(receipt["n_is_trials"]),
        oos_equity=list(receipt.get("oos_equity") or []),
        oos_dates=list(receipt.get("oos_dates") or []),
        oos_return=receipt.get("oos_return"),
        status=str(receipt["status"]),
        is_metrics=dict(receipt.get("is_metrics") or {}),
        oos_metrics=dict(receipt.get("oos_metrics") or {}),
        wfe=receipt.get("wfe"),
        training_sample=dict(receipt.get("training_sample") or {}),
        oos_sample=dict(receipt.get("oos_sample") or {}),
        oos_opening_equity=receipt.get("oos_opening_equity"),
    )


def build_wfo_run_identity(
    optimization_identity: Mapping[str, Any],
    window_plan: list[dict[str, Any]],
    *,
    anchored: bool,
    warmup_bars: int,
    error_policy: str,
    capture_candidate_oos: bool,
) -> dict[str, Any]:
    """Bind the optimizer contract and every WFO-specific reconstruction input."""
    return {
        "schema_version": 1,
        "optimization_identity": dict(optimization_identity),
        "windows": list(window_plan),
        "anchored": bool(anchored),
        "warmup_bars": int(warmup_bars),
        "error_policy": str(error_policy),
        "capture_candidate_oos": bool(capture_candidate_oos),
    }


def _unique_dates(df) -> list:
    return list(dict.fromkeys(df.index.get_level_values(0)))  # preserve order, unique


def _slice_by_dates(df, date_set):
    # pandas Index.isin (NOT np.isin) — np.isin fails to match Timestamp objects against a
    # datetime64[ns] level and silently returns an empty slice.
    lvl0 = df.index.get_level_values(0)
    return df[lvl0.isin(list(date_set))]


def _sample_descriptor(
    *,
    role: str,
    score_dates: list,
    lineage: str,
    sample_index: int,
    indices: list[int],
    warmup_dates: Optional[list] = None,
) -> dict:
    warmup_dates = list(warmup_dates or [])
    return SampleDescriptor(
        role=role,
        start=(str(score_dates[0]) if score_dates else None),
        end=(str(score_dates[-1]) if score_dates else None),
        warmup_bars=len(warmup_dates),
        warmup_start=(str(warmup_dates[0]) if warmup_dates else None),
        lineage=lineage,
        sample_index=int(sample_index),
        index_identity=identity([int(value) for value in indices]),
        data_identity=identity([str(value) for value in score_dates]),
    ).to_dict()


def _embargoed_oos_fold_indices(folds, n_samples: int, embargo_frac: float) -> list:
    """P2.3: the OOS test indices ACTUALLY scored per fold, with the embargo applied.

    ``purged_kfold_indices`` embargoes serially-correlated bars *after* each test block, but it only
    strips them from the TRAIN set — the test folds still PARTITION every index. So
    ``cross_validated_optimize`` must drop the embargoed bars from the OOS evaluation folds too,
    otherwise serial correlation leaks from one fold's tail into the next fold's score. Returns, in
    fold order, each fold's test indices MINUS the union of all post-block embargo zones.
    embargo_frac<=0 returns the test partitions unchanged.
    """
    n = int(n_samples)
    embargo = int(round(max(0.0, float(embargo_frac)) * n))
    if embargo <= 0:
        return [np.asarray(test) for (_train, test) in folds]
    embargoed = np.zeros(n, dtype=bool)
    for _train, test in folds:
        t1 = int(test[-1]) + 1
        embargoed[t1:min(n, t1 + embargo)] = True
    return [np.asarray(test)[~embargoed[np.asarray(test)]] for (_train, test) in folds]


def _date_key(value: Any) -> str:
    """Normalize date-like values for an explicit OOS alignment comparison."""
    return str(value)[:10]


def _oos_alignment_error(
    equity_curve: list,
    portfolio: dict,
    expected_dates: list,
) -> str | None:
    """Return an alignment error instead of allowing a short curve to become warmup OOS data."""
    if len(equity_curve) < len(expected_dates):
        return (
            f"equity curve has {len(equity_curve)} points for "
            f"{len(expected_dates)} loaded dates"
        )
    observed_dates = portfolio.get("bar_dates")
    if observed_dates is None:
        observed_dates = portfolio.get("dates")
    if observed_dates is None:
        return None
    observed_dates = list(observed_dates)
    if len(observed_dates) != len(equity_curve):
        return (
            f"equity curve has {len(equity_curve)} points but date metadata has "
            f"{len(observed_dates)}"
        )
    expected_keys = [_date_key(value) for value in expected_dates]
    observed_keys = [_date_key(value) for value in observed_dates[-len(expected_keys):]]
    if observed_keys != expected_keys:
        return "equity curve date metadata does not match the loaded OOS timeline"
    return None


def _oos_forward_returns(build, cfg, oos_cache, *, n_oos: int, initial_capital: float, eng) -> dict:
    """Run one candidate on one warmed OOS sample with an explicit cell status."""
    from .optimizer import _curve_to_returns
    try:
        strategies, options = build(cfg)
        results = eng.run_backtest_advanced_fast(strategies, oos_cache, initial_capital, options=options or {})
        port = _select_portfolio_result(results)
        eq = list(port.get("equity_curve") or [])
    except Exception as exc:
        logger.warning("WFO candidate OOS run failed for %s: %s", cfg, exc)
        return {"status": "error", "returns": None, "error": str(exc)}
    raw_expected_dates = getattr(oos_cache, "all_dates", None)
    if raw_expected_dates is None:
        return {
            "status": "alignment_error",
            "returns": None,
            "error": "OOS cache is missing all_dates; cannot verify candidate OOS alignment",
        }
    expected_dates = list(raw_expected_dates)
    alignment_error = _oos_alignment_error(eq, port, expected_dates)
    if alignment_error:
        return {
            "status": "alignment_error",
            "returns": None,
            "error": alignment_error,
        }
    oos_slice = slice_economic_result(port, start=len(eq) - n_oos, stop=len(eq))
    returns = _curve_to_returns(
        oos_slice["equity_curve"],
        initial_capital=oos_slice["initial_capital"],
    )
    if not returns:
        return {"status": "empty", "returns": None, "error": "no valid OOS return periods"}
    return {"status": "ok", "returns": returns, "error": None}


def _cfg_key(cfg: dict):
    """Stable, hashable identity for a config dict (sorted (key, repr) items) so the same candidate
    aligns to the same column across windows/folds regardless of dict ordering or value type."""
    return tuple(sorted((str(k), repr(v)) for k, v in (cfg or {}).items()))


def _build_candidate_matrix(
    cand_keys,
    cand_configs,
    cand_cols,
    *,
    candidate_sets: Optional[list] = None,
    cells: Optional[list] = None,
) -> dict:
    """Assemble the [T x N] candidate-OOS matrix from per-candidate stitched OOS-return columns.

    Returns None (fail-closed) unless there are >= 2 candidates and >= 2 equal-length periods — the
    minimum the overfit gate's RC/SPA/PBO need."""
    base = {
        "candidate_sets": list(candidate_sets or []),
        "cells": list(cells or []),
        "n_candidates": len(cand_keys or []),
        "configs": [dict(c) for c in (cand_configs or [])],
    }
    if not cand_keys or len(cand_keys) < 2:
        return {**base, "status": "insufficient_candidates", "matrix": None}
    lengths = {len(cand_cols[k]) for k in cand_keys}
    if len(lengths) != 1:
        return {**base, "status": "incomplete", "matrix": None}
    T = next(iter(lengths))
    if T < 2:
        return {**base, "status": "insufficient_periods", "matrix": None}
    matrix = [[cand_cols[k][t] for k in cand_keys] for t in range(T)]
    return {
        **base,
        "status": "ok",
        "matrix": matrix,
    }


def bar_count_window_bounds(
    total_bars: int,
    in_sample_bars: int,
    oos_bars: int,
    step_bars: Optional[int] = None,
    *,
    # Required on purpose, with no default. Anchored and rolling produce materially
    # different in-sample windows, and this module already disagrees with itself about
    # which is normal — `walk_forward_optimize` defaults anchored=True while PhotonDesk's
    # `windows_from_spec` also defaults True. A silent default here would hand a caller
    # rolling windows when the surrounding convention is anchored, so the choice must be
    # stated at every call site.
    anchored: bool,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """R8: the single owner of walk-forward window arithmetic.

    Returns one ``((is_lo, is_hi), (oos_lo, oos_hi))`` per window, **inclusive** index bounds
    into a ``total_bars``-long timeline. Anchored IS expands from index 0 each window; rolling
    IS slides a fixed ``in_sample_bars``-wide window forward. OOS blocks are ``oos_bars`` wide
    (never partial — a trailing stub that cannot fill a whole block is unused) and step by
    ``step_bars`` (default ``oos_bars``, giving
    non-overlapping OOS).

    Bounds rather than materialized index lists, because bounds are the primitive: every
    other shape in the codebase (index lists here, ``is_idx``/``oos_idx`` tuples and
    date-string ranges in PhotonDesk) is a projection of these two pairs. Three copies of
    this loop existed with identical arithmetic — down to the variable names — so a
    boundary-off-by-one could disagree between the research core and the GUI while both
    looked correct in isolation.

    Raises ValueError on non-positive counts or a timeline too short for one window. Callers
    that must return an empty list instead of raising guard before calling; that difference
    is deliberate surface behaviour, not something to unify here.
    """
    if int(in_sample_bars) < 1 or int(oos_bars) < 1:
        raise ValueError("in_sample_bars and oos_bars must be >= 1")
    # `is None`, not truthiness: `step_bars=0` is falsy, so the original `if step_bars`
    # silently substituted `oos_bars` and the guard below could never see a zero.
    step = int(step_bars) if step_bars is not None else int(oos_bars)
    if step < 1:
        raise ValueError("step_bars must be >= 1")
    if in_sample_bars + oos_bars > total_bars:
        raise ValueError(
            f"need >= {in_sample_bars + oos_bars} dates for in_sample_bars={in_sample_bars} + "
            f"oos_bars={oos_bars}, got {total_bars}")
    out: list[tuple[tuple[int, int], tuple[int, int]]] = []
    offset = 0
    while offset + in_sample_bars + oos_bars <= total_bars:
        is_lo = 0 if anchored else offset
        is_hi = offset + in_sample_bars - 1
        oos_lo = offset + in_sample_bars
        # No clamp needed: the loop condition only admits an offset whose FULL oos block
        # fits, so this can never exceed total_bars - 1. The previous `min(..., total-1)`
        # implied partial trailing windows exist; they do not. Trailing bars that cannot
        # form a complete OOS block are simply unused.
        oos_hi = offset + in_sample_bars + oos_bars - 1
        out.append(((is_lo, is_hi), (oos_lo, oos_hi)))
        offset += step
    return out


def _bar_count_windows(T: int, in_sample_bars: int, oos_bars: int,
                       step_bars: Optional[int], anchored: bool) -> list[tuple[list, list]]:
    """P2.9 windows as ``(is_pos, oos_pos)`` index lists — a projection of the bounds above.

    Kept as the internal shape `walk_forward_optimize` consumes; the arithmetic now lives in
    one place.
    """
    return [
        (list(range(is_lo, is_hi + 1)), list(range(oos_lo, oos_hi + 1)))
        for (is_lo, is_hi), (oos_lo, oos_hi) in bar_count_window_bounds(
            T, in_sample_bars, oos_bars, step_bars, anchored=anchored
        )
    ]


def _materialize_window_specs(
    dates: list,
    *,
    n_windows: int,
    anchored: bool,
    in_sample_bars: Optional[int],
    oos_bars: Optional[int],
    step_bars: Optional[int],
) -> tuple[list[tuple[list, list]], int]:
    """Materialize the one exact ordered WFO index plan used by execution and resume."""
    total = len(dates)
    if oos_bars is not None or in_sample_bars is not None:
        if in_sample_bars is None or oos_bars is None:
            raise ValueError("bar-count windowing needs BOTH in_sample_bars and oos_bars")
        specs = _bar_count_windows(
            total, int(in_sample_bars), int(oos_bars), step_bars, anchored
        )
        if not specs:
            raise ValueError(
                f"no walk-forward window fits: in_sample_bars={in_sample_bars} + "
                f"oos_bars={oos_bars} exceeds {total} dates"
            )
        return specs, len(specs)
    if step_bars is not None:
        raise ValueError("step_bars requires in_sample_bars and oos_bars")
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1")
    if total < (n_windows + 1) * 2:
        raise ValueError(
            f"need >= {(n_windows + 1) * 2} dates for n_windows={n_windows}, got {total}"
        )
    segments = [list(segment) for segment in np.array_split(np.arange(total), n_windows + 1)]
    specs = []
    for index in range(1, n_windows + 1):
        oos_pos = segments[index]
        is_pos = (
            [position for segment in segments[:index] for position in segment]
            if anchored else list(segments[index - 1])
        )
        specs.append((is_pos, oos_pos))
    return specs, n_windows


def wfo_window_plan(
    df,
    *,
    n_windows: int = 3,
    anchored: bool = True,
    in_sample_bars: Optional[int] = None,
    oos_bars: Optional[int] = None,
    step_bars: Optional[int] = None,
    warmup_bars: int = DEFAULT_WFO_WARMUP_BARS,
) -> list[dict[str, Any]]:
    """Return the exact immutable-by-value window plan bound into a WFO resume identity."""
    dates = _unique_dates(df)
    specs, _ = _materialize_window_specs(
        dates,
        n_windows=n_windows,
        anchored=anchored,
        in_sample_bars=in_sample_bars,
        oos_bars=oos_bars,
        step_bars=step_bars,
    )
    plan = []
    for index, (is_pos, oos_pos) in enumerate(specs, start=1):
        warm_start = max(0, oos_pos[0] - int(warmup_bars))
        plan.append({
            "window_index": index,
            "is_idx": [int(is_pos[0]), int(is_pos[-1])],
            "oos_idx": [int(oos_pos[0]), int(oos_pos[-1])],
            "warmup_idx": [int(warm_start), int(oos_pos[0] - 1)] if warm_start < oos_pos[0] else None,
            "is_date_range": [str(dates[is_pos[0]]), str(dates[is_pos[-1]])],
            "oos_date_range": [str(dates[oos_pos[0]]), str(dates[oos_pos[-1]])],
        })
    return plan


def walk_forward_optimize(
    build: Callable[[dict], "tuple[Any, Optional[dict]]"],
    df,
    param_space: dict,
    *,
    objective,
    method: str = "grid",
    direction: Optional[str] = None,
    n_windows: int = 3,
    anchored: bool = True,
    in_sample_bars: Optional[int] = None,
    oos_bars: Optional[int] = None,
    step_bars: Optional[int] = None,
    warmup_bars: int = DEFAULT_WFO_WARMUP_BARS,
    initial_capital: float = 100_000.0,
    seed: int = 0,
    n_iter: int = 50,
    max_trials: int = 5000,
    capture_candidate_oos: bool = False,
    error_policy: str = "raise",
    should_cancel: Optional[Callable[[], bool]] = None,
    on_window_complete: Optional[Callable[[WFOWindow], None]] = None,
    on_window_commit: Optional[Callable[[WFOWindow], None]] = None,
    resume: bool = False,
    completed_windows: Optional[list[WFOWindow]] = None,
    n_workers: int = 1,
) -> WFOResult:
    """Walk-forward optimize `build` over `df` (MultiIndex (date,symbol) OHLCV). The timeline is
    split into n_windows+1 contiguous segments: segment 0 seeds the in-sample history, segments
    1..n_windows are the OOS blocks. IS = all prior segments (anchored) or just the previous one
    (rolling). Returns per-window winners and, only for non-overlapping windows, a hypothetical
    independent-window OOS index.

    ``in_sample_bars`` / ``oos_bars`` / ``step_bars`` (P2.9, opt-in): when ``oos_bars`` (and
    ``in_sample_bars``) are supplied, the timeline is windowed by EXPLICIT bar counts (RealTest-style)
    instead of the even ``n_windows`` split — anchored IS expands from index 0 each window, rolling IS
    slides a fixed ``in_sample_bars``-wide window forward, and OOS blocks are ``oos_bars`` wide and
    step by ``step_bars`` (default ``oos_bars`` => non-overlapping). ``n_windows`` is then derived from
    how many windows the counts produce. Either way the EXACT integer index windows the run used are
    persisted on ``WFOResult.windows_used`` so the caller can SEE the windows behind the result.

    ``capture_candidate_oos`` (P1.5b, opt-in): additionally run EACH searched candidate config
    forward on every non-overlapping OOS window and stitch its per-window OOS returns into one column, yielding a
    candidate x period OOS-return matrix on ``WFOResult.candidate_oos_returns`` so the overfit gate
    can compute honest RC/SPA/PBO over the REAL candidate set (not windows-as-models). Bounded
    memory: only return series are stored. Off by default (the OOS forward pass is N_candidates x
    heavier), so the standard path is unchanged. Overlapping windows return an explicit unavailable
    candidate-matrix status instead of duplicating economic periods.

    ``error_policy`` (P2.2, default ``"raise"``, fail-closed): how to treat a window that FAILS —
    the IS optimizer finds no winner (``no_is_winner``), the OOS forward run yields no usable
    equity (``empty_oos``), or OOS alignment cannot be verified (``oos_alignment``). Such a
    window contributes nothing to the stitched OOS curve / mean-WFE, so silently recording it
    would let the failure be averaged away over the surviving windows.
      * ``"raise"`` (default): the first failing window raises ``WFOWindowError`` — the caller learns
        the run is invalid instead of receiving a quietly-degraded result.
      * ``"skip"`` (opt-in): record the failed window (with its status) and COUNT it; the per-status
        tally is persisted on ``WFOResult.error_counts`` / ``WFOResult.n_errors`` so the drop is
        visible. Use only when a partially-failed walk-forward is acceptable and the caller will
        inspect the counts.

    ``n_workers`` is passed to each window's in-sample :func:`optimize` (its process pool)."""
    from photontest.shared_cache import SharedDataCache
    from . import optimizer as _optimizer
    _eng = _optimizer._eng
    from photontest.metrics.calculator import MetricsCalculator
    from .optimizer import resolve_direction, resolve_objective, validate_objective_label

    if error_policy not in ("raise", "skip"):
        raise ValueError(f"error_policy must be 'raise' or 'skip', got {error_policy!r}")
    prior_windows = list(completed_windows or [])
    if resume:
        if method not in {"grid", "random"}:
            raise ValueError("WFO resume supports only grid and seeded-random search")
        if capture_candidate_oos:
            raise ValueError("WFO resume does not support candidate-OOS capture")
    elif prior_windows:
        raise ValueError("completed_windows requires explicit resume=True")
    validate_objective_label(objective)
    direction = resolve_direction(objective, direction)
    obj_fn = resolve_objective(objective)
    dates = _unique_dates(df)

    window_specs, n_windows = _materialize_window_specs(
        dates,
        n_windows=n_windows,
        anchored=anchored,
        in_sample_bars=in_sample_bars,
        oos_bars=oos_bars,
        step_bars=step_bars,
    )
    overlapping_oos = any(
        current[1][0] <= previous[1][-1]
        for previous, current in zip(window_specs, window_specs[1:])
    )

    # the EXACT integer index windows actually used (persisted on the result so the caller sees them).
    # Cast to plain Python int — the legacy split builds positions from numpy arrays, and a numpy
    # int64 here is not JSON-serializable when a caller persists the result.
    windows_used = [
        {"is_idx": (int(is_pos[0]), int(is_pos[-1])), "oos_idx": (int(oos_pos[0]), int(oos_pos[-1]))}
        for (is_pos, oos_pos) in window_specs
    ]

    if len(prior_windows) > len(window_specs):
        raise ValueError("WFO resume contains more windows than the frozen plan")
    windows: list[WFOWindow] = []
    concat_equity: list[float] = []
    concat_dates: list = []
    level = 100.0  # compounding base for the stitched OOS curve

    # P1.5b candidate-OOS capture state. ``cand_keys`` is the canonical searched-config order (set
    # from the first window); ``cand_cols[key]`` accumulates that config's stitched OOS returns
    # across windows.
    candidate_configs_by_key: dict = {}
    candidate_sets: list = []
    capture_windows: list = []

    error_counts: dict = {}  # P2.2: per-status failed-window tally (skip policy only)
    cancel_fn = should_cancel if should_cancel is not None else (lambda: False)
    cancelled = False

    def _record_window(window: WFOWindow) -> None:
        if on_window_commit is not None:
            on_window_commit(window)
        windows.append(window)
        if on_window_complete is not None:
            try:
                on_window_complete(window)
            except Exception:
                logger.exception("WFO window progress callback failed for window %d", window.index)

    def _on_window_failure(idx: int, status: str, detail: str = "") -> None:
        # fail-closed by default: a failed window invalidates the run unless the caller opted into
        # "skip" (then record+count it so the drop is visible, never silently averaged away).
        if error_policy == "raise":
            raise WFOWindowError(idx, status, detail)
        error_counts[status] = error_counts.get(status, 0) + 1

    # A persisted WFO receipt is authoritative only as an exact contiguous prefix. Reconstruct the
    # same stitched result from that evidence before scheduling the first missing window.
    for expected_index, prior in enumerate(prior_windows, start=1):
        is_pos, oos_pos = window_specs[expected_index - 1]
        expected_is = (dates[is_pos[0]], dates[is_pos[-1]])
        expected_oos = (dates[oos_pos[0]], dates[oos_pos[-1]])
        if int(prior.index) != expected_index:
            raise ValueError("WFO resume windows must be an exact contiguous prefix")
        if (
            tuple(map(_date_key, prior.is_date_range)) != tuple(map(_date_key, expected_is))
            or tuple(map(_date_key, prior.oos_date_range)) != tuple(map(_date_key, expected_oos))
        ):
            raise ValueError(f"WFO resume window {expected_index} conflicts with the frozen plan")
        if prior.status != "ok":
            if error_policy == "raise":
                raise ValueError("raise-policy WFO resume cannot contain a failed window receipt")
            error_counts[prior.status] = error_counts.get(prior.status, 0) + 1
        else:
            expected_dates = [dates[p] for p in oos_pos]
            if len(prior.oos_equity) != len(prior.oos_dates):
                raise ValueError(f"WFO resume window {expected_index} has incomplete OOS evidence")
            if [_date_key(d) for d in prior.oos_dates] != [_date_key(d) for d in expected_dates]:
                raise ValueError(f"WFO resume window {expected_index} has invalid OOS dates")
            if not prior.oos_equity or not prior.training_sample or not prior.oos_sample:
                raise ValueError(f"WFO resume window {expected_index} is missing required evidence")
            if prior.oos_opening_equity is None:
                raise ValueError(
                    f"WFO resume window {expected_index} is missing OOS opening equity; "
                    "rerun WFO without resume into a new output to use corrected sample returns"
                )
            base = prior.oos_opening_equity
            if base:
                for equity in prior.oos_equity:
                    concat_equity.append(level * (equity / base))
                level = concat_equity[-1]
                concat_dates.extend(prior.oos_dates)
        windows.append(prior)

    for i, (is_pos, oos_pos) in enumerate(
        window_specs[len(prior_windows):], start=len(prior_windows) + 1
    ):
        if cancel_fn():
            cancelled = True
            break
        is_dates = [dates[p] for p in is_pos]
        oos_dates = [dates[p] for p in oos_pos]
        warm_start = max(0, oos_pos[0] - int(warmup_bars))
        oos_with_warm_dates = [dates[p] for p in range(warm_start, oos_pos[-1] + 1)]
        n_oos = len(oos_pos)
        is_rng = (is_dates[0], is_dates[-1])
        oos_rng = (oos_dates[0], oos_dates[-1])
        training_sample = _sample_descriptor(
            role="training",
            score_dates=is_dates,
            lineage="walk_forward.in_sample",
            sample_index=i,
            indices=[int(value) for value in is_pos],
        )
        warmup_dates = [dates[p] for p in range(warm_start, oos_pos[0])]
        oos_sample = _sample_descriptor(
            role="out_of_sample",
            score_dates=oos_dates,
            lineage="walk_forward.frozen_winner",
            sample_index=i,
            indices=[int(value) for value in oos_pos],
            warmup_dates=warmup_dates,
        )

        # --- IS: optimize on the in-sample window (nested D1) ---
        is_res = optimize(build, SharedDataCache.from_df(_slice_by_dates(df, is_dates)),
                          param_space, objective=objective, method=method, direction=direction,
                          initial_capital=initial_capital, seed=seed, n_iter=n_iter,
                          max_trials=max_trials, sample_descriptor=training_sample,
                          should_cancel=cancel_fn, n_workers=n_workers)
        if is_res.cancelled or cancel_fn():
            cancelled = True
            break
        if is_res.best is None:
            _on_window_failure(i, "no_is_winner", "IS optimizer found no winning config")
            _record_window(WFOWindow(
                i, is_rng, oos_rng, None, None, is_res.n_trials, [], [], None,
                "no_is_winner", training_sample=training_sample, oos_sample=oos_sample,
            ))
            continue
        best_cfg = is_res.best.config

        # IS metrics: the winning trial's full metric dict, already computed during selection
        # (don't re-run the IS window). §5.1 needs the grouped dict, not just the scalar objective.
        is_metrics = dict(is_res.best.metrics) if is_res.best.metrics else {}

        # --- OOS: run the FROZEN winner forward with warmup, score within-window ---
        oos_cache = SharedDataCache.from_df(_slice_by_dates(df, oos_with_warm_dates))
        if capture_candidate_oos and getattr(oos_cache, "all_dates", None) is None:
            alignment_error = (
                "OOS cache is missing all_dates; cannot verify candidate OOS alignment"
            )
            _on_window_failure(i, "oos_alignment", alignment_error)
            _record_window(WFOWindow(i, is_rng, oos_rng, best_cfg, is_res.best.objective,
                                     is_res.n_trials, [], [], None, "oos_alignment",
                                     is_metrics=is_metrics, training_sample=training_sample,
                                     oos_sample=oos_sample))
            continue
        oos_port: dict = {}
        try:
            strategies, options = build(best_cfg)
            results = _eng.run_backtest_advanced_fast(strategies, oos_cache, initial_capital, options=options or {})
            oos_port = _select_portfolio_result(results)
            eq = list(oos_port.get("equity_curve") or [])
        except Exception as exc:
            logger.warning("WFO window %d OOS run failed for %s: %s", i, best_cfg, exc)
            eq = []
        if not eq:
            _on_window_failure(i, "empty_oos", "OOS forward run produced no usable equity")
            _record_window(WFOWindow(i, is_rng, oos_rng, best_cfg, is_res.best.objective,
                                     is_res.n_trials, [], [], None, "empty_oos",
                                     is_metrics=is_metrics, training_sample=training_sample,
                                     oos_sample=oos_sample))
            continue
        alignment_error = _oos_alignment_error(eq, oos_port, oos_with_warm_dates)
        if alignment_error:
            _on_window_failure(i, "oos_alignment", alignment_error)
            _record_window(WFOWindow(i, is_rng, oos_rng, best_cfg, is_res.best.objective,
                                     is_res.n_trials, [], [], None, "oos_alignment",
                                     is_metrics=is_metrics, training_sample=training_sample,
                                     oos_sample=oos_sample))
            continue
        # OOS metrics: MetricsCalculator on the within-window OOS slice (so Sharpe etc. reflect
        # only the out-of-sample bars, not warmup). WFE = OOS objective / IS objective (guard 0/None).
        oos_slice = slice_economic_result(
            oos_port,
            start=len(eq) - n_oos,
            stop=len(eq),
        )
        oos_eq = list(oos_slice["equity_curve"])
        opening_equity = oos_slice["initial_capital"]
        oos_ret = (
            oos_eq[-1] / opening_equity - 1.0
            if opening_equity
            else None
        )
        if opening_equity:
            for e in oos_eq:
                concat_equity.append(level * (e / opening_equity))
            level = concat_equity[-1] if concat_equity else level
            concat_dates.extend(oos_dates[:len(oos_eq)])
        try:
            oos_metrics = MetricsCalculator(oos_slice).calculate_all()
        except Exception as exc:
            logger.warning("WFO window %d OOS metrics failed for %s: %s", i, best_cfg, exc)
            oos_metrics = {}
        oos_obj = obj_fn(oos_metrics, oos_slice)
        is_obj = is_res.best.objective
        wfe = None
        if (oos_obj is not None and is_obj is not None and isinstance(is_obj, (int, float))
                and math.isfinite(float(is_obj)) and float(is_obj) != 0.0
                and isinstance(oos_obj, (int, float)) and math.isfinite(float(oos_obj))):
            wfe = float(oos_obj) / float(is_obj)

        _record_window(WFOWindow(i, is_rng, oos_rng, best_cfg, is_res.best.objective,
                                 is_res.n_trials, oos_eq, oos_dates, oos_ret, "ok",
                                 is_metrics=is_metrics, oos_metrics=oos_metrics, wfe=wfe,
                                 training_sample=training_sample, oos_sample=oos_sample,
                                 oos_opening_equity=opening_equity))

        # --- P1.5b: run EACH searched candidate forward on THIS OOS window (candidate-level OOS) ---
        if capture_candidate_oos:
            win_cand = [(_cfg_key(t.config), t.config) for t in is_res.trials]
            for (k, cfg) in win_cand:
                candidate_configs_by_key.setdefault(k, dict(cfg))
            candidate_sets.append({
                "window": i,
                "configs": [dict(cfg) for _key, cfg in win_cand],
            })
            capture_windows.append({
                "window": i,
                "cache": oos_cache,
                "n_oos": n_oos,
            })

    candidate_oos_returns = None
    if capture_candidate_oos and overlapping_oos:
        candidate_oos_returns = {
            "status": "unavailable_overlapping_windows",
            "reason": (
                "OOS windows overlap; candidate returns cannot be combined into an "
                "aggregate statistical matrix without duplicating economic periods."
            ),
            "matrix": None,
            "n_candidates": len(candidate_configs_by_key),
            "configs": [dict(config) for config in candidate_configs_by_key.values()],
            "candidate_sets": list(candidate_sets),
            "cells": [],
        }
    elif capture_candidate_oos:
        # The candidate universe may change by window (especially adaptive search). Use
        # the union and evaluate every candidate on every successful OOS sample. This is
        # more work, but it prevents window-1's candidate set from silently deleting later evidence.
        cand_keys = list(candidate_configs_by_key)
        cand_configs = [candidate_configs_by_key[key] for key in cand_keys]
        cand_cols = {key: [] for key in cand_keys}
        cells: list[dict] = []
        complete = True
        for window in capture_windows:
            for key in cand_keys:
                if cancel_fn():
                    cancelled = True
                    complete = False
                    break
                result = _oos_forward_returns(
                    build,
                    candidate_configs_by_key[key],
                    window["cache"],
                    n_oos=window["n_oos"],
                    initial_capital=initial_capital,
                    eng=_eng,
                )
                cells.append({
                    "window": window["window"],
                    "config": dict(candidate_configs_by_key[key]),
                    "status": result["status"],
                    "error": result.get("error"),
                })
                if result["status"] == "ok":
                    cand_cols[key].extend(result["returns"])
                else:
                    complete = False
            if cancelled:
                break
        candidate_oos_returns = _build_candidate_matrix(
            cand_keys,
            cand_configs,
            cand_cols,
            candidate_sets=candidate_sets,
            cells=cells,
        )
        if not complete:
            candidate_oos_returns["status"] = "incomplete"
            candidate_oos_returns["matrix"] = None

    param_history = [w.best_config for w in windows if w.status == "ok"]
    wfes = [w.wfe for w in windows if w.wfe is not None and math.isfinite(w.wfe)]
    mean_wfe = float(np.mean(wfes)) if wfes else None
    aggregate_status = "hypothetical_independent_window_index"
    aggregate_reason = None
    if overlapping_oos:
        concat_equity = []
        concat_dates = []
        aggregate_status = "unavailable_overlapping_windows"
        aggregate_reason = (
            "OOS windows overlap; no combined investment history is available. "
            "Inspect the retained independent windows and their descriptive summaries."
        )
    elif any(window.status == "ok" and not window.oos_opening_equity for window in windows):
        concat_equity = []
        concat_dates = []
        aggregate_status = "unavailable_invalid_opening_equity"
        aggregate_reason = "At least one OOS window has zero opening equity."
    aggregate_opening_equity = 100.0 if concat_equity else None
    return WFOResult(windows, param_history, concat_equity, concat_dates, n_windows, anchored,
                     mean_wfe=mean_wfe, candidate_oos_returns=candidate_oos_returns,
                     error_counts=dict(error_counts), windows_used=windows_used,
                     cancelled=cancelled, aggregate_status=aggregate_status,
                     aggregate_reason=aggregate_reason,
                     aggregate_opening_equity=aggregate_opening_equity)


@dataclass
class CVScoredConfig:
    config: dict
    cv_score: Optional[float]   # backward-compatible alias of selection_score (training aggregate)
    fold_scores: list           # per-fold TRAINING objective values used for selection
    n_folds_scored: int
    # P1.5b: this config's per-fold OUT-OF-SAMPLE return SERIES (list[list[float]]), captured when
    # cross_validated_optimize(capture_candidate_returns=True). Lets the overfit gate build a
    # candidate x period OOS matrix (NOT folds-as-models). None when capture is off (default).
    fold_returns: Optional[list] = None
    selection_score: Optional[float] = None
    validation_score: Optional[float] = None
    validation_fold_scores: list = field(default_factory=list)
    n_validation_folds: int = 0
    status: str = "ok"
    fold_results: list = field(default_factory=list)


@dataclass
class CVOptimizeResult:
    best_config: Optional[dict]
    best_cv_score: Optional[float]
    scored: list                # list[CVScoredConfig], in config order
    n_splits: int
    direction: str
    agg: str
    folds: list = field(default_factory=list)
    selected_oos_returns: list = field(default_factory=list)
    fold_winners: list = field(default_factory=list)
    status: str = "ok"


def cross_validated_optimize(
    build: Callable[[dict], "tuple[Any, Optional[dict]]"],
    df,
    param_space: dict,
    *,
    objective,
    method: str = "grid",
    direction: Optional[str] = None,
    n_splits: int = 4,
    embargo_frac: float = 0.0,
    agg: str = "mean",
    initial_capital: float = 100_000.0,
    seed: int = 0,
    n_iter: int = 50,
    max_trials: int = 5000,
    capture_candidate_returns: bool = False,
    warmup_bars: int = DEFAULT_WFO_WARMUP_BARS,
) -> CVOptimizeResult:
    """Purged K-fold optimization with training-only selection and separate validation evidence.

    Every candidate is evaluated on each fold's explicit ``train_idx`` and on the frozen validation
    sample. A training sample split by the test block runs as separate continuous segments, scored
    as the bar-weighted mean of the segment objectives (RES-00). ``selection_score`` / ``cv_score``
    aggregate TRAINING objectives; validation objectives
    and return series are reported separately and never influence selection. Validation caches include
    a bounded pre-window warmup, but metrics and returns use only the validation dates.

    ``capture_candidate_returns`` (P1.5b, opt-in): also retain EACH config's per-fold OOS return
    SERIES on ``CVScoredConfig.fold_returns`` so the overfit gate can build a candidate x period OOS
    matrix and run honest RC/SPA/PBO over the REAL candidate set (NOT folds-as-models). Off by
    default; stores return series only (bounded memory)."""
    from photontest.shared_cache import SharedDataCache
    from . import optimizer as _optimizer
    _eng = _optimizer._eng
    from photontest.metrics.calculator import MetricsCalculator
    from .optimizer import (
        _curve_to_returns,
        _grid_configs,
        _random_configs,
        resolve_direction,
        resolve_objective,
        validate_objective_label,
    )
    from .cross_validation import purged_kfold_indices

    validate_objective_label(objective)
    direction = resolve_direction(objective, direction)
    dates = _unique_dates(df)
    obj_fn = resolve_objective(objective)
    if method == "grid":
        configs = _grid_configs(param_space)[:max_trials]
    elif method == "random":
        configs = _random_configs(param_space, min(int(n_iter), int(max_trials)), seed)
    else:
        raise ValueError(f"unknown method {method!r}; expected 'grid' or 'random'")

    folds = purged_kfold_indices(len(dates), n_splits, embargo_frac=embargo_frac)
    oos_fold_indices = _embargoed_oos_fold_indices(folds, len(dates), embargo_frac)

    fold_inputs: list[dict] = []
    for fold_index, ((train_idx, _test_idx), validation_idx) in enumerate(
        zip(folds, oos_fold_indices), start=1,
    ):
        train_pos = [int(value) for value in train_idx]
        validation_pos = [int(value) for value in validation_idx]
        if not train_pos or not validation_pos:
            raise ValueError(f"CV fold {fold_index} has an empty training or validation sample")
        train_dates = [dates[pos] for pos in train_pos]
        validation_dates = [dates[pos] for pos in validation_pos]
        warm_start = max(0, validation_pos[0] - max(0, int(warmup_bars)))
        warmup_pos = list(range(warm_start, validation_pos[0]))
        warmup_dates = [dates[pos] for pos in warmup_pos]
        loaded_validation_dates = warmup_dates + validation_dates
        # RES-00: the training sample of a middle fold is two runs of bars (before and after
        # the test block); each runs on its own so no position spans the test period.
        train_segments = np.split(
            np.asarray(train_pos), np.flatnonzero(np.diff(train_pos) > 1) + 1
        )
        fold_inputs.append({
            "index": fold_index,
            "train_caches": [
                (SharedDataCache.from_df(_slice_by_dates(df, [dates[p] for p in segment])),
                 len(segment))
                for segment in train_segments
            ],
            "validation_cache": SharedDataCache.from_df(
                _slice_by_dates(df, loaded_validation_dates)
            ),
            "n_validation": len(validation_dates),
            "training_sample": _sample_descriptor(
                role="training",
                score_dates=train_dates,
                lineage="purged_kfold.train_idx",
                sample_index=fold_index,
                indices=train_pos,
            ),
            "validation_sample": _sample_descriptor(
                role="validation",
                score_dates=validation_dates,
                lineage="purged_kfold.test_idx",
                sample_index=fold_index,
                indices=validation_pos,
                warmup_dates=warmup_dates,
            ),
        })

    def _aggregate(values: list[float]) -> Optional[float]:
        if len(values) != len(fold_inputs):
            return None
        return float(np.median(values)) if agg == "median" else float(np.mean(values))

    def _evaluate(cache, cfg, *, n_scored: Optional[int] = None):
        try:
            strategies, options = build(cfg)
            result = _eng.run_backtest_advanced_fast(
                strategies, cache, initial_capital, options=options or {},
            )
            portfolio = _select_portfolio_result(result)
            equity = list(portfolio.get("equity_curve") or [])
            if not equity:
                return {"status": "empty", "error": "engine produced no equity curve"}
            if n_scored is not None:
                raw_expected_dates = getattr(cache, "all_dates", None)
                expected_dates = list(raw_expected_dates) if raw_expected_dates is not None else []
                alignment_error = _oos_alignment_error(equity, portfolio, expected_dates)
                if alignment_error:
                    return {"status": "alignment_error", "error": alignment_error}
                equity = equity[-int(n_scored):]
            if n_scored is not None:
                scored_portfolio = slice_economic_result(
                    portfolio,
                    start=len(portfolio.get("equity_curve") or []) - int(n_scored),
                    stop=len(portfolio.get("equity_curve") or []),
                )
            else:
                scored_portfolio = dict(portfolio)
            metrics = MetricsCalculator(scored_portfolio).calculate_all()
            raw_score = obj_fn(metrics, scored_portfolio)
            if raw_score is None or not math.isfinite(float(raw_score)):
                return {"status": "invalid_objective", "error": "objective is not finite"}
            return {
                "status": "ok",
                "score": float(raw_score),
                "returns": _curve_to_returns(
                    equity,
                    initial_capital=(
                        scored_portfolio.get("initial_capital")
                        if n_scored is not None else None
                    ),
                ),
            }
        except Exception as exc:
            logger.warning("CV fold eval failed for %s: %s", cfg, exc)
            return {"status": "error", "error": str(exc)}

    def _evaluate_training(segments, cfg):
        """Bar-weighted mean of the segment scores; any failed segment fails the fold."""
        results = [_evaluate(cache, cfg) for cache, _ in segments]
        failed = next((r for r in results if r["status"] != "ok"), None)
        if failed is not None or len(results) == 1:
            return failed or results[0]
        total = sum(n for _, n in segments)
        return {
            "status": "ok",
            "score": sum(r["score"] * n for r, (_, n) in zip(results, segments)) / total,
        }

    scored: list[CVScoredConfig] = []
    for cfg in configs:
        training_scores: list[float] = []
        validation_scores: list[float] = []
        fold_returns: list[Optional[list]] = []
        fold_results: list[dict] = []
        for fold in fold_inputs:
            train_result = _evaluate_training(fold["train_caches"], cfg)
            validation_result = _evaluate(
                fold["validation_cache"], cfg, n_scored=fold["n_validation"],
            )
            if train_result["status"] == "ok":
                training_scores.append(train_result["score"])
            if validation_result["status"] == "ok":
                validation_scores.append(validation_result["score"])
            fold_returns.append(
                list(validation_result.get("returns") or [])
                if validation_result["status"] == "ok" else None
            )
            fold_results.append({
                "fold": fold["index"],
                "status": (
                    "ok" if train_result["status"] == validation_result["status"] == "ok"
                    else "error"
                ),
                "training_status": train_result["status"],
                "validation_status": validation_result["status"],
                "training_score": train_result.get("score"),
                "validation_score": validation_result.get("score"),
                "validation_returns": (
                    list(validation_result.get("returns") or [])
                    if validation_result["status"] == "ok" else None
                ),
                "error": train_result.get("error") or validation_result.get("error"),
            })
        selection_score = _aggregate(training_scores)
        validation_score = _aggregate(validation_scores)
        status = "ok" if selection_score is not None and validation_score is not None else "error"
        scored.append(CVScoredConfig(
            config=dict(cfg),
            cv_score=selection_score,
            fold_scores=training_scores,
            n_folds_scored=len(training_scores),
            fold_returns=(fold_returns if capture_candidate_returns else None),
            selection_score=selection_score,
            validation_score=validation_score,
            validation_fold_scores=validation_scores,
            n_validation_folds=len(validation_scores),
            status=status,
            fold_results=fold_results,
        ))

    # Freeze one winner per fold from TRAINING scores only, then expose that winner's
    # validation returns as the selected OOS process. Validation values never choose a winner.
    fold_winners: list[Optional[dict]] = []
    selected_oos_returns: list[Optional[list]] = []
    winner_counts: dict[tuple, int] = {}
    for fold_offset in range(len(fold_inputs)):
        candidates = [
            row for row in scored
            if len(row.fold_results) > fold_offset
            and row.fold_results[fold_offset]["training_status"] == "ok"
        ]
        if not candidates:
            fold_winners.append(None)
            selected_oos_returns.append(None)
            continue
        winner = (max if str(direction).lower() != "min" else min)(
            candidates,
            key=lambda row: row.fold_results[fold_offset]["training_score"],
        )
        fold_winners.append(dict(winner.config))
        selected_oos_returns.append(
            winner.fold_results[fold_offset].get("validation_returns")
        )
        key = _cfg_key(winner.config)
        winner_counts[key] = winner_counts.get(key, 0) + 1

    eligible = [row for row in scored if row.status == "ok" and row.selection_score is not None]
    best = None
    if eligible:
        max_wins = max(winner_counts.get(_cfg_key(row.config), 0) for row in eligible)
        most_selected = [
            row for row in eligible
            if winner_counts.get(_cfg_key(row.config), 0) == max_wins
        ]
        best = (max if str(direction).lower() != "min" else min)(
            most_selected, key=lambda row: row.selection_score,
        )
    complete = (
        best is not None
        and all(value is not None for value in fold_winners)
        and all(value is not None for value in selected_oos_returns)
    )
    fold_receipts = [
        {
            "index": fold["index"],
            "training_sample": fold["training_sample"],
            "validation_sample": fold["validation_sample"],
            "winner": fold_winners[index],
        }
        for index, fold in enumerate(fold_inputs)
    ]
    return CVOptimizeResult(
        best_config=(best.config if best else None),
        best_cv_score=(best.selection_score if best else None),
        scored=scored, n_splits=len(folds), direction=str(direction).lower(), agg=agg,
        folds=fold_receipts,
        selected_oos_returns=selected_oos_returns,
        fold_winners=fold_winners,
        status=("ok" if complete else "error"),
    )
