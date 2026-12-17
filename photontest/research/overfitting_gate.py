"""§4.e overfitting GATE — auto-wire DSR/PBO + White RC/Hansen SPA from captured trials.

The gate builds the `returns_matrix` (T periods x N configs/windows/folds) and `trial_sharpes`
INTERNALLY from in-memory optimizer/WFO/CV results, so callers never assemble a matrix by hand.
It is read-only: it consumes already-computed equity/return series and never runs the engine.

SAFETY — full-history vs OOS-honest (the key correctness fix). There are two scopes, recorded on
the result so the IS/OOS meaning is unambiguous and never duplicated as a metric:

- ``scope="in_sample_only"`` — input is a SINGLE ``optimize()`` run whose ``best`` was selected on
  the full supplied cache. PBO's internal CSCV split recovers an OOS rank for the SELECTION process
  (that part is honest), but DSR/PSR/RC/SPA on ``best``'s returns are in-sample / full-history. This
  path WARNS and carries no OOS wording.
- ``scope="oos"`` — input columns are per-window (WFO) / per-fold (CV) genuinely OUT-OF-SAMPLE
  returns (params chosen on IS, applied OOS). This is the honest gate the spec (§256) requires.

Pure numpy/std-lib; the math lives in ``photontest.metrics.overfitting`` and ``reality_check``.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from photontest.metrics.overfitting import (
    _per_period_sharpe,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
)
from .reality_check import reality_check_spa
from .optimizer import OptimizeResult, _curve_to_returns
from .walk_forward import WFOResult, CVOptimizeResult


@dataclass(frozen=True)
class OverfitGateResult:
    dsr: Optional[float]
    psr: Optional[float]
    pbo: Optional[float]
    pbo_detail: dict
    reality_check_p: Optional[float]
    spa_p: Optional[float]
    n_trials: int
    verdict: str
    scope: str                 # "in_sample_only" | "oos" (OOS-honesty lives here, NOT a metric)
    dsr_detail: dict = field(default_factory=dict)  # when dsr is None: {"status","reason"} (never fabricated)


def _verdict(dsr: Optional[float], pbo: Optional[float]) -> str:
    """robust = strong deflated edge AND a generalizing selection; overfit = the selection process
    fails out-of-sample (PBO high); everything else is suspect."""
    if dsr is not None and dsr >= 0.9 and pbo is not None and pbo <= 0.1:
        return "robust"
    if pbo is not None and pbo >= 0.5:
        return "overfit"
    return "suspect"


def _finite(x) -> Optional[float]:
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    return xf if math.isfinite(xf) else None


def _resolve_n_for_dsr(n_trials_override: Optional[int], fallback: int) -> int:
    """Honest DSR multiplicity N. A POSITIVE explicit override (e.g. the durable trial registry's
    accumulated count) wins; a missing/non-positive override falls back to the in-memory candidate-
    set size so N is never zeroed (zero would silently disable selection-bias deflation)."""
    if n_trials_override is not None and int(n_trials_override) > 0:
        return int(n_trials_override)
    return int(fallback)


def _gate_from_matrix(
    returns_matrix: np.ndarray,
    trial_sharpes,
    best_idx: int,
    n_trials_for_dsr: int,
    *,
    scope: str,
    n_splits: int,
    n_boot: int,
    block_size: float,
    seed: int,
) -> OverfitGateResult:
    """Shared math for every entry point. ``returns_matrix`` is [T x N] per-period returns;
    ``best_idx`` selects the column to run DSR/PSR on; ``n_trials_for_dsr`` is the DSR multiplicity N."""
    pbo_detail = probability_of_backtest_overfitting(returns_matrix, n_splits)
    pbo = _finite(pbo_detail.get("pbo"))

    best_returns = np.asarray(returns_matrix[:, best_idx], dtype=np.float64)
    dsr = _finite(deflated_sharpe_ratio(best_returns, trial_sharpes, n_trials=n_trials_for_dsr))
    psr = _finite(probabilistic_sharpe_ratio(best_returns))

    rc = reality_check_spa(returns_matrix, n_boot=n_boot, block_size=block_size, seed=seed)
    reality_check_p = _finite(rc.get("reality_check_p"))
    spa_p = _finite(rc.get("spa_p"))

    return OverfitGateResult(
        dsr=dsr, psr=psr, pbo=pbo, pbo_detail=pbo_detail,
        reality_check_p=reality_check_p, spa_p=spa_p,
        n_trials=int(n_trials_for_dsr), verdict=_verdict(dsr, pbo), scope=scope,
    )


def _gate_from_concat_oos(
    oos_returns,
    n_trials_for_dsr: int,
    *,
    insufficient_reason: str,
) -> OverfitGateResult:
    """OOS-HONEST selected-process gate (P1.5). Evaluates the FROZEN-parameter *concatenated* OOS
    return series as ONE strategy: PSR over that single series.

    R1.2 (DSR honesty): with NO candidate-level OOS matrix there is NO real cross-trial Sharpe
    distribution to deflate against. The old code fed ``deflated_sharpe_ratio`` a single-element
    ``trial_sharpes`` list (the concatenated path's own Sharpe), for which ``expected_max_sharpe``
    returns 0.0 -> the "DSR" silently collapsed to the PSR and was N-INDEPENDENT (no deflation). That
    is statistically inert. Per the Codex correction we NEVER fabricate variance from N alone, so we
    report ``dsr=None`` (PSR-only) with an explicit ``dsr_detail`` reason instead.

    RC/SPA/PBO are likewise ``None`` (``pbo_detail`` status ``insufficient_data``): an honest
    Reality-Check/SPA/PBO needs candidate-level OOS-return matrices. When those matrices ARE present
    (P1.5b), callers use ``_gate_with_candidate_matrix`` instead; this path is the fail-closed
    fallback when WFO/CV did NOT capture them. Treating the per-window/per-fold OOS columns as
    competing "models" is the selection leak this task removes, so we refuse a windows-as-models stat."""
    r = np.asarray(oos_returns, dtype=np.float64)
    psr = _finite(probabilistic_sharpe_ratio(r))
    pbo_detail = {"status": "insufficient_data", "pbo": None, "reason": insufficient_reason}
    dsr_detail = {
        "status": "unavailable",
        "reason": (
            "DSR needs a real candidate-level OOS Sharpe distribution to deflate against; the "
            "selected-process result carries no candidate matrix (PSR-only, never fabricated from N)"),
    }
    return OverfitGateResult(
        dsr=None, psr=psr, pbo=None, pbo_detail=pbo_detail,
        reality_check_p=None, spa_p=None,
        n_trials=int(n_trials_for_dsr), verdict=_verdict(None, None), scope="oos",
        dsr_detail=dsr_detail,
    )


def _extract_candidate_matrix(candidate) -> Optional[np.ndarray]:
    """Validate a captured candidate-OOS payload into a finite [T x N] matrix (N>=2, T>=2). Returns
    None (fail-closed) on anything malformed/ragged — never fabricates or pads."""
    if not isinstance(candidate, dict):
        return None
    raw = candidate.get("matrix")
    if raw is None:
        return None
    try:
        M = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if M.ndim != 2:
        return None
    T, N = M.shape
    if T < 2 or N < 2 or not np.isfinite(M).all():
        return None
    return M


def _candidate_column_sharpes(candidate_matrix: np.ndarray) -> list[float]:
    """The REAL cross-trial Sharpe distribution: per-period Sharpe of EACH candidate's OOS column.
    This is what ``deflated_sharpe_ratio`` deflates against (R1.2) — NOT a single-element list nor a
    variance fabricated from N. Drops degenerate (zero-variance/<2-period) columns; never pads."""
    M = np.asarray(candidate_matrix, dtype=np.float64)
    return [s for s in (_per_period_sharpe(M[:, j]) for j in range(M.shape[1])) if s is not None]


def _gate_with_candidate_matrix(
    oos_returns,
    n_trials_for_dsr: int,
    candidate_matrix: np.ndarray,
    *,
    insufficient_reason: str,
    n_splits: int,
    n_boot: int,
    block_size: float,
    seed: int,
) -> OverfitGateResult:
    """OOS-HONEST gate WITH a candidate-level OOS matrix (P1.5b). DSR/PSR stay on the FROZEN-winner
    concatenated OOS series (the deployed strategy under test); RC/SPA/PBO run over the REAL
    candidate set (each searched config's OOS returns), so they are honest and NOT windows-as-models.
    R1.2: the DSR deflates ``oos_returns`` against the REAL per-candidate OOS Sharpe distribution
    (``_candidate_column_sharpes``), so a high concatenated-path Sharpe is penalised for the
    multiplicity of configs searched (and the penalty grows with N). If <2 finite candidate Sharpes
    survive, the distribution is degenerate and we fail closed (dsr=None + reason) rather than feed a
    single-element list (which would make DSR N-independent — the inert bug this task removes)."""
    r = np.asarray(oos_returns, dtype=np.float64)
    candidate_sharpes = _candidate_column_sharpes(candidate_matrix)
    if len(candidate_sharpes) < 2:
        dsr, dsr_detail = None, {"status": "unavailable", "reason": insufficient_reason}
    else:
        dsr = _finite(deflated_sharpe_ratio(r, candidate_sharpes, n_trials=n_trials_for_dsr))
        dsr_detail = {}
    psr = _finite(probabilistic_sharpe_ratio(r))

    pbo_detail = probability_of_backtest_overfitting(candidate_matrix, n_splits)
    pbo = _finite(pbo_detail.get("pbo"))
    rc = reality_check_spa(candidate_matrix, n_boot=n_boot, block_size=block_size, seed=seed)
    reality_check_p = _finite(rc.get("reality_check_p"))
    spa_p = _finite(rc.get("spa_p"))

    return OverfitGateResult(
        dsr=dsr, psr=psr, pbo=pbo, pbo_detail=pbo_detail,
        reality_check_p=reality_check_p, spa_p=spa_p,
        n_trials=int(n_trials_for_dsr), verdict=_verdict(dsr, pbo), scope="oos",
        dsr_detail=dsr_detail,
    )


def overfitting_gate_result(
    result,
    *,
    n_splits: int = 16,
    n_boot: int = 1000,
    block_size: float = 10,
    seed: int = 0,
    n_trials_override: Optional[int] = None,
) -> OverfitGateResult:
    """DUAL-API pure front door. Dispatches on the in-memory ``result`` type:

    - ``WFOResult``        -> ``overfitting_gate_wfo`` (OOS-honest, scope="oos", no warning);
    - ``CVOptimizeResult`` -> ``overfitting_gate_cv``  (OOS-honest, scope="oos", no warning);
    - otherwise an ``OptimizeResult`` single full-history run -> the in-sample-only path below,
      which WARNS and labels ``scope="in_sample_only"`` (DSR/PSR are full-history).

    This is the pure fn the durable MCP ``run_overfitting_gate`` loads a stored result then calls.
    """
    if isinstance(result, WFOResult):
        return overfitting_gate_wfo(result, n_splits=n_splits, n_boot=n_boot, block_size=block_size,
                                    seed=seed, n_trials_override=n_trials_override)
    if isinstance(result, CVOptimizeResult):
        return overfitting_gate_cv(result, n_splits=n_splits, n_boot=n_boot, block_size=block_size,
                                   seed=seed, n_trials_override=n_trials_override)

    # --- OptimizeResult (single full-history run): in-sample-only path ---
    # The gate's columns are RETURN SERIES, so admit every trial that ran (status="ok") and carries
    # captured returns — NOT just ``ok_trials`` (which additionally requires a FINITE scalar
    # objective). A no-drawdown winner has an infinite Calmar/MAR that the optimizer coerces to a
    # None objective; dropping it would starve PBO and wrongly zero a robust strategy. Trials with a
    # finite objective are a subset of these, so this leaves the existing finite-objective paths
    # byte-identical.
    ok = [t for t in result.trials if t.status == "ok" and t.returns is not None]
    if not ok:
        # Fall back to the stricter set so the error message stays accurate when nothing captured.
        ok = list(result.ok_trials)
    if not ok or any(t.returns is None for t in ok):
        raise ValueError(
            "overfitting_gate_result requires optimize(capture_returns=True); "
            "some trials have no returns")

    T = min(len(t.returns) for t in ok)
    if T < 2:
        raise ValueError(
            "overfitting_gate_result needs >= 2 captured return periods per trial")
    returns_matrix = np.asarray([t.returns[:T] for t in ok], dtype=np.float64).T  # [T x N]
    trial_sharpes = [s for s in (_per_period_sharpe(np.asarray(t.returns[:T], dtype=np.float64))
                                 for t in ok) if s is not None]

    # best column = position of result.best within ok (identity, not value-equality)
    best_idx = next((j for j, t in enumerate(ok) if t is result.best), 0)
    n_for_dsr = int(n_trials_override) if n_trials_override is not None else len(ok)

    warnings.warn(
        "single-run optimize() gate is in-sample; DSR/PSR are full-history — pass a WFO/CV "
        "result for OOS-honest confidence", UserWarning, stacklevel=2)
    return _gate_from_matrix(
        returns_matrix, trial_sharpes, best_idx, n_for_dsr,
        scope="in_sample_only", n_splits=n_splits, n_boot=n_boot, block_size=block_size, seed=seed)


def _wfo_searched_config_count(wfo: WFOResult) -> int:
    """Honest DSR multiplicity N for a WFO = the number of CONFIGS SEARCHED (the candidate set),
    NOT the number of windows. Each window's IS optimize searches the same param space, so the
    candidate-set size is the max per-window IS-trial count across OK windows (a window may truncate
    differently). Fall back to total IS trials, then >=1, so N is never zero."""
    per_window = [int(w.n_is_trials) for w in wfo.windows
                  if w.status == "ok" and isinstance(getattr(w, "n_is_trials", None), int)]
    if per_window:
        return max(per_window)
    total = sum(int(getattr(w, "n_is_trials", 0) or 0) for w in wfo.windows)
    return max(1, total)


def overfitting_gate_wfo(
    wfo: WFOResult,
    *,
    n_splits: int = 16,
    n_boot: int = 1000,
    block_size: float = 10,
    seed: int = 0,
    n_trials_override: Optional[int] = None,
) -> OverfitGateResult:
    """OOS-HONEST path (P1.5): evaluate the hypothetical non-overlapping independent-window index.
    Overlapping windows have no aggregate return series and are rejected here. PSR runs on the
    hypothetical index returns; DSR N = #configs SEARCHED (``n_trials_override``
    if given — e.g. the durable trial registry's honest N — else the per-window IS-trial count).

    P1.5b/R1.2: when ``wfo.candidate_oos_returns`` carries a captured non-overlapping candidate x period OOS matrix
    (``walk_forward_optimize(capture_candidate_oos=True)``), DSR deflates the stitched series against
    the REAL per-candidate OOS Sharpe distribution and RC/SPA/PBO are computed over the REAL candidate
    set (honest, not windows-as-models). Without it DSR is ``None`` (PSR-only, never fabricated from N)
    and RC/SPA/PBO stay ``insufficient_data``/None (fail-closed; windows-as-models is the leak this
    task removes). scope="oos" (no warning)."""
    aggregate_status = getattr(
        wfo, "aggregate_status", "hypothetical_independent_window_index"
    )
    if aggregate_status != "hypothetical_independent_window_index":
        reason = getattr(wfo, "aggregate_reason", None) or (
            "WFO aggregate return series is unavailable"
        )
        raise ValueError(reason)

    ok = [w for w in wfo.windows if w.status == "ok" and w.oos_equity]
    if len(ok) < 2:
        raise ValueError("overfitting_gate_wfo needs >= 2 OK OOS windows")

    # Aggregate-dependent statistics require the explicit hypothetical index. The compatibility
    # fallback below is safe only under that status; explicit unavailable results already returned.
    concat = (
        _curve_to_returns(
            wfo.oos_equity,
            initial_capital=getattr(wfo, "aggregate_opening_equity", None),
        )
        if wfo.oos_equity and len(wfo.oos_equity) >= 2 else []
    )
    if len(concat) < 2:
        concat = [r for w in ok for r in _curve_to_returns(w.oos_equity)]
    if len(concat) < 2:
        raise ValueError("overfitting_gate_wfo needs a concatenated OOS series with >= 2 periods")

    oos_returns = np.asarray(concat, dtype=np.float64)
    n_for_dsr = _resolve_n_for_dsr(n_trials_override, _wfo_searched_config_count(wfo))

    candidate = getattr(wfo, "candidate_oos_returns", None)
    matrix = _extract_candidate_matrix(candidate)
    if matrix is not None:
        return _gate_with_candidate_matrix(
            oos_returns, n_for_dsr, matrix,
            insufficient_reason=(
                "candidate OOS matrix gives <2 finite per-config Sharpes; no real distribution to "
                "deflate against (PSR-only, never fabricated from N)"),
            n_splits=n_splits, n_boot=n_boot, block_size=block_size, seed=seed)

    return _gate_from_concat_oos(
        oos_returns, n_for_dsr,
        insufficient_reason=(
            "RC/SPA/PBO need candidate-level OOS return matrices not stored on WFOResult (P1.5b); "
            "windows-as-models would leak OOS selection"))


def _cv_fold_returns(cv: CVOptimizeResult) -> list[list[float]]:
    """Best-effort extraction of per-fold OUT-OF-SAMPLE return SERIES from a CV result. The current
    CVOptimizeResult stores only scalar per-fold objectives (``fold_scores``), not return series, so
    this looks for an explicit per-fold returns attribute and otherwise fails closed (no fabrication)."""
    # Result-level: an explicit per-fold OOS return-series attribute, if a future CV variant adds it.
    for attr in ("selected_oos_returns", "fold_returns", "oos_fold_returns"):
        v = getattr(cv, attr, None)
        if isinstance(v, (list, tuple)) and len(v) >= 2 and all(
                isinstance(s, (list, tuple)) and len(s) >= 1 for s in v):
            return [list(s) for s in v]
    # Best-config-level: the winning config's per-fold OOS return series, if present on the scored row.
    best_cfg = cv.best_config
    for sc in getattr(cv, "scored", []) or []:
        if getattr(sc, "config", None) == best_cfg:
            for attr in ("fold_returns", "oos_fold_returns"):
                v = getattr(sc, attr, None)
                if isinstance(v, (list, tuple)) and len(v) >= 2 and all(
                        isinstance(s, (list, tuple)) and len(s) >= 1 for s in v):
                    return [list(s) for s in v]
    return []


def _cv_searched_config_count(cv: CVOptimizeResult) -> int:
    """Honest DSR multiplicity N for a CV optimize = the number of CONFIGS SEARCHED (the candidate
    set = ``len(cv.scored)``), NOT the number of folds. >=1 so N is never zero."""
    scored = getattr(cv, "scored", None) or []
    return max(1, len(scored))


def _cv_candidate_matrix(cv: CVOptimizeResult) -> Optional[np.ndarray]:
    """P1.5b: build a [T x N] candidate x period OOS matrix from each scored config's per-fold OOS
    return SERIES (``CVScoredConfig.fold_returns``), so RC/SPA/PBO run over the REAL candidate set.

    Each candidate's folds are concatenated into one column; only candidates whose concatenation has
    the SAME length are kept (rectangular matrix — never padded/fabricated). Returns None when fewer
    than 2 alignable candidates / fewer than 2 periods exist (fail-closed: caller falls back to
    insufficient_data)."""
    scored = getattr(cv, "scored", None) or []
    if getattr(cv, "status", "ok") != "ok":
        return None
    cols: list = []
    for sc in scored:
        if getattr(sc, "status", "ok") != "ok":
            return None
        fold_results = getattr(sc, "fold_results", None) or []
        if fold_results and any(cell.get("status") != "ok" for cell in fold_results):
            return None
        fr = getattr(sc, "fold_returns", None)
        if not (isinstance(fr, (list, tuple)) and len(fr) >= 1
                and all(isinstance(s, (list, tuple)) for s in fr)):
            continue
        concat = [float(r) for fold in fr for r in fold]
        if len(concat) >= 2:
            cols.append(concat)
    if len(cols) < 2:
        return None
    T = len(cols[0])
    aligned = [c for c in cols if len(c) == T]
    if len(aligned) < 2:
        return None
    kept_cols = aligned
    matrix = np.asarray(kept_cols, dtype=np.float64).T  # [T x N]
    if matrix.ndim != 2 or matrix.shape[1] < 2 or not np.isfinite(matrix).all():
        return None
    return matrix


def overfitting_gate_cv(
    cv: CVOptimizeResult,
    *,
    n_splits: int = 16,
    n_boot: int = 1000,
    block_size: float = 10,
    seed: int = 0,
    n_trials_override: Optional[int] = None,
) -> OverfitGateResult:
    """OOS-HONEST path (P1.5): evaluate the FROZEN winner's *concatenated* per-fold OOS return series
    as ONE strategy — no "pick the best OOS fold by OOS Sharpe" (selection-on-OOS leak removed).
    PSR runs on the stitched fold returns; DSR N = #configs SEARCHED (``n_trials_override`` if
    given, else ``len(cv.scored)``).

    P1.5b/R1.2: when each scored config carries its per-fold OOS return series
    (``cross_validated_optimize(capture_candidate_returns=True)``), DSR deflates the stitched series
    against the REAL per-candidate OOS Sharpe distribution and RC/SPA/PBO are computed over the REAL
    candidate set. Without that DSR is ``None`` (PSR-only, never fabricated from N) and RC/SPA/PBO
    stay ``insufficient_data``/None (fail-closed; folds-as-models is the leak this task removes).
    scope="oos".

    Fails closed (ValueError) when the CV result carries no per-fold OOS return SERIES — the gate
    never fabricates a returns series from scalar fold objectives."""
    folds = _cv_fold_returns(cv)
    if getattr(cv, "status", "ok") != "ok":
        raise ValueError("overfitting_gate_cv requires a complete CV result; one or more folds failed")
    if len(folds) < 2:
        raise ValueError(
            "overfitting_gate_cv needs a CV result carrying >= 2 per-fold OOS return series; "
            "the supplied CVOptimizeResult stores only scalar fold objectives")
    concat = [r for fold in folds for r in fold]  # stitch the winner's OOS folds into one series
    if len(concat) < 2:
        raise ValueError("overfitting_gate_cv needs a concatenated OOS series with >= 2 periods")
    oos_returns = np.asarray(concat, dtype=np.float64)
    n_for_dsr = _resolve_n_for_dsr(n_trials_override, _cv_searched_config_count(cv))

    matrix = _cv_candidate_matrix(cv)
    if matrix is not None:
        return _gate_with_candidate_matrix(
            oos_returns, n_for_dsr, matrix,
            insufficient_reason=(
                "candidate OOS matrix gives <2 finite per-config Sharpes; no real distribution to "
                "deflate against (PSR-only, never fabricated from N)"),
            n_splits=n_splits, n_boot=n_boot, block_size=block_size, seed=seed)

    return _gate_from_concat_oos(
        oos_returns, n_for_dsr,
        insufficient_reason=(
            "RC/SPA/PBO need candidate-level OOS return matrices not stored on CVOptimizeResult "
            "(P1.5b); folds-as-models would leak OOS selection"))


def serialize_overfit_gate(g: OverfitGateResult) -> dict:
    """JSON-safe payload (finite floats or None). Emits NO key containing "oos": the ``scope`` flag
    carries the IS/OOS meaning, which keeps the in-sample path from leaking "OOS" wording."""
    detail = {}
    for k, v in (g.pbo_detail or {}).items():
        if isinstance(v, float):
            detail[k] = v if math.isfinite(v) else None
        else:
            detail[k] = v
    return {
        "dsr": g.dsr,
        "dsr_detail": dict(g.dsr_detail or {}),  # {"status","reason"} when dsr is None (never fabricated)
        "psr": g.psr,
        "pbo": g.pbo,
        "pbo_detail": detail,
        "reality_check_p": g.reality_check_p,
        "spa_p": g.spa_p,
        "n_trials": int(g.n_trials),
        "verdict": g.verdict,
        "scope": g.scope,
    }
