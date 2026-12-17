"""R1.2: the OOS WFO/CV gate DSR must DEFLATE by the REAL candidate-Sharpe distribution.

Before R1.2 the WFO/CV gate fed ``deflated_sharpe_ratio`` a SINGLE-element ``trial_sharpes`` list
(the concatenated path's own Sharpe). ``expected_max_sharpe`` returns 0.0 for a single trial
(``s.size < 2``), so the DSR collapsed to the PSR and was independent of N — statistically inert.

The honest deflation needs a REAL cross-trial Sharpe distribution (Codex correction: NEVER fabricate
variance from N alone). These tests pin:

  (a) WHEN a candidate OOS matrix is present, the gate's DSR EQUALS
      ``deflated_sharpe_ratio(oos_returns, candidate_column_sharpes, n_trials=N)`` and STRICTLY
      DECREASES as N grows (a real multiple-testing penalty).
  (b) WHEN no candidate matrix / trial-Sharpe spread exists, the gate reports ``dsr is None``
      (PSR-only) with an explicit reason — NOT a fabricated number.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.research.overfitting_gate import overfitting_gate_wfo, overfitting_gate_cv
from photontest.research.walk_forward import (
    WFOWindow, WFOResult, CVScoredConfig, CVOptimizeResult,
)
from photontest.metrics.overfitting import (
    _per_period_sharpe, deflated_sharpe_ratio, probabilistic_sharpe_ratio,
)


def _compound(rets, level=100.0):
    eq = [level]
    for r in rets:
        eq.append(eq[-1] * (1.0 + r))
    return eq[1:]


def _column_sharpes(matrix):
    """Per-period Sharpe of EACH candidate column — the real cross-trial distribution."""
    M = np.asarray(matrix, dtype=np.float64)
    return [s for s in (_per_period_sharpe(M[:, j]) for j in range(M.shape[1])) if s is not None]


def _wfo_with_candidate_matrix(seed=3, n_windows=4, n_candidates=6, per_window=20):
    """A WFOResult carrying a candidate x period OOS matrix with a SPREAD of per-column Sharpes."""
    rng = np.random.default_rng(seed)
    mus = np.linspace(0.004, -0.002, n_candidates)
    cand_cols = [[] for _ in range(n_candidates)]
    windows = []
    concat_winner_rets = []
    for i in range(n_windows):
        win_block = [rng.normal(mus[j], 0.002, size=per_window).tolist() for j in range(n_candidates)]
        for j in range(n_candidates):
            cand_cols[j].extend(win_block[j])
        win_means = [float(np.mean(win_block[j])) for j in range(n_candidates)]
        winner = int(np.argmax(win_means))
        winner_rets = win_block[winner]
        concat_winner_rets.extend(winner_rets)
        winner_eq = [100.0] + _compound(winner_rets, level=100.0)
        windows.append(WFOWindow(
            index=i, is_date_range=(None, None), oos_date_range=(None, None),
            best_config={"q": winner}, is_objective=1.0, n_is_trials=n_candidates,
            oos_equity=winner_eq, oos_dates=[None] * len(winner_eq),
            oos_return=winner_eq[-1] / winner_eq[0] - 1.0, status="ok",
            is_metrics={"Sharpe": 1.0}, oos_metrics={"Sharpe": 1.0}, wfe=0.5))
    concat_winner_eq = [100.0] + _compound(concat_winner_rets, level=100.0)
    T = len(cand_cols[0])
    matrix = [[cand_cols[j][t] for j in range(n_candidates)] for t in range(T)]
    candidate_oos_returns = {"matrix": matrix, "n_candidates": n_candidates}
    wfo = WFOResult(
        windows=windows, param_history=[w.best_config for w in windows],
        oos_equity=concat_winner_eq, oos_dates=[None] * len(concat_winner_eq),
        n_windows=n_windows, anchored=True, candidate_oos_returns=candidate_oos_returns)
    return wfo, matrix


def _concat_oos_returns(wfo):
    """Recover the gate's exact OOS series (float round-trip through the stitched equity)."""
    from photontest.research.optimizer import _curve_to_returns
    return np.asarray(_curve_to_returns(wfo.oos_equity), dtype=np.float64)


# (a) candidate matrix present -> DSR == deflated_sharpe_ratio(oos, candidate_sharpes, N) and falls in N
def test_wfo_gate_dsr_uses_candidate_column_sharpes():
    wfo, matrix = _wfo_with_candidate_matrix()
    g = overfitting_gate_wfo(wfo, seed=0, n_boot=100, n_trials_override=20)

    oos = _concat_oos_returns(wfo)
    cand_sharpes = _column_sharpes(matrix)
    assert len(cand_sharpes) >= 2, "the candidate set must give a real Sharpe spread"
    expected = deflated_sharpe_ratio(oos, cand_sharpes, n_trials=20)
    assert g.dsr is not None and expected is not None
    assert g.dsr == pytest.approx(expected), (
        "gate DSR must deflate by the real candidate-column Sharpe distribution")


def test_wfo_gate_dsr_strictly_decreases_as_n_grows():
    wfo, _matrix = _wfo_with_candidate_matrix()
    g_small = overfitting_gate_wfo(wfo, seed=0, n_boot=100, n_trials_override=5)
    g_big = overfitting_gate_wfo(wfo, seed=0, n_boot=100, n_trials_override=500)
    assert g_small.dsr is not None and g_big.dsr is not None
    assert g_big.dsr < g_small.dsr, "more trials => harder benchmark => strictly lower DSR"


def test_wfo_gate_dsr_not_equal_to_undeflated_psr():
    # the inert pre-fix DSR collapsed to the PSR (expected-max=0). The honest DSR must NOT.
    wfo, _matrix = _wfo_with_candidate_matrix()
    g = overfitting_gate_wfo(wfo, seed=0, n_boot=100, n_trials_override=50)
    oos = _concat_oos_returns(wfo)
    psr = probabilistic_sharpe_ratio(oos)
    assert g.dsr is not None and psr is not None
    assert g.dsr < psr - 1e-6, "a real deflation must lower DSR below the undeflated PSR"


def _cv_with_candidate_matrix(seed=5, n_candidates=6, n_folds=4, per_fold=20):
    rng = np.random.default_rng(seed)
    mus = np.linspace(0.004, -0.002, n_candidates)
    scored, cand_cols = [], []
    for j in range(n_candidates):
        fold_returns = [rng.normal(mus[j], 0.002, size=per_fold).tolist() for _ in range(n_folds)]
        cand_cols.append([r for fold in fold_returns for r in fold])
        scored.append(CVScoredConfig(
            config={"q": j}, cv_score=float(np.mean([np.mean(f) for f in fold_returns])),
            fold_scores=[float(np.mean(f)) for f in fold_returns], n_folds_scored=n_folds,
            fold_returns=fold_returns))
    best = max(scored, key=lambda s: s.cv_score)
    cv = CVOptimizeResult(best_config=best.config, best_cv_score=best.cv_score, scored=scored,
                          n_splits=n_folds, direction="max", agg="mean")
    T = len(cand_cols[0])
    matrix = [[cand_cols[j][t] for j in range(n_candidates)] for t in range(T)]
    return cv, matrix


def test_cv_gate_dsr_uses_candidate_column_sharpes_and_deflates():
    cv, matrix = _cv_with_candidate_matrix()
    g5 = overfitting_gate_cv(cv, seed=0, n_boot=100, n_trials_override=5)
    g500 = overfitting_gate_cv(cv, seed=0, n_boot=100, n_trials_override=500)
    assert g5.dsr is not None and g500.dsr is not None
    assert g500.dsr < g5.dsr, "CV DSR must strictly deflate as N grows"

    # the CV gate's candidate matrix is built from the scored configs' fold_returns; recompute it.
    cand_sharpes = _column_sharpes(matrix)
    concat = [r for sc in [next(s for s in cv.scored if s.config == cv.best_config)]
              for fold in sc.fold_returns for r in fold]
    oos = np.asarray(concat, dtype=np.float64)
    expected = deflated_sharpe_ratio(oos, cand_sharpes, n_trials=20)
    g = overfitting_gate_cv(cv, seed=0, n_boot=100, n_trials_override=20)
    assert g.dsr == pytest.approx(expected)


# (b) NO candidate matrix -> dsr is None (PSR-only) with an explicit reason — NOT a fabricated number
def _wfo_no_matrix(seed=7):
    rng = np.random.default_rng(seed)
    windows, concat = [], []
    for i in range(4):
        rets = rng.normal(-0.001, 0.002, size=20)
        eq = [100.0] + _compound(rets.tolist(), level=100.0)
        windows.append(WFOWindow(
            index=i, is_date_range=(None, None), oos_date_range=(None, None),
            best_config={"q": i}, is_objective=1.0, n_is_trials=9,
            oos_equity=eq, oos_dates=[None] * len(eq),
            oos_return=eq[-1] / eq[0] - 1.0, status="ok",
            is_metrics={"Sharpe": 1.0}, oos_metrics={"Sharpe": 1.0}, wfe=0.5))
        concat.extend(rets.tolist())
    ceq = [100.0] + _compound(concat, level=100.0)
    return WFOResult(windows=windows, param_history=[w.best_config for w in windows],
                     oos_equity=ceq, oos_dates=[None] * len(ceq), n_windows=4, anchored=True)


def test_wfo_gate_no_matrix_dsr_is_none_with_reason():
    g = overfitting_gate_wfo(_wfo_no_matrix(), seed=0)
    assert g.dsr is None, "no real candidate-Sharpe spread => DSR must be None, never fabricated"
    assert g.psr is not None, "PSR-only is still reported"
    reason = (g.dsr_detail or {}).get("reason") or ""
    assert reason, "a None DSR must carry an explicit reason"
    assert "candidate" in reason.lower(), "reason must explain the missing candidate distribution"


def _cv_no_matrix(seed=11):
    rng = np.random.default_rng(seed)
    fold_returns = [rng.normal(-0.001, 0.002, size=20).tolist() for _ in range(4)]
    best_cfg = {"q": 0}
    scored = [CVScoredConfig(config=best_cfg, cv_score=0.1, fold_scores=[0.1] * 4, n_folds_scored=4)]
    cv = CVOptimizeResult(best_config=best_cfg, best_cv_score=0.1, scored=scored,
                          n_splits=4, direction="max", agg="mean")
    cv.fold_returns = fold_returns  # winner's per-fold OOS series, but NO candidate matrix
    return cv


def test_cv_gate_no_matrix_dsr_is_none_with_reason():
    g = overfitting_gate_cv(_cv_no_matrix(), seed=0)
    assert g.dsr is None
    assert g.psr is not None
    reason = (g.dsr_detail or {}).get("reason") or ""
    assert reason and "candidate" in reason.lower()
