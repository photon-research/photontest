"""P1.5b: honest WFO/CV RC/SPA/PBO over CANDIDATE-level OOS-return matrices.

Before P1.5b the WFO/CV overfit gate refused to emit RC/SPA/PBO (insufficient_data) because the
only OOS series it had were the per-window/per-fold FROZEN-winner curves — treating those columns
as competing "models" is the windows-as-models selection leak. P1.5b makes WFO/CV retain, per
window/fold, the OOS return series of EACH evaluated candidate config (a candidate x period OOS
matrix), so RC/SPA/PBO can be computed over the REAL candidate set.

These tests pin:
  (a) a gate fed a candidate matrix emits real (non-None) RC/SPA/PBO over the candidate set;
  (b) on a constructed case the candidate-set PBO DIFFERS from the windows-as-models PBO;
  (c) the WFO/CV runners actually capture the matrix end-to-end when asked;
  (d) backwards-compat: results WITHOUT a candidate matrix still return insufficient_data (no
      windows-as-models fabrication).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.research.overfitting_gate import (
    overfitting_gate_wfo, overfitting_gate_cv,
)
from photontest.research.walk_forward import (
    WFOWindow, WFOResult, CVScoredConfig, CVOptimizeResult,
    walk_forward_optimize, cross_validated_optimize,
)
from photontest.metrics.overfitting import probability_of_backtest_overfitting


def _compound(rets, level=100.0):
    eq = [level]
    for r in rets:
        eq.append(eq[-1] * (1.0 + r))
    return eq[1:]


# --------------------------------------------------------------------------------------------------
# (a)+(b): a candidate x period OOS matrix yields a REAL RC/SPA/PBO that differs from windows-as-models
# --------------------------------------------------------------------------------------------------

def _wfo_with_candidate_matrix(seed=3, n_windows=4, n_candidates=6, per_window=20):
    """Build a WFOResult carrying a candidate x period OOS-return matrix.

    Each candidate config is evaluated OUT-OF-SAMPLE on every window; its per-window OOS returns are
    stitched into one column. The per-window FROZEN winner (different config per window) gives the
    stitched winner curve used for DSR/PSR.
    """
    rng = np.random.default_rng(seed)
    # candidate j has its own latent OOS edge; candidate 0 is the strongest overall
    mus = np.linspace(0.004, -0.002, n_candidates)
    cand_cols: list[list[float]] = [[] for _ in range(n_candidates)]
    windows = []
    concat_winner_rets: list[float] = []
    for i in range(n_windows):
        # per-window OOS returns for EACH candidate
        win_block = [rng.normal(mus[j], 0.002, size=per_window).tolist() for j in range(n_candidates)]
        for j in range(n_candidates):
            cand_cols[j].extend(win_block[j])
        # frozen winner for this window = the candidate with the best in-window mean (the "selection")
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
    # matrix is [T x N]: column j = candidate j's stitched OOS returns
    T = len(cand_cols[0])
    matrix = [[cand_cols[j][t] for j in range(n_candidates)] for t in range(T)]
    candidate_oos_returns = {
        "matrix": matrix,                  # [T x N] per-period OOS returns, candidate-level
        "n_candidates": n_candidates,
    }
    wfo = WFOResult(
        windows=windows, param_history=[w.best_config for w in windows],
        oos_equity=concat_winner_eq, oos_dates=[None] * len(concat_winner_eq),
        n_windows=n_windows, anchored=True,
        candidate_oos_returns=candidate_oos_returns)
    return wfo, matrix


def test_wfo_gate_emits_real_rc_spa_pbo_from_candidate_matrix():
    wfo, matrix = _wfo_with_candidate_matrix()
    g = overfitting_gate_wfo(wfo, seed=0, n_boot=200)
    # real, finite RC/SPA/PBO now (NOT insufficient_data)
    assert g.pbo is not None, "candidate matrix must yield a real PBO"
    assert g.reality_check_p is not None, "candidate matrix must yield a real RC p-value"
    assert g.spa_p is not None, "candidate matrix must yield a real SPA p-value"
    assert g.pbo_detail.get("status") == "ok"
    # PBO computed over the real candidate set equals PBO of the captured matrix (no windows-as-models)
    pbo_candidates = probability_of_backtest_overfitting(np.asarray(matrix, dtype=np.float64))
    assert g.pbo == pytest.approx(pbo_candidates["pbo"])


def test_candidate_set_pbo_differs_from_windows_as_models():
    """The whole point: the honest candidate-set number is NOT the windows-as-models number."""
    wfo, matrix = _wfo_with_candidate_matrix()
    g = overfitting_gate_wfo(wfo, seed=0, n_boot=200)

    # windows-as-models would build a [T_oos_per_window x n_windows] matrix from the per-window
    # FROZEN-winner curves (the OLD leak). Compute that number explicitly and assert it differs.
    win_cols = []
    for w in wfo.windows:
        eq = np.asarray(w.oos_equity, dtype=np.float64)
        rets = (eq[1:] / eq[:-1] - 1.0).tolist()
        win_cols.append(rets)
    Tw = min(len(c) for c in win_cols)
    wam_matrix = np.asarray([[c[t] for c in win_cols] for t in range(Tw)], dtype=np.float64)
    pbo_wam = probability_of_backtest_overfitting(wam_matrix)
    assert g.pbo is not None and pbo_wam.get("pbo") is not None
    assert g.pbo != pytest.approx(pbo_wam["pbo"]), (
        "candidate-set PBO must differ from the windows-as-models PBO")


def _cv_with_candidate_matrix(seed=5, n_candidates=6, n_folds=4, per_fold=20):
    rng = np.random.default_rng(seed)
    mus = np.linspace(0.004, -0.002, n_candidates)
    scored = []
    cand_cols = []
    for j in range(n_candidates):
        fold_returns = [rng.normal(mus[j], 0.002, size=per_fold).tolist() for _ in range(n_folds)]
        concat = [r for fold in fold_returns for r in fold]
        cand_cols.append(concat)
        scored.append(CVScoredConfig(
            config={"q": j}, cv_score=float(np.mean([np.mean(f) for f in fold_returns])),
            fold_scores=[float(np.mean(f)) for f in fold_returns], n_folds_scored=n_folds,
            fold_returns=fold_returns))
    best = max(scored, key=lambda s: s.cv_score)
    cv = CVOptimizeResult(
        best_config=best.config, best_cv_score=best.cv_score, scored=scored,
        n_splits=n_folds, direction="max", agg="mean")
    T = len(cand_cols[0])
    matrix = [[cand_cols[j][t] for j in range(n_candidates)] for t in range(T)]
    return cv, matrix


def test_cv_gate_emits_real_rc_spa_pbo_from_candidate_matrix():
    cv, matrix = _cv_with_candidate_matrix()
    g = overfitting_gate_cv(cv, seed=0, n_boot=200)
    assert g.pbo is not None and g.reality_check_p is not None and g.spa_p is not None
    assert g.pbo_detail.get("status") == "ok"
    pbo_candidates = probability_of_backtest_overfitting(np.asarray(matrix, dtype=np.float64))
    assert g.pbo == pytest.approx(pbo_candidates["pbo"])


# --------------------------------------------------------------------------------------------------
# (d): backwards-compat — NO candidate matrix => still insufficient_data (no windows-as-models)
# --------------------------------------------------------------------------------------------------

def _wfo_no_matrix(seed=7):
    rng = np.random.default_rng(seed)
    windows = []
    concat = []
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


def test_wfo_gate_without_matrix_is_still_insufficient():
    g = overfitting_gate_wfo(_wfo_no_matrix(), seed=0)
    assert g.pbo is None and g.reality_check_p is None and g.spa_p is None
    assert g.pbo_detail.get("status") == "insufficient_data"


# --------------------------------------------------------------------------------------------------
# (c): the WFO/CV runners actually CAPTURE the candidate matrix end-to-end
# --------------------------------------------------------------------------------------------------

def _df(closes, symbol="AAA"):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for d, c in zip(dates, closes):
        idx.append((d, symbol))
        data["O"].append(c - 0.2); data["H"].append(c + 0.5)
        data["L"].append(c - 0.5); data["C"].append(float(c)); data["V"].append(1000.0)
    return pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])).sort_index()


def _build_q(cfg):
    from photontest.advanced_strategy import AdvancedStrategy
    s = AdvancedStrategy(name="m", side="long", entry_setup="C > 0", exit_rule="0",
                         max_positions=1, qty_type="percent", quantity=cfg["q"])
    return [s], {"liquidate_on_end": True}


_FINAL_EQ = lambda m, r: r.get("final_equity")


def test_walk_forward_optimize_captures_candidate_matrix():
    df = _df([100.0 + i for i in range(40)])
    res = walk_forward_optimize(_build_q, df, {"q": [0.2, 0.5, 0.9]},
                                objective=_FINAL_EQ, n_windows=3, anchored=True,
                                capture_candidate_oos=True)
    cm = res.candidate_oos_returns
    assert cm is not None and cm.get("matrix"), "WFO must capture a candidate OOS matrix"
    M = np.asarray(cm["matrix"], dtype=np.float64)
    assert M.ndim == 2 and M.shape[1] == 3, "one column per searched candidate config"
    assert M.shape[0] >= 2, "matrix needs >= 2 OOS periods"
    # the matrix is honest OOS: the gate now emits real PBO over it
    g = overfitting_gate_wfo(res, seed=0, n_boot=100)
    assert g.pbo is not None and g.pbo_detail.get("status") == "ok"


def test_walk_forward_optimize_default_does_not_capture():
    df = _df([100.0 + i for i in range(40)])
    res = walk_forward_optimize(_build_q, df, {"q": [0.2, 0.9]}, objective=_FINAL_EQ, n_windows=3)
    assert res.candidate_oos_returns is None, "capture must be opt-in (default off)"


def test_cross_validated_optimize_captures_candidate_returns():
    df = _df([100.0 + i for i in range(48)])
    res = cross_validated_optimize(_build_q, df, {"q": [0.2, 0.5, 0.9]},
                                   objective=_FINAL_EQ, n_splits=4, direction="max",
                                   capture_candidate_returns=True)
    # every scored config carries per-fold OOS return series
    assert all(getattr(s, "fold_returns", None) for s in res.scored)
    g = overfitting_gate_cv(res, seed=0, n_boot=100)
    assert g.pbo is not None and g.pbo_detail.get("status") == "ok"
