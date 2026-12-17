"""P1.5: the WFO/CV overfit gate must NOT select the best OOS window.

The honest OOS gate evaluates the FROZEN-parameter *concatenated* out-of-sample path as ONE
strategy series (DSR/PSR on the stitched curve, DSR multiplicity N = #configs SEARCHED, not
#windows). Because honest candidate-level OOS return matrices do not yet exist (TASK P1.5b),
RC/SPA/PBO over WFO/CV selected-process results return an explicit insufficient_data / None
(NEVER a windows-as-models statistic).
"""
from __future__ import annotations

import numpy as np

from photontest.research.overfitting_gate import (
    overfitting_gate_wfo, overfitting_gate_cv, overfitting_gate_result,
)
from photontest.research.walk_forward import (
    WFOWindow, WFOResult, CVScoredConfig, CVOptimizeResult,
)
from photontest.metrics.overfitting import _per_period_sharpe, probabilistic_sharpe_ratio
from photontest.research.optimizer import _curve_to_returns


def _compound(rets, level=100.0):
    """Stitch per-period returns onto a running level (matches walk_forward concat math)."""
    eq = [level]
    for r in rets:
        eq.append(eq[-1] * (1.0 + r))
    return eq[1:]


def _wfo_one_winner_many_losers(seed=7):
    """8 windows: 7 with negative OOS drift, 1 with strong positive drift.

    best-window SELECTION (the old leak) would pick the single winner -> looks robust.
    The CONCATENATED path is net-losing -> the honest gate must report a poor edge.
    """
    rng = np.random.default_rng(seed)
    windows = []
    concat_rets = []  # the true stitched OOS return series, window by window
    for i in range(8):
        mu = 0.01 if i == 3 else -0.003     # one strong winner, the rest bleed
        rets = rng.normal(mu, 0.001, size=30)
        eq = [100.0] + _compound(rets, level=100.0)
        oos_sharpe = float(_per_period_sharpe(np.asarray(rets)))
        windows.append(WFOWindow(
            index=i, is_date_range=(None, None), oos_date_range=(None, None),
            best_config={"q": i}, is_objective=1.0, n_is_trials=12,
            oos_equity=eq, oos_dates=[None] * len(eq),
            oos_return=eq[-1] / eq[0] - 1.0, status="ok",
            is_metrics={"Sharpe": 1.5}, oos_metrics={"Sharpe": oos_sharpe}, wfe=0.5))
        concat_rets.extend(rets.tolist())
    concat_equity = [100.0] + _compound(concat_rets, level=100.0)
    wfo = WFOResult(
        windows=windows, param_history=[w.best_config for w in windows],
        oos_equity=concat_equity, oos_dates=[None] * len(concat_equity),
        n_windows=8, anchored=True)
    # The gate evaluates the concatenated EQUITY path; ground-truth returns are recovered from it
    # (a float round-trip through equity, exactly like the gate), not the raw per-window returns.
    concat_path_rets = _curve_to_returns(concat_equity)
    return wfo, concat_path_rets, windows


def test_wfo_gate_uses_concatenated_path_not_best_window():
    # (a) the gate's DSR/PSR must reflect the CONCATENATED OOS path (net-losing here), NOT the
    # single best window. Best-window selection would look great; the honest path must not.
    wfo, concat_rets, windows = _wfo_one_winner_many_losers()
    g = overfitting_gate_wfo(wfo, seed=0)

    # PSR computed on the true concatenated series is the ground truth the gate must match.
    psr_concat = probabilistic_sharpe_ratio(np.asarray(concat_rets, dtype=np.float64))
    assert g.psr is not None and psr_concat is not None
    assert abs(g.psr - psr_concat) < 1e-9, "gate PSR must equal the concatenated-path PSR"

    # The single best window's standalone PSR is much higher; the gate must NOT report that.
    best_w = max(windows, key=lambda w: w.oos_metrics["Sharpe"])
    best_rets = np.diff(np.asarray(best_w.oos_equity)) / np.asarray(best_w.oos_equity[:-1])
    psr_best = probabilistic_sharpe_ratio(best_rets)
    assert psr_best is not None and psr_best > g.psr + 0.2, (
        "regression: gate is still selecting the best OOS window")


def test_wfo_gate_dsr_n_is_searched_config_count_not_window_count():
    # (b) DSR multiplicity N = #configs SEARCHED (candidate set), NOT #windows.
    wfo, _concat, _windows = _wfo_one_winner_many_losers()
    g = overfitting_gate_wfo(wfo, seed=0)
    assert g.n_trials != wfo.n_windows, "N must not be the window count"
    assert g.n_trials == 12, "N must be the searched-config count (per-window IS trials)"

    # an explicit honest-N override (e.g. from the durable trial registry) wins.
    g2 = overfitting_gate_wfo(wfo, seed=0, n_trials_override=137)
    assert g2.n_trials == 137


def test_wfo_gate_rc_spa_pbo_insufficient_without_candidate_matrices():
    # (c) RC/SPA/PBO are None (insufficient_data) for the WFO selected-process result: there is no
    # honest candidate OOS-return matrix yet (P1.5b), and windows-as-models is the leak we removed.
    wfo, _concat, _windows = _wfo_one_winner_many_losers()
    g = overfitting_gate_wfo(wfo, seed=0)
    assert g.pbo is None
    assert g.reality_check_p is None
    assert g.spa_p is None
    assert g.pbo_detail.get("status") == "insufficient_data"
    assert "candidate" in (g.pbo_detail.get("reason") or "").lower()


def _cv_result_one_winner_many_losers(seed=11):
    rng = np.random.default_rng(seed)
    fold_returns = []
    for i in range(6):
        mu = 0.01 if i == 2 else -0.003
        fold_returns.append(rng.normal(mu, 0.001, size=30).tolist())
    best_cfg = {"q": 0}
    scored = [CVScoredConfig(config=best_cfg, cv_score=0.1, fold_scores=[0.1] * 6, n_folds_scored=6)]
    cv = CVOptimizeResult(
        best_config=best_cfg, best_cv_score=0.1, scored=scored,
        n_splits=6, direction="max", agg="mean")
    # attach the winning config's per-fold OOS return series (the existing CV-gate contract).
    cv.fold_returns = fold_returns
    return cv, fold_returns


def test_cv_gate_uses_concatenated_path_and_insufficient_rc():
    cv, fold_returns = _cv_result_one_winner_many_losers()
    g = overfitting_gate_cv(cv, seed=0)
    concat = [r for fold in fold_returns for r in fold]
    psr_concat = probabilistic_sharpe_ratio(np.asarray(concat, dtype=np.float64))
    assert g.psr is not None and abs(g.psr - psr_concat) < 1e-9
    # RC/SPA/PBO insufficient (no candidate matrices yet).
    assert g.pbo is None and g.reality_check_p is None and g.spa_p is None
    assert g.pbo_detail.get("status") == "insufficient_data"


def test_dual_front_door_dispatches_oos_with_concat_and_insufficient_rc():
    wfo, concat_rets, _windows = _wfo_one_winner_many_losers()
    g = overfitting_gate_result(wfo, seed=0)
    assert g.scope == "oos"
    assert g.pbo is None and g.reality_check_p is None and g.spa_p is None
    psr_concat = probabilistic_sharpe_ratio(np.asarray(concat_rets, dtype=np.float64))
    assert g.psr is not None and abs(g.psr - psr_concat) < 1e-9
