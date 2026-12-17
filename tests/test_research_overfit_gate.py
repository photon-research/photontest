"""§4.e overfitting GATE auto-wired from captured optimizer trials. CI gate (a)."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.research import optimizer as OPT
from photontest.research.optimizer import optimize
from photontest.research.overfitting_gate import (
    overfitting_gate_result, overfitting_gate_wfo, OverfitGateResult,
)


def _make_optimize_result(monkeypatch, curves_by_q):
    """Run optimize(capture_returns=True) with a fake engine returning a fixed curve per config."""
    def fake(strategies, cache, initial_capital, options=None):
        q = float(strategies[0]["q"])
        curve = curves_by_q[q]
        return {"equity_curve": list(curve), "final_equity": curve[-1],
                "initial_capital": curve[0], "trades": []}
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    space = {"q": sorted(curves_by_q)}
    return optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(), space,
                    objective=lambda m, r: r["final_equity"], capture_returns=True)


def _noise_curves(n_configs=24, n_periods=160, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for j in range(n_configs):
        rets = rng.normal(0.0, 0.01, size=n_periods)       # pure noise, no persistent edge
        eq = 100.0 * np.cumprod(1.0 + rets)
        out[float(j)] = np.concatenate([[100.0], eq]).tolist()
    return out


def _persistent_curves(n_configs=24, n_periods=160, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for j in range(n_configs):
        mu = 0.0005 * (j + 1)                               # monotone, persistent ranking
        rets = rng.normal(mu, 0.002, size=n_periods)
        eq = 100.0 * np.cumprod(1.0 + rets)
        out[float(j)] = np.concatenate([[100.0], eq]).tolist()
    return out


def test_overfit_gate_returns_capture_pbo(monkeypatch):
    # CI GATE (a): capture_returns=True -> gate with NO caller-side matrix building;
    # PBO ~0.5 on noise, ~0 on a persistent fixture. (PBO's CSCV split is the OOS-honest
    # surface for the SELECTION process; DSR/PSR here are in-sample — see scope flag below.)
    noise = _make_optimize_result(monkeypatch, _noise_curves())
    g_noise = overfitting_gate_result(noise, n_splits=10, seed=0)
    assert isinstance(g_noise, OverfitGateResult)
    assert g_noise.pbo is not None and 0.35 <= g_noise.pbo <= 0.65

    persistent = _make_optimize_result(monkeypatch, _persistent_curves())
    g_persist = overfitting_gate_result(persistent, n_splits=10, seed=0)
    assert g_persist.pbo is not None and g_persist.pbo <= 0.15
    assert g_persist.dsr is not None


def test_single_run_gate_is_labeled_in_sample_only_and_warns(monkeypatch):
    # SAFETY: a gate over a single full-history optimize() is in-sample-only; it must WARN and
    # carry scope="in_sample_only" with NO oos field / no "OOS" claim.
    res = _make_optimize_result(monkeypatch, _persistent_curves())
    with pytest.warns(UserWarning, match="in-sample"):
        g = overfitting_gate_result(res, n_splits=10, seed=0)
    assert g.scope == "in_sample_only"
    assert not hasattr(g, "oos_sharpe")                 # no OOS-labeled performance field
    from photontest.research.overfitting_gate import serialize_overfit_gate
    payload = serialize_overfit_gate(g)
    assert payload["scope"] == "in_sample_only"
    assert not any("oos" in k.lower() for k in payload)  # no "OOS" wording leaks to the agent


def test_wfo_gate_is_oos_scoped(monkeypatch):
    # The OOS-honest path (P1.5): the gate evaluates the FROZEN-parameter concatenated OOS path as
    # ONE strategy series and labels scope="oos". DSR/PSR come from the concatenated curve; RC/SPA/
    # PBO are insufficient_data until candidate OOS-return matrices exist (P1.5b) — never a
    # windows-as-models statistic.
    from photontest.research.walk_forward import WFOWindow, WFOResult
    rng = np.random.default_rng(5)
    windows = []
    concat = [100.0]
    for i in range(8):
        rets = rng.normal(0.0008, 0.002, size=40)
        eq = (100.0 * np.cumprod(1.0 + rets)).tolist()
        for r in rets:                                  # stitch (compound) the OOS curve
            concat.append(concat[-1] * (1.0 + r))
        windows.append(WFOWindow(
            index=i, is_date_range=(None, None), oos_date_range=(None, None),
            best_config={"q": i}, is_objective=1.0, n_is_trials=5,
            oos_equity=[100.0] + eq, oos_dates=[None] * (len(eq) + 1),
            oos_return=eq[-1] / 100.0 - 1.0, status="ok",
            is_metrics={"Sharpe": 1.2}, oos_metrics={"Sharpe": 0.7}, wfe=0.58))
    wfo = WFOResult(windows=windows, param_history=[w.best_config for w in windows],
                    oos_equity=concat, oos_dates=[None] * len(concat), n_windows=8, anchored=True)
    g = overfitting_gate_wfo(wfo, seed=0)
    assert g.scope == "oos"
    assert g.psr is not None                            # DSR/PSR on the concatenated path
    assert g.pbo is None                                # no windows-as-models PBO
    assert g.n_trials == 5                              # N = searched-config count, not #windows
    # DUAL API: the pure front door dispatches a WFOResult to the OOS path (no warning).
    g2 = overfitting_gate_result(wfo, seed=0)
    assert g2.scope == "oos"


def test_wfo_gate_rejects_unavailable_overlapping_aggregate():
    from photontest.research.walk_forward import WFOWindow, WFOResult

    windows = [
        WFOWindow(
            index=index,
            is_date_range=(None, None),
            oos_date_range=(None, None),
            best_config={"q": index},
            is_objective=1.0,
            n_is_trials=2,
            oos_equity=[100.0, 101.0, 102.0],
            oos_dates=[index, index + 1, index + 2],
            oos_return=0.02,
            status="ok",
        )
        for index in range(1, 4)
    ]
    wfo = WFOResult(
        windows=windows,
        param_history=[window.best_config for window in windows],
        oos_equity=[],
        oos_dates=[],
        n_windows=3,
        anchored=False,
        aggregate_status="unavailable_overlapping_windows",
        aggregate_reason="OOS windows overlap",
    )

    with pytest.raises(ValueError, match="overlap"):
        overfitting_gate_wfo(wfo)


def test_gate_errors_clearly_without_capture_returns(monkeypatch):
    def fake(s, c, ic, options=None):
        return {"equity_curve": [100.0, 101.0, 102.0], "final_equity": 102.0,
                "initial_capital": 100.0, "trades": []}
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    res = optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(), {"q": [0.1, 0.2]},
                   objective=lambda m, r: r["final_equity"])  # capture_returns OFF
    with pytest.raises(ValueError, match="capture_returns"):
        overfitting_gate_result(res)


def test_verdict_thresholds():
    from photontest.research.overfitting_gate import _verdict
    assert _verdict(dsr=0.95, pbo=0.05) == "robust"
    assert _verdict(dsr=0.5, pbo=0.3) == "suspect"
    assert _verdict(dsr=0.1, pbo=0.6) == "overfit"
