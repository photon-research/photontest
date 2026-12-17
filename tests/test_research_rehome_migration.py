"""Post-rehome migration: optimize / WFO / overfitting-gate run through photontest.research.*."""
import importlib.util as iu

import numpy as np
import pandas as pd
import pytest

from photontest.research import optimizer as OPT
from photontest.research.optimizer import optimize


def _synthetic_df(n_days=40, symbols=("AAA",)):
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    px = pd.Series(np.linspace(100.0, 120.0, len(idx)), index=idx)
    # SharedDataCache.from_df enforces the O,H,L,C,V data contract (uppercase).
    return pd.DataFrame({"O": px, "H": px * 1.01, "L": px * 0.99,
                         "C": px, "V": 1_000_000.0}, index=idx)


def test_optimize_runs_through_canonical_path(monkeypatch):
    # Monkeypatch the engine on the CANONICAL module; the rehome must have moved it intact.
    def _fake_engine(strategies, cache, capital, options=None):
        # Two configs => two distinct equity curves so a best is selectable.
        bump = float((options or {}).get("slippage_bps", 0.0))
        eq = [capital * (1.0 + 0.001 * i + 0.0001 * bump) for i in range(20)]
        return {"name": "PORTFOLIO", "equity_curve": eq}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", _fake_engine)

    from photontest.shared_cache import SharedDataCache
    cache = SharedDataCache.from_df(_synthetic_df())
    build = lambda cfg: ([object()], dict(cfg))  # trivial build: config -> engine options
    # Final-equity objective off the portfolio result dict (callable seam): each slippage bump
    # yields a distinct curve, so best-selection has something to pick. This proves the engine
    # seam, metrics seam (MetricsCalculator runs in _score_port) and best-selection all survived.
    final_equity = lambda metrics, result: (result.get("equity_curve") or [None])[-1]
    res = optimize(build, cache, {"slippage_bps": [0.0, 5.0, 10.0]},
                   objective=final_equity, method="grid", direction="max")
    assert res.n_trials == 3
    assert res.best is not None and res.best.status == "ok"
    # direction="max" -> the largest slippage bump (distinct curves) wins, confirming selection.
    assert res.best.config == {"slippage_bps": 10.0}


def test_overfitting_gate_result_pure_fn_if_present():
    # The cross-plan dual API: the PURE fn lives in core and is importable from the rehomed path.
    if iu.find_spec("photontest.research.overfitting_gate") is None:
        pytest.skip("overfitting_gate kernel not landed (research-core-p0 not run)")
    from photontest.research.overfitting_gate import overfitting_gate_result
    assert callable(overfitting_gate_result)
