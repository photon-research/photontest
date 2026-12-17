"""Each WFO window carries full is_metrics + oos_metrics dicts + WFE; the result carries mean WFE."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.research import optimizer as OPT
from photontest.research.walk_forward import walk_forward_optimize


def _df(n=300):
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2021-01-04", periods=n, freq="B"), ["AAA"]], names=["date", "symbol"])
    # Loader contract: (date,symbol) MultiIndex with O,H,L,C,V columns. The engine is
    # monkeypatched in the tests, so these OHLC values are never read by the backtest — the
    # df only drives the WFO date-slicing into SharedDataCache.from_df.
    return pd.DataFrame({"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0,
                         "V": 1e6}, index=idx)


def test_windows_have_full_is_and_oos_metric_dicts(monkeypatch):
    def fake(strategies, cache, initial_capital, options=None):
        # Engine is monkeypatched: emit a config-dependent curve long enough that the WFO
        # per-window slice (IS + OOS) has > 1 equity point. Length is fixed; the window slicer
        # in walk_forward.py drives the actual IS/OOS split, not this fake.
        q = float(strategies[0]["q"])
        rng = np.random.default_rng(int(q * 1000))
        rets = rng.normal(0.0004 * q, 0.002, size=200)
        eq = (100_000.0 * np.cumprod(1.0 + rets)).tolist()
        return {"equity_curve": [100_000.0] + eq, "final_equity": eq[-1],
                "initial_capital": 100_000.0, "trading_days_per_year": 365, "trades": []}
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)

    def annualized_sharpe(metrics, _result):
        assert metrics["_years"] == pytest.approx(metrics["Periods"] / 365)
        return metrics["Sharpe"]

    wfo = walk_forward_optimize(
        lambda cfg: ([{"q": cfg["q"]}], {}), _df(), {"q": [0.1, 0.5, 0.9]},
        objective=annualized_sharpe, n_windows=3, anchored=True)
    ok = [w for w in wfo.windows if w.status == "ok"]
    assert ok, "expected at least one OK window"
    for w in ok:
        # full metric DICTS, not a scalar — must include the grouped metrics §5.1 needs.
        assert isinstance(w.is_metrics, dict) and "Sharpe" in w.is_metrics
        assert isinstance(w.oos_metrics, dict) and "Sharpe" in w.oos_metrics
        assert w.wfe is not None                       # walk-forward efficiency = OOS/IS objective
    # mean WFE summarized on the result
    assert wfo.mean_wfe is not None
