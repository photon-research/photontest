"""P2.2: WFO error policy — the DEFAULT must fail-closed.

An OOS window that produces no usable equity is a real failure: under the old behavior WFO
silently recorded an ``empty_oos`` window and then averaged its OOS curve / mean-WFE over the
*remaining* windows, hiding the failure. The default ``error_policy="raise"`` now RAISES on such a
window; ``error_policy="skip"`` opts back into recording + COUNTING the skipped windows (the counts
are persisted on the result so a caller can see how many windows were dropped).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.research import optimizer as OPT
from photontest.research import walk_forward as WF
from photontest.research.walk_forward import WFOWindowError, walk_forward_optimize
from photontest.research.portfolio_adapter import serialize_wfo_result


def _df(n=300):
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2021-01-04", periods=n, freq="B"), ["AAA"]], names=["date", "symbol"])
    return pd.DataFrame({"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1e6}, index=idx)


def _patch_engine_ok(monkeypatch):
    """IS optimization succeeds (engine emits a usable curve so a winner is selected)."""
    def fake(strategies, cache, initial_capital, options=None):
        q = float(strategies[0]["q"])
        rng = np.random.default_rng(int(q * 1000))
        rets = rng.normal(0.0004 * q, 0.002, size=200)
        eq = (100_000.0 * np.cumprod(1.0 + rets)).tolist()
        return {"equity_curve": [100_000.0] + eq, "final_equity": eq[-1],
                "initial_capital": 100_000.0, "trades": []}
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)


def _force_oos_failure(monkeypatch):
    """Make every OOS forward run yield NO equity (the ``empty_oos`` path) while IS optimization
    is untouched: only the walk_forward-module binding of ``_select_portfolio_result`` is rebound,
    so the optimizer's own IS selection still works."""
    monkeypatch.setattr(WF, "_select_portfolio_result", lambda results: {})


def _build(cfg):
    return [{"q": cfg["q"]}], {}


def test_default_policy_raises_on_oos_window_failure(monkeypatch):
    _patch_engine_ok(monkeypatch)
    _force_oos_failure(monkeypatch)
    # DEFAULT (no error_policy): an OOS window failure must RAISE — never silently record empty_oos
    # and average over the gap.
    with pytest.raises(Exception):
        walk_forward_optimize(_build, _df(), {"q": [0.1, 0.5, 0.9]},
                              objective="Sharpe", n_windows=3, anchored=True)


def test_skip_policy_records_and_counts_failed_windows(monkeypatch):
    _patch_engine_ok(monkeypatch)
    _force_oos_failure(monkeypatch)
    res = walk_forward_optimize(_build, _df(), {"q": [0.1, 0.5, 0.9]},
                                objective="Sharpe", n_windows=3, anchored=True,
                                error_policy="skip")
    # opt-in skip: windows are still RECORDED with the failure status...
    empty = [w for w in res.windows if w.status == "empty_oos"]
    assert len(empty) == 3
    # ...and the failure COUNT is PERSISTED on the result.
    assert res.error_counts.get("empty_oos") == 3
    assert res.n_errors == 3


def test_skip_policy_resume_reconstructs_failed_window_counts(monkeypatch):
    _patch_engine_ok(monkeypatch)
    _force_oos_failure(monkeypatch)
    kwargs = dict(
        objective="Sharpe", n_windows=3, anchored=True, error_policy="skip"
    )
    uninterrupted = walk_forward_optimize(
        _build, _df(), {"q": [0.1, 0.5, 0.9]}, **kwargs
    )
    resumed = walk_forward_optimize(
        _build,
        _df(),
        {"q": [0.1, 0.5, 0.9]},
        resume=True,
        completed_windows=uninterrupted.windows[:2],
        **kwargs,
    )

    assert resumed.error_counts == {"empty_oos": 3}
    assert serialize_wfo_result(resumed) == serialize_wfo_result(uninterrupted)


def test_default_policy_unaffected_when_all_windows_ok(monkeypatch):
    # Sanity: with a healthy OOS, the default policy returns a clean all-OK result (no errors).
    _patch_engine_ok(monkeypatch)
    res = walk_forward_optimize(_build, _df(), {"q": [0.1, 0.5, 0.9]},
                                objective="Sharpe", n_windows=3, anchored=True)
    assert all(w.status == "ok" for w in res.windows)
    assert res.n_errors == 0
    assert res.error_counts == {}


def test_invalid_error_policy_rejected(monkeypatch):
    _patch_engine_ok(monkeypatch)
    with pytest.raises(ValueError):
        walk_forward_optimize(_build, _df(), {"q": [0.1, 0.5]},
                              objective="Sharpe", n_windows=2, error_policy="bogus")

def test_short_oos_curve_is_excluded_as_alignment_failure(monkeypatch):
    _df_input = _df()
    calls = {"n": 0}

    def fake_engine(strategies, cache, initial_capital, options=None):
        calls["n"] += 1
        # One grid window has three IS trials, followed by its OOS forward run. The OOS curve is
        # deliberately non-empty but shorter than the warmed cache, so it must not be scored as
        # the last available warmup points.
        if calls["n"] == 4:
            return {
                "equity_curve": [100_000.0, 100_001.0],
                "final_equity": 100_001.0,
                "initial_capital": 100_000.0,
                "trades": [],
            }
        n = len(cache.all_dates)
        curve = [100_000.0 + float(i) for i in range(max(2, n))]
        return {
            "equity_curve": curve,
            "final_equity": curve[-1],
            "initial_capital": 100_000.0,
            "trades": [],
        }

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake_engine)
    res = walk_forward_optimize(
        _build, _df_input, {"q": [0.1, 0.5, 0.9]},
        objective="Sharpe", n_windows=1, anchored=True, error_policy="skip",
    )
    assert res.error_counts.get("oos_alignment") == 1
    assert res.windows[0].status == "oos_alignment"
    assert res.windows[0].oos_equity == []
    assert res.oos_equity == []


def test_missing_oos_cache_dates_is_an_alignment_failure(monkeypatch):
    _patch_engine_ok(monkeypatch)
    from photontest.shared_cache import SharedDataCache

    original_from_df = SharedDataCache.from_df

    def cache_without_dates(df, *args, **kwargs):
        cache = original_from_df(df, *args, **kwargs)
        del cache.all_dates
        return cache

    monkeypatch.setattr(SharedDataCache, "from_df", staticmethod(cache_without_dates))
    with pytest.raises(WFOWindowError, match="oos_alignment"):
        walk_forward_optimize(
            _build, _df(), {"q": [0.1, 0.5, 0.9]},
            objective="Sharpe", n_windows=2, anchored=True,
            capture_candidate_oos=True,
        )
