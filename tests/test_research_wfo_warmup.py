"""P2.4: WFO warmup default avoids cold-indicator OOS bias.

A walk-forward OOS window must start with WARM indicator state — otherwise the first OOS bars
run on cold (NaN / no-history) indicators and the stitched OOS curve is biased low. The fix makes
the default carry pre-window warmup bars into each OOS forward run (default ``warmup_bars`` > 0,
clamped to whatever prior history exists), while scoring still only the within-window OOS bars.

The PhotonDesk request-model default (``WalkForwardOptimizeRequest.warmup_bars``) is asserted in the
backend test context (``photondesk/backend/tests/test_wfo_warmup_default.py``), since that package
lives in its own venv and is not importable here.
"""
from __future__ import annotations

import inspect

import pandas as pd

import photontest.research.walk_forward as wf
from photontest.research.walk_forward import walk_forward_optimize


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

# Pristine engine entrypoint, captured before any test patches it, so the spy never chains onto a
# previously-installed spy when a test runs WFO more than once. Since the F8 lazy-import fix the
# research lane calls the engine through the optimizer's _EngineBinding seam (research/optimizer.py
# _eng), NOT through photontest.engine_advanced_fast - patch that seam.
from photontest.research import optimizer as _opt_mod  # noqa: E402
_REAL_RUN_BACKTEST = _opt_mod._eng.run_backtest_advanced_fast


def test_wfo_default_warmup_bars_is_positive():
    """The default must carry warmup (warmup_bars default > 0) so OOS starts warm, not cold."""
    default = inspect.signature(walk_forward_optimize).parameters["warmup_bars"].default
    assert isinstance(default, int) and default > 0, (
        f"default warmup_bars should be > 0 to avoid cold-indicator OOS bias, got {default!r}"
    )


def _all_cache_date_counts(df, monkeypatch, **kwargs) -> list[int]:
    """Run WFO while spying on EVERY cache the engine receives, returning each cache's unique-date
    count. Spans cover BOTH the IS-optimizer backtests and the OOS forward runs; since the IS caches
    are identical regardless of ``warmup_bars`` (warmup only ever prepends bars to the OOS forward
    cache), the cold-vs-warm DIFFERENCE in total span isolates the OOS warmup that was carried.

    Patches from the pristine engine function (saved once at import) and undoes the patch on exit so
    repeated calls in one test don't chain spies."""
    from photontest.research import optimizer as _opt

    spans: list[int] = []

    def _spy_run(strategies, cache, initial_capital, options=None):
        all_dates = getattr(cache, "all_dates", None)
        if all_dates is not None:
            spans.append(len(all_dates))
        return _REAL_RUN_BACKTEST(strategies, cache, initial_capital, options=options)

    monkeypatch.setattr(_opt._eng, "run_backtest_advanced_fast", staticmethod(_spy_run))
    try:
        walk_forward_optimize(_build_q, df, {"q": [0.5]}, objective=_FINAL_EQ, **kwargs)
    finally:
        monkeypatch.undo()
    return spans


def test_wfo_default_run_carries_prewindow_bars_into_oos(monkeypatch):
    """The DEFAULT call must run at least one OOS window on a cache spanning MORE dates than the
    same window with warmup_bars=0 (cold) — proving pre-window warmup bars are carried into OOS."""
    df = _df([100.0 + i for i in range(60)])  # enough history for a real warmup to bite

    cold = _all_cache_date_counts(df, monkeypatch, n_windows=3, anchored=True, warmup_bars=0)
    warm = _all_cache_date_counts(df, monkeypatch, n_windows=3, anchored=True)  # default warmup

    # Same single-config search => same number of OOS forward runs in both.
    assert len(cold) == len(warm) and cold, "expected matching OOS forward runs in both runs"
    # The warm (default) run must touch strictly more bars in aggregate, and every OOS cache must be
    # at least as large as the cold one (warmup only ADDS leading bars, never drops OOS bars).
    assert sum(warm) > sum(cold), (
        f"default warmup did not enlarge any OOS cache: cold={sorted(cold)}, warm={sorted(warm)}"
    )
    for c, w in zip(sorted(cold), sorted(warm)):
        assert w >= c


def test_wfo_default_warmup_does_not_score_warmup_bars(monkeypatch):
    """Warm-up must NOT inflate the scored OOS window: each OK window's scored equity covers only
    the within-window OOS bars (length <= n_oos), regardless of how many warmup bars were carried."""
    df = _df([100.0 + i for i in range(60)])
    res = walk_forward_optimize(_build_q, df, {"q": [0.5]},
                                objective=_FINAL_EQ, n_windows=3, anchored=True)  # default warmup
    ok = [w for w in res.windows if w.status == "ok"]
    assert ok, "expected at least one OK window"
    for w in ok:
        assert len(w.oos_equity) <= len(w.oos_dates)
