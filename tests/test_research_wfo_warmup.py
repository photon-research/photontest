"""P2.4: a walk-forward test window opens with the positions of the default run-in, and scores none of its bars.

``warmup_bars`` is how long the winner trades before the window (default > 0, clamped to the bars there are).
What indicators read does not depend on it: ``tests/test_walk_forward_windows.py``.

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
    """The default must carry a run-in, so a window opens with the positions the strategy would hold."""
    default = inspect.signature(walk_forward_optimize).parameters["warmup_bars"].default
    assert isinstance(default, int) and default > 0, (
        f"default warmup_bars should be > 0, got {default!r}"
    )


def _first_traded_bars(df, monkeypatch, **kwargs) -> list[int]:
    """The bar each engine run starts trading on: training, then test, for each window."""
    dates = [str(date) for date in df.index.get_level_values(0)]
    starts: list[int] = []

    def _spy_run(strategies, cache, initial_capital, options=None):
        start = (options or {}).get("analysis_start")
        starts.append(dates.index(start) if start else 0)
        return _REAL_RUN_BACKTEST(strategies, cache, initial_capital, options=options)

    with monkeypatch.context() as patch:
        patch.setattr(_opt_mod._eng, "run_backtest_advanced_fast", staticmethod(_spy_run))
        walk_forward_optimize(_build_q, df, {"q": [0.5]}, objective=_FINAL_EQ, **kwargs)
    return starts


def test_wfo_run_in_moves_only_the_first_traded_bar_of_the_test_windows(monkeypatch):
    df = _df([100.0 + i for i in range(60)])  # four segments of 15 bars
    assert _first_traded_bars(df, monkeypatch, n_windows=3, warmup_bars=0) == [0, 15, 0, 30, 0, 45]
    assert _first_traded_bars(df, monkeypatch, n_windows=3, warmup_bars=5) == [0, 10, 0, 25, 0, 40]
    assert _first_traded_bars(df, monkeypatch, n_windows=3, warmup_bars=5, anchored=False) == [0, 10, 15, 25, 30, 40]
    assert _first_traded_bars(df, monkeypatch, n_windows=3) == [0] * 6  # the default 60 reaches the first bar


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
