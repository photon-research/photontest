"""Tracker isolation (E.4) for the strict-warmup start bar.

With rt_use_available_bars=False the run starts after the longest indicator lookback.
A tracker's own lookback must not delay the real strategies: the run start comes from
the real strategies only, and a tracker whose indicators need longer gets no entries
before the start the whole run had before (its own results stay as they were).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine import run as run_module

_DATES = pd.bdate_range("2024-01-02", periods=40)


def _frame() -> pd.DataFrame:
    symbols = ("A", "B")
    idx = pd.MultiIndex.from_product([_DATES, list(symbols)], names=["date", "symbol"])
    rng = np.random.default_rng(7)
    px = (100 + np.cumsum(rng.normal(0, 1.0, (len(_DATES), len(symbols))), axis=0)).ravel()
    frame = pd.DataFrame({key: px.copy() for key in "OHLC"}, index=idx)
    frame["H"] = frame["C"] + 0.5
    frame["L"] = frame["C"] - 0.5
    frame["V"] = 1e9
    frame.attrs.update(timeframe="1d")
    return frame


def _strategy(name: str, setup: str, *, tracker: bool = False) -> AdvancedStrategy:
    return AdvancedStrategy(
        name=name, side="long", entry_setup=setup, setup_score="1",
        entry_time="next_open", exit_rule="BarsHeld >= 2", qty_type="shares",
        quantity=10.0, max_positions=2, is_tracker=tracker,
    )


def _run(strategies, options):
    captured = {}
    real_simulation = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = real_simulation(portfolio, **kwargs)
        captured["start"] = int(portfolio.start_idx)
        captured["state"] = state
        return state

    run_module.run_simulation = capture
    try:
        opts = {"fee_bps": 0.0, "slippage_bps": 0.0, "liquidate_on_end": True,
                "rt_use_available_bars": False, **options}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(strategies, _frame(), 100_000.0, opts)
    finally:
        run_module.run_simulation = real_simulation
    rows = {row["strategy_name"]: row for row in (result if isinstance(result, list) else [result])}
    if opts.get("analysis_start"):  # trade bars count from the output start
        for row in rows.values():
            for trade in row.get("trades") or ():
                for key in ("entry_date", "exit_date"):
                    if isinstance(trade.get(key), int):
                        trade[key] += captured["start"]
    return rows, captured["state"]


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _assert_same_trades(got, expected) -> None:
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        different = [key for key in e if not _same(g.get(key), e[key])]
        assert not different, {key: (g.get(key), e[key]) for key in different}


_MODES = {
    "sequential": {"selector_mode": "sequential"},
    "realtest": {"selector_mode": "realtest", "working_orders_mode": "creation_time"},
}


def _check(real, tracker, *, tracker_first: bool, mode: str, bar_core: str,
           old_start: int, **extra):
    """Real rows equal the real-only run; the tracker's trades equal the run that starts
    everyone at ``old_start`` (the all-strategy start this run used before)."""
    options = {**_MODES[mode], "bar_core": bar_core, **extra}
    strategies = [tracker, real] if tracker_first else [real, tracker]
    alone, alone_state = _run([real], options)
    together, state = _run(strategies, options)
    before, _ = _run(strategies, {**options, "start_idx": old_start})
    if bar_core == "auto":
        assert alone_state.core_path == "core"
        assert state.core_path == "core"
    assert alone[real.name]["trades"], "the case must trade"
    _assert_same_trades(together[real.name]["trades"], alone[real.name]["trades"])
    np.testing.assert_array_equal(
        np.asarray(together["PORTFOLIO"]["equity_curve"], float),
        np.asarray(alone[real.name]["portfolio_equity_curve"], float),
    )
    _assert_same_trades(together[tracker.name]["trades"], before[tracker.name]["trades"])
    if bar_core == "auto":
        loop, loop_state = _run(strategies, {**options, "bar_core": "off"})
        for name in (real.name, tracker.name):
            _assert_same_trades(together[name]["trades"], loop[name]["trades"])
        np.testing.assert_array_equal(state.equity_curves, loop_state.equity_curves)
    return alone, together


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("tracker_first", [True, False])
def test_longer_tracker_lookback_does_not_delay_reals(bar_core, mode, tracker_first):
    real = _strategy("Real", "C > MA(C, 3)")
    tracker = _strategy("Shadow", "C > MA(C, 25)", tracker=True)
    _, together = _check(real, tracker, tracker_first=tracker_first, mode=mode,
                         bar_core=bar_core, old_start=25)
    assert together["Shadow"]["trades"], "the tracker must trade"
    assert min(t["entry_date"] for t in together["Shadow"]["trades"]) >= 25


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("setup", [
    "C > MA(C, 25) and Extern(@combined, PositionSum(1)) >= 0",  # with a static gate
    "Extern(@combined, PositionSum(1)) >= 0 or C > MA(C, 25)",  # without one
])
def test_runtime_entry_tracker_gated_until_old_start(bar_core, mode, setup):
    """A tracker whose entry setup is evaluated per bar (PositionSum) is gated too."""
    real = _strategy("Real", "C > MA(C, 3)")
    tracker = _strategy("Shadow", setup, tracker=True)
    _, together = _check(real, tracker, tracker_first=True, mode=mode,
                         bar_core=bar_core, old_start=25)
    assert together["Shadow"]["trades"], "the tracker must trade"
    assert min(t["entry_date"] for t in together["Shadow"]["trades"]) >= 25


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", sorted(_MODES))
def test_idle_tracker_does_not_delay_reals(bar_core, mode):
    real = _strategy("Real", "C > MA(C, 3)")
    tracker = _strategy("Shadow", "C > MA(C, 25) and C < 0", tracker=True)
    _check(real, tracker, tracker_first=True, mode=mode, bar_core=bar_core, old_start=25)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", sorted(_MODES))
def test_analysis_start_below_tracker_lookback(bar_core, mode):
    real = _strategy("Real", "C > MA(C, 3)")
    tracker = _strategy("Shadow", "C > MA(C, 25)", tracker=True)
    _check(real, tracker, tracker_first=True, mode=mode, bar_core=bar_core, old_start=25,
           analysis_start=str(_DATES[5].date()))


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", sorted(_MODES))
def test_shorter_tracker_lookback_keeps_real_start(bar_core, mode):
    real = _strategy("Real", "C > MA(C, 10)")
    tracker = _strategy("Shadow", "C > MA(C, 3)", tracker=True)
    _, together = _check(real, tracker, tracker_first=False, mode=mode,
                         bar_core=bar_core, old_start=10)
    assert together["Shadow"]["trades"], "the tracker must trade"


def test_cross_sectional_tracker_lookback_does_not_delay_reals():
    """A hoisted cross-sectional (#Rank) tracker lookback lives in the synthetic library."""
    real = _strategy("Real", "C > MA(C, 3)")
    tracker = _strategy("Shadow", "#Rank(MA(C, 25)) <= 2", tracker=True)
    alone, _ = _run([real], {"bar_core": "off"})
    together, _ = _run([tracker, real], {"bar_core": "off"})
    _assert_same_trades(together["Real"]["trades"], alone["Real"]["trades"])


def test_available_bars_unchanged():
    real = _strategy("Real", "C > MA(C, 3)")
    tracker = _strategy("Shadow", "C > MA(C, 25)", tracker=True)
    alone, _ = _run([real], {"bar_core": "off", "rt_use_available_bars": True})
    together, _ = _run([tracker, real], {"bar_core": "off", "rt_use_available_bars": True})
    _assert_same_trades(together["Real"]["trades"], alone["Real"]["trades"])
