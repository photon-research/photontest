"""P8-I, reversed by B4: a Daily value read on intraday rows after a day the symbol misses reads its last own day.

Until B4 [PY] broadcast a coarser clock's value only where the symbol had the published period's bar, so on the day
after a missing day Extern(~Daily, C[1]) or Extern(~Daily, MA(C, 2)) was NaN, and P8-I made the core agree. Native
RealTest (job 2792f09917a84407b87ad46671afeaf5, 7,587 rows) reads the symbol's last own day there, so both cores now do
(strategy_clock.own_period_values, rust_core own.rs read_map). The cases below stay strict Python-Rust comparisons; the
new read itself and the rule that a Daily strategy takes no decision on a day without a bar are pinned here too.
"""
from __future__ import annotations

import pytest

import numpy as np
import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_rust_core_coarse_intraday_8g import GAPS, _frame, _options, _strategy, _strict

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

# CCC misses the whole of day 2 (GAPS); the other symbols keep the day on the grid
# GAPS without a day's first or last bar, for a Daily strategy: Rust's rules for a day without its last bar or its
# first bars are Rust-only (KNOWN_BUGS Daily-Intraday-1, test_daily_last_hour_fill.py), so the strict compare keeps
# the shapes both cores agree on: the whole missing day 2 of CCC and the mid-day holes
DAY_GAPS = tuple(gap for gap in GAPS if gap[2] not in (0, -1))
EXPRESSIONS = ["C > Extern(~{d}, MA(C, 2))", "C > Extern(~{d}, C[1])", "C > Extern(~{d}, C)",
               "Extern(~{d}, H[2]) > Extern(~{d}, L)", "C > Extern(~{d}, Highest(H, 3))"]


@pytest.mark.parametrize("expression", EXPRESSIONS)
@pytest.mark.parametrize("bar", ["30m", "1h"])
@pytest.mark.parametrize("name,declared", [("Daily", False), ("d1", True), ("Daily", True), ("d1", False)])
def test_daily_extern_lookback_over_a_missing_day(expression, bar, name, declared):
    frame = _frame(bar, GAPS)

    def build():
        return [AdvancedStrategy(**_strategy("t", None, "market", "next_open", "unset",
                                             setup=expression.format(d=name)))]

    rows = _strict(build, frame, _options(bar, declared))
    assert len(rows[0]["trades"]) > 0


@pytest.mark.parametrize("bar", ["30m", "1h"])
def test_daily_strategy_beside_a_test_clock_extern_reader(bar):
    # a Daily strategy (its own lookbacks gate on the period bar) and a test-clock one reading its clock's values
    frame = _frame(bar, DAY_GAPS)

    def build():
        return [AdvancedStrategy(**_strategy("d", "1d", "market", "next_open", True, setup="C > C[1]")),
                AdvancedStrategy(**_strategy("t", None, "close", "this_close", "unset",
                                             setup="C > Extern(~Daily, MA(C, 2))", exit_rule="BarsHeld >= 2"))]

    _strict(build, frame, _options(bar))


@pytest.mark.parametrize("bar,declared", [("30m", True), ("30m", False), ("15m", True)])
def test_close_fill_bars_held_in_a_run_managed_by_a_daily_extern(bar, declared):
    # A Daily Extern puts the run on [PY]'s scheduled clock path (no Daily strategy in it): a test-clock ThisClose fill
    # starts BarsHeld at 0 ([PY] _entry_bars_held), so a NextOpen BarsHeld >= 1 exit waits one more bar. The core
    # started it at 1 unless a Daily or native-clock strategy was in the run (sweep 8i XG, silent on main).
    frame = _frame(bar, GAPS)

    def build():
        return [AdvancedStrategy(**_strategy("t", None, "close", "next_open", "unset",
                                             setup="ROC(C, 2) > 0 and IsNaN(Extern(~d1, ROC(C, 2))) == 0",
                                             exit_rule="BarsHeld >= 1"))]

    rows = _strict(build, frame, _options(bar, declared))
    assert len(rows[0]["trades"]) > 0


@pytest.mark.parametrize("bar,amb", [("30m", "unset"), ("30m", True), ("15m", False)])
def test_attached_exits_in_a_run_managed_by_a_daily_extern(bar, amb):
    # the same run's attached exit levels read BarsHeld as a scheduled strategy's (rows since the fill): the core
    # counted the legacy bars-held there unless a Daily or native-clock strategy was in the run (sweep 8i XGatt)
    frame = _frame(bar, GAPS)

    def build():
        return [AdvancedStrategy(**_strategy("t", None, "market", "next_open", amb,
                                             setup="ROC(C, 2) > 0 and IsNaN(Extern(~d1, C[1])) == 0",
                                             exit_rule="BarsHeld >= 3",
                                             exit_stop="IIF(BarsHeld >= 1, L * 0.998, FillPrice * 0.99)")),
                AdvancedStrategy(**_strategy("u", None, "close", "next_open", "unset", setup="C > C[1]",
                                             exit_limit="FillPrice * 1.004"))]

    rows = _strict(build, frame, _options(bar))
    assert any(t.get("exit_kind") in ("stop", "limit") for row in rows[:-1] for t in row["trades"])


def _prepared(frame, options, text):
    class Stop(Exception):
        pass
    got = {}

    def sink(values):
        got.update(mats=values["mats"], dates=pd.DatetimeIndex(values["portfolio"].bar_dates),
                   symbols=list(values["portfolio"].symbols))
        raise Stop

    strategy = AdvancedStrategy(name="p", side="long", entry_setup="IsNaN(probe)", exit_rule="0")
    with pytest.raises(Stop):
        run_backtest([strategy], frame.copy(), 100_000., {**options, "library": {"probe": text},
                                                         "_setup_locals_sink": sink})
    return np.asarray(got["mats"]["probe"], dtype=np.float64), got["dates"], got["symbols"]


@pytest.mark.parametrize("bar", ["30m", "1h"])
def test_a_daily_read_after_a_missing_day_is_the_last_own_day(bar):
    frame = _frame(bar, GAPS)
    values, dates, symbols = _prepared(frame, _options(bar), "Extern(~Daily, C[1])")
    closes = frame["C"].xs("CCC", level="symbol")
    last_of_day = closes.groupby(closes.index.normalize()).last()
    days = last_of_day.index
    assert pd.bdate_range(days[0], periods=3)[2] not in days  # CCC misses the whole of day 2
    # on day 3 the published day is the missing day 2: C reads day 1, so C[1] reads day 0
    day_after = pd.bdate_range(days[0], periods=4)[3]
    rows = np.flatnonzero((dates.normalize() == day_after) & (dates < dates[dates.normalize() == day_after][-1]))
    rows = [r for r in rows if np.isfinite(frame["C"].unstack().reindex(dates)["CCC"].to_numpy()[r])]
    assert rows
    np.testing.assert_allclose(values[rows, symbols.index("CCC")],
                               np.full(len(rows), last_of_day.iloc[0]), rtol=1e-6)


@pytest.mark.parametrize("bar", ["30m", "1h"])
def test_a_daily_strategy_takes_no_decision_on_a_day_without_its_bar(bar):
    frame = _frame(bar, DAY_GAPS)

    def build():
        # Disable order carry so a fill after the gap can only come from a decision on the missing day.
        return [AdvancedStrategy(**{**_strategy("d", "1d", "market", "next_open", False, setup="C > 0",
                                                exit_rule="BarsHeld >= 1"), "max_positions": 3})]

    rows = _strict(build, frame, _options(bar))
    days = pd.bdate_range("2025-01-06", periods=9)
    entered = {(t["symbol"], pd.Timestamp(t["entry_timestamp"]).tz_localize(None).normalize())
               for t in rows[0]["trades"]}
    # CCC has no bar on day 2, so nothing is decided that day or filled from that day's decision.
    assert ("CCC", days[3]) not in entered
    assert any(symbol != "CCC" and day == days[3] for symbol, day in entered)
