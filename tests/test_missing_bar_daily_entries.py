"""Daily NextOpen / NextClose entries on hourly bars when a symbol lacks some of the fill
day's bars (plan step 7, f7a feature 3), loop (bar_core='off') and core (bar_core='auto').

RealTest 2.0.99.22 (job c9cc5c25, and S5-2 jobs 0ca286b3, 2f6eb95b): a NextOpen fills at
the symbol's first bar from the next day's first bar on (a later bar that day, or the next
day it trades); a NextClose fills at the symbol's last bar of the day holding its next bar,
and places no order ("no data") when the symbol lacks that day's first bar. Cases in
docs/plans/core_step_sessions/realtest_settlement_20261002_f7a/FINDINGS.md.

The three-bar sessions are declared (bars_per_session=3): a day completes at its own third
bar, not because the next day exists (Q6).

PhotonTest differs on purpose for NC1 (Q7): a missing opening bar does not make the day's
close unavailable, so the NextClose fills at the symbol's last bar that day (RealTest bug).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.order_timing import (
    build_missing_bar_source_rows,
    build_next_close_source_rows,
    build_next_open_source_rows,
)

DAYS = (6, 7, 8, 9, 10, 13)
HOURS = (10, 11, 12)
# (open, close) on 1/9 and 1/10; 100 before, 113 after
PATH = {(9, 10): (100, 101), (9, 11): (101, 102), (9, 12): (102, 103),
        (10, 10): (110, 111), (10, 11): (111, 112), (10, 12): (112, 113)}
# probe: (entry time, missing (day, hour) rows, RealTest fill (day, end-labelled bar, price) or None)
PROBES = {
    "NO1": ("next_open", [(9, 10)], (9, 11, 101.0)),
    "NO2": ("next_open", [(9, 10), (9, 11)], (9, 12, 102.0)),
    "NO3": ("next_open", [(9, h) for h in HOURS], (10, 10, 110.0)),
    "NO5": ("next_open", [(9, 12)], (9, 10, 100.0)),
    "NC1": ("next_close", [(9, 10)], (9, 12, 103.0)),  # RealTest: no order (Q7)
    "NC2": ("next_close", [(9, 12)], (9, 11, 102.0)),
    "NC3": ("next_close", [(9, 11), (9, 12)], (9, 10, 101.0)),
    "NC4": ("next_close", [(9, 11)], (9, 12, 103.0)),
    "NC5": ("next_close", [(9, h) for h in HOURS], (10, 12, 113.0)),
    "REF": ("next_open", [], (9, 10, 100.0)),
}


def _frame() -> pd.DataFrame:
    rows = []
    for day in DAYS:
        for hour in HOURS:
            label = pd.Timestamp(f"2025-01-{day:02d} {hour}:00")
            for symbol, (_, missing, _) in PROBES.items():
                if (day, hour) in missing:
                    continue
                o, c = PATH.get((day, hour), (100.0, 100.0) if day < 9 else (113.0, 113.0))
                rows.append({"date": label, "symbol": symbol, "O": float(o), "H": float(max(o, c)),
                             "L": float(min(o, c)), "C": float(c), "V": 1_000_000.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("allow_missing_bar", [None, True, False])
def test_daily_entries_fill_where_realtest_fills_a_symbol_missing_bars(allow_missing_bar, bar_core,
                                                                       monkeypatch) -> None:
    """Job c9cc5c25 (AllowMissingBar omitted; 42d93552 with True gives the same fills); with
    AllowMissingBar False (job 0ef0d6d4) a symbol lacking the whole next day places no order."""
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    strategies = [
        AdvancedStrategy(name=f"D{symbol}", symbols=[symbol], side="long", decision_timeframe="1d",
                         entry_setup="BarDate == 20250108", entry_time=entry_time, exit_rule="False",
                         qty_type="shares", quantity=10, max_positions=1,
                         allow_missing_bar=allow_missing_bar)
        for symbol, (entry_time, _, _) in PROBES.items()
    ]
    result = run_backtest(
        strategies, _frame(),
        options={"timeframe": "1h", "bars_per_session": 3, "working_orders_mode": "creation_time",
                 "allocator_mode": "realtest", "selector_mode": "realtest",
                 "rt_source_lifecycle": True, "liquidate_on_end": True, "qty_round_step": 1.0},
        initial_capital=100_000.0,
    )
    assert paths == (["core"] if bar_core == "auto" else [None])
    fills = {}
    for item in result:
        if item["strategy_name"] == "PORTFOLIO":
            continue
        trades = item["trades"]
        assert len(trades) <= 1
        fills[item["strategy_name"][1:]] = (
            (trades[0]["entry_timestamp"], trades[0]["entry_price"]) if trades else None)
    # an open fill is stamped with its bar's start (end-labelled bars), as RealTest labels it
    expected = {
        symbol: None if fill is None else (
            pd.Timestamp(f"2025-01-{fill[0]:02d} {fill[1] - (entry_time == 'next_open')}:00"), fill[2])
        for symbol, (entry_time, _, fill) in PROBES.items()
    }
    if allow_missing_bar is False:
        expected.update(NO3=None, NC5=None)
    assert fills == expected


def _clock(days: int, hours: int):
    rows = days * hours
    period = np.repeat(np.arange(days), hours)
    start = period * hours
    end = start + hours - 1
    decisions = np.zeros(rows, dtype=bool)
    decisions[end[:-hours]] = True  # every day but the last decides
    nxt = np.full(rows, -1)
    nxt[decisions] = np.flatnonzero(decisions) + 1
    return decisions, nxt, period, start, end


@pytest.mark.parametrize("entry_time", ["next_open", "next_close"])
def test_missing_bar_rows_equal_the_common_rows_with_every_bar(entry_time) -> None:
    decisions, nxt, period, start, end = _clock(5, 3)
    rows = build_missing_bar_source_rows(decisions, nxt, period, start, end,
                                         np.ones((15, 2), dtype=bool), entry_time=entry_time)
    common = (build_next_open_source_rows(decisions, nxt) if entry_time == "next_open"
              else build_next_close_source_rows(decisions, period))
    assert np.array_equal(rows, np.column_stack([common, common]))


def test_missing_bar_rows_count_a_decision_without_the_decision_bar() -> None:
    """A symbol without a bar at a decision row still decides there when it has a bar that
    day (its Daily bar is built from rows 3 and 4, job 4d94b0d5): the second day's
    NextClose fills at the third day's last bar (5 -> 8), the first day's at the second
    day's last bar it has (2 -> 4)."""
    decisions, nxt, period, start, end = _clock(4, 3)
    available = np.ones((12, 1), dtype=bool)
    available[5, 0] = False  # the second day's decision row
    rows = build_missing_bar_source_rows(decisions, nxt, period, start, end, available,
                                         entry_time="next_close")
    assert {int(r): int(rows[r, 0]) for r in np.flatnonzero(rows[:, 0] >= 0)} == {4: 2, 8: 5}


def test_a_session_resumes_when_more_bars_give_a_symbol_its_own_rows() -> None:
    """Data through 1/8 has every bar, so every symbol shares the common rows; the 1/9 bars
    give some symbols their own rows. The program diff compares the two forms row by row, so
    the session resumes from a stored snapshot and equals a full run."""
    from photontest.engine.session import StepSession
    from photontest.engine.state_digest import state_digest

    strategies = [
        AdvancedStrategy(name=f"D{symbol}", symbols=[symbol], side="long", decision_timeframe="1d",
                         entry_setup="BarDate == 20250108", entry_time=entry_time, exit_rule="False",
                         qty_type="shares", quantity=10, max_positions=1)
        for symbol, (entry_time, _, _) in PROBES.items()
    ]
    options = {"timeframe": "1h", "bars_per_session": 3, "working_orders_mode": "creation_time", "allocator_mode": "realtest",
               "selector_mode": "realtest", "rt_source_lifecycle": True, "qty_round_step": 1.0}
    frame = _frame()

    def run(end):
        return run_backtest(strategies, frame[frame.index.get_level_values(0) <= end].copy(),
                            options=options, initial_capital=100_000.0)

    def visible(result):
        return state_digest([{key: item.get(key) for key in ("trades", "equity_curve", "final_equity")}
                             for item in result])

    session = StepSession(run)
    assert session.advance(pd.Timestamp("2025-01-08 12:00")).fallback == "first run"
    end = pd.Timestamp("2025-01-13 12:00")
    report = session.advance(end)
    assert report.resumed_from is not None, report.fallback
    assert visible(session.result) == visible(run(end))


def test_next_close_fills_without_the_opening_bar_and_reports_an_unavailable_close() -> None:
    """Q7: the symbol lacks the second day's first bar: the NextClose still fills at its
    last bar that day. When the following day never completes (no decision row), the close
    is genuinely unavailable and the skipped order is reported (the trailing day of the data,
    still forming, is not reported)."""
    decisions, nxt, period, start, end = _clock(3, 3)
    available = np.ones((9, 1), dtype=bool)
    available[3, 0] = False  # the second day's opening bar
    rows = build_missing_bar_source_rows(decisions, nxt, period, start, end, available,
                                         entry_time="next_close")
    assert {int(r): int(rows[r, 0]) for r in np.flatnonzero(rows[:, 0] >= 0)} == {5: 2}
    incomplete = decisions.copy()
    incomplete[5] = False  # the second day has no decision: it never completed
    with pytest.warns(UserWarning, match="1 NextClose order"):
        build_missing_bar_source_rows(incomplete, nxt, period, start, end, available,
                                      entry_time="next_close")
