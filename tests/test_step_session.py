"""T4: a step session's result equals a full run on the same data (plan 7, 9).

Each corpus case opens a session on data ending part way through, then
advances by single bars, a chunk and to the end, and once revises the newest
bar in place. After every advance the session's user-visible result must equal
a fresh full run on the same data, and plain appends must have resumed from the
stored snapshot rather than simulating from the start.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.engine.run import run_backtest
from photontest.engine.session import StepSession
from photontest.engine.state_digest import state_digest
from tests.engine_corpus import CORPUS, CorpusCase, result_items

_VISIBLE = (
    "trades", "equity_curve", "engine_warning_details", "warning_events",
    "fallback_events", "fallback_counts", "final_equity", "position_history",
    "account_summary", "symbol_data_endings",
)


def _visible(result) -> str:
    return state_digest(
        [{key: item.get(key) for key in _VISIBLE} for item in result_items(result)]
    )


@pytest.mark.filterwarnings("ignore:.*data ended early, not a known delisting:UserWarning")
def test_append_reports_newly_ended_symbol_after_snapshot_restore():
    from photontest import AdvancedStrategy

    dates = pd.date_range("2024-01-02", periods=9, freq="D")
    rows = [(day, symbol) for row, day in enumerate(dates)
            for symbol in ("END", "CTRL") if symbol != "END" or row < 8]
    frame = pd.DataFrame(100.0, index=pd.MultiIndex.from_tuples(rows, names=["date", "symbol"]),
                         columns=list("OHLC"))
    frame["V"] = 1000.0
    frame = frame.sort_index()
    strategy = AdvancedStrategy(name="held", side="long", symbols=["END"],
        entry_setup="True", entry_time="this_close", exit_rule="False", qty_type="shares", quantity=1)

    def run(end):
        data = frame[frame.index.get_level_values(0) <= end].copy()
        return run_backtest([strategy], data, 10000, {"bar_core": "off", "rt_source_lifecycle": True})

    session = StepSession(run)
    session.advance(dates[7])
    assert all(item["symbol_data_endings"] == [] for item in result_items(session.result))
    report = session.advance(dates[8])
    assert report.resumed_from == 6
    assert _visible(session.result) == _visible(run(dates[8]))
    for item in result_items(session.result):
        assert item["symbol_data_endings"][0]["symbol"] == "END"
        assert item["symbol_data_endings"][0]["last_date"] == str(dates[7])


class _Data:
    """The case's data up to an end date, with optional revised closes."""

    def __init__(self, case: CorpusCase) -> None:
        self.case = case
        _, frame, _ = case.build()
        self.dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
        self.revisions: dict[tuple, float] = {}

    def run(self, end: pd.Timestamp):
        strategies, frame, options = self.case.build()
        frame = frame[frame.index.get_level_values(0) <= end].copy()
        for (date, symbol), close in self.revisions.items():
            if (date, symbol) in frame.index:
                frame.loc[(date, symbol), "C"] = close
                frame.loc[(date, symbol), "H"] = max(frame.loc[(date, symbol), "H"], close)
                frame.loc[(date, symbol), "L"] = min(frame.loc[(date, symbol), "L"], close)
        return run_backtest(strategies, frame, self.case.initial_capital, options)


@pytest.mark.parametrize("case", CORPUS, ids=lambda case: case.name)
def test_session_advances_equal_full_runs(case: CorpusCase) -> None:
    data = _Data(case)
    dates = data.dates
    base = int(len(dates) * 0.6)
    steps = [base + 1, base + 2, base + 5]
    normalized = dates.normalize()
    boundary = np.flatnonzero(normalized[1:] != normalized[:-1]) + 1
    later = boundary[boundary > base + 6]
    if len(later):
        steps.append(int(later[0]))  # first bar of a new session
    steps.append(len(dates) - 1)

    session = StepSession(data.run)
    first = session.advance(dates[base])
    assert first.fallback == "first run"
    assert _visible(session.result) == _visible(data.run(dates[base]))

    for index in steps:
        report = session.advance(dates[index])
        assert _visible(session.result) == _visible(data.run(dates[index])), (
            f"{case.name}: session differs from a full run at bar {index}"
        )
        assert report.resumed_from is not None, f"{case.name}: {report.fallback}"

    # Revise the newest bar of one symbol in place (a provisional bar).
    end = dates[steps[-1]]
    strategies, frame, _ = case.build()
    last_rows = frame[frame.index.get_level_values(0) == end]
    symbol = last_rows.index.get_level_values(1)[0]
    data.revisions[(end, symbol)] = float(last_rows["C"].iloc[0]) * 1.03
    report = session.advance(end)
    assert _visible(session.result) == _visible(data.run(end))
    assert report.changed_row is not None and report.changed_row <= report.bars - 1
    assert session.verify(end, digest=_visible)
