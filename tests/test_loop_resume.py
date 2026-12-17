"""T1: a loop resumed from a snapshot equals one uninterrupted run (plan 4.4, 9).

Each case runs once uninterrupted, once taking a snapshot at bar K and running
past it to the end, and once more from scratch on a freshly built program that
resumes from the snapshot. Per-bar state digests from K on, the final state and
the trades must be identical.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest.engine.state_digest import StateDigester, state_digest
from tests.engine_corpus import CORPUS, CorpusCase, result_items, run_case

_REAL_RUN_SIMULATION = run_module.run_simulation


def _run(monkeypatch, case: CorpusCase, **simulation_kwargs):
    digester = StateDigester()
    captured: dict = {}

    def wrapper(portfolio, **kwargs):
        options = dict(kwargs.pop("options", None) or {})
        options["_bar_digest_sink"] = digester
        state = _REAL_RUN_SIMULATION(portfolio, options=options, **kwargs, **simulation_kwargs)
        captured["portfolio"] = portfolio
        captured["state"] = state
        return state

    monkeypatch.setattr(run_module, "run_simulation", wrapper)
    result = run_case(case)
    return captured["portfolio"], captured["state"], dict(digester.rows), _visible(result)


_VISIBLE_FIELDS = (
    "trades", "equity_curve", "engine_warning_details", "warning_events",
    "fallback_events", "fallback_counts", "final_equity",
)


def _visible(result) -> str:
    """Digest of the user-visible result fields."""
    return state_digest(
        [{key: item.get(key) for key in _VISIBLE_FIELDS} for item in result_items(result)]
    )


def _split_rows(portfolio) -> list[int]:
    start = int(portfolio.start_idx)
    d = len(portfolio.bar_dates)
    rows = {start + 1, start + (d - start) // 3, start + 2 * (d - start) // 3, d - 2}
    dates = pd.DatetimeIndex(portfolio.bar_dates)
    new_session = np.flatnonzero(dates.normalize()[1:] != dates.normalize()[:-1]) + 1
    later = new_session[new_session > start + (d - start) // 2]
    if len(later):
        rows.add(int(later[0]))
    return sorted(row for row in rows if start < row < d)


# W14 test diet: the slowest case runs on its first 35 of 70 sessions. Every trade kind and
# warning of the whole case still occurs in that half (checked 2026-11-27); the other cases'
# late data ends and end-of-data exits do not, so they keep their whole history.
_FIRST_SHARE = {"hourly_first_observed_daily_clocks": 0.5}


def _shortened(case: CorpusCase) -> CorpusCase:
    share = _FIRST_SHARE.get(case.name)
    if share is None:
        return case

    def build():
        strategies, frame, options = case.build()
        dates = frame.index.get_level_values(0).unique()
        return strategies, frame[frame.index.get_level_values(0) <= dates[int(len(dates) * share) - 1]], options

    return dataclasses.replace(case, build=build)


@pytest.mark.parametrize("case", CORPUS, ids=lambda case: case.name)
def test_resumed_loop_matches_uninterrupted_run(monkeypatch, case: CorpusCase) -> None:
    case = _shortened(case)
    portfolio, full_state, full_rows, full_visible = _run(monkeypatch, case)
    final_digest = state_digest(full_state)
    for row in _split_rows(portfolio):
        snapshots = []
        _, snapped_state, snapped_rows, snapped_visible = _run(
            monkeypatch, case, snapshot_row=row, snapshot_sink=snapshots.append
        )
        assert snapped_rows == full_rows, "taking a snapshot must not change the run"
        assert snapped_visible == full_visible
        assert len(snapshots) == 1 and snapshots[0].row == row
        _, resumed_state, resumed_rows, resumed_visible = _run(monkeypatch, case, resume=snapshots[0])
        assert sorted(resumed_rows) == [bar for bar in sorted(full_rows) if bar >= row]
        mismatched = [bar for bar in sorted(resumed_rows) if resumed_rows[bar] != full_rows[bar]]
        assert not mismatched, f"{case.name}: resume at {row} diverges from bar {mismatched[0]}"
        assert state_digest(resumed_state) == final_digest
        assert resumed_visible == full_visible, f"{case.name}: resume at {row} changes the result"
        # The same snapshot can be restored again.
        _, again_state, _, _ = _run(monkeypatch, case, resume=snapshots[0])
        assert state_digest(again_state) == final_digest
