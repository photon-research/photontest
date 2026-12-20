"""Row 41: MaxPerTurn with refused-entry reports or target mode on the Rust core, strictly against Python.

MaxPerTurn 0 admits no entry on both engines; the refused-entry reports follow the selector as Python's do (Turns
on: the strategy's turn is skipped, no report; Turns off: the first candidate at the cap reports max_per_turn and the
turn ends; sequential: the scheduled mask trimmed to MaxPerTurn, best score first). A target sleeve with MaxPerTurn 0
opens nothing. The sequential selector's trimmed candidates and a strategy clock's omitted candidates report as
Python's do.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")

from tests.test_rust_core_refused_entries import _frame, _options, _reasons, _rows, _strict  # noqa: E402


def _book(mpt_a, mpt_b=None, **extra_a):
    def build():
        a = dict(name="a", side="long", entry_setup="C > C[1] or C < C[2]", setup_score="ROC(C, 2)",
                 exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.1, max_positions=4)
        a.update(extra_a)
        if mpt_a is not None:
            a["max_per_turn"] = mpt_a
        b = dict(name="b", side="long", entry_setup="ROC(C, 1) > 0", setup_score="-C", exit_rule="BarsHeld >= 3",
                 qty_type="percent", quantity=.1, max_positions=3)
        if mpt_b is not None:
            b["max_per_turn"] = mpt_b
        return [AdvancedStrategy(**a), AdvancedStrategy(**b)]
    return build


def _refused(rows, strategy):
    return [row for row in rows if row.get("strategy") == strategy]


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("turns", ["default", "turns"])
def test_max_per_turn_zero_reports_per_selector(turns, timeframe):
    frame = _frame(3, n_sym=5, hourly=timeframe == "1h")
    rows = _strict(_book(0, 2, setup_skip="C < C[3]"), frame,
                   _options("realtest", timeframe, rt_selection_mode=turns, allow_multi_strategy_same_symbol=True))
    zero = _refused(rows, "a")
    if turns == "turns":
        assert not zero  # [PY] allocator: a strategy with MaxPerTurn 0 takes no turn
    else:
        # the first candidate past SetupSkip reports max_per_turn, the turn ends: one per bar at most
        assert "max_per_turn" in _reasons(zero)
        days = [row["date"] for row in zero if row.get("cap_name") == "max_per_turn"]
        assert len(days) == len(set(days))
    assert _refused(rows, "b")


def test_max_per_turn_option_zero_is_every_strategy_default():
    frame = _frame(4, n_sym=4)
    rows = _strict(_book(None, 1), frame, _options("realtest", "1d", rt_max_per_turn=0))
    assert {row["strategy"] for row in rows if row.get("cap_name") == "max_per_turn"} == {"a", "b"}


@pytest.mark.parametrize("mpt", [1, 2, 0])
def test_sequential_max_per_turn_trims_report_best_score_first(mpt):
    # [PY] _allocate_py trims the sequential mask to MaxPerTurn after the allocator, best SetupScore first
    frame = _frame(5, n_sym=5)
    rows = _strict(_book(mpt, 1), frame, _options("sequential", "1d", allow_multi_strategy_same_symbol=True))
    assert "max_per_turn" in _reasons(rows)


def _clocked_frame(seed=6):
    frame = _frame(seed, n_sym=4, hourly=True)
    dates = frame.index.get_level_values(0)
    symbols = frame.index.get_level_values(1)
    # S2 misses some hourly bars (whole sessions' closes): the Daily clock omits its candidate there
    stamps = dates.unique().sort_values()
    drop = np.isin(dates, stamps[[5, 13, 20, 33]]) & (symbols == "S2")
    out = frame[~drop].copy()
    out.attrs.update(frame.attrs)
    return out


@pytest.mark.parametrize("mpt", [None, 1])
def test_sequential_daily_clock_with_a_missing_bar_symbol(mpt):
    frame = _clocked_frame()
    rows = _strict(_book(mpt, None, decision_timeframe="1d"), frame,
                   _options("sequential", "1h", allow_multi_strategy_same_symbol=True))
    assert _refused(rows, "a") or _refused(rows, "b")


@pytest.mark.parametrize("refused", [False, True])
def test_target_sleeve_with_max_per_turn_zero(refused):
    frame = _frame(7, n_sym=3)

    def build():
        return [AdvancedStrategy(name="t", side="long", position_mode="target", entry_setup="", exit_rule="",
                                 quantity_expr="If(C > C[1], 100, 0)", qty_type="shares", max_per_turn=0,
                                 entry_time="next_open", exit_time="next_open"),
                AdvancedStrategy(name="o", side="long", entry_setup="C > C[1]", setup_score="C",
                                 exit_rule="BarsHeld >= 2", qty_type="shares", quantity=50, max_positions=2)]

    options = {**_options("realtest", "1d"), "include_refused_entries": refused}
    reference = _rows(run_backtest(build(), frame, 1e5, {**options, "core": "python"}))
    candidate = _rows(run_backtest(build(), frame, 1e5, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [row.get("refused_entries") for row in candidate] == [row.get("refused_entries") for row in reference]
    assert not [t for row in reference for t in row.get("trades", []) if t.get("strategy") == "t"]
