"""Second Codex review of stage C (the producer plan): one smallest case per open finding, Rust against core python.

Same contract as tests/test_rust_producer_plan_review.py: the same trades and final equity by ==, or the same
error. A Rust refusal is allowed (the Python engine then runs the case); `on_rust=True` cases must also stay on
the Rust core.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.test_entry_skip_each_bar import OPTIONS as _DIP_OPTIONS
from tests.test_entry_skip_each_bar import _dip_buyer
from tests.test_entry_skip_each_bar import _frame as _dip_frame
from tests.test_rust_producer_plan_review import RT, S, hourly_days, named_mixed, panel, same_as_python

pytest.importorskip("photon_rust_core")


def _hourly_closes(values):
    stamps = pd.date_range("2024-01-01", periods=len(values), freq="h")
    frames = []
    for i, symbol in enumerate(("AAA", "BBB")):
        c = np.asarray(values, dtype=float) + (0 if i == 0 else 0.5)
        frames.append(pd.DataFrame({"date": stamps, "symbol": symbol, "O": c, "H": c + .5, "L": c - .5, "C": c,
                                    "V": 1000.}))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _dip_frame_without(row):
    frame = _dip_frame()
    return frame.drop(index=[(frame.index.levels[0][row], "AAA")])


CASES = {
    # New: mixed decision clocks without expression bindings; [PY] prepares the hourly EMA on its clock in float64
    # (about 3.1666666666 at the third close, under the threshold)
    "new_mixed_clocks_ema": lambda: same_as_python(
        [S(entry_setup="EMA(C, 2) > 3.16666670"), S(name="D", entry_setup="False", decision_timeframe="1d")],
        _hourly_closes([1, 2, 4] + [1] * 45), {**RT, "timeframe": "1h"}, on_rust=True),
    # 5: only a midnight hole (no gap inside a UTC date): [PY] keeps the empty 00:00 period, so C[1] is NaN at 01:00
    "f5_midnight_only": lambda: same_as_python(
        [S(entry_setup="NoNaN(C[1], 0) > 0")],
        hourly_days(days=4, hours=list(range(17, 24)) + list(range(25, 41))),
        {**RT, "timeframe": "1h", "session_boundary_time": "17:00",
         "data_definitions": {"Unused": {"expression": "1", "bar_size": "1h"}}}),
    # 12: a literal DailySetup with a literal EntrySetup: [PY] waits for a completed prior session
    "f12_daily_setup_true_literal": lambda: same_as_python(
        [S(entry_setup="True", daily_setup="True")], panel(rows=96, freq="h", timeframe="1h"),
        {**RT, "timeframe": "1h"}, on_rust=True),
    # 3: the mixed-Session reproducer with the strategy itself Daily on the mixed Session
    "f3_mixed_session_daily_owner": lambda: same_as_python(
        [S(entry_setup="Lagged == 7", decision_timeframe="1d", session="mixed")], named_mixed(),
        {**RT, "timeframe": "30m", "sessions": {"mixed": "08:00 - 11:00, A 08:00 - 09:30"},
         "data_definitions": {"Raw": {"expression": "NoNaN(C, 7)", "bar_size": "1d", "session": "mixed"},
                              "Lagged": {"expression": "Raw[1]", "bar_size": "1d", "session": "mixed"}}}),
    # 2: a lagged static symbol Extern: [PY] broadcasts AAA's prior close on a row AAA misses
    "f2_extern_lag": lambda: same_as_python(
        [S(entry_setup="X > 0")], panel(missing={"AAA": [5, 6, 12]}),
        {**RT, "data_definitions": {"X": {"expression": 'Extern("AAA", C[1])', "bar_size": "1d"}}}),
    # 1: C / 0 is 0 on missing rows in [PY] (NaN / 0 = 0), so Raw[1] is 0 on a late symbol's first bar
    "f1_divide_by_zero_lag": lambda: same_as_python(
        [S(entry_setup="Lagged == 0")], panel(starts={"BBB": 2}),
        {**RT, "data_definitions": {"Raw": {"expression": "C / 0", "bar_size": "1d"},
                                    "Lagged": {"expression": "Raw[1]", "bar_size": "1d"}}}),
    # 11a: a Daily owner's resting entry rechecks EntrySkipEachBar after AAA misses hour 6 of day 1: [PY] reads the
    # hourly item's published NaN there and cancels the order; a raw read gives 7 and the order fills at hour 10
    "f11a_each_bar_recheck": lambda: same_as_python(
        [_dip_buyer(True, entry_skip="X < 0")], _dip_frame_without(30),
        {**_DIP_OPTIONS, "data_definitions": {"X": {"expression": "NoNaN(C, 7)", "bar_size": "1h"}}}, on_rust=True),
    # 9: an unused Library timeframe Extern whose Rescale has equal source bounds ([PY] raises)
    "f9_unused_rescale": lambda: same_as_python(
        [S(entry_setup="C > 0")], panel(), {**RT, "library": {"Check": "Extern(~Daily, Rescale(C, 0, 0, 0, 1))"}}),
}


@pytest.mark.parametrize("case", list(CASES))
def test_review2_case_matches_python(case):
    CASES[case]()


def test_lagged_symbol_extern_with_full_symbol_data_runs_on_rust():
    # the f2 refusal is limited to a symbol that misses a row after its first bar (the crypto book's symbol Externs read whole
    # histories)
    same_as_python([S(entry_setup="X > 0")], panel(missing={"BBB": [5, 6]}),
                   {**RT, "data_definitions": {"X": {"expression": 'Extern("AAA", C[1])', "bar_size": "1d"}}},
                   on_rust=True)


def test_unread_rescale_with_distinct_literal_bounds_allows_rust():
    strategies = [S(entry_setup="C > 0")]
    frame = panel(rows=12)
    options = {**RT, "library": {"Check": "Extern(~Daily, Rescale(C, 0, 100, 0, 1))"}}
    reference = run_backtest(strategies, frame.copy(), 100_000, {**options, "core": "python"})
    assert reference["trades"]
    candidate = run_backtest(strategies, frame.copy(), 100_000, {**options, "core": "rust_only"})
    assert candidate["core_path"] == "rust"
    report = compare_results(reference, candidate, kind="case", exact=False)
    assert report.passed, report.text()


def test_unread_rescale_with_equal_bounds_still_reports_invalid_formula():
    strategies = [S(entry_setup="C > 0")]
    frame = panel(rows=12)
    options = {**RT, "library": {"Check": "Extern(~Daily, Rescale(C, 0, 0, 0, 1))"}}
    with pytest.raises(RustFallbackRefused, match="an unread producer request"):
        run_backtest(strategies, frame, 100_000, {**options, "core": "rust_only"})
    with pytest.raises(ValueError, match="Rescale requires distinct source bounds"):
        run_backtest(strategies, frame, 100_000, {**options, "core": "rust"})
