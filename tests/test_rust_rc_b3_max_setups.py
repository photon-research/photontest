"""A MaxSetups formula under the RealTest selector reads the strategy's first candidate in symbol order.

[PY] driver.py _candidate_decision_context: a strategy-level formula (runtime MaxSetups) reads the first symbol of the
strategy's candidate mask (the raw entry signals, the hook enable and DailySetup: before SetupSkip and the score, so a
NaN-scored or SetupSkip-ed cell counts, a held cell and one without a bar too) at its decision formula bar. The core read
the best-scored candidate (finite scores only). Five symbols: A (index 0) closes near 90, B 110, C 130, D 150, E 170,
each scored by its close, so `If(C > 100, 1, 3)` reads 3 on A (the cap binds on four or five candidates) and 1 on the
best-scored symbol. Every case runs on the Python loop (bar_core="off") and on the Rust core (core_path "rust"), exactly equal,
refused-entry labels included; the base core differed on each RealTest case (the red run). The sequential selector is
the control (row 17 e: already read the first candidate).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_reference import daily_last_row_bars_held

pytest.importorskip("photon_rust_core")

RT = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
          fee_model="commission", commission_fixed=1.0, include_refused_entries=True)
HOURLY = {**RT, "timeframe": "1h", "flexdata_timeframe": "1h", "bar_label": "start", "data_validation_mode": "off",
          "time_index_guard": "off"}
SEQUENTIAL = {**RT, "allocator_mode": "sequential", "selector_mode": "sequential"}
LEVELS = {"A": 90., "B": 110., "C": 130., "D": 150., "E": 170.}


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _warnings(result):
    return [[json.dumps(item, sort_keys=True, default=str) for key in ("engine_warning_details", "warning_events")
             for item in row.get(key) or ()] for row in _rows(result)]


def _frame(days=30, hourly=False, missing=()):
    """A small random walk per symbol around its level; X_SCORE is NaN on A, X_SKIP is 1 on A only."""
    rng = np.random.default_rng(3)
    dates = pd.date_range("2022-01-03", periods=days * 24, freq="h") if hourly else pd.bdate_range("2023-01-02",
                                                                                                    periods=days)
    parts = []
    for symbol, level in LEVELS.items():
        close = level + np.cumsum(rng.normal(0, .3, len(dates)))
        open_ = np.r_[close[0], close[:-1]]
        parts.append(pd.DataFrame(
            {"O": open_, "H": np.maximum(open_, close) + .2, "L": np.minimum(open_, close) - .2, "C": close, "V": 1e6,
             "X_SCORE": (np.nan if symbol == "A" else 1.) * close, "X_SKIP": float(symbol == "A")},
            index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    frame = pd.concat(parts).sort_index()
    if missing:
        frame = frame.drop(index=[(dates[k], "A") for k in missing])
    if hourly:
        frame.attrs.update(timeframe="1h")
    return frame


def _build(**fields):
    def build():
        spec = dict(name="m", side="long", entry_setup="C > 0", setup_score="C", exit_rule="BarsHeld >= 1",
                    qty_type="percent", quantity=.1, max_positions=6, max_setups="If(C > 100, 1, 3)")
        spec.update(fields)
        return [AdvancedStrategy(**spec)]
    return build


def _strict(build, frame, options, capital=100_000., case1=False):
    reference = run_backtest(build(), frame.copy(), capital, {**options, "core": "python", "bar_core": "off"})
    candidate = run_backtest(build(), frame.copy(), capital, {**options, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is None, fallback
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    # case1: a Daily clock over hourly bars, KNOWN_BUGS Daily-Intraday-1 case 1 (the last-hour liquidation's Bars)
    expected = daily_last_row_bars_held(reference, candidate, frame, options) if case1 else []
    report = compare_results(reference, candidate, kind="case", exact=True, expected=expected)
    assert report.passed, report.text()
    assert _warnings(reference) == _warnings(candidate)
    assert [row.get("refused_entries") for row in _rows(candidate)] == [
        row.get("refused_entries") for row in _rows(reference)]
    return reference


def _caps(reference):
    return {row.get("cap_name") for row in _rows(reference)[-1].get("refused_entries") or ()}


def _most_entries_per_bar(reference):
    dates = [t["entry_date"] for t in _rows(reference)[0]["trades"]]
    return max(dates.count(d) for d in set(dates))


@pytest.mark.parametrize("fields", [{}, {"setup_score": "X_SCORE"}, {"setup_skip": "X_SKIP"}],
                         ids=["first_is_worst", "nan_score_first", "setup_skip_first"])
def test_max_setups_formula_reads_the_first_candidate(fields):
    reference = _strict(_build(**fields), _frame(), RT)
    assert "max_setups" in _caps(reference)  # Python's cap of 3 binds on four or five candidates
    assert _most_entries_per_bar(reference) == 3  # the best-scored symbol's cap of 1 would admit one a bar


def test_first_candidate_without_a_bar():
    # A misses three bars: its setup on the bar before is a candidate without a bar there (extern), still the first
    reference = _strict(_build(), _frame(missing=(5, 9, 14)), RT)
    assert "max_setups" in _caps(reference)


def test_daily_clock_over_hourly_bars():
    reference = _strict(_build(decision_timeframe="1d"), _frame(days=12, hourly=True), HOURLY, case1=True)
    assert _most_entries_per_bar(reference) == 3


def test_reentry_pass_reads_a_cell_admitted_earlier():
    # ThisClose entries beside an intrabar stop: the re-entry pass allocates every signal again, the cells admitted in
    # the main pass included (same_bar_reentry), so its first candidate is still A
    reference = _strict(_build(entry_time="this_close", exit_rule="False", exit_stop="C[1] * 1.01",
                               exit_stop_time="intraday"), _frame(), RT)
    assert "same_bar_reentry" in _caps(reference)


def test_sequential_control():
    reference = _strict(_build(), _frame(), SEQUENTIAL)
    assert _most_entries_per_bar(reference) == 3


# The ThisClose release pass (an entry order died this bar): [PY] driver.py _tc_cands, the ThisClose signals on cells
# not held, plus the cells holding a queued ThisClose order, so its first candidate can differ from the main pass's.
# A scores highest (it is taken on the first bar) and the formula on B, the next symbol, reads 1.

def _release_frame(a_exits):
    frame = _frame().assign(X_RANK=lambda f: np.where(f.index.get_level_values(1) == "A", 1_000., f["C"]))
    frame["X_EXIT"] = 1.0 if a_exits else (frame.index.get_level_values(1) != "A").astype(float)
    dates = frame.index.get_level_values(0).unique()
    z = pd.DataFrame({"O": 50., "H": 50.5, "L": 49.5, "C": 50., "V": 1e6, "X_SCORE": 50., "X_SKIP": 0., "X_RANK": 0.,
                      "X_EXIT": 0.}, index=pd.MultiIndex.from_product([dates, ["Z"]], names=["date", "symbol"]))
    return pd.concat([frame, z]).sort_index()


def _closer():
    return dict(name="m", side="long", symbols=list(LEVELS), entry_setup="C > 0", setup_score="X_RANK",
                entry_time="this_close", exit_rule="X_EXIT == 1", exit_time="this_close", qty_type="percent",
                quantity=.1, max_positions=6, max_setups="If(C > 100, 1, 3)")


def _waiter(**fields):
    # a buy stop far above the market on Z: placed at each close, dead unfilled at the next
    return dict(name="w", side="long", symbols=["Z"], entry_setup="C > 0", entry_stop="C * 2", exit_rule="False",
                qty_type="shares", quantity=1., **fields)


def _entries(reference, name="m"):
    row = next(r for r in _rows(reference) if r.get("strategy_name") == name)
    dates = [t["entry_date"] for t in row["trades"]]
    return {d: dates.count(d) for d in set(dates)}


def test_release_pass_skips_a_held_cell_without_a_queued_order():
    # A is held throughout (X_EXIT 0 there): the main pass reads A (3), the release pass B (1) after W's order dies
    build = lambda: [AdvancedStrategy(**_closer()), AdvancedStrategy(**_waiter())]  # noqa: E731
    reference = _strict(build, _release_frame(a_exits=False), RT)
    per_bar = _entries(reference)
    # bar 0 (no order has died yet): A, E, D; then the release pass keeps one of the main pass's queued entries a bar
    assert per_bar[0] == 3 and max(v for d, v in per_bar.items() if d > 0) == 1


def test_release_pass_reads_a_held_cell_with_a_queued_order():
    # every ThisClose exit releases its slot (all real strategies enter at the close, Turns): A exits at each close
    # and queues its re-entry there, so the release pass (a tracker's order died) still reads A (3)
    build = lambda: [AdvancedStrategy(**_closer()), AdvancedStrategy(**_waiter(is_tracker=True))]  # noqa: E731
    options = {**RT, "rt_selection_mode": "turns", "block_same_bar_reentry": False}
    reference = _strict(build, _release_frame(a_exits=True), options)
    assert max(v for d, v in _entries(reference).items() if d > 0) >= 2  # B's cap of 1 would keep one
