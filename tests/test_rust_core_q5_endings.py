"""Q5 on the Rust core, strictly against Python: an ending without a delisting record for its last date is held at
its last close (cash, exposure and slot kept, no exit or stop after it) and closes at the test's end; a known
delisting still settles at its last bar."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

DAILY = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
             qty_round_step=0)
# END's data stops after row 6 of 11: 4 rows without a bar (1d: 5 sessions close a held position, data_ended)
ROWS, LAST = 11, 6


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options, capital=10_000.):
    reference = run_backtest(build(), frame, capital, dict(options))
    candidate = run_backtest(build(), frame, capital, {**options, "core": "rust"})
    assert all(row["core_path"] == "rust" for row in _rows(candidate)), _rows(candidate)[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for left, right in zip(_rows(reference), _rows(candidate)):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])
    return _rows(reference)[0], _rows(candidate)[0]


def _frame(append=False, hourly=False, length=ROWS):
    dates = (pd.date_range("2024-01-02 10:00", periods=length, freq="h") if hourly
             else pd.bdate_range("2024-01-02", periods=length))
    rows = []
    for k, symbol in enumerate(("END", "CTRL")):
        for i, date in enumerate(dates):
            if symbol == "END" and i > LAST and not (append and i == length - 1):
                continue
            c = 100. + i + 100 * k
            rows.append((date, symbol, c, c + 1., c - 1., c, 1000.))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    if hourly:
        frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _held(side="long", **extra):
    fields = dict(name="H", side=side, entry_setup="BarNum == 3", exit_rule="False", qty_type="shares",
                  quantity=10., symbols=["END"])
    fields.update(extra)
    return lambda: [AdvancedStrategy(**fields)]


def _trades(row):
    return sorted((t["symbol"], t["entry_date"], t["exit_date"], t["exit_kind"]) for t in row["trades"])


@pytest.mark.parametrize("lifecycle", [False, True])
@pytest.mark.parametrize("side", ["long", "short"])
def test_unknown_ending_is_held_to_the_test_end(side, lifecycle):
    reference, candidate = _strict(_held(side), _frame(), dict(DAILY, rt_source_lifecycle=lifecycle))
    assert [(t["exit_date"], t["exit_kind"], t["exit_price"]) for t in candidate["trades"]] == [(ROWS - 1, "eod", 106.)]
    assert any(w.get("fallback_action") == "hold_at_last_close" for w in candidate.get("build_warning_details", []))


@pytest.mark.parametrize("costs", [dict(slippage_bps=5.), dict(close_slip_bps=7., fee_model="commission", commission_rate=3., commission_fixed=1.),
                                   dict(fee_model="commission", entry_fee_rate=2., exit_fee_rate=2.)])  # L2: charged, not ignored
def test_unknown_ending_test_end_close_takes_its_costs(costs):
    _strict(_held(), _frame(), dict(DAILY, **costs))


@pytest.mark.parametrize("fields", [dict(slippage="0.0005 * fill_price"), dict(slippage="0.01 * (H[1] - L[1])"),
                                    dict(price_round="0.25"), dict(price_round="0.25", slippage="0.003 * fill_price")])
def test_unknown_ending_test_end_close_reads_its_formulas_on_the_carried_row(fields):
    # The test-end row has no bar of the ended symbol: a formula reading the bar is missing there (default bps).
    _strict(_held(**fields), _frame(), dict(DAILY, slippage_bps=4.))


def test_unknown_ending_stays_open_without_test_end_liquidation():
    reference, candidate = _strict(_held(), _frame(), dict(DAILY, liquidate_on_end=False))
    assert candidate["trades"] == [] and reference["trades"] == []


def test_unknown_ending_is_held_on_an_hourly_clock():
    _strict(_held(), _frame(hourly=True), dict(DAILY, timeframe="1h", bar_label="end", time_index_guard="off"))


@pytest.mark.parametrize("lifecycle", [False, True])
@pytest.mark.parametrize("side", ["long", "short"])
def test_known_delisting_still_settles_at_its_last_bar(side, lifecycle):
    frame = _frame()
    last_date = str(frame.index.get_level_values(0).unique()[LAST].date())
    options = dict(DAILY, rt_source_lifecycle=lifecycle,
                   instrument_metadata_by_symbol={"END": {"delist_date": last_date, "delisting_source": "test"}})
    reference, candidate = _strict(_held(side), frame, options)
    assert [(t["exit_date"], t["exit_kind"]) for t in candidate["trades"]] == [(LAST, "end_of_data")]


@pytest.mark.parametrize("exits", [dict(exit_stop="fill_price * 0.5", exit_limit="fill_price * 2"),
                                   dict(exit_rule="BarsHeld >= 5"),
                                   dict(exit_rule="BarsHeld >= 5", exit_time="this_close")])
def test_resting_exits_cannot_fill_after_the_ending(exits):
    reference, candidate = _strict(_held(**exits), _frame(), DAILY)
    assert [(t["exit_date"], t["exit_kind"]) for t in candidate["trades"]] == [(ROWS - 1, "eod")]


@pytest.mark.parametrize("hourly", [False, True])
@pytest.mark.parametrize("exits", [dict(exit_stop="H * 0.5"), dict(exit_limit="FillPrice + C"),
                                   dict(exit_stop="Lowest(L, 3) * 0.5", exit_limit="FillPrice * 9"),
                                   dict(exit_stop="H * 0.5", decision_timeframe="1d"),
                                   dict(exit_rule="C < FillPrice * 0.5"),
                                   dict(exit_rule="C < FillPrice * 0.5", exit_time="this_close")])
def test_exit_formulas_on_the_rows_after_the_ending_warn_like_python(exits, hourly):
    # The rows after the ending have no data: a level or rule that reads it is not finite there (reported once per
    # handler after the ending, as in Python: G1), and no exit fills before the test's end.
    options = dict(DAILY, timeframe="1h", bar_label="end", time_index_guard="off") if hourly else DAILY
    reference, candidate = _strict(_held(**exits), _frame(hourly=hourly), options)
    # (twelve hourly bars are one incomplete day: a Daily decision never enters there)
    expected = [] if hourly and "decision_timeframe" in exits else [(ROWS - 1, "eod")]
    assert [(t["exit_date"], t["exit_kind"]) for t in candidate["trades"]] == expected
    after = [(w["handler"], w["fallback_action"], w.get("expression"), w["strategy"], w["symbol"])
             for w in candidate.get("build_warning_details", [])
             if w.get("stage") == "runtime" and w.get("bar") is not None and w["bar"] > LAST]
    assert len(after) == len(set(after))


def test_a_resting_entry_order_after_the_ending_never_fills():
    build = lambda: [AdvancedStrategy(name="W", side="long", entry_setup="C == 106", entry_limit="C - 50",
                                      exit_rule="False", qty_type="shares", quantity=10.,
                                      symbols=["END"]), _held(name="H")()[0]]
    reference, candidate = _strict(build, _frame(), dict(DAILY, entry_order_days=4))
    assert all(t["strategy"] == "H" for t in candidate["trades"])


def test_appending_a_later_bar_does_not_change_earlier_fills():
    # With the source lifecycle the appended bar turns the ending into a gap the position is carried over (without
    # it, a held position over a gap inside the data fails closed).
    build = _held(exit_rule="BarsHeld >= 2", entry_setup="BarNum == 3 or BarNum == 6")
    options = dict(DAILY, rt_source_lifecycle=True)
    _, ended = _strict(build, _frame(), options)
    _, gapped = _strict(build, _frame(append=True), options)
    early = lambda row: [t for t in _trades(row) if t[2] <= LAST]
    assert early(ended) == early(gapped) and early(ended)


def test_the_held_slot_blocks_a_new_entry():
    build = lambda: [AdvancedStrategy(name="H", side="long", entry_setup="C == 102 or C >= 208", entry_time="this_close",
                                      exit_rule="False", qty_type="shares", quantity=10., symbols=["END", "CTRL"],
                                      max_positions=1)]
    reference, candidate = _strict(build, _frame(), DAILY)
    assert _trades(candidate) == [("END", 2, ROWS - 1, "eod")]


@pytest.mark.parametrize("lifecycle", [False, True])
def test_a_position_held_five_sessions_past_its_data_closes_with_data_ended(lifecycle):
    # 1d: END has no bar on rows 7-11 of 14, so the held position closes on row 11 at the carried 106 (data_ended),
    # on the Rust core as in Python (was: a glue refusal)
    _, candidate = _strict(_held(), _frame(length=14), dict(DAILY, rt_source_lifecycle=lifecycle))
    assert [(t["exit_date"], t["exit_kind"], t["exit_price"]) for t in candidate["trades"]] == [(11, "data_ended", 106.)]


def test_an_ending_nobody_holds_past_five_sessions_stays_on_rust():
    _, candidate = _strict(_held(exit_rule="BarsHeld >= 2"), _frame(length=14), DAILY)
    assert [t["exit_kind"] for t in candidate["trades"]] == ["market"]


# ---------------------------------------------------------------- G4: a gap inside the data without the lifecycle

def _gapped(gaps, ctrl_gaps=()):
    """Daily END and CTRL on every row, except END (CTRL) on each inclusive (first, last) row range of gaps
    (ctrl_gaps); a row both miss is not on the grid."""
    rows = []
    for k, symbol in enumerate(("END", "CTRL")):
        for i, date in enumerate(pd.bdate_range("2024-01-02", periods=12)):
            if any(a <= i <= b for a, b in (ctrl_gaps if k else gaps)):
                continue
            c = 100. + i + 100 * k
            rows.append((date, symbol, c, c + 1., c - 1., c, 1000.))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


def _gap_warnings(row):
    return [(w["symbol"], w["bar"], w["message"]) for w in row.get("build_warning_details", [])
            if w["handler"] == "symbol_data_gap"]


@pytest.mark.parametrize("hourly", [False, True])
@pytest.mark.parametrize("side", ["long", "short"])
def test_a_gap_without_the_lifecycle_is_carried_like_an_ending(side, hourly):
    # rows 7-9 are an ending, or with row 10 appended a gap: both carry the last close, so they agree before row 10
    options = dict(DAILY, timeframe="1h", bar_label="end", time_index_guard="off") if hourly else DAILY
    _, ended = _strict(_held(side), _frame(hourly=hourly), options)
    _, gapped = _strict(_held(side), _frame(append=True, hourly=hourly), options)
    assert list(ended["equity_curve"])[:ROWS - 1] == list(gapped["equity_curve"])[:ROWS - 1]
    assert [(t["exit_date"], t["exit_kind"]) for t in gapped["trades"]] == [(ROWS - 1, "eod")]
    (symbol, bar, message), = _gap_warnings(gapped)
    assert (symbol, bar) == ("END", LAST + 1) and f"({ROWS - 2 - LAST} rows)" in message
    assert not _gap_warnings(ended)


@pytest.mark.parametrize("exits", [dict(exit_stop="H * 0.5"), dict(exit_rule="C < FillPrice * 0.5"),
                                   dict(exit_rule="BarsHeld >= 6"), dict(exit_stop="fill_price * 0.5",
                                                                         exit_limit="fill_price * 2"),
                                   dict(exit_rule="C < FillPrice * 0.5", exit_time="this_close")])
def test_exits_and_formulas_over_a_held_gap_match_python(exits):
    reference, candidate = _strict(_held(**exits), _gapped(((4, 5), (8, 9))), DAILY)
    assert _gap_warnings(candidate)[0][:2] == ("END", 4)


@pytest.mark.parametrize("liquidate", [False, True])
def test_gaps_on_two_symbols_warn_once_each_while_held(liquidate):
    build = lambda: [AdvancedStrategy(name="H", side="long", entry_setup="BarNum == 2", exit_rule="False",
                                      qty_type="shares", quantity=5., symbols=["END", "CTRL"])]
    _, candidate = _strict(build, _gapped(((3, 3), (7, 8)), ctrl_gaps=((4, 5), (10, 10))),
                           dict(DAILY, liquidate_on_end=liquidate))
    assert [w[:2] for w in _gap_warnings(candidate)] == [("END", 3), ("CTRL", 4), ("END", 7), ("CTRL", 10)]


def test_a_gap_nobody_holds_or_a_tracker_holds_does_not_warn():
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="BarNum == 2", exit_rule="False",
                                      qty_type="shares", quantity=5., symbols=["END"], is_tracker=True),
                     AdvancedStrategy(name="C", side="long", entry_setup="BarNum == 2", exit_rule="False",
                                      qty_type="shares", quantity=5., symbols=["CTRL"])]
    _, candidate = _strict(build, _gapped(((4, 6),)), DAILY)
    assert not _gap_warnings(candidate)


def test_a_resting_entry_order_waits_over_a_gap():
    build = lambda: [AdvancedStrategy(name="W", side="long", entry_setup="BarNum == 3", entry_limit="C - 1",
                                      exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10., symbols=["END"])]
    _strict(build, _gapped(((4, 6),)), dict(DAILY, entry_order_days=5))
