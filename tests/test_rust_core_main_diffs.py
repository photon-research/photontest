"""Rust == Python on two shapes the corpus probe of 2026-11-27 found different on main.

A: an AllowMissingBar order carried past a malformed row whose own setup is true (mode/leverage/series/... seed 0).
B: a ThisClose order dropped by a non-finite EntryScore keeps its slot in the re-entry pass (subset_a seed 2).
Plus the three cases of the Codex review of the first fix: the dropped cell is charged once against a StatsGroup, a
runtime EntrySetup refuses by name, and a scheduled-clock run keeps the carried order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")

_RT = {"timeframe": "1d", "liquidate_on_end": True, "selector_mode": "realtest", "allocator_mode": "realtest",
       "rt_selection_mode": "turns"}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _both(strategies, frame, options):
    reference = run_backtest(strategies, frame, 100_000.0, {**options, "core": "python"})
    candidate = run_backtest(strategies, frame, 100_000.0, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    assert all(row.get("core_path") != "rust" for row in _rows(reference))
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return candidate


def _trades(result, name):
    return [(t["symbol"], int(t["entry_date"]), round(float(t["entry_price"]), 4))
            for row in _rows(result) if row.get("strategy_name") == name for t in row["trades"]]


def _frame(rows):
    dates = pd.bdate_range("2024-01-02", periods=max(i for _, i, _ in rows) + 1)
    data = [{"date": dates[i], "symbol": symbol, **values} for symbol, i, values in rows]
    return pd.DataFrame(data).set_index(["date", "symbol"]).sort_index()


def test_a_malformed_row_with_its_own_setup_supersedes_a_carried_allow_missing_bar_order():
    # Setups on rows 3 and 4; row 4 has no high (malformed under warn), so row 3's stop (its high, 101) carries to
    # row 5. Row 4 decides as well (its close is real): its stop reads the missing high, so it places no order, and
    # row 3's order is gone ([PY] carry_from_malformed_setup). The core used to fill row 3's order on row 5 too.
    rows = []
    for i in range(8):
        high = np.nan if i == 4 else (103.0 if i == 5 else 101.0)
        rows.append(("A", i, {"O": 100.0, "H": high, "L": 99.0, "C": 100.0, "V": 1e6, "sig": float(i in (3, 4))}))
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="sig > 0", entry_stop="H", exit_rule="False",
                                allow_missing_bar=True, qty_type="shares", quantity=10.0, max_positions=1)
    result = _both([strategy], _frame(rows), {**_RT, "data_validation_mode": "warn"})
    assert _trades(result, "s") == []


def test_b_a_this_close_order_dropped_by_entry_score_keeps_its_slot_in_the_re_entry_pass():
    # x takes A (higher score) on row 5, whose EntryScore is NaN: no order, and B is refused by MaxPositions. y's
    # stop exits B intrabar on row 5, so the re-entry pass runs with B fillable; there A takes x's slot again and is
    # dropped again ([PY] SEL-3). The core skipped A there and gave B the slot: an entry the main pass refused.
    rows = []
    for symbol in ("A", "B"):
        for i in range(8):
            rows.append((symbol, i, {"O": 100.0, "H": 101.0, "L": 90.0 if (symbol, i) == ("B", 5) else 99.0,
                                     "C": 100.0, "V": 1e6, "ysig": float((symbol, i) == ("B", 1)),
                                     "xsig": float(i == 5), "xscore": 2.0 if symbol == "A" else 1.0,
                                     "esflag": np.nan if (symbol, i) == ("A", 5) else 1.0}))
    y = AdvancedStrategy(name="y", side="long", entry_setup="ysig > 0", exit_rule="False", entry_time="next_open",
                         exit_stop="FillPrice * 0.95", qty_type="shares", quantity=10.0, max_positions=1)
    x = AdvancedStrategy(name="x", side="long", entry_setup="xsig > 0", setup_score="xscore", entry_score="esflag",
                         exit_rule="False", entry_time="this_close", qty_type="shares", quantity=10.0, max_positions=1)
    result = _both([y, x], _frame(rows), _RT)
    assert _trades(result, "x") == []
    assert _trades(result, "y") == [("B", 2, 100.0)]


_ONE_CHARGE = {"stats_groups": {"g": {"strategies": ["x"], "max_new_positions": 2}}}


@pytest.mark.parametrize("caps,x_trades", [(_ONE_CHARGE, [("B", 5, 100.0)]), ({"max_long_invested": 1500.0}, [])],
                         ids=["stats_group_max_new_positions", "max_long_invested"])
@pytest.mark.parametrize("entry_time", ["this_close", "next_close"])
def test_b_a_dropped_close_cell_holds_its_slot_charge_and_reservation_in_the_re_entry_pass(entry_time, caps, x_trades):
    # Codex review 1: x (MaxPositions 2) ranks A first, whose EntryScore is NaN; y's short on B blocks x's long on B
    # in the main pass and stops out intrabar on row 5. In the re-entry pass A keeps its slot, its one StatsGroup
    # charge (B fills; the first fix charged A again and refused B) and its $1,000 money-cap reservation (with
    # MaxLongInvested 1500 B's $1,000 is refused; the second fix kept the slot without the reservation and filled B).
    shift = int(entry_time == "next_close")
    rows = []
    for symbol in ("A", "B"):
        for i in range(8):
            rows.append((symbol, i, {"O": 100.0, "H": 110.0 if (symbol, i) == ("B", 5) else 101.0, "L": 99.0,
                                     "C": 100.0, "V": 1e6, "ysig": float((symbol, i) == ("B", 1)),
                                     "xsig": float(i == 5 - shift), "xscore": 2.0 if symbol == "A" else 1.0,
                                     "esflag": np.nan if (symbol, i) == ("A", 5 - shift) else 1.0}))
    y = AdvancedStrategy(name="y", side="short", entry_setup="ysig > 0", exit_rule="False", entry_time="next_open",
                         exit_stop="FillPrice * 1.05", qty_type="shares", quantity=10.0, max_positions=1)
    x = AdvancedStrategy(name="x", side="long", entry_setup="xsig > 0", setup_score="xscore", entry_score="esflag",
                         exit_rule="False", entry_time=entry_time, qty_type="shares", quantity=10.0, max_positions=2)
    result = _both([y, x], _frame(rows), {**_RT, **caps})
    assert _trades(result, "y") == [("B", 2, 100.0)]
    assert _trades(result, "x") == x_trades


@pytest.mark.parametrize("row4", [0.0, np.nan, 1.0])
def test_a_a_runtime_entry_setup_carried_past_a_malformed_row_refuses_by_name(row4):
    # Codex review 2: Python decides a malformed row of a runtime setup on its static stand-in (here sig), which the
    # core does not have; it read the runtime placeholder 1.0 and dropped row 3's carried order. It refuses instead.
    rows = [("A", i, {"O": 100.0, "H": np.nan if i == 4 else 101.0, "L": 99.0, "C": 100.0, "V": 1e6,
                      "sig": 1.0 if i == 3 else (row4 if i == 4 else 0.0)}) for i in range(8)]
    strategy = AdvancedStrategy(name="s", side="long", entry_time="next_open", exit_rule="False",
                                entry_setup="sig & (Combined(PositionSum(Side * FillFraction)) == 0)",
                                allow_missing_bar=True, qty_type="shares", quantity=10.0, max_positions=1)
    options = {**_RT, "data_validation_mode": "warn"}
    with pytest.raises(RustFallbackRefused, match="AllowMissingBar entry carried past a malformed row with a runtime "
                                                   "EntrySetup"):
        run_backtest([strategy], _frame(rows), 100_000.0, {**options, "core": "rust_only"})
    reference = run_backtest([strategy], _frame(rows), 100_000.0, {**options, "core": "python"})
    assert _trades(reference, "s") == [("A", 5, 100.0)]


def test_a_a_runtime_entry_setup_whose_static_prefix_cannot_carry_runs_on_rust():
    # Codex fix check 2: sig is 0 on rows 3 and 4 (row 4 malformed), so the static prefix rules out a carry from row 3
    # and nothing is refused; row 6's setup enters on row 7 on both engines.
    rows = [("A", i, {"O": 100.0, "H": np.nan if i == 4 else 101.0, "L": 99.0, "C": 100.0, "V": 1e6,
                      "sig": float(i == 6)}) for i in range(10)]
    strategy = AdvancedStrategy(name="s", side="long", entry_time="next_open", exit_rule="False",
                                entry_setup="sig & (Combined(PositionSum(Side * FillFraction)) == 0)",
                                allow_missing_bar=True, qty_type="shares", quantity=10.0, max_positions=1)
    result = _both([strategy], _frame(rows), {**_RT, "data_validation_mode": "warn"})
    assert _trades(result, "s") == [("A", 7, 100.0)]


@pytest.mark.parametrize("row4,stop", [(1.0, "H"), (2.0, "100 + sig")], ids=["supersede", "competing_source"])
def test_a_a_scheduled_clock_run_keeps_the_carried_allow_missing_bar_order(row4, stop):
    # Codex review 3: beside a 4h strategy every strategy is on the scheduled clock path, where a malformed row is no
    # decision ([PY] order_timing: decisions need a bar there): it neither supersedes row 3's carried order (the first
    # fix cancelled it) nor competes with it as a source (fix check 3: row 4, scored 2, filled at 102). Row 3's stop
    # (101) fills on row 5.
    dates = pd.date_range("2024-01-02 00:00", periods=16, freq="1h")
    frame = pd.DataFrame([{"date": dates[i], "symbol": "A", "O": 100.0,
                           "H": np.nan if i == 4 else (103.0 if i == 5 else 101.0), "L": 99.0, "C": 100.0,
                           "V": 1e6, "sig": {3: 1.0, 4: row4}.get(i, 0.0)} for i in range(16)]).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1h", bar_label="start")
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="sig > 0", setup_score="sig", entry_stop=stop,
                                exit_rule="False", allow_missing_bar=True, qty_type="shares", quantity=10.0,
                                max_positions=1)
    h4 = AdvancedStrategy(name="h4", side="long", decision_timeframe="4h", entry_setup="False", exit_rule="False",
                          qty_type="shares", quantity=10.0, max_positions=1)
    result = _both([strategy, h4], frame, {**_RT, "timeframe": "1h", "data_validation_mode": "warn"})
    assert _trades(result, "s") == [("A", 5, 101.0)]
