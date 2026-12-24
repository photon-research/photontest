"""Live target owners on the Rust core: one owner's failed plan row never stops another, and an owner's
reduce-only decision rows (``target_reduce_only``) never take shared room from a healthy owner.

A live step is a Rust Orders run with step inputs (here ``account_value``, or the broker's ``fill_corrections``
of a rerun). Backtests and Orders runs outside live keep the joint plan failure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.run import run_backtest
from photontest.engine.step_inputs import order_key

pytest.importorskip("photon_rust_core")

DATES = pd.bdate_range("2024-01-02", periods=8)
CAPITAL = 100_000.0


def _frame(**columns):
    """Flat bars at 100 for AAA and BBB; ``columns`` name -> {symbol: value or {row: value}} (NaN elsewhere)."""
    frame = pd.DataFrame(100.0, index=pd.MultiIndex.from_product([DATES, ["AAA", "BBB"]], names=["date", "symbol"]),
                         columns=list("OHLC"))
    frame["V"] = 1e6
    for column, cells in columns.items():
        frame[column] = np.nan
        for symbol, value in cells.items():
            for row, item in (value.items() if isinstance(value, dict) else [(None, value)]):
                frame.loc[(DATES if row is None else DATES[row:], symbol), column] = item
    return frame


def _owner(name, column, unit="shares"):
    return AdvancedStrategy(name=name, position_mode="target", side="long", entry_setup="", exit_rule="",
                            quantity_expr=column, qty_type=unit, entry_time="next_open", exit_time="next_open")


def _orders(sheet):
    return sorted(map(tuple, sheet.orders[["strategy", "symbol", "action", "quantity"]].values.tolist()))


def _plan_warnings(result):
    """(owner, bar) of each runtime/target_plan warning."""
    first = result[0] if isinstance(result, list) else result
    return sorted((item["strategy"], item["bar"]) for item in first.get("engine_warning_details") or ()
                  if item["handler"] == "target_plan")


# --- D: one owner's failed plan row ------------------------------------------------------------


def _failing_pair():
    """a holds 10 AAA, b holds 10 BBB; on the last row a's AAA target is infinite and b exits BBB."""
    frame = _frame(ga={"AAA": {0: 10.0, 7: np.inf}}, gb={"BBB": {0: 10.0, 7: 0.0}})
    return [_owner("a", "ga"), _owner("b", "gb")], frame


@pytest.mark.parametrize("strict", [False, True])
def test_a_live_step_plans_the_other_owner_when_one_owner_fails(strict):
    strategies, frame = _failing_pair()
    sheet = emit_next_bar_orders(strategies, frame, CAPITAL, {
        "core": "rust_only", "liquidate_on_end": False, "strict_exceptions": strict,
        "account_value": {DATES[3]: CAPITAL}})
    assert sheet.result[0]["core_path"] == "rust"
    # b's exit goes; a places nothing and only a is named (the warning stays non-fatal under strict_exceptions)
    assert _orders(sheet) == [("b", "BBB", "exit", 10.0)]
    assert _plan_warnings(sheet.result) == [("a", len(DATES))]
    held = sheet.targets.set_index(["owner", "symbol"])["held"]
    assert held[("a", "AAA")] == 10.0 and held[("b", "BBB")] == 10.0


def test_outside_live_the_owners_fail_together_as_before():
    strategies, frame = _failing_pair()
    options = {"core": "rust_only", "liquidate_on_end": False}
    sheet = emit_next_bar_orders(strategies, frame, CAPITAL, options)
    assert _orders(sheet) == []
    assert _plan_warnings(sheet.result) == [("a", len(DATES)), ("b", len(DATES))]
    # a backtest: the failed row's batch fails for both owners; strict_exceptions still raises
    frame.loc[(DATES[4], "AAA"), "ga"] = np.inf
    frame.loc[(DATES[4], "BBB"), "gb"] = 0.0
    result = run_backtest(strategies, frame.loc[DATES[:7]], CAPITAL, options)
    assert result[0]["core_path"] == "rust"
    assert _plan_warnings(result) == [("a", 5), ("b", 5)]
    with pytest.raises(RuntimeError, match="runtime/target_plan"):
        run_backtest(strategies, frame.loc[DATES[:7]], CAPITAL, dict(options, strict_exceptions=True))


# --- C: reduce-only decision rows -----------------------------------------------------------------

# a holds 20% AAA and asks 40% from row 5; b is flat and asks 80% BBB from row 5; the gross cap is 100%
SHARED = {"core": "rust_only", "liquidate_on_end": False, "exposure_mode": "weight", "max_gross_exposure": 1.0}


def _shared_cap():
    frame = _frame(wa={"AAA": {0: 0.2, 5: 0.4}}, wb={"BBB": {0: 0.0, 5: 0.8}})
    return [_owner("a", "wa", "weight"), _owner("b", "wb", "weight")], frame


@pytest.mark.parametrize("reduce_only", [False, True])
def test_a_reduce_only_owner_takes_no_shared_room_at_the_event(reduce_only):
    strategies, frame = _shared_cap()
    options = dict(SHARED, target_reduce_only={"a": [DATES[5]]}) if reduce_only else SHARED
    sheet = emit_next_bar_orders(strategies, frame.loc[DATES[:6]], CAPITAL, options)
    assert sheet.result[0]["core_path"] == "rust"
    if reduce_only:
        assert _orders(sheet) == [("b", "BBB", "entry", 800.0)]
    else:  # without the flag a's stale increase is planned first and takes 20% of b's room
        assert _orders(sheet) == [("a", "AAA", "entry", 200.0), ("b", "BBB", "entry", 600.0)]


@pytest.mark.parametrize("reduce_only", [False, True])
def test_a_rerun_over_the_reduce_only_row_keeps_the_healthy_owners_fill(reduce_only):
    """The next step reruns row 5's decision with the broker's fills at bar 6 (b bought 800, a nothing): with the
    flag the model keeps b's 800; without it the plan gives a room again and b's model falls to 600 (drift)."""
    strategies, frame = _shared_cap()
    fills = [{"order_key": order_key("b", "BBB", DATES[6], "entry", "buy", "market"), "filled_quantity": 800.0,
              "average_fill_price": 100.0}]
    options = dict(SHARED, fill_corrections=fills)
    if reduce_only:
        options["target_reduce_only"] = {"a": [DATES[5]]}
    sheet = emit_next_bar_orders(strategies, frame.loc[DATES[:7]], CAPITAL, options)
    held = sheet.targets.set_index(["owner", "symbol"])["held"]
    assert (held[("a", "AAA")], held[("b", "BBB")]) == ((200.0, 800.0) if reduce_only else (200.0, 600.0))
    if reduce_only:
        assert _orders(sheet) == []  # row 6 (not reduce-only) asks a's 40% again: the cap is full


@pytest.mark.parametrize(("start", "target", "held"),
                         [(0.2, 0.0, 0.0), (0.2, 0.125, 125.0), (0.2, 0.4, 200.0), (0.2, -0.2, 0.0),
                          (np.nan, 0.3, 0.0)],
                         ids=["exit", "reduce", "no-growth", "reversal-closes-only", "flat-never-opens"])
def test_a_reduce_only_owner_still_exits_and_never_grows(start, target, held):
    frame = _frame(wa={"AAA": {0: start, 5: target}})
    sheet = emit_next_bar_orders([_owner("a", "wa", "weight")], frame.loc[DATES[:7]], CAPITAL,
                                 dict(SHARED, target_reduce_only={"a": [DATES[5]]}))
    assert sheet.targets.set_index(["owner", "symbol"])["held"].get(("a", "AAA"), 0.0) == held


def test_reduce_only_names_a_target_owner_and_a_bar():
    strategies, frame = _shared_cap()
    for bad, message in (({"zz": [DATES[5]]}, "not a target owner"),
                         ({"a": [DATES[5] + pd.Timedelta(hours=1)]}, "not a bar of the data")):
        with pytest.raises(ValueError, match=message):
            emit_next_bar_orders(strategies, frame, CAPITAL, dict(SHARED, target_reduce_only=bad))


def test_a_reduce_only_owners_rejected_increase_gives_its_symbol_no_priority():
    """a (reduce-only) asks 50% AAA, b 80% BBB, c 80% AAA; one 100% gross cap, equal scores (a, b, c in name
    order). a's increase is rejected, so AAA does not come first through it: b's BBB is planned before c's AAA, as
    without a."""
    frame = _frame(wa={"AAA": {5: 0.5}}, wb={"BBB": {5: 0.8}}, wc={"AAA": {5: 0.8}})
    strategies = [_owner("a", "wa", "weight"), _owner("b", "wb", "weight"), _owner("c", "wc", "weight")]
    sheet = emit_next_bar_orders(strategies, frame.loc[DATES[:6]], CAPITAL,
                                 dict(SHARED, target_reduce_only={"a": [DATES[5]]}))
    alone = emit_next_bar_orders(strategies[1:], frame.loc[DATES[:6]], CAPITAL, SHARED)
    assert _orders(sheet) == _orders(alone) == [("b", "BBB", "entry", 800.0), ("c", "AAA", "entry", 200.0)]
