"""Which cost a stop or limit exit pays, and on which bar a part exit reads its rounding, on every core."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

CORES = [("python", "off"), ("python", "auto"), ("rust_only", "off")]
SLIPS = {"open_slip": "0.01", "close_slip": "0.02", "limit_slip": "0.04", "stop_slip": "0.08", "slippage": "0"}
OPEN, LIMIT, STOP = 0.01, 0.04, 0.08


def _trades(core, bar_core, flat, bars, **fields):
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    dates = pd.bdate_range("2024-01-01", periods=8)
    frame = pd.DataFrame([(date, "A", *bars.get(n, flat), 1e6) for n, date in enumerate(dates, 1)],
                         columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    strategy = AdvancedStrategy(name="s", max_positions=1, quantity=8, qty_type="shares",
                                **{"side": "long", "entry_setup": "BarNum == 2", "exit_rule": "BarNum >= 7", **fields})
    result = run_backtest([strategy], frame, 1e5, {"core": core, "bar_core": bar_core, "liquidate_on_end": False})
    return (result[0] if isinstance(result, list) else result)["trades"]


@pytest.mark.parametrize("core,bar_core", CORES)
@pytest.mark.parametrize("side,open_,entry,exit_,cost", [
    ("long", 100, {"entry_stop": "105"}, {"exit_stop": "100"}, STOP),
    ("short", 100, {"entry_stop": "95"}, {"exit_stop": "100"}, STOP),
    ("long", 100, {"entry_limit": "95"}, {"exit_limit": "100"}, LIMIT),
    ("short", 100, {"entry_limit": "105"}, {"exit_limit": "100"}, LIMIT),
])
def test_an_exit_after_an_entry_inside_the_bar_is_no_fill_at_the_open(core, bar_core, side, open_, entry, exit_, cost):
    """Open 100, buy stop 105, protective stop 100: the open is past when the position begins, so the stop pays StopSlip."""
    (trade,) = _trades(core, bar_core, (100, 100.5, 99.5, 100), {3: (open_, 106, 94, 100)}, side=side, **entry, **exit_, **SLIPS)
    sign = 1 if side == "long" else -1
    assert trade["entry_date"] == trade["exit_date"] == 2 and trade["raw_exit_price"] == 100
    assert sign * (trade["raw_exit_price"] - trade["exit_price"]) == pytest.approx(cost)


@pytest.mark.parametrize("core,bar_core", CORES)
@pytest.mark.parametrize("price", [9.79, 9.75, 9.21])  # 9.75 is stored exactly, 9.79 below and 9.21 above its value
def test_a_bar_that_opens_exactly_at_the_level_costs_the_same_at_every_cent(core, bar_core, price):
    low, high = (9.0, 9.1, 8.9, 9.0), (10.0, 10.1, 9.9, 10.0)
    for side, flat, exit_, cost in (("long", low, "exit_limit", LIMIT), ("long", high, "exit_stop", OPEN),
                                    ("short", low, "exit_stop", STOP), ("short", high, "exit_limit", OPEN)):
        (trade,) = _trades(core, bar_core, flat, {5: (price, price + .2, price - .1, price)}, side=side,
                           entry_time="next_open", **{exit_: str(price)}, **SLIPS)
        sign = 1 if side == "long" else -1
        assert trade["exit_date"] == 4
        assert sign * (trade["raw_exit_price"] - trade["exit_price"]) == pytest.approx(cost), (side, exit_)


@pytest.mark.parametrize("core,bar_core", CORES)
@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("exit_time", ["intraday", "next_open"])
def test_a_part_exit_reads_its_rounding_on_the_bar_before_it_fills(core, bar_core, entry_time, exit_time):
    """Hold 8, sell half: with lots of ten on the bar before the fill nothing is sold, whatever the fill bar says.
    An entry reads its setup bar, so the order never sees the close of the bar it fills on."""
    flat, fills = (100, 100.5, 99.5, 100), 5 if exit_time == "intraday" else 6
    for tens in (fills - 1, fills):
        for kind, level, bar in (("limit", "105", (100, 106, 99, 105.5)), ("stop", "95", (100, 101, 94, 94.5))):
            trades = _trades(core, bar_core, flat, {5: bar}, entry_time=entry_time, qty_round=f"if(BarNum == {tens}, 10, 1)",
                             **{f"exit_{kind}": level, f"exit_{kind}_qty": "0.5", f"exit_{kind}_time": exit_time})
            assert [t["exit_kind"] for t in trades if t["exit_date"] == fills - 1] == ([] if tens < fills else [kind])


@pytest.mark.parametrize("core,bar_core", CORES)
def test_the_close_of_the_fill_bar_does_not_decide_a_part_exit(core, bar_core):
    for entry_time in ("next_open", "this_close"):
        sold = [[(t["exit_kind"], t["shares"]) for t in _trades(
            core, bar_core, (100, 100.5, 99.5, 100), {5: (100, 106, 99, close)}, entry_time=entry_time, exit_limit="105",
            exit_limit_qty="0.5", qty_round="if(C > 100, 10, 1)")][0] for close in (101, 99.5)]
        assert sold == [("limit", 4), ("limit", 4)]


@pytest.mark.parametrize("core,bar_core", CORES[:2])  # the Rust core refuses a slip formula that reads market data
@pytest.mark.parametrize("fields,bar,entry_reads,exit_reads", [
    ({"exit_stop": "95"}, {5: (100, 100.5, 94, 96)}, 2, 4), ({"exit_limit": "105"}, {5: (100, 106, 99, 104)}, 2, 4),
    ({"exit_stop": "95"}, {5: (94, 96, 93, 95)}, 2, 4), ({"exit_limit": "105"}, {5: (105, 106, 99, 104)}, 2, 4),
    ({"entry_stop": "105", "exit_stop": "100", "entry_time": None}, {3: (100, 106, 99, 99)}, 2, 2),
    ({"entry_time": "this_close", "exit_stop": "95"}, {5: (100, 100.5, 94, 96)}, 2, 4),
    ({"exit_rule": "BarNum == 5"}, {}, 2, 5), ({"exit_rule": "BarNum == 5", "exit_time": "this_close"}, {}, 2, 5),
])
def test_a_cost_formula_reads_the_last_bar_known_at_the_fill(core, bar_core, fields, bar, entry_reads, exit_reads):
    """RealTest's rule: the bar before for every fill at the open or inside the bar, the bar itself for a close fill."""
    flat = (100, 100.5, 99.5, 100)
    frame = pd.DataFrame([(date, "A", *bar.get(n, flat), 100.0 * n) for n, date in enumerate(pd.bdate_range("2024-01-01", periods=8), 1)],
                         columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    strategy = AdvancedStrategy(**{"name": "s", "side": "long", "entry_setup": "BarNum == 2", "entry_time": "next_open",
                                   "exit_rule": "0", "quantity": 8, "qty_type": "shares", "max_positions": 1, "slippage": "0",
                                   **{f"{kind}_slip": "0.0001 * V" for kind in ("open", "close", "limit", "stop")}, **fields})
    result = run_backtest([strategy], frame, 1e5, {"core": core, "bar_core": bar_core, "liquidate_on_end": False})
    (trade,) = (result[0] if isinstance(result, list) else result)["trades"]
    assert [round(100 * (trade["entry_price"] - trade["raw_entry_price"]), 6),
            round(100 * (trade["raw_exit_price"] - trade["exit_price"]), 6)] == [entry_reads, exit_reads]
