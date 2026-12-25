"""Exits on the bar of a limit or stop entry, on every core.

One rule: an exit counts when the bar reached its level after the entry, for certain when the order was moving towards
it (a limit entry's stop, a stop entry's target) or when the bar closes at or beyond it, else as Ambiguity says; when
both count, the one the order was moving towards came first. An entry filled at the open holds the whole bar. The old
rule kept a position whose stop the bar had traded through: a limit entry on a falling bar with the target in reach.

The table is RealTest's (98 bars, 2026-12-22): Long entry 100, stop 97, target 103; the results under Ambiguity Default,
Neither, Stop, Target: S stop, L target, - held. Short is the mirror. PhotonTest differs at the two marked bars, where
RealTest lets the bar's open or high from before the entry decide.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

CORES = [("python", "off"), ("python", "auto"), ("rust_only", "off")]
MODES = ("default", "neither", "stop", "target")
LIMIT = {
    "both rising": (101, 104, 96, 102, "SSSL"), "both falling": (101, 104, 96, 99, "SSSL"),
    "both doji": (101, 104, 96, 101, "SSSL"), "both, open past the target, rising": (103.5, 105, 96, 104, "S-SL"),
    "both, open past the target, falling": (104, 105, 96, 100, "SSSL"),
    "both, close past the target, falling": (105, 106, 96, 104, "S-SL"),  # RealTest L-SL
    "stop rising": (101, 102, 96, 101.5, "SSSS"), "stop falling": (101, 102, 96, 99, "SSSS"),
    "target rising": (101, 104, 99, 102, "L--L"), "target falling": (101, 104, 99, 100.5, "---L"),
    "target doji": (101, 104, 99, 101, "---L"), "target falling, close past it": (105, 106, 99, 104, "LLLL"),
}
STOP = {
    "both rising": (99, 104, 96, 101, "LLSL"), "both falling": (99, 104, 96, 98, "LLSL"),
    "both doji": (99, 104, 96, 99, "SLSL"), "both, open past the stop, rising": (96.5, 104, 95, 100, "LLSL"),
    "both, open past the stop, falling": (96.5, 104, 95, 96, "L-SL"),
    "both, close past the stop, rising": (95, 104, 94, 96, "L-SL"),  # RealTest S-SL
    "target rising": (99, 104, 98, 101, "LLLL"), "target falling": (99, 104, 98, 98.5, "LLLL"),
    "stop rising": (99, 101, 96, 100.5, "--S-"), "stop falling": (99, 101, 96, 98, "S-S-"),
    "stop doji": (99, 101, 96, 99, "S-S-"), "stop rising, close past it": (95, 101, 94, 96, "SSSS"),
}


def _at_open(price):
    return {"open both rising": (price, 104, 96, price + .5, "S-SL"), "open both falling": (price, 104, 96, price - .5, "L-SL"),
            "open both doji": (price, 104, 96, price, "S-SL"), "open target rising": (price, 104, 98, price + .5, "LLLL"),
            "open target falling": (price, 104, 98, price - .5, "LLLL"), "open stop rising": (price, 102, 96, price + .5, "SSSS"),
            "open stop falling": (price, 102, 96, price - .5, "SSSS")}


BARS = {"limit": {**LIMIT, **_at_open(99.0)}, "stop": {**STOP, **_at_open(101.0)}, "market": _at_open(100.0)}


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("core,bar_core", CORES)
def test_an_exit_on_the_entry_bar_counts_when_it_came_after_the_entry(core, bar_core, side):
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    mirror = (lambda p: p) if side == "long" else (lambda p: 200 - p)
    dates = pd.bdate_range("2024-01-01", periods=4)
    for kind, bars in BARS.items():
        rows = []
        for name, (o, h, low, c, _) in bars.items():
            high, low = (h, low) if side == "long" else (low, h)
            for day, date in enumerate(dates):
                bar = (o, high, low, c) if day == 1 else (100, 100, 100, 100)
                rows.append((date, name, *map(mirror, bar), 1e6))
        frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
        entry = {"entry_time": "next_open"} if kind == "market" else {f"entry_{kind}": "100"}
        strategy = AdvancedStrategy(name="s", side=side, entry_setup="BarNum == 1", exit_rule="0", quantity=1,
                                    qty_type="shares", exit_stop=str(mirror(97)), exit_limit=str(mirror(103)),
                                    max_positions=99, max_setups=99, max_per_turn=99, **entry)
        for k, mode in enumerate(MODES):
            result = run_backtest([strategy], frame, 1e6, {"core": core, "bar_core": bar_core, "ambiguity_mode": mode,
                                                           "liquidate_on_end": False})
            result = result[0] if isinstance(result, list) else result
            got = {t["symbol"]: "S" if t["exit_kind"] == "stop" else "L" for t in result["trades"]}
            assert {name: got.get(name, "-") for name in bars} == {name: row[4][k] for name, row in bars.items()}, (kind, mode)
            prices = {"S": mirror(97), "L": mirror(103)}
            assert all(t["raw_exit_price"] == prices[got[t["symbol"]]] and t["exit_date"] == 1 for t in result["trades"])


def test_the_old_switch_is_accepted_and_changes_nothing():
    """A saved run or a live log may still carry it."""
    from photontest.engine.options import drop_removed_engine_options

    for value in ("blocked", "realtest_bar_path"):
        assert drop_removed_engine_options({"rt_same_bar_entry_exit_policy": value}) == ({}, [])


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("core,bar_core", CORES)
def test_a_level_already_due_at_the_entry_price_comes_first(core, bar_core, side):
    """Buy at 100 inside the bar with a stop at 101, as a trailing stop above a dip buyer's limit: it fires at once, at 100, whatever the
    bar's shape, as for an entry at the open. RealTest takes the target at 103 on the first three bars of the stop entry."""
    mirror = (lambda p: p) if side == "long" else (lambda p: 200 - p)
    dates = pd.bdate_range("2024-01-01", periods=4)
    for kind, exits, bars, expected in (
            ("stop", (101, 103), [(99, 104, 98, 98), (99, 104, 98, 103.5), (99, 104, 98, 102), (99, 104, 98, 99)], "stop"),
            ("limit", (101, 103), [(102, 104, 97, 98), (102, 104, 97, 103.5), (102, 104, 97, 102)], "stop"),
            ("stop", (101, 200), [(99, 104, 98, 103.5)], "stop"),  # the stop alone
            ("limit", (98.5, 99.5), [(102, 104, 97, 98), (102, 104, 97, 103.5)], "limit"),  # a target below the entry
            ("stop", (101, 99.5), [(99, 104, 98, 98)], "stop")):  # both are due
        frame = pd.DataFrame([(date, f"B{n}", *map(mirror, (o, *((h, low) if side == "long" else (low, h)), c) if day == 1 else (o,) * 4), 1e6)
                              for n, (o, h, low, c) in enumerate(bars) for day, date in enumerate(dates)],
                             columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
        strategy = AdvancedStrategy(name="s", side=side, entry_setup="BarNum == 1", exit_rule="0", quantity=1, qty_type="shares",
                                    exit_stop=str(mirror(exits[0])), exit_limit=str(mirror(exits[1])), max_positions=99, max_setups=99,
                                    max_per_turn=99, **{f"entry_{kind}": "100"})
        result = run_backtest([strategy], frame, 1e6, {"core": core, "bar_core": bar_core, "liquidate_on_end": False})
        trades = (result[0] if isinstance(result, list) else result)["trades"]
        assert [(t["exit_kind"], t["raw_exit_price"], t["entry_date"] == t["exit_date"]) for t in trades] == [
            (expected, pytest.approx(100.), True)] * len(bars), (kind, exits)
