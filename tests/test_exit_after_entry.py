"""An exit uses only prices from after the fill of its entry: a position bought at the close is not sold at that bar's earlier low."""
from __future__ import annotations

import warnings

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")
ENGINES = {"python": {"core": "python", "bar_core": "off"}, "kernel": {"core": "python", "bar_core": "auto"}, "rust": {"core": "rust_only"}}
RULES = {"default": {}, "realtest": {"selector_mode": "realtest", "allocator_mode": "realtest"}}
DAYS = pd.bdate_range("2024-03-04", periods=8, name="date")
# The entry day opens at 98, falls to 90, rises to 103 and closes at 102; afterwards nothing trades outside 101.5 to 102.5.
QUIET = [(100, 100.5, 99.5, 100)] * 2 + [(98, 103, 90, 102)] + [(102, 102.5, 101.5, 102)] * 5
LATER = {4: (102, 103.5, 95, 102)}  # a day whose range reaches every level


def _frame(short, bars=QUIET, later=()):
    bars = [dict(later).get(row, bar) for row, bar in enumerate(bars)]
    if short:  # the mirror image around 100
        bars = [(200 - o, 200 - low, 200 - high, 200 - c) for o, high, low, c in bars]
    return pd.DataFrame(bars, columns=list("OHLC"), index=DAYS).assign(V=1e6, symbol="AAA").set_index("symbol", append=True)


def _strategy(short, **fields):
    price = "98" if short else "102"
    return AdvancedStrategy(**{**dict(name="S", side="short" if short else "long", entry_setup=f"C == {price} and C[1] == 100", exit_rule="False",
                                      qty_type="shares", quantity=10, max_positions=1), **fields})


def _trades(engine, rules, short, frame, options=None, **fields):
    """[(entry row, exit row, entry price, exit price, exit kind, shares)]"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(_strategy(short, **fields), frame, 100_000.,
                              {**ENGINES[engine], **RULES[rules], "liquidate_on_end": False, **(options or {})})
    return [(int(t["entry_date"]), int(t["exit_date"]), round(t["raw_entry_price"], 6), round(t["raw_exit_price"], 6), t["exit_kind"], t["shares"])
            for t in result["trades"]]


def _pair(long, short):
    return lambda is_short: short if is_short else long


ENTRIES = {  # each fills at the entry day's close
    "this_close": dict(entry_time="this_close"),
    "next_close": dict(entry_time="next_close", entry_setup="C == 100 and BarNum == 2"),
    "market at the close": dict(entry_setup="C == 100 and BarNum == 2", options={"price_on_market": "close"}),
    "limit at the close": dict(entry_time="this_close", entry_limit=_pair("C + 1", "C - 1")),
}
#: exit -> (its fields, the row and price it leaves at once LATER's day has come, None: at no price of that day)
EXITS = {
    "stop": (dict(exit_stop=_pair("FillPrice * 0.95", "FillPrice * 1.05")), (4, _pair(96.9, 102.9), 10)),
    "target": (dict(exit_limit=_pair("FillPrice * 1.006", "FillPrice * 0.994")), (4, _pair(102.612, 97.412), 10)),
    "half of it": (dict(exit_stop=_pair("FillPrice * 0.95", "FillPrice * 1.05"), exit_stop_qty="0.5"), (4, _pair(96.9, 102.9), 5)),
    "trailing stop": (dict(exit_stop=_pair("high_since_entry - 1.2", "low_since_entry + 1.2")), (4, _pair(101.3, 98.7), 10)),
    "rule on the extreme": (dict(exit_rule=_pair("high_since_entry > 102.9", "low_since_entry < 97.1"), exit_time="next_open"),
                            (5, _pair(102., 98.), 10)),
    "rule on mae and mfe": (dict(exit_rule="mae < -0.02 or mfe > 0.008", exit_time="next_open"), (5, _pair(102., 98.), 10)),
}


def _fields(short, *parts):
    merged = {key: value for part in parts for key, value in part.items()}
    return {key: value(short) if callable(value) else value for key, value in merged.items()}


@pytest.mark.parametrize("engine", list(ENGINES))
@pytest.mark.parametrize("rules", list(RULES))
@pytest.mark.parametrize("short", [False, True], ids=["long", "short"])
@pytest.mark.parametrize("exit_", list(EXITS))
@pytest.mark.parametrize("entry", list(ENTRIES))
def test_a_close_entry_leaves_only_at_what_trades_after_it(entry, exit_, short, rules, engine):
    if rules == "realtest" and entry == "market at the close":
        pytest.skip("RealTest's rules fill this market order at the open")
    if engine == "rust" and rules == "default" and entry in ("next_close", "limit at the close"):
        pytest.skip("the Rust core refuses this entry by name under the default rules")
    exit_fields, (row, price, shares) = EXITS[exit_]
    fields = _fields(short, ENTRIES[entry], exit_fields)
    options = fields.pop("options", None)
    assert _trades(engine, rules, short, _frame(short), options, **fields) == []
    (first, *_) = _trades(engine, rules, short, _frame(short, later=LATER), options, **fields)  # from the next bar on it works
    filled = 98. if short else 102.
    assert (first[0], first[1], first[2], first[5]) == (2, row, filled, shares)
    assert first[3] == pytest.approx(price(short), abs=0.11 if exit_ == "trailing stop" else 1e-4)


@pytest.mark.parametrize("engine", list(ENGINES))
@pytest.mark.parametrize("rules", list(RULES))
@pytest.mark.parametrize("short", [False, True], ids=["long", "short"])
def test_an_open_entry_may_still_leave_on_its_own_bar(short, rules, engine):
    fields = _fields(short, dict(entry_time="next_open", entry_setup="C == 100 and BarNum == 2"), EXITS["stop"][0])
    # its level is set before the bar opens, from the order's price: the close before, 100
    assert _trades(engine, rules, short, _frame(short), **fields) == [(2, 2, *((102., 105.) if short else (98., 95.)), "stop", 10)]


@pytest.mark.parametrize("engine", list(ENGINES))
@pytest.mark.parametrize("rules", list(RULES))
def test_a_close_entry_may_leave_by_what_is_decided_at_that_close(rules, engine):
    """A stop judged at the close: the entry's own close is no loss; the next close below it sells."""
    bars = [*QUIET[:3], (102, 102.5, 95, 96), *QUIET[4:]]
    assert _trades(engine, rules, False, _frame(False, bars), entry_time="this_close", exit_stop="FillPrice * 0.95", exit_stop_time="this_close") == [
        (2, 3, 102., 96., "stop", 10)]


@pytest.mark.parametrize("engine", ["python", "rust"])
@pytest.mark.parametrize("rules", list(RULES))
def test_a_saved_book_starts_the_high_and_low_at_the_close_entry(rules, engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        book = emit_next_bar_orders([_strategy(False, entry_time="this_close", exit_stop="high_since_entry - 1.2")], _frame(False).iloc[:3], 100_000.,
                                    {**ENGINES[engine], **RULES[rules]})
    (position,) = book.basis["seed"]["positions"]
    assert (position["lifecycle"]["high_since_entry"], position["lifecycle"]["low_since_entry"]) == (102., 102.)
    (order,) = [row for row in book.orders.to_dict("records") if row["action"] == "exit"]
    assert order["stop_price"] == pytest.approx(100.8)
