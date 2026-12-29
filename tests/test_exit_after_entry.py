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
@pytest.mark.parametrize("entry", ["market", "limit", "stop"])
def test_on_the_day_of_the_buy_a_stop_and_a_target_count_from_the_price_paid(entry, short, rules, engine):
    """The close before is 100, the open 98 (short: 102). The limit at 99 and the stop at 97 fill at the open too."""
    price = {"limit": dict(entry_limit=_pair("C - 1", "C + 1")), "stop": dict(entry_stop=_pair("C - 3", "C + 3"))}.get(entry, dict(entry_time="next_open"))
    setup = dict(entry_setup="C == 100 and BarNum == 2")
    for kind, leg, paid in (("stop", EXITS["stop"][0], (93.1, 107.1)), ("limit", dict(exit_limit=_pair("FillPrice * 1.04", "FillPrice * 0.96")), (101.92, 97.92))):
        (trade,) = _trades(engine, rules, short, _frame(short), **_fields(short, setup, price, leg))
        assert trade[:2] == (2, 2) and trade[2:] == (102. if short else 98., pytest.approx(paid[short], abs=1e-4), kind, 10)
        costly = _trades(engine, rules, short, _frame(short), options={"slippage_bps": 10.}, **_fields(short, setup, price, leg))
        assert costly[0][3] == pytest.approx(paid[short] * (0.999 if short else 1.001), abs=0.011)  # the price paid counts its slippage


@pytest.mark.parametrize("engine", list(ENGINES))
def test_a_daily_rule_on_hourly_bars_counts_its_first_day_from_the_price_paid(engine):
    """Bought at the open of 96 plus 1 % slippage = 96.96: the stop stands at 92.112 from that day on, not at 91.2."""
    hours = [(100, 100)] * 28 + [(96, 96)] * 3 + [(96, 92)] + [(96, 96)] * 17  # (open, low); day 5 gaps down, its fourth hour falls to 92
    index = pd.DatetimeIndex([stamp for day in DAYS[:7] for stamp in pd.date_range(day + pd.Timedelta("9.5h"), periods=7, freq="h")], name="date")
    frame = pd.DataFrame([(o, o, low, o, 1000.) for o, low in hours], columns=list("OHLCV"), index=index).assign(symbol="AAA").set_index("symbol", append=True)
    frame.attrs.update(timeframe="1h", bar_label="start")
    options = {"timeframe": "1h", "bar_label": "start", "bars_per_session": 7, "slippage_bps": 100.}
    (first, *_) = _trades(engine, "default", False, frame, options, entry_setup="BarNum == 4", decision_timeframe="1d", entry_time="next_open",
                          exit_stop="FillPrice * 0.95")
    assert first[:5] == (28, 31, 96., pytest.approx(92.112, abs=0.011), "stop")


@pytest.mark.parametrize("engine", list(ENGINES))
def test_a_trailing_stop_after_a_gap_starts_at_the_price_paid_and_keeps_that_level(engine):
    """96.96 paid, so 92.112. From the close before it was 95: never lowered again, and the low of 95.5, then 94, sold it."""
    bars = [*QUIET[:2], (96, 97, 95.5, 96), (96, 96.5, 94, 96), (96, 96.5, 91, 92), *[(92, 92.5, 91.5, 92)] * 3]
    (trade,) = _trades(engine, "default", False, _frame(False, bars), {"slippage_bps": 100.}, entry_setup="C == 100 and BarNum == 2", entry_time="next_open",
                       exit_stop="Max(PrevExitStop, FillPrice * 0.95)")
    assert trade[:5] == (2, 4, 96., pytest.approx(92.112, abs=0.011), "stop")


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
