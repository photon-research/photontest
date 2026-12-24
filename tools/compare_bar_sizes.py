"""Both engines on data finer than the test: equal trades, or a refusal of the Rust core with its reason.

Every data size x every coarser test size x strategy sizes (none, the test's, coarser) x stock hours and around the clock x
three kinds of orders, and named Sessions, a day boundary, Data items and timeframe Externs beside them.

    python tools/compare_bar_sizes.py            # everything, one process, 15 minutes on a quiet machine
    python tools/compare_bar_sizes.py 5m 1h      # these data sizes only

It prints every case that is not equal, then the counts, and exits with 1 when trades differ.
"""
from __future__ import annotations

import collections
from dataclasses import replace
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photontest import AdvancedStrategy, run_backtest  # noqa: E402

MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080}
DAYS = {"stock hours": {"1m": 6, "5m": 16, "30m": 30, "1h": 30}, "around the clock": {"1m": 5, "5m": 10, "30m": 24, "1h": 30}}
ORDERS = {
    "next open": dict(entry_setup="C > C[1]", entry_time="next_open", exit_rule="C < C[1]", exit_time="next_open"),
    "this close": dict(entry_setup="C < C[1]", entry_time="this_close", exit_rule="C > C[1]", exit_time="this_close"),
    "limit and stop": dict(entry_setup="C > MA(C, 2)", entry_time="intraday", entry_limit="C * 0.998", exit_rule="C < C[1]",
                           exit_time="next_open", exit_stop="FillPrice * 0.98"),
}


def bars(size: str, hours: str) -> pd.DataFrame:
    """Two symbols; every bar stamped with its end. The last hourly bar of a stock day, 15:30 to 16:00, is half as long."""
    rng, last, rows = np.random.default_rng(11), {"AAA": 100.0, "BBB": 50.0}, []
    stock = hours == "stock hours"
    for day in pd.date_range("2025-01-06", periods=DAYS[hours][size], freq="B" if stock else "D"):
        first, end = (570, 960) if stock else (0, 1440)
        for minute in (min(start + MINUTES[size], end) for start in range(first, end, MINUTES[size])):
            for symbol in last:
                open_ = last[symbol] * (1 + rng.normal(0, 0.0005))
                close = last[symbol] = open_ * (1 + rng.normal(0, 0.004))
                rows.append((day + pd.Timedelta(minutes=minute), symbol, open_, max(open_, close) * 1.001, min(open_, close) * 0.999, close,
                             1000.0))
    frame = pd.DataFrame(rows, columns=["date", "symbol", *"OHLCV"]).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe=size, bar_label="end")
    return frame


def trades(strategies, frame, options):
    try:
        results = run_backtest(strategies, frame, 100_000.0, options)
    except Exception as exc:  # noqa: BLE001 - the refusal is the answer
        return f"{type(exc).__name__}: {exc}"
    results = results if isinstance(results, list) else [results]
    return [(result.get("strategy_name"), trade["symbol"], str(trade.get("entry_timestamp") or trade.get("entry_date")),
             round(trade["entry_price"], 4), str(trade.get("exit_timestamp") or trade.get("exit_date")), round(trade["exit_price"], 4))
            for result in results if result.get("strategy_name") != "PORTFOLIO" for trade in result["trades"]]


def strategy(name="S", clock=None, orders="next open", quantity=0.4, **more):
    return AdvancedStrategy(name=name, side="long", qty_type="percent", quantity=quantity, max_positions=2, decision_timeframe=clock,
                            **{**ORDERS[orders], **more})


def cases(size: str, hours: str):
    """(name, strategies, options) of every case on one data file."""
    for test in ("5m", "15m", "30m", "1h", "4h", "1d", "1w"):
        if MINUTES[test] <= MINUTES[size]:
            continue
        for clock in [None, *(other for other in MINUTES if MINUTES[other] >= MINUTES[test])]:
            for orders in ORDERS:
                yield f"test {test}, strategy {clock or 'none'}, {orders}", strategy(clock=clock, orders=orders), {"timeframe": test}
        if test not in {"1h", "1d"}:
            continue
        # The window ends with the bars: a last period that never has one is the known bug Session-Empty-End-1.
        window = "10:00 - 16:00" if hours != "stock hours" else "09:30 - 16:00"
        data = {"data_definitions": {"DC": {"expression": "C[1]", "bar_size": "1d"}}}
        own_data = {"data_definitions": {"DC": {"expression": "C[1]", "bar_size": "1d", "session": "day"}}}
        reads = {"a Data item": (dict(entry_setup="C > DC", exit_rule="C < DC"), data),
                 "an Extern": (dict(entry_setup="C > Extern(~Daily, C[1])", exit_rule="C < Extern(~Daily, C[1])"), {}),
                 "daily_setup": (dict(daily_setup="C > C[1]"), {})}
        session, boundary = {"sessions": {"day": window}}, {"session_boundary_time": "17:00"}
        for clock in dict.fromkeys((None, test, "1d")):
            own, other = strategy("A", clock, quantity=0.2), strategy("B", "1d", quantity=0.2)
            named = replace(own, session="day")
            label = f"test {test}, strategy {clock or 'none'}"
            yield f"{label}, beside a Daily one", [own, other], {"timeframe": test}
            yield f"{label}, named Session", named, {"timeframe": test, **session}
            yield f"{label}, named Session beside a Daily one without", [named, other], {"timeframe": test, **session}
            yield (f"{label}, named Session reads its own Data item", replace(named, **reads["a Data item"][0]),
                   {"timeframe": test, **session, **own_data})
            for what, (fields, options) in reads.items():
                yield f"{label}, reads {what}", replace(own, **fields), {"timeframe": test, **options}
                yield f"{label}, named Session reads {what}", replace(named, **fields), {"timeframe": test, **session, **options}
                if hours == "around the clock":
                    yield f"{label}, 17:00 boundary, reads {what}", replace(own, **fields), {"timeframe": test, **boundary, **options}
            if hours == "around the clock":
                yield f"{label}, 17:00 boundary", own, {"timeframe": test, **boundary}


def main(sizes) -> int:
    warnings.simplefilter("ignore")
    count = collections.Counter()
    for size in sizes or ("1m", "5m", "30m", "1h"):
        for hours in DAYS:
            frame = bars(size, hours)
            for name, strategies, options in cases(size, hours):
                options = {"time_index_guard": "off", "liquidate_on_end": True, **({} if hours == "stock hours" else {"market": "crypto"}),
                           **options}
                rust = trades(strategies, frame, {**options, "core": "rust_only"})
                python = trades(strategies, frame, {**options, "core": "python", "bar_core": "off"})
                if isinstance(rust, str):
                    verdict = "both refuse" if isinstance(python, str) else "Rust refuses"
                else:
                    verdict = "equal" if rust == python else "DIFFERENT"
                count[verdict] += 1
                if verdict != "equal":
                    print(f"{verdict:13}{size} data, {hours}, {name}: ", *(f"{len(found)} trades" if isinstance(found, list) else found[:230]
                                                                       for found in (rust, python)), sep=" | ", flush=True)
    print(dict(count))
    return int(bool(count["DIFFERENT"]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
