"""Coarse-clock decisions (Daily on hourly bars, Weekly on daily bars) for a symbol lacking
some of the period's bars, loop (bar_core='off') and core
(bar_core='auto').

RealTest 2.0.99.22 (cases and jobs in
docs/plans/core_step_sessions/realtest_settlement_20261002_s7d/FINDINGS.md):
- job 4d94b0d5: a symbol's Daily bar is built from the hourly bars it has (first open,
  highest high, lowest low, last close, summed volume), in setups, quantities and history;
  the decision is taken at the day's end, so a ThisClose entry needs the symbol's bar at the
  day's last time ("no data" otherwise) and NextOpen / NextClose entries fill the next day;
- jobs 1cd7de82 and a222bfd8: a ThisClose or NextClose rule exit fills at the day's end at
  the symbol's last close of that day; a NextClose exit waits for the next day the symbol
  trades; NextOpen entries and exits fill at the symbol's first bar from the next day on;
- job 2ca04cb7: the same for a Weekly bar on daily bars.
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

HOURS = (10, 11, 12)
# 1/8 bars (open, high, low, close, volume)
D8 = {10: (101, 150, 60, 105, 1000), 11: (111, 140, 50, 115, 2000), 12: (121, 145, 55, 125, 4000)}
FLAT = {9: {10: (200, 201), 11: (202, 203), 12: (204, 205)},
        10: {10: (300, 301), 11: (302, 303), 12: (304, 305)}}
# P<digits>: the 1/8 hours present (0 = 10:00)
PARTIAL = {"P" + "".join(str(h - 10) for h in present): {(8, h) for h in HOURS if h not in present}
           for k in (3, 2, 1) for present in combinations(HOURS, k)}


def _hourly_frame(missing: dict[str, set[tuple[int, int]]]) -> pd.DataFrame:
    rows = []
    for day in (6, 7, 8, 9, 10, 13):
        for hour in HOURS:
            for symbol, gaps in missing.items():
                if (day, hour) in gaps:
                    continue
                if day == 8:
                    o, h, lo, c, v = D8[hour]
                elif day in FLAT:
                    o, c = FLAT[day][hour]
                    h, lo, v = max(o, c), min(o, c), 1000
                else:
                    o = h = lo = c = 400 if day > 10 else 100
                    v = 1000
                rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} {hour}:00"), "symbol": symbol,
                             "O": float(o), "H": float(h), "L": float(lo), "C": float(c), "V": float(v)})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _run(strategies, frame, timeframe, bar_core, monkeypatch):
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    result = run_backtest(
        strategies, frame,
        # Hourly days declare their three-bar session (Q6: a later day is not proof).
        options={"timeframe": timeframe, **({"bars_per_session": 3} if timeframe == "1h" else {}),
                 "working_orders_mode": "creation_time",
                 "allocator_mode": "realtest", "selector_mode": "realtest",
                 "rt_source_lifecycle": True, "liquidate_on_end": True, "qty_round_step": 1.0},
        initial_capital=10_000_000.0,
    )
    assert paths == (["core"] if bar_core == "auto" else [None])
    trades = {}
    for item in result:
        if item["strategy_name"] == "PORTFOLIO":
            continue
        for trade in item["trades"]:
            trades[(item["strategy_name"], trade["symbol"])] = trade
    return trades


def _strategy(name, symbols, setup, entry_time, quantity=10, *, bar="1d", **kwargs):
    return AdvancedStrategy(
        name=name, symbols=list(symbols), side="long", decision_timeframe=bar, entry_setup=setup,
        entry_time=entry_time, qty_type="shares", max_positions=100,
        quantity=quantity if isinstance(quantity, int) else 1,
        quantity_expr=None if isinstance(quantity, int) else quantity,
        **{"exit_rule": "False", **kwargs},
    )


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_partial_day_is_a_daily_bar_built_from_the_bars_the_symbol_has(bar_core, monkeypatch) -> None:
    """Job 4d94b0d5: Q* size by the 1/8 Daily bar, Y* by the same bar a day later ([1]);
    SET reads the partial close; TC fills only with the day's last bar; NC and NextOpen fill
    the next day for every symbol; AllowMissingBar False changes none of it (FQC, FTC)."""
    frame = _hourly_frame(PARTIAL)
    fields = (("O", "O"), ("H", "H"), ("L", "L"), ("C", "C"), ("V", "V / 10"))
    strategies = [_strategy(f"Q{f}", PARTIAL, "BarDate == 20250108", "next_open", q) for f, q in fields]
    strategies += [_strategy(f"Y{f}", PARTIAL, "BarDate == 20250109", "next_open",
                             q.replace("V", "V[1]") if f == "V" else f"{q}[1]") for f, q in fields]
    strategies += [
        _strategy("SET", PARTIAL, "BarDate == 20250108 and C > 110", "next_open"),
        _strategy("TC", PARTIAL, "BarDate == 20250108", "this_close"),
        _strategy("NC", PARTIAL, "BarDate == 20250108", "next_close"),
        _strategy("FQC", PARTIAL, "BarDate == 20250108", "next_open", "C", allow_missing_bar=False),
        _strategy("FTC", PARTIAL, "BarDate == 20250108", "this_close", allow_missing_bar=False),
    ]
    trades = _run(strategies, frame, "1h", bar_core, monkeypatch)

    def bar(symbol):
        present = [h for h in HOURS if (8, h) not in PARTIAL[symbol]]
        return {"O": D8[present[0]][0], "H": max(D8[h][1] for h in present),
                "L": min(D8[h][2] for h in present), "C": D8[present[-1]][3],
                "V": sum(D8[h][4] for h in present) / 10}

    for symbol in PARTIAL:
        for field in "OHLCV":
            for prefix, day, price in (("Q", 9, 200.0), ("Y", 10, 300.0)):
                trade = trades[(f"{prefix}{field}", symbol)]
                assert (trade["entry_timestamp"], trade["entry_price"], trade["shares"]) == (
                    pd.Timestamp(f"2025-01-{day:02d} 09:00"), price, bar(symbol)[field]), (prefix, field, symbol)
        assert trades[("FQC", symbol)]["shares"] == bar(symbol)["C"]
        assert (("SET", symbol) in trades) == (bar(symbol)["C"] > 110)
        nc = trades[("NC", symbol)]
        assert (nc["entry_timestamp"], nc["entry_price"]) == (pd.Timestamp("2025-01-09 12:00"), 205.0)
        for name in ("TC", "FTC"):
            if (8, 12) in PARTIAL[symbol]:
                assert (name, symbol) not in trades  # RealTest: Skip, "no data"
            else:
                tc = trades[(name, symbol)]
                assert (tc["entry_timestamp"], tc["entry_price"]) == (pd.Timestamp("2025-01-08 12:00"), 125.0)


# job a222bfd8 (D4) and 1cd7de82 (D2): gaps per symbol and RealTest's exit (bar end, price) per ExitTime
EXIT_GAPS = {
    "E0": set(), "E12": {(9, 12)}, "E11": {(9, 11)}, "E1112": {(9, 11), (9, 12)}, "E10": {(9, 10)},
    "EALL": {(9, h) for h in HOURS}, "EALL12": {(9, h) for h in HOURS} | {(10, 12)},
    "D12": {(8, 12)}, "D1112": {(8, 11), (8, 12)},
    "X1": {(8, 12), (9, 10)}, "X2": {(8, 12)} | {(9, h) for h in HOURS}, "X3": {(8, 10), (9, 10)},
}
EXIT_FILLS = {  # symbol: (ThisClose, NextOpen, NextClose), each (day, hour stamp, price)
    "E0": ((8, 12, 125), (9, 9, 200), (9, 12, 205)),
    "E12": ((8, 12, 125), (9, 9, 200), (9, 12, 203)),
    "E11": ((8, 12, 125), (9, 9, 200), (9, 12, 205)),
    "E1112": ((8, 12, 125), (9, 9, 200), (9, 12, 201)),
    "E10": ((8, 12, 125), (9, 10, 202), (9, 12, 205)),
    "EALL": ((8, 12, 125), (10, 9, 300), (10, 12, 305)),
    "EALL12": ((8, 12, 125), (10, 9, 300), (10, 12, 303)),
    "D12": ((8, 12, 115), (9, 9, 200), (9, 12, 205)),
    "D1112": ((8, 12, 105), (9, 9, 200), (9, 12, 205)),
    "X1": ((8, 12, 115), (9, 10, 202), (9, 12, 205)),
    "X2": ((8, 12, 115), (10, 9, 300), (10, 12, 305)),
    "X3": ((8, 12, 125), (9, 10, 202), (9, 12, 205)),
}
ENTRY_FILLS = {  # symbol: (NextOpen, NextClose or None for "no data") decided on 1/8, job 1cd7de82
    # X1/X3 lack the 1/9 opening bar: RealTest places no NextClose ("no data"); PhotonTest fills
    # at the symbol's 1/9 close, which is still available (Q7, different on purpose).
    "X1": ((9, 10, 202), (9, 12, 205)), "X2": ((10, 9, 300), (10, 12, 305)), "X3": ((9, 10, 202), (9, 12, 205)),
    "D12": ((9, 9, 200), (9, 12, 205)),
}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_daily_exits_fill_at_the_symbol_close_of_the_day_it_trades(bar_core, monkeypatch) -> None:
    """Jobs a222bfd8 and 1cd7de82: positions from 1/6 exit on the 1/8 decision. ThisClose and
    NextClose exits fill at the day's end at the symbol's last close of the day (a NextClose
    waits for the next day it trades); NextOpen exits at its first bar from the next day on.
    XCV exits only where the partial 1/8 close is above 110 (P0: 105 holds)."""
    frame = _hourly_frame(EXIT_GAPS)
    symbols = list(EXIT_GAPS)
    strategies = [
        _strategy(name, symbols, "BarDate == 20250106", "next_open", exit_rule="BarDate == 20250108",
                  exit_time=time)
        for name, time in (("XTC", "this_close"), ("XNO", "next_open"), ("XNC", "next_close"))
    ]
    strategies += [
        _strategy("CNO", ENTRY_FILLS, "BarDate == 20250108", "next_open"),
        _strategy("CNC", ENTRY_FILLS, "BarDate == 20250108", "next_close"),
        _strategy("XCV", ["D1112", "D12", "E0"], "BarDate == 20250106", "next_open",
                  exit_rule="BarDate == 20250108 and C > 110", exit_time="next_open"),
    ]
    trades = _run(strategies, frame, "1h", bar_core, monkeypatch)
    stamp = lambda fill: (pd.Timestamp(f"2025-01-{fill[0]:02d} {fill[1]}:00"), float(fill[2]))
    for symbol, fills in EXIT_FILLS.items():
        for name, fill in zip(("XTC", "XNO", "XNC"), fills):
            trade = trades[(name, symbol)]
            assert (trade["exit_timestamp"], trade["exit_price"]) == stamp(fill), (name, symbol)
    for symbol, (no, nc) in ENTRY_FILLS.items():
        trade = trades[("CNO", symbol)]
        assert (trade["entry_timestamp"], trade["entry_price"]) == stamp(no), symbol
        if nc is None:
            assert ("CNC", symbol) not in trades
        else:
            trade = trades[("CNC", symbol)]
            assert (trade["entry_timestamp"], trade["entry_price"]) == stamp(nc), symbol
    # job 1cd7de82 XCV: D1112's partial 1/8 close is 105, so its rule never holds
    assert trades[("XCV", "D1112")]["exit_timestamp"] == pd.Timestamp("2025-01-13 12:00")
    for symbol in ("D12", "E0"):
        assert trades[("XCV", symbol)]["exit_timestamp"] == pd.Timestamp("2025-01-09 09:00")


WEEK = {13: (101, 150, 60, 105, 1000), 14: (106, 140, 50, 107, 2000), 15: (108, 130, 70, 109, 4000),
        16: (110, 145, 55, 111, 8000), 17: (112, 135, 65, 113, 16000)}
WEEK_GAPS = {"W": set(), "WFRI": {17}, "WMON": {13}, "WMID": {15}, "WMF": {13, 17}}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_partial_week_is_a_weekly_bar_built_from_the_days_the_symbol_has(bar_core, monkeypatch) -> None:
    """Job 2ca04cb7: Weekly strategies on daily bars read the week built from the days the
    symbol has; a ThisClose entry needs the week's last day ("no data" otherwise)."""
    rows = []
    days_ = (6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 20, 21)
    for day in days_:
        for symbol, gaps in WEEK_GAPS.items():
            if day in gaps:
                continue
            o, h, lo, c, v = WEEK.get(day, (300,) * 4 + (1000,) if day > 17 else (100,) * 4 + (1000,))
            rows.append({"date": pd.Timestamp(f"2025-01-{day:02d}"), "symbol": symbol, "O": float(o),
                         "H": float(h), "L": float(lo), "C": float(c), "V": float(v)})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    setup = "BarDate >= 20250113 and BarDate <= 20250117"
    fields = (("O", "O"), ("H", "H"), ("L", "L"), ("C", "C"), ("V", "V / 10"))
    strategies = [_strategy(f"W{f}", WEEK_GAPS, setup, "next_open", q, bar="1w") for f, q in fields]
    strategies += [_strategy("WTC", WEEK_GAPS, setup, "this_close", bar="1w")]
    trades = _run(strategies, frame, "1d", bar_core, monkeypatch)
    for symbol, gaps in WEEK_GAPS.items():
        days = [d for d in WEEK if d not in gaps]
        week = {"O": WEEK[days[0]][0], "H": max(WEEK[d][1] for d in days),
                "L": min(WEEK[d][2] for d in days), "C": WEEK[days[-1]][3],
                "V": sum(WEEK[d][4] for d in days) / 10}
        for field in "OHLCV":
            trade = trades[(f"W{field}", symbol)]
            # entry_date is the bar index on daily bars: 1/20
            assert (trade["entry_date"], trade["entry_price"], trade["shares"]) == (
                days_.index(20), 300.0, week[field]), (field, symbol)
        if 17 in gaps:
            assert ("WTC", symbol) not in trades
        else:
            assert trades[("WTC", symbol)]["entry_price"] == 113.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_weekly_exits_fill_at_the_symbol_close_of_the_week(bar_core, monkeypatch) -> None:
    """Job e4c462a0: positions from the week of 1/6 exit on the week of 1/13; a ThisClose exit
    fills at the week's last date at the symbol's last close of the week (WFRI 111, WFTH 109),
    a NextOpen exit at its first open of the next week (WNEXT: 1/21). (Photon refuses a
    NextClose exit on a weekly clock; RealTest's VNC exits at the 1/21 close. WMON and WMF,
    whose NextOpen entry RealTest fills on 1/14, are left out: Photon's Weekly-on-daily
    entries do not carry past a missing first day, a fill-day case outside this test.)"""
    gaps = {"W": set(), "WFRI": {17}, "WMID": {15}, "WFTH": {16, 17}, "WNEXT": {20}}
    days_ = (30, 31, 2, 3, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 20, 21)
    rows = []
    for index, day in enumerate(days_):
        stamp = pd.Timestamp(f"{2024 if index < 2 else 2025}-{12 if index < 2 else 1:02d}-{day:02d}")
        for symbol, missing in gaps.items():
            if index >= 2 and day in missing:
                continue
            o, h, lo, c, v = WEEK.get(day, (300,) * 4 + (1000,)) if index >= 9 else (100,) * 4 + (1000,)
            rows.append({"date": stamp, "symbol": symbol, "O": float(o), "H": float(h), "L": float(lo),
                         "C": float(c), "V": float(v)})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    strategies = [
        _strategy(name, gaps, "BarDate >= 20250106 and BarDate <= 20250110", "next_open", bar="1w",
                  exit_rule="BarDate >= 20250113 and BarDate <= 20250117", exit_time=time)
        for name, time in (("VTC", "this_close"), ("VNO", "next_open"))
    ]
    trades = _run(strategies, frame, "1d", bar_core, monkeypatch)
    at = days_.index
    for symbol, missing in gaps.items():
        entry = (at(13), 101.0)
        last = max(d for d in WEEK if d not in missing)
        expected = {"VTC": (at(17), float(WEEK[last][3])),
                    "VNO": (at(21) if 20 in missing else at(20), 300.0)}
        for name, (bar, price) in expected.items():
            trade = trades[(name, symbol)]
            assert (trade["entry_date"], trade["entry_price"]) == entry, (name, symbol)
            assert (trade["exit_date"], trade["exit_price"]) == (bar, price), (name, symbol)
