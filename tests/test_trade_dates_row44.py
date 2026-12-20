"""Row 44 (plan P2-b5a): T.DateIn / T.DateOut in formulas are the trade's entry / exit date as a number yyyymmdd
(RealTest guide 11744 "T.DateIn - date of trade entry (numeric yyyymmdd)", 11748 "T.DateOut - date of trade exit
(yyyymmdd)"), on the Python loop, the Python bar core and Rust, also inside a TradeStat item. TradeStat's third
argument (RealTest guide 21600-21604 "symbol - specific symbol to include, or all symbols if omitted") limits the
trades to one symbol on every core.

compare_results skips the trade dates, so each case asserts the date values directly through formulas whose answer
depends on them (a SetupSkip equality on the exact yyyymmdd value), then checks the three cores are bar-exact.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

OPTIONS = {"timeframe": "1d", "selector_mode": "realtest", "liquidate_on_end": True}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _run(strategies, frame, options):
    paths: list[str | None] = []
    real = run_module.run_simulation

    def wrapper(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(strategies, frame, 100_000.0, options)
    finally:
        run_module.run_simulation = real
    return result, paths


def _three_cores(strategies, frame, check, options=None, bar_core=True):
    """``check`` (the hand-computed RealTest answer) on the Python loop and the Python bar core, then Rust
    (rust_only); all bar-exact. ``bar_core``: the bar core really compiles the run; else it hands the run to the loop
    (TradeStat's symbol filter: the bar core refuses it)."""
    opts = {**OPTIONS, **(options or {})}
    loop, loop_paths = _run(strategies, frame, {**opts, "core": "python", "bar_core": "off"})
    assert loop_paths == [None]
    check(loop)
    core, core_paths = _run(strategies, frame, {**opts, "core": "python", "bar_core": "auto"})
    assert (core_paths == ["core"]) == bar_core, core_paths
    check(core)
    rust, _ = _run(strategies, frame, {**opts, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    check(rust)
    for candidate in (core, rust):
        report = compare_results(loop, candidate, kind="case", exact=True)
        assert report.passed, report.text()
    return loop


def _bars(symbols=("A",), n=12):
    """Flat daily bars from Tue 2024-01-02 (BarNum 1): 01-03 is BarNum 2, 01-08 BarNum 5, 01-09 BarNum 6."""
    dates = pd.bdate_range("2024-01-02", periods=n)
    frame = pd.DataFrame([{"date": d, "symbol": s, "O": 100.0, "H": 100.0, "L": 100.0, "C": 100.0, "V": 1e6}
                          for d in dates for s in symbols]).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


def _day(row, trade, key):
    """A result trade's entry / exit date (the trade keeps its grid row) as yyyymmdd text."""
    return pd.Timestamp(row["bar_dates"][int(trade[key])]).strftime("%Y%m%d")


def _entries(result):
    return [(t["symbol"], _day(row, t, "entry_date")) for row in _rows(result) for t in row["trades"]]


def _strategy(skip, setup="BarNum == 1 or BarNum == 6"):
    # BarNum 1 fills at the 2024-01-03 open; the ThisClose exit closes it at the 2024-01-08 close; BarNum 6 is the
    # next setup (decided 2024-01-09), which the skip below reads the first trade at.
    return AdvancedStrategy(name="a", side="long", entry_setup=setup, setup_skip=skip,
                            exit_rule="BarDate == 20240108 or BarsHeld >= 2 and BarDate > 20240108",
                            exit_time="this_close", qty_type="shares", quantity=10, max_positions=2)


@pytest.mark.parametrize("skip, skipped", [
    # before the first closed trade the dates are NaN, and a NaN SetupSkip skips: the guard keeps that setup
    ("IsNan(T.DateOut) == 0 and T.DateIn == 20240103 and T.DateOut == 20240108", True),
    ("IsNan(T.DateOut) == 0 and T.DateOut - T.DateIn == 5", True),
    ("IsNan(T.DateOut) == 0 and T.DateOut == 20240109", False),
    ("IsNan(T.DateOut) == 0 and T.DateIn == 1", False),  # the entry's grid row before row 44
    ("TradeStatMax(T.DateOut) == 20240108 and TradeStatMin(T.DateIn) == 20240103", True),
    ("TradeStatSum(T.DateOut - T.DateIn, 1) == 5", True),
    ("TradeStatSum(T.DateOut) == 6", False),
])
def test_trade_dates_are_yyyymmdd(skip, skipped):
    def check(result):
        first = [("A", "20240103")]
        assert _entries(result) == (first if skipped else [*first, ("A", "20240110")])
        row = _rows(result)[0]
        assert _day(row, row["trades"][0], "exit_date") == "20240108"

    _three_cores([_strategy(skip)], _bars(), check)


def test_trade_dates_without_a_trade_read_the_default():
    """No closed trade yet: T.DateIn / T.DateOut are NaN (the alias default), so the first setup enters; after the
    trade both are dates and the second setup skips."""
    def check(result):
        assert _entries(result) == [("A", "20240103")]

    _three_cores([_strategy("IsNan(T.DateIn) == 0 or IsNan(T.DateOut) == 0")], _bars(), check)


def test_tradestat_symbol_filter_changes_the_answer():
    """A closes 2024-01-08 (BarNum 1 setup); B's first setup is BarNum 6. Unfiltered, B sees A's trade and skips;
    with the symbol filter B sees none of its own trades and enters. A's second setup (BarNum 6) sees its own trade."""
    setup = "Symbol == 0 and (BarNum == 1 or BarNum == 6) or Symbol == 1 and BarNum == 6"
    unfiltered = _strategy("TradeStatMax(T.DateOut) == 20240108", setup=setup)
    filtered = _strategy("TradeStatMax(T.DateOut, 10, Symbol) == 20240108", setup=setup)
    def unfiltered_check(result):
        assert _entries(result) == [("A", "20240103")]

    def filtered_check(result):
        assert sorted(_entries(result)) == [("A", "20240103"), ("B", "20240110")]

    _three_cores([unfiltered], _bars(("A", "B")), unfiltered_check)
    _three_cores([filtered], _bars(("A", "B")), filtered_check, bar_core=False)


@pytest.mark.parametrize("symbol, entered", [("1", True), ("0", False), ("1.9", True), ("-0.5", False),
                                             ("NaN", True), ("Symbol + 5", True)])
def test_tradestat_symbol_filter_value(symbol, entered):
    """The filter is the truncated symbol index (Python's int()); a NaN filter reads 0 (no trades); a filter
    matching no symbol reads 0."""
    setup = "Symbol == 0 and BarNum == 1 or Symbol == 1 and BarNum == 6"
    def check(result):
        assert (("B", "20240110") in _entries(result)) == entered

    _three_cores([_strategy(f"TradeStatSum(1, 0, {symbol}) > 0", setup=setup)], _bars(("A", "B")), check,
                 bar_core=False)


def test_trade_dates_on_an_hourly_clock():
    """Intraday: the date of the entry / exit bar, equal on every core: no new setup on the day of the last exit."""
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=24 * 12, freq="h")
    parts = []
    for j, sym in enumerate(("A", "B")):
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, len(dates)))) * (1 + j)
        parts.append(pd.DataFrame({"date": dates, "symbol": sym, "O": close, "H": close * 1.001, "L": close * 0.999,
                                   "C": close, "V": 1e6}))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"

    def make(skip):
        return AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 5",
                                exit_time="this_close", qty_type="shares", quantity=10, max_positions=2, setup_skip=skip)

    options = {"timeframe": "1h", "bar_label": "end"}
    skip = "IsNan(T.DateOut) == 0 and T.DateOut == BarDate or TradeStatMax(T.DateIn, 3) == 20240105"
    loop = _three_cores([make(skip)], frame,
                        lambda result: None, options)
    assert len(_rows(loop)[0]["trades"]) >= 5
    plain, _ = _run([make(None)], frame, {**OPTIONS, **options, "core": "python", "bar_core": "off"})
    assert len(_rows(plain)[0]["trades"]) > len(_rows(loop)[0]["trades"])  # the date skip changes the trades


def test_rust_refuses_what_it_cannot_read_like_python():
    """Rust hands back (rust_only refuses) a TradeStat symbol filter that can be text ([PY] float()s it, the core
    would compare a string code) or reads an Extern (Extern(B, Symbol) is another index on [PY])."""
    from photontest.engine.rust.dispatch import RustFallbackRefused

    setup = "Symbol == 0 and BarNum == 1 or Symbol == 1 and BarNum == 6"
    filters = (('"1"', {}), ('If(Symbol == 1, "0", "1")', {}), ("FILT", {"library": {"FILT": 'If(C > 0, "0", "1")'}}),
               ("Extern(B, Symbol)", {}))
    for symbol, options in filters:
        text = _strategy(f"TradeStatSum(1, 0, {symbol}) > 0", setup=setup)
        with pytest.raises(RustFallbackRefused, match="text, RTS symbol or Extern symbol filter"):
            _run([text], _bars(("A", "B")), {**OPTIONS, "core": "rust_only", **options})


@pytest.mark.parametrize("tz", ["America/New_York", "Asia/Tokyo"])
def test_trade_dates_on_local_calendar_dates_match(tz):
    """Row 57(b): on a non-UTC index the trade dates are the local calendar dates ([PY] rt_calendar_dates); Tokyo
    midnight is 15:00 UTC of the day before, so a UTC date would be a day early. Rust (rust_only) == the loop."""
    frame = _bars()
    frame.index = pd.MultiIndex.from_arrays([frame.index.get_level_values("date").tz_localize(tz),
                                             frame.index.get_level_values("symbol")], names=["date", "symbol"])
    options = {**OPTIONS, "time_index_guard": "off"}
    strategies = [_strategy("IsNan(T.DateOut) == 0 and T.DateIn == 20240103 and T.DateOut == 20240108")]
    loop, _ = _run(strategies, frame, {**options, "core": "python", "bar_core": "off"})
    assert [t["entry_date"] for t in _rows(loop)[0]["trades"]] == [1]  # the BarNum 6 setup skips
    rust, _ = _run(strategies, frame, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, report.text()
