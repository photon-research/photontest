"""P8-G: a strategy clock coarser than the intraday bars without a named Session (4h on 1h bars, 1h on 30m or 15m
bars) runs on the Rust core, strictly against Python.

Python plans such a clock with its first-observed or calendar interval plan (source_clock.resolve_scheduled_clocks),
as a named Session's clock; every strategy of the run is then on the scheduled clock path. The glue hands the core
[PY]'s own plan (sessions.prepare: decision rows, publication, order expiry), as for a named Session; before P8-G it
refused (`strategy clock 4h on a 1h test is not supported yet`). A price entry on such a clock (and on a named
intraday Session) rests to its plan's expiry row (before: refused, `named intraday price/attached exit orders`);
attached exits there stay refused.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_reference import daily_last_row_bars_held

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

STEPS = {"1h": pd.Timedelta(hours=1), "30m": pd.Timedelta(minutes=30), "15m": pd.Timedelta(minutes=15)}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _frame(bar, drop=(), days=9, seed=5, symbols=("AAA", "BBB", "CCC")):
    """End-labelled bars from 09:30 + one bar to 16:00 on weekdays from 2025-01-06; `drop` holds (symbol, day, k),
    k the bar's position in the day (negative from the end), or (symbol, day, None) for the whole day."""
    step = STEPS[bar]
    per_day = int(pd.Timedelta(hours=6, minutes=30) / step)
    dates = pd.bdate_range("2025-01-06", periods=days)
    rng = np.random.default_rng(seed)
    rows = []
    for symbol in symbols:
        price = 50. + 10 * len(rows) / max(1, days * per_day)
        for d, day in enumerate(dates):
            for k in range(per_day):
                price *= float(np.exp(rng.normal(0, .008)))
                if (symbol, d, None) in drop or (symbol, d, k) in drop or (symbol, d, k - per_day) in drop:
                    continue
                stamp = day + pd.Timedelta(hours=9, minutes=30) + (k + 1) * step
                rows.append(dict(date=stamp, symbol=symbol, O=price * .999, H=price * 1.006, L=price * .994, C=price,
                                 V=1e5))
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe=bar, bar_label="end")
    return frame


def _strict(build, frame, options):
    reference = run_backtest(build(), frame, 100_000., dict(options))
    candidate = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
    assert all(row["core_path"] == "rust" for row in _rows(candidate)), _rows(candidate)[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    for left, right in zip(_rows(reference), _rows(candidate)):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])
    return _rows(reference)


def _options(bar, declared=False, group=None):
    options = dict(timeframe=bar, bar_label="end", time_index_guard="off", allocator_mode="realtest",
                   selector_mode="realtest", liquidate_on_end=True)
    if declared:
        options["bars_per_session"] = int(pd.Timedelta(hours=6, minutes=30) / STEPS[bar])
    if group:
        options["stats_groups"] = {"g": {"strategies": group, "max_entries": "Max(0, 2 - PosCount)"}}
    return options


def _strategy(name, clock, entry="market", exit_time="next_open", amb="unset", setup="C > MA(C, 3)",
              exit_rule="BarsHeld >= 2", **extra):
    spec = dict(name=name, side="long", decision_timeframe=clock, entry_setup=setup, setup_score="ROC(C, 2)",
                exit_rule=exit_rule, exit_time=exit_time, max_positions=2, qty_type="percent", quantity=.2, **extra)
    if amb != "unset":
        spec["allow_missing_bar"] = amb
    if entry == "limit":
        spec["entry_limit"] = "L * 1.002"
    elif entry == "stop":
        spec["entry_stop"] = "H"
    else:
        spec["entry_time"] = "next_open" if entry == "market" else "this_close"
    return spec


# the day's last bar, a day's tail, a whole day, a first bar and a middle bar missing for some symbols
GAPS = (("BBB", 1, -1), ("BBB", 3, -1), ("BBB", 3, -2), ("CCC", 2, None), ("CCC", 4, 0), ("AAA", 5, 3),
        ("BBB", 6, 0), ("CCC", 7, -1))

CASES = [
    # (bar, clock, entry, exit_time, AllowMissingBar, declared bars per session, gaps)
    ("1h", "4h", "market", "next_open", True, False, True),
    ("1h", "4h", "market", "next_open", False, True, True),
    ("1h", "4h", "market", "next_open", "unset", False, False),
    ("1h", "4h", "market", "this_close", "unset", True, True),
    ("1h", "4h", "market", "next_close", True, False, True),
    ("1h", "4h", "close", "next_open", False, False, True),
    ("1h", "4h", "limit", "next_open", "unset", False, True),
    ("1h", "4h", "stop", "next_close", True, True, True),
    ("30m", "1h", "market", "next_open", True, True, True),
    ("30m", "1h", "market", "this_close", False, False, True),
    ("30m", "1h", "close", "next_close", "unset", False, True),
    ("30m", "1h", "limit", "this_close", True, False, True),
    ("30m", "4h", "market", "next_open", "unset", False, True),
    ("15m", "1h", "market", "next_open", False, False, True),
    ("15m", "1h", "market", "next_close", True, True, True),
    ("15m", "1h", "stop", "next_open", "unset", False, True),
    ("15m", "1h", "close", "this_close", True, False, False),
]


@pytest.mark.parametrize("bar,clock,entry,exit_time,amb,declared,gaps", CASES)
def test_coarse_intraday_clock_runs_on_rust_strictly(bar, clock, entry, exit_time, amb, declared, gaps):
    frame = _frame(bar, GAPS if gaps else ())

    def build():
        return [AdvancedStrategy(**_strategy("a", clock, entry, exit_time, amb)),
                AdvancedStrategy(**_strategy("b", clock, "market", exit_time, amb, setup="ROC(C, 2) > 0",
                                             exit_rule="C < MA(C, 4)"))]

    rows = _strict(build, frame, _options(bar, declared))
    assert sum(len(row["trades"]) for row in rows[:-1]) > 0


@pytest.mark.parametrize("bar,clock", [("1h", "4h"), ("30m", "1h"), ("15m", "1h")])
def test_coarse_clock_beside_test_clock_strategies_and_a_group(bar, clock):
    # every strategy of the run is on [PY]'s scheduled clock path, the test-clock one too; a StatsGroup MaxEntries
    # budget is per period of the members' clock
    frame = _frame(bar, GAPS)

    def build():
        return [AdvancedStrategy(**_strategy("a", clock, "market", "next_open", True)),
                AdvancedStrategy(**_strategy("t", None, "market", "next_close", "unset", setup="C < MA(C, 4)",
                                             exit_rule="BarsHeld >= 1"))]

    _strict(build, frame, _options(bar))

    def close_entry():
        # a test-clock ThisClose fill in such a run starts BarsHeld at 0 ([PY] _entry_bars_held), as beside a Daily
        # clock (the core started it at 1 beside an intraday native clock: a NextOpen BarsHeld >= 1 exit one bar early)
        return [AdvancedStrategy(**_strategy("a", clock, "close", "this_close", True, setup="C < MA(C, 4)")),
                AdvancedStrategy(**_strategy("t", None, "close", "next_open", "unset", setup="C > C[1]",
                                             exit_rule="BarsHeld >= 1"))]

    _strict(close_entry, frame, _options(bar))

    def grouped():
        return [AdvancedStrategy(**_strategy("a", clock, "market", "next_open", "unset")),
                AdvancedStrategy(**_strategy("b", clock, "close", "this_close", True, setup="True"))]

    _strict(grouped, frame, _options(bar, declared=True, group=["a", "b"]))


def test_timeframe_extern_on_the_strategy_clock_beside_it():
    # a test-clock strategy reading Extern(~Hourly, ...) shares the 1h strategy clock's plan
    frame = _frame("30m", GAPS)

    def build():
        return [AdvancedStrategy(**_strategy("a", "1h", "market", "next_open", True)),
                AdvancedStrategy(**_strategy("t", None, "market", "next_open", "unset",
                                             setup="C > Extern(~Hourly, MA(C, 2))"))]

    _strict(build, frame, _options("30m"))


@pytest.mark.parametrize("bar,name,beside,gaps", [("1h", "h4", "4h", True), ("1h", "H4", "h4", True),
                                                  ("15m", "h1", "1h", True), ("15m", "m30", "30m", True),
                                                  ("30m", "d1", None, False)])
def test_timeframe_extern_spellings_of_the_python_clock_table(bar, name, beside, gaps):
    # P8-H: [PY] strategy_clock._normalize_timeframe_code spellings (h4, m30, h1, d1, ...) in Extern(~x, ...) and in a
    # decision_timeframe; before, the glue refused them (`clock "h4" is not supported yet`). A coarser intraday Extern
    # clock with no strategy on it stays refused (no native plan); the Daily case is gap-free (see the P8-H report:
    # a Daily Extern lookback over a symbol's missing day differs on main too).
    frame = _frame(bar, GAPS if gaps else ())

    def build():
        test_clock = AdvancedStrategy(**_strategy("t", None, "market", "next_open", "unset",
                                                  setup=f"C > Extern(~{name}, MA(C, 2))"))
        if beside is None:
            return [test_clock]
        return [AdvancedStrategy(**_strategy("a", beside, "market", "next_open", True)), test_clock]

    rows = _strict(build, frame, _options(bar))
    assert sum(len(row["trades"]) for row in (rows[:-1] if len(rows) > 1 else rows)) > 0


ATTACHED = [
    # (bar, clock, entry, AllowMissingBar, declared, exit field, level)
    ("1h", "4h", "market", True, False, "exit_stop", "L * 0.997"),
    ("1h", "4h", "market", False, True, "exit_limit", "H * 1.003"),
    ("1h", "4h", "market", "unset", False, "exit_stop", "FillPrice * 0.99"),
    ("1h", "4h", "limit", True, True, "exit_limit", "FillPrice * 1.01"),
    ("1h", "4h", "close", "unset", False, "exit_limit", "H * 1.003"),
    ("30m", "1h", "market", True, True, "exit_stop", "L * 0.997"),
    ("30m", "1h", "market", False, False, "exit_limit", "H * 1.003"),
    ("30m", "1h", "stop", "unset", False, "exit_stop", "FillPrice * 0.99"),
    ("30m", "1h", "close", True, False, "exit_limit", "FillPrice * 1.01"),
]


@pytest.mark.parametrize("bar,clock,entry,amb,declared,field,level", ATTACHED)
def test_attached_exits_on_a_coarse_intraday_clock(bar, clock, entry, amb, declared, field, level):
    # P8-H: [PY] _set_intrabar_levels sets a scheduled strategy's levels once per owner period from its scheduled
    # source row, as the core's Daily path (engine.rs set_levels); before, the core re-evaluated them every bar from
    # the previous bar (extra NonFiniteResult warnings on the symbol's missing bars) and the glue refused them
    frame = _frame(bar, GAPS)

    def build():
        return [AdvancedStrategy(**_strategy("a", clock, entry, "next_open", amb, **{field: level})),
                AdvancedStrategy(**_strategy("b", clock, "market", "this_close", amb, setup="ROC(C, 2) > 0",
                                             exit_rule="BarsHeld >= 3", exit_stop="L * 0.995"))]

    rows = _strict(build, frame, _options(bar, declared))
    assert any(t.get("exit_kind") in ("stop", "limit") for row in rows[:-1] for t in row["trades"])


def test_attached_exits_on_a_named_intraday_session_clock():
    frame = _frame("1h", GAPS)
    options = {**_options("1h"), "sessions": {"s": "09:30 - 16:00"}}

    def build():
        return [AdvancedStrategy(**_strategy("a", "4h", "market", "next_open", True, session="s",
                                             exit_stop="L * 0.997", exit_limit="H * 1.003"))]

    _strict(build, frame, options)


@pytest.mark.parametrize("entry", ["limit", "stop"])
def test_price_entries_on_a_named_intraday_session_clock(entry):
    # the same resting rule on a named Session's 4h clock (refused before P8-G)
    frame = _frame("1h", GAPS)
    options = {**_options("1h"), "sessions": {"s": "09:30 - 16:00"}}

    def build():
        return [AdvancedStrategy(**_strategy("a", "4h", entry, "next_open", True, session="s")),
                AdvancedStrategy(**_strategy("b", "4h", entry, "this_close", "unset", setup="ROC(C, 2) > 0",
                                             session="s"))]

    rows = _strict(build, frame, options)
    assert sum(len(row["trades"]) for row in rows[:-1]) > 0


def test_carried_decision_fill_bars_held_on_a_named_session_with_an_incomplete_period():
    # BBB misses its first 30m bar on day 6: an AllowMissingBar NextOpen order carried to the 10:30 bar fills on the
    # 1h period's decision row. [PY] _entry_bars_held starts it at 1 by the plan's decision mask although BBB's
    # period bar is incomplete; the core also required that bar (silent mismatch on main: one period more held).
    frame = _frame("30m", GAPS)
    options = {**_options("30m", declared=True), "sessions": {"s": "09:30 - 16:00"}}

    def build():
        # room for every symbol: the ROC(C, 2) score counts BBB's own bars since B4 and would rank this order out
        return [AdvancedStrategy(**{**_strategy("a", "1h", "market", "next_open", True, session="s"),
                                    "max_positions": 3})]

    rows = _strict(build, frame, options)
    assert ("BBB", pd.Timestamp("2025-01-14 10:00", tz="UTC"), 1) in {
        (t["symbol"], pd.Timestamp(t["entry_timestamp"]), t["bars_held"]) for t in rows[0]["trades"]}


@pytest.mark.parametrize("bar,clock", [("30m", "1h"), ("30m", "30m"), ("1h", "4h")])
def test_unnamed_test_clock_strategy_beside_a_named_session(bar, clock):
    # A test-clock strategy without a Session beside a named one is on the scheduled clock path; its ThisClose fill
    # starts BarsHeld at 0 ([PY] _entry_bars_held). Silent mismatch on main on 30m bars: the core started it at 1
    # (only a Daily strategy switched the rule on), so a NextOpen BarsHeld >= 1 exit left one bar early.
    frame = _frame(bar, GAPS)
    options = {**_options(bar), "sessions": {"s": "09:30 - 16:00"}}

    def build():
        return [AdvancedStrategy(**_strategy("a", clock, "close", "this_close", True, setup="C < MA(C, 4)",
                                             session="s")),
                AdvancedStrategy(**_strategy("t", None, "close", "next_open", "unset", setup="C > C[1]",
                                             exit_rule="BarsHeld >= 1"))]

    _strict(build, frame, options)
