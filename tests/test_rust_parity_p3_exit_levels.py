"""P3-b2 (rows 23, 33, 34): resting and qualified exit levels on Rust (``core="rust_only"``) == Python loop, bar-exact.

Row 23: ``{TIF: Day}`` on ExitStop / ExitLimit. [PY] freezes a scheduled strategy's resting level per owner period, a
Day level per logical session (driver.py _scheduled_exit_owner_key, day_session_index); on the test clock the TIF
changes nothing. Each level keeps its own key (a Day stop beside a bar limit). Sub-daily clocks run; a Daily or
coarser clock stays refused (a session can start inside its owner period).
Row 33: NetExp and its parts in a resting ExitStop / ExitLimit on a strategy clock and a Session (the level's opening
book on its owner period's first row). Book totals (``Combined(PositionSum(...))``, OrderSum) in an exit level are
refused by both cores up front (the Python compiler: "not executable in exit_stop"); NATIVE-PENDING: the RealTest
guide documents OrderSum for entry formulas only (guide 17970-17977).
Row 34: close- and open-qualified levels with pyramid adds on the test clock; NextOpen levels on a Daily clock over
hourly bars, a native 4-hour clock and a Session's clock read the NextOpen rule's formula bar (driver.py
_next_open_exit_formula_bar) and qualify on its close (RealTest guide 14947, 15122). ThisClose / NextClose levels on a
coarser clock stay refused (not traced).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.test_rts_exit_order_tif import BARS

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

CAPITAL = 100_000.0


def _rows(result):
    return result if isinstance(result, list) else [result]


def _parity(strategies, frame, options):
    """Rust == Python loop, bar-exact; the loop's trades, each with its strategy's name (the case must trade)."""
    opts = {"liquidate_on_end": True, **options}
    loop = run_backtest(strategies, frame, CAPITAL, {**opts, "core": "python", "bar_core": "off"})
    rust = run_backtest(strategies, frame, CAPITAL, {**opts, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in _rows(rust)), _rows(rust)[-1].get("core_fallback")
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, f"rust != Python loop:\n{report.text()}"
    trades = _trades(loop)
    assert trades, "the fixture made no trades"
    return trades


def _trades(result):
    return [{**t, "strategy": row.get("strategy_name")} for row in _rows(result)
            if row.get("strategy_name") != "PORTFOLIO" for t in row["trades"]]


def _refused(strategies, frame, options, match):
    from photontest.engine.rust.dispatch import RustFallbackRefused
    with pytest.raises(RustFallbackRefused, match=match):
        run_backtest(strategies, frame, CAPITAL, {"liquidate_on_end": True, **options, "core": "rust_only"})


def _walk(stamps, symbols, seed, vol):
    rng = np.random.default_rng(seed)
    parts = []
    for j, symbol in enumerate(symbols):
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, vol, len(stamps)))) * (0.9 + 0.2 * j)
        open_ = close * (1 + rng.normal(0, vol / 3, len(stamps)))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, len(stamps))))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, len(stamps))))
        parts.append(pd.DataFrame({"date": stamps, "symbol": symbol, "O": open_, "H": high, "L": low, "C": close,
                                   "V": 1e6}))
    return pd.concat(parts).set_index(["date", "symbol"]).sort_index()


def _session_bars(freq="30min", days=8, symbols=("A", "B", "C"), seed=3, first="08:30", last="16:00", vol=0.004):
    """Bars inside one trading window a day (08:00-16:00, end labels), business days from 2025-01-06: a 1h or 4h
    strategy clock on them is a native clock (sessions.prepare)."""
    days_ = pd.bdate_range("2025-01-06", periods=days)
    stamps = pd.DatetimeIndex([stamp for day in days_ for stamp in pd.date_range(
        day + pd.Timedelta(f"{first}:00"), day + pd.Timedelta(f"{last}:00"), freq=freq)])
    frame = _walk(stamps, symbols, seed, vol)
    frame.attrs.update(timeframe={"30min": "30m", "1h": "1h"}[freq], bar_label="end")
    return frame


def _hourly(days=12, symbols=("A", "B"), seed=1):
    frame = _walk(pd.date_range("2024-01-01", periods=days * 24, freq="h"), symbols, seed, 0.004)
    frame.attrs.update(timeframe="1h")
    return frame


def _daily(n=80, symbols=("A", "B", "C", "D"), seed=0):
    frame = _walk(pd.bdate_range("2024-01-02", periods=n), symbols, seed, 0.01)
    frame.attrs.update(timeframe="1d")
    return frame


def _kinds(trades):
    return {t.get("exit_kind") for t in trades}


_CLOCKS = [{"decision_timeframe": "1d"}, {"decision_timeframe": "4h"}, {"session": "day"}]


def _clock_case(clock, days):
    """A Daily clock and a Session on 24-hour hourly bars; a native 4h clock on 08:00-16:00 hourly bars."""
    options = {"timeframe": "1h", "bar_label": "end", "allow_opposite_same_sym": True}
    if "session" in clock:
        options.update(sessions={"day": "8:00 - 16:00"}, time_index_guard="off")
    if clock.get("decision_timeframe") == "4h":
        return _session_bars(freq="1h", days=days, first="09:00"), options
    return _hourly(days=days, symbols=("A", "B", "C")), options


# ---- row 23: {TIF: Day} on ExitStop / ExitLimit -------------------------------------------------------------------

def _tif_fixture():
    """tests/test_rts_exit_order_tif.py's bars: SYNTH for the stop, LIM for the limit, 30-minute bars."""
    stamps = [pd.Timestamp(when.replace(",", " ")) for when, _, _ in BARS]
    parts = [{"date": stamp, "symbol": symbol, "O": o, "H": h, "L": l, "C": c, "V": 1000.0}
             for stamp, (_, synth, lim) in zip(stamps, BARS) for symbol, (o, h, l, c) in (("SYNTH", synth),
                                                                                           ("LIM", lim))]
    frame = pd.DataFrame(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="30m", bar_label="end")
    return frame


def _tif_strategies(tif):
    common = dict(side="long", decision_timeframe="1h", entry_setup="C == 100", entry_time="next_open",
                  exit_rule="False", qty_type="shares", quantity=1, max_positions=1)
    return [AdvancedStrategy(name="Stop", symbols=["SYNTH"], exit_stop="C - 10", exit_stop_tif=tif, **common),
            AdvancedStrategy(name="Limit", symbols=["LIM"], exit_limit="C + 10", exit_limit_tif=tif, **common)]


@pytest.mark.parametrize("tif", ["day", "bar", None])
def test_exit_tif_on_an_hourly_clock_fixture(tif):
    trades = _parity(_tif_strategies(tif), _tif_fixture(), {"timeframe": "30m"})
    exits = sorted((t["exit_kind"], t["exit_price"]) for t in trades if t["exit_kind"] in ("stop", "limit"))
    # tests/test_rts_exit_order_tif.py DAY / BAR: a Day level stays at the entry decision's (stop 90, limit 110); a
    # bar level renews at every hourly decision (stop 110, then 90 after the re-entry; the limit never fills)
    assert exits == ([("limit", 110.0), ("stop", 90.0)] if tif == "day" else [("stop", 90.0), ("stop", 110.0)])


def _mixed_tif(clock, stop_tif, limit_tif, width=1.0):
    """``width`` scales the levels' distance from the close (3 on a 4h clock: a position outlives its first owner
    period inside a session, where a Day level and a per-period one differ)."""
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 8", exit_stop=f"C * {1 - 0.003 * width:g}", exit_stop_tif=stop_tif,
                            exit_limit=f"C * {1 + 0.004 * width:g}", exit_limit_tif=limit_tif, decision_timeframe=clock,
                            qty_type="shares", quantity=10, max_positions=2)
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", setup_score="C[1] / C",
                             exit_rule="BarsHeld >= 6", exit_stop=f"C * {1 + 0.003 * width:g}", exit_stop_tif=limit_tif,
                             exit_limit=f"C * {1 - 0.004 * width:g}", exit_limit_tif=stop_tif, decision_timeframe=clock,
                             qty_type="shares", quantity=10, max_positions=2)
    return [long, short]


@pytest.mark.parametrize("clock, freq, width", [("1h", "30min", 1.0), ("4h", "1h", 3.0)])
@pytest.mark.parametrize("stop_tif, limit_tif", [("day", None), ("day", "day"), (None, "day")])
def test_exit_tif_per_level_keys(clock, freq, width, stop_tif, limit_tif):
    frame = _session_bars(freq=freq, days=10, first="08:30" if freq == "30min" else "09:00")
    options = {"timeframe": "30m" if freq == "30min" else "1h", "allow_opposite_same_sym": True}
    trades = _parity(_mixed_tif(clock, stop_tif, limit_tif, width), frame, options)
    assert {"stop", "limit"} <= _kinds(trades)
    # the fixture moves the levels within a session: Day changes the trades (with the 4h clock's narrow levels every
    # position closed inside its first owner period, so the Python loop's Day and per-period levels were equal)
    bar = run_backtest(_mixed_tif(clock, None, None, width), frame, CAPITAL,
                       {"liquidate_on_end": True, **options, "core": "python", "bar_core": "off"})
    assert _trades(bar) != trades


def test_day_exit_on_a_daily_clock_is_refused():
    # a Weekly clock or a split Session starts a session inside an owner period: [PY] renews the Day level from the
    # prior bar there, the core from the period's last decision (review finding); Daily and coarser stay refused
    _refused(_mixed_tif("1d", "day", None), _session_bars(freq="1h", days=4, first="09:00"),
             {"timeframe": "1h", "allow_opposite_same_sym": True}, "Day ExitStop/ExitLimit on a Daily or coarser")


def test_exit_tif_on_the_test_clock_changes_nothing():
    frame = _daily(60)
    day = _parity(_mixed_tif(None, "day", "day"), frame, {"timeframe": "1d", "allow_opposite_same_sym": True})
    bar = _parity(_mixed_tif(None, None, None), frame, {"timeframe": "1d", "allow_opposite_same_sym": True})
    assert day == bar


def test_day_exit_on_the_test_clock_beside_a_strategy_clock_is_refused():
    test_clock, clocked = _mixed_tif(None, "day", None)[0], _mixed_tif("1d", None, None)[1]
    _refused([test_clock, clocked], _hourly(), {"timeframe": "1h", "bar_label": "end"},
             "Day ExitStop/ExitLimit on the test clock beside a strategy clock")


# ---- row 33: NetExp in a resting level on a strategy clock or a Session -------------------------------------------

def _netexp_book(read, **clock):
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 6", exit_stop=f"FillPrice * (1 - 0.004 * (1 + 4 * {read}))",
                            exit_limit=f"FillPrice * (1.004 + 0.004 * {read})", qty_type="percent", quantity=0.25,
                            max_positions=3, **clock)
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", setup_score="C[1] / C",
                             exit_rule="BarsHeld >= 4", exit_stop="FillPrice * 1.005", qty_type="percent",
                             quantity=0.2, max_positions=2)
    return [long, short]


@pytest.mark.parametrize("read", ["NetExp", "GrossExp", "LongExp", "ShortExp"])
@pytest.mark.parametrize("clock", _CLOCKS)
def test_netexp_levels_on_a_strategy_clock_or_session(read, clock):
    frame, options = _clock_case(clock, 20)
    trades = _parity(_netexp_book(read, **clock), frame, options)
    assert {"stop", "limit"} & _kinds([t for t in trades if t["strategy"] == "L"])


@pytest.mark.parametrize("book", ["Combined(PositionSum(Side * FillFraction))",
                                  "Combined(PositionSum(Side * FillFraction) + OrderSum(Side * FillFraction))"])
@pytest.mark.parametrize("engine", ["python", "rust_only"])
def test_book_totals_in_an_exit_level_are_refused_by_both_cores(book, engine):
    # R12_LongStop.rts (Library NetExp = Combined(PositionSum + OrderSum) in ExitStop): the Python compiler refuses it
    # and the Rust core refuses it by name, before any run. NATIVE-PENDING: RealTest's OrderSum in an exit formula.
    from photontest.engine.rust.dispatch import RustFallbackRefused
    strategy = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 6",
                                exit_stop=f"IIF({book} > 0.8, C * 0.99, 0)", qty_type="percent", quantity=0.25,
                                max_positions=3)
    error, match = ((ValueError, "not executable in exit_stop") if engine == "python"
                    else (RustFallbackRefused, r"exit_stop reads \['agg:"))
    with pytest.raises(error, match=match):
        run_backtest(strategy, _daily(40), CAPITAL, {"timeframe": "1d", "liquidate_on_end": True, "core": engine,
                                                     "bar_core": "off"})


# ---- row 34: qualified levels with pyramid adds, NextOpen levels on a clock ---------------------------------------

@pytest.mark.parametrize("level_time", ["this_close", "next_close", "next_open"])
def test_qualified_levels_with_pyramid_adds(level_time):
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 10", exit_stop="FillPrice * 0.975", exit_stop_time=level_time,
                            exit_limit="FillPrice * 1.03", exit_limit_time=level_time, allow_pyramid=True,
                            max_pyramid=2, qty_type="shares", quantity=100, max_positions=3)
    trades = _parity([long], _daily(), {"timeframe": "1d"})
    assert any(t["shares"] > 100.0 for t in trades)
    assert {"stop", "limit"} & _kinds(trades)


def _next_open_book(**clock):
    long = AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[2]",
                            exit_rule="BarsHeld >= 6", exit_stop="Max(FillPrice * 0.99, Lowest(L, 3))",
                            exit_stop_time="next_open", exit_limit="FillPrice * 1.008", exit_limit_time="next_open",
                            stop_slip="0.05", limit_slip="0.03", qty_type="percent", quantity=0.25, max_positions=3,
                            **clock)
    short = AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", setup_score="C[1] / C",
                             exit_rule="BarsHeld >= 4", exit_stop="FillPrice * 1.01", exit_stop_time="next_open",
                             qty_type="percent", quantity=0.2, max_positions=2, **clock)
    return [long, short]


@pytest.mark.parametrize("clock", [{}, *_CLOCKS])
def test_next_open_levels_on_a_strategy_clock_or_session(clock):
    # the test clock too: a NextOpen level's open fill takes its own StopSlip / LimitSlip ([PY] _eval_open_target_exits
    # fill_route_ -1), not OpenSlip, and on a clock the execution bar's start as its exit time (timestamp_phase_
    # "open")
    frame, options = _clock_case(clock, 30)
    trades = _parity(_next_open_book(**clock), frame, options)
    assert {"stop", "limit"} <= _kinds(trades)


@pytest.mark.parametrize("level_time", ["this_close", "next_close"])
def test_close_qualified_levels_on_a_strategy_clock_keep_a_refusal(level_time):
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                                exit_stop="FillPrice * 0.99", exit_stop_time=level_time, decision_timeframe="1d",
                                qty_type="percent", quantity=0.3, max_positions=2)
    _refused(strategy, _hourly(), {"timeframe": "1h", "bar_label": "end"}, "close- or open-qualified ExitStop")
