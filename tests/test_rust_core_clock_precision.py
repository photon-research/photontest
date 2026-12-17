"""Indicator precision on strategy, Data, Extern and named-session clocks: the Rust core's values equal Python's by ==.

[PY] prepares clock indicators in the clock evaluator's float64 dtype for every family in
indicators_v2.FLOAT64_FAMILIES (tf_resolve._clock_indicator_matrices); Sum is not a prepared family there and its
post-process (library._call_vec_func -> indicators_v2.roll_sum_2d) returns float32. The Rust glue sends that decision
per node (lower.py _NATIVE_FLOAT64_FAMILIES, the "native_float64" flag read by ir.rs). Before this file, the core kept
the old seven names (MA, Highest, Lowest, ROC, ATR, ADX, CCI) in float64 and rounded EMA, RSI, PercentRank and the
Bollinger bands to float32, computed Sum in float64, and refused the prepared StdDev on every clock.

Panels: random-walk prices (float32 rounding is visible), a symbol listed late, missing rows and a multi-period gap.
Strategy-clock cases read the value in a limit price or a fractional share count, which exposes its last bit.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import ExpectedDifference, compare_results
from photontest.engine.rust.evalcheck import check_expressions
from tests.rust_core_reference import daily_last_row_bars_held

pytest.importorskip("photon_rust_core")

OFF = {"data_validation_mode": "off", "time_index_guard": "off"}
# The families whose clock dtype this file pins (formula sources included: their windows are prepared too).
FAMILIES = ["EMA(C,10)", "EMA(10)", "Sum(C,5)", "Sum(V*C,5)", "RSI(5)", "RSI(C,5)", "RSI(C-O,5)", "PercentRank(C,5)",
            "StdDev(C,10)", "StdDev(10)", "MA(C,5)", "ATR(5)", "Highest(C,5)", "Lowest(L,5)", "Highest(C+1,5)"]
BANDS = ["BBTop(10,2)", "BBBot(10,2)", "BBTop(4,1.5)"]


def _frame(timeframe, rows, session_hours=False, seed=5, long_gap=True, anchor=False, day_edges=False):
    # day_edges keeps each day's first and last bar out of the random drops and widens GAP's long gap to whole
    # days: a Daily clock over hourly bars then has the shapes both cores agree on (Rust's rules for a day
    # without its last hour or its first bars are Rust-only, KNOWN_BUGS Daily-Intraday-1)
    rng = np.random.default_rng(seed)
    if timeframe == "1h" and session_hours:
        days = pd.bdate_range("2023-01-02", periods=rows // 7 + 1)
        dates = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(10, 17)])[:rows]
    else:
        dates = pd.date_range("2022-01-01", periods=rows, freq="h" if timeframe == "1h" else "D")
    frames = []
    for symbol, start in [("AAA", 0), ("LATE", rows // 7), ("GAP", 0)] + ([("FULL", 0)] if anchor else []):
        n = rows - start
        c = 37 * np.exp(np.cumsum(rng.normal(0, .01, n)))
        o = c * (1 + rng.normal(0, .003, n))
        f = pd.DataFrame({"date": dates[start:], "symbol": symbol, "O": o,
                          "H": np.maximum(o, c) * (1 + abs(rng.normal(0, .004, n))),
                          "L": np.minimum(o, c) * (1 - abs(rng.normal(0, .004, n))), "C": c,
                          "V": rng.integers(1000, 9000, n).astype(float)})
        drop = set() if symbol == "FULL" else set(rng.choice(n, n // 25, replace=False).tolist())
        day = np.asarray(dates[start:].normalize())
        if day_edges:
            edge = np.r_[True, day[1:] != day[:-1]] | np.r_[day[:-1] != day[1:], True]
            if session_hours:  # the 15:00 bar closes the named 09:00 - 16:00 session; 16:00 starts at its end
                edge |= dates[start:].hour == 15
            drop -= set(np.flatnonzero(edge).tolist())
        if symbol == "GAP" and long_gap:
            gap = set(range(n // 3, n // 3 + n // 12))
            if day_edges:
                gap = set(np.flatnonzero(np.isin(day, day[sorted(gap)])).tolist())
            drop |= gap
        frames.append(f.drop(index=sorted(drop)))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    return frame


def _exact(texts, frame, timeframe, **options):
    reports = check_expressions(texts, frame, options={**OFF, **options}, base_timeframe=timeframe, exact=True)
    assert all(r.passed for r in reports.values()), {k: v for k, v in reports.items() if not v.passed}


def test_extern_daily_windows_are_bit_exact():
    _exact([f"Extern(~Daily,{text})" for text in FAMILIES], _frame("1h", 1200), "1h")


def test_extern_daily_prepared_windows_without_available_bars_are_bit_exact():
    # A formula-source window is left out: a real run lowers it on its producer with available bars; evalcheck's
    # Library probe has no producer plan.
    prepared = [text for text in FAMILIES if text not in {"Sum(V*C,5)", "RSI(C-O,5)", "Highest(C+1,5)"}]
    _exact([f"Extern(~Daily,{text})" for text in prepared], _frame("1h", 1200), "1h", use_available_bars=False)


@pytest.mark.parametrize("text", ["Highest(C+1,5)", "RSI(C-O,5)", "Sum(V*C,5)", "StdDev(C,10)", "EMA(C,10)"])
def test_extern_daily_in_a_run_without_available_bars_is_bit_exact(text):
    frame = _frame("1h", 1000, anchor=True)  # a complete grid: the core refuses a Daily clock on a grid with holes
    options = {**OFF, "timeframe": "1h", "allocator_mode": "realtest", "liquidate_on_end": True,
               "use_available_bars": False}
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                                      entry_limit=f"C - 0.001 * Extern(~Daily, {text})", qty_type="percent",
                                      quantity=.1, max_positions=3)]
    reference = run_backtest(build(), frame.copy(deep=True), 1e5, dict(options))
    candidate = run_backtest(build(), frame.copy(deep=True), 1e5, {**options, "core": "rust"})
    row = candidate[0] if isinstance(candidate, list) else candidate
    assert row["core_path"] == "rust", row.get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_extern_weekly_windows_are_bit_exact():
    _exact([f"Extern(~Weekly,{text})" for text in FAMILIES], _frame("1d", 600), "1d")


def test_daily_data_items_on_hourly_bars_are_bit_exact():
    names = {f"X{i}": text for i, text in enumerate(FAMILIES)}
    definitions = {name: {"expression": text, "bar_size": "1d"} for name, text in names.items()}
    _exact(list(names), _frame("1h", 1200), "1h", data_definitions=definitions)


@pytest.mark.parametrize("availability", [{}, {"use_available_bars": False}])
@pytest.mark.parametrize("timeframe,bar_size", [("1h", "1d"), ("1d", "1d")], ids=["daily-on-hourly", "same-clock"])
def test_bollinger_data_items_are_bit_exact(timeframe, bar_size, availability):
    names = {f"X{i}": text for i, text in enumerate(BANDS)}
    definitions = {name: {"expression": text, "bar_size": bar_size} for name, text in names.items()}
    probes = list(names) if timeframe != bar_size else [f"If(IsNaN(C), NaN, {name})" for name in names]
    _exact(probes, _frame(timeframe, 1200 if timeframe == "1h" else 500), timeframe, data_definitions=definitions,
           use_library_data_block=True, **availability)


def _limit_book(text, clock, session=None):
    fields = dict(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1", qty_type="percent",
                  quantity=.1, max_positions=3, decision_timeframe=clock)
    if clock == "1w":  # the legacy weekly path has market orders only: the fractional share count reads the value
        fields.update(qty_type="shares", quantity=1, quantity_expr=f"1 + 0.001 * ({text})")
    else:
        fields["entry_limit"] = f"C - 0.001 * ({text})"
    if session:
        fields["session"] = session
    return [AdvancedStrategy(**fields)]


def _rust_bars(symbol, exit_timestamp, bars_held):
    """A Rust-only hand value: the trade of `symbol` exiting at `exit_timestamp` reports `bars_held` (KNOWN_BUGS
    Daily-Intraday-1 case 5: a day without a bar of the symbol does not count; [PY] counts it)."""
    def selects(piece):
        stamp = pd.Timestamp(piece["exit_timestamp"])
        return piece["symbol"] == symbol and (stamp.tz_convert(None) if stamp.tz else stamp) == pd.Timestamp(exit_timestamp)
    return ExpectedDifference(candidate_values={"bars_held": bars_held}, predicate=selects)


def _exact_backtest(text, frame, timeframe, clock, rust_only=(), **options):
    options = {**OFF, "timeframe": timeframe, "allocator_mode": "realtest", "liquidate_on_end": True, **options}
    session = "s" if "sessions" in options else None
    reference = run_backtest(_limit_book(text, clock, session), frame.copy(deep=True), 1e5, dict(options))
    candidate = run_backtest(_limit_book(text, clock, session), frame.copy(deep=True), 1e5, {**options, "core": "rust"})
    row = candidate[0] if isinstance(candidate, list) else candidate
    assert row["core_path"] == "rust", row.get("core_fallback")
    assert len(row["trades"]) > 50
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", exact=True, expected=[*case1, *rust_only])
    assert report.passed, report.text()


@pytest.mark.parametrize("text", ["EMA(C,10)", "Sum(C,5)", "RSI(5)", "StdDev(C,10)", *BANDS])
def test_daily_strategy_on_hourly_bars_is_bit_exact(text):
    # GAP has no bar from 1/14 to 1/18: its 1/13 long holds one close (1/13) when it exits on 1/19's first bar
    _exact_backtest(text, _frame("1h", 1000, day_edges=True), "1h", "1d",
                    rust_only=[_rust_bars("GAP", "2022-01-19 00:00", 1)])


@pytest.mark.parametrize("text", ["EMA(C,10)", "PercentRank(C,5)", "StdDev(10)", "BBBot(10,2)"])
def test_weekly_strategy_on_daily_bars_is_bit_exact(text):
    # Without the multi-week gap: a weekly entry right after one differs for a reason unrelated to precision (open).
    _exact_backtest(text, _frame("1d", 500, long_gap=False), "1d", "1w")


@pytest.mark.parametrize("text", ["EMA(C,10)", "Sum(C,5)", "BBTop(10,2)"])
def test_named_session_strategy_is_bit_exact(text):
    # GAP's 3/7 long holds only the 3/7 close before its data ends early (exit 3/15 11:00, no GAP bar 3/8 to 3/15)
    _exact_backtest(text, _frame("1h", 1000, session_hours=True, day_edges=True), "1h", "1d",
                    sessions={"s": "09:00 - 16:00"}, rust_only=[_rust_bars("GAP", "2023-03-15 11:00", 1)])


@pytest.mark.parametrize("text", ["MA(C,5)", "ATR(5)", "EMA(C,10)", "Highest(C,5)"])
@pytest.mark.parametrize("field", ["entry_setup", "setup_score", "exit_rule", "quantity_expr", "entry_limit"])
def test_daily_strategy_beside_a_weekly_one_reads_float32(text, field):
    # [PY] leaves a daily strategy beside a legacy weekly one on the base path (float32 indicators). The amplified
    # bit makes any last-bit difference change the trades; `C > 0` keeps the entry on rows with a bar.
    bit = f"(({text}) * 1000003) % 2"
    fields = dict(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2", qty_type="percent",
                  quantity=.1, max_positions=2)
    fields.update({"entry_setup": {"entry_setup": f"C > 0 and {bit} > 1"},
                   "setup_score": {"setup_score": bit, "max_positions": 1},
                   "exit_rule": {"exit_rule": f"BarsHeld >= 4 or (C > 0 and {bit} > 1)"},
                   "quantity_expr": {"qty_type": "shares", "quantity": 1, "quantity_expr": f"1 + 0.001 * ({text})"},
                   "entry_limit": {"entry_limit": f"C - 0.001 * ({text})"}}[field])
    weekly = dict(name="W", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1", qty_type="percent",
                  quantity=.05, max_positions=1, decision_timeframe="1w")
    frame = _frame("1d", 320)
    options = {**OFF, "timeframe": "1d", "allocator_mode": "realtest", "liquidate_on_end": True}
    build = lambda: [AdvancedStrategy(**fields), AdvancedStrategy(**weekly)]
    reference = run_backtest(build(), frame.copy(deep=True), 1e5, dict(options))
    candidate = run_backtest(build(), frame.copy(deep=True), 1e5, {**options, "core": "rust"})
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


@pytest.mark.parametrize("stop", ["HHV(H, 100)", "LLV(L, 36) * 1.01", "HHV(H, 10) - L + C", "MA(C, 3) * 1.0"])
def test_hourly_strategy_beside_a_daily_one_keeps_producer_values_in_a_price_field(stop):
    # In a clock context [PY] rewrites the test-clock strategy: a price field reads a published float64 request.
    frame = _frame("1h", 900, day_edges=True)
    options = {**OFF, "timeframe": "1h", "allocator_mode": "realtest", "liquidate_on_end": True}
    build = lambda: [AdvancedStrategy(name="Hr", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2",
                                      entry_stop=stop, qty_type="percent", quantity=.1, max_positions=2),
                     AdvancedStrategy(name="Day", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                                      qty_type="percent", quantity=.05, max_positions=1, decision_timeframe="1d")]
    reference = run_backtest(build(), frame.copy(deep=True), 1e5, dict(options))
    candidate = run_backtest(build(), frame.copy(deep=True), 1e5, {**options, "core": "rust"})
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
