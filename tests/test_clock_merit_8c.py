"""8c: native-clock merit rules found by the Rust clock probes, on the Python loop and the Numba core.

1. A NextClose exit decided in a period whose next period has no decision row (an empty weekend period of a 4h
   clock, a period missing its last bar) fills at the close of the next period that has one; before, the exit was
   lost there and the position held to the following decision (a Friday decision filled on Tuesday).
2. A written AllowMissingBar (True or False) carries a test-clock NextOpen/Intraday entry to the symbol's next bar on
   every intraday bar size, as native RealTest (tt_rules/amb_test_clock: 30m True/False/unset and 1h False all
   carry); unset keeps PhotonTest's default (no carry). Before, only 1h bars carried; 30m and 15m never.
3. A per-symbol Session plan routes a NextOpen order of a symbol without its execution bar as a common plan does
   (its first bar in the next period, carried further unless AllowMissingBar is False); before, it was dropped.
4/5. A NextClose exit rule decides nothing on a period without the symbol's bar (the clock's decision gate, as NextOpen
   and ThisClose exits): kept. The Rust core gates that source row too (P8-F; before, it read it ungated and the glue
   refused it).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.order_timing import build_next_close_source_rows
from tests.test_late_daily_missing_bar import _frame, _per_symbol_run

BASE = {"liquidate_on_end": True, "allocator_mode": "realtest", "selector_mode": "realtest"}


def _run(strategies, frame, options, path, monkeypatch=None):
    """One run on the Python loop ("off"), the Numba core ("auto") or the Rust core ("rust")."""
    import photontest.engine.run as run_module

    paths = []
    if monkeypatch is not None:
        real = run_module.run_simulation

        def tracked(portfolio, **kwargs):
            state = real(portfolio, **kwargs)
            paths.append(state.core_path)
            return state

        monkeypatch.setattr(run_module, "run_simulation", tracked)
    extra = {"core": "rust"} if path == "rust" else {"bar_core": path}
    result = run_backtest(strategies, frame, 1e7, {**BASE, **options, **extra})
    if monkeypatch is not None:
        assert paths == (["core"] if path == "auto" else [None])
    return result


def _stamp(value):
    if isinstance(value, (int, np.integer)):
        return int(value)
    stamp = pd.Timestamp(value)
    return str(stamp.tz_localize(None) if stamp.tzinfo is not None else stamp)


def _trades(result, name=None):
    rows = result if isinstance(result, list) else [result]
    row = next(r for r in rows if name is None or r.get("strategy_name") in (None, name))
    return sorted((t["symbol"], _stamp(t.get("entry_timestamp", t.get("entry_date"))),
                   _stamp(t.get("exit_timestamp", t.get("exit_date"))), t["bars_held"]) for t in row["trades"])


def _strict(reference, candidate):
    from photontest.engine.rust.compare import compare_results

    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row["core_path"] == "rust" for row in rows), rows[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    references = reference if isinstance(reference, list) else [reference]
    assert [r.get("build_warning_details", []) for r in references] == [r.get("build_warning_details", []) for r in rows]


# ---- 1. NextClose exits on a clock with periods without a decision row ----------------------------------------------

def test_next_close_exit_map_skips_periods_without_a_decision():
    decisions = np.asarray([False, True, False, False, False, True])
    periods = np.asarray([0, 0, 1, 1, 2, 2])
    # an entry is not placed without the next period's close; an exit waits for the next decided close
    assert build_next_close_source_rows(decisions, periods).tolist() == [-1] * 6
    assert build_next_close_source_rows(decisions, periods, exits=True).tolist() == [-1, -1, -1, -1, -1, 1]


def _h4(rule, hole, path, monkeypatch=None):
    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe="4h", session="s", symbols=["A", "GAP"],
                                entry_setup="BarDate == 20250106", entry_time="next_open", exit_rule=rule,
                                exit_time="next_close", qty_type="shares", quantity=10, max_positions=10)
    frame = _frame(set(), days=(6, 7, 8, 9, 10, 13, 14))
    if hole is not None:  # a period without its last bar on the whole grid: incomplete, no decision row
        frame = frame.drop([(pd.Timestamp(f"2025-01-{hole[0]:02d} {hole[1]:02d}:00"), s) for s in ("A", "GAP")])
    return _run([strategy], frame, {"timeframe": "1h", "sessions": {"s": "08:00 - 11:00"}}, path, monkeypatch)


# (rule, hole, exit stamp): Friday's decision fills at Monday's close (was Tuesday, past the weekend periods); a
# decision before an incomplete Wednesday fills at Thursday's close (was Friday's).
H4_CASES = [("BarDate >= 20250110", None, "2025-01-13 11:00:00"),
            ("BarDate >= 20250110", (8, 11), "2025-01-13 11:00:00"),
            ("BarsHeld >= 2", (8, 11), "2025-01-09 11:00:00")]


@pytest.mark.parametrize("path", ["off", "auto"])
@pytest.mark.parametrize("rule,hole,stamp", H4_CASES)
def test_4h_next_close_exit_fills_at_the_next_decided_close(rule, hole, stamp, path, monkeypatch):
    trades = _trades(_h4(rule, hole, path, monkeypatch))
    assert [t[2] for t in trades] == [stamp, stamp]


@pytest.mark.parametrize("rule,hole,stamp", H4_CASES)
def test_rust_runs_4h_next_close_exits_past_periods_without_a_decision(rule, hole, stamp):
    # the core already reads the previous decision row; the glue refusal of P8-D is gone
    _strict(_h4(rule, hole, "off"), _h4(rule, hole, "rust"))


# ---- 2. Test-clock AllowMissingBar carry ----------------------------------------------------------------------------

def _amb(bar, allow_missing_bar, path, mixed=False, monkeypatch=None, named=False, **fields):
    step = pd.Timedelta(bar.replace("m", "min"))
    days = pd.bdate_range("2025-01-06", periods=5)
    rows = []
    for d in days:
        for k in range(3):
            for symbol, base in (("A", 50.0), ("GAP", 20.0)):
                if symbol == "GAP" and d == days[2] and k == 1:
                    continue  # GAP misses the bar its order executes on
                price = base * (1 + 0.01 * ((len(rows) * 7) % 5 - 2))
                rows.append((d + pd.Timedelta(hours=10) + k * step, symbol, price, price * 1.01, price * .99, price,
                             1000.))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame = frame.sort_index()
    frame.attrs.update(timeframe=bar, bar_label="end")
    strategies = [AdvancedStrategy(name="T", side="long", symbols=["A", "GAP"], entry_setup="BarNum == 7",
                                   exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10, max_positions=5,
                                   allow_missing_bar=allow_missing_bar, **fields)]
    if mixed:  # a Daily strategy makes the run clock-managed
        strategies.append(AdvancedStrategy(name="D", side="long", decision_timeframe="1d", symbols=["A"],
                                           entry_setup="False", exit_rule="False", qty_type="shares", quantity=1))
    options = {"timeframe": bar, "bar_label": "end", "bars_per_session": 3, "time_index_guard": "off"}
    if named:  # the test-clock strategy on a named Session of the test's bar size (its native clock)
        window = [str(pd.Timestamp("2025-01-06 10:00") + k * step)[11:16] for k in (-1, 2)]
        strategies[0] = dataclasses.replace(strategies[0], decision_timeframe=bar, session="s")
        options["sessions"] = {"s": f"{window[0]} - {window[1]}"}
    return _run(strategies, frame, options, path, monkeypatch)


@pytest.mark.parametrize("path", ["off", "auto"])
@pytest.mark.parametrize("allow_missing_bar", [True, None, False])
@pytest.mark.parametrize("bar", ["1h", "30m", "15m"])
def test_written_allow_missing_bar_carries_on_every_bar_size(bar, allow_missing_bar, path, monkeypatch):
    symbols = {t[0] for t in _trades(_amb(bar, allow_missing_bar, path, monkeypatch=monkeypatch))}
    assert symbols == ({"A"} if allow_missing_bar is None else {"A", "GAP"})


@pytest.mark.parametrize("fields", [{}, {"entry_stop": "H"}])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("allow_missing_bar", [True, None, False])
@pytest.mark.parametrize("bar", ["1h", "30m"])
def test_rust_matches_the_test_clock_allow_missing_bar_carry(bar, allow_missing_bar, mixed, fields):
    # the core carries a written AllowMissingBar, True and False (P8-F: False was refused)
    _strict(_amb(bar, allow_missing_bar, "off", mixed, **fields), _amb(bar, allow_missing_bar, "rust", mixed, **fields))


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("allow_missing_bar", [True, None, False])
@pytest.mark.parametrize("bar", ["1h", "30m", "15m"])
def test_rust_matches_the_named_session_test_clock_allow_missing_bar_carry(bar, allow_missing_bar, mixed):
    # a named Session clock of the test's bar size carries as the plain test clock (P8-F: the core carried True on a
    # 1h one only; the glue refused True on other bar sizes and False)
    reference = _amb(bar, allow_missing_bar, "off", mixed, named=True)
    assert {t[0] for t in _trades(reference, "T")} == ({"A"} if allow_missing_bar is None else {"A", "GAP"})
    _strict(reference, _amb(bar, allow_missing_bar, "rust", mixed, named=True))


# ---- 3. Per-symbol Session plans -------------------------------------------------------------------------------------

# GAP misses its execution bar (1/9 09:00): it fills at its next bar that day; missing the whole remaining day it
# carries to the next day unless AllowMissingBar is False (as on a common plan).
PER_SYMBOL = [({(9, 9)}, None, "2025-01-09 09:00:00"), ({(9, 9)}, False, "2025-01-09 09:00:00"),
              ({(9, 9), (9, 10)}, None, "2025-01-10 08:00:00"), ({(9, 9), (9, 10)}, False, None)]


@pytest.mark.parametrize("path", ["off", "auto"])
@pytest.mark.parametrize("gap_missing,allow_missing_bar,fill", PER_SYMBOL)
def test_per_symbol_plan_routes_an_order_without_its_execution_bar(gap_missing, allow_missing_bar, fill, path,
                                                                   monkeypatch):
    import tests.test_late_daily_missing_bar as module

    real = module.run_backtest
    monkeypatch.setattr(module, "run_backtest",
                        lambda s, f, c, o: real(s, f, c, {**o, "bar_core": path}))
    trades = {t["symbol"]: _stamp(t["entry_timestamp"]) for t in _per_symbol_run(gap_missing, "BarsHeld >= 2",
                                                                               allow_missing_bar)["trades"]}
    assert trades.get("GAP") == fill
    assert trades["A"] == "2025-01-09 08:00:00"


# ---- 4/5 and the Daily NextClose gate ---------------------------------------------------------------------------------

def _daily_gate(missing, path, monkeypatch=None):
    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe="1d", session="s", symbols=["A", "GAP"],
                                entry_setup="BarDate == 20250106", entry_time="next_open", exit_rule="BarsHeld >= 4",
                                exit_time="next_close", qty_type="shares", quantity=10, max_positions=10)
    frame = _frame(missing, days=(6, 7, 8, 9, 10, 13, 14))
    return _run([strategy], frame, {"timeframe": "1h", "sessions": {"s": "08:00 - 11:00"}}, path, monkeypatch)


@pytest.mark.parametrize("path", ["off", "auto"])
def test_daily_next_close_exit_is_not_decided_on_a_day_without_the_symbol_bar(path, monkeypatch):
    # GAP lacks 1/9: the 1/9 decision (BarsHeld 4 at the 1/10 close) is no decision for GAP; it exits from 1/10's
    trades = _trades(_daily_gate({(9, 9), (9, 10), (9, 11)}, path, monkeypatch))
    assert [(t[0], t[2]) for t in trades] == [("A", "2025-01-10 11:00:00"), ("GAP", "2025-01-13 11:00:00")]


# W5 #6 (KNOWN_BUGS Daily-Intraday-1) Rust-only hand values, (exit timestamp, exit price, Bars) per symbol. A Daily
# NextClose rule is read during its fill row and counts the day closes held before that row (case 3, as ThisClose):
# A (closes 1/7, 1/8, 1/9, 1/10) reads 4 on the 1/13 last row, [PY] on 1/10 counting that row's own close. Without
# GAP's 1/9 the empty day does not count (case 5): GAP reads 4 on 1/14. Bars count the closes before the exit row.
NEXT_CLOSE_GATE_RUST = {"A": ("2025-01-13 11:00:00", 130.11, 4), "GAP": ("2025-01-13 11:00:00", 130.11, 4)}
NEXT_CLOSE_GATE_RUST_EMPTY_DAY = {"GAP": ("2025-01-14 11:00:00", 140.11, 4)}


@pytest.mark.parametrize("missing", [{(9, 9), (9, 10), (9, 11)}, {(9, 9)}])
def test_rust_gates_a_next_close_source_row_without_the_symbol_bar(missing):
    # the core decided GAP's exit on the 1/9 row (a silent mismatch on main, then refused); P8-F gates it as [PY].
    # One missing bar keeps the day's bar. W5 #6: [PY] runs the rule as `BarsHeld >= 5` (python_close_rule_plus_one,
    # case 3) beside Rust's hand-checked exits; A's Bars on the 1/13 last row is one lower on Rust (case 1).
    from photontest.engine.rust.compare import compare_results
    from tests.rust_core_reference import daily_last_row_bars_held, python_close_rule_plus_one

    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe="1d", session="s", symbols=["A", "GAP"],
                                entry_setup="BarDate == 20250106", entry_time="next_open", exit_rule="BarsHeld >= 4",
                                exit_time="next_close", qty_type="shares", quantity=10, max_positions=10)
    frame = _frame(missing, days=(6, 7, 8, 9, 10, 13, 14))
    options = {"timeframe": "1h", "sessions": {"s": "08:00 - 11:00"}}
    reference = _run(python_close_rule_plus_one([strategy]), frame, options, "off")
    candidate = _daily_gate(missing, "rust")
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    want = {**NEXT_CLOSE_GATE_RUST, **(NEXT_CLOSE_GATE_RUST_EMPTY_DAY if (9, 11) in missing else {})}
    assert len(candidate["trades"]) == 2
    assert {t["symbol"]: (_stamp(t["exit_timestamp"]), round(float(t["exit_price"]), 2), t["bars_held"])
            for t in candidate["trades"]} == want
    case_1 = daily_last_row_bars_held(reference, candidate, frame, options)
    python = {t["symbol"]: t for t in reference["trades"]}
    rust = {t["symbol"]: t for t in candidate["trades"]}
    if (9, 11) not in missing:  # same exits: strict, with case 1's Bars waiver
        report = compare_results(reference, candidate, kind="case", expected=case_1)
        assert report.passed, report.text()
        assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])
        return
    # GAP's exit moves by case 5: A stays strict field by field, its Bars one lower on Rust (case 1); the held-position
    # data-gap warning follows GAP's holding, every other warning is strict.
    assert any(e.predicate({**rust["A"], "strategy": "S"}) for e in case_1)
    assert {k: v for k, v in python["A"].items() if k != "bars_held"} == {
        k: v for k, v in rust["A"].items() if k != "bars_held"}
    assert python["A"]["bars_held"] == rust["A"]["bars_held"] + 1
    warnings = [[w for w in row.get("build_warning_details", [])
                 if not (w["handler"] == "symbol_data_gap" and w["symbol"] == "GAP")] for row in (reference, candidate)]
    assert warnings[0] == warnings[1]


def test_rust_fills_a_queued_4h_next_close_exit_at_the_symbol_next_close():
    # GAP lacks 1/8 11:00, the close its NextClose exit decided on 1/7 fills at: [PY] queues it to GAP's next close
    # (1/9 09:00, any row on an intraday clock); the core waited for the next decision row (1/9 11:00), hidden by the
    # glue's NextClose gate refusal until P8-F
    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe="4h", session="s", symbols=["A", "GAP"],
                                entry_setup="BarDate == 20250106", entry_time="next_open",
                                exit_rule="BarDate >= 20250107", exit_time="next_close", qty_type="shares",
                                quantity=10, max_positions=10)
    run = lambda core: _run([strategy], _frame({(8, 11)}, days=(6, 7, 8, 9, 10)),
                            {"timeframe": "1h", "sessions": {"s": "08:00 - 11:00"}}, core)
    reference = run("off")
    assert [(t[0], t[2]) for t in _trades(reference)] == [("A", "2025-01-08 11:00:00"), ("GAP", "2025-01-09 09:00:00")]
    _strict(reference, run("rust"))


def _calendar_next_close(clock, gap_days, path):
    days = pd.bdate_range("2025-01-06", "2025-04-30")
    rows = []
    for n, stamp in enumerate(d + pd.Timedelta(hours=h) for d in days for h in (10, 11, 12)):
        for symbol, base in (("A", 50.0), ("GAP", 20.0)):
            if symbol == "GAP" and str(stamp.date()) in gap_days:
                continue
            price = base * (1 + 0.01 * ((n * 7) % 5 - 2))
            rows.append((stamp, symbol, price, price * 1.01, price * .99, price, 1000.))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame = frame.sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe=clock, symbols=["A", "GAP"],
                                entry_setup="BarNum == 1", entry_time="next_open", exit_rule="BarsHeld >= 1",
                                exit_time="next_close", qty_type="shares", quantity=10, max_positions=10)
    options = {"timeframe": "1h", "bar_label": "end", "bars_per_session": 3, "time_index_guard": "off"}
    return _run([strategy], frame, options, path)


# GAP lacks the last day (or week) of the Weekly/Monthly period its NextClose exit fills in: [PY] fills at its last
# close in that period (period_close_start_rows), or a whole period later; the core looked back only to the day's
# first row and queued the exit to the next period end (silent on main for the last-day cases; the last-week case was
# refused by the 8c gate)
@pytest.mark.parametrize("clock,gap_days,gap_exit", [
    ("1w", ["2025-01-17"], "2025-01-17 12:00:00"),
    ("1w", [f"2025-01-{d}" for d in range(13, 18)], "2025-01-31 12:00:00"),
    ("1mo", ["2025-03-31"], "2025-03-31 12:00:00"),
])
def test_rust_fills_a_calendar_next_close_exit_at_the_period_last_close(clock, gap_days, gap_exit):
    reference = _calendar_next_close(clock, gap_days, "off")
    assert dict((t[0], t[2]) for t in _trades(reference))["GAP"] == gap_exit
    _strict(reference, _calendar_next_close(clock, gap_days, "rust"))
