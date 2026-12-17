"""A Daily AllowMissingBar NextOpen entry on hourly bars without a declared session end (D17/Q6):
the day is published on the next day's first bar, and the decision still needs the symbol's bar
where the decided day ends, not on that publication row (RealTest decides at the day's end).

Before, a symbol missing the next day's first bar (or the whole next day) lost the decision on
loop and core (and the Rust core checked the publication row).
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.rust_core_reference import daily_last_row_bars_held, python_close_rule_plus_one


def _frame(missing, days=(6, 7, 8, 9)):
    rows = []
    for day in days:
        for hour in (9, 10, 11):
            for symbol in ("A", "GAP"):
                if symbol == "GAP" and (day, hour) in missing:
                    continue
                price = 10 * day + hour / 100
                rows.append((pd.Timestamp(f"2025-01-{day:02d} {hour:02d}:00"), symbol,
                             price, price + .5, price - .5, price, 1000.))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame = frame.sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _run(missing, monkeypatch, **options):
    import photontest.engine.run as run_module

    real, paths = run_module.run_simulation, []

    def tracked(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", tracked)
    strategy = AdvancedStrategy(name="S", side="long", decision_timeframe="1d", symbols=["A", "GAP"],
                                entry_setup="BarDate == 20250107", entry_time="next_open", exit_rule="False",
                                qty_type="shares", quantity=10, max_positions=10, allow_missing_bar=True)
    result = run_backtest([strategy], _frame(missing), initial_capital=1e7, options={
        "timeframe": "1h", "liquidate_on_end": True, "rt_source_lifecycle": True,
        "allocator_mode": "realtest", "selector_mode": "realtest", "working_orders_mode": "creation_time",
        **options})
    row = result[0] if isinstance(result, list) else result
    return {t["symbol"]: (t["entry_timestamp"], round(float(t["entry_price"]), 2)) for t in row["trades"]}, paths, row


# GAP's fill: day 8's 10:00 bar (start label 09:00), or day 9's first bar when day 8 is missing.
CASES = [({(8, 9)}, (pd.Timestamp("2025-01-08 09:00"), 80.1)),
         ({(8, 9), (8, 10), (8, 11)}, (pd.Timestamp("2025-01-09 08:00"), 90.09))]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("missing,fill", CASES)
def test_late_daily_decision_reads_the_decided_day_bar(missing, fill, bar_core, monkeypatch):
    trades, paths, _ = _run(missing, monkeypatch, bar_core=bar_core)
    assert paths == (["core"] if bar_core == "auto" else [None])
    assert trades == {"A": (pd.Timestamp("2025-01-08 09:00"), 80.1), "GAP": fill}


# 1e item 6: a symbol missing the decided day's last bar (but not the whole day) still decides with
# AllowMissingBar: its Daily bar is built from the bars it has, and it fills at its next bar.
# GAP's fill: (late: decided on the 1/8 first bar, declared: at 1/7 11:00); open fills are stamped at the bar start.
MISSING_LAST_BAR = [
    ({(7, 11)}, {"late": ("2025-01-08 09:00", 80.1), "declared": ("2025-01-08 08:00", 80.09)}),
    ({(7, 11), (8, 9)}, {"late": ("2025-01-08 09:00", 80.1), "declared": ("2025-01-08 09:00", 80.1)}),
    ({(7, 10), (7, 11), (8, 9), (8, 10)}, {"late": ("2025-01-08 10:00", 80.11),
                                         "declared": ("2025-01-08 10:00", 80.11)}),
]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("declared", [False, True], ids=["late", "declared"])
@pytest.mark.parametrize("missing,fill", MISSING_LAST_BAR)
def test_daily_allow_missing_bar_decides_without_the_days_last_bar(missing, fill, declared, bar_core, monkeypatch):
    options = {"bar_core": bar_core, **({"bars_per_session": 3} if declared else {})}
    trades, paths, _ = _run(missing, monkeypatch, **options)
    assert paths == (["core"] if bar_core == "auto" else [None])
    kind = "declared" if declared else "late"
    assert trades["A"] == {"late": (pd.Timestamp("2025-01-08 09:00"), 80.1),
                           "declared": (pd.Timestamp("2025-01-08 08:00"), 80.09)}[kind]
    assert trades["GAP"] == (pd.Timestamp(fill[kind][0]), fill[kind][1])


# Rust: the cases above, the decided day's last bar missing (1e item 6, late and declared), and the whole next
# day missing (the decided day intact).
RUST_CASES = ([(missing, {}) for missing, _ in CASES] + [(set(), {})]
              + [(missing, options) for missing, _ in MISSING_LAST_BAR for options in ({}, {"bars_per_session": 3})])


@pytest.mark.parametrize("missing,options", RUST_CASES)
def test_rust_matches_python_on_the_decided_day_bar(missing, options, monkeypatch):
    from photontest.engine.rust.compare import compare_results

    trades, _, reference = _run(missing, monkeypatch, **options)
    rust_trades, _, candidate = _run(missing, monkeypatch, core="rust", **options)
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    # KNOWN_BUGS Daily-Intraday-1 case 1: the closing liquidation on the declared day's last row reads one Bars less
    # on Rust; every other field stays strict.
    report = compare_results(reference, candidate, kind="case",
                             expected=daily_last_row_bars_held(reference, candidate, _frame(missing), options))
    assert report.passed, report.text()
    assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])
    assert rust_trades == trades


@pytest.mark.parametrize("missing", [{(8, 9), (8, 10)}, {(8, 9), (8, 10), (8, 11)}])
@pytest.mark.parametrize("entry", [{"entry_stop": "L"}, {"entry_limit": "C * 1.5"}])
def test_rust_carries_a_late_daily_price_order_to_the_symbol_bar(entry, missing):
    # A late (Q6) Daily AllowMissingBar stop or limit order whose execution row has no bar of the symbol carries to
    # its next bar ([PY] compiler carry_missing covers every NextOpen entry); the Rust native plan dropped it.
    from photontest.engine.rust.compare import compare_results

    build = lambda: [AdvancedStrategy(name="S", side="long", decision_timeframe="1d", symbols=["A", "GAP"],
                                      entry_setup="BarDate == 20250107", exit_rule="False", qty_type="shares",
                                      quantity=10, max_positions=10, allow_missing_bar=True, **entry)]
    options = {"timeframe": "1h", "liquidate_on_end": True, "rt_source_lifecycle": True,
               "allocator_mode": "realtest", "selector_mode": "realtest", "working_orders_mode": "creation_time"}
    reference = run_backtest(build(), _frame(missing), 1e7, dict(options))
    candidate = run_backtest(build(), _frame(missing), 1e7, {**options, "core": "rust"})
    reference, candidate = (row[0] if isinstance(row, list) else row for row in (reference, candidate))
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    assert "GAP" in {t["symbol"] for t in reference["trades"]}
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])


# P8-D item 1: a Daily exit rule is decided only where the symbol has a Daily bar in the day the decision row
# publishes ([PY] __strategy_clock_decision_1d, 1e item 5 "no bar => no exit decision"). GAP, held from 1/7, misses
# the whole of 1/8 (missing1: and 1/9 11:00): Rust once decided its exit on 1/8 (on the late publication row 1/9
# 09:00, or on the declared or named day's last row) and sold a day early.
EXIT_GATE_SHAPES = {"late": ({}, {}), "declared": ({"bars_per_session": 3}, {}),
                    "named": ({"sessions": {"s": "08:00 - 11:00"}}, {"session": "s"})}

# W5 #6 (KNOWN_BUGS Daily-Intraday-1) Rust-only hand values, (exit timestamp, exit price, Bars) per symbol, by the rule
# on merit: a day counts for a symbol when it has a close in it (the empty 1/8 never counts: case 5; 1/9 without its
# 11:00 bar counts: case 2); a read during a row (the trade's Bars, a ThisClose rule) counts the day closes held before
# that row, so a ThisClose `BarsHeld >= k` exits a day later than [PY] (case 3) and a last-row exit reads one Bars
# less (case 1); a late day (no declared end) counts on the next day's first row that publishes it. "day_end" is the
# declared and the named clock (each day decides on its 11:00 row; open fills are stamped at the bar start).
# Late, BarsHeld >= 1, NextOpen: the exit decided on the 1/8 09:00 row (publishing 1/7) carries over GAP's empty 1/8 to
# its next bar's open (KNOWN_BUGS "Exit carried over an empty day"); [PY] drops it there and sells on 1/10.
EXIT_GATE_RUST = {
    ("day_end", "BarsHeld >= 1", "next_open"): {"A": ("2025-01-08 08:00", 80.09, 1),
                                                "GAP": ("2025-01-09 08:00", 90.09, 1)},
    ("day_end", "BarsHeld >= 2", "next_open"): {"A": ("2025-01-09 08:00", 90.09, 2),
                                                "GAP": ("2025-01-10 08:00", 100.09, 2)},
    ("day_end", "BarDate >= 20250108", "next_open"): {"A": ("2025-01-09 08:00", 90.09, 2),
                                                      "GAP": ("2025-01-10 08:00", 100.09, 2)},
    ("day_end", "BarsHeld >= 1", "this_close"): {"A": ("2025-01-08 11:00", 80.11, 1),
                                                 "GAP": ("2025-01-09 11:00", 90.11, 1)},
    ("day_end", "BarsHeld >= 2", "this_close"): {"A": ("2025-01-09 11:00", 90.11, 2),
                                                 "GAP": ("2025-01-10 11:00", 100.11, 2)},
    ("day_end", "BarDate >= 20250108", "this_close"): {"A": ("2025-01-08 11:00", 80.11, 1),
                                                       "GAP": ("2025-01-09 11:00", 90.11, 1)},
    ("late", "BarsHeld >= 1", "next_open"): {"A": ("2025-01-08 09:00", 80.1, 1),
                                             "GAP": ("2025-01-09 08:00", 90.09, 1)},
    ("late", "BarsHeld >= 2", "next_open"): {"A": ("2025-01-09 09:00", 90.1, 2),
                                             "GAP": ("2025-01-10 09:00", 100.1, 2)},
    ("late", "BarDate >= 20250108", "next_open"): {"A": ("2025-01-09 09:00", 90.1, 2),
                                                   "GAP": ("2025-01-10 09:00", 100.1, 2)},
    ("late", "BarsHeld >= 1", "this_close"): {"A": ("2025-01-08 09:00", 80.09, 1),
                                              "GAP": ("2025-01-10 09:00", 100.09, 2)},
    ("late", "BarsHeld >= 2", "this_close"): {"A": ("2025-01-09 09:00", 90.09, 2),
                                              "GAP": ("2025-01-10 09:00", 100.09, 2)},
    ("late", "BarDate >= 20250108", "this_close"): {"A": ("2025-01-09 09:00", 90.09, 2),
                                                    "GAP": ("2025-01-10 09:00", 100.09, 2)},
}
# Without its 1/9 11:00 bar GAP's ThisClose exit on the 1/9 decision row fills at its last close, 90.10 (both cores).
EXIT_GATE_RUST_MISSING_TAIL = {("day_end", "BarsHeld >= 1", "this_close"): {"GAP": ("2025-01-09 11:00", 90.1, 1)},
                               ("day_end", "BarDate >= 20250108", "this_close"): {"GAP": ("2025-01-09 11:00", 90.1, 1)}}


@pytest.mark.parametrize("missing", [{(8, 9), (8, 10), (8, 11)}, {(8, 9), (8, 10), (8, 11), (9, 11)}])
@pytest.mark.parametrize("exit_time", ["next_open", "this_close"])
@pytest.mark.parametrize("rule", ["BarsHeld >= 1", "BarsHeld >= 2", "BarDate >= 20250108"])
@pytest.mark.parametrize("shape", sorted(EXIT_GATE_SHAPES))
def test_rust_decides_a_daily_exit_only_on_a_day_with_the_symbol_bar(shape, rule, exit_time, missing):
    from photontest.engine.rust.compare import ExpectedDifference, compare_results

    options, fields = EXIT_GATE_SHAPES[shape]
    build = lambda: [AdvancedStrategy(name="S", side="long", decision_timeframe="1d", symbols=["A", "GAP"],
                                      entry_setup="BarDate == 20250106", entry_time="next_open", exit_rule=rule,
                                      exit_time=exit_time, qty_type="shares", quantity=10, max_positions=10,
                                      **fields)]
    options = {"timeframe": "1h", "liquidate_on_end": True, "allocator_mode": "realtest",
               "selector_mode": "realtest", **options}
    frame = _frame(missing, days=(6, 7, 8, 9, 10, 13))
    clock = "late" if shape == "late" else "day_end"
    # [PY] beside it: on a day deciding on its own last row a ThisClose `BarsHeld >= k` runs as k + 1 (case 3), so
    # Rust and [PY] decide alike wherever the rules agree.
    reference = run_backtest(python_close_rule_plus_one(build()) if clock == "day_end" else build(), frame, 1e7,
                             dict(options))
    candidate = run_backtest(build(), frame, 1e7, {**options, "core": "rust"})
    reference, candidate = (row[0] if isinstance(row, list) else row for row in (reference, candidate))
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    want = dict(EXIT_GATE_RUST[clock, rule, exit_time])
    if (9, 11) in missing:
        want.update(EXIT_GATE_RUST_MISSING_TAIL.get((clock, rule, exit_time), {}))
    got = {t["symbol"]: (str(pd.Timestamp(t["exit_timestamp"]))[:16], round(float(t["exit_price"]), 2), t["bars_held"])
           for t in candidate["trades"]}
    assert len(candidate["trades"]) == 2 and got == want

    assert "GAP" in {t["symbol"] for t in reference["trades"]}
    python = {t["symbol"]: t for t in reference["trades"]}
    rust = {t["symbol"]: t for t in candidate["trades"]}
    case_1 = daily_last_row_bars_held(reference, candidate, frame, options)
    gap = {**rust["GAP"], "strategy": "S"}
    same_gap_exit = (python["GAP"]["exit_timestamp"], python["GAP"]["exit_price"]) == (rust["GAP"]["exit_timestamp"],
                                                                                      rust["GAP"]["exit_price"])
    # A held-position data-gap warning follows GAP's holding, so it moves with GAP's exit; every other one is strict.
    warnings = [[w for w in row.get("build_warning_details", [])
                 if same_gap_exit or not (w["handler"] == "symbol_data_gap" and w["symbol"] == "GAP")]
                for row in (reference, candidate)]
    assert warnings[0] == warnings[1]
    if same_gap_exit:
        # Same exits: strict compare, A with case 1's Bars waiver, GAP's Bars as the hand value above.
        expected = [e for e in case_1 if not e.predicate(gap)]
        if python["GAP"]["bars_held"] != rust["GAP"]["bars_held"]:
            expected.append(ExpectedDifference(candidate_values={"bars_held": want["GAP"][2]}, strategy="S",
                                               symbol="GAP", entry_timestamp=rust["GAP"]["entry_timestamp"]))
        report = compare_results(reference, candidate, kind="case", expected=expected)
        assert report.passed, report.text()
    else:
        # GAP's exit moves by the rule (case 2, case 3 over the empty day, or the carried exit): A, with every bar,
        # stays strict field by field, its Bars one lower on Rust only where case 1 applies.
        a_case_1 = any(e.predicate({**rust["A"], "strategy": "S"}) for e in case_1)
        assert {k: v for k, v in python["A"].items() if k != "bars_held"} == {
            k: v for k, v in rust["A"].items() if k != "bars_held"}
        assert python["A"]["bars_held"] == rust["A"]["bars_held"] + a_case_1


# P8-D 4h: the same gate on an intraday native clock (a 4h clock over a named session's hourly bars), whose period
# bar needs every base bar ([PY] strategy_clock._scheduled_period_aggregates): GAP missing any bar of a period has no
# decision there. Its exit rule reads BarsHeld from the prior close's counter (decision rows where the symbol has its
# close, the fill starting at 0: [PY] _entry_bars_held, bars_held_rule_open without same_cadence_hourly); Rust decided
# on every decision row and counted every decision row from 1.
@pytest.mark.parametrize("missing", [{(8, 10)}, {(8, 9), (8, 10), (8, 11)}, {(7, 11), (8, 9)}, {(7, 10), (9, 11)}])
@pytest.mark.parametrize("exit_time", ["next_open", "this_close"])
@pytest.mark.parametrize("rule", ["C > 0", "BarsHeld >= 1", "BarsHeld >= 2"])
def test_rust_decides_a_4h_exit_only_on_a_period_with_every_symbol_bar(rule, exit_time, missing):
    from photontest.engine.rust.compare import compare_results

    build = lambda: [AdvancedStrategy(name="S", side="long", decision_timeframe="4h", session="s",
                                      symbols=["A", "GAP"], entry_setup="BarDate == 20250106", entry_time="next_open",
                                      exit_rule=rule, exit_time=exit_time, qty_type="shares", quantity=10,
                                      max_positions=10)]
    options = {"timeframe": "1h", "liquidate_on_end": True, "allocator_mode": "realtest", "selector_mode": "realtest",
               "sessions": {"s": "08:00 - 11:00"}}
    frame = _frame(missing, days=(6, 7, 8, 9, 10, 13))
    reference = run_backtest(build(), frame, 1e7, dict(options))
    candidate = run_backtest(build(), frame, 1e7, {**options, "core": "rust"})
    reference, candidate = (row[0] if isinstance(row, list) else row for row in (reference, candidate))
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    assert "GAP" in {t["symbol"] for t in reference["trades"]}
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])


# P8-D 4h, NextClose: [PY] filled a NextClose exit decided in period p at the close of period p + 1 and lost it when
# p + 1 had no decision row (the empty weekend periods of a 4h clock, an incomplete period: here 1/8 or 1/10 without
# its last bar on the whole grid). 8c: it fills at the close of the next period that has a decision row, as the core
# read it (the previous decision row); the refusal is gone.
@pytest.mark.parametrize("days,hole", [((6, 7, 8, 9), (8, 11)), ((6, 7, 8, 9), (7, 11)), ((8, 9, 10, 13), None)])
def test_rust_matches_4h_next_close_exits_where_the_next_period_has_no_decision(days, hole):
    from photontest.engine.rust.compare import compare_results

    build = lambda: [AdvancedStrategy(name="S", side="long", decision_timeframe="4h", session="s",
                                      symbols=["A", "GAP"], entry_setup="BarDate == 20250106 Or BarDate == 20250108",
                                      entry_time="next_open", exit_rule="BarsHeld >= 1", exit_time="next_close",
                                      qty_type="shares", quantity=10, max_positions=10)]
    options = {"timeframe": "1h", "liquidate_on_end": True, "allocator_mode": "realtest", "selector_mode": "realtest",
               "sessions": {"s": "08:00 - 11:00"}}
    frame = _frame(set(), days=days)
    if hole is not None:
        frame = frame.drop([(pd.Timestamp(f"2025-01-{hole[0]:02d} {hole[1]:02d}:00"), s) for s in ("A", "GAP")])
    reference = run_backtest(build(), frame, 1e7, dict(options))
    candidate = run_backtest(build(), frame, 1e7, {**options, "core": "rust"})
    reference, candidate = (row[0] if isinstance(row, list) else row for row in (reference, candidate))
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


# 8c: GAP missing 1/8 10:00 has no 4h bar on 1/8, so [PY] decides no NextClose exit for it on that row (the clock's
# decision gate); the core read it ungated (with BarsHeld >= 2 the exit had already filled, so this case agreed; with
# BarsHeld >= 3 GAP exited a day early, silently on main; then refused). P8-F: the core gates it; strict.
@pytest.mark.parametrize("rule", ["BarsHeld >= 2", "BarsHeld >= 3"])
@pytest.mark.parametrize("missing", [set(), {(8, 10)}])
def test_rust_runs_4h_next_close_exits_where_every_next_period_decides(missing, rule):
    from photontest.engine.rust.compare import compare_results

    build = lambda: [AdvancedStrategy(name="S", side="long", decision_timeframe="4h", session="s",
                                      symbols=["A", "GAP"], entry_setup="BarDate == 20250106", entry_time="next_open",
                                      exit_rule=rule, exit_time="next_close", qty_type="shares",
                                      quantity=10, max_positions=10)]
    options = {"timeframe": "1h", "liquidate_on_end": True, "allocator_mode": "realtest", "selector_mode": "realtest",
               "sessions": {"s": "08:00 - 11:00"}}
    frame = _frame(missing, days=(6, 7, 8, 9, 10))
    reference = run_backtest(build(), frame, 1e7, dict(options))
    candidate = run_backtest(build(), frame, 1e7, {**options, "core": "rust"})
    reference, candidate = (row[0] if isinstance(row, list) else row for row in (reference, candidate))
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])


# P8-D 4h, entries ([PY] strategy_clock._scheduled_period_aggregates, compiler.py build_missing_bar_source_rows,
# strategy_clock.entry_budget_owner_rows):
# - "start": GAP's data starts after the grid's first bar, so its first 4h period lacks a bar and has no decision;
#   the core counted only the symbol's own rows and decided there.
# - "carry": GAP misses 1/7 entirely; its NextOpen order carries to its next bar (also with AllowMissingBar True,
#   whose Daily-only route does not apply to a 4h clock); the core dropped it at the end of the execution period.
# (A StatsGroup MaxEntries on a 4h clock now gets [PY]'s period budget owner, glue _late_group_budget_owners; its
# control is the 4h sweep, seeds 18 and 347.)
ENTRY_4H = {
    "start": ({(6, 9)}, {}, None),
    "carry": ({(7, 9), (7, 10), (7, 11)}, {}, None),
    "carry_amb": ({(7, 9), (7, 10), (7, 11)}, {"allow_missing_bar": True}, None),
}


@pytest.mark.parametrize("case", sorted(ENTRY_4H))
def test_rust_matches_python_on_4h_entries_over_gappy_symbols(case):
    from photontest.engine.rust.compare import compare_results

    missing, fields, groups = ENTRY_4H[case]
    build = lambda: [AdvancedStrategy(name="S", side="long", decision_timeframe="4h", session="s",
                                      symbols=["A", "GAP"], entry_setup="BarDate == 20250106", entry_time="next_open",
                                      exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10, max_positions=10,
                                      **fields)]
    options = {"timeframe": "1h", "liquidate_on_end": True, "allocator_mode": "realtest", "selector_mode": "realtest",
               "sessions": {"s": "08:00 - 11:00"}, **({"stats_groups": groups} if groups else {})}
    frame = _frame(missing, days=(6, 7, 8, 9))
    reference = run_backtest(build(), frame, 1e7, dict(options))
    candidate = run_backtest(build(), frame, 1e7, {**options, "core": "rust"})
    reference, candidate = (row[-1] if isinstance(row, list) else row for row in (reference, candidate))
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])


# P8-D: per-symbol session plans with a one-bar period. [PY] marks a late decision row of a per-symbol clock as "not
# its period's last row" (driver.py strategy_own_decision_rows), the core as "publishes another period"
# (available != owner). They agree: a late row that were its period's last row would decide that period itself, so
# [PY]'s plan publishes the period there (GAP's one-bar Friday decides Friday; the Thursday missing its tail on the
# whole grid is never decided for GAP), as for A's late Friday row.
# With per-symbol plans [PY] did not route a NextOpen market order of a symbol lacking its execution bar
# (compiler.py build_missing_bar_source_rows was for a common plan only) unless AllowMissingBar was True; 8c routes it
# per symbol as on a common plan. The core moves it the same way (P8-F: it refused that order itself before).
PER_SYMBOL_SESSION = "Mon-Thu $GAP 08:00 - 11:00, Fri $GAP 08:00 - 09:00, 08:00 - 11:00"


# KNOWN_BUGS Daily-Intraday-1, one-bar per-symbol session: where GAP has no bar on 1/9, its NextOpen market entry fills
# on Friday 1/10's only bar (08:00 - 09:00) and holds that day's close. Both cores exit alike (their exit rules count
# that close); [PY]'s trade record leaves it out of Bars, Rust counts it. Rust-only hand value: GAP's bars_held, by
# (rule, GAP's missing bars, AllowMissingBar).
ONE_BAR_ENTRY_BARS = {("BarsHeld >= 1", frozenset({(8, 11), (9, 9), (9, 10)}), True): 1,
                      ("BarsHeld >= 2", frozenset({(8, 11), (9, 9), (9, 10)}), True): 2,
                      ("BarsHeld >= 2", frozenset({(9, 9), (9, 10)}), None): 2}


def _one_bar_entry_bars(rule, gap_missing, allow_missing_bar):
    from photontest.engine.rust.compare import ExpectedDifference

    bars = ONE_BAR_ENTRY_BARS.get((rule, frozenset(gap_missing), allow_missing_bar))
    if bars is None:
        return []
    return [ExpectedDifference(candidate_values={"bars_held": bars}, strategy="S", symbol="GAP",
                               entry_timestamp=pd.Timestamp("2025-01-10 08:00", tz="UTC"))]


def _per_symbol_run(gap_missing, rule, allow_missing_bar, core=None):
    build = lambda: [AdvancedStrategy(name="S", side="long", decision_timeframe="1d", session="s",
                                      symbols=["A", "GAP"], entry_setup="BarDate == 20250108", entry_time="next_open",
                                      exit_rule=rule, qty_type="shares", quantity=10, max_positions=10,
                                      allow_missing_bar=allow_missing_bar)]
    options = {"timeframe": "1h", "liquidate_on_end": True, "allocator_mode": "realtest", "selector_mode": "realtest",
               "sessions": {"s": PER_SYMBOL_SESSION}, **({"core": core} if core else {})}
    frame = _frame(gap_missing | {(10, 10), (10, 11)}, days=(8, 9, 10, 13, 14))
    frame = frame.drop([(pd.Timestamp("2025-01-09 11:00"), s) for s in ("A", "GAP")])
    result = run_backtest(build(), frame, 1e7, options)
    return result[0] if isinstance(result, list) else result


@pytest.mark.parametrize("gap_missing,allow_missing_bar", [(set(), None), (set(), True), ({(9, 9)}, True),
                                                           ({(8, 11), (9, 9), (9, 10)}, True)])
@pytest.mark.parametrize("rule", ["BarsHeld >= 1", "BarsHeld >= 2"])
def test_rust_matches_python_on_a_per_symbol_one_bar_session(rule, gap_missing, allow_missing_bar):
    from photontest.engine.rust.compare import compare_results

    reference = _per_symbol_run(gap_missing, rule, allow_missing_bar)
    candidate = _per_symbol_run(gap_missing, rule, allow_missing_bar, core="rust")
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    assert {t["symbol"] for t in reference["trades"]} == {"A", "GAP"}
    report = compare_results(reference, candidate, kind="case",
                             expected=_one_bar_entry_bars(rule, gap_missing, allow_missing_bar))
    assert report.passed, report.text()
    assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])


# 8c: [PY] now routes that order as on a common plan (tests/test_clock_merit_8c.py), which is where the core moves it
# (a bar of GAP later in the execution period, or a carry); P8-F: the core no longer refuses it (engine.rs).
# Without such a bar (AllowMissingBar False and GAP missing the period's remaining bars) neither engine fills it.
@pytest.mark.parametrize("gap_missing,allow_missing_bar", [({(9, 9)}, None), ({(9, 9)}, False),
                                                           ({(9, 9), (9, 10)}, None), ({(9, 9), (9, 10)}, False)])
def test_rust_matches_a_per_symbol_plan_entry_without_its_execution_bar(gap_missing, allow_missing_bar):
    from photontest.engine.rust.compare import compare_results

    reference = _per_symbol_run(gap_missing, "BarsHeld >= 2", allow_missing_bar)
    candidate = _per_symbol_run(gap_missing, "BarsHeld >= 2", allow_missing_bar, core="rust")
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case",
                             expected=_one_bar_entry_bars("BarsHeld >= 2", gap_missing, allow_missing_bar))
    assert report.passed, report.text()
    assert reference.get("build_warning_details", []) == candidate.get("build_warning_details", [])


# P8-D: [PY] carried a test-clock intraday entry past a missing bar when AllowMissingBar was set (True or False) on
# 1h bars and never on other bar sizes (compiler.py carry_missing); the core carries when it is True. 8c: [PY] carries
# for True and False on every bar size (native RealTest, tt_rules/amb_test_clock); P8-F: the core carries both (False
# was refused); every shape runs strict.
def _test_clock_amb(bar, allow_missing_bar, mixed, core=None):
    step = pd.Timedelta(bar.replace("m", "min"))
    days = pd.bdate_range("2025-01-06", periods=5)
    rows = []
    for d in days:
        for k in range(3):
            ts = d + pd.Timedelta(hours=10) + k * step
            for symbol, base in (("A", 50.0), ("GAP", 20.0)):
                if symbol == "GAP" and d == days[2]:
                    continue
                price = base * (1 + 0.01 * ((len(rows) * 7) % 5 - 2))
                rows.append((ts, symbol, price, price * 1.01, price * .99, price, 1000.))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame = frame.sort_index()
    frame.attrs.update(timeframe=bar, bar_label="end")
    strategies = [AdvancedStrategy(name="T", side="long", symbols=["A", "GAP"], entry_setup="BarNum == 6",
                                   exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10, max_positions=5,
                                   allow_missing_bar=allow_missing_bar)]
    if mixed:  # a Daily strategy makes the run clock-managed
        strategies.append(AdvancedStrategy(name="D", side="long", decision_timeframe="1d", symbols=["A"],
                                           entry_setup="False", exit_rule="False", qty_type="shares", quantity=1))
    options = {"timeframe": bar, "bar_label": "end", "liquidate_on_end": True, "allocator_mode": "realtest",
               "selector_mode": "realtest", "bars_per_session": 3, "time_index_guard": "off",
               **({"core": core} if core else {})}
    return run_backtest(strategies, frame, 1e6, options)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("bar,allow_missing_bar", [
    ("30m", True), ("30m", None), ("30m", False), ("1h", True), ("1h", None), ("1h", False)])
def test_rust_test_clock_allow_missing_bar_carry(bar, allow_missing_bar, mixed):
    from photontest.engine.rust.compare import compare_results

    reference = _test_clock_amb(bar, allow_missing_bar, mixed)
    candidate = _test_clock_amb(bar, allow_missing_bar, mixed, core="rust")
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row["core_path"] == "rust" for row in rows), rows[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for left, right in zip(reference if isinstance(reference, list) else [reference], rows):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])


# P8-D (a): a test-clock strategy beside a Daily one (a clock-managed run) on 30m or 15m bars reads a NextOpen exit
# rule's BarsHeld from the prior close's counter, and a close or price-order fill starts at 0 ([PY] driver.py
# bars_held_rule_open without same_cadence_hourly, _entry_bars_held with a clock-managed entry); the core read it as
# of the open and started such fills at 1. (c): a 1h clock of a named Session over 1h bars (same_cadence_hourly) reads
# it as of the open, and AllowMissingBar True carries its entry to the symbol's next bar ([PY] carry_missing).
def _managed_run(bar, entry, rule, shape, core=None, allow_missing_bar=None, **extra):
    step = pd.Timedelta(bar.replace("m", "min"))
    days = pd.bdate_range("2025-01-06", periods=6)
    rows = []
    for n, d in enumerate(days):
        for k in range(3):
            ts = d + pd.Timedelta(hours=10) + k * step
            for symbol, base in (("A", 50.0), ("GAP", 20.0)):
                if symbol == "GAP" and (n, k) in {(1, 2), (2, 0), (3, 1)}:
                    continue
                price = base * (1 + 0.01 * ((len(rows) * 7) % 5 - 2))
                rows.append((ts, symbol, price, price * 1.01, price * .99, price, 1000.))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame = frame.sort_index()
    frame.attrs.update(timeframe=bar, bar_label="end")
    kind = {"market": {"entry_time": "next_open"}, "close": {"entry_time": "this_close"}, "stop": {"entry_stop": "H"}}
    clock = {"decision_timeframe": "1h", "session": "s"} if shape == "named" else {}
    strategies = [AdvancedStrategy(name="T", side="long", symbols=["A", "GAP"], entry_setup="C > C[1]", exit_rule=rule,
                                   qty_type="shares", quantity=10, max_positions=2,
                                   allow_missing_bar=allow_missing_bar, **kind[entry], **clock, **extra)]
    if shape == "managed":
        strategies.append(AdvancedStrategy(name="D", side="long", decision_timeframe="1d", symbols=["A"],
                                           entry_setup="False", exit_rule="False", qty_type="shares", quantity=1))
    options = {"timeframe": bar, "bar_label": "end", "liquidate_on_end": True, "allocator_mode": "realtest",
               "selector_mode": "realtest", "time_index_guard": "off",
               **({"sessions": {"s": "09:00 - 12:00"}} if shape == "named" else {"bars_per_session": 3}),
               **({"core": core} if core else {})}
    return run_backtest(strategies, frame, 1e6, options)


@pytest.mark.parametrize("rule", ["BarsHeld >= 1", "BarsHeld >= 2"])
@pytest.mark.parametrize("entry", ["market", "close", "stop"])
@pytest.mark.parametrize("bar,shape,allow_missing_bar", [("30m", "managed", None), ("15m", "managed", None),
                                                         ("1h", "managed", None), ("1h", "named", None),
                                                         ("1h", "named", True)])
def test_rust_reads_bars_held_as_python_on_managed_intraday_clocks(bar, shape, allow_missing_bar, entry, rule):
    from photontest.engine.rust.compare import compare_results

    reference = _managed_run(bar, entry, rule, shape, allow_missing_bar=allow_missing_bar)
    candidate = _managed_run(bar, entry, rule, shape, core="rust", allow_missing_bar=allow_missing_bar)
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row["core_path"] == "rust" for row in rows), rows[0].get("core_fallback")
    first = reference[0] if isinstance(reference, list) else reference
    assert "A" in {t["symbol"] for t in first["trades"]}
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for left, right in zip(reference if isinstance(reference, list) else [reference], rows):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])


# sweep_mix seeds 12, 41, 282, 304: a NextClose exit rule read on a source row whose period lacks the symbol's bar
# ([PY] decides nothing there, the clock's decision gate; the core decided it). 8c refused it by that gate; P8-F: the
# core gates it (a test-clock strategy in a clock-managed run on a missing bar), strict. A Daily AllowMissingBar price
# entry whose symbol keeps a bar every day runs strict.
@pytest.mark.parametrize("bar", ["30m", "1h"])
def test_rust_gates_test_clock_next_close_exits_in_a_managed_run(bar):
    from photontest.engine.rust.compare import compare_results

    reference = _managed_run(bar, "close", "BarsHeld >= 2", "managed", exit_time="next_close")
    result = _managed_run(bar, "close", "BarsHeld >= 2", "managed", core="rust", exit_time="next_close")
    rows = result if isinstance(result, list) else [result]
    assert all(row["core_path"] == "rust" for row in rows), rows[0].get("core_fallback")
    report = compare_results(reference, result, kind="case")
    assert report.passed, report.text()
    for left, right in zip(reference if isinstance(reference, list) else [reference], rows):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])


@pytest.mark.parametrize("bar", ["30m", "1h"])
def test_rust_matches_daily_allow_missing_bar_price_entries_with_next_close_exits(bar):
    from photontest.engine.rust.compare import compare_results

    kwargs = dict(allow_missing_bar=True, exit_time="next_close", decision_timeframe="1d")
    reference = _managed_run(bar, "stop", "BarsHeld >= 1", "managed", **kwargs)
    result = _managed_run(bar, "stop", "BarsHeld >= 1", "managed", core="rust", **kwargs)
    rows = result if isinstance(result, list) else [result]
    assert all(row["core_path"] == "rust" for row in rows), rows[0].get("core_fallback")
    report = compare_results(reference, result, kind="case")
    assert report.passed, report.text()
