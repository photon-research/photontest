"""E2a: StatsGroup MaxEntries as a literal and as a scalar/S.Positions formula on the Rust core, strictly against
Python (ENGINE_PARITY_PLAN.md E2a; [PY] driver._group_entry_limit_reason, kernel._group_entry_ok)."""
from __future__ import annotations

import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.rust_core_reference import daily_last_row_bars_held
from tests.test_rust_core_slice import OPTIONS, _daily_clock, _frame, _strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)


def _hourly():
    # three members with several candidates per bar: the budget binds on most bars
    return [_strategy("A", "long", entry_setup="C > 0", max_per_turn=2),
            _strategy("B", "long", entry_setup="C > 0", max_per_turn=2),
            _strategy("C", "short", entry_setup="C > 0", max_per_turn=2)]


def _market():
    # market orders: every selected order fills, so the fill count and the order count agree
    return [_strategy(name, side, entry_setup="C > 0", entry_limit=None, entry_time="next_open", max_per_turn=3)
            for name, side in (("A", "long"), ("B", "long"), ("C", "short"))]


def _daily():
    return [_strategy("H", "long", entry_setup="C > 0", max_per_turn=3),
            _strategy("D", "short", decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 1.015",
                      exit_rule="BarsHeld >= 2", max_per_turn=99),
            _strategy("E", "long", decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 0.985",
                      exit_rule="BarsHeld >= 2", max_per_turn=99)]


def _trade_keys(rows):
    return [(row["strategy_name"], t["symbol"], str(t["entry_date"]), str(t["exit_date"]), t["entry_price"],
             t["exit_price"], t["shares"])
            for row in rows if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]


def _strict(build, options, seed=0, gaps=0.0, trades=True, warnings=True):
    frame = _frame(seed, gaps=gaps, day_edges=_daily_clock(build()))
    reference = result_items(run_backtest(build(), frame, 100_000., dict(options)))
    candidate = result_items(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    if warnings:
        assert [row.get("build_warning_details", []) for row in candidate] == [
            row.get("build_warning_details", []) for row in reference]
        assert [row.get("engine_warnings", []) for row in candidate] == [
            row.get("engine_warnings", []) for row in reference]
    assert _trade_keys(candidate) == _trade_keys(reference)
    assert bool(_trade_keys(reference)) == trades
    return reference, candidate


def _group(rule, members=("A", "B", "C"), **extra):
    return {**OPTIONS, **extra, "stats_groups": {"Book": {"strategies": list(members), "max_entries": rule}}}


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("rule", [1, "1", 2, "0", "true", "Max(0, 3 - S.Positions)", "Max(0, 4 - PosCount * 2)",
                                  "iif(S.Positions >= 3, 0, 2)", "Max(0, slots - PosCount)", "slots - 1"])
def test_hourly_group_entries_match_python(rule, seed):
    _strict(_hourly, _group(rule, parameters={"slots": 3}), seed=seed, gaps=0.03 if seed == 2 else 0.0,
            trades=rule != "0")


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rule", [1, "Max(0, 5 - S.Positions)"])
def test_market_group_entries_match_python(rule, seed):
    _strict(_market, _group(rule), seed=seed)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("rule", [1, 2, "Max(0, 3 - S.Positions)"])
def test_daily_group_entries_match_python(rule, seed):
    # the budget belongs to the Daily members' days; the late decision row's owner period (D17/Q6) included
    _strict(_daily, _group(rule, members=("D", "E")), seed=seed, gaps=0.03 if seed == 2 else 0.0)


@pytest.mark.parametrize("seed", [0, 1])
def test_overlapping_groups_freeze_their_allowances_in_group_order(seed):
    # B sits in both groups: a full first group rejects before the second freezes its allowance
    options = {**OPTIONS, "stats_groups": {"Left": {"strategies": ["A", "B"], "max_entries": 1},
                                           "Right": {"strategies": ["B", "C"], "max_entries": "Max(0, 4 - PosCount)"}}}
    _strict(_hourly, options, seed=seed)


def test_refused_entry_report_names_the_group():
    reference, candidate = _strict(_hourly, _group(1, include_refused_entries=True))
    rows = candidate[-1]["refused_entries"]
    assert any(row.get("cap_name") == "max_entries" and row["cap_owner"] == "Book" for row in rows), rows
    assert rows == reference[-1]["refused_entries"]


@pytest.mark.parametrize("rule,reason", [
    ("Max(0, C - PosCount)", "scalar formulas and S.Positions only"),
    ("Max(0, 3 - PosCount[1])", "scalar formulas and S.Positions only"),
    ("Max(0, 2.5 - PosCount)", "finite nonnegative integer for every position count"),
    ("Min(2, 6 - PosCount)", "finite nonnegative integer for every position count"),
    ("Sqrt(1 - PosCount)", "finite nonnegative integer for every position count"),
])
def test_other_group_entry_forms_keep_named_refusals(rule, reason):
    # Python itself raises for some of these (another variable, an offset, or a value at a count it reaches)
    with pytest.raises(RustFallbackRefused, match=reason):
        run_backtest(_hourly(), _frame(0), 100_000., {**_group(rule), "core": "rust_only"})
