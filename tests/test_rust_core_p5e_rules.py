"""Merged Python numeric rules against the Rust column and event evaluators."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustUnsupported
from photontest.engine.rust.evalcheck import check_expressions
from photontest.engine.rust.spec import run as run_rust

pytest.importorskip("photon_rust_core")


def _frame():
    dates = pd.date_range("2025-01-06", periods=12, freq="B")
    frame = pd.DataFrame({**{key: 100. for key in "OHLC"}, "V": 1000.},
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    frame["V"] = [-5.5, -4., -0., 0., 4., 5.5, np.nan, 1., -1., 3., -3., 2.]
    frame.attrs["timeframe"] = "1d"
    return frame


@pytest.mark.parametrize("operator", ["MOD", "//", "%"])
def test_numeric_operator_columns_match_python(operator):
    expressions = [f"V {operator} {divisor}" for divisor in [3, -3, 0, "NaN"]]
    expressions += [f"NaN {operator} 3"]
    if operator != "//":
        expressions.append(f"V {operator} (V-V)")
    reports = check_expressions(expressions, _frame(), options={"data_validation_mode": "off"})
    assert all(report.passed for report in reports.values()), reports


def test_existing_missing_value_columns_match_python():
    expressions = ["V+1", "1-V", "V*0", "V/0", "V/V", "V>0", "V!=0",
                   "V & NaN", "V | NaN", "NaN & V", "NaN | V", "~V",
                   "If(V,1,2)", "Min(V,2)", "Max(V,2)",
                   "(V>0)+(V<0)", "(V>0)-(V<0)", "-(V>0)"]
    reports = check_expressions(expressions, _frame(), options={"data_validation_mode": "off"})
    assert all(report.passed for report in reports.values()), reports


@pytest.mark.parametrize("operator", ["MOD", "%"])
def test_numeric_operator_sequential_columns_match_python(operator):
    reports = check_expressions(["counter", "counter[1]"], _frame(), options={
        "data_validation_mode": "off",
        "library": {"counter": f"If(IsNaN(counter[1]), -5.5, counter[1]+7) {operator} 3"}})
    assert all(report.passed for report in reports.values()), reports


def test_sequential_floor_division_runs_on_rust():
    # small items 2026-11-27: a self-referencing Library item's floor division follows [PY]'s row widths
    # (C + V rounds to float32 0.8000000119; over the float64 .8 the quotient floors to 1 on both cores)
    frame = _frame()
    frame.loc[:, ["O", "H", "L", "C"]] = .7
    frame["V"] = .1
    strategy = AdvancedStrategy(name="rules", side="long", entry_setup="counter == 1",
        entry_time="this_close", exit_rule="BarsHeld>=1", exit_time="this_close",
        qty_type="shares", quantity=1, max_positions=1)
    options = dict(timeframe="1d", use_prev_bar_for_entries=False, liquidate_on_end=True,
        bar_core="off", library={"counter": "(C+V) // If(IsNaN(counter[1]), .8, .8)"})
    reference = run_backtest(strategy, frame, 10_000., {**options, "core": "python"})
    candidate = run_backtest(strategy, frame, 10_000., {**options, "core": "rust_only"})
    assert candidate["core_path"] == "rust" and reference.get("core_path") != "rust"
    comparison = compare_results(reference, candidate, kind="case")
    assert comparison.passed, comparison.text()
    assert reference["trades"]


@pytest.mark.parametrize("exit_rule", [
    "(-BarsHeld MOD 3) == -2",
    "(-BarsHeld % 3) == 1",
    "(-BarsHeld // 3) == -1",
    "IsNaN(BarsHeld MOD 0)",
    "IsNaN(BarsHeld // 0)",
    "IsNaN(BarsHeld MOD NaN)",
    "IsNaN(If(NaN, BarsHeld, 1))",
    "IsNaN((BarsHeld + NaN) > 0)",
    "If(BarsHeld, 0 & NaN, NaN | 1) == 0",
])
def test_numeric_operator_event_values_match_python(exit_rule):
    strategy = AdvancedStrategy(name="rules", side="long", entry_setup="BarNum == 1",
        entry_time="this_close", exit_rule=exit_rule, exit_time="this_close",
        qty_type="shares", quantity=1, max_positions=1)
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest",
                   use_prev_bar_for_entries=False, liquidate_on_end=True, bar_core="off")
    frame = _frame()
    frame["V"] = 1000.
    reference = run_backtest(strategy, frame, 10_000., {**options, "core": "python"})
    candidate = run_backtest(strategy, frame, 10_000., {**options, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert reference["trades"]


def test_nonfinite_runtime_floor_division_preserves_python_error():
    strategy = AdvancedStrategy(name="rules", side="long", entry_setup="BarNum == 1",
        entry_time="this_close", exit_rule="IsNaN(BarsHeld // (NaN))", exit_time="this_close",
        qty_type="shares", quantity=1, max_positions=1)
    frame = _frame()
    frame["V"] = 1000.
    options = dict(timeframe="1d", use_prev_bar_for_entries=False, bar_core="off")
    with pytest.raises(RustUnsupported, match="runtime floor division requires a finite quotient"):
        run_rust(strategy, frame, 10_000., options)
    for core in ["python", "rust"]:
        with pytest.raises(ValueError, match="cannot convert float NaN to integer"):
            run_backtest(strategy, frame, 10_000., {**options, "core": core})



@pytest.mark.parametrize("max_positions", [1, 2])
def test_runtime_quantity_error_surfaces_for_a_candidate_the_allocator_refuses(max_positions):
    # The second signal's quantity raises while the first position is held: at MaxPositions 1 the strategy is
    # full, at 2 the candidate's cell is held. Either refusal comes after sizing, so the error still stops the run.
    dates = pd.date_range("2025-01-06", periods=4, freq="B")
    frame = pd.DataFrame({key: [90., 100., 110., 120.] for key in "OHLC"},
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    frame["V"] = 1000.
    frame.attrs["timeframe"] = "1d"
    strategy = AdvancedStrategy(name="rules", side="long", entry_setup="C > 0", entry_time="next_open",
        exit_rule="0", qty_type="shares", quantity=1, quantity_expr="If(C < 100, 1, Equity // NaN)",
        max_positions=max_positions)
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest",
                   use_prev_bar_for_entries=False, liquidate_on_end=True, bar_core="off")
    with pytest.raises(RustUnsupported, match="runtime floor division requires a finite quotient"):
        run_rust(strategy, frame, 10_000., options)


def test_raw_stats_group_counts_a_listed_twice_member_once(monkeypatch):
    # Raw-API only: the Python strategy API already resolves members to a sorted set. A portfolio JSON listing a
    # member twice reads as that member once, so A held counts one position against MaxEntries Max(0, 2 - PosCount).
    import json
    import photon_rust_core

    dates = pd.date_range("2025-01-06", periods=4, freq="B")
    frame = pd.DataFrame({**{key: 100. for key in "OHLC"}, "V": 0.},
                         index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"]))
    frame.loc[(dates[0], "A"), "V"] = 1.
    frame.loc[(dates[1], "B"), "V"] = 1.
    frame.attrs["timeframe"] = "1d"
    strategy = AdvancedStrategy(name="rules", side="long", entry_setup="V > 0", entry_time="next_open",
        exit_rule="0", qty_type="shares", quantity=1, max_positions=2)
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest", liquidate_on_end=True,
                   use_prev_bar_for_entries=False, bar_core="off", data_validation_mode="off",
                   stats_groups={"g": {"strategies": ["rules"], "max_entries": "Max(0, 2 - PosCount)"}})
    plain = run_rust(strategy, frame, 10_000., dict(options))
    original = photon_rust_core.run_backtest

    def doubled(program, spec, *args, **kwargs):
        spec = json.loads(spec)
        assert spec["stats_groups"] and all(group["members"] == [0] for group in spec["stats_groups"])
        for group in spec["stats_groups"]:
            group["members"] = group["members"] * 2
        return original(program, json.dumps(spec), *args, **kwargs)

    monkeypatch.setattr(photon_rust_core, "run_backtest", doubled)
    twice = run_rust(strategy, frame, 10_000., dict(options))
    symbols = lambda result: [trade["symbol"] for trade in result["trades"]]
    assert symbols(plain) == ["A", "B"]
    assert symbols(twice) == symbols(plain)

@pytest.mark.parametrize("expression,close", [("C // V", 1.), ("C // (V-V)", 1.)])
def test_static_floor_division_refuses_two_float32_operands(expression, close):
    # Python divides raw float32 matrices before widening the result: 1 // .1
    # is 10, whereas division of the widened input values would floor to 9 (C71).
    frame = _frame()
    frame.loc[:, ["O", "H", "L", "C"]] = close
    frame["V"] = .1
    strategy = AdvancedStrategy(name="rules", side="long",
        entry_setup=f"IsNaN({expression}) | ({expression} >= 0)",
        entry_time="this_close", exit_rule="BarsHeld>=1", exit_time="this_close",
        qty_type="shares", quantity=1, max_positions=1)
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest",
                   use_prev_bar_for_entries=False, liquidate_on_end=True, bar_core="off")
    reference = run_backtest(strategy, frame, 10_000., {**options, "core": "python"})
    with pytest.raises(RustUnsupported, match="dtype:bin// of unproven width in entry_setup"):
        run_rust(strategy, frame, 10_000., options)
    candidate = run_backtest(strategy, frame, 10_000., {**options, "core": "rust"})
    assert candidate["core_path"] == "python"
    assert "dtype:bin// of unproven width" in candidate["core_fallback"]["reason"]
    comparison = compare_results(reference, candidate, kind="case")
    assert comparison.passed, comparison.text()
    assert reference["trades"]


@pytest.mark.parametrize("cap", ["max_category_exposure", "max_category_invested"])
def test_minimum_clamp_and_scoped_caps_remain_precisely_refused(cap):
    strategy = AdvancedStrategy(name="rules", side="long", entry_setup="1", exit_rule="0")
    frame = _frame()
    frame["V"] = 1000.
    with pytest.raises(RustUnsupported, match=f"{cap} is not supported yet"):
        run_rust(strategy, frame, 10_000., dict(timeframe="1d",
            stats_groups={"caps": {"members": ["rules"], cap: .5}}))


def test_rewritten_daily_setup_remains_precisely_refused():
    strategy = AdvancedStrategy(name="rules", side="long", entry_setup="1", exit_rule="0",
        daily_setup="rt_inline_rsi(C,2,C,0)<30")
    frame = _frame()
    frame["V"] = 1000.
    with pytest.raises(RustUnsupported, match="DailySetup is supported for intraday strategies"):
        run_rust(strategy, frame, 10_000., dict(timeframe="1d"))


def test_day_order_with_allow_missing_bar_runs_on_rust():
    """P5-E finding (a base-clock Day limit with AllowMissingBar filled on Rust after Python cancelled it) no longer
    reproduces: both engines fill it at 50 on the third bar (batch B, C9)."""
    dates = pd.date_range("2024-01-02 10:00", periods=4, freq="h")
    closes = np.array([100., 200., 300., 300.])
    frame = pd.DataFrame(dict(O=closes, H=closes + 1., L=np.array([90., 100., 40., 290.]), C=closes, V=1000.),
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="D", side="long", entry_setup="BarNum == 1", entry_limit="50",
                                exit_rule="False", qty_type="shares", quantity=1., entry_order_tif="day",
                                allow_missing_bar=True)
    options = dict(timeframe="1h", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
                   qty_round_step=0, core="rust")
    candidate = run_rust([strategy], frame, 100_000.0, options)
    reference = run_backtest([strategy], frame, 100_000.0, {**options, "core": "python"})
    trades = lambda result: [(t["entry_date"], t["entry_price"]) for row in (result if isinstance(result, list)
                                                                            else [result]) for t in row["trades"]]
    assert trades(candidate) == trades(reference) == [(2, 50.0)]
