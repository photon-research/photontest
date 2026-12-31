"""P8-B (R13, R15): the scalar series helpers and runtime window counts on the Rust core, strictly against Python.

R13: Cross, CountTrue, TrueInRow, HighestBars/LowestBars, NthOfMonth and Avg as the row evaluator gives them in static
formulas; SinceTrue/BarsSince, Ref, SMA, Top, WhenTrue, SumSince, Peak/Trough(+Bars) as eval_scalar gives them in
formulas that read the position (Python's row evaluator has none of these); the RealTest imports rt_cross,
rt_counttrue, rt_whentrue, rt_sumsince, rt_peak(+bars), rt_trough(+bars), rt_top, rt_nthofmonth. R15: Highest, Lowest,
MA, StdDev, SinceHigh/SinceLow with a count that reads the position (`Highest(H, BarsHeld + 1)`), eval_scalar's window
read at the event. Exit stops, limits and rules that run on eval_scalar skip a non-finite value without a warning.

Data gaps: exits use ThisClose there; a NextOpen exit decided on a gap row differs between the cores already (the
Rust core does not fire a rule on a row without the symbol's bar; Python does), independently of these helpers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

RT = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
          working_orders_mode="creation_time")
LIB = {"up": "C > O", "dn": "C < O", "rng": "H - L", "sig": "CountTrue(C > O, 5)", "av": "Avg(C, 7)",
       "cr": "Cross(C, MA(C, 6))", "hb": "HighestBars(H, 8)", "pk": "rt_peak(C, 2)", "ss": "rt_sumsince(C > O, C, 3, 1)"}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _run(build, frame, options, core_name):
    return _rows(run_backtest(build(), frame.copy(), 100_000.0, {**options, "core": core_name}))


def _strict(build, frame, options=None):
    options = {**RT, "library": LIB, **(options or {})}
    reference = _run(build, frame, options, "python")
    candidate = _run(build, frame, options, "rust")
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    return reference[-1]["trades"]


def _fallback(build, frame, options=None):
    candidate = _run(build, frame, {**RT, "library": LIB, **(options or {})}, "rust")
    assert candidate[-1]["core_path"] != "rust"
    return str((candidate[-1].get("core_fallback") or {}).get("reason"))


def _frame(n=140, symbols=("A", "B", "C", "D"), seed=3, drop=(), late=None):
    """Random daily bars; ``drop`` holds (symbol, row) bars left out (gaps); ``late`` = (symbol, first row)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    frames = []
    for symbol in symbols:
        vol = float(rng.choice([0.01, 0.02, 0.03]))
        c = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
        o = c * np.exp(rng.normal(0, vol / 2, n))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
        l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
        f = pd.DataFrame(dict(O=o, H=h, L=l, C=c, V=1e6),
                         index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
        keep = [r for r in range(n) if (symbol, r) not in drop and not (late and late[0] == symbol and r < late[1])]
        frames.append(f.iloc[keep])
    return pd.concat(frames).sort_index()


GAPS = {("B", 20), ("B", 21), ("C", 50), ("A", 77), ("A", 78), ("A", 79)}


def _gappy():
    return _frame(seed=11, drop=GAPS, late=("D", 23))


def _hourly(days=16, hours=(10, 11, 12, 13, 14, 15), symbols=("A", "B"), seed=5, drop=()):
    rng = np.random.default_rng(seed)
    rows = []
    for symbol in symbols:
        price = 100.0
        for day in range(days):
            for hour in hours:
                o = price
                price *= float(np.exp(rng.normal(0, 0.012)))
                if (symbol, day, hour) in drop:
                    continue
                rows.append({"date": pd.Timestamp(2025, 1, 6) + pd.Timedelta(days=day, hours=hour), "symbol": symbol,
                             "O": o, "H": max(o, price) * (1 + abs(rng.normal(0, 0.004))),
                             "L": min(o, price) * (1 - abs(rng.normal(0, 0.004))), "C": price, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


HOURLY = {"timeframe": "1h", "time_index_guard": "off"}


def _strategy(name="x", setup="BarNum % 4 == 1", exit_rule="BarsHeld >= 8", symbols=("A", "B", "C", "D"), **kw):
    kw.setdefault("qty_type", "shares")
    kw.setdefault("quantity", 10.0)
    return AdvancedStrategy(name=name, side=kw.pop("side", "long"), symbols=list(symbols), entry_setup=setup,
                            exit_rule=exit_rule, **kw)


def _kinds(trades):
    return {t["exit_kind"] for t in trades}


# 1. static helpers in setups (the row evaluator), with gaps and a late listing

STATIC_SETUPS = [
    "Cross(C, MA(C, 5))", "Cross(Avg(C, 3), Avg(C, 9))", "CountTrue(C > O, 5) >= 3", "CountTrue(up, 12) >= 7",
    "TrueInRow(C > C[1], 4) >= 2", "TrueInRow(dn, 3) == 3", "HighestBars(H, 10) == 0", "LowestBars(7) >= 4",
    "HighestBars(C, 30) == 0", "NthOfMonth(3)", "Avg(C, 5) > C", "Avg(C - O, 9) > 0", "sig >= 3", "cr or hb == 0",
    "av > C and pk < C * 1.05", "rt_cross(MA(C, 3), MA(C, 8))", "rt_counttrue(C > O, 6) >= 4",
    "rt_counttrue(C > O, 0) % 5 == 0", "rt_whentrue(C > O, C, 0, 1) < C", "rt_whentrue(C > O, L, 6, 2) < L",
    "rt_sumsince(C < O, C - O, 0, 1) < -1", "rt_sumsince(C > O, C, 3, 1) > C", "ss > C", "rt_peak(C, 2) < C",
    "rt_peakbars(C, 1.5, 2) > 3", "rt_troughbars(C, 2) < 5", "rt_top(C, 2) >= 10",
    "rt_nthofmonth(DayOfWeek, Day, DateMonth, DateYear, 2, 1)",
    "rt_nthofmonth(DayOfWeek, Day, DateMonth, DateYear, 5, -1)",
]


@pytest.mark.parametrize("setup", STATIC_SETUPS)
def test_static_setups(setup):
    _strict(lambda: [_strategy(setup=setup, exit_time="this_close")], _gappy())


@pytest.mark.parametrize("setup", ["Cross(C, MA(C, 5))", "CountTrue(C > O, 5) >= 3", "LowestBars(L, 9) == 0",
                                   "Avg(C, 12) > C", "rt_whentrue(C > O, C, 0, 1) < C", "rt_peakbars(C, 1, 1) > 2"])
def test_static_setups_hourly(setup):
    _strict(lambda: [_strategy(setup=setup, symbols=("A", "B"))], _hourly(), HOURLY)


@pytest.mark.parametrize("options", [{"rt_use_available_bars": False}, {"rt_library_use_available_bars": False}],
                         ids=["full-windows", "library-full-windows"])
def test_avg_and_counts_follow_the_available_bars_setting(options):
    _strict(lambda: [_strategy(setup="av > C or (sig >= 4 and Avg(C, 6) < C)", exit_time="this_close")], _gappy(),
            options)


# 2. order prices and quantity (values compared exactly through the fills)

@pytest.mark.parametrize("entry_limit", ["Avg(C, 7) * 0.995", "Avg(L, 4)", "av * 0.99", "rt_whentrue(C < O, L, 0, 1)",
                                         "if(rt_counttrue(C > O, 3) >= 2, C * 0.99, L)", "rt_peak(L, 1.5)",
                                         "rt_sumsince(C < O, H - L, 0, 1) + L * 0.98"])
def test_entry_limit_prices(entry_limit):
    trades = _strict(lambda: [_strategy(setup="C > O", entry_limit=entry_limit, exit_time="this_close")], _gappy())
    assert trades


@pytest.mark.parametrize("quantity", ["if(CountTrue(C > O, 6) >= 3, 20, 10)", "10 + TrueInRow(C > O, 5)",
                                      "if(Cross(C, Avg(C, 5)), 15, 10)", "10 + rt_counttrue(C > O, 4)",
                                      "if(sig >= 3, 12, 8)", "10 + HighestBars(H, 6)"])
def test_quantity(quantity):
    _strict(lambda: [_strategy(setup="BarNum % 3 == 1", quantity_expr=quantity, exit_time="this_close")], _gappy())


# 3. eval_scalar helpers in runtime exits (rules, stops, limits)

RUNTIME_RULES = [
    "SinceTrue(up, 6) >= 3 or BarsHeld >= 9", "BarsSince(dn, 4) == 0 and BarsHeld >= 2",
    "Ref(C, 2) > C * 1.01 or BarsHeld >= 9", "SMA(C, 6) > C * 1.01 or BarsHeld >= 9", "SMA(4) > C or BarsHeld > 6",
    "Avg(C, 6) > C * 1.01 or BarsHeld >= 9", "WhenTrue(up, C, 5) > C * 1.005 or BarsHeld >= 9",
    "SumSince(up, rng, 6) > 4 or BarsHeld >= 9", "Top(C, 2, 7) > C * 1.02 or BarsHeld >= 9",
    "Peak(C, 2) > C * 1.03 or BarsHeld >= 9", "PeakBars(C, 2, 2) <= 2 or BarsHeld >= 9",
    "Trough(L, 2, 1) > L or BarsHeld >= 9", "TroughBars(C, 1.5) == 0 or BarsHeld >= 9",
    "Cross(MA(C, 3), C) or BarsHeld >= 9", "CountTrue(up, 5) >= 4 or BarsHeld >= 9",
    "TrueInRow(dn, 5) >= 2 or BarsHeld >= 9", "HighestBars(H, 10) >= 6 or BarsHeld >= 9",
    "NthOfMonth(2) or BarsHeld >= 9", "sig >= 4 or BarsHeld >= 9",
]


@pytest.mark.parametrize("rule", RUNTIME_RULES)
def test_runtime_exit_rules(rule):
    _strict(lambda: [_strategy(exit_rule=rule)], _frame(seed=21, late=("D", 30)))


@pytest.mark.parametrize("rule", ["SinceTrue(up, 6) >= 3 or BarsHeld >= 9", "Ref(C, BarsHeld) > C * 1.01 or BarsHeld >= 9",
                                  "WhenTrue(up, C, 5) > C * 1.005 or BarsHeld >= 9", "CountTrue(up, BarsHeld + 1) >= 3"])
def test_runtime_exit_rules_with_gaps(rule):
    _strict(lambda: [_strategy(exit_rule=rule, exit_time="this_close")], _gappy())


RUNTIME_LEVELS = [
    ("exit_stop", "if(BarsHeld >= 0, WhenTrue(dn, L, 6), NaN)"), ("exit_stop", "if(BarsHeld >= 0, Trough(L, 2), NaN)"),
    ("exit_stop", "if(BarsHeld >= 0, Ref(L, 1) * 0.995, NaN)"), ("exit_stop", "if(BarsHeld >= 0, Avg(C, 6) * 0.98, NaN)"),
    ("exit_limit", "if(BarsHeld >= 0, Peak(H, 2), NaN)"), ("exit_limit", "if(BarsHeld >= 0, Top(H, 2, 6), NaN)"),
    ("exit_limit", "if(BarsHeld >= 0, SumSince(up, rng, 5) + C, NaN)"),
    ("exit_limit", "if(BarsHeld >= 0, SMA(H, 4) * 1.01, NaN)"),
]


@pytest.mark.parametrize("field, level", RUNTIME_LEVELS)
def test_runtime_exit_levels(field, level):
    trades = _strict(lambda: [_strategy(exit_rule="BarsHeld >= 10", **{field: level})], _frame(seed=31, late=("D", 30)))
    assert {"stop" if field == "exit_stop" else "limit"} & _kinds(trades)


# 4. R15: counts that read the position

R15 = [
    ("exit_rule", "Highest(H, BarsHeld + 1) > C * 1.03 or BarsHeld >= 12"), ("exit_rule", "C < Avg(C, BarsHeld + 1) * 0.99"),
    ("exit_rule", "C < MA(C, BarsHeld + 1) * 0.99 or BarsHeld >= 12"),
    ("exit_rule", "StdDev(C, BarsHeld + 2) > C * 0.012 or BarsHeld >= 12"),
    ("exit_rule", "SinceHigh(H, BarsHeld + 1) >= 3 or BarsHeld >= 12"),
    ("exit_rule", "LowestBars(L, BarsHeld + 2) == 0 and BarsHeld >= 2"),
    ("exit_rule", "CountTrue(dn, BarsHeld + 1) >= 3 or BarsHeld >= 12"),
    ("exit_rule", "TrueInRow(dn, BarsHeld + 1) >= 2 or BarsHeld >= 12"),
    ("exit_rule", "Ref(C, BarsHeld) > C * 1.02 or BarsHeld >= 12"),
    ("exit_stop", "Lowest(L, BarsHeld + 1) * 0.99"), ("exit_stop", "Avg(L, BarsHeld + 2) * 0.98"),
    ("exit_stop", "Top(L, 3, BarsHeld + 3) * 0.99"), ("exit_stop", "if(BarsHeld >= 0, C - StdDev(C, BarsHeld + 3) * 2, NaN)"),
    ("exit_limit", "Highest(H, BarsHeld + 3) * 1.01"), ("exit_limit", "if(BarsHeld >= 0, WhenTrue(up, H, BarsHeld + 2), NaN)"),
]


@pytest.mark.parametrize("field, formula", R15)
def test_runtime_counts(field, formula):
    _strict(lambda: [_strategy(**{"exit_rule": "BarsHeld >= 12", field: formula})], _frame(seed=41, late=("D", 30)))


@pytest.mark.parametrize("field, formula", [("exit_stop", "Lowest(L, BarsHeld + 1) * 0.995"),
                                            ("exit_rule", "SinceTrue(dn, BarsHeld + 1) == 0 and BarsHeld >= 2"),
                                            ("exit_limit", "Highest(H, BarsHeld + 2) * 1.004")])
def test_runtime_counts_hourly(field, formula):
    _strict(lambda: [_strategy(symbols=("A", "B"), **{"exit_rule": "BarsHeld >= 12", field: formula})], _hourly(), HOURLY)


def test_short_side_runtime_counts():
    _strict(lambda: [_strategy(side="short", exit_stop="Highest(H, BarsHeld + 1) * 1.01",
                               exit_limit="if(BarsHeld >= 0, Trough(L, 1.5), NaN)",
                               exit_rule="CountTrue(up, BarsHeld + 1) >= 3 or BarsHeld >= 9")],
            _frame(seed=51))


def test_a_book_with_every_family():
    def build():
        return [_strategy("a", setup="Cross(C, MA(C, 5)) and CountTrue(up, 6) >= 2", entry_limit="Avg(L, 3)",
                          exit_stop="Lowest(L, BarsHeld + 1) * 0.99", exit_rule="SinceTrue(dn, 4) == 0 or BarsHeld >= 9",
                          quantity_expr="10 + TrueInRow(up, 3)"),
                _strategy("b", setup="rt_counttrue(C > O, 5) >= 3 and HighestBars(H, 8) <= 1",
                          exit_limit="if(BarsHeld >= 0, Peak(H, 1.5), NaN)",
                          exit_rule="WhenTrue(up, C, 6) > C * 1.01 or BarsHeld >= 7", side="short"),
                _strategy("c", setup="NthOfMonth(4) or rt_whentrue(dn, L, 0, 1) > L", exit_time="this_close",
                          exit_rule="StdDev(C, BarsHeld + 2) > C * 0.015 or BarsHeld >= 6")]
    _strict(build, _frame(seed=61, late=("C", 25)))


# 5. refusals kept (exact reasons)

def test_untiltrue_reads_later_bars_and_stays_on_python():
    assert "look-ahead" in _fallback(lambda: [_strategy(exit_rule="UntilTrue(up, 3) > 1 or BarsHeld >= 9")], _frame())


def test_a_window_as_long_as_the_position_stays_on_python_on_a_strategy_clock():
    reason = _fallback(lambda: [_strategy(symbols=("A", "B"), exit_rule="HighestBars(H, BarsHeld + 1) >= 2", decision_timeframe="1d")],
                       _hourly(), HOURLY)
    assert "highestbars with a computed control" in reason


@pytest.mark.parametrize("field", ["exit_qty", "exit_stop_qty"])
def test_helpers_in_exit_quantities_raise_on_both_cores(field):
    """Python flattens an exit quantity (FlatExpr has no series helper) and raises; Rust refuses, so the run raises."""
    def build():
        return [_strategy(exit_stop="L * 0.97", **{field: "if(CountTrue(up, 5) >= 3, 0.5, 1)"})]
    for name in ("python", "rust"):
        with pytest.raises(NotImplementedError, match="counttrue"):
            _run(build, _frame(), {**RT, "library": LIB}, name)


@pytest.mark.parametrize("setup", ["Ref(C, 1) < C"])
def test_scalar_only_helpers_in_static_formulas_raise_on_both_cores(setup):
    for name in ("python", "rust"):
        with pytest.raises((ValueError, Exception)):
            _run(lambda: [_strategy(setup=setup)], _frame(), {**RT, "library": LIB}, name)


@pytest.mark.parametrize("setup", ["SinceTrue(up, 5) >= 2", "WhenTrue(up, C, 5) < C"])
def test_windowed_helpers_in_static_formulas_run_on_rust_only(setup):
    """W18 (spec 5.1): the Rust core runs them as static columns; the Python engine names the Rust core."""
    rows = _run(lambda: [_strategy(setup=setup)], _frame(), {**RT, "library": LIB}, "rust")
    assert rows[-1]["core_path"] == "rust"
    with pytest.raises(Exception, match="needs the Rust core"):
        _run(lambda: [_strategy(setup=setup)], _frame(), {**RT, "library": LIB}, "python")


def test_ema_with_an_available_bar_count_raises_on_both_cores():
    """R15's EMA(C, min(BarNum, n)): Python refuses it (indicator_registry._available_count_function)."""
    for name in ("python", "rust"):
        with pytest.raises(ValueError, match="min\\(BarNum, n\\)"):
            _run(lambda: [_strategy(setup="EMA(C, min(BarNum, 10)) > C")], _frame(), RT, name)


# 6. expression level: the static helpers against Python's prepared Library matrices (evalcheck), exact

EVAL = ["Cross(C, MA(C, 5))", "Cross(C[1], C[2])", "CountTrue(C > O, 5)", "CountTrue(C > C[1], 40)",
        "TrueInRow(C > O, 4)", "HighestBars(H, 10)", "HighestBars(20)", "LowestBars(L, 7)", "LowestBars(C, 300)",
        "Avg(C, 5)", "Avg(C, 1)", "Avg(C - O, 20)", "Avg(V, 400)", "rt_cross(C, MA(C, 5))", "rt_counttrue(C > O, 5)",
        "rt_counttrue(C > O, 0)", "rt_whentrue(C > O, C, 0, 1)", "rt_whentrue(C > O, C - O, 5, 2)",
        "rt_sumsince(C > O, C - O, 0, 1)", "rt_sumsince(C > O, C, 4, 1)", "rt_sumsince(C > O * 1.01, H - L, 0, 2)",
        "rt_peak(C, 2)", "rt_peakbars(C, 1.5, 2)", "rt_trough(C, 3, 1)", "rt_troughbars(C, 2)", "rt_top(C, 2)",
        "rt_top(V, 3)"]


@pytest.mark.parametrize("strict", [False, True], ids=["available-bars", "full-windows"])
def test_static_helper_values_equal_python_library_matrices(strict):
    from photontest.engine.rust.evalcheck import check_expressions
    frame = _frame(300, drop={("B", 10), ("B", 11), ("C", 30), ("C", 31), ("A", 100)}, late=("D", 40))
    options = {"rt_use_available_bars": False, "rt_library_use_available_bars": False} if strict else {}
    checks = check_expressions(EVAL, frame, options=options, rel=0.0)
    unequal = {text: check for text, check in checks.items()
               if not (check.passed and check.nan_positions_agree and check.max_relative_difference == 0.0)}
    assert not unequal, unequal
