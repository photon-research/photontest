"""Gap follow-up batch B (docs/plans/GAP_FOLLOWUP_PLAN_2026-11-17.md): indicator families and row functions that
the Python core ran and the Rust core refused now run on Rust with Python's values.

Each case uses a long history (3,200 bars: short series hide accumulated rounding), a symbol listed late (warm-up
rows), a gappy symbol (missing bars inside its history), flat bars (H == L) and float32 price sources. Every
indicator is read in an entry setup, a setup score and an exit, so its values decide trades. Exits also read C:
an exit reading only values that stay defined on a missing bar is evaluated there by the Python loop and not by
the Rust core (a separate, pre-existing difference, e.g. ``MA(C, 10) > MA(C, 11)``), outside this batch.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")


def _frame(days=3200, symbols=("AAA", "BBB", "CCC", "DDD", "EEE")):
    rng = np.random.default_rng(11)
    dates = pd.date_range("2010-01-01", periods=days, freq="D")
    rows = []
    for k, symbol in enumerate(symbols):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003 * (k - 1), 0.02, days)))
        volume = 1e6 * np.exp(rng.normal(0, 0.3, days))
        for i, (d, c) in enumerate(zip(dates, close)):
            if symbol == "DDD" and i < 300:
                continue  # listed later
            if symbol == "EEE" and (i % 37 in (5, 6) or 1500 <= i < 1540):
                continue  # missing bars inside its history
            flat = symbol == "CCC" and i % 50 == 0  # H == L (pandas-ta's non_zero_range)
            o = c if flat else c * float(1 + rng.normal(0, 0.003))
            h = max(o, c) * (1 if flat else 1 + abs(rng.normal(0, 0.01)))
            low = min(o, c) * (1 if flat else 1 - abs(rng.normal(0, 0.01)))
            rows.append(dict(date=d, symbol=symbol, O=o, H=h, L=low, C=c, V=float(volume[i])))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


_FRAME = None


def _long_frame():
    global _FRAME
    if _FRAME is None:
        _FRAME = _frame()
    return _FRAME.copy()


OPTIONS = {"selector_mode": "realtest", "liquidate_on_end": True}


def _strategy(name, setup, score, exit_rule, **fields):
    return AdvancedStrategy(**{**dict(name=name, side="long", qty_type="percent", quantity=0.1, max_positions=2,
                                      entry_setup=f"BarNum > 60 and {setup}", setup_score=score,
                                      exit_rule=f"BarsHeld >= 15 or (C > 0 and ({exit_rule}))"), **fields})


def _run(strategies, core, options=None):
    result = run_backtest(strategies, _long_frame(), 100000.0, {**OPTIONS, **(options or {}), "core": core})
    return result, (result[-1] if isinstance(result, list) else result)


def _equal_on_rust(strategies, options=None):
    from photontest.engine.rust.compare import compare_results
    reference, _ = _run(strategies, "python", options)
    result, port = _run(strategies, "rust", options)
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    trades = [t for r in (reference if isinstance(reference, list) else [reference]) for t in r.get("trades") or []]
    for strategy in strategies:
        count = sum(1 for t in trades if t.get("strategy", strategies[0].name) == strategy.name)
        assert count >= 20, f"{strategy.name} must trade to pin its indicator ({count} trades)"
    return reference


def _stays_on_python(strategies, reason, options=None):
    _, port = _run(strategies, "rust", options)
    assert port["core_path"] == "python" and reason in str(port.get("core_fallback")), port.get("core_fallback")


VOLATILITY = [
    _strategy("hvol", "HVOL(20) < 35", "-HVOL(20)", "HVOL(10) > 40"),
    _strategy("natr", "NATR(14) < 2.2", "-NATR(14)", "NATR(5) > 2.5"),
    _strategy("dc", "C >= DCMid(20)", "C / DCTop(20)", "C <= DCBot(10)"),
    _strategy("di", "PDI(14) > MDI(14)", "PDI(14) - MDI(14)", "MDI(7) > PDI(7)"),
]

REGRESSION = [
    _strategy("slope", "Slope(20) > 0", "Slope(H, 20) / C", "Slope(10) < 0"),
    _strategy("linreg", "LinReg(20) > C", "LinReg(30) / C", "LinReg(10) < C"),
    _strategy("fit", "RSquared(20) > 0.3", "RSquared(30) - StdErr(20) / C", "StdErr(10) / C > 0.03"),
    _strategy("correl", "Correl(C, V, 20) > -0.2", "Correl(H, L, 30)", "Correl(C, V, 10) < -0.6"),
]

TREND = [
    _strategy("macd", "MACD(12, 26) > MACDS(12, 26, 9)", "MACDH(12, 26, 9) / C", "MACDH(5, 13, 4) < 0"),
    _strategy("median", "C > Median(20)", "C / Median(H, 21)", "C < Median(10)"),
    _strategy("since", "SinceHigh(20) <= 3", "-SinceLow(20)", "SinceHigh(H, 7) = 0 or SinceLow(10) = 0"),
]


@pytest.mark.parametrize("strategies", [VOLATILITY, REGRESSION, TREND], ids=["volatility", "regression", "trend"])
def test_prepared_indicator_families_run_on_rust(strategies):
    _equal_on_rust(strategies)


def test_prepared_families_with_full_windows_and_realtest_adx_seeding():
    """rt_use_available_bars off (HVOL's Bottleneck minimum count is the window) and the ADX request's own
    available-bar and RealTest seed settings, which PDI/MDI share."""
    _equal_on_rust(VOLATILITY[:1] + VOLATILITY[3:], {"rt_use_available_bars": False, "rt_adx_use_available_bars": True,
                                                       "rt_adx_seed_mode": "realtest"})


@pytest.mark.parametrize("strict", [False, True], ids=["available-bars", "strict-library"])
def test_prepared_families_in_library_items_run_on_rust(strict):
    library = {"HVol": "HVOL(20)", "Fit": "RSquared(C, 20)", "Trend": "MACDH(12, 26, 9) / C", "Mid": "Median(C, 15)"}
    strategy = _strategy("lib", "HVol < 40 and Fit > 0.2", "Trend", "C < Mid")
    options = {"rt_use_available_bars": False, "rt_library_use_available_bars": False} if strict else {}
    _equal_on_rust([strategy], {"library": library, **options})


def test_prepared_families_read_through_symbol_extern_run_on_rust():
    """Extern("SYM", ...) builds the indicator on that symbol's column alone, with available bars."""
    strategies = [
        _strategy("ext1", 'Extern("EEE", Slope(20)) > 0 and C > C[5]', 'Extern("AAA", HVOL(10)) + ROC(C, 5)', "C < C[3]"),
        _strategy("ext2", 'Extern("DDD", MACDH(12, 26, 9)) > 0', 'Extern("EEE", NATR(14)) + ROC(C, 5)', "C < C[3]"),
    ]
    _equal_on_rust(strategies)


def test_row_functions_run_on_rust():
    strategies = [
        _strategy("cdf", "cdf(ROC(C, 5) / 5) > 0.55", "cdf(ROC(C, 20) / 10)", "cdf(ROC(C, 3) / 3) < 0.3"),
        _strategy("icdf", "icdf(PercentRank(C, 50) / 101 + 0.001) > 0.2", "icdf(RSI(C, 14) / 100)",
                  "icdf(RSI(C, 5) / 100) < -0.5"),
        _strategy("inset", "InSet(DayOfWeek, 1, 3, 5) and C > MA(C, 20)", "InSet(BarNum % 4, 0, 1) + ROC(C, 10)",
                  "InSet(DayOfWeek, 2)"),
        _strategy("rescale", "Rescale(RSI(C, 14), 30, 70, 0, 1) > 0.6",
                  "Rescale(ROC(C, 20), -10, 10, -1, 1, 1)", "Rescale(RSI(C, 5), 0, 100, 0, 10) < 3"),
    ]
    _equal_on_rust(strategies)


def test_strategy_clock_forms_stay_on_python():
    """Clock preparation builds these families in float64 (tf_resolve._clock_indicator_matrices): not ported,
    refused before the run, also beside a test-clock strategy."""
    weekly = replace(REGRESSION[0], name="weekly", decision_timeframe="1w")
    _stays_on_python([weekly, TREND[0]], "slope on a strategy or Data clock")


def test_one_strategy_on_its_own_clock_equal_to_the_test_clock_runs_on_rust():
    """An explicit decision_timeframe equal to the test's clock is the test clock (the prepared matrices)."""
    _equal_on_rust([replace(VOLATILITY[0], decision_timeframe="1d"), REGRESSION[0], TREND[0]])


# Every ported family, against Python's prepared indicator matrix itself (evalcheck: the Library item resolves to
# the matrix Python builds for the name; Rust evaluates the same formula). Exact: no tolerance, same missing cells.
_FAMILY_VALUES = [
    "HVOL(20)", "HVOL(C, 7)", "NATR(14)", "NATR(C, 3)", "Slope(20)", "Slope(H, 50)", "LinReg(20)", "LinReg(O, 9)",
    "RSquared(20)", "RSquared(V, 30)", "StdErr(20)", "StdErr(L, 4)", "Correl(C, V, 20)", "Correl(H, L, 50)",
    "DCTop(20)", "DCBot(20)", "DCMid(20)", "DCTop(C, 55)", "MACD(12, 26)", "MACDS(12, 26, 9)", "MACDH(12, 26, 9)",
    "MACDH(5, 3, 40)", "Median(20)", "Median(H, 21)", "Median(V, 30)", "PDI(14)", "MDI(14)", "PDI(3)",
    "SinceHigh(20)", "SinceLow(20)", "SinceHigh(H, 50)", "SinceLow(L, 7)",
]
_LENGTH_ONE = ["HVOL(1)", "NATR(1)", "Slope(1)", "LinReg(1)", "RSquared(1)", "StdErr(1)", "StdErr(2)",
               "Correl(C, V, 1)", "DCTop(1)", "DCBot(1)", "DCMid(1)", "MACD(1, 1)", "MACDS(1, 2, 1)",
               "MACDH(1, 1, 1)", "Median(1)", "PDI(1)", "MDI(1)", "SinceHigh(1)", "SinceLow(1)"]
# Longer than the 3,200-bar history.
_LONGER_THAN_HISTORY = ["HVOL(4000)", "NATR(4000)", "Slope(4000)", "LinReg(4000)", "RSquared(4000)",
                        "StdErr(4000)", "Correl(C, V, 4000)", "DCTop(4000)", "DCMid(4000)", "MACD(4000, 5000)",
                        "MACDH(5, 4000, 4000)", "PDI(4000)", "SinceHigh(4000)", "SinceLow(4000)", "Median(4000)",
                        "Median(31)"]


def _short_symbol_frame():
    """The long panel plus FFF, a symbol with only 30 bars (fewer than most windows here)."""
    frame = _long_frame()
    tail = frame.xs("AAA", level="symbol").iloc[-30:].copy()
    tail["symbol"] = "FFF"
    return pd.concat([frame, tail.set_index("symbol", append=True)]).sort_index()


@pytest.mark.parametrize("formulas", [_FAMILY_VALUES, _LENGTH_ONE, _LONGER_THAN_HISTORY],
                         ids=["families", "length-one", "longer-than-history"])
@pytest.mark.parametrize("strict", [False, True], ids=["available-bars", "full-windows"])
def test_rust_values_equal_python_prepared_matrices(formulas, strict):
    from photontest.engine.rust.evalcheck import check_expressions
    options = {"rt_use_available_bars": False, "rt_adx_use_available_bars": True} if strict else {}
    checks = check_expressions(formulas, _short_symbol_frame(), options=options, rel=0.0)
    unequal = {text: check for text, check in checks.items()
               if not (check.passed and check.nan_positions_agree and check.max_relative_difference == 0.0)}
    assert not unequal, unequal


@pytest.mark.parametrize("formula", [
    "MACD(12, 26, 9)", "MACDS(12, 26, 9, 4)", "MACDH(12, 26, 9, 4)", "PDI(C, 14)", "MDI(C, 14)",
    "Correl(C, V)", "Slope(C, 20, 1)", "LinReg(C, 20, 1)", "RSquared(C, 20, 1)",
    "Median(H, 20, 3)", "HVOL(20, 252)", "NATR(C, 14, 1)", "DCTop(C, 20, 1)", "DCBot(L, 20)",
    "SinceHigh(L, 20)", "SinceLow(H, 20)", "SinceHigh(H, 20, 1)", "Slope(20.5)", "MACD(12, X)",
])
def test_other_argument_counts_and_forms_are_refused_before_the_run(formula):
    """Only the argument forms Python builds the prepared matrix for are lowered (Python raises for the others,
    MACD(12, 26, 9) included, which names a matrix but unpacks two lengths)."""
    from photontest.engine.rust.lower import lower
    strategy = _strategy("forms", f"{formula} > 0", "C", "0")
    program = lower([strategy], {"X": "C"}, base_timeframe="1d", options=OPTIONS)
    assert any(key.startswith("series:") for key in program.refusals), dict(program.refusals)


def test_stderr_of_two_series_in_an_entry_rule_is_refused_with_a_reason():
    """The Rust core has it in a Library or Data item only. In a rule the default core uses Python and says so."""
    from photontest.engine.rust.dispatch import RustFallbackRefused
    strategy = _strategy("stderr2", "StdErr(C, V, 20) > 0", "C", "0")
    with pytest.raises(RustFallbackRefused, match="StdErr is not in the fast engine yet"):
        _run([strategy], "rust_only")


def test_macd_with_three_lengths_raises_on_both_cores():
    strategy = _strategy("macd3", "MACD(12, 26, 9) > 0", "C", "0")
    for core in ("python", "rust"):
        with pytest.raises(ValueError, match="unpack"):
            run_backtest([strategy], _long_frame(), 100000.0, {**OPTIONS, "core": core})


@pytest.mark.parametrize("setup, reason", [
    ("tanh(C / 100 - 1) > 0", "own tanh"),
    ("InSet(C, 100, 101) or C > 0", "InSet of a float32 price"),
    ("InSet(C[1], 100.1) or C > 0", "InSet of a float32 price"),
    ("InSet(-C, -100.1) or C > 0", "InSet of a float32 price"),
    ("InSet(Round(C), 100) or C > 0", "InSet of a float32 price"),
    ("InSet(Px, 100.1) or C > 0", "InSet of a float32 price"),
    ("InSet(Wd, 1) or C > 0", "InSet of a float32 price"),
    ('InSet(Extern("AAA", C), 100) or C > 0', "InSet of a float32 price"),
])
def test_row_functions_python_computes_differently_stay_on_python(setup, reason):
    """numpy compares InSet's value in float32 when it comes from a price, an indicator, a Library or Data item or
    an Extern read; only constants and calendar or bar-count values are compared on Rust."""
    library = {"Px": "C * 1", "Wd": "DayOfWeek"}
    _stays_on_python([_strategy("refused", setup, "C", "0")], reason, {"library": library})


def test_inset_of_calendar_and_bar_count_values_runs_on_rust():
    _equal_on_rust([_strategy("inset2", "InSet(DayOfWeek, 1, 3, 5) and C > MA(C, 20)",
                              "InSet(BarNum % 4, 0, 1) + InSet(-(BarNum % 3), -1) + ROC(C, 10)",
                              "InSet(BarNum % 5, 2) or InSet(DayOfWeek, 2)")])
