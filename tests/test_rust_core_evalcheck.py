"""Compare Rust columns with the matrices actually prepared by the Python engine."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from photontest.engine.rust.evalcheck import check_expressions
from photontest.expr_eval import ExpressionError


def panel(timeframe, rows=80):
    dates = pd.date_range("2024-01-01", periods=rows, freq="h" if timeframe == "1h" else "D")
    frames = []
    for symbol, start in [("AAA", 0), ("LATE", 9)]:
        k = np.arange(rows - start)
        c = 30 + .17 * k + 2.3 * np.sin(k * .71)
        f = pd.DataFrame({"date": dates[start:], "symbol": symbol,
                          "O": c + .13, "H": c + 1.1, "L": c - .9,
                          "C": c, "V": 1000. + k})
        # Both a missing physical bar and a missing expression operand on a price bar.
        f.loc[[15, 16, 39], ["O", "H", "L", "C", "V"]] = np.nan
        f.loc[[24, 32], "V"] = np.nan
        frames.append(f)
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


EXPRESSIONS = [
    "Sum(C,3)", "MA(C,3)", "MA(3)", "rt_ma(C,3)", "rt_sum(C,3)",
    "Highest(C,3)", "Lowest(C,3)", "Highest(3)", "Lowest(3)",
    "ROC(C,3)", "ROC(3)", "ATR(3)", "ADX(3)", "CCI(3)", "RSI(3)",
    "RSI(C+1,3)", "RSI(C,3)", "MA(C+1,3)", "Highest(C+1,3)", "Lowest(C+1,3)",
    "ROC(C+1,3)", "PercentRank(C,3)", "rt_round(C,0.25)",
    "rt_round(-C,0.25,1)", "rt_round(C,0.25,-1)", "rt_round(C,0)",
    "rt_round(C)", "rt_round(C,-1)", "rt_round(C,NaN)", "rt_round(C,0.5,NaN)",
    "rt_round(C-C[1],0.2,If(C>32,1,-1))",
    "Abs(C-32)", "IsNaN(C)", "Sum(V,3)", "rt_ma(V,3)", "rt_sum(V,3)",
    "MA(C,min(BarNum,3))", "Highest(C,min(BarNum,3))", "Lowest(C,min(BarNum,3))",
    "rt_ma(V,min(BarNum,3))", "ROC(C,min(BarNum,3))",
    "rt_percentrank(C,min(BarNum,3))", "MA(Sum(C,3),3)",
    *[f"{fn}(C,1)" for fn in ["Sum", "MA", "rt_ma", "rt_sum", "Highest", "Lowest", "PercentRank"]],
    *[f"{fn}(C,100)" for fn in ["Sum", "MA", "rt_ma", "rt_sum", "Highest", "Lowest", "ROC", "PercentRank"]],
    *[f"{fn}(1)" for fn in ["ATR", "ADX", "CCI", "RSI"]],
]


@pytest.mark.parametrize("available", [False, True])
def test_setup_offset_indicators_and_modulo_match_prepared_columns(available):
    expressions = ["rt_percentrankn(40, V-C, 7)", "rt_percentrankn(40, V-C, 7)[0]",
                   "rt_percentrankn(40, V-C, 7)[1]", "C[BarNum % 3]",
                   "(C-32) % 3", "(C-32) % -3", "C % 0"]
    reports = check_expressions(expressions, panel("1d"),
        options={"use_available_bars": available, "data_validation_mode": "off", "time_index_guard": "off"})
    assert all(r.passed for r in reports.values()), {k: v for k, v in reports.items() if not v.passed}


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
@pytest.mark.parametrize("available", [False, True])
def test_functions_match_engine(timeframe, available):
    reports = check_expressions(EXPRESSIONS, panel(timeframe),
                                options={"use_available_bars": available, "data_validation_mode": "off",
                                         "time_index_guard": "off"}, base_timeframe=timeframe)
    assert list(reports) == EXPRESSIONS
    assert all(r.passed for r in reports.values()), {k: v for k, v in reports.items() if not v.passed}


def test_comparison_detects_wrong_values_and_missingness(monkeypatch):
    import photon_rust_core

    original = photon_rust_core.evaluate

    def wrong(*args, **kwargs):
        columns = original(*args, **kwargs)
        columns[0][5] += 1
        columns[1][6] = np.nan
        return columns

    monkeypatch.setattr(photon_rust_core, "evaluate", wrong)
    reports = check_expressions(["C", "Abs(C)"], panel("1d"),
                                options={"data_validation_mode": "off"}, base_timeframe="1d")
    assert not reports["C"].passed
    assert reports["C"].max_relative_difference > .01
    assert reports["C"].nan_positions_agree
    assert not reports["Abs(C)"].passed
    assert not reports["Abs(C)"].nan_positions_agree


def test_oracle_precision_and_input_preservation():
    frame = panel("1d")
    before = frame.copy(deep=True)
    options = {"library": {"price": "C"}, "use_available_bars": False, "data_validation_mode": "off"}
    options_before = deepcopy(options)
    reports = check_expressions(["price", "MA(price,3)"], frame, options=options, base_timeframe="1d")
    assert all(r.passed for r in reports.values())
    assert reports["price"].oracle_dtype == "float64"
    pd.testing.assert_frame_equal(frame, before)
    assert options == options_before


@pytest.mark.parametrize("text", ["rt_ma(C,BarNum)", "Sum(C,BarNum)", "ATR(C,3)", "CCI(C,3)"])
def test_unsupported_signatures_refuse_clearly(text):
    with pytest.raises((ValueError, ExpressionError), match="constant|length|requires|sources|supported|literal"):
        check_expressions([text], panel("1d"), options={"data_validation_mode": "off"}, base_timeframe="1d")


@pytest.mark.parametrize("available", [False, True])
def test_computed_constant_sum_length(available):
    report = check_expressions(["Sum(C,1+2)", "MA(C,1+2)", "ROC(C,1+2)", "Sum(C,If(IsNaN(C),3,3))"], panel("1d"),
                               options={"data_validation_mode": "off", "use_available_bars": available},
                               base_timeframe="1d")
    assert all(r.passed for r in report.values()), report


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("seed", ["photon", "realtest", " RealTest "])
def test_adx_seed_options_and_library_override(available, seed):
    reports = check_expressions(["ADX(3)", "MA(C,3)", "rt_ma(C,3)", "RSI(C,3)"], panel("1d"),
                                options={"data_validation_mode": "off", "use_available_bars": not available,
                                         "rt_adx_use_available_bars": available, "rt_adx_seed_mode": seed,
                                         "rt_library_use_available_bars": available}, base_timeframe="1d")
    assert all(r.passed for r in reports.values()), reports


@pytest.mark.parametrize("available", [False, True])
def test_library_scalar_lengths(available):
    reports = check_expressions(["RSI(C,n)", "RSI(n)", "MA(C,n)", "rt_ma(C,n)", "Highest(C,n)"],
                                panel("1d"), options={"library": {"n": 3}, "use_available_bars": available,
                                                     "data_validation_mode": "off"}, base_timeframe="1d")
    assert all(r.passed for r in reports.values()), reports


@pytest.mark.parametrize("available", [False, True])
def test_computed_sum_retains_engine_float32_rounding(available):
    frame = pd.DataFrame({"O": 100.1, "H": 101.1, "L": 99.1, "C": 100.1, "V": 1000.},
                         index=pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=6), ["AAA"]],
                                                          names=["date", "symbol"]))
    text = "Sum(C,If(IsNaN(C),3,3))-Sum(C,3)"
    reports = check_expressions([text], frame, options={"use_available_bars": available}, base_timeframe="1d")
    assert reports[text].passed, reports


@pytest.mark.parametrize("available", [False, True])
def test_native_percentrank_rejects_infinite_history_until_expiry(available):
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": [1., 0., 1., 2., 3., 4.]},
                         index=pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=6), ["AAA"]],
                                                          names=["date", "symbol"]))
    texts = ["rt_percentrank(ROC(V,1),2)", "rt_percentrank(ROC(V,1),min(BarNum,2))",
             "Highest(ROC(V,1),2)", "Lowest(ROC(V,1),2)"]
    reports = check_expressions(texts, frame, options={"use_available_bars": available}, base_timeframe="1d")
    assert all(r.passed for r in reports.values()), reports


@pytest.mark.parametrize("context", ["inline", "stored"])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("period", [1, 3, 14])
def test_native_ema_family_precision_windows(context, available, period):
    # Cross the finite-window boundary, with physical gaps, late listing,
    # missing expression operands, nested startup and zero gain/loss controls.
    expressions = []
    for kind in ("ema", "atr", "rsi", "rsif", "adx"):
        for source in ("C", "V", "C[2]", "C-C"):
            hl = ",H,L" if kind in {"atr", "adx"} else ""
            expressions.append(f"rt_{context}_{kind}({source},{period}{hl},C,{int(available)})")
    expressions.append(
        f"rt_{context}_ema(rt_{context}_ema(C,3,C,0),{period},C,{int(available)})")
    reports = check_expressions(expressions, panel("1d", rows=240),
        options={"data_validation_mode": "off", "time_index_guard": "off"}, rel=2e-12)
    assert all(report.passed for report in reports.values()), {
        text: report for text, report in reports.items() if not report.passed}


def test_exact_mode_fails_a_one_ulp_difference(monkeypatch):
    import photon_rust_core
    frame = panel("1d", rows=50)
    options = {"data_validation_mode": "off", "time_index_guard": "off"}
    assert check_expressions(["C*1.1"], frame, options=options, exact=True)["C*1.1"].passed
    evaluate = photon_rust_core.evaluate

    def nudged(*args, **kwargs):
        columns = [np.array(column, dtype=np.float64) for column in evaluate(*args, **kwargs)]
        i = int(np.flatnonzero(np.isfinite(columns[0]))[0])
        columns[0][i] = np.nextafter(columns[0][i], np.inf)
        return columns

    monkeypatch.setattr(photon_rust_core, "evaluate", nudged)
    assert check_expressions(["C*1.1"], frame, options=options, exact=False)["C*1.1"].passed
    report = check_expressions(["C*1.1"], frame, options=options, exact=True)["C*1.1"]
    assert not report.passed and report.tolerance == 0. and report.max_relative_difference > 0.
    monkeypatch.setenv("PHOTON_RUST_COMPARE_EXACT", "1")
    assert not check_expressions(["C*1.1"], frame, options=options)["C*1.1"].passed
