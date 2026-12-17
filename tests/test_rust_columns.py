"""Script columns (photontest/columns.py) on the Rust core, compared with the Python engine.

A script column reads only prices, dates and symbols through the Rust glue's guarded views, never the run options
that run.py rewrites for economics or SymInfo. So the Rust core runs it beside those bindings
(spec._feature_provider_outputs). A configured feature provider keeps the refusal, alone
(tests/test_feature_provider_refusal_pin.py) or next to script columns. Script columns never move the test start,
are missing after the test end on both cores, and formulas over them match a plain data column."""
from __future__ import annotations

import re
import types
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest import AdvancedStrategy
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests import columns_fixtures

pytest.importorskip("photon_rust_core")

RT = {"allocator_mode": "realtest"}
SYMBOLS = ("AAA", "BBB", "CCC")
Z = "tests.columns_fixtures:cross_sectional_z"
MEAN = "tests.columns_fixtures:rolling_mean"
_PROVIDER = "tests.feature_provider_helpers:build_quality_provider"
_REFUSAL = ("core='rust_only': the Rust core cannot run this backtest: feature providers with imported lists, "
            "SymInfo or FlexData timeframe sources are not supported yet")
_POINT_VALUES = {"AAA": {"point_value": 1}, "BBB": {"point_value": 2}, "CCC": {"point_value": 4}}
# Imported economics (heterogeneous point values) and a SymInfo instrument field read by a formula.
_BINDINGS = {
    "economics": ({"realtest_data_bindings": {"economics": True}, "instrument_metadata_by_symbol": _POINT_VALUES},
                  "MomZ > 0"),
    "syminfo": ({"realtest_data_bindings": {"economics": True, "metadata": [
        {"column": "_rt_pointvalue", "field": "point_value", "kind": "instrument"}]},
        "instrument_metadata_by_symbol": _POINT_VALUES}, "MomZ > 0 and _rt_pointvalue < 3"),
}


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.columns_fixtures")


def _frame(rows=80, symbols=SYMBOLS):
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    frames = []
    for i, symbol in enumerate(symbols):
        k = np.arange(rows)
        close = 50 + 3 * np.sin(k * .4 * (i + 1)) + .1 * k
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": close, "H": close + 1, "L": close - 1,
                                    "C": close, "V": 1000. + k}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _strategy(entry, score="C", exit_rule="bars_held == 2"):
    return [AdvancedStrategy(name="Q", side="long", entry_setup=entry, exit_rule=exit_rule, setup_score=score,
                             qty_type="percent", quantity=0.2, max_positions=2)]


def _rows(result):
    return result if isinstance(result, list) else [result]


def _run(strategies, frame, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame, 100_000, {**RT, **options})


def _match(strategies, frame, options):
    """Python, then Rust with no fallback allowed; equal results. Returns the Python result."""
    reference = _run(strategies, frame, dict(options))
    candidate = _run(strategies, frame, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in _rows(candidate))
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return reference


def _trades(result):
    return [(t["symbol"], t["entry_date"], t["exit_date"]) for row in _rows(result) for t in row["trades"]]


# ---------------------------------------------------------------- the narrowed refusal


@pytest.mark.parametrize("source", list(_BINDINGS))
def test_script_column_beside_economics_or_syminfo_runs_on_rust_like_python(source):
    bindings, entry = _BINDINGS[source]
    options = {"feature_providers": [pt.Column(Z, alias="MomZ")], **bindings}
    reference = _match(_strategy(entry, "MomZ"), _frame(), options)
    trades = [t for row in _rows(reference) for t in row["trades"]]
    assert len(trades) >= 10
    assert {t["point_value"] for t in trades} >= {1.0, 2.0}  # the bindings are in play


@pytest.mark.parametrize("source", list(_BINDINGS))
def test_a_config_provider_beside_a_script_column_keeps_the_refusal(source):
    from photontest.engine.rust.dispatch import RustFallbackRefused

    bindings, _ = _BINDINGS[source]
    options = {"feature_providers": [pt.Column(Z, alias="MomZ"), _PROVIDER], "core": "rust_only", **bindings}
    with pytest.raises(RustFallbackRefused, match=re.escape(_REFUSAL)):
        _run(_strategy("MomZ > 0 and quality_gate > -1e9"), _frame(), options)


# ---------------------------------------------------------------- start, end and values


@pytest.mark.parametrize("extra", [
    {"rt_use_available_bars": False},  # strict windows: a provider's history bars would delay the start
    {"rt_use_available_bars": False, "analysis_start": "2024-01-08"},
    {},
])
def test_script_column_warmup_does_not_move_the_first_entry(extra):
    # The strategy may enter on every bar, so the first trade marks the first executable row. A configured provider
    # with 12 history bars moves it (test_rust_core_gap_followup_a.py); a column with warmup 12 does not.
    every_bar = "C > MA(C, 3) or C <= MA(C, 3)"
    column = pt.Column(MEAN, alias="Mean12", window=12)
    reference = _match(_strategy(f"{every_bar} or Mean12 > 0", exit_rule="bars_held == 1"), _frame(),
                       {"feature_providers": [column], **extra})
    plain = _run(_strategy(every_bar, exit_rule="bars_held == 1"), _frame(), extra)
    first = min(trade["entry_date"] for row in _rows(reference) for trade in row["trades"])
    assert first < 12
    assert first == min(trade["entry_date"] for row in _rows(plain) for trade in row["trades"])


def _record_column_values(monkeypatch, alias):
    """The column's dense values each core computes: run.py on Python, the Rust glue on Rust."""
    import photontest.engine.run as run_module
    import photontest.feature_providers as provider_module

    seen: dict[str, np.ndarray] = {}

    def spy(core, original):
        def compute(*args, **kwargs):
            outputs, details = original(*args, **kwargs)
            seen[core] = np.array(outputs[alias], dtype=np.float64)
            return outputs, details
        return compute

    monkeypatch.setattr(run_module, "compute_feature_providers", spy("python", run_module.compute_feature_providers))
    monkeypatch.setattr(provider_module, "compute_feature_providers",
                        spy("rust", provider_module.compute_feature_providers))
    return seen


def test_values_after_the_test_end_are_missing_and_equal_on_both_cores(monkeypatch):
    seen = _record_column_values(monkeypatch, "MomZ")
    bindings, entry = _BINDINGS["economics"]
    end = 60  # 2024-03-01; the data runs 19 bars past it
    options = {"feature_providers": [pt.Column(Z, alias="MomZ")], "analysis_end": "2024-03-01", **bindings}
    _match(_strategy(entry, "MomZ"), _frame(), options)
    assert set(seen) == {"python", "rust"}
    np.testing.assert_array_equal(seen["python"], seen["rust"])
    assert np.isnan(seen["rust"][end + 1:]).all()
    assert np.isfinite(seen["rust"][1:end + 1]).all()  # warmup 1, then values up to the end date


# ---------------------------------------------------------------- formulas over a column


def _with_data_column(frame):
    """The frame plus the column's values as an ordinary data column (the formulas' oracle)."""
    bars = types.SimpleNamespace(C=frame["C"].unstack("symbol"))
    values = columns_fixtures.cross_sectional_z(bars)
    values.iloc[:1] = np.nan  # the declared warmup of 1 own bar
    out = frame.copy()
    out["MomZ"] = values.stack(future_stack=True).reindex(frame.index).to_numpy()
    return out


@pytest.mark.parametrize("entry,score,library", [
    ("MA(MomZ, 10) > 0", "MA(MomZ, 10)", {}),
    ("MomZ[1] > 0", "MomZ[1]", {}),
    ("#rank(MomZ) <= 1 and MA(MomZ[1], 5) > -1", "#rank(MomZ)", {}),
    ("zma > 0 and zprev > -0.5", "zrank", {"zma": "MA(MomZ, 10)", "zrank": "#rank(MomZ)", "zprev": "MomZ[1]"}),
    ("zz > 0", "zz", {"zm": "MA(MomZ, 10)", "zz": "zm - MA(zm, 3) + MomZ[2]"}),
])
def test_formulas_over_a_column_match_a_data_column_on_both_cores(entry, score, library):
    strategies = _strategy(entry, score)
    options = {"library": library} if library else {}
    oracle = _run(strategies, _with_data_column(_frame()), options)
    reference = _match(strategies, _frame(), {"feature_providers": [pt.Column(Z, alias="MomZ")], **options})
    assert len(_trades(oracle)) >= 10
    assert _trades(reference) == _trades(oracle)


# ---------------------------------------------------------------- causal_check = off is reported


def _notes(result):
    return [item for row in _rows(result)[:1] for item in row.get("build_warning_details") or ()
            if item["handler"] == "causal_check_off"]


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_causal_check_off_is_reported_naming_the_columns(core):
    columns = [pt.Column(Z, alias="MomZ", causal_check="off"), pt.Column(MEAN, alias="Mean3", window=3),
               pt.Column(MEAN, alias="Mean5", window=5, causal_check="off")]
    result = _run(_strategy("MomZ > 0 and Mean3 > Mean5"), _frame(), {"feature_providers": columns, "core": core})
    assert all(row.get("core_path") == ("rust" if core == "rust_only" else None) for row in _rows(result))
    assert _notes(result) == [{
        "stage": "info", "handler": "causal_check_off", "strategy": None, "symbol": None, "bar": None,
        "expression": None, "exception_type": "Info", "fallback_action": "not_checked",
        "message": "look-ahead checks are off for script columns 'MomZ', 'Mean5' (causal_check = \"off\")"}]


def test_causal_check_off_lines_are_equal_on_both_cores():
    options = {"feature_providers": [pt.Column(Z, alias="MomZ", causal_check="off")]}
    reference = _match(_strategy("MomZ > 0"), _frame(), options)
    candidate = _run(_strategy("MomZ > 0"), _frame(), {**options, "core": "rust_only"})
    assert len(_notes(reference)) == 1
    assert [row.get("build_warning_details") for row in _rows(candidate)] == \
        [row.get("build_warning_details") for row in _rows(reference)]


@pytest.mark.parametrize("providers", [[pt.Column(Z, alias="MomZ")], [_PROVIDER]])
@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_no_line_when_every_check_is_on_or_there_is_no_script_column(core, providers):
    result = _run(_strategy("C > 0"), _frame(), {"feature_providers": providers, "core": core})
    assert _notes(result) == []


def test_one_strategy_not_in_a_list_runs_a_column_on_rust():
    """A bare strategy (not a list) with a column used to crash the Rust glue with
    "'AdvancedStrategy' object is not iterable" before any fallback (spec._feature_provider_outputs)."""
    options = {"core": "rust_only", **RT, "feature_providers": [pt.Column(Z, alias="MomZ")]}
    strategy = _strategy("MomZ > 0", score="MomZ")[0]
    result = pt.run_backtest_advanced_fast(strategy, _frame(), initial_capital=100_000, options=options)
    assert result["core_path"] == "rust"
    python = pt.run_backtest_advanced_fast(strategy, _frame(), initial_capital=100_000,
                                           options={**options, "core": "python"})
    assert len(result["trades"]) == len(python["trades"]) > 0
