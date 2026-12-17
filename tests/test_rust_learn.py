"""Learn forecasts (photontest/learn) on the Rust core, compared with the Python engine.

The Rust glue (engine/rust/spec.py) runs the Python preparation up to the Learn step (run.py with
``learn_only=True``) once every refusal it can check before the fit has passed, and hands the forecasts to the core
as input columns. Both cores therefore compute the forecasts with one code path, and a run the glue refuses fits only
once, on Python (the core's own refusal or a panic after the fit still fits again, rarely). Name clashes, a malformed
``learn`` value and the other Learn refusals are the same ValueError on both cores. Tests use ``model = ridge`` (no
LightGBM) and trust ``tests.columns_fixtures`` through ``PHOTONTEST_TRUSTED_COLUMN_MODULES``.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest as pt
import photontest.engine.run as run_module
import photontest.learn.fit as fit_module
import photontest.learn.prepass as prepass
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests import learn_fixtures

pytest.importorskip("photon_rust_core")

RT = {"allocator_mode": "realtest"}
Z = "tests.columns_fixtures:cross_sectional_z"
IBS = "(C - L) / (H - L)"


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.columns_fixtures")


def _panel(days=260):
    return learn_fixtures.planted_edge(seed=3, days=days, symbols=8)


def _learn(features=("C / O - 1",), alias="Pred", **settings):
    return pt.Learn("FwdRet(5)", list(features), alias=alias, **{"model": "ridge", "retrain": 20, "window": 100,
                                                                   **settings})


def _strategy(entry="Pred > 0", exit_rule="bars_held >= 2", score="Pred", name="Q"):
    return pt.AdvancedStrategy(name=name, side="long", entry_setup=entry, exit_rule=exit_rule, setup_score=score,
                               qty_type="percent", quantity=0.1, max_positions=4)


def _syminfo(panel):
    """Imported economics with a SymInfo field a formula reads (tests/test_rust_columns.py _BINDINGS['syminfo'])."""
    values = {symbol: {"point_value": (1, 2, 4)[j % 3]} for j, symbol in enumerate(panel.symbols)}
    return {"realtest_data_bindings": {"economics": True, "metadata": [
        {"column": "_rt_pointvalue", "field": "point_value", "kind": "instrument"}]},
        "instrument_metadata_by_symbol": values}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _run(strategies, frame, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame, 100_000.0, {**RT, **options})


def _match(strategies, frame, options):
    """Python, then Rust with no fallback allowed; equal results. Returns both results."""
    reference = _run(strategies, frame, {**options, "core": "python"})
    candidate = _run(strategies, frame, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in _rows(candidate))
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return reference, candidate


def _trades(result):
    return [(t["symbol"], t["entry_date"], t["exit_date"]) for row in _rows(result) for t in row["trades"]]


def _spy_forecasts(monkeypatch):
    """The forecasts each run_learn call returns, in call order (both cores call it)."""
    seen: list[dict[str, np.ndarray]] = []
    original = prepass.run_learn

    def run_learn(*args, **kwargs):
        outputs, block, notes = original(*args, **kwargs)
        seen.append({alias: np.array(values) for alias, values in outputs.items()})
        return outputs, block, notes

    monkeypatch.setattr(prepass, "run_learn", run_learn)
    return seen


def _spy_learn_only(monkeypatch):
    """How often the Python preparation runs with learn_only=True and with learn_only=False."""
    calls = {True: 0, False: 0}
    original = run_module._run_backtest_scheduled

    def scheduled(*args, learn_only=False, **kwargs):
        calls[learn_only] += 1
        return original(*args, learn_only=learn_only, **kwargs)

    monkeypatch.setattr(run_module, "_run_backtest_scheduled", scheduled)
    return calls


# ---------------------------------------------------------------- the chain on the Rust core


def test_column_formula_learn_and_score_run_on_rust_like_python_beside_syminfo(monkeypatch):
    panel = _panel()
    forecasts = _spy_forecasts(monkeypatch)
    library = {"IBS": IBS, "Mix": "MomZ + IBS", "x": "Pred * 2", "r": "#rank(Pred)", "m": "MA(Pred, 10)"}
    options = {"feature_providers": [pt.Column(Z, alias="MomZ")], "library": library,
               "learn": [_learn(["Mix", "C / O - 1"])], **_syminfo(panel)}
    strategy = _strategy("x > 0 and r <= 4 and _rt_pointvalue < 3", exit_rule="Pred < 0 or bars_held >= 3",
                         score="m")
    reference, candidate = _match([strategy], panel.frame(), options)
    trades = [t for row in _rows(reference) for t in row["trades"]]
    assert len(trades) >= 10
    assert {t["point_value"] for t in trades} == {1.0, 2.0}  # the SymInfo binding is in play
    assert len(forecasts) == 2  # one fit per core
    np.testing.assert_array_equal(forecasts[0]["Pred"], forecasts[1]["Pred"])
    assert _trades(candidate) == _trades(reference)


def test_forecasts_are_equal_on_both_cores_and_missing_after_the_test_end(monkeypatch):
    panel = _panel()
    end = 220
    forecasts = _spy_forecasts(monkeypatch)
    options = {"learn": [_learn()], "analysis_end": panel.dates[end].strftime("%Y-%m-%d")}
    _match([_strategy()], panel.frame(), options)
    python, rust = (seen["Pred"] for seen in forecasts)
    np.testing.assert_array_equal(python, rust)
    for values in (python, rust):
        assert np.isnan(values[end + 1:]).all()
        assert np.isfinite(values[101:end + 1]).all()  # window 100: the first cutoff is row 100


def test_a_clocked_script_reads_learn_on_rust_like_python(tmp_path, monkeypatch):
    from photontest.realtest_execution import run_rts

    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    panel = _panel()
    rows, cols = np.nonzero(np.isfinite(panel.C))
    pd.DataFrame({"Date": panel.dates[rows].strftime("%Y-%m-%d"), "Symbol": np.asarray(panel.symbols)[cols],
                  **{name: np.round(getattr(panel, key)[rows, cols], 4) for name, key in
                     (("Open", "O"), ("High", "H"), ("Low", "L"), ("Close", "C"), ("Volume", "V"))}}
                 ).to_csv(tmp_path / "bars.csv", index=False)
    path = tmp_path / "learn.rts"
    path.write_text(CLOCKED)
    python = run_rts(path, engine_options={"core": "python"})
    rust = run_rts(path, engine_options={"core": "rust_only"})
    assert rust.core_path == "rust", rust.core_fallback
    assert len(python.results[0]["trades"]) > 20
    pd.testing.assert_frame_equal(pd.DataFrame(python.results[0]["trades"]),
                                  pd.DataFrame(rust.results[0]["trades"]))
    assert json.dumps(rust.results[0]["learn"]) == json.dumps(python.results[0]["learn"])


CLOCKED = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    SaveAs: bars.rtd

Settings:
    DataFile: bars.rtd
    StartDate: Earliest
    EndDate: Latest

Data:
    BarSize: Daily
    IBS: (C - L) / (H - L)
    Pred: Learn(target = FwdRet(5), features = [IBS, C / O - 1], model = ridge, retrain = 20, window = 100)

Strategy: Leaders
    Side: Long
    EntrySetup: Pred > 0 and IBS < 0.8
    ExitRule: Pred < 0 or BarsHeld >= 5
    SetupScore: Pred
    Quantity: 10
    QtyType: Percent
    MaxPositions: 3
"""


# ---------------------------------------------------------------- fits run once, after the glue's refusals


def test_a_run_the_rust_core_refuses_fits_once_on_python(monkeypatch):
    calls = _spy_learn_only(monkeypatch)
    forecasts = _spy_forecasts(monkeypatch)
    frame = _panel(200).frame()
    # portfolio_spec refuses this option after the lowering: the forecasts are asked for only after it
    refused = {"learn": [_learn()], "entry_order_price_requires_full_lookback": True, "core": "rust"}
    result = _run([_strategy()], frame, refused)
    assert result["core_path"] == "python"
    assert "entry_order_price_requires_full_lookback" in result["core_fallback"]["reason"]
    assert calls == {True: 0, False: 1} and len(forecasts) == 1
    result = _run([_strategy()], frame, {"learn": [_learn()], "core": "rust"})
    assert result["core_path"] == "rust" and not result.get("core_fallback")
    assert calls == {True: 1, False: 1} and len(forecasts) == 2


def _falls_back_before_the_fit(monkeypatch, strategy, frame, options, reason):
    """A Rust refusal the glue can check before the fit: the run falls back and fits once, on Python."""
    calls = _spy_learn_only(monkeypatch)
    forecasts = _spy_forecasts(monkeypatch)
    result = _run([strategy], frame, {**options, "learn": [_learn()], "core": "rust"})
    assert result["core_path"] == "python"
    assert reason in result["core_fallback"]["reason"]
    assert calls == {True: 0, False: 1} and len(forecasts) == 1
    assert result["trades"] and "learn" in result


def test_a_calendar_refusal_comes_before_the_fit(monkeypatch):
    from photontest.engine.rust import spec

    original = spec._feature_provider_outputs

    def short(*args, **kwargs):
        # the provider's rows miss the grid's last row, a calendar other than the input's
        provider = original(*args, **kwargs)
        return {**provider, "dates": provider["dates"][:-1],
                "outputs": {name: values[:-1] for name, values in provider["outputs"].items()}}

    monkeypatch.setattr(spec, "_feature_provider_outputs", short)
    _falls_back_before_the_fit(monkeypatch, _strategy("Pred > 0 and MomZ > -9"), _panel(200).frame(),
                               {"feature_providers": [pt.Column(Z, alias="MomZ")]},
                               "prepared outputs on a calendar other than the input's")


def test_a_value_file_refusal_comes_before_the_fit(monkeypatch, tmp_path):
    from photontest.engine.rust import spec

    panel = learn_fixtures.late_symbol(_panel(200), first_row=50)
    rows, cols = np.nonzero(np.isfinite(panel.C))
    path = tmp_path / "values.csv"
    pd.DataFrame({"Date": panel.dates[rows].strftime("%Y-%m-%d"), "Symbol": np.asarray(panel.symbols)[cols],
                  "Score": rows % 7}).to_csv(path, index=False)
    original = spec.prepare_static_inputs

    def early(*args, **kwargs):
        # the file has a value on the first row, before the late symbol lists
        columns = {ident: np.array(values) for ident, values in original(*args, **kwargs).items()}
        for values in columns.values():
            values[:, 0] = 1.0
        return columns

    monkeypatch.setattr(spec, "prepare_static_inputs", early)
    definitions = {"Score": {"expression": "#DataValueFile", "bar_size": "1d", "value_file": str(path)},
                   "Lagged": {"expression": "Score[1]", "bar_size": "1d"}}  # a producer lag over the file
    _falls_back_before_the_fit(monkeypatch, _strategy("Pred > 0 and Lagged >= 0"), panel.frame(),
                               {"data_definitions": definitions},
                               "a producer lag or window over Data value file values before a symbol lists")


def test_a_run_without_learn_never_asks_for_forecasts(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("Learn code ran in a run without Learn")

    calls = _spy_learn_only(monkeypatch)
    monkeypatch.setattr(prepass, "check_run", never)
    monkeypatch.setattr(prepass, "run_learn", never)
    result = _run([_strategy("C > MA(C, 5)", score="C")], _panel(120).frame(), {"core": "rust_only"})
    assert result["core_path"] == "rust" and result["trades"]
    assert "learn" not in result
    assert calls == {True: 0, False: 0}


# ---------------------------------------------------------------- notes and the report


def _details(result):
    return [row.get("build_warning_details") for row in _rows(result)]


def test_learn_notes_and_the_report_are_equal_on_both_cores():
    options = {"feature_providers": [pt.Column(Z, alias="MomZ", causal_check="off")], "learn": [_learn()]}
    strategies = [_strategy("Pred > 0 and MomZ > -9"), _strategy("Pred < 0", name="Short")]
    reference, candidate = _match(strategies, _panel(200).frame(), options)
    assert _details(candidate) == _details(reference)
    handlers = [item["handler"] for item in _details(candidate)[0]]
    learn_notes = [i for i, handler in enumerate(handlers) if handler == "learn_report"]
    assert learn_notes and handlers.index("causal_check_off") < learn_notes[0]
    rows = _rows(candidate)
    assert len(rows) == 3 and all(row["learn"] is rows[0]["learn"] for row in rows)
    assert json.dumps(rows[0]["learn"], allow_nan=False) == json.dumps(_rows(reference)[0]["learn"], allow_nan=False)


# ---------------------------------------------------------------- the same refusals on both cores


def _with_column(frame, name):
    out = frame.copy()
    out[name] = 0.0
    return out


@pytest.mark.parametrize("case, expected", [
    ("data column", "Learn 'Pred' has the name of a data column 'Pred'; give the Learn another name"),
    ("library", "Learn 'Pred' already names a Library or Data item"),
    ("data definition", "Learn 'Pred' already names a Library or Data item"),
    ("script column", "Learn 'Pred' has the name of a script column 'PRED'"),
    ("feature", "Learn 'Pred' feature 1 (fut / 5) through 'fut': UntilTrue(...) looks at future bars"),
])
def test_a_learn_refusal_is_the_same_value_error_on_both_cores(monkeypatch, case, expected):
    monkeypatch.setattr(fit_module, "walk_forward", lambda *a, **k: pytest.fail("fitted before the refusal"))
    frame = _panel(120).frame()
    # The Rust core refuses this option after the lowering; the Learn refusal comes first, so it stays a ValueError.
    options = {"learn": [_learn()], "entry_order_price_requires_full_lookback": True}
    if case == "data column":
        frame = _with_column(frame, "Pred")
    elif case == "library":
        options["library"] = {"pred": "C * 2"}
    elif case == "data definition":
        options["data_definitions"] = {"Pred": {"expression": "C * 2", "bar_size": "1d"}}
    elif case == "script column":
        options["feature_providers"] = [pt.Column(Z, alias="PRED")]
    else:
        options.update(learn=[_learn(["fut / 5"])], library={"fut": "UntilTrue(C > O, 5)"})
    messages = []
    for core in ("python", "rust_only"):
        with pytest.raises(ValueError) as error:
            _run([_strategy("C > 0", score="C")], frame, {**options, "core": core})
        messages.append(str(error.value))
    assert messages[0] == messages[1]
    assert expected in messages[1], messages[1]


@pytest.mark.parametrize("value", [{}, False, 0])
def test_a_malformed_learn_value_is_the_same_value_error_on_both_cores(value):
    messages = []
    for core in ("python", "rust_only"):
        with pytest.raises(ValueError) as error:
            _run([_strategy("C > 0", score="C")], _panel(120).frame(), {"learn": value, "core": core})
        messages.append(str(error.value))
    assert messages[0] == messages[1]
    assert "Learn" in messages[0] or "learn" in messages[0]


def test_a_learn_named_like_a_provider_output_is_the_python_value_error_on_rust(monkeypatch):
    # Python finds the clash only once the forecasts exist; the Rust glue finds it before lowering, with no fit.
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run

    frame = _panel(120).frame()
    options = {**RT, "learn": [_learn(alias="quality_gate")],
               "feature_providers": ["tests.feature_provider_helpers:build_quality_provider"]}
    with pytest.raises(ValueError) as python:
        _run([_strategy("C > 0", score="C")], frame, {**options, "core": "python"})
    monkeypatch.setattr(fit_module, "walk_forward", lambda *a, **k: pytest.fail("fitted before the refusal"))
    with pytest.raises(ValueError) as rust:
        run([_strategy("C > 0", score="C")], frame, 100_000.0, options)
    assert not isinstance(rust.value, RustUnsupported)
    assert str(rust.value) == str(python.value)
    assert "Learn 'quality_gate' has the name of an input or computed column" in str(rust.value)
