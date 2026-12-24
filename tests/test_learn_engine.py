"""The Python engine's Learn step (photontest/learn/prepass.py, engine/run.py).

Features become synthetic Library items; the Learn step fits after Column outputs and the Library items the features
read, and before the items that read Learn. Its forecasts are columns: Library items and strategies read them like a
data column. Everything stops at the test end. Runs without Learn take none of this path. Tests trust
``tests.columns_fixtures`` through ``PHOTONTEST_TRUSTED_COLUMN_MODULES`` and use ``model = ridge`` (no LightGBM).
"""
from __future__ import annotations

import json
import sys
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
from photontest.shared_cache import SharedDataCache
from tests import learn_fixtures

RT = {"allocator_mode": "realtest", "core": "python"}
Z = "tests.columns_fixtures:cross_sectional_z"
IBS = "(C - L) / (H - L)"


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.columns_fixtures")


def _panel(days=300):
    return learn_fixtures.planted_edge(seed=3, days=days, symbols=8)


def _learn(features=("C / O - 1",), alias="Pred", **settings):
    return pt.Learn("FwdRet(5)", list(features), alias=alias, **{"model": "ridge", "retrain": 20, "window": 100,
                                                                   **settings})


def _strategy(entry="Pred > 0", exit_rule="bars_held >= 2", score="Pred", name="Q", **extra):
    return pt.AdvancedStrategy(name=name, side="long", entry_setup=entry, exit_rule=exit_rule, setup_score=score,
                               qty_type="percent", quantity=0.1, **{"max_positions": 4, **extra})


def _rows(result):
    return result if isinstance(result, list) else [result]


def _run(strategies, frame, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame, 100_000.0, {**RT, **options})


def _trades(result):
    return [(t["symbol"], t["entry_date"], t["exit_date"]) for row in _rows(result) for t in row["trades"]]


def _spy_forecasts(monkeypatch):
    """The forecasts each run_learn call returns, in call order."""
    seen: list[dict[str, np.ndarray]] = []
    original = prepass.run_learn

    def run_learn(*args, **kwargs):
        outputs, block, notes = original(*args, **kwargs)
        seen.append({alias: np.array(values) for alias, values in outputs.items()})
        return outputs, block, notes

    monkeypatch.setattr(prepass, "run_learn", run_learn)
    return seen


def _specs(options):
    from photontest.learn.spec import learn_specs

    return learn_specs(options)


def _with_column(frame, panel, name, values):
    """The frame plus (D, N) values as an ordinary data column."""
    stacked = pd.DataFrame(values, index=panel.dates, columns=panel.symbols).stack(future_stack=True)
    out = frame.copy()
    out[name] = stacked.reindex(frame.index).to_numpy()
    return out


# ---------------------------------------------------------------- the chain, read like a data column


def test_column_library_learn_and_formulas_over_it_match_a_data_column(monkeypatch):
    panel = _panel()
    frame = panel.frame()
    forecasts = _spy_forecasts(monkeypatch)
    resolved: list[dict[str, np.ndarray]] = []
    original = run_module.resolve_library

    def resolve_library(exprs, *args, **kwargs):
        out = original(exprs, *args, **kwargs)
        if "x" in exprs:
            resolved.append({key: np.array(out[key], dtype=np.float64) for key in ("x", "r", "m")})
        return out

    monkeypatch.setattr(run_module, "resolve_library", resolve_library)
    library = {"IBS": IBS, "x": "Pred * 2", "r": "#rank(Pred)", "m": "MA(Pred, 10)"}
    strategies = [_strategy("x > 0 and r <= 4", score="m")]
    columns = [pt.Column(Z, alias="MomZ")]
    # float64 caches, so the oracle's data column holds the forecasts exactly (a frame's columns become float32)
    learned = _run(strategies, SharedDataCache.from_df(frame, dtype="float64"),
                   {"feature_providers": columns, "library": library, "learn": [_learn(["IBS", "MomZ", "C / O - 1"])]})
    pred = forecasts[0]["Pred"]
    first = int(np.flatnonzero(np.isfinite(pred).any(axis=1))[0])
    assert first == 101 and np.isnan(pred[:first]).all()  # window 100: the first cutoff is row 100
    oracle = _run(strategies, SharedDataCache.from_df(_with_column(frame, panel, "Pred", pred), dtype="float64"),
                  {"feature_providers": columns, "library": library})
    assert len(resolved) == 2
    for key in ("x", "r", "m"):
        np.testing.assert_array_equal(resolved[0][key], resolved[1][key], err_msg=key)
    assert len(_trades(learned)) >= 10
    assert _trades(learned) == _trades(oracle)


def test_a_negative_forecast_triggers_the_exit_rule_on_the_next_bar(monkeypatch):
    panel = _panel(200)
    exit_row, j = 150, 2

    def walk_forward(features, labels, member, dates, settings, *, model, seed):
        pred = np.ones(labels.y.shape)
        pred[exit_row, j] = -0.01
        empty = np.full(labels.y.shape, np.nan)
        return {"pred": pred, "baseline_feature": empty, "baseline_ridge": None, "cutoffs": np.array([1]),
                "fit_of": np.zeros(len(dates), dtype=np.int64), "first_forecast_row": 0, "rows_per_fit": [1],
                "row_cap_applied": False}

    monkeypatch.setattr(fit_module, "walk_forward", walk_forward)
    strategy = _strategy("Pred > 0", exit_rule="Pred < 0", score="C", max_positions=8)
    result = _run([strategy], panel.frame(), {"learn": [_learn()]})
    # Every symbol enters on bar 1; only the one with a negative forecast closes, at the next bar.
    assert _trades(result) == [(panel.symbols[j], 1, exit_row + 1)]


# ---------------------------------------------------------------- the feature step


def test_the_learn_step_resolves_only_the_feature_closure(monkeypatch):
    calls: list[set[str]] = []
    original = run_module.resolve_library

    def resolve_library(exprs, *args, **kwargs):
        calls.append(set(exprs))
        return original(exprs, *args, **kwargs)

    monkeypatch.setattr(run_module, "resolve_library", resolve_library)
    library = {"IBS": IBS, "Range": "H - L", "Unused": "C * 3", "x": "Pred * 2"}
    _run([_strategy("x > 0 and Unused > 0")], _panel(160).frame(),
         {"library": library, "learn": [_learn(["IBS", "Range / C"])]})
    first, main = calls
    assert first == {"IBS", "Range", "__learn_feature__0_0", "__learn_feature__0_1"}
    assert main == {"IBS", "Range", "Unused", "x"}


def test_a_feature_that_reads_the_test_start_date_is_refused():
    # RTS lowers ?StartDate to __rts_startdate. Its value moves with the test window (NumBars counts back from the
    # data's end), so a feature may not read it, directly or through a Library item.
    with pytest.raises(ValueError, match=r"Learn 'Pred' feature 1 \(\(C / O - 1\) \* \(BarDate >= __rts_startdate\)\): "
                                         r"reads \?StartDate"):
        _run([_strategy()], _panel(160).frame(), {"learn": [_learn(["(C / O - 1) * (BarDate >= __rts_startdate)"])]})
    with pytest.raises(ValueError, match=r"feature 1 \(Since\) through 'Since': reads \?StartDate"):
        _run([_strategy()], _panel(160).frame(), {"learn": [_learn(["Since"])],
                                                  "library": {"Since": "BarDate >= __rts_startdate"}})


def test_feature_library_and_closure():
    specs = [_learn(["IBS", "a"]), _learn(["C"], alias="Two")]
    assert prepass.feature_library(specs) == {"__learn_feature__0_0": "IBS", "__learn_feature__0_1": "a",
                                              "__learn_feature__1_0": "C"}
    from photontest.expr_parser import parse_expression

    parsed = {key: parse_expression(text) for key, text in {
        "IBS": "(C - L) / Rng", "Rng": "H - L + Rng[1]", "a": "MA(b, 2)", "b": "C", "unread": "IBS",
        **prepass.feature_library(specs)}.items()}
    assert prepass.feature_closure(["__learn_feature__0_0", "__learn_feature__0_1"], parsed) == {
        "__learn_feature__0_0", "__learn_feature__0_1", "IBS", "Rng", "a", "b"}


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_learn_audit_checks_columns_before_reusing_features(core):
    from photontest.causal_check import CausalCheckError

    column = pt.Column("tests.columns_fixtures:peek_next_close", alias="Tomorrow")
    with pytest.raises(CausalCheckError, match="Tomorrow"):
        _run([_strategy()], _panel().frame(), {"core": core, "learn": [_learn(["Tomorrow"])],
                                              "learn_audit": {}, "feature_providers": [column]})


# ---------------------------------------------------------------- without Learn


def test_a_run_without_learn_takes_none_of_the_learn_path(monkeypatch):
    from photontest.engine.options import validate_photon_options

    def never(*args, **kwargs):
        raise AssertionError("Learn code ran in a run without Learn")

    monkeypatch.setattr(prepass, "check_run", never)
    monkeypatch.setattr(prepass, "run_learn", never)
    frame = _panel(120).frame()
    strategies = [_strategy("C > MA(C, 5)", score="C"), _strategy("C < MA(C, 5)", score="C", name="R")]
    plain = _run(strategies, frame, {"library": {"IBS": IBS}})
    empty = _run(strategies, frame, {"library": {"IBS": IBS}, "learn": []})
    assert all("learn" not in row for row in _rows(plain))
    assert not [d for row in _rows(plain) for d in row.get("build_warning_details") or ()
                if d["handler"].startswith("learn_")]
    assert _trades(plain) == _trades(empty) and _trades(plain)
    assert [row["equity_curve"] for row in _rows(plain)] == [row["equity_curve"] for row in _rows(empty)]
    assert "learn" not in validate_photon_options({"library": {"IBS": IBS}})


def test_the_options_accept_learn_and_its_export_path(tmp_path):
    from photontest.engine.options import validate_photon_options

    spec = _learn()
    out = validate_photon_options({"learn": [spec], "learn_export_path": str(tmp_path / "f.csv")})
    assert out["learn"] == [spec] and out["learn_export_path"] == str(tmp_path / "f.csv")


# ---------------------------------------------------------------- refusals, before any fit


def _refused(monkeypatch, options, *, frame=None, strategies=None):
    def no_fit(*args, **kwargs):
        raise AssertionError("fitted before the refusal")

    monkeypatch.setattr(fit_module, "walk_forward", no_fit)
    with pytest.raises(ValueError) as error:
        _run(strategies or [_strategy("C > 0", score="C")], _panel(120).frame() if frame is None else frame, options)
    return str(error.value)


@pytest.mark.parametrize("specs, library, expected", [
    ([_learn(), _learn(["Pred"], alias="Next")], {},
     "Learn 'Next' feature 1 (Pred): reads Learn 'Pred'"),
    ([_learn(), _learn(["x + 1"], alias="Next")], {"x": "Pred * 2"},
     "Learn 'Next' feature 1 (x + 1) through 'x': reads Learn 'Pred'"),
    ([_learn(["C / O - 1", "Pred[1]"])], {},
     "Learn 'Pred' feature 2 (Pred[1]): reads Learn 'Pred'"),
    ([_learn(["C / O - 1", "fut / 5"])], {"fut": "UntilTrue(C > O, 5)"},
     "Learn 'Pred' feature 2 (fut / 5) through 'fut': UntilTrue(...) looks at future bars"),
    ([_learn(["slow"])], {"slow": "MA(C, 5) + held", "held": "BarsHeld"},
     "Learn 'Pred' feature 1 (slow) through 'slow' -> 'held': 'barsheld' needs the run's positions"),
    ([_learn(["Symbol"])], {}, "Learn 'Pred' feature 1 (Symbol): 'symbol' needs the run's positions"),
    ([_learn(["Extern(@Q, C)"])], {}, "Learn 'Pred' feature 1 (Extern(@Q, C)): Extern(...) is not available"),
    ([_learn(["wk"])], {"wk": "Extern($S01, C) / C"}, "through 'wk': Extern(...) is not available"),
    ([_learn(["Weekly(C) / C"])], {}, "Learn 'Pred' feature 1 (Weekly(C) / C): Weekly(...) runs on another clock"),
    ([_learn(["#onepersym(C, BarNum > 150)"])], {},
     "Learn 'Pred' feature 1 (#onepersym(C, BarNum > 150)): #OnePerSym(...) copies a symbol's value to its earlier "
     "bars"),
    ([_learn(["C / late - 1"])], {"late": "#OnePerSym(C)"},
     "Learn 'Pred' feature 1 (C / late - 1) through 'late': #OnePerSym(...) copies"),
])
def test_features_that_cannot_be_read_are_refused_with_the_path(monkeypatch, specs, library, expected):
    message = _refused(monkeypatch, {"learn": specs, "library": library})
    assert expected in message, message


def test_a_name_taken_by_a_data_column_library_item_or_column_is_refused(monkeypatch):
    panel = _panel(120)
    frame = _with_column(panel.frame(), panel, "Pred", np.zeros(panel.C.shape))
    message = _refused(monkeypatch, {"learn": [_learn()]}, frame=frame)
    assert "Learn 'Pred' has the name of a data column 'Pred'" in message
    message = _refused(monkeypatch, {"learn": [_learn()], "library": {"pred": "C * 2"}})
    assert "Learn 'Pred' already names a Library or Data item" in message
    message = _refused(monkeypatch, {"learn": [_learn()], "feature_providers": [pt.Column(Z, alias="PRED")]})
    assert "Learn 'Pred' has the name of a script column 'PRED'" in message
    message = _refused(monkeypatch, {"learn": [{**_learn(), "alias": "MA20"}]})
    assert "Learn 'MA20' reads as an indicator shorthand" in message


def test_orders_mode_is_refused(monkeypatch):
    from photontest.engine.orders_mode import emit_next_bar_orders

    monkeypatch.setattr(fit_module, "walk_forward", lambda *a, **k: pytest.fail("fitted in Orders mode"))
    with pytest.raises(ValueError, match="Learn 'Pred' is not available in Orders mode"):
        emit_next_bar_orders([_strategy()], _panel(120).frame(), 100_000.0, {**RT, "learn": [_learn()]})


def test_daily_only_symbols_beside_intraday_data_are_refused(monkeypatch):
    index = pd.date_range("2025-11-03 14:30", periods=40, freq="30min", tz="UTC")
    close = 100 + np.arange(len(index)) * 0.01
    fine = pd.DataFrame({"O": close, "H": close + 0.2, "L": close - 0.2, "C": close, "V": 1000.0},
                        index=pd.MultiIndex.from_product([index, ["FINE"]], names=["date", "symbol"]))
    fine.attrs.update(timeframe="30m", bar_label="start")
    days = pd.DatetimeIndex(["2025-10-31", "2025-11-03", "2025-11-04"])
    daily = pd.DataFrame({"O": [50.0, 51, 52], "H": [51.0, 52, 53], "L": [49.0, 50, 51], "C": [50.5, 51.5, 52.5],
                          "V": 5e5}, index=pd.MultiIndex.from_product([days, ["COARSE"]], names=["date", "symbol"]))
    daily.attrs.update(timeframe="1d", bar_label="end")
    common = dict(side="long", decision_timeframe="1d", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                  qty_type="shares", quantity=10, max_positions=1)
    strategies = [pt.AdvancedStrategy(name="coarse", symbols=["COARSE"], **common),
                  pt.AdvancedStrategy(name="fine", symbols=["FINE"], **common)]
    options = {"timeframe": "30m", "bar_label": "start", "timezone": "America/New_York", "tf_data": {"1d": daily},
               "learn": [_learn()]}
    message = _refused(monkeypatch, options, frame=fine, strategies=strategies)
    assert "Learn 'Pred' cannot run beside Daily-only symbols" in message


def test_a_strategy_on_its_own_clock_reading_learn_is_refused_by_name(monkeypatch):
    strategies = [_strategy("Pred > 0"), _strategy("C > Pred", name="Weekly", bar_size="weekly")]
    message = _refused(monkeypatch, {"learn": [_learn()]}, strategies=strategies)
    assert ("strategy 'Weekly' field 'entry_setup' runs on its own clock and reads Learn 'Pred'; script columns and "
            "Learn forecasts run on the test bar size only") in message


def test_missing_lightgbm_is_a_run_error_with_the_fix(monkeypatch):
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    with pytest.raises(ValueError, match=r"Learn 'Pred': model = trees needs LightGBM: pip install "
                                         r"'photontest\[ml\]', or set model = ridge"):
        _run([_strategy()], _panel(120).frame(), {"learn": [_learn(model="trees")]})


# ---------------------------------------------------------------- the test end


@pytest.mark.parametrize("key", ["analysis_end", "end_date"])
def test_forecasts_stop_at_the_test_end_and_never_see_later_prices(monkeypatch, key):
    panel = _panel()
    end = 230
    options = {"learn": [_learn()], key: panel.dates[end].strftime("%Y-%m-%d")}
    forecasts = _spy_forecasts(monkeypatch)
    _run([_strategy()], panel.frame(), options)
    _run([_strategy()], learn_fixtures.future_changed(panel, end).frame(), options)
    before, after = forecasts[0]["Pred"], forecasts[1]["Pred"]
    assert np.isnan(before[end + 1:]).all()
    assert np.isfinite(before[end]).all() and np.isfinite(before[101:end + 1]).all()
    np.testing.assert_array_equal(before, after)


# ---------------------------------------------------------------- the test start


def _start_idx(monkeypatch):
    seen: list[int] = []
    original = run_module.compile_portfolio

    def compile_portfolio(strategies, mats, opts, *args, **kwargs):
        seen.append(int(opts["start_idx"]))
        return original(strategies, mats, opts, *args, **kwargs)

    monkeypatch.setattr(run_module, "compile_portfolio", compile_portfolio)
    return seen


def test_a_long_feature_lookback_never_moves_the_test_start(monkeypatch):
    seen = _start_idx(monkeypatch)
    strict = {"rt_use_available_bars": False, "library": {"IBS": IBS}}
    frame = _panel(260).frame()
    _run([_strategy("C > MA(C, 3)", score="C")], frame, strict)
    _run([_strategy("C > MA(C, 3)", score="C")], frame, {**strict, "learn": [_learn(["MA(C, 150) / C", "IBS"])]})
    _run([_strategy("C > MA(C, 150)", score="C")], frame, strict)  # control: the same lookback in the strategy
    assert seen[0] == seen[1] < 100 < seen[2]


# ---------------------------------------------------------------- timing, learn_only, the report


def test_the_timing_file_has_a_learn_phase(tmp_path):
    path = tmp_path / "timing.json"
    _run([_strategy()], _panel(160).frame(), {"learn": [_learn()], "phase_timing_path": str(path)})
    phases = [record["phase"] for record in json.loads(path.read_text())["records"]]
    assert phases.index("learn") < phases.index("resolve_library") < phases.index("compile_portfolio")


def test_learn_only_returns_the_forecasts_before_compiling(monkeypatch, tmp_path):
    frame = _panel(160).frame()
    options = {**RT, "learn": [_learn()]}
    forecasts = _spy_forecasts(monkeypatch)
    full = _run([_strategy()], frame, options)
    monkeypatch.setattr(run_module, "compile_portfolio", lambda *a, **k: pytest.fail("compiled in learn_only"))
    path = tmp_path / "timing.json"
    learned = run_module._run_backtest_scheduled([_strategy()], frame, 100_000.0,
                                                 {**options, "phase_timing_path": str(path)}, learn_only=True)
    assert set(learned) == {"outputs", "dates", "symbols", "report", "notes"}
    assert not path.exists()
    np.testing.assert_array_equal(learned["outputs"]["Pred"], forecasts[0]["Pred"])
    assert learned["report"] == full["learn"]
    assert learned["symbols"] == sorted(frame.index.get_level_values("symbol").unique())
    assert len(learned["dates"]) == learned["outputs"]["Pred"].shape[0] == 160
    assert learned["notes"] == [{key: value for key, value in detail.items() if value is not None}
                                for detail in full["build_warning_details"] if detail["handler"] == "learn_report"]


def test_every_row_carries_the_report_and_the_notes():
    strategies = [_strategy(), _strategy("Pred < 0", name="Short")]
    result = _run(strategies, _panel(200).frame(), {"learn": [_learn()]})
    rows = _rows(result)
    assert len(rows) == 3 and all(row["learn"] is rows[0]["learn"] for row in rows)
    block = json.loads(json.dumps(rows[0]["learn"], allow_nan=False))
    assert [item["name"] for item in block["items"]] == ["Pred"]
    assert block["items"][0]["pinned"].startswith("Learn(target = FwdRet(5), features = [C / O - 1], model = ridge")
    notes = [d["message"] for d in rows[0]["build_warning_details"] if d["handler"] == "learn_report"]
    assert notes and all(note.startswith("Learn 'Pred': ") for note in notes)
    assert any("complete after the test end" in note for note in notes)


def test_learn_notes_reach_the_rts_notes_filter():
    from photontest.realtest_execution import _causal_check_off_lines

    result = _run([_strategy()], _panel(160).frame(), {"learn": [_learn()]})
    lines = _causal_check_off_lines(_rows(result))
    assert lines and all(line.startswith("Learn 'Pred': ") for line in lines)

def test_the_export_writes_the_forecasts_as_a_value_file(monkeypatch, tmp_path):
    from photontest.data_value_files import read_data_value_file

    panel = _panel(160)
    forecasts = _spy_forecasts(monkeypatch)
    path = tmp_path / "out" / "forecasts.csv"
    _run([_strategy()], panel.frame(), {"learn": [_learn(), _learn(["IBS"], alias="Other")],
                                        "library": {"IBS": IBS}, "learn_export_path": str(path)})
    assert path.read_text().splitlines()[0] == "Date,Symbol,Pred,Other"
    table = read_data_value_file(path)
    rows = panel.dates.get_indexer(table["Date"])
    cols = [panel.symbols.index(symbol) for symbol in table["Symbol"]]
    pred, other = forecasts[0]["Pred"], forecasts[0]["Other"]
    assert len(table) == int((np.isfinite(pred) | np.isfinite(other)).sum()) > 0
    np.testing.assert_array_equal(table["Pred"].to_numpy(), pred[rows, cols])
    np.testing.assert_array_equal(table["Other"].to_numpy(), other[rows, cols])


# ---------------------------------------------------------------- a clocked script


HEAD = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    SaveAs: bars.rtd

Settings:
    DataFile: bars.rtd
    StartDate: Earliest
    EndDate: Latest

Data:
{clock}    IBS: (C - L) / (H - L)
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


def test_a_base_clock_strategy_reads_learn_in_a_clocked_script(tmp_path, monkeypatch):
    from photontest.realtest_execution import run_rts

    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    panel = _panel(260)
    rows, cols = np.nonzero(np.isfinite(panel.C))
    pd.DataFrame({"Date": panel.dates[rows].strftime("%Y-%m-%d"), "Symbol": np.asarray(panel.symbols)[cols],
                  **{name: np.round(getattr(panel, key)[rows, cols], 4) for name, key in
                     (("Open", "O"), ("High", "H"), ("Low", "L"), ("Close", "C"), ("Volume", "V"))}}
                 ).to_csv(tmp_path / "bars.csv", index=False)
    results = {}
    for clock in ("", "    BarSize: Daily\n"):
        path = tmp_path / f"script{len(clock)}.rts"
        path.write_text(HEAD.format(clock=clock))
        result = run_rts(path, engine_options={"core": "python"})
        results[clock] = pd.DataFrame(result.results[0]["trades"])
    plain, clocked = results.values()
    assert len(plain) > 20
    pd.testing.assert_frame_equal(plain, clocked)


def test_a_clocked_data_item_reading_learn_is_refused():
    options = {"learn": [_learn()], "library": {"x": "Pred * 2"},
               "data_definitions": {"Wk": {"expression": "x + 1", "bar_size": "1d"}}}
    with pytest.raises(ValueError, match="Data item 'Wk' reads Learn 'Pred', but this run's Data items run on clocks"):
        prepass.check_run(_specs(options), options)


def test_a_feature_reading_a_data_item_on_another_clock_is_refused():
    options = {"learn": [_learn(["IBS", "wk / C"])], "timeframe": "1d",
               "data_definitions": {"IBS": {"expression": IBS, "bar_size": "1d"},
                                    "Wk": {"expression": "MA(C, 2)", "bar_size": "1w"},
                                    "Vals": {"expression": "#DataValueFile #DVFFill", "bar_size": "1d"}}}
    with pytest.raises(ValueError, match=r"Learn 'Pred' feature 2 \(wk / C\) through 'Wk': Data item 'Wk' runs on "
                                         r"another clock"):
        prepass.check_run(_specs(options), options)
    options["learn"] = [_learn(["IBS", "Vals"])]
    prepass.check_run(_specs(options), options)  # base-clock Data items and value files are fine

