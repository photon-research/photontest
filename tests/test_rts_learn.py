"""``Name: Learn(target = ..., features = [...])`` Data items in RTS scripts (phase 2a of the columns plan).

The importer turns each item into a spec in ``engine_options["learn"]`` (``photontest.learn.spec``); the engine's
Learn step fits. ``FwdRet`` and ``FwdVol`` are refused anywhere but a Learn target. ``-check``, ``expand`` and MCP
validation never fit and never import LightGBM. Scripts here use ``model = ridge`` unless a test is about the default,
so they check the same on an install without the ``ml`` extra.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.rts_check import RtsRefusal, check_rts
from photontest.rts_import import import_rts, parse_rts_file

HEAD = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SaveAs: bars.rtd

Settings:
    DataFile: bars.rtd
    StartDate: Earliest
    EndDate: Latest
"""

LEARN = "Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], model = ridge)"
PRED = f"\nData:\n    IBS: (C - L) / (H - L)\n    Pred: {LEARN}\n"

STRATEGY = """
Strategy: Trend
    Side: Long
    EntrySetup: Pred > 0 and C > MA(C, 20)
    ExitRule: Pred < 0
    Quantity: 10
    QtyType: Shares
"""
PLAIN = STRATEGY.replace("Pred > 0 and ", "").replace("Pred < 0", "BarsHeld >= 3")


@pytest.fixture(autouse=True)
def _environment(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))


def _bars(path: Path) -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=120)
    frames = []
    for k, symbol in enumerate(("AAA", "BBB", "CCC")):
        close = 40.0 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(dates))))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0.0, 0.002, len(dates)))
        frames.append(pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"), "Symbol": symbol, "Open": open_.round(4),
            "High": (np.maximum(open_, close) * 1.004).round(4), "Low": (np.minimum(open_, close) * 0.996).round(4),
            "Close": close.round(4), "Volume": 5000}))
    pd.concat(frames).sort_values(["Date", "Symbol"]).to_csv(path, index=False)


def write(tmp_path: Path, text: str, name: str = "case.rts") -> Path:
    if not (tmp_path / "bars.csv").exists():
        _bars(tmp_path / "bars.csv")
    path = tmp_path / name
    path.write_text(text)
    return path


def errors(notes) -> list[str]:
    return [f"{note.path}: {note.message}" for note in notes if note.level == "error"]


def imported(tmp_path: Path, text: str, **kwargs):
    return import_rts(write(tmp_path, text), read_bars=False, **kwargs)


def check_errors(path: Path, **kwargs):
    return [item for item in check_rts(path, **kwargs) if item.severity == "error"]


# -- import ---------------------------------------------------------------------------------------------------


def test_a_learn_item_becomes_one_spec_with_features_read_like_data_items(tmp_path):
    items = "    X: RSI(C, 2)\n    Y: ATR(14) / C\n"
    text = HEAD + PRED.replace("RSI(C, 2)]", "RSI(C, 2), ATR(14) / C]") + items + STRATEGY
    cfg, notes = imported(tmp_path, text)
    assert not errors(notes)
    library = cfg["library"]
    assert library["X"] != "RSI(C, 2)"  # the RTS stored-indicator form, which a feature must share
    assert cfg["engine_options"]["learn"] == [{
        "alias": "Pred", "target": "FwdRet(5)", "target_text": "FwdRet(5)",
        "features": ["IBS", library["X"], library["Y"]], "feature_texts": ["IBS", "RSI(C, 2)", "ATR(14) / C"],
        "model": "ridge", "retrain": None, "window": None, "pool": None, "seed": None}]
    assert "Pred" not in library and not cfg.get("data_definitions")
    assert parse_rts_file(tmp_path / "case.rts").learns == {"Pred": LEARN.replace("2)]", "2), ATR(14) / C]")}

    from photontest.learn.spec import learn_specs

    assert learn_specs(cfg["engine_options"]) == cfg["engine_options"]["learn"]


def test_a_script_without_learn_keeps_its_options(tmp_path):
    cfg, notes = imported(tmp_path, HEAD + "\nData:\n    IBS: (C - L) / (H - L)\n" + PLAIN)
    assert not errors(notes)
    assert "learn" not in cfg["engine_options"]
    assert parse_rts_file(tmp_path / "case.rts").learns == {}


def test_settings_and_parameters_resolve_per_override(tmp_path):
    learn = ("Learn(target = FwdRet(N), features = [IBS], model = ridge, retrain = Refit, window = 500, "
             "pool = symbol, seed = 2)")
    text = HEAD + "\nParameters:\n    N: from 3 to 5 step 1\n    Refit: 10\n" + PRED.replace(LEARN, learn) + STRATEGY
    cfg, notes = imported(tmp_path, text, mode="optimize", parameter_overrides={"N": 4})
    assert not errors(notes)
    (spec,) = cfg["engine_options"]["learn"]
    assert (spec["target"], spec["target_text"]) == ("FwdRet(4)", "FwdRet(N)")
    assert (spec["retrain"], spec["window"], spec["pool"], spec["seed"]) == (10, 500, "symbol", 2)


def test_a_feature_that_reads_the_test_start_date_is_refused_at_import(tmp_path):
    # ?StartDate is lowered at import, as it is for a Data item; the error shows the authored text. Its value moves
    # with the test window, so a Learn may not read it (a Data item such as Z still may).
    learn = "Learn(target = FwdRet(5), features = [IBS, Date >= ?StartDate], model = ridge)"
    cfg, notes = imported(tmp_path, HEAD + PRED.replace(LEARN, learn) + "    Z: Date >= ?StartDate\n" + STRATEGY)
    (error,) = errors(notes)
    assert "Learn 'Pred' feature 2 (Date >= ?StartDate): reads ?StartDate" in error, error
    assert "__rts_startdate" in cfg["library"]["Z"]


def test_a_feature_that_calls_a_library_function_imports(tmp_path):
    text = (HEAD + "\nLibrary:\n    Twice: Arg1 * 2\n"
            + PRED.replace(LEARN, LEARN.replace("[IBS,", "[Twice(C / O), IBS,")) + "    X: Twice(C / O)\n" + STRATEGY)
    cfg, notes = imported(tmp_path, text)
    assert not errors(notes)
    (spec,) = cfg["engine_options"]["learn"]
    assert spec["features"][0] == cfg["library"]["X"] and spec["feature_texts"][0] == "Twice(C / O)"
    assert not check_errors(tmp_path / "case.rts")


MULTI = """
Data:
    IBS: (C - L) / (H - L)
    Best: Learn(target =
        #PercentRank FwdRet(5),
        features = [IBS,
            DayOfWeek = 1],
        model = ridge)
"""


def test_a_multi_line_learn_with_percentrank_and_equality_imports(tmp_path):
    cfg, notes = imported(tmp_path, HEAD + MULTI + STRATEGY.replace("Pred > 0", "Best > 50").replace(
        "Pred < 0", "Best < 50"))
    assert not errors(notes)
    (spec,) = cfg["engine_options"]["learn"]
    assert (spec["alias"], spec["target"]) == ("Best", "#PercentRank FwdRet(5)")
    assert spec["features"] == ["IBS", "DayOfWeek == 1"] and spec["feature_texts"] == ["IBS", "DayOfWeek = 1"]
    assert not check_errors(tmp_path / "case.rts")


@pytest.mark.parametrize("change, token", [
    (("model = ridge)", "window = Missing, model = ridge)"), "Missing"),
    (("DayOfWeek = 1]", "DayOfWeek = Nope]"), "Nope"),
])
def test_a_learn_error_points_at_the_data_item_and_names_the_alias(tmp_path, change, token):
    path = write(tmp_path, HEAD + MULTI.replace(*change) + PLAIN)
    found = check_errors(path)
    assert len(found) == 1, found
    lines = path.read_text().splitlines()
    item_line = lines.index("    Best: Learn(target =") + 1
    # An unknown name in a feature points at its own continuation line.
    expected = item_line if token == "Missing" else lines.index("            DayOfWeek = Nope],") + 1
    assert (found[0].file, found[0].line) == (str(path), expected)
    assert "Best" in found[0].message and token.casefold() in found[0].message.casefold()


INCLUDE = """Namespace: inc
Parameters:
    window: 300
Data:
    Flag: C > O
    Pred: Learn(
        target = FwdRet(5),
        features = [Flag = 1, MA(C, 5) / C],
        window = window, model = ridge)
"""


def test_a_multi_line_learn_in_a_namespace_include(tmp_path):
    (tmp_path / "inc.rts").write_text(INCLUDE)
    path = write(tmp_path, HEAD + "\nInclude: inc.rts\n" + STRATEGY.replace("Pred", "inc.Pred"))
    cfg, notes = import_rts(path, read_bars=False)
    assert not errors(notes)
    (spec,) = cfg["engine_options"]["learn"]
    assert (spec["alias"], spec["window"]) == ("inc.Pred", 300)
    assert spec["features"][0] == "inc.Flag == 1"  # an equality keeps the include's qualified name
    assert not check_errors(path)

    (tmp_path / "inc.rts").write_text(INCLUDE.replace("window = window", "window = Nope"))
    found = check_errors(path)
    assert len(found) == 1, found
    assert (Path(found[0].file).name, found[0].line) == ("inc.rts", 6)
    assert "'inc.Pred'" in found[0].message and "Nope" in found[0].message


@pytest.mark.parametrize("name", ["Learn", "FwdRet", "FwdVol"])
def test_a_user_item_named_learn_fwdret_or_fwdvol_keeps_todays_behaviour(tmp_path, name):
    base = HEAD + "\nLibrary:\n    {name}: Arg1 * 2\n\nData:\n    X: {name}(C)\n" + PLAIN.replace(
        "C > MA(C, 20)", "C > X / 3")
    cfg, notes = imported(tmp_path, base.format(name=name))
    reference, reference_notes = imported(tmp_path, base.format(name="Twice"))
    assert errors(notes) == errors(reference_notes) == []
    assert parse_rts_file(tmp_path / "case.rts").learns == {}
    assert "learn" not in cfg["engine_options"]
    assert cfg["library"]["X"] == reference["library"]["X"]


def test_a_learn_target_in_a_script_with_its_own_fwdret_is_refused(tmp_path):
    _, notes = imported(tmp_path, HEAD + "\nLibrary:\n    FwdRet: Arg1 * 2\n" + PRED + STRATEGY)
    assert [e for e in errors(notes) if "'Pred'" in e and "defines its own FwdRet" in e], errors(notes)


# -- refusals -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, line", [
    (HEAD + "\nData:\n    X: FwdRet(5) > 0\n" + PLAIN, "    X: FwdRet(5) > 0"),
    (HEAD + "\nLibrary:\n    X: FwdVol(20) * 2\n" + PLAIN, "    X: FwdVol(20) * 2"),
    # A Parameters value is no formula: the Parameters reader refuses it as any bad value, with the Learn hint.
    (HEAD + "\nParameters:\n    N: FwdRet(5)\n" + PLAIN, None),
    (HEAD + "\nGraphs:\n    G: fwdret(5)\n" + PLAIN, "Graphs:"),
    (HEAD + PLAIN.replace("C > MA(C, 20)", "FwdRet(1) > 0"), "    EntrySetup: FwdRet(1) > 0"),
    (HEAD + "\nTemplate: T\n    ExitRule: FwdVol(5) > 1\n" + PLAIN, "    ExitRule: FwdVol(5) > 1"),
    (HEAD + PLAIN + "\nStatsGroup: G\n    Using: Trend\n    MaxPositions: IIF(FwdRet(5) > 0, 2, 3)\n",
     "    MaxPositions: IIF(FwdRet(5) > 0, 2, 3)"),
])
def test_a_forward_helper_anywhere_but_a_learn_target_is_refused(tmp_path, text, line):
    path = write(tmp_path, text)
    found = [item for item in check_errors(path) if "reads future bars" in item.message]
    assert found and "only as the target of a Learn(...) Data item" in found[0].message, check_errors(path)
    assert line is None or found[0].line == text.splitlines().index(line) + 1, found


def test_a_forward_helper_in_a_feature_is_refused(tmp_path):
    _, notes = imported(tmp_path, HEAD + PRED.replace("[IBS,", "[FwdRet(1),") + STRATEGY)
    assert [e for e in errors(notes) if "'Pred'" in e and "FwdRet" in e and "only as the target" in e], \
        errors(notes)


CALL = "Learn(target = FwdRet(5), features = [C])"


@pytest.mark.parametrize("section", [
    f"\nLibrary:\n    X: {CALL} > 0\n",
    f"\nData:\n    X: 2 * {CALL}\n",
    f"\nData:\n    X: {CALL} * 2\n",
    f"\nData:\n    X: Learn(target = FwdRet(5), features = [{CALL}])\n",
    f"\nGraphs:\n    G: {CALL}\n",
])
def test_learn_anywhere_but_a_whole_data_item_is_refused(tmp_path, section):
    _, notes = imported(tmp_path, HEAD + section + PLAIN)
    assert [e for e in errors(notes) if "whole Data item" in e], errors(notes)


def test_learn_in_a_strategy_item_is_refused(tmp_path):
    _, notes = imported(tmp_path, HEAD + PLAIN.replace("C > MA(C, 20)", f"{CALL} > 0"))
    assert [e for e in errors(notes) if e.startswith("Trend.") and "whole Data item" in e], errors(notes)


def test_a_clock_word_learn_name_is_refused_and_moves_nothing(tmp_path):
    text = HEAD + f"\nData:\n    IBS: (C - L) / (H - L)\n    DailyPred: {LEARN}\n    Y: C * 2\n" + PLAIN
    cfg, notes = imported(tmp_path, text)
    assert [e for e in errors(notes) if "Learn 'DailyPred'" in e and "runs on the test bar size only" in e], \
        errors(notes)
    assert "Y" in cfg["library"] and not cfg.get("data_definitions")


@pytest.mark.parametrize("scope", ["    BarSize: Weekly\n", "    Session: Day\n"])
def test_a_learn_on_another_clock_is_refused(tmp_path, scope):
    text = HEAD + "\nData:\n    IBS: (C - L) / (H - L)\n" + scope + f"    Pred: {LEARN}\n" + STRATEGY
    _, notes = imported(tmp_path, text)
    assert [e for e in errors(notes) if "Learn 'Pred'" in e and "runs on the test bar size only" in e], errors(notes)


def test_a_learn_above_a_barsize_line_is_fine(tmp_path):
    cfg, notes = imported(tmp_path, HEAD + PRED + "    BarSize: Weekly\n    W: C\n" + STRATEGY)
    assert not errors(notes)
    assert cfg["engine_options"]["learn"][0]["features"][0] == "IBS"


def test_a_feature_reading_a_data_item_on_another_clock_is_refused(tmp_path):
    text = HEAD + PRED.replace("[IBS,", "[W,") + "    BarSize: Weekly\n    W: C\n" + STRATEGY
    _, notes = imported(tmp_path, text)
    assert [e for e in errors(notes) if "'Pred'" in e and "'W'" in e and "another clock" in e], errors(notes)


@pytest.mark.parametrize("library, item", [
    ("", "    X: Pred * 2\n"),
    ("\nLibrary:\n    L: Pred + 1\n", "    X: L * 2\n"),
])
def test_a_clocked_data_item_reading_a_learn_is_refused(tmp_path, library, item):
    text = HEAD + library + "\nData:\n    BarSize: Daily\n" + PRED.split("Data:\n")[1] + item + STRATEGY
    _, notes = imported(tmp_path, text)
    found = [e for e in errors(notes) if e.startswith("_portfolio.data.X")]
    assert found and "Learn 'Pred'" in found[0] and "Learn forecasts" in found[0], errors(notes)
    assert not [e for e in errors(notes) if e.startswith("Trend")], errors(notes)


@pytest.mark.parametrize("entry", ["C > Pred", "C > MA(C, 5) and Calm"])
def test_a_strategy_on_another_clock_reading_a_learn_is_refused(tmp_path, entry):
    weekly = STRATEGY.replace("Strategy: Trend", "Strategy: Wk").replace(
        "Pred > 0 and C > MA(C, 20)", entry) + "    BarSize: Weekly\n"
    _, notes = imported(tmp_path, HEAD + PRED + "    Calm: Pred > 0\n" + weekly)
    found = [e for e in errors(notes) if e.startswith("Wk.")]
    assert found and "Learn 'Pred'" in found[0] and "Weekly" in found[0], errors(notes)
    assert "a strategy on the test bar size may read it" in found[0], found[0]


def test_scan_with_a_learn_is_refused(tmp_path):
    _, notes = imported(tmp_path, HEAD + PRED + "\nScan:\n    Filter: C > 0\n    P: Pred\n", mode="scan")
    assert [e for e in errors(notes) if "'Pred'" in e and "not available in -scan" in e], errors(notes)


def test_orders_with_a_learn_is_refused(tmp_path):
    path = write(tmp_path, HEAD + PRED + STRATEGY)
    found = check_errors(path, mode="orders")
    assert found and "'Pred'" in found[0].message and "-orders" in found[0].message, found
    from photontest.realtest_execution import run_rts

    with pytest.raises((RtsRefusal, ValueError), match="not available in -orders"):
        run_rts(path, mode="orders", output_dir=tmp_path / "out")


def test_an_offset_set_with_a_learn_is_refused(tmp_path):
    from photontest.realtest_execution import run_rts

    path = write(tmp_path, HEAD + PRED + STRATEGY + "\nOffsets:\n    m20: Weight = 1\n")
    with pytest.raises(RtsRefusal, match="Offset runs do not take Learn items yet: Learn 'Pred'"):
        run_rts(path)


def test_ensemble_inside_a_learn_is_refused(tmp_path):
    _, notes = imported(tmp_path, HEAD + PRED.replace("model = ridge", "model = ridge, window = Ensemble(300, 500)")
                        + STRATEGY)
    assert [e for e in errors(notes) if "'Pred'" in e and "Ensemble" in e], errors(notes)


def test_a_feature_reading_an_ensemble_axis_is_refused(tmp_path):
    text = (HEAD + "\nParameters:\n    Win: 3, 5\n" + PRED.replace("RSI(C, 2)", "MA(C, Win)")
            + STRATEGY.replace("MA(C, 20)", "MA(C, Win)") + "    Ensemble: Win\n")
    _, notes = imported(tmp_path, text)
    assert [e for e in errors(notes) if "'Pred'" in e and "Ensemble axis Win" in e], errors(notes)


def test_a_feature_reading_a_data_item_split_by_ensemble_is_refused(tmp_path):
    text = (HEAD + "\nParameters:\n    Win: 3, 5\n" + PRED.replace("RSI(C, 2)", "Pick") + "    Pick: MA(C, Win)\n"
            + STRATEGY.replace("MA(C, 20)", "Pick") + "    Ensemble: Win\n")
    _, notes = imported(tmp_path, text)
    assert [e for e in errors(notes) if "'Pred'" in e and "'Pick'" in e and "Ensemble splits" in e], errors(notes)


@pytest.mark.parametrize("data", [
    f"    Two: {LEARN.replace('[IBS,', '[Pred,')}\n",
    f"    Twice: Pred * 2\n    Two: {LEARN.replace('[IBS,', '[Twice,')}\n",
    "",
])
def test_a_learn_reading_a_learn_is_refused(tmp_path, data):
    text = HEAD + (PRED.replace("[IBS,", "[Pred[1],") if not data else PRED + data) + STRATEGY
    _, notes = imported(tmp_path, text)
    alias = "Two" if data else "Pred"
    assert [e for e in errors(notes) if f"Learn '{alias}' feature 1" in e and "reads Learn 'Pred'" in e], \
        errors(notes)


@pytest.mark.parametrize("other", [
    "\nLibrary:\n    Pred: C * 0\n",
    "\nParameters:\n    pred: 3\n",
])
def test_a_learn_name_reused_by_another_item_is_refused(tmp_path, other):
    _, notes = imported(tmp_path, HEAD + other + PRED + STRATEGY)
    assert [e for e in errors(notes) if "pred" in e.casefold()], errors(notes)


def test_a_reserved_learn_name_is_refused(tmp_path):
    _, notes = imported(tmp_path, HEAD + PRED.replace("Pred:", "SDPred:") + PLAIN)
    assert [e for e in errors(notes) if "Learn 'SDPred'" in e and "starts with 'sd'" in e], errors(notes)


@pytest.mark.parametrize("item, problem", [
    ("BarsHeld", "needs the run's positions or trades"),
    ("Extern($AAA, C)", "Extern(...) is not available in Learn features yet"),
    ("Daily(C)", "Daily(...) runs on another clock"),
])
def test_check_refuses_a_feature_the_run_refuses(tmp_path, item, problem):
    # -check runs the engine's own Learn check (learn.prepass.check_run) on the imported formulas.
    from photontest.cli import main

    text = (HEAD + f"\nData:\n    IBS: (C - L) / (H - L)\n    Z: {item}\n"
            "    Up: Learn(target = FwdRet(5) > 0, features = [IBS, Z], model = logistic)\n"
            + STRATEGY.replace("Pred", "Up"))
    path = write(tmp_path, text)
    (found,) = check_errors(path)
    assert found.line == text.splitlines().index("    Up: Learn(target = FwdRet(5) > 0, features = [IBS, Z], "
                                                 "model = logistic)") + 1
    assert "Learn 'Up' feature 2 (Z) through 'Z': " in found.message and problem in found.message, found
    assert main(["-check", str(path)]) != 0


def test_check_reports_a_learn_reading_a_learn_once(tmp_path):
    _, notes = imported(tmp_path, HEAD + PRED + f"    Two: {LEARN.replace('[IBS,', '[Pred,')}\n" + STRATEGY)
    assert errors(notes) == ["_portfolio.data.Two: Learn 'Two' feature 1 (Pred): reads Learn 'Pred'; a Learn may "
                             "not read a Learn (its own or another)"]


# -- check, expand and MCP never fit --------------------------------------------------------------------------


def _forbid_fits(monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("check, expand and MCP validation must never fit")

    for module, name in (("photontest.learn.prepass", "run_learn"), ("photontest.learn.fit", "walk_forward"),
                         ("photontest.learn.learners", "fit")):
        monkeypatch.setattr(f"{module}.{name}", refuse)


def test_check_expand_and_mcp_validation_never_fit(tmp_path, monkeypatch, capsys):
    from photontest.cli import main
    from photontest.rts_expand import expand_rts
    from photontest_mcp.script_tools import script_tool

    _forbid_fits(monkeypatch)
    had_lightgbm = "lightgbm" in sys.modules
    default = LEARN.replace(", model = ridge", "")  # the default model, trees, is only looked up, never imported
    path = write(tmp_path, HEAD + PRED.replace(LEARN, default) + STRATEGY)

    assert not check_errors(path)
    assert main(["-check", str(path)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    status = "check: ok. Prices and history are checked by the test." if importlib.util.find_spec("lightgbm") else "check: 0 errors, 1 warning"
    assert out[-2:] == ["PhotonTest additions (not RealTest): Learn()", status]
    expanded = expand_rts(path).splitlines()
    item = expanded.index(f"    Pred: {default}")
    assert expanded[item - 1] == "    // not RealTest: Learn() (PhotonTest engine feature)"
    assert script_tool("check_script", {"path": str(path)}, [tmp_path])["ok"] is True
    assert ("lightgbm" in sys.modules) is had_lightgbm


def test_expand_writes_a_multi_line_learn_on_one_line_that_imports_the_same(tmp_path):
    from photontest.rts_expand import expand_rts

    hold = "\nStrategy: Trend\n    Side: Long\n    Hold: While Best > 50\n    Quantity: 10\n    QtyType: Shares\n"
    path = write(tmp_path, HEAD + MULTI + hold)
    expanded = expand_rts(path)
    lines = expanded.splitlines()
    item = lines.index("    Best: Learn(target = #PercentRank FwdRet(5), features = [IBS, DayOfWeek = 1], "
                       "model = ridge)")
    assert lines[item - 1] == "    // not RealTest: Learn() (PhotonTest engine feature)"
    again = write(tmp_path, expanded, name="expanded.rts")
    (short, _), (long, _) = import_rts(path, read_bars=False), import_rts(again, read_bars=False)
    assert short["engine_options"]["learn"] == long["engine_options"]["learn"]
    assert short["strategies"] == long["strategies"]


@pytest.mark.parametrize("target, fix", [("FwdRet(5)", "model = ridge"), ("FwdRet(5) > 0", "model = logistic")])
def test_check_warns_when_the_default_model_has_no_lightgbm(tmp_path, monkeypatch, capsys, target, fix):
    from photontest.cli import main

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: None if name == "lightgbm"
                        else real(name, *args))
    path = write(tmp_path, HEAD + PRED.replace(LEARN, f"Learn(target = {target}, features = [IBS])") + STRATEGY)
    found = [item for item in check_rts(path) if item.severity == "warning"]
    assert len(found) == 1 and "photontest[ml]" in found[0].message and fix in found[0].message, found
    assert "'Pred'" in found[0].message
    assert main(["-check", str(path)]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "check: 0 errors, 1 warning"


@pytest.mark.parametrize("settings, warned", [
    ("target = FwdRet(10), retrain = 5", "completes 11 bars after its signal bar, more than the 5 bars"),
    ("target = FwdRet(25, Close)", "completes 25 bars after its signal bar, more than the 21 bars"),
    ("target = FwdRet(20)", None),
    ("target = FwdVol(30), retrain = Yearly", None),
])
def test_check_warns_when_the_horizon_is_longer_than_the_refit_gap(tmp_path, settings, warned):
    learn = f"Learn({settings}, features = [IBS], model = ridge)"
    found = [item.message for item in check_rts(write(tmp_path, HEAD + PRED.replace(LEARN, learn) + STRATEGY))
             if item.severity == "warning"]
    assert found == ([] if warned is None else [found[0]]) and (warned is None or warned in found[0]), found
    # The run report's wording: a fact, with no advice about a refit setting the script may never have chosen.
    assert warned is None or found[0].endswith(", so a refit has no complete label from the dates since the refit "
                                               "before it"), found


def test_check_plain_script_output_is_unchanged(tmp_path, capsys):
    from photontest.cli import main

    path = write(tmp_path, HEAD + "\nData:\n    IBS: (C - L) / (H - L)\n" + PLAIN)
    assert main(["-check", str(path)]) == 0
    assert capsys.readouterr().out == "check: ok. Prices and history are checked by the test.\n"


# -- run notes ------------------------------------------------------------------------------------------------


def test_learn_info_notes_reach_the_run_notes_once_like_the_causal_check_off_line():
    from photontest.realtest_execution import _causal_check_off_lines

    details = [{"stage": "info", "handler": "learn_row_cap", "message": "row cap"},
               {"stage": "info", "handler": "causal_check_off", "message": "checks off"},
               {"stage": "info", "handler": "clock_shadow", "message": "not a run note"},
               {"stage": "info", "handler": "learn_pending", "message": "pending labels"}]
    results = [{"build_warning_details": details}, {"build_warning_details": details[:1]}]
    assert _causal_check_off_lines(results) == ("row cap", "checks off", "pending labels")
    assert _causal_check_off_lines([{"build_warning_details": details[2:3]}]) == ()


def test_a_cut_weights_book_reaches_the_run_notes():
    from photontest.realtest_execution import _causal_check_off_lines

    results = [{"build_warning_details": [{"stage": "info", "handler": "weights_cut", "message": "cut to 100 %"}]}] * 2
    assert _causal_check_off_lines(results) == ("cut to 100 %",)
    assert _causal_check_off_lines(results, learn=False) == ()  # Optimize: the note would not name its candidate


def test_optimize_notes_say_learn_fits_again_for_every_candidate():
    from photontest.realtest_execution import _learn_optimize_lines

    assert _learn_optimize_lines({"engine_options": {}}) == ()
    (line,) = _learn_optimize_lines({"engine_options": {"learn": [{"alias": "Pred"}, {"alias": "Risk"}]}})
    assert line.startswith("Learn 'Pred', 'Risk' trains for every candidate")


def test_optimize_notes_keep_one_learn_line_not_each_candidates_report_notes(tmp_path):
    # Each window gives its own first-forecast date; those report notes name no candidate, so -optimize leaves them out.
    from photontest.realtest_execution import run_rts

    text = (HEAD + "\nParameters:\n    Win: from 40 to 60 step 20 {x}\n"
            + PRED.replace("model = ridge", "model = ridge, window = Win") + STRATEGY)
    notes = run_rts(write(tmp_path, text), mode="optimize").notes
    assert [line for line in notes if "Learn" in line] == [
        "Learn 'Pred' trains for every candidate and window; fits with the same training rows are reused from the fit store"], notes
    assert [line for line in run_rts(tmp_path / "case.rts").notes if line.startswith("Learn 'Pred': ")], \
        "a -test run keeps the report notes"
