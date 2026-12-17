"""``photontest learn export SCRIPT --out FILE``: the dated forecasts of a script's Learn items as a value file.
Also ``photontest learn audit SCRIPT`` (the placebo and cut tests, ``tests/test_learn_audit.py``) and ``learn clean``.

The command runs the script as ``photontest -test`` does, so the test window, the test end and a sealed holdout are
the same, writes ``Date[,Time],Symbol,<one column per Learn>`` (the DataValueFile layout) and prints the core that
ran with any fallback reason, as ``-test`` does. Scripts use ``model = ridge``, so they run without LightGBM, and
the Python core (``--core python``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.cli import main
from photontest.data_value_files import read_data_value_file
from photontest.learn import store
from photontest.learn.report import learn_lines
from tests import learn_fixtures

SCRIPT = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    SaveAs: bars.rtd

Settings:
    DataFile: bars.rtd
    StartDate: Earliest
    EndDate: Latest

Data:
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
# The same script without its Learn item.
PLAIN = (SCRIPT.replace("    Pred: Learn(target = FwdRet(5), features = [IBS, C / O - 1], model = ridge, retrain = 20, "
                        "window = 100)\n", "")
         .replace("Pred > 0 and ", "").replace("Pred < 0 or ", "").replace("SetupScore: Pred", "SetupScore: IBS"))


@pytest.fixture(autouse=True)
def _environment(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))


def _script(tmp_path: Path, text: str = SCRIPT, days: int = 180) -> Path:
    panel = learn_fixtures.planted_edge(seed=3, days=days, symbols=6)
    rows, cols = np.nonzero(np.isfinite(panel.C))
    pd.DataFrame({"Date": panel.dates[rows].strftime("%Y-%m-%d"), "Symbol": np.asarray(panel.symbols)[cols],
                  **{name: np.round(getattr(panel, key)[rows, cols], 4) for name, key in
                     (("Open", "O"), ("High", "H"), ("Low", "L"), ("Close", "C"), ("Volume", "V"))}}
                 ).to_csv(tmp_path / "bars.csv", index=False)
    path = tmp_path / "case.rts"
    path.write_text(text)
    return path


def test_export_writes_a_value_file_and_prints_the_test_report(tmp_path, capsys):
    script, out = _script(tmp_path), tmp_path / "forecasts" / "pred.csv"
    assert main(["learn", "export", str(script), "--out", str(out), "--core", "python"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert out.read_text().splitlines()[0] == "Date,Symbol,Pred"
    table = read_data_value_file(out)
    assert len(table) > 0 and np.isfinite(table["Pred"]).all()
    assert printed[0] == f"wrote {out}: {len(table)} rows, {table['Symbol'].nunique()} symbols, Learn: Pred"
    assert printed[1] == "core: python"
    # The same run rules as -test: the report printed after the core line is the -test report.
    assert main(["-test", str(script), "--json", "--core", "python"]) == 0
    block = json.loads(capsys.readouterr().out)["learn"]
    assert printed[2:] == learn_lines(block)


def test_export_names_the_final_core_and_the_fallback_reason_as_test_does(tmp_path, capsys, monkeypatch):
    from photontest.engine.rust import dispatch

    monkeypatch.setattr(dispatch, "_refusal", lambda strategies, options: "a test refusal")
    script, out = _script(tmp_path), tmp_path / "pred.csv"
    assert main(["learn", "export", str(script), "--out", str(out), "--core", "rust"]) == 0
    assert capsys.readouterr().out.splitlines()[1] == "core: python (fallback: a test refusal)"
    assert main(["-test", str(script), "--core", "rust"]) == 0
    assert "core: python (fallback: a test refusal)" in capsys.readouterr().out.splitlines()


def test_export_keeps_a_sealed_holdout_out(tmp_path, capsys):
    script, out = _script(tmp_path), tmp_path / "pred.csv"
    assert main(["learn", "export", str(script), "--out", str(out), "--holdout-start", "2016-08-01",
                 "--core", "python"]) == 0
    capsys.readouterr()
    assert read_data_value_file(out)["Date"].max() < pd.Timestamp("2016-08-01")


def test_a_refused_script_returns_the_refusal_exit_code_and_writes_nothing(tmp_path, capsys):
    script, out = _script(tmp_path, SCRIPT.replace("C / O - 1]", "FwdRet(1)]")), tmp_path / "pred.csv"
    assert main(["learn", "export", str(script), "--out", str(out)]) == 2
    assert f"{script}:" in capsys.readouterr().err
    assert not out.exists()


def test_a_script_without_learn_is_an_error(tmp_path, capsys):
    assert "Learn" not in PLAIN
    out = tmp_path / "pred.csv"
    assert main(["learn", "export", str(_script(tmp_path, PLAIN)), "--out", str(out), "--core", "python"]) == 2
    assert "has no Learn item" in capsys.readouterr().err and not out.exists()


def test_out_must_be_a_csv_file(tmp_path, capsys):
    assert main(["learn", "export", "case.rts", "--out", str(tmp_path / "pred.parquet")]) == 2
    assert "--out must be a .csv file" in capsys.readouterr().err


def test_the_help_lists_learn(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "learn export SCRIPT --out FILE" in " ".join(capsys.readouterr().out.split())


# ---------------------------------------------------------------- learn audit and learn clean

# Refits every 5 bars, so each cut of the cut test falls within the 6-bar horizon after some refit.
AUDIT = SCRIPT.replace("retrain = 20", "retrain = 5")


def _peek_one_label_row(monkeypatch):
    """Fits train on the label of the row one past their cutoff (see tests/test_learn_audit.py)."""
    from dataclasses import replace

    import photontest.learn.fit as fit_module

    original = fit_module.walk_forward

    def peeking(features, labels, *args, **kwargs):
        y = np.asarray(labels.y, dtype=np.float64)
        ahead = np.full(y.shape, np.nan)
        step = int(labels.k) + 1
        ahead[:-step] = y[step:]
        return original(features, replace(labels, y=ahead), *args, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", peeking)


def test_audit_prints_each_item_and_passes(tmp_path, capsys):
    script = _script(tmp_path, AUDIT, days=800)
    assert main(["learn", "audit", str(script), "--core", "python"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[:3] == [f"audit of {script}: Learn: Pred", "core: python", "Learn Pred: audit"]
    assert out[3].startswith("  real skill: rank correlation ")
    assert out[4].startswith("  placebo (labels 252 bars later): rank correlation ")
    assert any(line.startswith("  cut test: PASS (history cut at ") for line in out)


def test_audit_exits_1_when_the_cut_test_fails(tmp_path, capsys, monkeypatch):
    _peek_one_label_row(monkeypatch)
    assert main(["learn", "audit", str(_script(tmp_path, AUDIT, days=800)), "--core", "python"]) == 1
    assert any(line.startswith("  cut test: FAIL") for line in capsys.readouterr().out.splitlines())


def test_audit_exits_1_when_the_cut_test_cannot_run(tmp_path, capsys):
    # Codex M1 fix check 4: too few bars for a forecast, so nothing is checked; the audit must not pass.
    assert main(["learn", "audit", str(_script(tmp_path, AUDIT, days=90)), "--core", "python"]) == 1
    assert any(line.startswith("  cut test: NOT RUN, so the audit fails: ")
               for line in capsys.readouterr().out.splitlines())


def test_audit_of_a_script_without_learn_is_an_error(tmp_path, capsys):
    assert main(["learn", "audit", str(_script(tmp_path, PLAIN)), "--core", "python"]) == 2
    assert "has no Learn item" in capsys.readouterr().err


def test_clean_deletes_the_store_and_prints_what_it_freed(tmp_path, capsys):
    assert main(["learn", "audit", str(_script(tmp_path, AUDIT, days=800)), "--core", "python"]) == 0
    capsys.readouterr()
    folder = store.store_dir()
    fits = list(folder.glob("*.json.gz"))
    size = sum(path.stat().st_size for path in fits)
    assert fits
    assert main(["learn", "clean"]) == 0
    assert capsys.readouterr().out.strip() == f"deleted {len(fits)} fits, {size / 1e6:.1f} MB freed, from {folder}"
    assert not list(folder.glob("*.json.gz"))


def test_clean_with_the_store_off(capsys, monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    assert main(["learn", "clean"]) == 0
    assert capsys.readouterr().out.strip() == ("the Learn fit store is off (PHOTONTEST_LEARN_STORE=off); "
                                               "nothing to delete")
