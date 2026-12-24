"""A file a script writes replaces only its like: yesterday's export, never anything else on the computer."""
from __future__ import annotations

import pytest

from photontest.cli import main
from photontest.realtest_execution import run_rts
from tests.test_optimize_output import RUST, _csv_bars, _script, bars  # noqa: F401  (bars is a fixture)

pytest.importorskip("photon_rust_core")
OWN = "[section]\nkey = my own words\n"
SCAN = "Scan:\n    Close: C\n    Rank: ROC(C, 5)\n    Filter: C > 0\n    Sort: Symbol\n"


def _case(tmp_path, setting, value, extra="", scan=False):
    path = _script(tmp_path, "Len: 5, 10\n    Level: 0.99", SCAN if scan else "")
    path.write_text(f"Settings:\n    {setting}: {value}\n{extra}" + path.read_text(encoding="utf-8"), encoding="utf-8")
    return path


@pytest.mark.parametrize("setting, mode, extra", [
    ("SaveTradesAs", "test", ""), ("SaveTradesAs", "test", "    SaveTradesType: Compact\n"), ("SaveStatsAs", "test", ""),
    ("SavePositionsAs", "test", "    EndOfTestExits: False\n"), ("SaveTestListAs", "test", ""), ("SaveTestListAs", "optimize", ""),
    ("SaveScanAs", "scan", ""), ("SaveScanAs", "scan", "    ScanNoHeader: True\n"),
    ("SaveScanAs", "scan", "    ScanNoHeader: True\n    ScanNoDefCols: True\n"),
    ("SaveStatsAs", "optimize", "    OptMultiSaveAs: True\n")])
def test_every_export_replaces_yesterdays_and_nothing_else(tmp_path, bars, setting, mode, extra):
    home = tmp_path / "home"
    home.mkdir()
    path = _case(tmp_path, setting, home / "daily.csv", extra, scan=mode == "scan")
    if setting == "SaveScanAs":  # sorted by a column that is not written needs the plain order
        path.write_text(path.read_text().replace("    Sort: Symbol\n", ""), encoding="utf-8")
    options = None if mode == "scan" else RUST
    written = run_rts(path, mode=mode, data=bars, engine_options=options).artifact_paths
    first = {file: file.read_bytes() for file in written.values()}
    assert first and all(first.values()) and {file.parent for file in first} == {home}
    assert run_rts(path, mode=mode, data=bars, engine_options=options).artifact_paths == written  # the next day, no question
    assert {file: file.read_bytes() for file in first} == first
    mine = max(first)
    for own in (OWN, "date,symbol,O,H,L,C,V\n2024-01-02,AAA,1,1,1,1,1\n", "Date,Symbol,Open,High\n1/2/24,AAA,1,2\n", "12\n", "\n"):
        mine.write_text(own, encoding="utf-8")
        with pytest.raises(ValueError, match=f"{mine.name}.*left alone") as refused:
            run_rts(path, mode=mode, data=bars, engine_options=options)
        assert "choose another name" in str(refused.value) and mine.read_text(encoding="utf-8") == own
    mine.write_text("", encoding="utf-8")  # what a full disk leaves behind: nothing is lost
    assert run_rts(path, mode=mode, data=bars, engine_options=options).artifact_paths == written


def test_an_export_that_changed_its_columns_is_still_the_same_export(tmp_path, bars):
    """Full and Compact trades, a report column more, and one list for -test and -optimize."""
    target = tmp_path / "daily.csv"
    for setting, runs in (("SaveTradesAs", [("test", ""), ("test", "    SaveTradesType: Compact\n"), ("test", "")]),
                          ("SaveStatsAs", [("test", ""), ("test", "Graphs:\n    Twice: S.Equity * 2\nSettings:\n")]),
                          ("SaveTestListAs", [("test", ""), ("optimize", ""), ("test", "")])):
        for mode, extra in runs:
            run_rts(_case(tmp_path, setting, target, extra), mode=mode, data=bars, engine_options=RUST)
        target.unlink()


def test_a_scan_is_still_the_same_scan_with_or_without_its_header(tmp_path, bars):
    """ScanNoHeader and ScanNoDefCols change how its file begins; RealTest's own scan.csv may stand there with a header."""
    target, seen = tmp_path / "scan.csv", set()
    path = _case(tmp_path, "SaveScanAs", target, "    ScanNoHeader: False\n    ScanNoDefCols: False\n", scan=True)
    plain = path.read_text(encoding="utf-8").replace("    Sort: Symbol\n", "")
    for header in ("False", "True", "False"):
        for columns in ("False", "True"):
            path.write_text(plain.replace("NoHeader: False", f"NoHeader: {header}").replace("NoDefCols: False", f"NoDefCols: {columns}"),
                            encoding="utf-8")
            run_rts(path, mode="scan", data=bars)
            seen.add(target.read_text(encoding="utf-8").splitlines()[0])
    assert len(seen) == 4


def test_the_command_line_and_the_check_say_it_before_anything_runs(tmp_path, bars, capsys):
    mine, out = tmp_path / "notes.txt", tmp_path / "out"
    mine.write_text(OWN, encoding="utf-8")
    path = _case(tmp_path, "SaveTradesAs", mine)
    for command in (["-test", str(path), "--data", bars, "--output", str(out)], ["-check", str(path), "--data", bars],
                    ["-test", str(path), "--data", bars, "--bind", f"{mine}={mine}"]):
        assert main(command) != 0
        said = capsys.readouterr()
        assert "notes.txt" in said.out + said.err and "left alone" in said.out + said.err
    assert mine.read_text(encoding="utf-8") == OWN and not out.exists()


def test_a_link_or_a_folder_under_the_name_is_left_alone_too(tmp_path, bars):
    mine = tmp_path / "notes.txt"
    mine.write_text(OWN, encoding="utf-8")
    (tmp_path / "daily.csv").symlink_to(mine)
    (tmp_path / "folder.csv").mkdir()
    for name in ("daily.csv", "folder.csv"):
        with pytest.raises(ValueError, match="left alone"):
            run_rts(_case(tmp_path, "SaveTradesAs", name), data=bars, engine_options=RUST)
    assert mine.read_text(encoding="utf-8") == OWN
