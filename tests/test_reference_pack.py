"""`photontest reference`: the shipped demo pack passes, and tampered packs, changed data and a missing Rust core
give the documented exit codes (1 differs, 2 could not run, 3 not comparable)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest import reference
from photontest.cli import main


HAS_RUST = importlib.util.find_spec("photon_rust_core") is not None
needs_rust = pytest.mark.skipif(not HAS_RUST, reason="needs the Rust core (photon_rust_core)")
PACK_DIR = reference.SHIPPED_PACK.parent


def _check(capsys, *args: str) -> tuple[int, dict]:
    code = main(["reference", "check", *args, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _copy_pack(tmp_path: Path) -> Path:
    target = tmp_path / "pack"
    shutil.copytree(PACK_DIR, target)
    return target / "demo.json"


def _cases(report: dict) -> dict:
    return {case["name"]: case for case in report["cases"]}


def test_shipped_pack_has_a_python_api_case_and_an_rts_case() -> None:
    pack = json.loads(reference.SHIPPED_PACK.read_text(encoding="utf-8"))
    assert pack["format"] == "photontest-reference/1"
    kinds = {case["kind"]: case for case in pack["cases"]}
    assert set(kinds) == {"builtin", "rts"}
    assert (PACK_DIR / kinds["rts"]["script"]).is_file()
    assert [case["name"] for case in pack["cases"] if case["kind"] == "builtin"] == [
        "python_api_daily", "target_events_daily", "weight_book_daily", "weight_book_risk_weekly",
        "weight_book_times", "weight_book_next_open", "target_futures_daily", "script_part_twin_daily",
        "script_part_blend_daily"]
    for case in pack["cases"]:
        assert case["options"]["core"] == "rust_only" and case["expected"]["core_path"] == ["rust"]
        # a target owner's fills are episodes, not trades: its case is pinned by its equity and metrics
        assert case["expected"]["trade_count"] > 0 or case["name"] in {
            "target_events_daily", "weight_book_daily", "weight_book_risk_weekly", "weight_book_times",
            "weight_book_next_open", "target_futures_daily", "script_part_twin_daily", "script_part_blend_daily"}


@needs_rust
def test_shipped_pack_passes_on_the_rust_core(capsys) -> None:
    code, report = _check(capsys)
    assert code == 0 and report["status"] == "pass", report
    for case in report["cases"]:
        assert case["status"] == "pass" and case["core_path"] == ["rust"]
        assert case["match_rate"] == 1.0


@needs_rust
def test_text_check_prints_pass_per_case(capsys) -> None:
    assert main(["reference", "check"]) == 0
    out = capsys.readouterr().out
    assert out.count("PASS ") == 10 and "reference: 10 PASS, 0 FAIL" in out


@needs_rust
def test_a_real_move_fails_and_names_what_moved(tmp_path, capsys) -> None:
    pack_path = _copy_pack(tmp_path)
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    rts = next(case for case in pack["cases"] if case["kind"] == "rts")
    del rts["expected"]["trades"][0]  # one trade the run makes is missing from the accepted result
    rts["expected"]["trade_count"] -= 1
    rts["expected"]["trades_sha256"] = reference._trades_sha256(rts["expected"]["trades"])
    pack_path.write_text(json.dumps(pack), encoding="utf-8")
    code, report = _check(capsys, str(pack_path))
    case = _cases(report)[rts["name"]]
    assert code == 1 and report["status"] == "fail" and case["status"] == "fail"
    assert "Book trade match" in {check["name"] for check in case["checks"] if check["failed"]}
    assert _cases(report)["python_api_daily"]["status"] == "pass"
    assert reference.main(["check", str(pack_path)]) == 1
    assert "Book trade match" in capsys.readouterr().out


@needs_rust
def test_float_noise_on_another_machine_passes(tmp_path, capsys) -> None:
    pack_path = _copy_pack(tmp_path)
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    for case in pack["cases"]:
        expected = case["expected"]
        for trade in expected["trades"]:
            trade[5:9] = [value * (1 + 1e-9) for value in trade[5:9]]
        expected["trades_sha256"] = reference._trades_sha256(expected["trades"])
        for metrics in expected["metrics"].values():
            for key, value in metrics.items():
                if key != "Trades" and value is not None:
                    metrics[key] = value * (1 + 1e-9)
    pack_path.write_text(json.dumps(pack), encoding="utf-8")
    code, report = _check(capsys, str(pack_path))
    assert code == 0 and report["status"] == "pass"


@needs_rust
def test_changed_data_is_not_comparable(tmp_path, capsys) -> None:
    pack_path = _copy_pack(tmp_path)
    bars = pack_path.parent / "demo_trend_bars.csv"
    bars.write_text(bars.read_text(encoding="utf-8").replace("50.03", "50.04", 1), encoding="utf-8")
    code, report = _check(capsys, str(pack_path))
    case = _cases(report)["demo_trend.rts"]
    assert code == 3 and report["status"] == "not_comparable"
    assert case["status"] == "not_comparable" and "not comparable" in case["message"]
    assert case["mismatched"][0]["source"] == "demo_trend_bars.csv"


def test_missing_rust_core_could_not_run(capsys, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "photon_rust_core", None)
    code, report = _check(capsys)
    assert code == 2 and report["status"] == "could_not_run"
    assert all(case["status"] == "could_not_run" for case in report["cases"])
    assert main(["reference", "check"]) == 2
    assert "Rust core" in capsys.readouterr().out


@needs_rust
def test_make_then_check_with_a_bound_data_file(tmp_path, capsys) -> None:
    script = tmp_path / "script" / "trend.rts"
    script.parent.mkdir()
    script.write_text((PACK_DIR / "demo_trend.rts").read_text(encoding="utf-8")
                      .replace("CSVFile: demo_trend_bars.csv", "CSVFile: team_bars.csv"), encoding="utf-8")
    owner_bars = tmp_path / "owner" / "bars.csv"
    owner_bars.parent.mkdir()
    shutil.copy(PACK_DIR / "demo_trend_bars.csv", owner_bars)
    pack_path = tmp_path / "packs" / "trend.json"
    assert main(["reference", "make", str(script), "--bind", f"team_bars.csv={owner_bars}",
                 "--out", str(pack_path), "--name", "trend"]) == 0
    capsys.readouterr()
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    assert [entry["source"] for entry in pack["cases"][0]["data"]] == ["team_bars.csv"]
    assert pack["cases"][0]["script"] == "../script/trend.rts"

    client_bars = tmp_path / "client" / "my_copy.csv"
    client_bars.parent.mkdir()
    client_bars.write_bytes(owner_bars.read_bytes().replace(b"\n", b"\r\n"))  # a Windows checkout of the same file
    code, report = _check(capsys, str(pack_path), "--bind", f"team_bars.csv={client_bars}")
    assert code == 0, report
    client_bars.write_text(owner_bars.read_text(encoding="utf-8")[:-40], encoding="utf-8")
    code, report = _check(capsys, str(pack_path), "--bind", f"team_bars.csv={client_bars}")
    assert code == 3


def test_text_hash_reads_crlf_as_lf(tmp_path) -> None:
    lf, crlf, binary = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.parquet"
    lf.write_bytes(b"x,y\n1,2\n")
    crlf.write_bytes(b"x,y\r\n1,2\r\n")
    binary.write_bytes(b"x,y\r\n1,2\r\n")
    assert reference.file_sha256(lf) == reference.file_sha256(crlf) != reference.file_sha256(binary)


@needs_rust
def test_side_files_the_script_names_are_hashed(tmp_path, capsys) -> None:
    """A DataValueFile beside the script (?scriptpath?\\...) is part of the reference: changing it is exit 3."""
    folder = tmp_path / "shared"
    (folder / "side").mkdir(parents=True)
    shutil.copy(PACK_DIR / "demo_trend_bars.csv", folder / "demo_trend_bars.csv")
    (folder / "side" / "score.csv").write_text(
        "Date,Symbol,score\n2023-01-02,AAA,1\n2023-01-02,BBB,1\n2023-01-02,CCC,-1\n", encoding="utf-8")
    script = folder / "trend.rts"
    script.write_text((PACK_DIR / "demo_trend.rts").read_text(encoding="utf-8")
                      .replace("Strategy: DemoTrend",
                               "Data:\n    DataValueFile: ?scriptpath?\\side\\score.csv\n"
                               "    score: #DataValueFile #DVFAlign #DVFFill\nStrategy: DemoTrend")
                      .replace("EntrySetup: C > MA(C, 10)", "EntrySetup: C > MA(C, 10) and score > 0"),
                      encoding="utf-8")
    pack_path = folder / "trend.reference.json"
    assert main(["reference", "make", str(script), "--out", str(pack_path)]) == 0
    capsys.readouterr()
    sources = [entry["source"] for entry in json.loads(pack_path.read_text(encoding="utf-8"))["cases"][0]["data"]]
    assert sorted(sources) == ["demo_trend_bars.csv", "side/score.csv"]
    code, report = _check(capsys, str(pack_path))
    assert code == 0, report
    (folder / "side" / "score.csv").write_text(
        "Date,Symbol,score\n2023-01-02,AAA,1\n2023-01-02,BBB,1\n2023-01-02,CCC,1\n", encoding="utf-8")
    code, report = _check(capsys, str(pack_path))
    assert code == 3 and report["cases"][0]["mismatched"][0]["source"] == "side/score.csv"


def _edit_pack(tmp_path: Path, edit) -> Path:
    pack_path = _copy_pack(tmp_path)
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    edit(pack)
    pack_path.write_text(json.dumps(pack), encoding="utf-8")
    return pack_path


def test_trades_that_contradict_their_digest_are_a_broken_pack(tmp_path, capsys) -> None:
    def edit(pack):
        pack["cases"][1]["expected"]["trades"][0][8] += 1.0  # the stored digest no longer matches

    code, report = _check(capsys, str(_edit_pack(tmp_path, edit)))
    assert code == 2 and report["cases"][1]["status"] == "could_not_run"
    assert report["cases"][1]["message"].startswith("broken pack:")


def test_a_pack_without_cases_could_not_run(tmp_path, capsys) -> None:
    code, report = _check(capsys, str(_edit_pack(tmp_path, lambda pack: pack.update(cases=[]))))
    assert code == 2 and report["message"] == "the pack has no cases"


@needs_rust
def test_exports_go_to_a_temporary_folder_and_are_not_hashed(tmp_path, capsys) -> None:
    folder = tmp_path / "shared"
    folder.mkdir()
    shutil.copy(PACK_DIR / "demo_trend_bars.csv", folder / "demo_trend_bars.csv")
    elsewhere = tmp_path / "elsewhere" / "stats.csv"
    (folder / "trades_out.csv").write_text("left alone\n", encoding="utf-8")  # exists, so it could look like input
    script = folder / "trend.rts"
    script.write_text((PACK_DIR / "demo_trend.rts").read_text(encoding="utf-8").replace(
        "    AccountSize: 100000",
        f"    AccountSize: 100000\n    SaveTradesAs: trades_out.csv\n    SaveStatsAs: {elsewhere}"), encoding="utf-8")
    pack_path = folder / "trend.reference.json"
    assert main(["reference", "make", str(script), "--out", str(pack_path)]) == 0
    capsys.readouterr()
    code, _ = _check(capsys, str(pack_path))
    assert code == 0
    sources = [entry["source"] for entry in json.loads(pack_path.read_text(encoding="utf-8"))["cases"][0]["data"]]
    assert sources == ["demo_trend_bars.csv"]
    assert (folder / "trades_out.csv").read_text(encoding="utf-8") == "left alone\n"
    assert not elsewhere.parent.exists()


@needs_rust
def test_files_named_by_an_included_script_are_listed_as_not_hashed(tmp_path, capsys) -> None:
    folder = tmp_path / "shared"
    (folder / "side").mkdir(parents=True)
    shutil.copy(PACK_DIR / "demo_trend_bars.csv", folder / "demo_trend_bars.csv")
    (folder / "side" / "score.csv").write_text("Date,Symbol,score\n2023-01-02,AAA,1\n", encoding="utf-8")
    (folder / "lib.rts").write_text("Data:\n    DataValueFile: side/score.csv\n"
                                    "    score: #DataValueFile #DVFAlign #DVFFill\n", encoding="utf-8")
    script = folder / "trend.rts"
    script.write_text((PACK_DIR / "demo_trend.rts").read_text(encoding="utf-8").replace(
        "Strategy: DemoTrend", "Include: lib.rts\nStrategy: DemoTrend"), encoding="utf-8")
    pack_path = folder / "trend.reference.json"
    assert main(["reference", "make", str(script), "--out", str(pack_path)]) == 0
    assert "not hashed: lib.rts (files it names)" in capsys.readouterr().out
    data = json.loads(pack_path.read_text(encoding="utf-8"))["cases"][0]["data"]
    assert {entry["source"]: entry["sha256"] is None for entry in data} == {
        "demo_trend_bars.csv": False, "lib.rts": False, "lib.rts (files it names)": True}
    assert main(["reference", "check", str(pack_path)]) == 0
    assert "not hashed: lib.rts (files it names)" in capsys.readouterr().out


def test_named_folders_are_found_and_exports_skipped(tmp_path) -> None:
    (tmp_path / "bars").mkdir()
    (tmp_path / "out.csv").write_text("x\n", encoding="utf-8")
    script = tmp_path / "s.rts"
    script.write_text("Import:\n    DataPath: ?scriptpath?\\bars\n    SaveTradesAs: out.csv\n", encoding="utf-8")
    assert reference.script_named_files(script) == [tmp_path / "bars"]


@needs_rust
def test_a_pack_that_differs_only_in_its_percentages_says_why(tmp_path, capsys) -> None:
    script, pack_path = tmp_path / "half.rts", tmp_path / "half.json"
    rows = [f"{day.date()},AAA,{p},{p + 1},{p - 1},{p},1000" for day, p in zip(
        pd.bdate_range("2020-01-01", periods=300), (100 + 10 * np.sin(np.arange(300) / 7)).round(2))]
    (tmp_path / "bars.csv").write_text("\n".join(["Date,Symbol,Open,High,Low,Close,Volume", *rows]))
    script.write_text("Settings:\n    DataFile: bars.csv\n    AccountSize: 100000\nStrategy: A\n    Side: Long\n    EntrySetup: C > MA(C, 5)\n"
                      "    ExitRule: C < MA(C, 5)\n    Quantity: 60\n    QtyType: Percent\n    Allocation: 50000\n")
    assert main(["reference", "make", str(script), "--out", str(pack_path)]) == 0
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    for row in pack["cases"][0]["expected"]["metrics"].values():  # as measured on the account
        row["ROR"], row["MaxDD"] = row["ROR"] / 2, row["MaxDD"] / 2
    pack_path.write_text(json.dumps(pack), encoding="utf-8")
    capsys.readouterr()
    assert main(["reference", "check", str(pack_path)]) == 1
    assert "The trades and the money are the same." in capsys.readouterr().out
    pack["cases"][0]["expected"]["metrics"] = {name: {**row, "final_equity": row["final_equity"] + 500}
                                               for name, row in pack["cases"][0]["expected"]["metrics"].items()}
    pack_path.write_text(json.dumps(pack), encoding="utf-8")
    assert main(["reference", "check", str(pack_path)]) == 1
    assert "are the same" not in capsys.readouterr().out
