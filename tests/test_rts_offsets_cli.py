"""``photontest -test`` on an RTS ``Offsets:`` set and ``--offset``; ``-check`` names the addition."""
from __future__ import annotations

import contextlib
import io
import json

import pandas as pd
import pytest

from tests.test_rts_offsets import HOURLY_SET, script, write


@pytest.fixture(autouse=True)
def _no_user_default_data(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))


def cli(*argv) -> tuple[int, str]:
    from photontest.cli import main

    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = main([str(item) for item in argv])
    return code, out.getvalue()


def test_cli_runs_the_set_and_writes_each_offset(tmp_path):
    path = write(tmp_path, script(offsets=HOURLY_SET))
    out = tmp_path / "results"
    code, text = cli("-test", path, "--core", "rust_only", "--output", out)
    assert code == 0, text
    assert "core: rust" in text
    summary = pd.read_csv(out / "summary.csv")
    assert summary["result"].tolist() == ["PORTFOLIO", "m50", "m20", "m00"]
    assert summary["role"].tolist() == ["book", "offset", "offset", "compare"]
    trades = pd.read_csv(out / "trades.csv")
    assert set(trades["offset"]) == {-50, -20}
    equity = pd.read_csv(out / "equity.csv")
    assert equity["equity"].iloc[0] == pytest.approx(100000.0)
    for name in ("m50", "m20", "m00"):
        folder = out / "offsets" / name
        for file in ("summary.csv", "trades.csv", "equity.csv"):
            assert (folder / file).is_file(), (name, file)
    # each child's own files: its own account
    m50 = pd.read_csv(out / "offsets" / "m50" / "equity.csv")
    assert m50["equity"].iloc[0] == pytest.approx(40000.0, rel=0.01)


def test_cli_offset_alone_and_json(tmp_path):
    path = write(tmp_path, script(offsets=HOURLY_SET))
    code, text = cli("-test", path, "--core", "rust_only", "--offset", "m20", "--json")
    assert code == 0, text
    payload = json.loads(text)
    assert payload["core_path"] == "rust" and "offset_set" not in payload
    code, text = cli("-test", path, "--core", "rust_only", "--json")
    payload = json.loads(text)
    assert code == 0 and payload["book"]["result"] == "PORTFOLIO"
    assert [row["offset"] for row in payload["offset_set"]["offsets"]] == [-50, -20]
    code, text = cli("-test", path, "--core", "rust_only", "--offset", "x20")
    assert code == 2 and "expected mNN" in text


def test_check_names_the_addition_and_realtest_refuses_it(tmp_path):
    path = write(tmp_path, script(offsets=HOURLY_SET))
    code, text = cli("-check", path)
    assert code == 0, text
    assert "PhotonTest additions (not RealTest): Offsets" in text
    code, text = cli("-check", path, "--realtest")
    assert code == 2 and "Offsets is a PhotonTest addition" in text
    bad = write(tmp_path, script(offsets="\nOffsets:\n    m20: Lenn = 3\n"), name="bad.rts")
    code, text = cli("-check", bad)
    assert code == 2 and "bad.rts:" in text and "not a Parameters name" in text


def test_zero_trade_book_json_is_strict_and_trades_keep_the_offset_header(tmp_path):
    path = write(tmp_path, script(offsets=HOURLY_SET).replace("EntrySetup: C > MA(C, Len)", "EntrySetup: 0"))
    code, text = cli("-test", path, "--core", "rust_only", "--json")
    assert code == 0, text
    payload = json.loads(text, parse_constant=lambda name: pytest.fail(f"non-strict JSON constant {name}"))
    assert payload["offset_set"]["correlation"]["matrix"] == [[None, None], [None, None]]
    out = tmp_path / "results"
    code, text = cli("-test", path, "--core", "rust_only", "--output", out)
    assert code == 0, text
    trades = pd.read_csv(out / "trades.csv")
    assert trades.empty and "offset" in trades.columns


def test_target_sleeve_trades_reach_the_combined_offset_report(tmp_path):
    # A target sleeve's closed positions are its trades in each child's files; the combined summary and trades.csv
    # list the same trades, each dated on its own child's clock.
    target = script(offsets=HOURLY_SET).replace(
        "    Side: Long\n    EntrySetup: C > MA(C, Len)\n    ExitRule: BarsHeld >= 3\n    Quantity: 40\n",
        "    DynamicSizing: True\n    Quantity: IF(C > MA(C, Len), 40, 0)\n").replace("    MaxPositions: 2\n", "")
    out = tmp_path / "results"
    code, text = cli("-test", write(tmp_path, target), "--core", "rust_only", "--output", out)
    assert code == 0, text
    summary = pd.read_csv(out / "summary.csv").set_index("result")
    trades = pd.read_csv(out / "trades.csv")
    for name, offset in (("m50", -50), ("m20", -20)):
        child = pd.read_csv(out / "offsets" / name / "trades.csv")
        assert len(child) > 3 and set(child["exit_reason"]) == {"target"}
        mine = trades[trades["offset"] == offset]
        assert mine[["symbol", "entry_time", "exit_time", "pnl"]].reset_index(drop=True).equals(
            child[["symbol", "entry_time", "exit_time", "pnl"]].reset_index(drop=True))
    assert summary.loc["PORTFOLIO", "trades"] == len(trades) == summary.loc["m50", "trades"] + summary.loc["m20", "trades"]
