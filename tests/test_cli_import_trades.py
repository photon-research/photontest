"""`photontest import-trades` must preserve what the retired `/import` page did.

The former NiceGUI page loaded a trade list *and persisted it* (`import_store.save`), so
later analysis could read it back. The first version of this command only loaded and printed,
which would have quietly dropped half the capability it exists to preserve â€” and it shipped
with no test at all, so nothing said so.
"""
from __future__ import annotations

import json

import pytest

from photontest.cli import main


def _write_realtest_csv(path, *, all_winning: bool = False) -> None:
    """A minimal RealTest-format trade list.

    `all_winning` exists to force an infinite profit factor, which is how the JSON output
    used to emit a bare `Infinity` token that is not valid JSON.
    """
    rows = [
        "Strategy,Symbol,Side,DateIn,DateOut,Profit",
        "S1,AAA,Long,2021-01-04,2021-01-08,150.5",
        "S1,BBB,Long,2021-01-05,2021-01-11,90.25",
    ]
    if not all_winning:
        rows.append("S1,CCC,Long,2021-01-06,2021-01-12,-40.75")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture()
def isolated_store(tmp_path, monkeypatch):
    """Redirect the import store so tests never touch the real ~/.photontest_gui."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    data_dir = tmp_path / "gui-data"
    monkeypatch.setenv("PHOTONTEST_GUI_DATA_DIR", str(data_dir))
    return data_dir


def test_import_persists_by_default(tmp_path, isolated_store, capsys) -> None:
    """The capability the CLI replaces was load AND save, not load alone."""
    csv_path = tmp_path / "trades.csv"
    _write_realtest_csv(csv_path)

    assert main(["import-trades", str(csv_path)]) == 0

    out = capsys.readouterr().out
    assert "trades      : 3" in out
    assert "saved as    :" in out, "import was not persisted"

    saved = list((isolated_store / "imports").glob("*"))
    assert saved, "nothing was written to the import store"


def test_no_save_opts_out(tmp_path, isolated_store, capsys) -> None:
    csv_path = tmp_path / "trades.csv"
    _write_realtest_csv(csv_path)

    assert main(["import-trades", str(csv_path), "--no-save"]) == 0

    out = capsys.readouterr().out
    assert "saved as" not in out
    store_dir = isolated_store / "imports"
    assert not store_dir.exists() or not list(store_dir.glob("*.json"))


def test_json_output_is_valid_json_even_when_all_trades_win(
    tmp_path, isolated_store, capsys
) -> None:
    """An all-winning list gives an infinite profit factor.

    `json.dumps` renders that as a bare `Infinity`, which `json.loads` in another language â€”
    or any strict parser â€” rejects. Piping the output was the whole point of `--json`.
    """
    csv_path = tmp_path / "winners.csv"
    _write_realtest_csv(csv_path, all_winning=True)

    assert main(["import-trades", str(csv_path), "--json"]) == 0

    raw = capsys.readouterr().out
    assert "Infinity" not in raw, "emitted a bare Infinity token; that is not valid JSON"
    parsed = json.loads(raw)  # would raise on the old output
    assert parsed["trade_count"] == 2
    assert parsed["format_detected"] == "realtest"


def test_missing_file_reports_cleanly_without_a_traceback(tmp_path, capsys) -> None:
    rc = main(["import-trades", str(tmp_path / "nope.csv")])

    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_unrecognised_format_reports_cleanly(tmp_path, capsys) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("alpha,beta\n1,2\n", encoding="utf-8")

    rc = main(["import-trades", str(bad)])

    assert rc == 2
    assert "error:" in capsys.readouterr().err

