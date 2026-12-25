"""`photontest import-trades` must preserve what the retired `/import` page did.

The former NiceGUI page loaded a trade list *and persisted it* (`import_store.save`), so
later analysis could read it back. The first version of this command only loaded and printed,
which would have quietly dropped half the capability it exists to preserve â€” and it shipped
with no test at all, so nothing said so.
"""
from __future__ import annotations

import json

import pytest

from photontest.app_services.services.trade_import import load_trade_csv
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



def test_a_cell_that_is_no_number_is_left_out_and_counted_never_a_profit_of_zero(tmp_path, isolated_store, capsys) -> None:
    path = tmp_path / "trades.csv"
    path.write_text("Strategy,Symbol,Side,DateIn,DateOut,PriceIn,Profit\nS,AAA,Long,2021-01-04,2021-01-08,n/a,100\n"
                    "S,BBB,Long,2021-01-04,2021-01-08,10,1.2.3\nS,CCC,Long,2021-01-04,2021-01-08,10,\n")
    imported = load_trade_csv(str(path))
    assert [(trade["symbol"], trade["entry_price"], trade["shares"]) for trade in imported.trades] == [("AAA", None, None)]
    assert imported.unread == {"no profit": 2} and imported.metrics["Total Trades"] == 1
    assert main(["import-trades", str(path)]) == 0
    assert "left out    : 2 rows (no profit: 2)" in capsys.readouterr().out


def test_a_side_the_file_does_not_say_is_not_long(tmp_path, isolated_store, capsys) -> None:
    path = tmp_path / "trades.csv"
    path.write_text("Strategy,Symbol,Side,DateIn,DateOut,Profit\nS,AAA,,2021-01-04,2021-01-08,100\nS,BBB,short,2021-01-04,2021-01-08,5\n")
    assert [trade["side"] for trade in load_trade_csv(str(path)).trades] == ["", "short"]
    assert main(["import-trades", str(path)]) == 0
    assert "no side     : 1 trades" in capsys.readouterr().out


def test_one_column_of_days_is_read_one_way_and_a_symbol_named_na_stays(tmp_path) -> None:
    path = tmp_path / "trades.csv"
    path.write_text("Strategy,Symbol,Side,DateIn,DateOut,Profit\nS,NA,Long,5/1/24,13/1/24,100\nS,TRUE,Long,8/1/24,9/1/24,5\n")
    trades = load_trade_csv(str(path)).trades
    assert [(trade["symbol"], trade["entry_date"], trade["exit_date"]) for trade in trades] == [
        ("NA", "2024-01-05", "2024-01-13"), ("TRUE", "2024-01-08", "2024-01-09")]


def test_a_percentage_or_a_european_decimal_is_no_profit(tmp_path) -> None:
    path = tmp_path / "trades.csv"
    path.write_text("Strategy,Symbol,Side,DateIn,DateOut,Gain%\nS,AAA,Long,2021-01-04,2021-01-08,2\n")
    with pytest.raises(ValueError, match=r"No trade could be read \(no profit: 1\)"):
        load_trade_csv(str(path))
    path.write_text('Strategy,Symbol,Side,DateIn,DateOut,Profit\nS,AAA,Long,2021-01-04,2021-01-08,"1.234,56"\nS,BBB,Long,2021-01-04,2021-01-08,"$1,234.56"\n')
    imported = load_trade_csv(str(path))
    assert [trade["pnl"] for trade in imported.trades] == [1234.56] and imported.unread == {"no profit": 1}
