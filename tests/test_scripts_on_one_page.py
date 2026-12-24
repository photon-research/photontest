"""docs/guides/SCRIPTS_ON_ONE_PAGE.md: its script runs, and so does every snippet, word, order and refusal in its tables."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest import data as data_module, run_rts
from photontest.rts_check import check_rts

PAGE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "SCRIPTS_ON_ONE_PAGE.md"
TEXT = PAGE.read_text(encoding="utf-8")
SCRIPT, CSV, PARAMETERS = re.findall(r"^```rts\n(.*?)^```", TEXT, re.M | re.S)
YAHOO = SCRIPT[:SCRIPT.index("\nSettings:")]
RULES = SCRIPT[SCRIPT.index("Settings:"):]
SETUP = re.search(r"EntrySetup: (.*)", RULES)[0]


def table(heading: str) -> list[list[str]]:
    rows = [line for line in TEXT.split(f"## {heading}\n")[1].split("\n## ")[0].splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split(" | ")] for row in rows[2:]]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Made-up prices for the page's three symbols, as Yahoo and as the CSV file. No network."""
    days = pd.bdate_range("2018-01-01", periods=700, name="date")
    frames = {}
    for seed, symbol in enumerate(["SPY", "QQQ", "IWM"]):
        rng = np.random.default_rng(seed)
        close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0008, 0.012, len(days)))), days)
        first = close.shift(1, fill_value=100.0) * np.exp(rng.normal(0, 0.004, len(days)))
        top, low = np.maximum(first, close) * 1.01, np.minimum(first, close) * 0.99
        frames[symbol] = pd.DataFrame({"O": first, "H": top, "L": low, "C": close, "V": rng.uniform(1e6, 2e6, len(days))}).round(2)
    monkeypatch.setattr(data_module, "_download_yahoo", lambda symbol: frames[symbol])
    monkeypatch.setattr(data_module, "yahoo_folder", lambda: tmp_path / "yahoo")
    pd.concat(frames, names=["Symbol"]).rename_axis(["Symbol", "Date"]).reset_index()[
        ["Date", "Symbol", *"OHLCV"]].to_csv(tmp_path / "prices.csv", index=False)
    return tmp_path


def run(folder: Path, text: str, **options):
    path = folder / "dip.rts"
    path.write_text(text, encoding="utf-8")
    assert not [row.message for row in check_rts(path, mode=options.get("mode", "test")) if row.severity == "error"]
    return run_rts(path, engine_options={"core": "rust_only"}, trial_log=folder / "log.jsonl", **options)


def test_the_page_is_one_page_and_its_script_runs_on_free_prices(folder):
    assert len(TEXT.splitlines()) <= 150
    result = run(folder, SCRIPT)
    dip = next(row for row in result.results if row["strategy_name"] == "Dip")
    assert len(dip["trades"]) > 20 and "SPY" in {row["strategy_name"] for row in result.results}
    assert min(min(row["equity_curve"]) for row in result.results) > 0


def test_your_own_file_gives_the_same_trades_and_optimize_tries_each_value(folder):
    own = run(folder, CSV + "\n" + RULES)
    assert len(own.results[0]["trades"]) == len(run(folder, SCRIPT).results[0]["trades"])
    tried = run(folder, YAHOO + "\n" + PARAMETERS + "\n" + RULES.replace("BarsHeld >= 5", "BarsHeld >= HoldDays"), mode="optimize")
    assert len(tried.tables["trials"]) == 4


def test_the_twenty_words(folder):
    rows = table("The twenty words used most")
    words = [word for row in rows for word in re.findall(r"`([^`]+)`", row[0])]
    assert len(words) == 20
    for _, _, example in rows:
        formula = example.strip("`")
        item = "ExitRule" if re.search("BarsHeld|FillPrice", formula) else "EntrySetup"
        text = RULES.replace(re.search(rf"{item}: (.*)", RULES)[0], f"{item}: {formula}")
        assert run(folder, YAHOO + "\n" + text).results[0]["trades"], formula


def test_each_order_is_filled_where_the_table_says(folder):
    bars = {symbol: rows.reset_index() for symbol, rows in pd.read_csv(folder / "prices.csv").groupby("Symbol")}
    near = {"abs": 0.011}  # trades are kept in cents
    rows = table("When it buys and sells")
    names = ["EntrySetup", "EntryTime", "EntryLimit", "EntryStop", "ExitLimit", "ExitStop"]
    for (written, _, _), name in zip(rows, names, strict=True):
        assert f"`{name}" in written
        items = "".join(f"    {item}\n" for item in re.findall(r"`([^`]+: [^`]+)`", written))
        text = re.sub(r"    Slippage:.*\n", items, RULES).replace("C > MA(C, 5) or BarsHeld >= 5", "BarsHeld >= 9")
        trades = [t for t in run(folder, YAHOO + "\n" + text).results[0]["trades"] if t["exit_kind"] != "eod"]
        special = [t for t in trades if t["exit_kind"] == name[4:].lower()] if name.startswith("Exit") else trades
        assert len(special) > 3, name
        for t in special:
            b, bought, sold, paid, got = bars[t["symbol"]], t["entry_date"], t["exit_date"], t["entry_price"], t["exit_price"]
            if name == "EntryTime":
                assert (paid, got) == (pytest.approx(b.C[bought], **near), pytest.approx(b.C[sold], **near))
            elif name == "EntryLimit":
                assert paid == pytest.approx(min(b.O[bought], 0.98 * b.C[bought - 1]), **near)
            elif name == "EntryStop":
                assert paid == pytest.approx(max(b.O[bought], 1.02 * b.C[bought - 1]), **near)
            else:
                assert paid == pytest.approx(b.O[bought], **near)
                level = {"EntrySetup": got, "ExitLimit": 1.05 * paid, "ExitStop": 0.95 * paid}[name]
                opened = b.O[sold] if sold > bought else level
                expected = {"EntrySetup": opened, "ExitLimit": max(opened, level), "ExitStop": min(opened, level)}[name]
                assert got == pytest.approx(expected, abs=0.02), (name, t)


@pytest.mark.parametrize("quantity_type, quantity, dollars", [("Percent", 30, 30_000), ("Value", 5000, 5_000), ("Shares", 10, None)])
def test_position_sizes(folder, quantity_type, quantity, dollars):
    assert f"`QtyType: {quantity_type}`, `Quantity: {quantity}`" in TEXT
    first = run(folder, SCRIPT.replace("QtyType: Percent\n    Quantity: 30", f"QtyType: {quantity_type}\n    Quantity: {quantity}")
                ).results[0]["trades"][0]
    assert first["shares"] == 10 if dollars is None else abs(first["shares"] * first["entry_price"] / dollars - 1) < 0.05


def test_the_check_says_what_the_page_says(folder):
    wrong = [YAHOO.replace("IncludeList: SPY, QQQ, IWM", "CSVFile: nowhere.csv").replace("Yahoo", "CSV") + "\n" + RULES,
             YAHOO + "\n" + RULES[:RULES.index("Strategy:")],
             SCRIPT.replace("    AccountSize", "    QtyType: Percent\n    AccountSize"),
             SCRIPT.replace("BarsHeld >= 5", "BarsHedl >= 5"), SCRIPT.replace("Trend: MA", "Close: MA")]
    for (message, _, _), text in zip(table("Five mistakes the check finds"), wrong, strict=True):
        found = [row.message for row in check_rts(folder / "dip.rts", source_text=text) if row.severity == "error"]
        assert any(message.strip("`") in text for text in found), (message, found)
