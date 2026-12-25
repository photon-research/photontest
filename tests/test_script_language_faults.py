"""Scripts that the check called fine and the run stopped, and one that stopped for a Benchmark beside it."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.config_schema import ConfigError
from photontest.loader import load
from photontest.realtest_execution import run_rts
from photontest.rt_audit import audit_rts_file
from photontest.rts_check import check_rts
from photontest.rts_import import import_rts

FIXTURES = Path(__file__).parent / "fixtures"
HEAD = "Import:\n    DataSource: CSV\n    CSVFile: prices.csv\nSettings:\n    BarSize: Daily\n"
TRACKER = "Benchmark: QQQ\n    Side: Long\n    EntrySetup: Symbol = $QQQ\n    ExitRule: 0\n    QtyType: Percent\n    Quantity: 100\n"


@pytest.fixture
def script(tmp_path):
    """``script(setup, data)``: (the check's errors, a function that runs it and gives its trades)."""
    days, frames = pd.bdate_range("2024-01-02", periods=160), []
    for seed, symbol in enumerate(("QQQ", "SPY")):
        random = np.random.default_rng(seed)
        close = 100 * np.exp(np.cumsum(random.normal(0.0005, 0.012, len(days))))
        opening = np.r_[100, close[:-1]]
        frames.append(pd.DataFrame({"Date": days, "Symbol": symbol, "Open": opening, "High": np.maximum(opening, close) * 1.003,
                                    "Low": np.minimum(opening, close) * 0.997, "Close": close, "Volume": 1e6}))
    pd.concat(frames).to_csv(tmp_path / "prices.csv", index=False)

    def make(setup, data="", extra="", exits="C > C[1]"):
        path = tmp_path / "s.rts"
        path.write_text(HEAD + (f"Data:\n    {data}\n" if data else "") + f"Strategy: S\n    Side: Long\n    EntrySetup: {setup}\n"
                        f"    ExitRule: {exits}\n    QtyType: Percent\n    Quantity: 30\n" + extra)
        errors = [item.message for item in check_rts(path) if item.severity == "error"]
        return errors, lambda: [(trade["symbol"], trade["entry_date"], trade["shares"]) for trade in run_rts(
            path, trial_log=False, engine_options={"core": "rust_only"}).results[0]["trades"]]

    return make


def test_a_benchmark_beside_an_item_that_counts_on_changes_no_trade(script):
    count = "UpRun: If(C > C[1], UpRun[1] + 1, 0)"
    _, alone = script("UpRun >= 3", count, exits="UpRun = 0")
    alone = alone()
    errors, run = script("UpRun >= 3", count, TRACKER, exits="UpRun = 0")
    assert errors == [] and run() == alone and len(alone) > 3


@pytest.mark.parametrize("band, setup", [("BBBot(20, 1.5)", "C < {}"), ("BBTop(20, 1.5)", "C > {}")])
def test_a_bollinger_band_is_the_same_in_data_and_in_a_rule(script, band, setup):
    _, rule = script(setup.format(band))
    errors, item = script(setup.format("Band"), f"Band: {band}")
    assert errors == [] and item() == rule() and len(rule()) > 3


@pytest.mark.parametrize("average", ["MA(C, 50)", "EMA(C, 50)"])
def test_the_check_says_that_an_average_needs_its_own_line_beside_a_self_reference(script, average):
    errors, run = script("On = 1", f"On: If(C > 1.01 * {average}, 1, If(C < 0.99 * {average}, 0, On[1]))")
    name = average.partition("(")[0]
    said = (f"On reads its own earlier value, so {name}(...) cannot stand in the same formula. Give {name}(...) its own line in Data and "
            "write that line's name in On")
    assert errors == [said]
    with pytest.raises(ValueError, match="its own line in Data"):
        run()
    errors, run = script("On = 1", f"Slow: {average}\n    On: If(C > 1.01 * Slow, 1, If(C < 0.99 * Slow, 0, On[1]))")
    assert errors == [] and run()


@pytest.mark.parametrize("word", ["Week", "Inf"])  # the Python engine runs these two
def test_the_check_passes_a_word_that_only_the_python_engine_has(script, word):
    assert script(f"C > 0 or {word} > 5")[0] == []


@pytest.mark.parametrize("word", ["SessionVWAP", "BarsSince_All(C, 5)", "Highest(20)", "WhenTrue(C > C[1], C)", "MACD(12, 26)", "Max(C, O, L)"])
def test_the_check_passes_a_word_that_runs_although_no_list_of_functions_has_it(script, word):
    errors, run = script(f"C > 0 or {word} > 5")
    assert errors == [] and run()


def test_the_import_judges_no_word_and_load_and_the_audit_do(tmp_path):
    path = tmp_path / "s.rts"
    path.write_text("Strategy: S\n    Side: Long\n    EntrySetup: Foo(C) > 0\n    ExitRule: 0\n    Quantity: 10\n")
    assert not [note for note in import_rts(path)[1] if note.level == "error"]
    with pytest.raises(ConfigError, match="Unknown function 'foo'"):
        load(path)
    assert any("Unknown function 'foo'" in finding.message for finding in audit_rts_file(path).findings)


def test_no_script_of_the_repository_is_refused_for_a_word_alone():
    """Each script here runs or stops for another reason too."""
    bars, word = str(FIXTURES / "rts_books" / "bars.csv"), (": Unknown variable", ": Unknown function")
    said = {path: [item.message for item in check_rts(path, data=bars) if item.severity == "error"] for path in sorted(FIXTURES.rglob("*.rts"))}
    assert [str(path) for path, errors in said.items() if errors and all(any(one in error for one in word) for error in errors)] == []


def test_an_import_log_is_left_out_with_a_note(tmp_path):
    """``LogFile`` names RealTest's own log of the import; the prices do not depend on it. It stopped the script."""
    lines = ["Date,Symbol,Open,High,Low,Close,Volume"]
    lines += [f"2024-01-{day:02d},AAA,{100 + day},{101 + day},{99 + day},{100 + day},1000" for day in range(2, 20)]
    (tmp_path / "bars.csv").write_text("\n".join(lines))
    head = "Import:\n    DataSource: CSV\n    CSVFile: bars.csv\n    CSVFields: Date, Symbol, Open, High, Low, Close, Volume\n"
    rest = "Strategy: Two\n    EntrySetup: C > O - 1\n    ExitRule: BarsHeld >= 2\n    QtyType: Shares\n    Quantity: 1\n"
    trades = []
    for log in ("", "    LogFile: import.log\n"):
        script = tmp_path / "s.rts"
        script.write_text(head + log + rest)
        assert not [note for note in check_rts(script) if note.severity != "info"]
        trades.append([len(row["trades"]) for row in run_rts(script, trial_log=False).results])
    assert trades[0] == trades[1] and trades[0][0] > 0
    assert any("PhotonTest writes no import log" in note.message for note in check_rts(script))
