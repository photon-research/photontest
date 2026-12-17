"""Rust core column lengths across clocks: a value shared by every clock (a number or a string literal) takes the length
of the clock that reads it, so a symbol that lists late never reads past a column. A Rust panic is a refusal with
the reason, never a crash of the process."""
import warnings

import pandas as pd
import pytest

from photontest.engine.rust.dispatch import CoreFallbackWarning, RustFallbackRefused
from photontest.rts_variants import run_script

# NEWUSDT has fewer hourly bars (5) than the grid has days (12): a Daily index of its last bars is past its base length
_LISTINGS = (("AAAUSDT", "2024-01-01"), ("LATEUSDT", "2024-01-05"), ("NEWUSDT", "2024-01-12 19:00"))


def _script(tmp_path, data_lines, commission, *, listings=_LISTINGS, extra=""):
    hours = pd.date_range("2024-01-01", "2024-01-12 23:00", freq="h")
    rows = []
    for symbol, first in listings:
        for i, stamp in enumerate(hours[hours >= first]):
            price = 100. + i % 7
            rows.append((stamp.strftime("%Y-%m-%d"), stamp.strftime("%H:%M"), symbol, price, price + .5, price - .5,
                         price, 100000))
    pd.DataFrame(rows, columns="Date Time Symbol Open High Low Close Volume".split()).to_csv(
        tmp_path / "data.csv", index=False)
    data = "".join(f"    {line}\n" for line in data_lines)
    path = tmp_path / "script.rts"
    path.write_text(f"""Import:
    DataSource: CSV
    CSVFile: {tmp_path / 'data.csv'}
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: Hourly
    BarTimes: Start
    ImportMode: Full

Settings:
    BarSize: Hourly
    AccountSize: 1000000

Data:
    BarSize: Daily
{data}
Library:
    funding: Sum(-Side * Shares * C * Extern(~Daily, k) * 3 / 24, BarsHeld)

Strategy: Probe
    Side: Long
    QtyType: Shares
    Quantity: 1
    QtyRound: 0
    EntrySetup: BarNum = 60
    EntryTime: NextOpen
    Commission: {commission}
    ExitRule: BarsHeld >= 5
    ExitTime: NextOpen
{extra}""")
    return path


def _trades(path, core):
    rows = run_script(str(path), source_text=path.read_text(), engine_options={"core": core}).results
    trades = [trade for row in rows if row.get("strategy_name") == "Probe" for trade in row["trades"]]
    return sorted((trade["symbol"], str(trade["entry_date"]), trade["bars_held"], round(trade["direct_costs"], 9))
                  for trade in trades)


CASES = {
    # The crypto book form: a constant Daily item read through Extern(~Daily, ...) inside a position Sum in a Library item
    "extern_daily_constant_item": (["k: 0"], "If(IsExit, funding, 0)"),
    "extern_daily_constant_item_nonzero": (["k: 0.001"], "If(IsExit, funding, 0)"),
    "extern_daily_literal": (["k: 0"], "If(IsExit, Sum(Extern(~Daily, 0.5), BarsHeld), 0)"),
    "plain_read_of_daily_constant": (["k: 0.5"], "If(IsExit, Sum(k, BarsHeld), 0)"),
    # a string literal on the Daily clock (it had the base clock's length: 5 rows read as 12 days). The text names no
    # symbol: for a symbol's name the cores still differ in value (Rust matches it, Python on the Daily clock does not)
    "daily_string_literal": (['k: If(Symbol = "NOSUCHSYMBOL", 0.5, 0.25)'],
                             "If(IsExit, Sum(Extern(~Daily, k), BarsHeld), 0)"),
    # a lagged recursive Daily item: its literals are read row by row on the Daily clock
    "daily_recursive_literal": (["k: If(BarNum <= 1, 0.5, k[1] + 0.25)"],
                                "If(IsExit, Sum(Extern(~Daily, k), BarsHeld), 0)"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_rust_equals_python_on_literals_read_across_clocks(tmp_path, name):
    data_lines, commission = CASES[name]
    path = _script(tmp_path, data_lines, commission)
    python = _trades(path, "python")
    assert python, "the probe trades"
    assert _trades(path, "rust_only") == python


def _panic_script(tmp_path):
    return _script(tmp_path, ["k: 0"], "0", listings=(("AAAUSDT", "2024-01-01"), ("PHOTON_RUST_TEST_PANIC", "2024-01-01")))


def test_a_rust_panic_is_an_error_with_the_reason_under_rust_only(tmp_path, monkeypatch):
    # with PHOTON_RUST_TEST_PANIC=1, engine.rs panics on this symbol name inside the parallel per-symbol stage
    monkeypatch.setenv("PHOTON_RUST_TEST_PANIC", "1")
    path = _panic_script(tmp_path)
    with pytest.raises(RustFallbackRefused, match=r"Rust core internal error \(a bug\): test panic in the per-symbol"):
        run_script(str(path), source_text=path.read_text(), engine_options={"core": "rust_only"})


def test_a_rust_panic_falls_back_to_python_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTON_RUST_TEST_PANIC", "1")
    path = _panic_script(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoreFallbackWarning)
        rows = run_script(str(path), source_text=path.read_text()).results
    reasons = {row["core_fallback"]["reason"] for row in rows if "core_fallback" in row}
    assert {row.get("core_path") for row in rows} == {"python"}
    assert any(reason.startswith("Rust core internal error (a bug): test panic") for reason in reasons)


def test_the_test_panic_symbol_is_an_ordinary_symbol_without_the_switch(tmp_path, monkeypatch):
    monkeypatch.delenv("PHOTON_RUST_TEST_PANIC", raising=False)
    path = _panic_script(tmp_path)
    rows = run_script(str(path), source_text=path.read_text(), engine_options={"core": "rust_only"}).results
    assert {row.get("core_path") for row in rows} == {"rust"}
