"""A constant Data item read from a coarser clock: a symbol with few bars must not read past its column."""
import pandas as pd
import pytest

from photontest.rts_variants import run_script


@pytest.fixture
def script(tmp_path):
    hours = pd.date_range("2024-01-01", "2024-01-12 23:00", freq="h")
    rows = []
    # NEWUSDT has fewer bars than the grid has days: the Daily index of its last bars is past its own length
    for symbol, first in (("AAAUSDT", "2024-01-01"), ("LATEUSDT", "2024-01-05"), ("NEWUSDT", "2024-01-12 19:00")):
        for stamp in hours[hours >= first]:
            rows.append((stamp.strftime("%Y-%m-%d"), stamp.strftime("%H:%M"), symbol, 100., 100.5, 99.5, 100., 100000))
    pd.DataFrame(rows, columns="Date Time Symbol Open High Low Close Volume".split()).to_csv(
        tmp_path / "data.csv", index=False)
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
    flat_rate: 0.5

Strategy: Probe
    Side: Long
    QtyType: Shares
    Quantity: 1
    QtyRound: 0
    EntrySetup: BarNum = 60
    EntryTime: NextOpen
    Commission: If(IsExit, Sum(Extern(~Daily, flat_rate), BarsHeld), 0)
    ExitRule: BarsHeld >= 5
    ExitTime: NextOpen
""")
    return path


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_constant_daily_item_reads_on_a_late_listed_symbol(script, core):
    result = run_script(str(script), source_text=script.read_text(), engine_options={"core": core}).results
    trades = [trade for row in result if row.get("strategy_name") == "Probe" for trade in row["trades"]]
    assert sorted(trade["symbol"] for trade in trades) == ["AAAUSDT", "LATEUSDT"]
    assert all(trade["direct_costs"] == pytest.approx(0.5 * trade["bars_held"]) for trade in trades)
