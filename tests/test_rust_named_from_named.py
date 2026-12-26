"""A slower intraday Data block that reads a faster one, and back (``Extern(~Hourly, ...)`` in a 4-hour block of a
half-hour test): each period reads the other clock's last period completed by its own last bar."""
import numpy as np
import pandas as pd
import pytest

from photontest.rts_variants import run_script

pytest.importorskip("photon_rust_core")


def _script(tmp_path, *, bar="Hourly", session="", gaps=False, fast="Hourly", slow="4-Hour", bars=24 * 24):
    rng = np.random.default_rng(1224)
    step = {"Hourly": "1h", "30-Minute": "30min", "15-Minute": "15min"}[bar]
    rows = []
    for k, symbol in enumerate(("AAA", "BBB", "CCC")):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, bars)))
        for i, stamp in enumerate(pd.date_range("2024-01-01", periods=bars, freq=step)):
            # AAA has every bar, so the grid has too; BBB lists late, CCC is away for a while, both miss single bars
            if gaps and k and (rng.random() < 0.12 or (k == 1 and i < 37) or (k == 2 and 90 <= i < 131)):
                continue
            open_ = close[i - 1] if i else close[0]
            rows.append((stamp.strftime("%Y-%m-%d"), stamp.strftime("%H:%M"), symbol, open_,
                         max(open_, close[i]) * 1.002, min(open_, close[i]) * 0.998, close[i],
                         1000 + int(rng.integers(0, 500))))
    pd.DataFrame(rows, columns="Date Time Symbol Open High Low Close Volume".split()).to_csv(
        tmp_path / "data.csv", index=False)
    named = "Sessions:\n    utc: 0:00 - 24:00\n\n" if session else ""
    path = tmp_path / "script.rts"
    path.write_text(f"""{named}Import:
    DataSource: CSV
    CSVFile: {tmp_path / 'data.csv'}
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: {bar}
    BarTimes: Start
    ImportMode: Full

Settings:
    BarSize: {bar}
    AccountSize: 1000000
    UseAvailableBars: True

Data:
    BarSize: {fast}
    FastMove: C / C[1] - 1
    FastMean: MA(C, 5)

Data:
    BarSize: {slow}
    SeenMove: Extern(~{fast}, FastMove)
    SeenMean: Extern(~{fast}, FastMean)
    Setup: C > SeenMean and SeenMove > 0

Data:
    BarSize: {fast}
    Back: Extern(~{slow}, Setup)
    BackMean: Extern(~{slow}, SeenMean)

Strategy: Probe
    Side: Long
{'    Session: utc' + chr(10) + '    BarSize: ' + fast + chr(10) if session else ''}    QtyType: Shares
    Quantity: Round(NoNaN(Extern(~{fast}, BackMean), 1) * 100, 1)
    EntrySetup: Extern(~{fast}, Back)
    EntryTime: NextOpen
    ExitRule: BarsHeld >= 3
    ExitTime: NextOpen
""")
    return path


def _trades(path, core):
    result = run_script(str(path), source_text=path.read_text(), engine_options={"core": core})
    return sorted((t["symbol"], int(t["entry_date"]), int(t["exit_date"]), round(float(t["shares"]), 6))
                  for row in result.results if not row.get("is_tracker") for t in row["trades"])


@pytest.mark.parametrize("gaps", [False, True], ids=["full", "gaps"])
@pytest.mark.parametrize("bar, fast, slow, session", [
    ("30-Minute", "Hourly", "4-Hour", False), ("15-Minute", "30-Minute", "4-Hour", False),
    ("Hourly", "4-Hour", "8-Hour", False), ("Hourly", "Hourly", "4-Hour", True)])
def test_a_slower_named_clock_reads_a_faster_one_and_back(tmp_path, bar, fast, slow, session, gaps):
    path = _script(tmp_path, bar=bar, session=session, gaps=gaps, fast=fast, slow=slow)
    python = _trades(path, "python")
    assert len(python) > 10
    assert _trades(path, "rust_only") == python
