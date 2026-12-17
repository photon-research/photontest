"""Two PhotonTest extensions RealTest lacks (owner request 2026-11-17, docs/PHOTONTEST_AND_REALTEST.md).

1. A book total one or more bars back: ``Combined(PositionSum(...))[k]`` reads the book (positions and resting orders)
   at the close of the bar ``k`` bars before the formula bar, never the current book. RealTest documents
   ``PositionSum(...)[offset]`` as having no meaningful result, so there is nothing to match.
2. The equity statistics (``S.DDPct`` and its family) on intraday bars: each closed bar is a period, so the drawdown is
   the marked-to-market equity's drop from its running peak at the last closed bar.

Python is the reference; the Rust core must equal it.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

BOOK = "Combined(PositionSum(Side * FillFraction))"


def _hourly(days=3, drop_at=None):
    dates = pd.date_range("2025-01-01", periods=24 * days, freq="h")
    close = np.full(len(dates), 100.0)
    if drop_at is not None:
        close[drop_at:] = 80.0  # AAA falls 20 % at bar ``drop_at`` and stays there
    frames = []
    for symbol in ("AAA", "BBB"):
        c = close if symbol == "AAA" else np.full(len(dates), 100.0)
        frames.append(pd.DataFrame({"O": c, "H": c, "L": c, "C": c, "V": 1000.0, "date": dates, "symbol": symbol}))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"
    frame.attrs["bar_label"] = "start"
    return frame


HOURLY = {"timeframe": "1h", "selector_mode": "realtest", "qty_round_step": 0, "liquidate_on_end": True,
          "bars_per_session": 24, "trading_days_per_year": 365}


def _strategies(skip):
    """Base buys AAA (30 % of equity) at bar 4's open; Probe buys BBB at the first open its SetupSkip allows."""
    base = AdvancedStrategy(name="Base", side="long", qty_type="percent", quantity=0.3, max_positions=1,
                            symbols=["AAA"], entry_setup="BarNum == 3", exit_rule="0")
    probe = AdvancedStrategy(name="Probe", side="long", qty_type="percent", quantity=0.1, max_positions=1,
                             symbols=["BBB"], entry_setup="BarNum >= 2", setup_skip=skip, exit_rule="0")
    return [base, probe]


def _entry_bar(result, name):
    rows = result if isinstance(result, list) else [result]
    trades = [t for r in rows if r.get("strategy_name") == name for t in r.get("trades") or []]
    return int(trades[0]["entry_date"]) if trades else None


def _python(strategies, frame):
    return run_backtest(strategies, frame, 100000.0, {**HOURLY, "core": "python"})


def _rust_equals(strategies, frame, reference):
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    result = run_backtest(strategies, frame, 100000.0, {**HOURLY, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()


def test_a_book_total_one_bar_back_reads_the_previous_close():
    """Base fills at bar 3's open, so the book at bar 3's close holds it. At formula bar F the book total reads the
    book at F's close and its value ``k`` bars back the book at the close of F - k: Probe (filled at F + 1) enters
    at bar 4 on the current book and ``k`` bars later on the book ``k`` bars back."""
    frame = _hourly()
    now = _python(_strategies(f"{BOOK} < 0.2"), frame)
    lagged = _python(_strategies(f"{BOOK}[1] < 0.2"), frame)
    twice = _python(_strategies(f"{BOOK}[2] < 0.2"), frame)
    assert _entry_bar(now, "Base") == _entry_bar(lagged, "Base") == _entry_bar(twice, "Base") == 3
    assert [_entry_bar(r, "Probe") for r in (now, lagged, twice)] == [4, 5, 6]
    _rust_equals(_strategies(f"{BOOK}[1] < 0.2"), frame, lagged)
    _rust_equals(_strategies(f"{BOOK}[2] < 0.2"), frame, twice)


@pytest.mark.parametrize("skip, message", [
    (f"({BOOK} + Equity)[1] < 0.2", "book totals"),  # a runtime value other than a book total
    (f"{BOOK}[BarNum] < 0.2", "whole number"),          # the count must be a fixed number
    (f"{BOOK}[61] < 0.2", "60"),                         # the book is kept for 60 bars
])
def test_a_book_offset_refuses_what_it_cannot_read_at_an_earlier_close(skip, message):
    with pytest.raises(ValueError, match=message):
        _python(_strategies(skip), _hourly())


def _rts(tmp_path, skip, core, *, compounded="", extra="", library=""):
    """An hourly RTS book: Hold buys AAA (30 % of equity) at bar 3; AAA falls 20 % at bar 20 (a 6 % account
    drawdown); Probe buys BBB from bar 30 unless ``skip`` holds."""
    from photontest.realtest_execution import run_rts
    dates = pd.date_range("2025-01-01", periods=72, freq="h")
    rows = []
    for k, t in enumerate(dates):
        for symbol in ("AAA", "BBB"):
            c = 80.0 if symbol == "AAA" and k >= 20 else 100.0
            rows.append((t.strftime("%m/%d/%Y"), t.strftime("%H:%M"), symbol, c, c, c, c, 1000))
    csv = tmp_path / "bars.csv"
    pd.DataFrame(rows, columns=["Date", "Time", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(
        csv, index=False)
    text = f"""Import:
    DataSource: CSV
    CSVFile: {csv}
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: Hourly
    BarTimes: Start
    ImportMode: Full
    SaveAs: dd.rtd

Settings:
    DataFile: dd.rtd
    BarSize: Hourly
    AccountSize: 100000
{library}
Strategy: Hold
    Side: Long
    EntrySetup: Symbol = $AAA and BarNum = 3
    ExitRule: False
    MaxPositions: 1
    QtyType: Percent
    Quantity: 30

Strategy: Probe
    Side: Long
    EntrySetup: Symbol = $BBB and BarNum >= 30
    SetupSkip: {skip}
    ExitRule: False
    MaxPositions: 1
    QtyType: Percent
    Quantity: 10
{compounded}{extra}"""
    script = tmp_path / "dd.rts"
    script.write_text(text)
    options = {"core": core, "bars_per_session": 24, "trading_days_per_year": 365}
    return run_rts(script, source_text=text, file_bindings={str(csv): str(csv)}, engine_options=options,
                   output_dir=str(tmp_path / f"out_{core}")).results


def _rts_equal(tmp_path, skip, **script):
    reference = _rts(tmp_path, skip, "python", **script)
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    result = _rts(tmp_path, skip, "rust", **script)
    port = result[-1]
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    return reference


@pytest.mark.parametrize("threshold, enters", [(0.05, False), (0.08, True)])
def test_an_hourly_drawdown_brake_reads_the_account_drawdown_at_the_last_closed_bar(tmp_path, threshold, enters):
    """S.DDPct is a fraction (0.06 = 6 % below the peak): a 5 % brake holds Probe back, an 8 % one does not."""
    result = _rts_equal(tmp_path, f"Combined(S.DDPct) > {threshold}")
    assert (_entry_bar(result, "Probe") is not None) == enters


@pytest.mark.parametrize("skip, enters", [
    ("Combined(S.DDPct) < 0.059 or Combined(S.DDPct) > 0.061", True),   # 6 % below the peak from bar 20's close
    ("Combined(S.DDBars) < 9", True),                                   # bars since the peak: 9 or more by bar 30
    ("Combined(S.DDBars) < 60", False),                                 # never 60 bars of drawdown before the end
    ("Combined(S.MaxDDPct) < 0.059", True),
])
def test_hourly_drawdown_statistics_follow_the_marked_equity(tmp_path, skip, enters):
    result = _rts_equal(tmp_path, skip)
    assert (_entry_bar(result, "Probe") is not None) == enters


def test_a_trackers_drawdown_statistics_equal_on_rust(tmp_path):
    """A tracker's own drawdown statistics take the tracker branch of the imported-compounding allocation rule
    (driver.py native path). Compounded: False sets an allocation basis, which the Rust core refuses on its own."""
    tracker = """
Strategy: Watch
    Side: Long
    Tracker: True
    EntrySetup: Symbol = $AAA and BarNum >= 2
    SetupSkip: S.DDPct > 0.5
    ExitRule: BarsHeld >= 30
    MaxPositions: 1
    QtyType: Percent
    Quantity: 50
"""
    result = _rts_equal(tmp_path, "Combined(S.DDPct) > 0.05", extra=tracker)
    assert _entry_bar(result, "Watch") is not None


def test_a_library_book_total_with_orders_one_bar_back_equals_on_rust(tmp_path):
    library = """
Library:
    BookNet: 100 * Combined(PositionSum(Side * FillFraction) + OrderSum(Side * FillFraction))
"""
    # Hold is in the book from bar 3's close; Probe may enter from bar 30 (formula bar 29). 29 bars back, the book
    # first holds Hold at formula bar 32.
    now = _rts_equal(tmp_path, "BookNet < 20", library=library)
    lagged = _rts_equal(tmp_path, "BookNet[29] < 20", library=library)
    assert _entry_bar(lagged, "Probe") == _entry_bar(now, "Probe") + 3


def test_a_book_offset_item_cannot_read_the_formula_bar():
    with pytest.raises(ValueError, match="neither"):
        _python(_strategies(f"Combined(PositionSum(FillFraction * (C > This(C))))[1] < 0.2"), _hourly())


@pytest.mark.parametrize("skip, bar", [
    ("Combined(S.DDBars) < 15", 35),      # the drawdown starts at bar 20's close: 15 bars at bar 34's close
    ("Combined(S.DDBars[1]) < 15", 35),   # [1] is the last completed bar, what the plain read already is
    ("Combined(S.DDBars[3]) < 15", 37),   # [k]: as of the close k bars before the trading bar
    ("Combined(S.DDPct[2]) > 0.05 or Combined(S.DDBars[2]) < 15", None),
])
def test_equity_statistics_read_periods_back_equal_on_rust(tmp_path, skip, bar):
    result = _rts_equal(tmp_path, skip)
    assert _entry_bar(result, "Probe") == bar
