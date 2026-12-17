"""A strategy on the test bar size reads a script column when the Data section has a clock line.

A clock line (``BarSize: Daily`` or ``DataValueFile:`` in Data) makes every Data item a clocked definition, and the
strategy fields are prepared for those clocks before the columns are computed. A column read must stay a plain name
read after the columns run, on both cores. A strategy on its own clock that reads a column is refused by name.
Tests trust ``tests.columns_fixtures`` through ``PHOTONTEST_TRUSTED_COLUMN_MODULES``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV, Column
from photontest.realtest_execution import run_rts

FIXTURES = "tests.columns_fixtures"
TARGET = f"{FIXTURES}:rolling_mean"

HEAD = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SaveAs: bars.rtd

Settings:
    DataFile: bars.rtd
    StartDate: Earliest
    EndDate: Latest
"""

CLOCK_LINES = {
    "barsize": "    BarSize: Daily\n",
    "valuefile": "    DataValueFile: values.csv\n    Score: #DataValueFile #DVFFill\n",
}

STRATEGIES = """
Strategy: Trend
    Side: Long
    EntrySetup: {entry}
    ExitRule: C < MomZ
    Quantity: 10
    QtyType: Shares

Strategy: Dip
    Side: Long
    EntrySetup: C < MomZ * 0.97 and BarNum > 5
    ExitRule: BarsHeld >= 3
    Quantity: 5
    QtyType: Shares
"""

DATES = pd.bdate_range("2024-01-02", periods=160)
SYMBOLS = ("AAA", "BBB", "CCC")


@pytest.fixture(autouse=True)
def _environment(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)


def _files(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    frames = []
    for k, symbol in enumerate(SYMBOLS):
        close = 50.0 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(DATES))))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0.0, 0.002, len(DATES)))
        frames.append(pd.DataFrame({
            "Date": DATES.strftime("%Y-%m-%d"), "Symbol": symbol, "Open": open_.round(4),
            "High": (np.maximum(open_, close) * 1.005).round(4), "Low": (np.minimum(open_, close) * 0.995).round(4),
            "Close": close.round(4), "Volume": 10000}))
    pd.concat(frames).sort_values(["Date", "Symbol"]).to_csv(tmp_path / "bars.csv", index=False)
    pd.DataFrame([(day.strftime("%Y-%m-%d"), symbol, 1.0) for day in DATES for symbol in SYMBOLS],
                 columns=["Date", "Symbol", "Score"]).to_csv(tmp_path / "values.csv", index=False)


def _script(tmp_path: Path, clock: str, momz: str, entry: str, name: str) -> Path:
    if not (tmp_path / "bars.csv").exists():
        _files(tmp_path)
    data = "\nData:\n" + CLOCK_LINES[clock] + f"    MomZ: {momz}\n    IBS: (C - L) / (H - L)\n"
    path = tmp_path / name
    path.write_text(HEAD + data + STRATEGIES.format(entry=entry))
    return path


def _trades(result) -> pd.DataFrame:
    return pd.DataFrame(result.results[0]["trades"])


def _run(path: Path, core: str):
    result = run_rts(path, engine_options={"core": core})
    assert result.core_path == ("rust" if core == "rust_only" else "python"), result.core_fallback
    return result


@pytest.mark.parametrize("entry", ["C > MomZ and BarNum > 5", "IBS < 0.5 and C > MomZ and BarNum > 5"])
@pytest.mark.parametrize("clock", sorted(CLOCK_LINES))
def test_a_base_clock_strategy_reads_a_column_in_a_clocked_script(tmp_path, clock, entry):
    column = _script(tmp_path, clock, f'Column("{TARGET}", window = 3)', entry, "column.rts")
    python, rust = _run(column, "python"), _run(column, "rust_only")
    assert len(_trades(python)) > 20
    pd.testing.assert_frame_equal(_trades(python), _trades(rust))
    # The column reads the same values as the clocked formula it stands for.
    formula = _run(_script(tmp_path, clock, "MA(C, 3)", entry, "formula.rts"), "python")
    pd.testing.assert_frame_equal(_trades(python), _trades(formula))


def test_offsets_indicators_and_ranks_over_a_column_in_a_clocked_script(tmp_path):
    _files(tmp_path)
    items = "    Fast: MA(MomZ, 2)\n    RankLow: #Rank MomZ / C\n"
    reads = STRATEGIES.format(entry="C > MomZ and BarNum > 5").replace(
        "ExitRule: C < MomZ", "ExitRule: C < MomZ[1] or Fast < MomZ").replace(
        "MomZ * 0.97 and BarNum > 5", "MomZ * 0.97 and BarNum > 5 and RankLow <= 2")
    data = "\nData:\n" + CLOCK_LINES["barsize"] + "    IBS: (C - L) / (H - L)\n"
    column, formula = tmp_path / "column.rts", tmp_path / "formula.rts"
    column.write_text(HEAD + "\nLibrary:\n" + items + data + f'    MomZ: Column("{TARGET}", window = 3)\n' + reads)
    formula.write_text(HEAD + data + "    MomZ: MA(C, 3)\n" + items + reads)
    python = _trades(_run(column, "python"))
    assert len(python) > 20
    pd.testing.assert_frame_equal(python, _trades(_run(column, "rust_only")))
    pd.testing.assert_frame_equal(python, _trades(_run(formula, "python")))


# -- Python API -----------------------------------------------------------------------------------------------


def _frame() -> pd.DataFrame:
    rows = []
    for k, symbol in enumerate(SYMBOLS):
        close = 50.0 + 3 * np.sin(np.arange(60) * 0.3 * (k + 1)) + 0.1 * np.arange(60)
        rows.append(pd.DataFrame({"date": DATES[:60], "symbol": symbol, "open": close, "high": close + 1,
                                  "low": close - 1, "close": close, "volume": 1000.0}))
    return pd.concat(rows).set_index(["date", "symbol"]).sort_index()


def _strategy(name: str, entry: str, **clock) -> pt.AdvancedStrategy:
    return pt.AdvancedStrategy(name=name, side="long", entry_setup=entry, exit_rule="bars_held >= 2",
                               setup_score="C", qty_type="shares", quantity=1, max_positions=2, **clock)


def _api_run(strategies: list):
    from photontest.engine.run import run_backtest

    return run_backtest(strategies, _frame(), 100_000.0, {
        "allocator_mode": "realtest", "core": "python",
        "feature_providers": [Column(TARGET, alias="AvgC", causal_check="off", window=3)]})


def test_a_python_strategy_on_its_own_clock_reading_a_column_is_refused_by_name():
    with pytest.raises(ValueError) as error:
        _api_run([_strategy("Base", "C > 0"), _strategy("Weekly", "C > AvgC", bar_size="weekly")])
    message = str(error.value)
    assert "'Weekly'" in message and "'entry_setup'" in message and "'AvgC'" in message, message


def test_a_python_strategy_on_its_own_clock_without_a_column_read_still_runs():
    result = _api_run([_strategy("Base", "C > AvgC"), _strategy("Weekly", "C > MA(C, 3)", bar_size="weekly")])
    assert result


@pytest.mark.parametrize("fields", [
    {"entry_skip": "C < AvgC", "entry_skip_each_bar": True},       # runs on the test clock at every waiting bar
    {"exit_limit": "AvgC * 1.05", "exit_limit_time": "this_close"},  # a close-phase exit stays on the base path
])
def test_own_clock_fields_that_run_on_the_test_clock_may_read_a_column(fields):
    weekly = pt.AdvancedStrategy(name="Weekly", side="long", entry_setup="C > 0", exit_rule="bars_held >= 2",
                                 setup_score="C", qty_type="shares", quantity=1, max_positions=2,
                                 bar_size="weekly", **fields)
    assert _api_run([_strategy("Base", "C > 0"), weekly])
