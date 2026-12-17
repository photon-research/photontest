"""Native d_hold_*_calendar observations exercised through executable fields.

Native scripts report Days(EntryDate,BarDate) in ExitTradeValue, which Photon
does not execute. These tests transplant its observed values into ExitRule.
Entry/exit gates are supplied from the native rows. Daily scripts import a
literal-date form cleanly, then the test replaces the executable predicate
with normalized Days(EntryDate,BarDate). This leaves the existing Daily RTS
date-selection refusal intact; a separate test asserts that source gate.
Start-labelled CSV times are retained, so midnight tests exercise completion
labels rather than silently treating the input as End-labelled data.
These are transplant checks for active-position exits; the native output
column does not settle EntryDate in a before-entry or before-fill context.
"""

from dataclasses import replace
from pathlib import Path
import csv
import io

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.engine.run import run_backtest
from photontest.normalize import normalize_expression
from photontest.rts_import import import_rts


_DAILY_DATES = ["2024-08-26", "2024-08-27", "2024-08-28", "2024-08-29", "2024-08-30",
                "2024-09-03", "2024-09-04", "2024-09-05", "2024-09-06", "2024-09-09", "2024-09-10"]
_DAILY_CLOSE = [100, 101, 100, 100, 100, 120, 90, 100, 85, 110, 105]
# Retained native output columns from d_hold_daily_calendar_nextclose/test/trades.csv.
_NATIVE_DAILY_NEXTCLOSE = """DateIn,TimeIn,DateOut,TimeOut,ObsExitRead
9/3/24,close,9/3/24,close,0.000000000000
9/9/24,close,9/9/24,close,0.000000000000
"""
_HOURLY_END = ["2024-09-06 10:00", "2024-09-06 11:00", "2024-09-06 12:00", "2024-09-06 23:00",
               "2024-09-07 00:00", "2024-09-07 01:00", "2024-09-09 10:00", "2024-09-09 11:00",
               "2024-09-09 12:00", "2024-09-10 10:00", "2024-09-10 11:00"]
_HOURLY_START = ["2024-09-06 09:00", "2024-09-06 10:00", "2024-09-06 11:00", "2024-09-06 12:00",
                 "2024-09-06 22:00", "2024-09-06 23:00", "2024-09-07 00:00", "2024-09-07 01:00",
                 "2024-09-09 10:00", "2024-09-09 11:00", "2024-09-09 12:00", "2024-09-10 10:00",
                 "2024-09-10 11:00"]


def _native_frame(hourly=False, label="end"):
    dates = pd.DatetimeIndex((_HOURLY_START if label == "start" else _HOURLY_END) if hourly else _DAILY_DATES)
    close = np.array(([100 + 5 * (i % 4) for i in range(len(dates))] if hourly else _DAILY_CLOSE), dtype=float)
    frame = pd.DataFrame({"O": close - 1, "H": close + (2 if hourly else 5),
                          "L": close - (3 if hourly else 6), "C": close, "V": 1000.},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    if hourly:
        frame.attrs.update(timeframe="1h", bar_label=label)
    return frame


def _import(tmp_path: Path, *, entry_time="ThisClose", hourly=False, exit_qty="10", extra=""):
    path = tmp_path / "holding_calendar.rts"
    current_date = "BarDate" if hourly else "20240903"
    path.write_text(f"""
Settings:
    BarSize: {"Hourly" if hourly else "Daily"}
Data:
    EntryGate: External("EntryGate")
    ExitGate: External("ExitGate")
    ExpectedAge: External("ExpectedAge")
Strategy: Hold
    EntrySetup: EntryGate
    EntryTime: {entry_time}
    ExitRule: ExitGate and Days(EntryDate,{current_date}) = ExpectedAge
    ExitTime: ThisClose
    ExitQty: {exit_qty}
    Quantity: 10
    QtyType: Shares
    QtyRound: 0
    Commission: 0
    Slippage: 0
    {extra}
""", encoding="utf-8")
    raw, notes = import_rts(path)
    return PortfolioConfig.from_dict(raw), notes


def _run(config, frame, label="end", *, transplant_daily=False, core="off"):
    strategies = build_advanced_strategies_from_config(config)
    if transplant_daily:
        expression = normalize_expression("ExitGate and Days(EntryDate,BarDate)=ExpectedAge", source="realtest")
        strategies = [replace(strategy, exit_rule=expression) for strategy in strategies]
    return run_backtest(strategies, frame, 10000.,
                        {**config.engine_options, "bar_core": core, "bar_label": label,
                         "time_index_guard": "off", "liquidate_on_end": False})


def _trade_days(result, key):
    return [pd.Timestamp(result["bar_dates"][int(trade[key])]).strftime("%Y-%m-%d")
            for trade in result["trades"]]


def test_calendar_days_normalization_preserves_position_entry_date():
    expr = normalize_expression("Days(EntryDate,BarDate)", source="realtest")
    assert expr == "rt_days(EntryDate, RTBarDate)"


def test_daily_source_bardate_retains_existing_date_context_refusal(tmp_path):
    path = tmp_path / "daily_bardate.rts"
    path.write_text("Settings:\n    BarSize: Daily\nStrategy: Hold\n    EntrySetup: 1\n"
                    "    ExitRule: Days(EntryDate,BarDate)>1\n", encoding="utf-8")
    _, notes = import_rts(path)
    assert any(note.level == "error" and note.path == "_portfolio.date_context" for note in notes)


def test_native_daily_nextclose_same_bar_output_observation():
    # ExitTradeValue is evaluated for a completed native trade. This output
    # does not settle EntryDate in a same-bar, before-fill ExitRule predicate.
    rows = list(csv.DictReader(io.StringIO(_NATIVE_DAILY_NEXTCLOSE)))
    assert len(rows) == 2
    for row in rows:
        assert row["TimeIn"] == row["TimeOut"] == "close"
        elapsed_days = (pd.Timestamp(row["DateOut"]) - pd.Timestamp(row["DateIn"])).days
        assert elapsed_days == float(row["ObsExitRead"]) == 0


@pytest.mark.parametrize("entry_time, ages, entry_dates", [
    ("ThisClose", [4, 3], ["2024-08-30", "2024-09-06"]),
    ("NextOpen", [0, 0], ["2024-09-03", "2024-09-09"]),
])
def test_native_daily_holiday_and_weekend_calendar_age(tmp_path, entry_time, ages, entry_dates):
    # d_hold_daily_calendar_thisclose/nextopen: native ObsExitRead.
    frame = _native_frame()
    frame["EntryGate"] = [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    frame["ExitGate"] = [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0]
    frame["ExpectedAge"] = [0, 0, 0, 0, 0, ages[0], 0, 0, 0, ages[1], 0]
    config, notes = _import(tmp_path, entry_time=entry_time)
    assert not [note for note in notes if note.level == "error"]
    result = _run(config, frame, transplant_daily=True)
    trades = result["trades"]
    assert len(trades) == 2
    assert _trade_days(result, "entry_date") == entry_dates
    assert _trade_days(result, "exit_date") == ["2024-09-03", "2024-09-09"]


@pytest.mark.parametrize("label", ["start", "end"])
@pytest.mark.parametrize("core", ["off", "auto"])
@pytest.mark.parametrize("midnight", [False, True], ids=["sameday", "midnight"])
@pytest.mark.parametrize("entry_time", ["ThisClose", "NextOpen", "NextClose"])
def test_native_hourly_calendar_age_across_start_end_labels(tmp_path, label, core, midnight, entry_time):
    # d_hold_{sameday,midnight}_{start,end}_calendar_{thisclose,nextopen,nextclose}.
    frame = _native_frame(hourly=True, label=label)
    dates = frame.index.get_level_values("date")
    completion = dates + (pd.Timedelta(hours=1) if label == "start" else pd.Timedelta(0))
    signal = pd.Timestamp("2024-09-06 23:00" if midnight else "2024-09-06 10:00")
    exit_ = pd.Timestamp("2024-09-07 01:00" if midnight else "2024-09-06 12:00")
    frame["EntryGate"] = (completion == signal).astype(float)
    frame["ExitGate"] = (completion == exit_).astype(float)
    frame["ExpectedAge"] = float(midnight and entry_time == "ThisClose")
    config, notes = _import(tmp_path, entry_time=entry_time, hourly=True)
    assert not [note for note in notes if note.level == "error"]
    if core == 'auto':
        from photontest.engine.core.harness import run_parity
        def build():
            strategies = build_advanced_strategies_from_config(config)
            return strategies, frame, {**config.engine_options, 'bar_core': 'off',
                    'bar_label': label, 'time_index_guard': 'off', 'liquidate_on_end': False}, 10000.
        report = run_parity(build, rewind_splits=2)
        assert report.ok, report.mismatch
    trades = _run(config, frame, label, core=core)["trades"]
    assert len(trades) == 1
    assert trades[0]["shares"] == 10
    # Price identifies the native completion row, independently of result timestamp presentation.
    entry_row = int(np.flatnonzero(completion == signal)[0]) + int(entry_time != "ThisClose")
    assert trades[0]["entry_price"] == frame["O" if entry_time == "NextOpen" else "C"].iloc[entry_row]
    exit_row = int(np.flatnonzero(completion == exit_)[0])
    assert trades[0]["exit_price"] == frame["C"].iloc[exit_row]


def test_native_partial_exits_retain_original_calendar_entry_date(tmp_path):
    # d_hold_partial_calendar: ages 4,6,1 and quantities 3.3,6.7,10.
    frame = _native_frame()
    frame["EntryGate"] = [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
    frame["ExitGate"] = [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1]
    frame["ExpectedAge"] = [0, 0, 0, 0, 0, 4, 0, 6, 0, 0, 1]
    # Absolute 10 is clipped to the remaining 6.7 by the existing importer.
    config, notes = _import(tmp_path, exit_qty="IF(ExpectedAge=4,3.3,10)")
    assert not [note for note in notes if note.level == "error"]
    result = _run(config, frame, transplant_daily=True)
    trades = result["trades"]
    assert [t["shares"] for t in trades] == pytest.approx([3.3, 6.7, 10])
    assert _trade_days(result, "entry_date") == ["2024-08-30", "2024-08-30", "2024-09-09"]


def test_native_independent_pyramid_lots_remain_clearly_refused(tmp_path):
    # d_hold_pyramid_calendar has two lots whose ages at the same exit are 6 and 2.
    _, notes = _import(tmp_path, extra="MaxSameSym: 2")
    assert any(note.level == "error" and "independent positions" in note.message for note in notes)


def test_dynamic_lot_entry_date_remains_clearly_refused(tmp_path):
    # d_hold_dynamic_calendar reports individual lot ages 1,2,6,1,1. A blended
    # target position cannot reproduce those identities through a single date.
    path = tmp_path / "dynamic_lot_dates.rts"
    path.write_text("Strategy: Hold\n    DynamicSizing: True\n    EntryTime: ThisClose\n"
                    "    ExitTime: ThisClose\n    QtyType: Shares\n"
                    "    Quantity: IF(Days(EntryDate,20240905)>0,10,0)\n", encoding="utf-8")
    raw, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    with pytest.raises(ValueError, match="target-position formulas.*EntryDate"):
        _run(PortfolioConfig.from_dict(raw), _native_frame())


@pytest.mark.parametrize("seed", range(4))
def test_calendar_corpus_loop_core_per_bar_parity(seed):
    from photontest.engine.core.harness import run_parity
    from tests.engine_corpus import _calendar_holding_dates

    def build():
        strategies, frame, options = _calendar_holding_dates()
        scale = np.random.default_rng([704, seed]).uniform(0.8, 1.2)
        frame.loc[:, ["O", "H", "L", "C"]] *= scale
        return strategies, frame, options, 10000.

    report = run_parity(build, rewind_splits=2 if seed == 0 else 0)
    assert report.ok, report.mismatch
