"""Omitted UseAvailableBars means False (RealTest default) on every window path.

Pinned from the crypto book first-residual probe (2026-11-15, daily+1h native parity
first_residual_probe): native RealTest 2.0.99.30b with the setting omitted keeps a
daily Highest(H,50) unavailable at BarNum 29 (omitted test 72e628c7301b422d84abb500c2ee34b3),
exactly like explicit False. PhotonTest used to make base windows permissive when the
setting was omitted and produced 21 premature StopHighest50 trades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.engine.options import validate_photon_options
from photontest.realtest_execution import _engine_options, _run_photon
from photontest.rts_import import import_rts

RTS = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Time,Symbol,Open,High,Low,Close,Volume
    BarSize: Hourly
    BarTimes: Start
    SaveAs: probe.rtd
Settings:
    DataFile: probe.rtd
    BarSize: Hourly
    AccountSize: 100000
{setting}Strategy: Highest50
    BarSize: Daily
    Side: Long
    QtyType: Shares
    Quantity: 1
    QtyRound: 0
    PriceRound: 0
    EntrySetup: BarNum = 29 or BarNum = 50
    EntryTime: ThisClose
    ExitTime: ThisClose
    ExitRule: BarsHeld >= 1
    EntryTradeValue: {value}

Strategy: StopHighest50
    BarSize: Daily
    Side: Long
    QtyType: Shares
    Quantity: 1
    QtyRound: 0
    PriceRound: 0
    EntrySetup: BarNum >= 29 and BarNum < 50
    EntryStop: Highest(H,50)
    EntryTime: Intraday
    ExitTime: ThisClose
    ExitRule: BarsHeld >= 1
    EntryTradeValue: {value}
"""
SETTINGS = {"explicit_false": "    UseAvailableBars: False\n", "omitted": ""}
VALUES = {"native": "NoNan(Highest(H,50), -999)"}


def _bars() -> pd.DataFrame:
    # 54 flat days of 24 hourly bars: day d has O=C=100+d, H=101+d, L=99+d.
    dates = pd.date_range("2026-01-01", periods=54 * 24, freq="h")
    day = np.repeat(np.arange(54, dtype=float), 24)
    frame = pd.DataFrame({"date": dates, "symbol": "PROBE", "O": 100 + day, "H": 101 + day,
                          "L": 99 + day, "C": 100 + day, "V": 1000.0}).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _import(tmp_path, setting, value="native"):
    path = tmp_path / setting / "control.rts"
    path.parent.mkdir()
    path.write_text(RTS.format(setting=SETTINGS[setting], value=VALUES[value]))
    _bars().reset_index().assign(Date=lambda f: f.date.dt.strftime("%Y-%m-%d"),
                                 Time=lambda f: f.date.dt.strftime("%H:%M")).rename(columns={
        "symbol": "Symbol", "O": "Open", "H": "High", "L": "Low", "C": "Close", "V": "Volume",
    })[["Date", "Time", "Symbol", "Open", "High", "Low", "Close", "Volume"]].to_csv(path.parent / "bars.csv", index=False)
    config, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    return config


def _trades(config, overrides):
    results = _run_photon(config, {"initial_capital": 100000}, _bars(), engine_option_overrides=overrides)
    paths = {r.get("core_path") for r in results if r.get("core_path")}
    rows = sorted((r["strategy_name"], str(t.get("entry_timestamp", t["entry_date"])), float(t["value_in"]))
                  for r in results if r.get("strategy_name") in {"Highest50", "StopHighest50"}
                  for t in r["trades"])
    return rows, paths


@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_omitted_use_available_bars_resolves_false_on_both_run_paths(tmp_path, setting):
    config = _import(tmp_path, setting)
    # Managed path (loader/app services) validates the imported engine options directly.
    managed = validate_photon_options(dict(config["engine_options"]))
    direct = validate_photon_options(_engine_options(config, {}))
    for options in (managed, direct):
        assert options["rt_use_available_bars"] is False
        assert options["use_available_bars"] is False
        assert options["rt_library_use_available_bars"] is False
        # Strict windows never delay the test start (native target_dividends needs bar 1).
        assert options["rt_execution_warmup"] is False


@pytest.mark.parametrize("overrides", [{"bar_core": "off", "core": "python"},
                                       {"bar_core": "off", "core": "rust"},
                                       {"bar_core": "auto"}], ids=["python", "rust", "bar_core"])
def test_omitted_use_available_bars_matches_explicit_false_and_native(tmp_path, overrides):
    expected = [("Highest50", "2026-01-30 00:00:00", -999.0), ("Highest50", "2026-02-20 00:00:00", 150.0)]
    outcomes = {setting: _trades(_import(tmp_path, setting), overrides) for setting in SETTINGS}
    assert outcomes["omitted"][0] == outcomes["explicit_false"][0] == expected
    if overrides.get("core") == "rust":
        assert outcomes["omitted"][1] == outcomes["explicit_false"][1] == {"rust"}
