"""Single-source Hourly import with native Daily aggregation.

The native contract is transcribed from the ignored receipt produced by job
188da82a11bb4db19ea266c0d9c909e6 using RealTest 2.0.99.22.  The fixture is
separate from the parent-child combined-clock example: its only CSV source is
imported as ``BarTimes: Start`` and Daily context is derived by the native
engine. Photon keeps the derived Daily path causal. Native 2.0.99.22 is proven
to use a future source open for this synthetic Daily NextOpen entry, so the
local contract checks causal Daily behavior and unaffected Hourly rows.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.rts_import import import_rts

FIXTURE = Path(__file__).parent / "fixtures" / "rts_compatibility" / "combined_derived_clocks.rts"
NATIVE_JOB = "188da82a11bb4db19ea266c0d9c909e6"
NATIVE_FILL_CONTRACT = (
    ("HourlyCapA", "BBB", "2025-01-06", "09:00", 90, 110.8, 111.1, 25, 9972),
    ("HourlyCapA", "BBB", "2025-01-07", "09:00", 86, 115.8, 116.1, 23.8, 9959),
    ("DailyClock", "AAA", "2025-01-07", "01:00", 93, 107.2, 112.2, 464, 9970),
    ("HourlyCapA", "BBB", "2025-01-08", "09:00", 83, 120.8, 121.1, 22.9, 10026),
    ("HourlyCapA", "BBB", "2025-01-09", "09:00", 80, 125.8, 126.1, 22, 10064),
    ("ScopedPeer", "AAA", "2025-01-07", "12:00", 94, 106.1, 117.2, 1037.4, 9973),
)


def _run_local(config: dict, run_id: str):
    portfolio = PortfolioConfig.from_dict(config)
    spec, warnings, errors = build_run_spec_from_portfolio(
        portfolio,
        extra_options={
            "liquidate_on_end": True,
            "time_index_guard": "off",
            "instrument_metadata_by_symbol": {
                symbol: {"price_currency": "USD", "point_value": 1.0}
                for symbol in ("AAA", "BBB", "CCC")
            },
        },
    )
    assert not warnings
    assert not errors
    return run_full_backtest(run_id, spec)


def test_combined_derived_fixture_import_contract() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    assert config["data_source"].endswith("combined_clocks_hourly.csv")
    assert "tf_data" not in config["engine_options"]
    assert config["data_definitions"] == {
        "dailyClose": {"expression": "C", "bar_size": "1d"},
        "completedDailyClose": {
            "expression": "Extern(~Daily, C)",
            "bar_size": "1h",
        },
    }
    assert [
        (strategy["name"], strategy["decision_timeframe"])
        for strategy in config["strategies"]
    ] == [
        ("DailyClock", "1d"),
        ("HourlyCapA", "1h"),
        ("HourlyCapB", "1h"),
        ("ScopedPeer", "1h"),
    ]
    assert config["engine_options"]["stats_groups"]["HourlyBook"]["max_entries"] == "1"
    assert config["engine_options"]["shared_cash"] is True
    assert config["engine_options"]["use_combined_equity"] is True


def test_combined_derived_fixture_loads_through_normal_builder() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    result = _run_local(config, "combined-derived-clocks-local")
    assert result.account_summary["closure_status"] == "closed"
    assert result.portfolio_metrics["Trades"] == len(result.trades)


def test_combined_derived_local_keeps_causal_daily_and_native_hourly_contract() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    result = _run_local(config, "combined-derived-clocks-local-parity")
    assert len(result.trades) == 6
    actual = {
        (
            trade["strategy"],
            pd.Timestamp(trade["entry_timestamp"]).strftime("%Y-%m-%d"),
        ): trade
        for trade in result.trades
    }

    daily = actual[("DailyClock", "2025-01-07")]
    assert pd.Timestamp(daily["entry_timestamp"]) == pd.Timestamp("2025-01-07")
    assert float(daily["entry_price"]) == pytest.approx(105.0, rel=0, abs=1e-9)
    assert float(daily["shares"]) == pytest.approx(97.0, rel=0, abs=1e-9)

    for expected in (row for row in NATIVE_FILL_CONTRACT if row[0] == "HourlyCapA"):
        strategy, symbol, date_in, time_in, qty, price_in, price_out, pnl, size = expected
        trade = actual[(strategy, date_in)]
        assert trade["symbol"] == symbol
        assert pd.Timestamp(trade["entry_timestamp"]) == pd.Timestamp(
            f"{date_in} {time_in}"
        )
        assert float(trade["shares"]) == pytest.approx(float(qty), rel=0, abs=1e-9)
        assert float(trade["entry_price"]) == pytest.approx(float(price_in), rel=0, abs=1e-9)
        assert float(trade["exit_price"]) == pytest.approx(float(price_out), rel=0, abs=1e-9)
        assert float(trade["pnl"]) == pytest.approx(float(pnl), rel=0, abs=1e-9)
        assert float(trade["shares"]) * float(trade["entry_price"]) == pytest.approx(
            float(size), abs=0.5
        )

    peer = actual[("ScopedPeer", "2025-01-07")]
    assert pd.Timestamp(peer["entry_timestamp"]) == pd.Timestamp("2025-01-07 12:00")
    assert float(peer["shares"]) == pytest.approx(94.0, rel=0, abs=1e-9)
    assert float(peer["entry_price"]) == pytest.approx(106.1, rel=0, abs=1e-9)


def test_combined_derived_daily_entry_does_not_read_future_session_open(
    tmp_path: Path,
) -> None:
    baseline_config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    baseline = _run_local(baseline_config, "combined-derived-causal-baseline")

    perturbed_rts = tmp_path / FIXTURE.name
    shutil.copy2(FIXTURE, perturbed_rts)
    source_csv = FIXTURE.parent / "combined_clocks_hourly.csv"
    perturbed_csv = tmp_path / source_csv.name
    frame = pd.read_csv(source_csv)
    future_row = (
        (frame["Date"] == "2025-01-07")
        & (frame["Time"] == "22:00")
        & (frame["Symbol"] == "AAA")
    )
    assert int(future_row.sum()) == 1
    frame.loc[future_row, ["Open", "High"]] += 100.0
    frame.to_csv(perturbed_csv, index=False)

    perturbed_config, notes = import_rts(perturbed_rts)
    assert not [note for note in notes if note.level == "error"]
    perturbed = _run_local(perturbed_config, "combined-derived-causal-perturbed")

    def admitted_prefix(result):
        return [
            (
                trade["strategy"],
                trade["symbol"],
                pd.Timestamp(trade["entry_timestamp"]),
                float(trade["shares"]),
                float(trade["entry_price"]),
            )
            for trade in result.trades
            if pd.Timestamp(trade["entry_timestamp"]) < pd.Timestamp("2025-01-07 22:00")
        ]

    assert admitted_prefix(perturbed) == admitted_prefix(baseline)
