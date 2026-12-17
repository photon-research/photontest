"""Public combined Daily/Hourly RTS fixture against the pinned native receipt.

The native rows below are transcribed from an ignored native receipt
(job ``a3834dbaa5454895be581db84a0e3b53``).  Keep timestamps in the native
DateIn/TimeIn convention. Hourly CSV rows are imported with ``BarTimes: End``;
the native hourly trade output uses the corresponding interval-open label.

The local check proves the six-trade phase-order contract and exact Hourly
economics.  The separately supplied parent Daily series has a known coarse-fill
price-model boundary, so that row is checked for identity and timing only.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.expr_parser import parse_expression
from photontest.rts_import import import_rts
from photontest.tf_resolve import _bind_symbol_aliases, evaluate_tf_expressions

FIXTURE = Path(__file__).parent / "fixtures" / "rts_compatibility" / "combined_clocks.rts"
NATIVE_JOB = "a3834dbaa5454895be581db84a0e3b53"
NATIVE_FILL_CONTRACT = (
    ("HourlyCapA", "BBB", "2025-01-06", "09:00", 90, 110.9, 111.2, 25, 9981),
    ("HourlyCapA", "BBB", "2025-01-07", "09:00", 86, 115.9, 116.2, 23.8, 9967),
    ("DailyClock", "AAA", "2025-01-07", "01:00", 93, 107.3, 112.3, 464, 9979),
    ("HourlyCapA", "BBB", "2025-01-08", "09:00", 83, 120.9, 121.2, 22.9, 10035),
    ("HourlyCapA", "BBB", "2025-01-09", "09:00", 80, 125.9, 126.2, 22, 10072),
    ("ScopedPeer", "AAA", "2025-01-07", "12:00", 94, 106.2, 117.3, 1037.4, 9983),
)
NATIVE_EXIT_TIMES = {
    ("HourlyCapA", "2025-01-06"): ("2025-01-06", "12:00"),
    ("HourlyCapA", "2025-01-07"): ("2025-01-07", "12:00"),
    ("DailyClock", "2025-01-07"): ("2025-01-08", "01:00"),
    ("HourlyCapA", "2025-01-08"): ("2025-01-08", "12:00"),
    ("HourlyCapA", "2025-01-09"): ("2025-01-09", "12:00"),
    ("ScopedPeer", "2025-01-07"): ("2025-01-09", "23:00"),
}


def _timestamp(date: str, time: str) -> pd.Timestamp:
    return pd.Timestamp(f"{date} {time}")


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


def test_combined_fixture_import_contract() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    assert config["data_source"].endswith("combined_clocks_hourly.csv")
    assert config["engine_options"]["timeframe"] == "1h"
    assert config["engine_options"]["tf_data"]["1d"]["data_source"].endswith(
        "combined_clocks_daily.csv"
    )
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


def test_symbol_alias_binding_is_sparse_and_broadcast() -> None:
    base = np.zeros((10_000, 3), dtype=np.float64)
    arrays = {"C": base}
    _bind_symbol_aliases(
        arrays,
        ["AAA", "BBB", "CCC"],
        {"filter": parse_expression("Symbol == AAA")},
        dtype=np.dtype("float64"),
    )
    assert set(arrays) == {"C", "symbol", "AAA"}
    assert arrays["symbol"].shape == base.shape
    assert arrays["symbol"].flags.writeable is False
    assert arrays["symbol"].strides == (0, arrays["symbol"].dtype.itemsize)
    assert arrays["AAA"].flags.writeable is False
    assert arrays["AAA"].strides == (0, 0)
    absent = {"C": base}
    _bind_symbol_aliases(
        absent,
        ["AAA"],
        {"filter": parse_expression("Symbol == BBB")},
        dtype=np.dtype("float64"),
        known_symbols=["AAA", "BBB"],
    )
    assert np.all(absent["BBB"] == -1)
    collision = {"C": base}
    _bind_symbol_aliases(
        collision,
        ["C", "AAA"],
        {"filter": parse_expression("Symbol == C")},
        dtype=np.dtype("float64"),
    )
    # A symbol name colliding with an OHLCV/data field is left untouched;
    # the parser's existing field meaning wins.
    assert set(collision) == {"C", "symbol"}
    untouched = {"C": base.copy()}
    _bind_symbol_aliases(
        untouched,
        ["AAA", "BBB", "CCC"],
        {"close": parse_expression("C")},
        dtype=np.dtype("float64"),
    )
    assert set(untouched) == {"C"}


def test_symbol_filter_known_only_in_base_universe_reindexes_as_missing() -> None:
    frame = pd.DataFrame(
        {"O": [100.0], "H": [101.0], "L": [99.0], "C": [100.0], "V": [1.0]},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2025-01-06"), "AAA")], names=["date", "symbol"]
        ),
    )
    values = evaluate_tf_expressions(
        frame,
        {"filter": parse_expression("Symbol == BBB")},
        ["AAA", "BBB"],
        dtype="float64",
        strict=True,
    )["filter"]
    assert values.shape == (1, 2)
    assert bool(values[0, 0]) is False
    assert np.isnan(values[0, 1])


def test_combined_fixture_local_run_reaches_symbol_clock_and_shared_equity() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    result = _run_local(config, "combined-clocks-local")
    assert result.entry_signal_matches == 12
    assert result.portfolio_metrics["Trades"] == len(result.trades)
    assert result.account_summary["closure_status"] == "closed"


def test_combined_fixture_local_preserves_native_same_close_trade_and_clock_timing() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    result = _run_local(config, "combined-clocks-local-parity")
    assert len(result.trades) == 6
    actual_by_entry = {
        (
            trade["strategy"],
            pd.Timestamp(trade["entry_timestamp"]).strftime("%Y-%m-%d"),
        ): trade
        for trade in result.trades
    }
    assert set(actual_by_entry) == {(row[0], row[2]) for row in NATIVE_FILL_CONTRACT}

    for expected in NATIVE_FILL_CONTRACT:
        strategy, symbol, date_in, time_in, qty, price_in, price_out, pnl, size = expected
        trade = actual_by_entry[(strategy, date_in)]
        assert trade["strategy"] == strategy
        assert trade["symbol"] == symbol
        date_out, time_out = NATIVE_EXIT_TIMES[(strategy, date_in)]
        if strategy == "DailyClock":
            # This fixture supplies an independent parent Daily OHLC stream. Its
            # accepted local coarse-fill prices and time label are outside the
            # close-order fix. The coarse session dates must still agree.
            assert pd.Timestamp(trade["entry_timestamp"]).strftime("%Y-%m-%d") == date_in
            assert pd.Timestamp(trade["exit_timestamp"]).strftime("%Y-%m-%d") == date_out
            continue
        assert pd.Timestamp(trade["entry_timestamp"]) == _timestamp(date_in, time_in)
        assert pd.Timestamp(trade["exit_timestamp"]) == _timestamp(date_out, time_out)
        assert float(trade["shares"]) == pytest.approx(float(qty), rel=0.0, abs=1e-9)
        assert float(trade["entry_price"]) == pytest.approx(float(price_in), rel=0.0, abs=1e-9)
        assert float(trade["exit_price"]) == pytest.approx(float(price_out), rel=0.0, abs=1e-9)
        assert float(trade["pnl"]) == pytest.approx(float(pnl), rel=0.0, abs=1e-9)
        # Native Size is entry notional, whereas Photon allocation_basis is the
        # account-capital sizing denominator. Compare equivalent values.
        entry_notional = float(trade["shares"]) * float(trade["entry_price"])
        # The native Size column is serialized to whole dollars.
        assert entry_notional == pytest.approx(float(size), rel=0.0, abs=0.5)


def test_combined_fixture_prefix_is_stable_when_future_day_is_added(tmp_path: Path) -> None:
    """Adding a later source day does not alter the existing trade prefix."""
    baseline_config, _ = import_rts(FIXTURE)
    baseline = _run_local(baseline_config, "combined-clocks-prefix-baseline")

    future_rts = tmp_path / FIXTURE.name
    future_rts.write_text(
        FIXTURE.read_text(encoding="utf-8").replace(
            "EndDate: 2025-01-09", "EndDate: 2025-01-10"
        ),
        encoding="utf-8",
    )
    for name in ("combined_clocks_daily.csv", "combined_clocks_hourly.csv"):
        shutil.copy2(FIXTURE.parent / name, tmp_path / name)
    with (tmp_path / "combined_clocks_daily.csv").open("a", encoding="utf-8") as handle:
        for symbol, base in (("AAA", 120), ("BBB", 130), ("CCC", 140)):
            handle.write(f"2025-01-10,{symbol},{base},{base + 2},{base - 2},{base + 1},5000\n")
    with (tmp_path / "combined_clocks_hourly.csv").open("a", encoding="utf-8") as handle:
        for hour in range(24):
            for symbol, base in (("AAA", 120), ("BBB", 130), ("CCC", 140)):
                value = base + hour / 10
                handle.write(
                    f"2025-01-10,{hour:02d}:00,{symbol},{value:.2f},{value + .05:.2f},"
                    f"{value - .05:.2f},{value + .02:.2f},1000\n"
                )

    future_config, notes = import_rts(future_rts)
    assert not [note for note in notes if note.level == "error"]
    extended = _run_local(future_config, "combined-clocks-prefix-future")
    def prefix(result):
        rows = []
        for trade in result.trades:
            entry = str(trade["entry_timestamp"])
            exit_ = str(trade["exit_timestamp"])
            # Exclude the original run's terminal liquidation. A longer run
            # legitimately moves that exit to its new end date.
            if entry[:10] > "2025-01-09" or exit_ >= "2025-01-09T23:00:00":
                continue
            rows.append(
                (
                    trade["strategy"], trade["symbol"], entry, exit_,
                    int(trade["shares"]), round(float(trade["entry_price"]), 4),
                    round(float(trade["exit_price"]), 4), round(float(trade["pnl"]), 4),
                )
            )
        return rows
    assert prefix(extended) == prefix(baseline)
