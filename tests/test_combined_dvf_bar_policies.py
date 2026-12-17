"""Small normal-loader integration for external steps and bar policies.

The broader ``combined_derived_clocks`` fixture provides native clock evidence.
This local companion composes shared sizing, overlapping entry caps, a live
scoped skip, distinct costs, external rounding, and derived-Daily bar policies
in one normal managed run.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.loader import load_with_notes


FIXTURES = Path(__file__).parent / "fixtures" / "rts_compatibility"
FIXTURE = FIXTURES / "combined_dvf_bar_policies.rts"
AUTHORED_BARS = "combined_dvf_bar_policies.csv"
AUTHORED_STEPS = "combined_dvf_bar_policies_steps.csv"


def _load(*, bars: Path | None = None, steps: Path | None = None):
    source_before = FIXTURE.read_bytes()
    config, notes = load_with_notes(
        FIXTURE,
        file_bindings={
            AUTHORED_BARS: bars or FIXTURES / AUTHORED_BARS,
            AUTHORED_STEPS: steps or FIXTURES / AUTHORED_STEPS,
        },
    )
    assert FIXTURE.read_bytes() == source_before
    assert not [note for note in notes if note.level == "error"]
    return config


def _run(run_id: str, *, steps: Path | None = None):
    config = _load(steps=steps)
    symbols = (
        "ROUND", "CAP", "PEER", "GAP_BLOCK", "GAP_CARRY",
        "ZERO_BLOCK", "ZERO_ALLOW",
    )
    spec, warnings, errors = build_run_spec_from_portfolio(
        config,
        extra_options={
            "liquidate_on_end": True,
            "time_index_guard": "off",
            "instrument_metadata_by_symbol": {
                symbol: {"price_currency": "USD", "point_value": 1.0}
                for symbol in symbols
            },
        },
    )
    assert not warnings
    assert not errors
    return config, run_full_backtest(run_id, spec)


def test_combined_dvf_policy_fixture_loads_with_explicit_file_bindings() -> None:
    config = _load()
    assert config.data_source == str((FIXTURES / AUTHORED_BARS).resolve())
    assert config.data_definitions["QtyStep"]["value_file"] == str(
        (FIXTURES / AUTHORED_STEPS).resolve()
    )
    assert config.data_definitions["PriceStep"]["value_file"] == str(
        (FIXTURES / AUTHORED_STEPS).resolve()
    )
    assert [strategy.decision_timeframe for strategy in config.strategies] == [
        "1h", "1h", "1h", "1d", "1d", "1d", "1d",
    ]
    assert [
        (strategy.allow_missing_bar, strategy.allow_no_volume)
        for strategy in config.strategies
    ] == [
        (False, False),
        (False, False),
        (False, False),
        (False, True),
        (True, True),
        (True, False),
        (True, True),
    ]
    assert config.engine_options["shared_cash"] is True
    assert config.engine_options["use_combined_equity"] is True
    assert config.engine_options["allow_negative_free_cash"] is True
    assert config.engine_options["stats_groups"] == {
        "PrimaryCap": {
            "strategies": ["RoundedHourly", "CapBlocked"],
            "max_entries": "1",
        },
        "OverlapCap": {
            "strategies": ["RoundedHourly", "CapBlocked"],
            "max_entries": "2",
        },
    }
    rounded = config.strategies[0]
    assert rounded.qty_type == "percent"
    assert rounded.quantity == pytest.approx(0.0014)
    assert rounded.qty_price == "order_price"
    assert config.initial_capital * rounded.quantity / 10.0 == pytest.approx(14.0)


def test_combined_dvf_policy_fixture_has_expected_fills() -> None:
    _config, result = _run("combined-dvf-bar-policies")
    trades = {trade["strategy"]: trade for trade in result.trades}

    assert set(trades) == {"RoundedHourly", "MissingCarried", "ZeroAllowed"}
    for blocked in ("CapBlocked", "ScopedPeer", "MissingBlocked", "ZeroBlocked"):
        assert blocked not in trades

    rounded = trades["RoundedHourly"]
    assert pd.Timestamp(rounded["entry_timestamp"]) == pd.Timestamp("2025-01-07 01:00")
    assert float(rounded["raw_entry_price"]) == pytest.approx(10.32, rel=0, abs=1e-6)
    assert float(rounded["shares"]) == pytest.approx(12.0, rel=0, abs=1e-9)
    assert float(rounded["entry_price"]) == pytest.approx(10.5, rel=0, abs=1e-9)
    assert float(rounded["entry_commission"]) == pytest.approx(1.0, rel=0, abs=1e-9)
    assert float(rounded["exit_commission"]) == pytest.approx(1.0, rel=0, abs=1e-9)
    assert float(rounded["pnl"]) == pytest.approx(16.0, rel=0, abs=1e-9)

    missing = trades["MissingCarried"]
    assert missing["symbol"] == "GAP_CARRY"
    assert pd.Timestamp(missing["entry_timestamp"]) == pd.Timestamp("2025-01-08")
    assert float(missing["shares"]) == pytest.approx(1.0, rel=0, abs=1e-9)
    assert float(missing["entry_commission"]) == pytest.approx(2.0, rel=0, abs=1e-9)
    assert float(missing["exit_commission"]) == pytest.approx(2.0, rel=0, abs=1e-9)
    assert float(missing["pnl"]) == pytest.approx(-3.8, rel=0, abs=1e-5)

    zero = trades["ZeroAllowed"]
    assert zero["symbol"] == "ZERO_ALLOW"
    # D17 (Q6): an RTS script declares no bars per session, so Daily 1/6 is published on 1/7's
    # first bar and its NextOpen fills one bar later than RealTest (1/7 00:00), at the same price.
    assert pd.Timestamp(zero["entry_timestamp"]) == pd.Timestamp("2025-01-07 01:00")
    assert float(zero["shares"]) == pytest.approx(1.0, rel=0, abs=1e-9)
    assert float(zero["entry_price"]) == pytest.approx(50.0, rel=0, abs=1e-9)
    assert float(zero["entry_commission"]) == pytest.approx(2.0, rel=0, abs=1e-9)
    assert float(zero["exit_commission"]) == pytest.approx(2.0, rel=0, abs=1e-9)
    assert float(zero["pnl"]) == pytest.approx(-2.8, rel=0, abs=1e-5)
    assert result.account_summary["closure_status"] == "closed"
    assert float(result.account_summary["closure_residual"]) == pytest.approx(
        0.0, rel=0, abs=1e-9
    )
    assert float(result.account_summary["final_equity"]) == pytest.approx(
        100_009.4, rel=0, abs=1e-5
    )
    assert float(result.account_summary["net_pnl"]) == pytest.approx(
        9.4, rel=0, abs=1e-5
    )
    assert float(result.portfolio_metrics["NetProfit"]) == pytest.approx(
        9.4, rel=0, abs=1e-5
    )


def test_future_external_steps_do_not_change_earlier_fill(tmp_path: Path) -> None:
    _config, baseline = _run("combined-dvf-causal-baseline")
    perturbed_steps = tmp_path / AUTHORED_STEPS
    shutil.copy2(FIXTURES / AUTHORED_STEPS, perturbed_steps)
    frame = pd.read_csv(perturbed_steps)
    future = (frame["Date"] == "2025-01-08") & (frame["Time"] == "01:00")
    assert int(future.sum()) == 1
    assert pd.Timestamp((frame["Date"] + " " + frame["Time"])[future].iloc[0]) > pd.Timestamp(
        "2025-01-07 01:00"
    )
    frame.loc[future, ["QtyStep", "PriceStep"]] = [99, 99]
    frame.to_csv(perturbed_steps, index=False)

    _config, perturbed = _run("combined-dvf-causal-perturbed", steps=perturbed_steps)

    def rounded_receipt(result):
        trade = next(item for item in result.trades if item["strategy"] == "RoundedHourly")
        return (
            pd.Timestamp(trade["entry_timestamp"]),
            float(trade["shares"]),
            float(trade["entry_price"]),
        )

    assert rounded_receipt(perturbed) == rounded_receipt(baseline)
