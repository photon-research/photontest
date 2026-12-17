"""Bounded native control for implicit shared cash and percent sizing.

The native receipt is intentionally kept under the ignored September evidence
folder.  RealTest admits both 75% entries even though their combined notional
is 150% of the $10,000 account.  Imported compounded strategies now opt into
the same negative-free-cash default when no ``MinFreeCash`` floor is authored.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.rts_import import import_rts

FIXTURE = Path(__file__).parent / "fixtures" / "rts_compatibility" / "shared_cash_default.rts"
NATIVE_JOB = "d9b10f9662f644cf964d4b98c30de10c"


def _run_local(config: dict):
    portfolio = PortfolioConfig.from_dict(config)
    spec, warnings, errors = build_run_spec_from_portfolio(
        portfolio,
        extra_options={
            "liquidate_on_end": True,
            "time_index_guard": "off",
            "instrument_metadata_by_symbol": {
                "AAA": {"price_currency": "USD", "point_value": 1.0},
                "BBB": {"price_currency": "USD", "point_value": 1.0},
            },
        },
    )
    assert not warnings
    assert not errors
    return run_full_backtest("shared-cash-default-local", spec)


def test_shared_cash_fixture_import_contract() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    assert config["engine_options"]["shared_cash"] is True
    assert config["engine_options"]["use_combined_equity"] is True
    assert config["engine_options"]["allow_negative_free_cash"] is True
    assert config["engine_options"]["qty_round_step"] == 0.0
    assert [
        (strategy["name"], strategy["qty_type"], strategy["quantity"], strategy["qty_round"])
        for strategy in config["strategies"]
    ] == [
        ("SharedCashAAA", "percent", 0.75, 0),
        ("SharedCashBBB", "percent", 0.75, 0),
    ]


def test_shared_cash_local_default_admits_both_full_entries() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    result = _run_local(config)
    assert result.account_summary["closure_status"] == "closed"
    assert len(result.trades) == 2
    actual = {trade["strategy"]: trade for trade in result.trades}
    assert actual["SharedCashAAA"]["shares"] == 75.0
    assert actual["SharedCashBBB"]["shares"] == 37.5
    assert actual["SharedCashAAA"]["entry_price"] == 100.0
    assert actual["SharedCashBBB"]["entry_price"] == 200.0
