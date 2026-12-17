"""Hermetic local regression for the current-beta cost control fixture."""

from __future__ import annotations

from pathlib import Path

import pytest

from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.rts_import import import_rts


FIXTURE = Path(__file__).parent / "fixtures" / "rts_compatibility" / "cost_controls_current_beta.rts"
AMBIGUITY_FIXTURE = (
    Path(__file__).parent / "fixtures" / "rts_compatibility" / "ambiguity_gap_current_beta.rts"
)


def test_cost_controls_use_actual_fill_price_and_exit_branch_for_long_and_short() -> None:
    config, notes = import_rts(FIXTURE)
    assert not [note for note in notes if note.level == "error"]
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
    result = run_full_backtest("cost-controls-current-beta-local", spec)
    actual = {trade["strategy"]: trade for trade in result.trades}

    assert set(actual) == {"CostLong", "CostShort"}
    assert actual["CostLong"]["shares"] == pytest.approx(10.0, rel=0.0, abs=1e-12)
    assert actual["CostLong"]["entry_price"] == pytest.approx(100.1, rel=0.0, abs=1e-12)
    assert actual["CostLong"]["exit_price"] == pytest.approx(102.0, rel=0.0, abs=1e-12)
    assert actual["CostLong"]["entry_commission"] == pytest.approx(1.20, rel=0.0, abs=1e-12)
    assert actual["CostLong"]["exit_commission"] == pytest.approx(3.20, rel=0.0, abs=1e-12)
    assert actual["CostLong"]["pnl"] == pytest.approx(14.60, rel=0.0, abs=1e-12)

    assert actual["CostShort"]["shares"] == pytest.approx(10.0, rel=0.0, abs=1e-12)
    assert actual["CostShort"]["entry_price"] == pytest.approx(199.8, rel=0.0, abs=1e-12)
    assert actual["CostShort"]["exit_price"] == pytest.approx(198.0, rel=0.0, abs=1e-12)
    assert actual["CostShort"]["entry_commission"] == pytest.approx(1.30, rel=0.0, abs=1e-12)
    assert actual["CostShort"]["exit_commission"] == pytest.approx(3.30, rel=0.0, abs=1e-12)
    assert actual["CostShort"]["pnl"] == pytest.approx(13.40, rel=0.0, abs=1e-12)


def _ambiguity_fixture_trades() -> dict[str, tuple[str, float, float, str, float]]:
    config, notes = import_rts(AMBIGUITY_FIXTURE)
    assert not [note for note in notes if note.level == "error"]
    spec, warnings, errors = build_run_spec_from_portfolio(
        PortfolioConfig.from_dict(config),
        extra_options={
            "liquidate_on_end": True,
            "time_index_guard": "off",
            "instrument_metadata_by_symbol": {
                symbol: {"price_currency": "USD", "point_value": 1.0}
                for symbol in ("AMB_BULL", "AMB_BEAR", "AMB_DOJI", "GAP", "SAME")
            },
        },
    )
    assert not warnings
    assert not errors
    result = run_full_backtest("ambiguity-gap-current-beta-local", spec)
    return {
        trade["strategy"]: (
            trade["symbol"],
            float(trade["entry_price"]),
            float(trade["exit_price"]),
            trade["exit_kind"],
            float(trade["pnl"]),
        )
        for trade in result.trades
    }


def test_ambiguity_gap_fixture_uses_normal_loader_and_matches_native_outcomes() -> None:
    # Native job 02f044c1 except the doji: RealTest keeps it open to the end of the test although
    # both its stop and its target traded; PhotonTest takes the stop (Wave Q8).
    assert _ambiguity_fixture_trades() == {
        "AmbBull": ("AMB_BULL", 100.0, 95.0, "stop", -5.0),
        "AmbBear": ("AMB_BEAR", 200.0, 210.0, "limit", 10.0),
        "AmbDoji": ("AMB_DOJI", 300.0, 285.0, "stop", -15.0),
        "GapLong": ("GAP", 400.0, 90.0, "stop", -310.0),
        "SameBarLong": ("SAME", 120.0, 110.0, "stop", -10.0),
    }


@pytest.mark.xfail(strict=True, reason="RealTest bug: a doji touching stop and target never exits (02f044c1)")
def test_ambiguity_doji_matches_the_native_receipt() -> None:
    assert _ambiguity_fixture_trades()["AmbDoji"] == ("AMB_DOJI", 300.0, 300.0, "eod", 0.0)
