from __future__ import annotations

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.options import validate_photon_options
from photontest.engine.run import run_backtest
from photontest.reconciliation_manifest import build_run_input_manifest
from photontest.result_contract import build_temporal_contract
from photontest.pts_parser import parse_pts
from photontest.pts_writer import write_pts


def _loaded_identity() -> dict[str, object]:
    return {
        "provider": "synthetic",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 1,
        "symbols": ["BTCUSDT"],
        "columns": ["O", "H", "L", "C", "V"],
        "coverage": {"first": "2026-01-01", "last": "2026-01-01"},
    }


def test_temporal_contract_records_only_active_capital_sizing() -> None:
    default = build_temporal_contract(
        timeframe="1d",
        is_intraday=False,
        bars_per_session=1,
        trading_days_per_year=252,
        bar_count=1,
        session_labels=None,
        session_policy=None,
        capital_factor=1.0,
        fixed_sizing_capital=None,
    )
    assert "capital_factor" not in default
    assert "fixed_sizing_capital" not in default

    factor = build_temporal_contract(
        timeframe="1d",
        is_intraday=False,
        bars_per_session=1,
        trading_days_per_year=252,
        bar_count=1,
        session_labels=None,
        session_policy=None,
        capital_factor=1.5,
        fixed_sizing_capital=None,
    )
    assert factor["capital_factor"] == 1.5
    assert "fixed_sizing_capital" not in factor

    fixed = build_temporal_contract(
        timeframe="1d",
        is_intraday=False,
        bars_per_session=1,
        trading_days_per_year=252,
        bar_count=1,
        session_labels=None,
        session_policy=None,
        capital_factor=1.0,
        fixed_sizing_capital=25_000.0,
    )
    assert "capital_factor" not in fixed
    assert fixed["fixed_sizing_capital"] == 25_000.0


def test_run_manifest_records_only_active_capital_sizing() -> None:
    common = {
        "manifest_id": "capital-sizing-test",
        "engine": "photon",
        "requested_start_date": "2026-01-01",
        "requested_end_date": "2026-01-01",
        "loaded_data_identity": _loaded_identity(),
    }
    default = build_run_input_manifest(**common, capital_factor=1.0)
    assert "capital_factor" not in default
    assert "fixed_sizing_capital" not in default

    factor = build_run_input_manifest(
        **common, capital_factor=1.5, fixed_sizing_capital=None
    )
    assert factor["capital_factor"] == 1.5
    assert "fixed_sizing_capital" not in factor

    fixed = build_run_input_manifest(
        **common, capital_factor=1.0, fixed_sizing_capital=25_000.0
    )
    assert "capital_factor" not in fixed
    assert fixed["fixed_sizing_capital"] == 25_000.0


def test_pts_capital_sizing_settings_round_trip() -> None:
    for setting, expected_key, expected_value in (
        ("CapitalFactor: 1.5", "capital_factor", 1.5),
        ("FixedSizingCapital: 25000", "fixed_sizing_capital", 25_000.0),
    ):
        source = f"""\
Portfolio: CapitalSizing

Settings:
    {setting}

Strategy: Always
    EntrySetup: True
    ExitRule: False
"""

        parsed, notes = parse_pts(source)
        assert not [note for note in notes if note.level == "error"]
        assert parsed["engine_options"][expected_key] == expected_value

        rendered = write_pts(parsed)
        assert setting in rendered
        reparsed, reparsed_notes = parse_pts(rendered)
        assert not [note for note in reparsed_notes if note.level == "error"]
        assert reparsed["engine_options"] == parsed["engine_options"]


def test_engine_run_records_capital_sizing_in_result_and_manifest() -> None:
    dates = pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC")
    data = pd.DataFrame(
        {
            "date": dates,
            "symbol": "BTCUSDT",
            "O": [100.0, 101.0, 102.0, 103.0],
            "H": [101.0, 102.0, 103.0, 104.0],
            "L": [99.0, 100.0, 101.0, 102.0],
            "C": [100.0, 101.0, 102.0, 103.0],
            "V": 1.0,
        }
    ).set_index(["date", "symbol"])
    strategy = AdvancedStrategy(
        name="capital-sizing",
        side="long",
        entry_setup="True",
        exit_rule="False",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )

    result = run_backtest(
        [strategy], data, options={"capital_factor": 1.5}
    )
    result = result[0] if isinstance(result, list) else result
    assert result["temporal_contract"]["capital_factor"] == 1.5
    assert result["input_manifest"]["capital_factor"] == 1.5


def test_validate_photon_options_accepts_and_rejects_capital_sizing_modes() -> None:
    assert validate_photon_options({"capital_factor": 1.5}, strict=True)[
        "capital_factor"
    ] == 1.5
    assert validate_photon_options(
        {"fixed_sizing_capital": 25_000.0}, strict=True
    )["fixed_sizing_capital"] == 25_000.0

    for options in (
        {"capital_factor": True},
        {"capital_factor": 0.0},
        {"capital_factor": 10.1},
        {"fixed_sizing_capital": False},
        {"fixed_sizing_capital": 0.0},
        {"capital_factor": 1.5, "fixed_sizing_capital": 25_000.0},
    ):
        with pytest.raises(ValueError):
            validate_photon_options(options, strict=True)
