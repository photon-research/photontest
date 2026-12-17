from __future__ import annotations

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.timeframe import resolve_timeframe_options
from photontest.engine.options import validate_photon_options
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


def _temporal_contract(bar_offset_minutes: int | None = None) -> dict[str, object]:
    return build_temporal_contract(
        timeframe="1d",
        is_intraday=False,
        bars_per_session=1,
        trading_days_per_year=365,
        bar_count=1,
        session_labels=None,
        session_policy=None,
        bar_offset_minutes=bar_offset_minutes,
    )


def _manifest(bar_offset_minutes: int | None = None) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if bar_offset_minutes is not None:
        kwargs["bar_offset_minutes"] = bar_offset_minutes
    return build_run_input_manifest(
        manifest_id="offset-test",
        engine="photon",
        requested_start_date="2026-01-01",
        requested_end_date="2026-01-01",
        loaded_data_identity=_loaded_identity(),
        **kwargs,
    )


def test_bar_offset_resolution_precedence_and_unconditional_validation() -> None:
    data = pd.DataFrame()
    data.attrs["bar_offset_minutes"] = -40

    assert resolve_timeframe_options({}, data)["bar_offset_minutes"] == -40
    assert resolve_timeframe_options({"bar_offset_minutes": -5}, data)[
        "bar_offset_minutes"
    ] == -5
    assert resolve_timeframe_options({"bar_offset_minutes": 0}, data)[
        "bar_offset_minutes"
    ] == 0

    for invalid in (40, -3, -1440, "40", 2.5, True, False):
        with pytest.raises(ValueError):
            resolve_timeframe_options({"bar_offset_minutes": invalid}, data)

    no_attrs = pd.DataFrame()
    assert resolve_timeframe_options({}, no_attrs)["bar_offset_minutes"] == 0


def test_validated_options_keep_the_resolved_offset() -> None:
    assert validate_photon_options(
        {"bar_offset_minutes": -40}, strict=True
    )["bar_offset_minutes"] == -40


def test_offset_metadata_is_present_only_for_nonzero_runs() -> None:
    assert _temporal_contract(-40)["bar_offset_minutes"] == -40
    assert _manifest(-40)["bar_offset_minutes"] == -40

    zero_contract = _temporal_contract(0)
    zero_manifest = _manifest(0)
    assert "bar_offset_minutes" not in zero_contract
    assert "bar_offset_minutes" not in zero_manifest

    absent_contract = _temporal_contract()
    absent_manifest = _manifest()
    assert "bar_offset_minutes" not in absent_contract
    assert "bar_offset_minutes" not in absent_manifest


def test_pts_bar_offset_settings_round_trip() -> None:
    source = """\
Portfolio: Offset

Settings:
    BarOffsetMinutes: -40

Strategy: Always
    EntrySetup: True
    ExitRule: False
"""

    parsed, notes = parse_pts(source)
    assert not [note for note in notes if note.level == "error"]
    assert parsed["engine_options"]["bar_offset_minutes"] == -40

    rendered = write_pts(parsed)
    assert "BarOffsetMinutes: -40" in rendered
    reparsed, reparsed_notes = parse_pts(rendered)
    assert not [note for note in reparsed_notes if note.level == "error"]
    assert reparsed["engine_options"]["bar_offset_minutes"] == -40


def test_engine_run_serializes_nonzero_offset_and_omits_zero() -> None:
    dates = pd.date_range("2026-01-01", periods=8, freq="D", tz="UTC")
    data = pd.DataFrame(
        {
            "date": dates,
            "symbol": "BTCUSDT",
            "O": range(100, 108),
            "H": range(101, 109),
            "L": range(99, 107),
            "C": range(100, 108),
            "V": 1.0,
        }
    ).set_index(["date", "symbol"])
    strategy = AdvancedStrategy(
        name="offset",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )

    shifted = run_backtest(
        [strategy], data, options={"bar_offset_minutes": -40}
    )
    shifted = shifted[0] if isinstance(shifted, list) else shifted
    assert shifted["temporal_contract"]["bar_offset_minutes"] == -40
    assert shifted["input_manifest"]["bar_offset_minutes"] == -40

    unshifted = run_backtest([strategy], data, options={})
    unshifted = unshifted[0] if isinstance(unshifted, list) else unshifted
    assert "bar_offset_minutes" not in unshifted["temporal_contract"]
    assert "bar_offset_minutes" not in unshifted["input_manifest"]
