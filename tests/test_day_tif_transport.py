from __future__ import annotations

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    build_advanced_strategy_from_config,
)
from photontest.app_services.domain.portfolio_config import StrategyConfig
from photontest.config_schema import validate_portfolio_dict
from photontest.order_timing import normalize_order_tif
from photontest.pts_parser import PtsParseError, parse_pts
from photontest.pts_writer import write_pts
from photontest.rts_import import import_rts


def _portfolio(strategy: dict) -> dict:
    return {
        "schema_version": "photontest.portfolio.v2",
        "name": "tif",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "C > 0",
                "exit_rule": "False",
                **strategy,
            }
        ],
    }


def test_order_tif_models_and_adapter_preserve_day_and_omit_default_bar() -> None:
    cfg = StrategyConfig(
        name="S",
        entry_setup="C > 0",
        exit_rule="False",
        entry_limit="C - 1",
        entry_order_tif="Day",
        exit_stop="C - 2",
        exit_stop_tif="bar",
    )

    assert cfg.entry_order_tif == "day"
    assert cfg.exit_stop_tif == "bar"
    serialized = cfg.to_dict()
    assert serialized["entry_order_tif"] == "day"
    assert "exit_stop_tif" not in serialized

    built = build_advanced_strategy_from_config(cfg)
    assert isinstance(built, AdvancedStrategy)
    assert built.entry_order_tif == "day"
    assert built.exit_stop_tif == "bar"


def test_config_schema_normalizes_day_and_rejects_gtc_or_non_string() -> None:
    normalized, notes = validate_portfolio_dict(
        _portfolio(
            {
                "entry_limit": "C - 1",
                "entry_order_tif": "DAY",
                "exit_limit_tif": "bar",
            }
        ),
        strict=True,
        source="test",
    )
    assert not [note for note in notes if note.level == "error"]
    assert normalized["strategies"][0]["entry_order_tif"] == "day"
    assert "exit_limit_tif" not in normalized["strategies"][0]

    _normalized, notes = validate_portfolio_dict(
        _portfolio({"entry_order_tif": "GTC"}), strict=True, source="test"
    )
    assert any(
        note.level == "error"
        and note.path == "S.entry_order_tif"
        and "bar" in note.message
        and "day" in note.message
        for note in notes
    )
    try:
        normalize_order_tif(True, field_name="entry_order_tif")
    except TypeError as exc:
        assert "string" in str(exc)
    else:  # pragma: no cover - the assertion is the branch under test
        raise AssertionError("boolean order TIF must be rejected")


def test_pts_round_trip_exposes_day_fields_and_drops_explicit_bar_default() -> None:
    text = """Portfolio: P

Strategy: S
    EntrySetup: C > 0
    EntryLimit: C - 1
    EntryOrderTIF: Day
    ExitRule: False
    ExitStop: C - 2
    ExitStopTIF: Bar
"""

    parsed, notes = parse_pts(text)
    assert not [note for note in notes if note.level == "error"]
    strategy = parsed["strategies"][0]
    assert strategy["entry_order_tif"] == "day"
    assert strategy["exit_stop_tif"] == "bar"

    rendered = write_pts(parsed)
    assert "EntryOrderTIF: Day" in rendered
    assert "ExitStopTIF" not in rendered
    restored, restored_notes = parse_pts(rendered)
    assert not [note for note in restored_notes if note.level == "error"]
    assert restored["strategies"][0]["entry_order_tif"] == "day"
    assert "exit_stop_tif" not in restored["strategies"][0]

    bad = text.replace("EntryOrderTIF: Day", "EntryOrderTIF: GTC")
    try:
        parse_pts(bad)
    except PtsParseError as exc:
        assert "entry_order_tif" in str(exc)
    else:  # pragma: no cover - the assertion is the branch under test
        raise AssertionError("PTS must reject GTC order TIF")


def test_rts_tif_attribute_is_removed_before_expression_normalization(tmp_path) -> None:
    path = tmp_path / "day_tif.rts"
    path.write_text(
        """Strategy: S
    EntrySetup: C > 0
    EntryLimit: C - 1 {TIF: Day}
    ExitRule: False
    ExitStop: C - 2 {TIF: Day}
""",
        encoding="utf-8",
    )

    config, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    strategy = config["strategies"][0]
    assert strategy["entry_limit"] == "C - 1"
    assert strategy["entry_order_tif"] == "day"
    assert strategy["exit_stop"] == "C - 2"
    assert strategy["exit_stop_tif"] == "day"


def test_rts_rejects_reserved_gtc_tif(tmp_path) -> None:
    path = tmp_path / "gtc_tif.rts"
    path.write_text(
        """Strategy: S
    EntrySetup: C > 0
    EntryLimit: C - 1 {TIF: GTC}
    ExitRule: False
""",
        encoding="utf-8",
    )
    _config, notes = import_rts(path)
    assert any(
        note.level == "error"
        and note.path == "S.EntryLimit"
        and "bar" in note.message
        and "day" in note.message
        for note in notes
    )
