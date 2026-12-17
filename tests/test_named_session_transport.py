from __future__ import annotations

import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    build_advanced_strategy_from_config,
)
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.engine_options_schema import sanitize_engine_options
from photontest.config_schema import validate_portfolio_dict
from photontest.engine.options import validate_photon_options
from photontest.pts_parser import PtsParseError, parse_pts
from photontest.pts_writer import write_pts
from photontest.rt_audit import audit_rts_file
from photontest.realtest_source_models import (
    SessionWindow,
    normalize_session_definitions,
    parse_named_session,
)
from photontest.rts_import import import_rts


def test_named_session_parser_returns_runtime_shape() -> None:
    windows = parse_named_session('Mon-Fri 17:00-09:30, "large" 10:00-16:00')

    assert windows == (
        SessionWindow(1020, 570, (0, 1, 2, 3, 4)),
        SessionWindow(600, 960, None, None, "large"),
    )


@pytest.mark.parametrize(
    "declaration",
    ["", "9:30", "9:30-16:00 quarterly", "9:30-16:00,", "9:30-16:00 symbol="],
)
def test_named_session_parser_rejects_unknown_or_empty_syntax(declaration: str) -> None:
    with pytest.raises(ValueError):
        parse_named_session(declaration)


def test_named_session_definitions_preserve_raw_values_and_report_field_errors() -> None:
    normalized, errors = normalize_session_definitions(
        {"rth": "09:30-16:00", "bad": "not a window"}
    )

    assert normalized is None
    assert errors and "sessions.bad" in errors[0]


def test_named_session_definition_names_are_case_insensitive() -> None:
    normalized, errors = normalize_session_definitions(
        {"RTH": "09:30-16:00", "rth": "10:00-15:00"}
    )

    assert normalized is None
    assert errors and "case-insensitive" in errors[0]


def test_source_model_rejects_case_variant_duplicate_session_names() -> None:
    from photontest.realtest_source_models import RealTestSourceModel

    with pytest.raises(ValueError, match="duplicates"):
        RealTestSourceModel(sessions={"RTH": "09:30-16:00", "rth": "10:00-15:00"})


def test_portfolio_and_strategy_session_fields_round_trip() -> None:
    config = PortfolioConfig(
        name="P",
        sessions={"rth": "09:30-16:00"},
        strategies=[
            StrategyConfig(
                name="S",
                entry_setup="C > 0",
                exit_rule="False",
                session="rth",
            )
        ],
    )

    restored = PortfolioConfig.from_dict(config.to_dict())
    assert restored.sessions == {"rth": "09:30-16:00"}
    assert restored.strategies[0].session == "rth"


def test_config_schema_and_managed_options_accept_session_transport() -> None:
    payload = {
        "name": "P",
        "sessions": {"rth": "09:30-16:00"},
        "strategies": [
            {
                "name": "S",
                "entry_setup": "C > 0",
                "exit_rule": "False",
                "session": "rth",
            }
        ],
    }
    normalized, notes = validate_portfolio_dict(payload, strict=True, source="test")
    assert not [note for note in notes if note.level == "error"]
    assert normalized["sessions"] == payload["sessions"]

    clean, _warnings, errors = sanitize_engine_options(
        {"sessions": {"rth": "09:30-16:00"}}, fill_defaults=False
    )
    assert not errors
    assert clean["sessions"] == {"rth": "09:30-16:00"}
    assert validate_photon_options({"sessions": clean["sessions"]})["sessions"] == clean["sessions"]

    data_payload = {
        **payload,
        "data_definitions": {
            "HourlySignal": {
                "expression": "C",
                "bar_size": "1h",
                "session": "rth",
            }
        },
    }
    normalized_data, data_notes = validate_portfolio_dict(
        data_payload, strict=True, source="test"
    )
    assert not [note for note in data_notes if note.level == "error"]
    assert normalized_data["data_definitions"]["HourlySignal"]["session"] == "rth"


def test_config_schema_matches_strategy_session_reference_case_insensitively() -> None:
    payload = {
        "name": "P",
        "sessions": {"RTH": "09:30-16:00"},
        "strategies": [
            {
                "name": "S",
                "entry_setup": "C > 0",
                "exit_rule": "False",
                "session": "rth",
            }
        ],
    }
    normalized, notes = validate_portfolio_dict(payload, strict=True, source="test")
    assert not [note for note in notes if note.level == "error"]
    assert normalized["strategies"][0]["session"] == "rth"

    payload["strategies"][0]["session"] = "premarket"
    _, notes = validate_portfolio_dict(payload, strict=True, source="test")
    assert any(
        note.level == "error"
        and note.path == "S.session"
        and "unknown named-session" in note.message
        for note in notes
    )


def test_adapter_carries_strategy_session_to_advanced_strategy() -> None:
    cfg = StrategyConfig(
        name="S",
        entry_setup="C > 0",
        exit_rule="False",
        session="rth",
    )
    built = build_advanced_strategy_from_config(cfg)
    assert isinstance(built, AdvancedStrategy)
    assert built.session == "rth"


def test_pts_named_session_and_strategy_fields_round_trip() -> None:
    text = """Portfolio: P
Sessions:
    rth: 09:30-16:00

Strategy: S
    Session: rth
    EntrySetup: C > 0
    ExitRule: False
"""

    parsed, notes = parse_pts(text)
    assert not [note for note in notes if note.level == "error"]
    assert parsed["sessions"] == {"rth": "09:30-16:00"}
    assert parsed["strategies"][0]["session"] == "rth"

    restored, restored_notes = parse_pts(write_pts(parsed))
    assert not [note for note in restored_notes if note.level == "error"]
    assert restored["sessions"] == parsed["sessions"]
    assert restored["strategies"][0]["session"] == "rth"


def test_pts_rejects_malformed_named_session() -> None:
    with pytest.raises(PtsParseError, match=r"Sessions\.rth"):
        parse_pts(
            """Portfolio: P
Sessions:
    rth: quarterly

Strategy: S
    EntrySetup: C > 0
    ExitRule: False
"""
        )


def test_pts_named_session_names_are_case_insensitive() -> None:
    with pytest.raises(PtsParseError, match="Duplicate named session"):
        parse_pts(
            """Portfolio: P
Sessions:
    RTH: 09:30-16:00
    rth: 10:00-15:00

Strategy: S
    EntrySetup: C > 0
    ExitRule: False
"""
        )


def test_rts_import_carries_named_session_and_data_session_metadata(tmp_path) -> None:
    path = tmp_path / "named.rts"
    path.write_text(
        """Sessions:
    rth: 09:30-16:00

Data:
    Session: rth
    HourlySignal: C

Strategy: S
    Session: rth
    EntrySetup: HourlySignal > 0
    ExitRule: False
""",
        encoding="utf-8",
    )

    config, notes = import_rts(path)

    assert config["sessions"] == {"rth": "09:30-16:00"}
    assert config["strategies"][0]["session"] == "rth"
    assert config["data_definitions"]["HourlySignal"]["session"] == "rth"
    assert not [note for note in notes if note.level == "error"]


def test_rts_named_session_day_script_audits_without_unsupported_findings(tmp_path) -> None:
    path = tmp_path / "named_day.rts"
    path.write_text(
        """Sessions:
    rth: 09:30-16:00

Strategy: S
    Session: RTH
    EntrySetup: C > 0
    EntryLimit: C - 1 {TIF: Day}
    ExitRule: False
    ExitStop: C - 2 {TIF: Day}

Combined:
    MaxPositions: 1
""",
        encoding="utf-8",
    )

    report = audit_rts_file(path)

    assert report.summary["unsupported"] == 0
    assert not any(
        finding.path in {"S.entry_limit", "S.exit_stop"}
        and finding.construct == "DSL parse"
        for finding in report.findings
    )


def test_rts_audit_preserves_unsupported_tif_syntax(tmp_path) -> None:
    path = tmp_path / "unsupported_tif.rts"
    path.write_text(
        """Strategy: S
    EntrySetup: C > 0
    EntryLimit: C - 1 {TIF: GTC}
    ExitRule: False
""",
        encoding="utf-8",
    )

    report = audit_rts_file(path)

    assert any(
        finding.compatibility_class == "unsupported"
        and finding.path == "S.entry_limit"
        and "TIF" in (finding.message + finding.evidence)
        for finding in report.findings
    )


def test_rts_duplicate_named_session_requires_allow_same_name(tmp_path) -> None:
    path = tmp_path / "duplicate_named.rts"
    path.write_text(
        """Sessions:
    rth: 09:30-16:00
    rth: 10:00-15:00

Strategy: S
    EntrySetup: C > 0
    ExitRule: False
""",
        encoding="utf-8",
    )
    config, notes = import_rts(path)
    assert config["sessions"] == {"rth": "09:30-16:00"}
    assert any("AllowSameName" in note.message for note in notes)


def test_rts_allow_same_name_replaces_prior_session_definition(tmp_path) -> None:
    path = tmp_path / "duplicate_named_allowed.rts"
    path.write_text(
        """Settings:
    AllowSameName: True

Sessions:
    rth: 09:30-16:00
    rth: 10:00-15:00

Strategy: S
    EntrySetup: C > 0
    ExitRule: False
""",
        encoding="utf-8",
    )
    config, notes = import_rts(path)
    assert config["sessions"] == {"rth": "10:00-15:00"}
    assert not any("AllowSameName: True" in note.message for note in notes)


def test_rts_named_session_duplicates_ignore_case_and_allow_replacement(tmp_path) -> None:
    path = tmp_path / "duplicate_named_case.rts"
    path.write_text(
        """Settings:
    AllowSameName: True

Sessions:
    RTH: 09:30-16:00
    rth: 10:00-15:00

Strategy: S
    EntrySetup: C > 0
    ExitRule: False
""",
        encoding="utf-8",
    )
    config, notes = import_rts(path)
    assert config["sessions"] == {"RTH": "10:00-15:00"}
    assert not any("Duplicate named session" in note.message for note in notes)

    path.write_text(path.read_text(encoding="utf-8").replace("AllowSameName: True", "AllowSameName: False"), encoding="utf-8")
    config, notes = import_rts(path)
    assert config["sessions"] == {"RTH": "09:30-16:00"}
    assert any("AllowSameName" in note.message for note in notes)


def test_native_symbol_and_quoted_list_prefixes():
    assert parse_named_session('A 08:00-09:30')[0].symbol == 'A'
    assert parse_named_session('$MON 08:00-09:30')[0].symbol == 'MON'
    assert parse_named_session('Fri-Mon "large cap" 08:00-09:30')[0] == SessionWindow(480,570,(4,5,6,0),None,'large cap')
