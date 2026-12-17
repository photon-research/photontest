from __future__ import annotations

import pytest

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.engine_options_schema import sanitize_engine_options
from photontest.app_services.services.run_spec_builder import build_effective_engine_options
from photontest.config_schema import validate_portfolio_dict
from photontest.pts_parser import parse_pts
from photontest.pts_writer import write_pts
from photontest.realtest_source_models import (
    RealTestSourceModel,
    normalize_include_lists,
)
from photontest.rts_import import import_rts
from photontest.reconciliation_manifest import build_run_input_manifest


def _strategy() -> dict[str, str]:
    return {"name": "S", "entry_setup": "C > 0", "exit_rule": "False"}


def test_include_list_normalizer_preserves_symbols_and_rejects_ambiguous_membership() -> None:
    normalized, errors = normalize_include_lists({" Bench ": [" QQQ ", "SPY"]})
    assert errors == []
    assert normalized == {"Bench": ["QQQ", "SPY"]}

    for raw, fragment in (
        ({"bench": []}, "non-empty"),
        ({"bench": ["QQQ", "qqq"]}, "duplicates symbol"),
        ({"Bench": ["QQQ"], "bench": ["SPY"]}, "case-insensitive"),
        ({"bench": "QQQ"}, "list of symbols"),
    ):
        normalized, errors = normalize_include_lists(raw)
        assert normalized is None
        assert any(fragment in message for message in errors)


def test_portfolio_and_engine_options_preserve_include_lists() -> None:
    config = PortfolioConfig(
        name="P",
        include_lists={"bench": ["QQQ", "SPY"]},
        strategies=[StrategyConfig(name="S")],
    )
    payload = config.to_dict()
    assert payload["include_lists"] == {"bench": ["QQQ", "SPY"]}
    restored = PortfolioConfig.from_dict(payload)
    assert restored.include_lists == config.include_lists

    clean, _warnings, errors = sanitize_engine_options(
        {"include_lists": {"bench": ["QQQ"]}}, fill_defaults=False
    )
    assert errors == []
    assert clean["include_lists"] == {"bench": ["QQQ"]}
    effective, _warnings, errors = build_effective_engine_options(config)
    assert errors == []
    assert effective["include_lists"] == {"bench": ["QQQ", "SPY"]}


def test_config_schema_requires_membership_for_quoted_session_list() -> None:
    payload = {
        "name": "P",
        "sessions": {"rth": '"bench" 09:30-16:00'},
        "strategies": [_strategy()],
    }
    _normalized, notes = validate_portfolio_dict(payload, strict=True, source="test")
    assert any(
        note.level == "error"
        and note.path == "sessions.rth"
        and "include list" in note.message
        for note in notes
    )

    payload["include_lists"] = {"bench": ["QQQ"]}
    normalized, notes = validate_portfolio_dict(payload, strict=True, source="test")
    assert not [note for note in notes if note.level == "error"]
    assert normalized["include_lists"] == {"bench": ["QQQ"]}


def test_pts_include_lists_round_trip() -> None:
    text = """Portfolio: P
IncludeLists:
    bench: QQQ, SPY
Sessions:
    rth: \"bench\" 09:30-16:00

Strategy: S
    EntrySetup: C > 0
    ExitRule: False
"""
    parsed, notes = parse_pts(text)
    assert not [note for note in notes if note.level == "error"]
    assert parsed["include_lists"] == {"bench": ["QQQ", "SPY"]}
    restored, restored_notes = parse_pts(write_pts(parsed))
    assert not [note for note in restored_notes if note.level == "error"]
    assert restored["include_lists"] == parsed["include_lists"]


def test_rts_static_tagged_include_lists_are_imported(tmp_path) -> None:
    path = tmp_path / "static_include_list.rts"
    path.write_text(
        """Import:
    IncludeList: QQQ {\"bench\"}
    IncludeList: SPY, IWM {\"bench\"}

Sessions:
    rth: \"bench\" 09:30-16:00

Strategy: S
    Session: rth
    EntrySetup: C > 0
    ExitRule: False
""",
        encoding="utf-8",
    )
    config, notes = import_rts(path)
    assert config["include_lists"] == {"bench": ["QQQ", "SPY", "IWM"]}
    assert not any(
        note.level == "error" and note.path == "_portfolio.import.IncludeList"
        for note in notes
    )


@pytest.mark.parametrize("raw", [
    "&MyWatchlist {\"bench\"}",
    ".Nasdaq 100 {\"bench\"}",
])
def test_rts_tagged_provider_include_lists_fail_at_source(tmp_path, raw: str) -> None:
    path = tmp_path / "dynamic_include_list.rts"
    path.write_text(
        f"""Import:\n    IncludeList: {raw}\n\nStrategy: S\n    EntrySetup: C > 0\n    ExitRule: False\n""",
        encoding="utf-8",
    )
    _config, notes = import_rts(path)
    assert any(
        note.level == "error"
        and note.path == "_portfolio.import.IncludeList"
        and "explicit symbol mapping" in note.message
        for note in notes
    )


def test_source_model_round_trip_preserves_include_lists() -> None:
    model = RealTestSourceModel(include_lists={"bench": ["QQQ"]})
    assert RealTestSourceModel.from_dict(model.to_dict()) == model


def test_include_list_membership_changes_run_manifest_identity() -> None:
    identity = {
        "provider": "csv",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 1,
        "symbols": ["QQQ"],
        "coverage": {"first": "2020-01-01", "last": "2020-01-01"},
    }
    common = dict(
        manifest_id="run",
        engine="photon",
        requested_start_date="2020-01-01",
        requested_end_date="2020-01-01",
        loaded_data_identity=identity,
    )
    left = build_run_input_manifest(**common, include_lists={"bench": ["QQQ"]})
    right = build_run_input_manifest(**common, include_lists={"bench": ["SPY"]})
    assert left["include_lists"] == {"bench": ["QQQ"]}
    assert left["manifest_sha256"] != right["manifest_sha256"]
