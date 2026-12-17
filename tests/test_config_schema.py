from __future__ import annotations

import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.config_schema import (
    LEGACY_PORTFOLIO_SCHEMA_VERSION,
    PORTFOLIO_SCHEMA_VERSION,
    _PORTFOLIO_KEYS,
    _STRATEGY_KEYS,
    ConfigNote,
    parse_numeric,
    upgrade_legacy_portfolio,
    validate_portfolio_dict,
)
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.engine.run import coerce_strategies


def test_config_note_fields() -> None:
    n = ConfigNote(
        level="warning",
        path="S.entry_setup",
        message="m",
        original="x",
        source="validation",
    )
    assert n.level == "warning"
    assert n.path == "S.entry_setup"
    assert n.message == "m"
    assert n.original == "x"
    assert n.source == "validation"


def test_parse_numeric_int_float_str() -> None:
    assert parse_numeric("42") == 42
    assert parse_numeric("3.5") == 3.5
    assert parse_numeric("  10.0  ") == 10
    assert parse_numeric("") == ""
    assert parse_numeric("abc") == "abc"


def test_portfolio_schema_accepts_current_and_unversioned_legacy() -> None:
    base = {
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "C > 0", "exit_rule": "C < 0"}],
    }
    _, legacy_notes = validate_portfolio_dict(base, strict=True, source="json")
    _, current_notes = validate_portfolio_dict(
        {**base, "schema_version": PORTFOLIO_SCHEMA_VERSION},
        strict=True,
        source="json",
    )

    assert not [note for note in legacy_notes if note.level == "error"]
    assert not [note for note in current_notes if note.level == "error"]


@pytest.mark.parametrize("version", [None, LEGACY_PORTFOLIO_SCHEMA_VERSION])
def test_legacy_persisted_net_cap_requires_explicit_v2_migration(version: str | None) -> None:
    payload = {
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
        "engine_options": {"max_net_exposure": 0.5},
    }
    if version is not None:
        payload["schema_version"] = version

    _, notes = validate_portfolio_dict(payload, strict=True, source="json")

    assert any(
        note.level == "error" and "ambiguous signed meaning" in note.message
        for note in notes
    )


def test_v2_signed_net_bounds_validate_without_legacy_migration_error() -> None:
    payload = {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
        "engine_options": {"min_net_exposure": -0.5, "max_net_exposure": 0.5},
    }

    _, notes = validate_portfolio_dict(payload, strict=True, source="json")

    assert not [note for note in notes if note.level == "error"]


def test_portfolio_schema_rejects_unknown_future_version() -> None:
    _, notes = validate_portfolio_dict(
        {
            "schema_version": "photontest.portfolio.v999",
            "name": "P",
            "strategies": [
                {"name": "S", "entry_setup": "C > 0", "exit_rule": "C < 0"}
            ],
        },
        source="json",
    )

    errors = [note for note in notes if note.level == "error"]
    assert len(errors) == 1
    assert errors[0].path == "schema_version"
    assert "Unsupported portfolio schema version" in errors[0].message


def test_validate_minimal_ok() -> None:
    d = {
        "name": "P",
        "strategies": [
            {"name": "S", "entry_setup": "C>1", "exit_rule": "C<1"},
        ],
    }
    out, notes = validate_portfolio_dict(d, source="json")
    assert out["name"] == "P"
    assert len(out["strategies"]) == 1
    assert not any(n.level == "error" for n in notes)


def test_validate_unknown_top_key_warns_not_strict() -> None:
    d = {
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
        "typo_field": 1,
    }
    _, notes = validate_portfolio_dict(d, strict=False, source="json")
    w = [n for n in notes if "unknown" in n.message.lower() and "typo_field" in n.message]
    assert len(w) == 1
    assert w[0].level == "warning"


def test_validate_unknown_top_key_strict_errors() -> None:
    d = {
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
        "typo_field": 1,
    }
    _, notes = validate_portfolio_dict(d, strict=True, source="json")
    assert any(n.level == "error" and "typo_field" in n.message for n in notes)


def test_validate_unknown_strategy_key() -> None:
    d = {
        "name": "P",
        "strategies": [
            {"name": "S", "entry_setup": "1", "exit_rule": "0", "bad_key": 1},
        ],
    }
    _, notes = validate_portfolio_dict(d, strict=False, source="json")
    assert any("bad_key" in n.message for n in notes)


def test_unknown_key_error_suggests_nearest_supported_key() -> None:
    d = {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "max_postions": 2,
            }
        ],
    }
    _, notes = validate_portfolio_dict(d, strict=True, source="json")
    assert any("did you mean 'max_positions'" in note.message for note in notes)


def test_versioned_model_construction_cannot_silently_drop_unknown_key() -> None:
    payload = {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "max_postions": 2,
            }
        ],
    }
    with pytest.raises(ValueError, match="max_positions"):
        PortfolioConfig.from_dict(payload)


def test_declared_config_keys_match_serializable_models() -> None:
    strategy_fields = {
        name for name in StrategyConfig.__dataclass_fields__ if not name.startswith("_")
    }
    portfolio_fields = {
        name for name in PortfolioConfig.__dataclass_fields__ if not name.startswith("_")
    } | {"schema_version"}
    assert strategy_fields == set(_STRATEGY_KEYS)
    assert portfolio_fields == set(_PORTFOLIO_KEYS)


def test_data_definitions_round_trip_and_normalize_clock() -> None:
    payload = {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "Signal", "exit_rule": "0"}],
        "data_definitions": {
            "Signal": {"expression": "C > 0", "bar_size": "Hourly"},
        },
    }

    config = PortfolioConfig.from_dict(payload)

    assert config.data_definitions == {
        "Signal": {"expression": "C > 0", "bar_size": "1h"},
    }
    assert PortfolioConfig.from_dict(config.to_dict()).data_definitions == config.data_definitions


def test_data_definitions_validation_rejects_missing_clock() -> None:
    payload = {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "Signal", "exit_rule": "0"}],
        "data_definitions": {"Signal": {"expression": "C > 0"}},
    }

    _normalized, notes = validate_portfolio_dict(payload, strict=True, source="test")

    assert any(
        note.path == "data_definitions"
        and "bar_size" in note.message
        and note.level == "error"
        for note in notes
    )


def test_formerly_dropped_strategy_fields_round_trip_and_build() -> None:
    from photontest.app_services.adapters.photontest_adapter import (
        build_advanced_strategy_from_config,
    )

    strategy = StrategyConfig(
        name="S",
        entry_setup="C > 0",
        exit_rule="bars_held >= 2",
        setup_skip="NetExp > 1",
        max_setups=3,
        max_per_turn=2,
        entry_time="next_open",
        strategy_score=4.0,
        reduce=True,
        commission="Shares * 0.01",
        commission_fixed=1.5,
        group="g",
    )
    restored = PortfolioConfig.from_dict(
        PortfolioConfig(name="P", strategies=[strategy]).to_dict()
    ).strategies[0]
    built = build_advanced_strategy_from_config(restored)

    assert restored.to_dict() == strategy.to_dict()
    for field in (
        "setup_skip",
        "max_setups",
        "max_per_turn",
        "entry_time",
        "strategy_score",
        "reduce",
        "commission",
        "commission_fixed",
    ):
        assert getattr(built, field) == getattr(strategy, field)
    assert built.group == "g"


def test_daily_setup_round_trip_and_adapter_transport() -> None:
    from photontest.app_services.adapters.photontest_adapter import (
        build_advanced_strategy_from_config,
    )

    strategy = StrategyConfig(
        name="DailyGate",
        entry_setup="C > 0",
        exit_rule="False",
        daily_setup="V > 100",
    )
    restored = PortfolioConfig.from_dict(
        PortfolioConfig(name="P", strategies=[strategy]).to_dict()
    ).strategies[0]
    assert restored.daily_setup == "V > 100"
    assert restored.to_dict()["daily_setup"] == "V > 100"
    assert build_advanced_strategy_from_config(restored).daily_setup == "V > 100"


def test_legacy_upgrade_has_exact_alias_default_and_version_report() -> None:
    legacy = {
        "name": "P",
        "initialCapital": 50_000,
        "strategies": [
            {
                "name": "S",
                "entrySetup": "C > 0",
                "exitRule": "bars_held >= 2",
                "maxPositions": 2,
            }
        ],
    }
    result = upgrade_legacy_portfolio(legacy)

    assert result.can_save
    assert legacy["initialCapital"] == 50_000
    assert [
        (change.action, change.path) for change in result.changes
    ] == [
        ("alias", "initial_capital"),
        ("alias", "strategies[0].entry_setup"),
        ("alias", "strategies[0].exit_rule"),
        ("alias", "strategies[0].max_positions"),
        ("default", "description"),
        ("default", "account_model"),
        ("default", "data_source"),
        ("version", "schema_version"),
    ]
    assert result.upgraded["schema_version"] == PORTFOLIO_SCHEMA_VERSION


def test_legacy_upgrade_refuses_conflicting_alias_without_inventing_rules() -> None:
    legacy = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "entrySetup": "C > 0",
                "entry_setup": "C < 0",
            }
        ],
    }
    result = upgrade_legacy_portfolio(legacy)
    assert not result.can_save
    assert result.upgraded["strategies"][0].get("exit_rule") is None
    assert any("choose one value explicitly" in note.message for note in result.notes)
    assert any("exit_rule" in note.path for note in result.notes if note.level == "error")


def test_validate_missing_name_error() -> None:
    d = {"strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}]}
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" and "name" in n.message.lower() for n in notes)


def test_validate_missing_strategies_error() -> None:
    d = {"name": "P"}
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" for n in notes)


def test_validate_dsl_requires_entry_exit() -> None:
    d = {"name": "P", "strategies": [{"name": "S", "entry_setup": "", "exit_rule": "0"}]}
    _, notes = validate_portfolio_dict(d, source="json")
    assert any("entry_setup" in n.message and n.level == "error" for n in notes)
    d2 = {"name": "P", "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "  "}]}
    _, notes2 = validate_portfolio_dict(d2, source="json")
    assert any("exit_rule" in n.message and n.level == "error" for n in notes2)


def test_validate_python_requires_registered_strategy_id() -> None:
    d = {
        "name": "P",
        "strategies": [
            {"name": "Py", "strategy_type": "python", "entry_setup": "1", "exit_rule": "0"},
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any("python_strategy_id" in n.message and n.level == "error" for n in notes)


def test_coerce_initial_capital_max_positions_quantity() -> None:
    d = {
        "name": "P",
        "initial_capital": "100000",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "max_positions": "4",
                "quantity": "0.15",
            },
        ],
    }
    out, _ = validate_portfolio_dict(d, source="json")
    assert out["initial_capital"] == 100000.0
    assert out["strategies"][0]["max_positions"] == 4
    assert out["strategies"][0]["quantity"] == pytest.approx(0.15)


def test_negative_max_positions_errors() -> None:
    d = {
        "name": "P",
        "strategies": [
            {"name": "S", "entry_setup": "1", "exit_rule": "0", "max_positions": -1},
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" and "max_positions" in n.message for n in notes)


def test_quantity_percent_must_be_positive() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "qty_type": "percent",
                "quantity": -0.1,
            },
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" and "quantity" in n.message.lower() for n in notes)


def test_quantity_fraction_must_be_positive() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "qty_type": "fraction",
                "quantity": 0,
            },
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" for n in notes)


def test_explicit_indicators_deprecation_note() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "indicators": ["ma"],
            },
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "deprecation" and "indicators" in n.message.lower() for n in notes)


def test_empty_indicators_no_deprecation_note() -> None:
    d = {"name": "P", "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0", "indicators": []}]}
    _, notes = validate_portfolio_dict(d, source="json")
    assert not any(n.level == "deprecation" for n in notes)


def test_nonempty_indicators_deprecation_note() -> None:
    d = {"name": "P", "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0", "indicators": ["ma"]}]}
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "deprecation" and "indicators" in n.message for n in notes)


def test_validate_groups_valid() -> None:
    d = {"name": "P", "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
         "groups": [{"id": "G", "members": ["S"], "max_same_symbol": 1}]}
    _, notes = validate_portfolio_dict(d, source="json")
    assert not any(n.level == "error" and "groups" in n.path for n in notes)


def test_validate_group_category_cap_accepts_zero_and_rejects_fractional() -> None:
    base = {
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
    }
    _, zero_notes = validate_portfolio_dict(
        {**base, "groups": [{"id": "G", "members": ["S"], "max_same_category": 0}]},
        source="json",
    )
    assert not any(note.level == "error" for note in zero_notes)

    _, bad_notes = validate_portfolio_dict(
        {**base, "groups": [{"id": "G", "members": ["S"], "max_same_category": 1.5}]},
        source="json",
    )
    assert any(
        note.level == "error" and note.path.endswith("max_same_category")
        for note in bad_notes
    )

def test_validate_groups_missing_id() -> None:
    d = {"name": "P", "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
         "groups": [{"members": ["S"]}]}
    _, notes = validate_portfolio_dict(d, source="json")
    assert any("missing" in n.message.lower() and "groups" in n.path for n in notes)

def test_validate_groups_normalizes_name_to_id() -> None:
    d = {"name": "P", "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
         "groups": [{"name": "G", "members": ["S"]}]}
    out, _ = validate_portfolio_dict(d, source="json")
    assert out["groups"][0].get("id") == "G"

def test_validate_groups_bad_members() -> None:
    d = {"name": "P", "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0"}],
         "groups": [{"id": "G", "members": "not_a_list"}]}
    _, notes = validate_portfolio_dict(d, source="json")
    assert any("members" in n.message.lower() and "groups" in n.path for n in notes)


def test_does_not_mutate_input() -> None:
    d = {
        "name": "P",
        "strategies": [{"name": "S", "entry_setup": "1", "exit_rule": "0", "max_positions": "3"}],
    }
    d0 = {**d, "strategies": [{**d["strategies"][0]}]}
    validate_portfolio_dict(d0, source="json")
    assert d0["strategies"][0]["max_positions"] == "3"


def test_validate_selector_ref_normalizes_shared_selector_contract() -> None:
    d = {
        "name": "P",
        "selectors": {
            "open_gappers": {
                "freeze_time": "09:35",
                "score": "overnight_gap_pct",
                "top_n": "20",
            }
        },
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "selector_ref": "open_gappers",
            }
        ],
    }
    out, notes = validate_portfolio_dict(d, source="json")
    assert not any(n.level == "error" for n in notes)
    assert out["selectors"]["open_gappers"]["top_n"] == 20
    assert out["selectors"]["open_gappers"]["partial_input_policy"] == "exclude_symbol_with_artifact"
    contract = out["strategies"][0]["_selector_contract"]
    assert contract["scope_kind"] == "shared"
    assert contract["scope_id"] == "shared::open_gappers"
    assert contract["selector_ref"] == "open_gappers"


def test_validate_inline_selector_normalizes_strategy_local_contract() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "OpenShock",
                "entry_setup": "1",
                "exit_rule": "0",
                "selector": {
                    "freeze_time": "09:45",
                    "score": "open_15m_return",
                    "top_n": 10,
                    "eligible": "same_clock_rvol_15m > 2",
                },
            }
        ],
    }
    out, notes = validate_portfolio_dict(d, source="json")
    assert not any(n.level == "error" for n in notes)
    contract = out["strategies"][0]["_selector_contract"]
    assert contract["scope_kind"] == "strategy_local"
    assert contract["scope_id"] == "strategy::openshock__0"
    assert out["strategies"][0]["selector"]["partial_input_policy"] == "exclude_symbol_with_artifact"


def test_validate_selector_ref_requires_known_shared_selector() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "selector_ref": "missing",
            }
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" and "selector_ref" in n.path for n in notes)


def test_validate_selector_rejects_shared_scope_collisions() -> None:
    d = {
        "name": "P",
        "selectors": {
            "Open Gappers": {
                "freeze_time": "09:35",
                "score": "gap",
                "top_n": 5,
            },
            "Open-Gappers": {
                "freeze_time": "09:45",
                "score": "ret",
                "top_n": 3,
            },
        },
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
            }
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" and "scope collision" in n.message for n in notes)


def test_validate_selector_disallows_inline_and_ref_together() -> None:
    d = {
        "name": "P",
        "selectors": {
            "shared": {
                "freeze_time": "09:35",
                "score": "gap",
                "top_n": 5,
            }
        },
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "selector_ref": "shared",
                "selector": {
                    "freeze_time": "09:45",
                    "score": "ret",
                    "top_n": 3,
                },
            }
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" and n.path.endswith(".selector") for n in notes)


def test_validate_selector_rejects_invalid_partial_input_policy() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "side": "long",
                "entry_setup": "1",
                "exit_rule": "0",
                "selector": {
                    "freeze_time": "09:45",
                    "score": "ret",
                    "top_n": 3,
                    "partial_input_policy": "fail_closed_strategy",
                },
            }
        ],
    }
    _, notes = validate_portfolio_dict(d, source="json")
    assert any(n.level == "error" and n.path.endswith(".partial_input_policy") for n in notes)


def test_validated_selector_contract_survives_advanced_strategy_init() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "side": "long",
                "entry_setup": "1",
                "exit_rule": "0",
                "selector": {
                    "freeze_time": "09:45",
                    "score": "ret",
                    "top_n": 3,
                },
            }
        ],
    }
    out, notes = validate_portfolio_dict(d, source="json")
    assert not any(n.level == "error" for n in notes)
    strat = AdvancedStrategy(**out["strategies"][0])
    assert strat._selector_contract is not None
    assert strat._selector_contract["scope_kind"] == "strategy_local"


def test_validate_portfolio_without_selectors_remains_unchanged() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
            }
        ],
    }
    out, notes = validate_portfolio_dict(d, source="json")
    assert not any(n.level == "error" for n in notes)
    assert "selectors" not in out
    assert "_normalized_selectors" not in out
    assert "_selector_contract" not in out["strategies"][0]


def test_validated_selector_contract_survives_strategy_coercion() -> None:
    d = {
        "name": "P",
        "strategies": [
            {
                "name": "S",
                "side": "long",
                "entry_setup": "1",
                "exit_rule": "0",
                "selector": {
                    "freeze_time": "09:45",
                    "score": "ret",
                    "top_n": 3,
                },
            }
        ],
    }
    out, notes = validate_portfolio_dict(d, source="json")
    assert not any(n.level == "error" for n in notes)
    strategies, is_multi = coerce_strategies(out["strategies"])
    assert is_multi is False
    assert len(strategies) == 1
    assert strategies[0]._selector_contract is not None
    assert strategies[0]._selector_contract["scope_id"] == "strategy::s__0"



def test_absent_new_clock_fields_do_not_change_saved_payload_or_positional_api():
    from inspect import signature, Parameter
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    strategy = StrategyConfig("plain")
    assert "daily_setup" not in strategy.to_dict()
    portfolio = PortfolioConfig("plain", strategies=[strategy])
    assert "data_definitions" not in portfolio.to_dict()
    assert signature(StrategyConfig).parameters["daily_setup"].kind is Parameter.KEYWORD_ONLY
    assert signature(PortfolioConfig).parameters["data_definitions"].kind is Parameter.KEYWORD_ONLY
