"""Unit tests for engine_options_schema module."""
import pytest
from photontest.app_services.services.engine_options_schema import (
    sanitize_engine_options,
    merge_engine_options,
    get_schema_defaults,
    get_ui_fields,
    explain_engine_options,
    normalize_engine_name,
    ENGINE_OPTIONS_SCHEMA,
    RESERVED_KEYS,
    EDITABLE_KEYS,
    DEFAULT_ENGINE,
    DEFAULT_ALLOCATOR_MODE,
)

class TestSanitizeEngineOptions:
    def test_empty_input_fills_defaults(self):
        clean, warnings, errors = sanitize_engine_options({})
        assert not errors
        assert clean["engine"] == DEFAULT_ENGINE
        assert clean["allocator_mode"] == DEFAULT_ALLOCATOR_MODE
        assert clean["shared_cash"] is True

    def test_unknown_key_errors(self):
        clean, warnings, errors = sanitize_engine_options({"unknown_key": 123})
        assert any("unknown_key" in e for e in errors)

    def test_unread_same_symbol_limit_is_rejected(self):
        clean, _warnings, errors = sanitize_engine_options({"max_same_symbol_limit": 2})
        assert "max_same_symbol_limit" not in clean
        assert any("Unknown engine option: 'max_same_symbol_limit'" in error for error in errors)

    def test_removed_parallel_backend_is_dropped(self):
        clean, _warnings, errors = sanitize_engine_options({"parallel_backend": "processes"})
        assert errors == []
        assert "parallel_backend" not in clean

    def test_data_contract_and_corporate_action_policy_are_validated(self):
        clean, _warnings, errors = sanitize_engine_options(
            {
                "corporate_action_policy": "separate_actions",
                "adjustment_policy": "unadjusted",
                "data_contract": {"membership_state": "known"},
            },
            fill_defaults=False,
        )
        assert errors == []
        assert clean["corporate_action_policy"] == "separate_actions"
        _, _, invalid = sanitize_engine_options(
            {"corporate_action_policy": "guess_from_column_name"},
            fill_defaults=False,
        )
        assert invalid

    def test_removed_allocator_spelling_is_an_error_naming_realtest(self):
        clean, warnings, errors = sanitize_engine_options({"allocator_mode": "realtest_like"})
        assert any("allocator_mode=realtest" in e for e in errors)
        assert clean.get("allocator_mode") != "realtest"

    def test_invalid_type_errors(self):
        clean, warnings, errors = sanitize_engine_options({"shared_cash": "yes"})
        assert any("shared_cash" in e and "bool" in e for e in errors)

    def test_negative_free_cash_is_optional_bool(self):
        clean, warnings, errors = sanitize_engine_options(
            {"allow_negative_free_cash": True}, fill_defaults=False
        )
        assert errors == []
        assert warnings == []
        assert clean == {"allow_negative_free_cash": True}

        defaults, _, default_errors = sanitize_engine_options({}, fill_defaults=True)
        assert default_errors == []
        assert "allow_negative_free_cash" not in defaults

    def test_invalid_enum_errors(self):
        clean, warnings, errors = sanitize_engine_options({"engine": "invalid_engine"})
        assert any("engine" in e and "invalid_engine" in e for e in errors)

    def test_legacy_engine_is_rejected_on_public_path(self):
        clean, warnings, errors = sanitize_engine_options({"engine": "portfolio_deprecated"}, fill_defaults=False)
        assert any("legacy-only" in e for e in errors)

    def test_legacy_engine_is_allowed_on_historical_path(self):
        clean, warnings, errors = sanitize_engine_options(
            {"engine": "portfolio_deprecated"},
            fill_defaults=False,
            allow_legacy_engine=True,
        )
        assert not errors
        assert clean["engine"] == "portfolio_deprecated"

    def test_valid_custom_values(self):
        opts = {"engine": "advanced_fast", "allocator_mode": "realtest", "shared_cash": False}
        clean, warnings, errors = sanitize_engine_options(opts)
        assert not errors
        assert clean["engine"] == "advanced_fast"
        assert clean["allocator_mode"] == "realtest"
        assert clean["shared_cash"] is False

    def test_helper_policy_and_strict_exception_keys_are_supported(self):
        clean, warnings, errors = sanitize_engine_options(
            {
                "use_library_data_block": True,
                "strict_exceptions": True,
            },
            fill_defaults=False,
        )

        assert not warnings and not errors
        assert clean == {"use_library_data_block": True, "strict_exceptions": True}
        _, _, errors = sanitize_engine_options({"with_realtest_helpers": True}, fill_defaults=False)
        assert any("removed with the legacy RealTest helpers" in error for error in errors)

    def test_excursion_tracking_is_a_canonical_opt_in_option(self):
        clean, warnings, errors = sanitize_engine_options(
            {"track_excursions": True}, fill_defaults=False,
        )
        assert errors == []
        assert warnings == []
        assert clean == {"track_excursions": True}
        assert ENGINE_OPTIONS_SCHEMA["track_excursions"].default is False

    def test_removed_engine_names_are_refused_not_normalized(self):
        """v1/legacy used to normalize onto the alias; since the 2026-07-30 removal that
        would silently reroute a request for a removed engine, so validation refuses."""
        for name in ("v1", "legacy"):
            clean, warnings, errors = sanitize_engine_options(
                {"engine": name}, fill_defaults=False
            )
            assert any("removed" in e for e in errors), (name, errors)
            assert "engine" not in clean

        # The deprecated alias of the default engine still validates.
        clean, warnings, errors = sanitize_engine_options(
            {"engine": "advanced_fast"}, fill_defaults=False
        )
        assert not errors
        assert clean["engine"] == "advanced_fast"

    def test_symbols_include_must_be_list_of_strings(self):
        clean, warnings, errors = sanitize_engine_options({"symbols_include": ["AAPL", "MSFT"]}, fill_defaults=False)
        assert not errors
        assert clean["symbols_include"] == ["AAPL", "MSFT"]
        clean, warnings, errors = sanitize_engine_options({"symbols_include": [1, 2]}, fill_defaults=False)
        assert any("list of strings" in e for e in errors)

    def test_flexdata_universe_keys_supported(self):
        clean, warnings, errors = sanitize_engine_options({"flexdata_universe": "sp500"}, fill_defaults=False)
        assert not errors
        assert clean["flexdata_universe"] == "sp500"
        clean, warnings, errors = sanitize_engine_options({"flexdata_universe": {"kind": "index", "index": "GSPC.INDX"}}, fill_defaults=False)
        assert not errors
        assert isinstance(clean["flexdata_universe"], dict)

    def test_flexdata_universe_mutual_exclusion(self):
        clean, warnings, errors = sanitize_engine_options(
            {"flexdata_universe": "sp500", "flexdata_universe_kwargs": {"top": 50}},
            fill_defaults=False,
        )
        assert errors
        assert any("flexdata_universe" in e for e in errors)

    def test_flexdata_kwargs_type(self):
        clean, warnings, errors = sanitize_engine_options({"flexdata_kwargs": {"sync": False}}, fill_defaults=False)
        assert not errors
        assert clean["flexdata_kwargs"]["sync"] is False
        clean, warnings, errors = sanitize_engine_options({"flexdata_kwargs": "nope"}, fill_defaults=False)
        assert errors

    def test_reserved_keys_stripped(self):
        opts = {"use_portfolio_config": True, "portfolio_config_json": '{}'}
        clean, warnings, errors = sanitize_engine_options(opts, strip_reserved=True)
        assert "use_portfolio_config" not in clean
        assert "portfolio_config_json" not in clean

    def test_reserved_keys_kept_when_requested(self):
        opts = {"use_portfolio_config": True}
        clean, warnings, errors = sanitize_engine_options(opts, strip_reserved=False)
        assert "use_portfolio_config" in clean

    def test_no_defaults_when_disabled(self):
        clean, warnings, errors = sanitize_engine_options({}, fill_defaults=False)
        assert not errors
        assert len(clean) == 0

class TestMergeEngineOptions:
    def test_override_wins(self):
        base = {"engine": "advanced_fast", "shared_cash": True}
        override = {"shared_cash": False}
        result = merge_engine_options(base, override)
        assert result["engine"] == "advanced_fast"
        assert result["shared_cash"] is False

    def test_none_inputs(self):
        assert merge_engine_options(None, None) == {}
        assert merge_engine_options({"a": 1}, None) == {"a": 1}
        assert merge_engine_options(None, {"b": 2}) == {"b": 2}

class TestSchemaHelpers:
    def test_normalize_engine_name_empty_string_uses_default(self):
        assert normalize_engine_name("") == DEFAULT_ENGINE
        assert normalize_engine_name(None) == DEFAULT_ENGINE
        import pytest as _pytest
        with _pytest.raises(ValueError, match="removed"):
            normalize_engine_name(" V1 ")

    def test_normalize_engine_name_keeps_legacy_value_only_for_compat_callers(self):
        assert normalize_engine_name("portfolio_deprecated") == "portfolio_deprecated"
        assert normalize_engine_name("portfolio_deprecated", allow_legacy_engine=True) == "portfolio_deprecated"

    def test_get_schema_defaults(self):
        defaults = get_schema_defaults()
        assert "engine" in defaults
        assert "allocator_mode" in defaults
        assert "with_realtest_helpers" not in defaults and "use_legacy_helpers" not in defaults
        assert defaults["use_library_data_block"] is False
        assert defaults["strict_exceptions"] is False
        assert defaults["track_excursions"] is False
        # Reserved keys should not be in defaults
        assert "use_portfolio_config" not in defaults
        assert "portfolio_config_json" not in defaults

    def test_get_ui_fields(self):
        fields = get_ui_fields()
        assert len(fields) > 0
        # Check engine is dropdown
        engine_field = next((f for f in fields if f["key"] == "engine"), None)
        assert engine_field is not None
        assert engine_field["type"] == "dropdown"
        assert "advanced_fast" in engine_field["options"]
        assert "portfolio_deprecated" not in engine_field["options"]
        # Check shared_cash is toggle
        sc_field = next((f for f in fields if f["key"] == "shared_cash"), None)
        assert sc_field is not None
        assert sc_field["type"] == "toggle"
        excursion_field = next((f for f in fields if f["key"] == "track_excursions"), None)
        assert excursion_field is not None
        assert excursion_field["type"] == "toggle"

    def test_explain_engine_options(self):
        explanation = explain_engine_options({"allocator_mode": "realtest"})
        assert "allocator_mode" in explanation
        assert "realtest" in explanation
        assert "(custom)" in explanation  # non-default value

class TestSchemaConsistency:
    def test_reserved_vs_editable_disjoint(self):
        assert RESERVED_KEYS.isdisjoint(EDITABLE_KEYS)

    def test_all_keys_covered(self):
        all_keys = RESERVED_KEYS | EDITABLE_KEYS
        assert all_keys == set(ENGINE_OPTIONS_SCHEMA.keys())

    def test_enums_include_defaults(self):
        for key, spec in ENGINE_OPTIONS_SCHEMA.items():
            if spec.enum:
                assert spec.default in spec.enum or spec.default is None, \
                    f"Default for '{key}' not in its enum"

    def test_timeframe_contract_options_validate_together(self):
        clean, warnings, errors = sanitize_engine_options(
            {
                "timeframe": "1h",
                "market": "crypto",
                "bars_per_session": 24,
                "trading_days_per_year": 365,
                "time_index_guard": "strict",
            },
            fill_defaults=False,
        )
        assert warnings == []
        assert errors == []
        assert clean["bars_per_session"] == 24

    def test_custom_timeframe_requires_explicit_session_size(self):
        _, _, errors = sanitize_engine_options(
            {"timeframe": "17m", "market": "custom"},
            fill_defaults=False,
        )
        assert any("explicit bars_per_session" in error for error in errors)

    def test_timeframe_contract_positive_integers_fail_closed(self):
        for key in ("bars_per_session", "trading_days_per_year"):
            _, _, errors = sanitize_engine_options({key: 0}, fill_defaults=False)
            assert any(f"'{key}' must be an integer > 0" in error for error in errors)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("max_workers", 0),
            ("max_workers", True),
            ("max_workers", False),
            ("max_workers", -1),
            ("max_workers", 1.5),
            ("setup_memory_fraction", 2),
            ("setup_memory_fraction", -0.5),
            ("setup_memory_fraction", 0),
            ("setup_memory_fraction", True),
            ("setup_memory_fraction", False),
            ("setup_memory_fraction", "0.5"),
        ],
    )
    def test_setup_options_invalid_values_fail_across_validation_paths(self, key, value):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.engine.options import validate_photon_options
        from photontest.engine.setup_scheduler import setup_options

        with pytest.raises((TypeError, ValueError)):
            setup_options({key: value})
        with pytest.raises((TypeError, ValueError)):
            validate_photon_options({key: value})

        _clean, _warnings, errors = sanitize_engine_options(
            {key: value}, fill_defaults=False
        )
        assert errors, (key, value)

        config = PortfolioConfig(
            name="SetupOptionsValidation",
            strategies=[StrategyConfig(name="S1")],
            engine_options={key: value},
        )
        result = validate_portfolio_config(config)
        assert result["valid"] is False
        assert any("engine_options" in error for error in result["errors"])

    def test_setup_memory_fraction_accepts_integer_one_across_validation_paths(self):
        from photontest.app_services.adapters.photontest_adapter import validate_portfolio_config
        from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
        from photontest.engine.options import validate_photon_options
        from photontest.engine.setup_scheduler import setup_options

        clean, warnings, errors = sanitize_engine_options(
            {"setup_memory_fraction": 1}, fill_defaults=False
        )
        assert errors == []
        assert warnings == []
        assert clean == {"setup_memory_fraction": 1}
        assert setup_options(clean) == (True, None, 1.0)
        assert validate_photon_options(clean)["setup_memory_fraction"] == 1

        config = PortfolioConfig(
            name="SetupOptionsValidation",
            strategies=[StrategyConfig(name="S1")],
            engine_options={"setup_memory_fraction": 1},
        )
        result = validate_portfolio_config(config)
        assert result["valid"] is True
        assert result["errors"] == []
