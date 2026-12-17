"""Tests for photontest.app_services.services.run_spec_builder."""
import json
import pytest
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.run_spec_builder import (
    build_effective_engine_options,
    build_run_spec_from_portfolio,
    build_sweep_run_specs,
    clone_run_spec_for_rerun,
    MAX_PORTFOLIO_CONFIG_INLINE_BYTES,
)


def make_portfolio(name: str = "TestPortfolio", engine_options: dict = None) -> PortfolioConfig:
    """Create a minimal test portfolio."""
    return PortfolioConfig(
        name=name,
        description="Test",
        strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
        data_source="demo_etf",
        start_date="2020-01-01",
        end_date="2024-01-01",
        initial_capital=100000.0,
        engine_options=engine_options or {},
    )


class TestBuildEffectiveEngineOptions:
    """Tests for build_effective_engine_options."""

    def test_imported_execution_options_reach_managed_run_unchanged(self):
        options = {
            "stats_groups": {"Book": {"strategies": ["S1"], "max_entries": "Max(0,2-PosCount)"}},
            "use_combined_equity": True,
            "fill_price_round_step": 0.0,
            "asset_class": "crypto_linear_perp",
        }
        spec, _, errors = build_run_spec_from_portfolio(make_portfolio(engine_options=options))
        assert not errors
        for key, value in options.items():
            assert spec.engine_options[key] == value
    
    def test_empty_portfolio_defaults(self):
        """Empty portfolio options should get schema defaults."""
        config = make_portfolio()
        effective, warnings, errors = build_effective_engine_options(config)
        
        assert not errors
        assert effective["engine"] == "photon"
        assert effective["use_portfolio_config"] is True
        assert "portfolio_config_json" in effective
    
    def test_portfolio_defaults_preserved(self):
        """Portfolio-level options should be preserved."""
        config = make_portfolio(engine_options={"allocator_mode": "realtest", "shared_cash": False})
        effective, warnings, errors = build_effective_engine_options(config)
        
        assert not errors
        assert effective["allocator_mode"] == "realtest"
        assert effective["shared_cash"] is False

    def test_portfolio_data_definitions_are_carried_into_managed_options(self):
        config = make_portfolio()
        config.data_definitions = {
            "Signal": {"expression": "C > 0", "bar_size": "1h"},
        }

        effective, _warnings, errors = build_effective_engine_options(config)

        assert not errors
        assert effective["data_definitions"] == config.data_definitions

    def test_hidden_portfolio_defaults_preserved(self):
        """Hidden (non-UI) portfolio options should be preserved and included in effective options."""
        config = make_portfolio(engine_options={"shared_indicators": False, "tweq_enabled": False})
        effective, warnings, errors = build_effective_engine_options(config)
        
        assert not errors
        assert effective["shared_indicators"] is False
        assert effective["tweq_enabled"] is False
    
    def test_run_overrides_win(self):
        """Per-run overrides should win over portfolio defaults."""
        config = make_portfolio(engine_options={"allocator_mode": "realtest"})
        overrides = {"allocator_mode": "fast", "shared_cash": False}
        effective, warnings, errors = build_effective_engine_options(config, run_overrides=overrides)
        
        assert not errors
        assert effective["allocator_mode"] == "fast"  # override wins
        assert effective["shared_cash"] is False
    
    def test_extra_options_merged(self):
        """Extra options should be merged."""
        config = make_portfolio(engine_options={"allocator_mode": "fast"})
        extra = {"price_on_market": "close"}
        effective, warnings, errors = build_effective_engine_options(config, extra_options=extra)
        
        assert not errors
        assert effective.get("price_on_market") == "close"
    
    def test_portfolio_config_json_snapshot(self):
        """portfolio_config_json should be a valid JSON snapshot of the config."""
        config = make_portfolio(name="SnapshotTest")
        effective, _, errors = build_effective_engine_options(config)
        
        assert not errors
        snapshot_json = effective["portfolio_config_json"]
        snapshot = json.loads(snapshot_json)
        assert snapshot["name"] == "SnapshotTest"
        assert len(snapshot["strategies"]) == 1
    
    def test_invalid_option_returns_error(self):
        """Invalid options should return errors."""
        config = make_portfolio()
        overrides = {"invalid_key": "value"}
        effective, warnings, errors = build_effective_engine_options(config, run_overrides=overrides)
        
        assert len(errors) == 1
        assert "invalid_key" in errors[0]
    
    def test_removed_allocator_spelling_is_an_error(self):
        """The old realtest_like* spellings are an error that names 'realtest'."""
        config = make_portfolio(engine_options={"allocator_mode": "realtest_like_v2"})
        effective, warnings, errors = build_effective_engine_options(config)

        assert any("allocator_mode=realtest" in e for e in errors)

    def test_explicit_legacy_engine_is_preserved_for_historical_portfolios(self):
        """Historical saved portfolios can still build runnable specs explicitly."""
        config = make_portfolio(engine_options={"engine": "portfolio_deprecated"})
        effective, warnings, errors = build_effective_engine_options(config)

        assert not errors
        assert effective["engine"] == "portfolio_deprecated"

    def test_missing_engine_does_not_enter_legacy_path(self):
        """Unversioned configs without an engine key keep the current Photon default."""
        config = make_portfolio(engine_options={"allocator_mode": "fast"})
        effective, warnings, errors = build_effective_engine_options(config)

        assert not errors
        assert effective["engine"] == "photon"


class TestBuildRunSpecFromPortfolio:
    """Tests for build_run_spec_from_portfolio."""
    
    def test_basic_spec_creation(self):
        """Basic spec should be created with portfolio values."""
        config = make_portfolio(name="MyPortfolio")
        spec, warnings, errors = build_run_spec_from_portfolio(config)
        
        assert not errors
        assert spec.portfolio_name == "MyPortfolio"
        assert spec.data_source == "demo_etf"
        assert spec.start_date == "2020-01-01"
        assert spec.end_date == "2024-01-01"
        assert spec.initial_capital == 100000.0
        assert spec.engine_options["use_portfolio_config"] is True
    
    def test_date_overrides(self):
        """Date overrides should be applied."""
        config = make_portfolio()
        spec, _, errors = build_run_spec_from_portfolio(
            config,
            start_date_override="2022-01-01",
            end_date_override="2023-01-01",
        )
        
        assert not errors
        assert spec.start_date == "2022-01-01"
        assert spec.end_date == "2023-01-01"
    
    def test_capital_override(self):
        """Initial capital override should be applied."""
        config = make_portfolio()
        spec, _, errors = build_run_spec_from_portfolio(
            config,
            initial_capital_override=50000.0,
        )
        
        assert not errors
        assert spec.initial_capital == 50000.0
    
    def test_data_source_override(self):
        """Data source override should be applied."""
        config = make_portfolio()
        spec, _, errors = build_run_spec_from_portfolio(
            config,
            data_source_override="yfinance:SPY,QQQ",
        )
        
        assert not errors
        assert spec.data_source == "yfinance:SPY,QQQ"
    
    def test_tags_and_notes(self):
        """Tags and notes should be included."""
        config = make_portfolio()
        spec, _, errors = build_run_spec_from_portfolio(
            config,
            tags=["batch", "sweep"],
            notes="Test run",
        )
        
        assert not errors
        assert spec.tags == ["batch", "sweep"]
        assert spec.notes == "Test run"
    
    def test_engine_options_in_spec(self):
        """Engine options should be in the spec."""
        config = make_portfolio(engine_options={"shared_cash": False})
        spec, _, errors = build_run_spec_from_portfolio(config)
        
        assert not errors
        assert spec.engine_options["shared_cash"] is False
        assert spec.engine_options["engine"] == "photon"

    def test_flexdata_universe_keys_accepted(self):
        """Flexdata-universe routing keys should be accepted by schema/builder."""
        config = make_portfolio(
            engine_options={
                "flexdata_universe": "sp500",
                "flexdata_kwargs": {"sync": False, "membership": "filter"},
                "flexdata_timeframe": "1d",
                "flexdata_realtime": False,
            }
        )
        config.data_source = "flexdata"
        spec, warnings, errors = build_run_spec_from_portfolio(config)
        assert not errors
        assert spec.data_source == "flexdata"
        assert spec.engine_options["flexdata_universe"] == "sp500"
        assert spec.engine_options["flexdata_kwargs"]["sync"] is False

    def test_flexdata_kwargs_null_coerced(self):
        """Null flexdata_kwargs should be treated as {} (avoid adapter type errors)."""
        config = make_portfolio(engine_options={"flexdata_kwargs": None})
        spec, warnings, errors = build_run_spec_from_portfolio(config)
        assert not errors
        assert spec.engine_options["flexdata_kwargs"] == {}

    def test_flexdata_conflict_symbols_and_universe_errors_early(self):
        """Preflight should catch symbols+universe conflict before adapter execution."""
        config = make_portfolio(engine_options={"flexdata_universe": "sp500"})
        config.data_source = "flexdata:SPY,QQQ"
        spec, _, errors = build_run_spec_from_portfolio(config)
        assert spec is not None
        assert any("Flexdata conflict" in e for e in errors)

    def test_flexdata_universe_requires_flexdata_source(self):
        """Universe routing keys should fail fast with non-flexdata data source."""
        config = make_portfolio(engine_options={"flexdata_universe": "sp500"})
        config.data_source = "demo_etf"
        spec, _, errors = build_run_spec_from_portfolio(config)
        assert spec is not None
        assert any("requires data_source='flexdata'" in e for e in errors)

    def test_flexdata_requires_symbols_or_universe(self):
        """Bare flexdata data source without symbols/universe should fail fast."""
        config = make_portfolio(engine_options={})
        config.data_source = "flexdata"
        spec, _, errors = build_run_spec_from_portfolio(config)
        assert spec is not None
        assert any("requires symbols or universe" in e for e in errors)
    
    def test_errors_still_return_spec(self):
        """Even with errors, a spec should be returned (for error reporting)."""
        config = make_portfolio()
        spec, _, errors = build_run_spec_from_portfolio(
            config,
            run_overrides={"bad_key": 123},
        )
        
        assert len(errors) == 1
        assert spec is not None  # Still returned for inspection
        assert spec.portfolio_name == "TestPortfolio"


class TestReproducibility:
    """Tests ensuring runs are reproducible from the spec alone."""
    
    def test_spec_contains_full_config_snapshot(self):
        """The spec should contain the full portfolio config for reproducibility."""
        config = make_portfolio(name="ReproTest")
        config.strategies[0].entry_setup = "rsi_14 < 30"
        
        spec, _, errors = build_run_spec_from_portfolio(config)
        assert not errors
        
        # Parse the snapshot and verify it matches
        snapshot = PortfolioConfig.from_json(spec.engine_options["portfolio_config_json"])
        assert snapshot.name == "ReproTest"
        assert snapshot.strategies[0].entry_setup == "rsi_14 < 30"
    
    def test_spec_has_use_portfolio_config_true(self):
        """use_portfolio_config should always be True for reproducibility."""
        config = make_portfolio()
        spec, _, errors = build_run_spec_from_portfolio(config)
        
        assert not errors
        assert spec.engine_options["use_portfolio_config"] is True


class TestBuildSweepRunSpecs:
    """Tests for build_sweep_run_specs."""
    
    def test_empty_param_ranges(self):
        """Empty param ranges should return a single spec."""
        config = make_portfolio()
        specs, warnings, errors = build_sweep_run_specs(config, {})
        
        assert not errors
        assert len(specs) == 1
        assert specs[0].portfolio_name == "TestPortfolio"
    
    def test_single_param_range(self):
        """Single param range should return specs for each value."""
        config = make_portfolio()
        specs, warnings, errors = build_sweep_run_specs(
            config, {"shared_cash": [True, False]}
        )
        
        assert not errors
        assert len(specs) == 2
        values = [s.engine_options["shared_cash"] for s in specs]
        assert True in values
        assert False in values
    
    def test_multiple_param_ranges_cartesian(self):
        """Multiple param ranges should produce cartesian product."""
        config = make_portfolio()
        specs, warnings, errors = build_sweep_run_specs(
            config, {"shared_cash": [True, False], "allocator_mode": ["fast", "realtest"]}
        )
        
        assert not errors
        assert len(specs) == 4  # 2 x 2
    
    def test_sweep_includes_portfolio_snapshot(self):
        """Each sweep spec should include the portfolio snapshot."""
        config = make_portfolio()
        specs, warnings, errors = build_sweep_run_specs(
            config, {"shared_cash": [True, False]}
        )
        
        assert not errors
        for spec in specs:
            assert spec.engine_options.get("use_portfolio_config") is True
            assert "portfolio_config_json" in spec.engine_options
    
    def test_sweep_tags_include_sweep_marker(self):
        """Sweep specs should have sweep-related tags."""
        config = make_portfolio()
        specs, warnings, errors = build_sweep_run_specs(
            config, {"shared_cash": [True]}, base_tags=["test"]
        )
        
        assert not errors
        assert "test" in specs[0].tags
        assert "sweep" in specs[0].tags

    def test_sweep_rejects_unknown_param_key(self):
        """Unknown sweep params should be rejected (prevents silently-ignored keys)."""
        config = make_portfolio()
        specs, warnings, errors = build_sweep_run_specs(config, {"not_a_real_option": [1, 2]})
        assert specs == []
        assert errors
        assert "not_a_real_option" in errors[0]


class TestCloneRunSpecForRerun:
    """Tests for clone_run_spec_for_rerun."""
    
    def test_exact_clone(self):
        """Without portfolio_config, should clone exactly."""
        config = make_portfolio()
        original_spec, _, _ = build_run_spec_from_portfolio(config)
        
        cloned, warnings, errors = clone_run_spec_for_rerun(original_spec)
        
        assert not errors
        assert cloned.portfolio_name == original_spec.portfolio_name
        assert cloned.data_source == original_spec.data_source
        assert cloned.engine_options == original_spec.engine_options
    
    def test_rerun_with_current_config(self):
        """With portfolio_config, should rebuild with current config."""
        config = make_portfolio()
        original_spec, _, _ = build_run_spec_from_portfolio(config)
        
        # Modify the portfolio config
        updated_config = make_portfolio()
        updated_config.strategies[0].entry_setup = "rsi_14 < 20"
        
        cloned, warnings, errors = clone_run_spec_for_rerun(original_spec, updated_config)
        
        assert not errors
        # Should have the updated config snapshot
        snapshot = PortfolioConfig.from_json(cloned.engine_options["portfolio_config_json"])
        assert snapshot.strategies[0].entry_setup == "rsi_14 < 20"


class TestSizeSafety:
    """Tests for large portfolio config snapshot deferral to artifact file."""
    
    def test_small_config_uses_inline_json(self):
        """Small portfolio configs should use inline JSON."""
        config = make_portfolio()
        effective, _, errors = build_effective_engine_options(config)
        
        assert not errors
        assert "portfolio_config_json" in effective
        assert "portfolio_config_path" not in effective
        assert "_portfolio_config_deferred" not in effective
    
    def test_large_config_uses_deferred_path(self):
        """Large portfolio configs should use deferred path storage."""
        # Create a config with many strategies to exceed threshold (200KB)
        strategies = []
        for i in range(500):
            # Very long expressions with many indicators to bulk up size
            expr = f"(rsi_14 < {30 + i % 20}) and (ma_50 > ma_200) and (volume > 1000000) and (C > O * 1.01) and (H - L > ATR_14) and (macd_12_26 > macd_signal_9) and (bb_upper_20 > C) and (stoch_k_14 < 20) and (adx_14 > 25)"
            exit_rule = f"bars_held > 5 or rsi_14 > {70 + i % 10} or (ma_10 < ma_50 and macd_12_26 < 0) or (C < L[1] * 0.95)"
            strategies.append(StrategyConfig(
                name=f"Strategy{i:04d}",
                entry_setup=expr,
                exit_rule=exit_rule,
                setup_score=f"rsi_14 + macd_12_26 * 10 + volume / 1000000",
            ))
        
        config = PortfolioConfig(
            name="LargePortfolio",
            description="A portfolio with many strategies for testing size safety with long expressions and setup scores and exit rules",
            strategies=strategies,
            data_source="demo_etf",
            start_date="2020-01-01",
            end_date="2024-01-01",
            initial_capital=100000.0,
        )
        
        # Verify config is actually large enough
        config_json = config.to_json()
        config_size = len(config_json.encode('utf-8'))
        assert config_size > MAX_PORTFOLIO_CONFIG_INLINE_BYTES, f"Config only {config_size} bytes, need > {MAX_PORTFOLIO_CONFIG_INLINE_BYTES}"
        
        effective, _, errors = build_effective_engine_options(config)
        
        assert not errors
        assert "portfolio_config_json" not in effective
        assert effective.get("portfolio_config_path") == "portfolio_config.json"
        assert effective.get("_portfolio_config_deferred") == config_json
    
    def test_deferred_config_roundtrip_via_store(self, tmp_path):
        """Large configs should be written to file by ResultStore and loadable."""
        from photontest.app_services.services.result_store import ResultStore
        from photontest.app_services.adapters.photontest_adapter import load_portfolio_config
        
        # Create large config (same pattern as test_large_config_uses_deferred_path)
        strategies = []
        for i in range(500):
            expr = f"(rsi_14 < {30 + i % 20}) and (ma_50 > ma_200) and (volume > 1000000) and (C > O * 1.01)"
            exit_rule = f"bars_held > 5 or rsi_14 > {70 + i % 10} or (ma_10 < ma_50)"
            strategies.append(StrategyConfig(name=f"S{i:04d}", entry_setup=expr, exit_rule=exit_rule))
        
        config = PortfolioConfig(
            name="LargeRoundtrip",
            description="Test roundtrip for large portfolio config deferral",
            strategies=strategies,
            data_source="demo_etf",
            start_date="2020-01-01",
            end_date="2024-01-01",
        )
        
        # Skip if config isn't large enough
        config_json = config.to_json()
        if len(config_json.encode('utf-8')) < MAX_PORTFOLIO_CONFIG_INLINE_BYTES:
            pytest.skip("Config not large enough to trigger deferred storage")
        
        # Build run spec
        spec, _, errors = build_run_spec_from_portfolio(config)
        assert not errors
        
        # Create run via result store
        store = ResultStore(data_dir=tmp_path)
        record = store.create_run(spec)
        
        # Verify artifact file was written
        from pathlib import Path
        artifact_file = Path(record.artifact_path) / "portfolio_config.json"
        assert artifact_file.exists(), "Deferred config file should exist"
        
        # Load back and verify
        loaded = load_portfolio_config(spec, artifact_path=record.artifact_path)
        assert loaded is not None
        assert loaded.name == "LargeRoundtrip"
        assert len(loaded.strategies) == 500
