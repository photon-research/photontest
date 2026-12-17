"""Tests for Strategy Library presets."""
import json
from pathlib import Path

import pytest
from examples.strategy_library import (
    STRATEGY_LIBRARY_PRESETS,
    STRATEGY_LIBRARY_SOURCE_PATHS,
    PRODUCT_STARTERS,
    DOMAIN_DEMOS,
    RESEARCH_PRESETS,
    get_preset,
    get_preset_names,
)
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig, _load_strategy_library_presets
from examples.strategy_library.research_presets import RESEARCH_SOURCE_PATHS


class TestStrategyLibraryRegistry:
    """Test the strategy library registry functions."""
    
    def test_get_preset_names(self):
        """Should return list of all preset names."""
        names = get_preset_names()
        assert len(names) >= 10  # We have 10 presets now
        assert "BalancedAllocationMonthly" in names
        assert "TwoAssetAllocationSweep" in names
        assert "MeanReversionLimitEntry" in names
    
    def test_get_preset_returns_dict(self):
        """get_preset should return config dict."""
        preset = get_preset("BalancedAllocationMonthly")
        assert preset is not None
        assert "name" in preset
        assert "strategies" in preset
    
    def test_get_preset_unknown_returns_none(self):
        """get_preset with unknown name should return None."""
        assert get_preset("NonexistentPreset") is None


class TestPresetStructure:
    """Test that all presets have valid structure."""
    
    @pytest.fixture(params=list(STRATEGY_LIBRARY_PRESETS.keys()))
    def preset_name(self, request):
        return request.param
    
    def test_preset_has_required_fields(self, preset_name):
        """Each preset should have required fields."""
        preset = STRATEGY_LIBRARY_PRESETS[preset_name]
        assert "name" in preset, f"{preset_name} missing 'name'"
        assert "strategies" in preset, f"{preset_name} missing 'strategies'"
        assert "data_source" in preset, f"{preset_name} missing 'data_source'"
    
    def test_preset_strategies_not_empty(self, preset_name):
        """Each preset should have at least one strategy."""
        preset = STRATEGY_LIBRARY_PRESETS[preset_name]
        assert len(preset["strategies"]) > 0, f"{preset_name} has no strategies"
    
    def test_preset_engine_options_valid(self, preset_name):
        """Engine options should be a dict if present."""
        preset = STRATEGY_LIBRARY_PRESETS[preset_name]
        engine_opts = preset.get("engine_options", {})
        assert isinstance(engine_opts, dict)
        if "engine" in engine_opts:
            assert engine_opts["engine"] in {"photon", "advanced_fast"}


class TestPresetConversion:
    """Test converting presets to PortfolioConfig."""
    
    @pytest.fixture(params=list(STRATEGY_LIBRARY_PRESETS.keys()))
    def preset_name(self, request):
        return request.param
    
    def test_can_convert_to_portfolio_config(self, preset_name):
        """Each preset should convert to a valid PortfolioConfig."""
        preset = STRATEGY_LIBRARY_PRESETS[preset_name]
        # Build strategies
        strategies = []
        for s in preset["strategies"]:
            strat = StrategyConfig(
                name=s.get("name", f"Strategy_{len(strategies)}"),
                entry_setup=s.get("entry_setup", "1"),
                exit_rule=s.get("exit_rule", "0"),
                side=s.get("side", "long"),
                max_positions=s.get("max_positions", 1),
                qty_type=s.get("qty_type", "percent"),
                quantity=s.get("quantity", 0.1),
            )
            strategies.append(strat)
        
        config = PortfolioConfig(
            name=preset["name"],
            description=preset.get("description", ""),
            strategies=strategies,
            data_source=preset["data_source"],
            start_date=preset.get("start_date", "2020-01-01"),
            end_date=preset.get("end_date", "2024-01-01"),
            initial_capital=preset.get("initial_capital", 100000.0),
            engine_options=preset.get("engine_options", {}),
        )
        
        assert config.name == preset["name"]
        assert len(config.strategies) == len(preset["strategies"])

    def test_shared_catalog_is_generated_from_source_presets(self):
        root = Path(__file__).resolve().parents[1]
        shared_catalog = json.loads(
            (root / "photontest/examples/data/strategy_library_presets.json").read_text(encoding="utf-8")
        )
        assert shared_catalog == {
            "schema_version": 1,
            "starters": PRODUCT_STARTERS,
            "domain_demos": DOMAIN_DEMOS,
        }
        assert STRATEGY_LIBRARY_SOURCE_PATHS == {
            entry["portfolio_config"]["name"]: entry["source_example"]
            for entry in PRODUCT_STARTERS.values()
        } | RESEARCH_SOURCE_PATHS


class TestSpecificPresets:
    """Test specific preset functionality."""
    
    def test_balanced_allocation_monthly(self):
        """BalancedAllocationMonthly should have 4 strategies."""
        preset = get_preset("BalancedAllocationMonthly")
        assert len(preset["strategies"]) == 4
        assert preset["data_source"] == "yfinance:SPY,TLT,GLD,VNQ"
    
    def test_drift_band_allocation(self):
        """BalancedAllocationDriftBand should have 3 strategies."""
        preset = get_preset("BalancedAllocationDriftBand")
        assert len(preset["strategies"]) == 3
        assert "yfinance:SPY,TLT,GLD" in preset["data_source"]
    
    def test_two_asset_sweep(self):
        """TwoAssetAllocationSweep should have 2 strategies."""
        preset = get_preset("TwoAssetAllocationSweep")
        assert len(preset["strategies"]) == 2
        # Weights should sum to 1.0
        total_weight = sum(s["quantity"] for s in preset["strategies"])
        assert abs(total_weight - 1.0) < 0.01
    
    def test_breakout_trailing_stop(self):
        """BreakoutWithTrailingStop should exist."""
        preset = get_preset("BreakoutWithTrailingStop")
        assert preset is not None
        assert len(preset["strategies"]) > 0
    
    def test_mean_reversion_rsi(self):
        """MeanReversionRSILong should have RSI indicator."""
        preset = get_preset("MeanReversionRSILong")
        assert preset is not None
        # Entry should reference RSI
        entry = preset["strategies"][0].get("entry_setup", "")
        assert "rsi" in entry.lower() or "RSI" in entry
    
    def test_mean_reversion_limit_entry(self):
        """MeanReversionLimitEntry should have limit orders."""
        preset = get_preset("MeanReversionLimitEntry")
        assert preset is not None
        strat = preset["strategies"][0]
        # Should have entry_limit and exit_stop (limit order + stop loss)
        assert strat.get("entry_limit") is not None
        assert "0.99" in strat.get("entry_limit", "")  # 1% discount
        assert strat.get("exit_stop") is not None
        assert "fill_price" in strat.get("exit_stop", "")  # Stop loss based on fill
    
    def test_limit_order_example_uses_photon(self):
        """MeanReversionLimitEntry should specify photon engine."""
        preset = get_preset("MeanReversionLimitEntry")
        engine_opts = preset.get("engine_options", {})
        assert engine_opts.get("engine") == "photon"

    def test_loader_preserves_strategy_symbols(self):
        """Strategy-library loader should preserve per-strategy symbol scopes."""
        presets = _load_strategy_library_presets()
        risk = presets["RiskOnRiskOffMomentumSwitch"]
        assert risk.strategies[0].symbols == ["SPY"]
        assert risk.strategies[1].symbols == ["TLT"]

    def test_loader_preserves_library_block(self):
        """Library-backed presets should retain their preprocessing expressions."""
        presets = _load_strategy_library_presets()
        pair = presets["ETFPairsReversion"]
        assert "iwm_rel" in pair.library
        assert "Extern(SPY, C)" in pair.library["iwm_rel"]
        assert pair.engine_options.get("use_library_data_block") is True

    def test_btc_regime_recipe_is_registered_and_library_backed(self):
        """BTCRegimeRecipe should be a real preset, not just a README mention."""
        preset = get_preset("BTCRegimeRecipe")
        assert preset is not None
        assert "library" in preset
        assert "btc_above_average" in preset["library"]

    def test_crypto_presets_preserve_bounded_symbols(self):
        """Bundled crypto presets should keep their intended bounded symbol scopes."""
        presets = _load_strategy_library_presets()
        cs = presets["CryptoCrossSectionalMomentum"]
        assert cs.strategies[0].symbols == [
            "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
            "DOGEUSDT", "ADAUSDT", "AAVEUSDT", "ALGOUSDT", "APTUSDT",
        ]
        btc_recipe = presets["BTCRegimeRecipe"]
        assert btc_recipe.strategies[0].symbols == ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

    def test_recent_preset_updates_preserve_explicit_symbols(self):
        """Updated single-strategy presets should carry their bounded universes in config form."""
        presets = _load_strategy_library_presets()
        assert presets["GapFadeWithRegimeFilter"].strategies[0].symbols == ["SPY", "QQQ"]
        assert presets["MeanReversionLimitEntry"].strategies[0].symbols == ["SPY", "QQQ", "IWM"]
        assert presets["ShortOverboughtReversal"].strategies[0].symbols == ["XBI", "SMH"]
