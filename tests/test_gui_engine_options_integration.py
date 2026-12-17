"""Integration tests for engine options flow from GUI to adapter."""
import pytest
import pandas as pd
import numpy as np
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.engine_options_schema import (
    sanitize_engine_options, merge_engine_options, DEFAULT_ENGINE, DEFAULT_ALLOCATOR_MODE
)


def make_test_data(symbols=("SPY", "TLT"), days=60):
    """Create simple test data."""
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    dfs = []
    for sym in symbols:
        np.random.seed(hash(sym) % 2**32)
        price = 100 + np.cumsum(np.random.randn(days) * 2)
        df = pd.DataFrame({
            "date": dates, "symbol": sym,
            "O": price * 0.99, "H": price * 1.01,
            "L": price * 0.98, "C": price,
            "V": np.random.randint(1000, 10000, days)
        })
        dfs.append(df)
    combined = pd.concat(dfs)
    combined = combined.set_index(["date", "symbol"]).sort_index()
    combined.attrs["instrument_metadata_by_symbol"] = {
        symbol: {"price_currency": "USD", "point_value": 1}
        for symbol in symbols
    }
    return combined


class TestEngineOptionsIntegration:
    """Tests for engine options flow from portfolio to backtest."""
    
    def test_run_spec_with_engine_options(self):
        """RunSpec correctly stores engine options."""
        config = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20", exit_rule="C < ma_20")],
            engine_options={"allocator_mode": "realtest"},
        )
        # Build effective options (simulating app.py)
        portfolio_opts = config.engine_options or {}
        effective_opts, warnings, errors = sanitize_engine_options(portfolio_opts, fill_defaults=True)
        assert not errors
        effective_opts["use_portfolio_config"] = True
        effective_opts["portfolio_config_json"] = config.to_json()
        
        spec = RunSpec(
            portfolio_name=config.name,
            data_source=config.data_source,
            start_date=config.start_date,
            end_date=config.end_date,
            initial_capital=config.initial_capital,
            engine_options=effective_opts,
        )
        # Verify effective options
        assert spec.engine_options["engine"] == DEFAULT_ENGINE
        assert spec.engine_options["allocator_mode"] == "realtest"
        assert spec.engine_options["use_portfolio_config"] is True
        assert spec.engine_options["portfolio_config_json"]
    
    def test_adapter_uses_portfolio_config_from_snapshot(self):
        """Adapter can load portfolio config from engine_options snapshot."""
        from photontest.app_services.adapters.photontest_adapter import run_backtest
        
        config = PortfolioConfig(
            name="SnapshotTest",
            strategies=[StrategyConfig(
                name="SimpleMA",
                entry_setup="C > ma_20",
                exit_rule="C < ma_20",
                max_positions=2,
            )],
        )
        # Build spec with snapshot
        effective_opts = {
            "engine": "advanced_fast",
            "use_portfolio_config": True,
            "portfolio_config_json": config.to_json(),
            "allocator_mode": "fast",
        }
        spec = RunSpec(
            portfolio_name=config.name,
            data_source="synthetic",
            start_date="2024-01-01",
            end_date="2024-02-28",
            engine_options=effective_opts,
        )
        data = make_test_data()
        # Run backtest - should use snapshot config
        events = []
        result = run_backtest(spec, data, emit_progress=lambda e: events.append(str(e)))
        log_msgs = [str(e) for e in events]
        # Should see [REAL] not [DEMO] since we have use_portfolio_config=True and snapshot
        assert any("snapshot" in m.lower() or "[REAL]" in m for m in log_msgs), f"Expected snapshot usage in logs: {log_msgs}"
    
    def test_default_engine_is_photon(self):
        """Default engine for new runs should be photon."""
        opts = {}
        clean, warnings, errors = sanitize_engine_options(opts, fill_defaults=True)
        assert not errors
        assert clean["engine"] == "photon"

    def test_public_sanitizer_rejects_legacy_engine(self):
        clean, warnings, errors = sanitize_engine_options(
            {"engine": "portfolio_deprecated"},
            fill_defaults=False,
        )
        assert any("legacy-only" in e for e in errors)

    def test_historical_sanitizer_allows_explicit_legacy_engine(self):
        clean, warnings, errors = sanitize_engine_options(
            {"engine": "portfolio_deprecated"},
            fill_defaults=False,
            allow_legacy_engine=True,
        )
        assert not errors
        assert clean["engine"] == "portfolio_deprecated"


class TestPortfolioConfigEngineOptions:
    """Tests for engine_options in PortfolioConfig."""
    
    def test_portfolio_to_json_includes_engine_options(self):
        """to_json includes engine_options."""
        config = PortfolioConfig(
            name="Test",
            strategies=[],
            engine_options={"allocator_mode": "realtest"},
        )
        json_str = config.to_json()
        assert '"allocator_mode": "realtest"' in json_str
    
    def test_portfolio_from_json_loads_engine_options(self):
        """from_json loads engine_options."""
        json_str = '''{"name": "Test", "strategies": [], "engine_options": {"engine": "advanced_fast"}}'''
        config = PortfolioConfig.from_json(json_str)
        assert config.engine_options == {"engine": "advanced_fast"}







