"""Tests for portfolio config and store."""
import pytest
import tempfile
from pathlib import Path
from photontest.app_services.domain.portfolio_config import (
    PortfolioConfig, StrategyConfig, DEMO_PORTFOLIOS, get_portfolio_expression_symbols
)
from photontest.app_services.services.portfolio_store import PortfolioStore, get_portfolio_store

class TestStrategyConfig:
    def test_create_default(self):
        s = StrategyConfig(name="Test")
        assert s.name == "Test"
        assert s.side == "long"
        assert s.max_positions == 5
    
    def test_to_dict(self):
        s = StrategyConfig(name="Test", entry_setup="C > ma_10")
        d = s.to_dict()
        assert d["name"] == "Test"
        assert d["entry_setup"] == "C > ma_10"
    
    def test_from_dict(self):
        d = {"name": "Test", "side": "short", "max_positions": 10}
        s = StrategyConfig.from_dict(d)
        assert s.name == "Test"
        assert s.side == "short"
        assert s.max_positions == 10

class TestPortfolioConfig:
    def test_create_default(self):
        p = PortfolioConfig(name="Test")
        assert p.name == "Test"
        assert p.initial_capital == 100000.0
        assert p.created_at is not None
    
    def test_with_strategies(self):
        p = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1"), StrategyConfig(name="S2")]
        )
        assert len(p.strategies) == 2
        assert p.strategies[0].name == "S1"
    
    def test_to_json(self):
        p = PortfolioConfig(name="Test", description="A test portfolio")
        j = p.to_json()
        assert "Test" in j
        assert "A test portfolio" in j
    
    def test_from_json(self):
        p = PortfolioConfig(
            name="Test",
            strategies=[StrategyConfig(name="S1", entry_setup="C > ma_20")]
        )
        j = p.to_json()
        p2 = PortfolioConfig.from_json(j)
        assert p2.name == "Test"
        assert len(p2.strategies) == 1
        assert p2.strategies[0].entry_setup == "C > ma_20"

    def test_json_roundtrip_preserves_library(self):
        p = PortfolioConfig(
            name="Test",
            library={"trend_gate": "C > MA(C, 20)", "risk_unit": "ATR(14)"},
            strategies=[StrategyConfig(name="S1", entry_setup="trend_gate", exit_rule="C < MA(C, 20)")],
        )
        p2 = PortfolioConfig.from_json(p.to_json())
        assert p2.library == {"trend_gate": "C > MA(C, 20)", "risk_unit": "ATR(14)"}

    def test_portfolio_expression_symbols_include_library_keys(self):
        p = PortfolioConfig(
            name="Test",
            library={"trend_gate": "C > MA(C, 20)", "risk_unit": "ATR(14)"},
        )
        assert get_portfolio_expression_symbols(p) == {"trend_gate", "risk_unit"}
    
    def test_from_dict_preserves_timestamps(self):
        d = {
            "name": "Timestamps",
            "created_at": "2000-01-01T00:00:00",
            "updated_at": "2000-02-01T00:00:00",
            "strategies": [{"name": "S1", "entry_setup": "C > ma_20", "exit_rule": "C < ma_20"}],
        }
        p = PortfolioConfig.from_dict(d)
        assert p.created_at == "2000-01-01T00:00:00"
        assert p.updated_at == "2000-02-01T00:00:00"

class TestDemoPortfolios:
    def test_momentum_demo_exists(self):
        assert "MomentumDemo" in DEMO_PORTFOLIOS
        p = DEMO_PORTFOLIOS["MomentumDemo"]
        assert p.name == "MomentumDemo"
        assert p.data_source == "demo_etf"
        assert (p.start_date, p.end_date) == ("2020-01-01", "2024-01-01")
        assert len(p.strategies) == 1
        assert p.strategies[0].entry_setup == "(C > ma_20) & (roc_5 > 1)"
        assert p.strategies[0].exit_rule == "(C < ma_20) | (bars_held >= 10)"
        assert p.strategies[0].quantity == 0.25
        assert p.engine_options["instrument_metadata_by_symbol"]["SPY"]["point_value"] == 1
    
    def test_mean_reversion_demo_exists(self):
        assert "MeanReversionDemo" in DEMO_PORTFOLIOS
        p = DEMO_PORTFOLIOS["MeanReversionDemo"]
        assert p.name == "MeanReversionDemo"
        assert p.data_source == "demo_etf"
        assert (p.start_date, p.end_date) == ("2020-01-01", "2024-01-01")
        assert p.strategies[0].entry_setup == "(rsi_14 < 30) & (C < ma_20)"
        assert p.strategies[0].exit_rule == "(rsi_14 > 60) | (bars_held >= 5)"
        assert p.strategies[0].quantity == 0.25
        assert p.engine_options["instrument_metadata_by_symbol"]["SPY"]["point_value"] == 1

class TestPortfolioStore:
    def test_list_portfolios_includes_demos(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            portfolios = store.list_portfolios(include_demos=True)
            names = [p.name for p in portfolios]
            assert "MomentumDemo" in names
            assert "MeanReversionDemo" in names
    
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            config = PortfolioConfig(name="Custom", description="My portfolio")
            store.save(config)
            loaded = store.load("Custom")
            assert loaded is not None
            assert loaded.name == "Custom"
            assert loaded.description == "My portfolio"
    
    def test_get_demo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            p = store.get("MomentumDemo")
            assert p is not None
            assert p.name == "MomentumDemo"
    
    def test_delete(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            config = PortfolioConfig(name="ToDelete")
            store.save(config)
            assert store.get("ToDelete") is not None
            assert store.delete("ToDelete") is True
            assert store.get("ToDelete") is None
    
    def test_cannot_delete_demo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            assert store.delete("MomentumDemo") is False
    
    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            # Use a user portfolio with stable timestamps to ensure duplicate refreshes them.
            original = PortfolioConfig(name="Orig", created_at="2000-01-01T00:00:00", updated_at="2000-02-01T00:00:00")
            store.save(original)
            new = store.duplicate("Orig", "MyCopy")
            assert new is not None
            assert new.name == "MyCopy"
            loaded = store.load("MyCopy")
            assert loaded is not None
            assert loaded.created_at != "2000-01-01T00:00:00"
            assert loaded.updated_at != "2000-02-01T00:00:00"
    
    def test_count_user_portfolios(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            assert store.count_user_portfolios() == 0
            store.save(PortfolioConfig(name="P1"))
            store.save(PortfolioConfig(name="P2"))
            assert store.count_user_portfolios() == 2
    
    def test_delete_all(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            store.save(PortfolioConfig(name="P1"))
            store.save(PortfolioConfig(name="P2"))
            store.save(PortfolioConfig(name="P3"))
            assert store.count_user_portfolios() == 3
            deleted = store.delete_all()
            assert deleted == 3
            assert store.count_user_portfolios() == 0
            # Demos still accessible
            assert store.get("MomentumDemo") is not None
    
    def test_delete_all_preserves_demos(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PortfolioStore(data_dir=tmpdir)
            store.save(PortfolioConfig(name="UserP"))
            store.delete_all()
            # Demos are preserved
            portfolios = store.list_portfolios(include_demos=True)
            names = [p.name for p in portfolios]
            assert "MomentumDemo" in names
            assert "UserP" not in names
