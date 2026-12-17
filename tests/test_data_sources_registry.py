"""Tests for photontest.data_sources.registry module."""
import pytest
from photontest.data_sources.registry import (
    parse_data_source,
    get_provider,
    register_provider,
    list_registered_providers,
    is_remote_source,
    DataSourceProvider,
    SyncReport,
)


class TestParseDataSource:
    """Tests for parse_data_source function."""
    
    def test_binancevision_um(self):
        """Should parse binancevision:um correctly."""
        kind, params = parse_data_source("binancevision:um")
        assert kind == "binancevision"
        assert params == {"market": "um"}
    
    def test_binancevision_spot(self):
        """Should parse binancevision:spot correctly."""
        kind, params = parse_data_source("binancevision:spot")
        assert kind == "binancevision"
        assert params == {"market": "spot"}
    
    def test_binancevision_default_market(self):
        """Should default to 'um' market."""
        kind, params = parse_data_source("binancevision:")
        assert kind == "binancevision"
        assert params == {"market": "um"}
    
    def test_binancevision_case_insensitive(self):
        """Should handle case insensitively."""
        kind, params = parse_data_source("BinanceVision:UM")
        assert kind == "binancevision"
        assert params == {"market": "um"}
    
    def test_binancevision_invalid_market(self):
        """Should reject unknown markets."""
        with pytest.raises(ValueError, match="Unknown Binance Vision market"):
            parse_data_source("binancevision:cm")
    
    def test_yfinance_symbols(self):
        """Should parse yfinance:symbols correctly."""
        kind, params = parse_data_source("yfinance:SPY,QQQ,IWM")
        assert kind == "yfinance"
        assert params == {"symbols": "SPY,QQQ,IWM"}

    def test_flexdata_symbols(self):
        """Should parse flexdata:symbols correctly."""
        kind, params = parse_data_source("flexdata:AAPL,MSFT")
        assert kind == "flexdata"
        assert params == {"symbols": "AAPL,MSFT"}

    def test_flexdata_without_symbols(self):
        """Should parse bare flexdata source."""
        kind, params = parse_data_source("flexdata")
        assert kind == "flexdata"
        assert params == {}
    
    def test_csv_file(self):
        """Should parse CSV file paths."""
        kind, params = parse_data_source("/path/to/data.csv")
        assert kind == "file"
        assert params == {"path": "/path/to/data.csv"}
    
    def test_parquet_file(self):
        """Should parse Parquet file paths."""
        kind, params = parse_data_source("data/prices.parquet")
        assert kind == "file"
        assert params == {"path": "data/prices.parquet"}
    
    def test_demo_dataset(self):
        """Should parse demo dataset names."""
        kind, params = parse_data_source("demo_etf")
        assert kind == "demo"
        assert params == {"name": "demo_etf"}
    
    def test_empty_raises(self):
        """Should raise on empty string."""
        with pytest.raises(ValueError, match="Empty data source"):
            parse_data_source("")


class TestIsRemoteSource:
    """Tests for is_remote_source function."""
    
    def test_binancevision_is_remote(self):
        assert is_remote_source("binancevision:um")
        assert is_remote_source("binancevision:spot")
    
    def test_yfinance_is_remote(self):
        assert is_remote_source("yfinance:SPY")
    
    def test_file_is_not_remote(self):
        assert not is_remote_source("/path/to/file.csv")
    
    def test_demo_is_not_remote(self):
        assert not is_remote_source("demo_etf")

    def test_flexdata_is_not_remote(self):
        assert not is_remote_source("flexdata:AAPL,MSFT")


class TestProviderRegistry:
    """Tests for provider registration and retrieval."""
    
    def test_list_empty_initially(self):
        """Should start with an empty or known set of providers."""
        # Note: binancevision will be registered later
        providers = list_registered_providers()
        assert isinstance(providers, list)
    
    def test_register_and_get_provider(self):
        """Should register and retrieve a mock provider."""
        import pandas as pd
        
        class MockProvider(DataSourceProvider):
            def __init__(self, **kwargs):
                self.params = kwargs
            
            @property
            def kind(self) -> str:
                return "mock"
            
            def ensure_synced(self, start_date, end_date, symbols=None, **kwargs):
                return SyncReport(symbols_synced=1)
            
            def load(self, start_date, end_date, symbols=None, **kwargs):
                return pd.DataFrame()
            
            def describe_cache(self):
                from photontest.data_sources.registry import CacheInfo
                return CacheInfo(market="mock", interval="1d", symbols=[])
        
        # Register into the module-global registry, restored afterward so the "mock"
        # provider cannot leak into later tests' registry enumerations (order hazard).
        from photontest.data_sources import registry as _registry_module

        before = dict(_registry_module._PROVIDERS)
        try:
            register_provider("mock", MockProvider)

            provider = get_provider("mock", {"test_param": "value"})
            assert provider.kind == "mock"
            assert provider.params == {"test_param": "value"}
        finally:
            _registry_module._PROVIDERS.clear()
            _registry_module._PROVIDERS.update(before)
    
    def test_get_unknown_provider_raises(self):
        """Should raise for unknown provider kind."""
        with pytest.raises(ValueError, match="Unknown data source provider"):
            get_provider("nonexistent_provider_xyz")

    def test_photontest_data_sources_import_registers_binancevision(self):
        """Importing photontest.data_sources should register built-in providers."""
        from photontest.data_sources import get_provider as get_provider2, parse_data_source as parse2
        kind, params = parse2("binancevision:um")
        p = get_provider2(kind, params)
        assert p.kind == "binancevision"


class TestSyncReport:
    """Tests for SyncReport dataclass."""
    
    def test_success_when_no_errors(self):
        report = SyncReport(symbols_synced=10)
        assert report.success
    
    def test_not_success_when_failures(self):
        report = SyncReport(symbols_synced=10, symbols_failed=2)
        assert not report.success
    
    def test_not_success_when_errors(self):
        report = SyncReport(symbols_synced=10, errors=["Something went wrong"])
        assert not report.success

