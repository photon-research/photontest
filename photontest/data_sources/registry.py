"""Data source provider registry and interface.

Provides a unified interface for data sources that support:
- Syncing/downloading data to local cache
- Loading data from cache into DataFrames
- Describing cache state

Currently supports:
- binancevision:um - Binance Vision USDT-M perpetual futures
- binancevision:spot - Binance Vision spot
- flexdata:... - local flexdata-backed research datasets
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional, Any, Tuple, Callable
import pandas as pd


@dataclass
class SyncReport:
    """Report from a sync operation."""
    symbols_synced: int = 0
    symbols_failed: int = 0
    bytes_downloaded: int = 0
    files_written: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    status: str = "completed"
    
    @property
    def success(self) -> bool:
        return self.status == "completed" and self.symbols_failed == 0 and not self.errors


@dataclass
class CacheInfo:
    """Information about cached data."""
    market: str
    interval: str
    symbols: List[str]
    date_range: Optional[Tuple[str, str]] = None  # (start, end)
    total_bars: int = 0
    disk_bytes: int = 0
    last_sync_at: Optional[str] = None


class DataSourceProvider(ABC):
    """Abstract base class for data source providers.
    
    Providers implement sync (download), load, and cache inspection methods.
    """
    
    @property
    @abstractmethod
    def kind(self) -> str:
        """Return the provider kind (e.g., 'binancevision')."""
        pass
    
    @abstractmethod
    def ensure_synced(
        self,
        start_date: str,
        end_date: str,
        symbols: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        **kwargs,
    ) -> SyncReport:
        """Ensure data is synced to local cache for the given range.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            symbols: List of symbols to sync (None = all available)
            progress_callback: Optional callback(status, current, total)
            **kwargs: Provider-specific options
            
        Returns:
            SyncReport with details about the sync operation
        """
        pass
    
    @abstractmethod
    def load(
        self,
        start_date: str,
        end_date: str,
        symbols: Optional[List[str]] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Load data from cache into a DataFrame.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            symbols: List of symbols to load (None = all cached)
            **kwargs: Provider-specific options
            
        Returns:
            DataFrame with MultiIndex(date, symbol) and OHLCV+ columns
        """
        pass
    
    @abstractmethod
    def describe_cache(self) -> CacheInfo:
        """Describe the current cache state.
        
        Returns:
            CacheInfo with details about cached data
        """
        pass
    
    def list_symbols(self, **filters) -> List[str]:
        """List available symbols (optional, for providers that support discovery).
        
        Args:
            **filters: Provider-specific filters (e.g., quote_asset, status)
            
        Returns:
            List of symbol strings
        """
        raise NotImplementedError("Symbol listing not supported by this provider")


# Provider registry
_PROVIDERS: Dict[str, type] = {}


def register_provider(kind: str, provider_class: type) -> None:
    """Register a provider class for a given kind.
    
    Args:
        kind: The data source kind (e.g., 'binancevision')
        provider_class: The provider class to instantiate
    """
    _PROVIDERS[kind.lower()] = provider_class


def parse_data_source(data_source: str) -> Tuple[str, Dict[str, str]]:
    """Parse a data source string into (kind, params).
    
    Supported formats:
        - "binancevision:um" -> ("binancevision", {"market": "um"})
        - "binancevision:spot" -> ("binancevision", {"market": "spot"})
        - "/path/to/file.csv" -> ("file", {"path": "/path/to/file.csv"})
        - "yfinance:SPY,QQQ" or "yahoo:SPY,QQQ" -> ("yfinance", {"symbols": "SPY,QQQ"})
        - "flexdata:AAPL,MSFT" -> ("flexdata", {"symbols": "AAPL,MSFT"})
        - "flexdata" -> ("flexdata", {})
        - "demo_etf" -> ("demo", {"name": "demo_etf"})
    
    Args:
        data_source: Data source string
        
    Returns:
        Tuple of (kind, params dict)
    """
    if not data_source:
        raise ValueError("Empty data source string")
    
    # Check for registered provider prefix
    if ":" in data_source:
        kind, rest = data_source.split(":", 1)
        kind_lower = kind.lower()
        
        if kind_lower == "binancevision":
            market = rest.lower() if rest else "um"
            if market not in ("um", "spot"):
                raise ValueError(f"Unknown Binance Vision market: {market}. Use 'um' or 'spot'.")
            return ("binancevision", {"market": market})
        
        elif kind_lower in ("yfinance", "yahoo"):
            return ("yfinance", {"symbols": rest})
        elif kind_lower == "flexdata":
            symbols = rest.strip()
            return ("flexdata", {"symbols": symbols} if symbols else {})
        
        else:
            # Unknown prefix, treat as file path with colon (unlikely but handle)
            pass
    
    # Check for file paths
    if data_source.endswith((".csv", ".parquet", ".pq")):
        return ("file", {"path": data_source})
    
    # Check for demo datasets
    if data_source.startswith("demo"):
        return ("demo", {"name": data_source})
    if data_source.strip().lower() == "flexdata":
        return ("flexdata", {})
    
    # Default: treat as file path
    return ("file", {"path": data_source})


def get_provider(kind: str, params: Optional[Dict[str, str]] = None) -> DataSourceProvider:
    """Get a provider instance for the given kind.
    
    Args:
        kind: Provider kind (e.g., 'binancevision')
        params: Optional parameters to pass to provider constructor
        
    Returns:
        DataSourceProvider instance
        
    Raises:
        ValueError: If provider kind is not registered
    """
    kind_lower = kind.lower()
    if kind_lower not in _PROVIDERS:
        raise ValueError(
            f"Unknown data source provider: {kind}. "
            f"Available: {list(_PROVIDERS.keys())}"
        )
    
    provider_class = _PROVIDERS[kind_lower]
    return provider_class(**(params or {}))


def is_remote_source(data_source: str) -> bool:
    """Check if a data source requires remote fetching/syncing.
    
    Args:
        data_source: Data source string
        
    Returns:
        True if the source requires network access
    """
    kind, _ = parse_data_source(data_source)
    return kind in ("binancevision", "yfinance")


def list_registered_providers() -> List[str]:
    """List all registered provider kinds."""
    return list(_PROVIDERS.keys())
