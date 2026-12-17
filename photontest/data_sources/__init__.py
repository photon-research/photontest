"""Data source providers for photontest.

This module provides a unified interface for loading data from various sources.
"""
from photontest.data_sources.registry import (
    parse_data_source,
    get_provider,
    register_provider,
    DataSourceProvider,
    SyncReport,
)

# Ensure built-in providers are registered on import.
# (Providers register themselves via register_provider at module import time.)
from photontest.data_sources import binance_vision as _binance_vision  # noqa: F401

__all__ = [
    "parse_data_source",
    "get_provider",
    "register_provider",
    "DataSourceProvider",
    "SyncReport",
]

