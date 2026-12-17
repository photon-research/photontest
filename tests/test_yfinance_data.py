"""
Tests for yfinance data loading functionality
"""
import os
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from photontest.data import load_yfinance, load_yfinance_multiple

# Network tests are opt-in to avoid hangs when internet/finance endpoints are slow/unavailable.
pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("PHOTONTEST_RUN_NETWORK_TESTS") != "1",
        reason="Network tests disabled by default (set PHOTONTEST_RUN_NETWORK_TESTS=1)",
    ),
]

# Invalid-symbol and partial-failure behavior belongs to PhotonTest, not Yahoo's
# unstable response contract. Deterministic coverage lives in
# test_data_yfinance_synthetic_policy.py; this module is provider-network smoke.


def test_load_yfinance_basic():
    """Test basic yfinance data loading with AAPL"""
    # Use a short period for faster testing per user preferences
    df = load_yfinance("AAPL", period="1mo")
    
    # Verify structure
    assert isinstance(df.index, pd.DatetimeIndex)
    assert 'symbol' in df.columns
    assert all(col in df.columns for col in ['O', 'H', 'L', 'C', 'V'])
    assert len(df) > 0
    assert (df['symbol'] == 'AAPL').all()
    
    # Verify data quality
    assert df['O'].notna().all()
    assert df['H'].notna().all() 
    assert df['L'].notna().all()
    assert df['C'].notna().all()
    assert (df['H'] >= df['L']).all()  # High >= Low
    assert (df['H'] >= df['O']).all()  # High >= Open
    assert (df['H'] >= df['C']).all()  # High >= Close
    assert (df['L'] <= df['O']).all()  # Low <= Open
    assert (df['L'] <= df['C']).all()  # Low <= Close


def test_load_yfinance_date_range():
    """Test yfinance with specific date range"""
    start_date = "2023-01-01"
    end_date = "2023-02-01"
    
    df = load_yfinance("MSFT", start=start_date, end=end_date)
    
    # Verify date range (handle timezone-aware timestamps)
    start_dt = pd.to_datetime(start_date).tz_localize('US/Eastern')
    end_dt = pd.to_datetime(end_date).tz_localize('US/Eastern')
    assert df.index.min() >= start_dt
    assert df.index.max() <= end_dt
    assert len(df) > 0
    assert (df['symbol'] == 'MSFT').all()


def test_load_yfinance_crypto():
    """Test yfinance with cryptocurrency"""
    # Use short period for crypto testing
    df = load_yfinance("BTC-USD", period="1mo")
    
    assert len(df) > 0
    assert (df['symbol'] == 'BTC-USD').all()
    assert all(col in df.columns for col in ['O', 'H', 'L', 'C', 'V'])
    
    # Bitcoin prices should be reasonable (> $1000)
    assert (df['C'] > 1000).all()


def test_load_yfinance_multiple_symbols():
    """Test loading multiple symbols simultaneously"""
    symbols = ["AAPL", "GOOGL", "MSFT"]
    
    # Use short period for faster testing
    df = load_yfinance_multiple(symbols, period="1mo")
    
    # Verify MultiIndex structure
    assert isinstance(df.index, pd.MultiIndex)
    assert df.index.names == ['date', 'symbol']
    
    # Verify all symbols are present
    available_symbols = set(df.index.get_level_values('symbol'))
    assert all(symbol in available_symbols for symbol in symbols)
    
    # Verify data structure
    assert all(col in df.columns for col in ['O', 'H', 'L', 'C', 'V'])
    assert len(df) > 0


def test_load_yfinance_different_intervals():
    """Test different time intervals"""
    # Test weekly data
    df_weekly = load_yfinance("AAPL", period="3mo", interval="1wk")
    assert len(df_weekly) > 0
    assert (df_weekly['symbol'] == 'AAPL').all()
    
    # Weekly data should have fewer points than daily
    df_daily = load_yfinance("AAPL", period="3mo", interval="1d")
    assert len(df_weekly) < len(df_daily)


def test_yfinance_data_consistency():
    """Test that yfinance data is consistent and reasonable"""
    df = load_yfinance("SPY", period="2mo")  # Use SPY ETF for stable data
    
    # Test basic data consistency
    assert len(df) > 30  # Should have reasonable amount of data
    
    # Test that prices are positive
    assert (df[['O', 'H', 'L', 'C']] > 0).all().all()
    
    # Test OHLC relationships
    assert (df['H'] >= df['O']).all()
    assert (df['H'] >= df['C']).all()
    assert (df['L'] <= df['O']).all()
    assert (df['L'] <= df['C']).all()
    assert (df['H'] >= df['L']).all()
    
    # Test that consecutive prices don't have extreme jumps (> 50% in one day)
    price_changes = df['C'].pct_change().abs()
    extreme_changes = price_changes > 0.5
    # Allow a few extreme changes but not too many
    assert extreme_changes.sum() < len(df) * 0.05  # Less than 5% of days


@pytest.mark.parametrize("symbol,period", [
    ("AAPL", "1mo"),
    ("GOOGL", "1mo"), 
    ("TSLA", "1mo"),
    ("SPY", "1mo"),
])
def test_yfinance_parametrized(symbol, period):
    """Parametrized test for various symbols"""
    df = load_yfinance(symbol, period=period)
    
    assert len(df) > 0
    assert (df['symbol'] == symbol).all()
    assert all(col in df.columns for col in ['O', 'H', 'L', 'C', 'V'])
    assert df.index.is_monotonic_increasing  # Dates should be sorted
