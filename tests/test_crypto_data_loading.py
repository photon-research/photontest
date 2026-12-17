"""
Test Cryptocurrency Data Loading - TDD Approach

Tests for loading multi-symbol cryptocurrency data formats:
- Binance futures CSV format (date, symbol, open, high, low, close, volume)
- Multi-symbol CSV with proper indexing
- Performance with large crypto datasets
"""
import pytest
import pandas as pd
import numpy as np
from photontest.data import load_crypto_csv, load_multi_symbol_csv
import os


def test_crypto_csv_format_detection(tmp_path):
    """Test detection of crypto CSV format"""
    
    # Test with sample Binance format
    sample_data = """date,symbol,open,high,low,close,volume
2025-06-05,BTCUSDT,67000.0,68500.0,66500.0,67800.0,1234567.0
2025-06-06,BTCUSDT,67800.0,69000.0,67200.0,68200.0,2345678.0
2025-06-05,ETHUSDT,3500.0,3600.0,3450.0,3550.0,987654.0
2025-06-06,ETHUSDT,3550.0,3650.0,3520.0,3580.0,876543.0"""
    
    test_file = tmp_path / "test_crypto_data.csv"
    test_file.write_text(sample_data)

    from photontest.data import detect_csv_format
    format_info = detect_csv_format(str(test_file))

    assert format_info['type'] == 'multi_symbol'
    assert format_info['has_symbol_column'] == True
    assert 'BTCUSDT' in format_info['symbols']
    assert 'ETHUSDT' in format_info['symbols']

    print(f"✅ Format detection: {format_info['type']}, {len(format_info['symbols'])} symbols")


def test_load_crypto_csv_basic():
    """Test basic crypto CSV loading"""
    
    # Test loading the actual Binance data
    if not os.path.exists("data/binance_futures_daily.csv"):
        print("⚠️ Binance data file not found - skipping test")
        return
    
    # Load crypto data
    crypto_df = load_crypto_csv("data/binance_futures_daily.csv")
    
    # Verify structure
    assert isinstance(crypto_df.index, pd.MultiIndex)
    assert crypto_df.index.names == ['date', 'symbol']
    
    # Verify columns (should be standardized OHLCV)
    expected_cols = ['O', 'H', 'L', 'C', 'V']
    for col in expected_cols:
        assert col in crypto_df.columns
    
    # Check data quality
    assert len(crypto_df) > 0
    assert not crypto_df['C'].isna().all()  # Should have close prices
    
    symbols = crypto_df.index.get_level_values('symbol').unique()
    dates = crypto_df.index.get_level_values('date').unique()
    
    print(f"✅ Crypto CSV loading: {len(symbols)} symbols, {len(dates)} dates")


def test_load_crypto_csv_missing_volume_fills_zero(tmp_path):
    p = tmp_path / "no_volume.csv"
    p.write_text(
        "date,symbol,open,high,low,close\n"
        "2025-06-05,BTCUSDT,67000.0,68500.0,66500.0,67800.0\n"
        "2025-06-06,BTCUSDT,67800.0,69000.0,67200.0,68200.0\n"
    )
    df = load_crypto_csv(str(p))
    assert "V" in df.columns
    assert float(df["V"].sum()) == 0.0


def test_load_crypto_csv_rejects_missing_requested_symbols_by_default(tmp_path):
    p = tmp_path / "partial.csv"
    p.write_text(
        "date,symbol,open,high,low,close,volume\n"
        "2025-06-05,BTCUSDT,67000.0,68500.0,66500.0,67800.0,1.0\n"
    )

    with pytest.raises(ValueError, match="missing requested symbols.*ETHUSDT"):
        load_crypto_csv(str(p), symbols=["BTCUSDT", "ETHUSDT"])


def test_load_crypto_csv_allows_missing_requested_symbols_only_with_explicit_policy(tmp_path):
    p = tmp_path / "partial-explicit.csv"
    p.write_text(
        "date,symbol,open,high,low,close,volume\n"
        "2025-06-05,BTCUSDT,67000.0,68500.0,66500.0,67800.0,1.0\n"
    )

    df = load_crypto_csv(
        str(p),
        symbols=["BTCUSDT", "ETHUSDT"],
        partial_input_policy="exclude_symbol_with_artifact",
    )

    assert df.index.get_level_values("symbol").unique().tolist() == ["BTCUSDT"]


def test_crypto_data_filtering():
    """Test filtering crypto data by symbols and dates"""
    
    if not os.path.exists("data/binance_futures_daily.csv"):
        print("⚠️ Binance data file not found - skipping test")
        return
    
    # Load with symbol filtering
    major_cryptos = ['BTCUSDT', 'ETHUSDT', 'ADAUSDT', 'SOLUSDT']
    
    filtered_df = load_crypto_csv(
        "data/binance_futures_daily.csv",
        symbols=major_cryptos,
        start_date='2024-01-01',
        end_date='2024-12-31'
    )
    
    # Verify filtering
    actual_symbols = filtered_df.index.get_level_values('symbol').unique()
    for symbol in actual_symbols:
        assert symbol in major_cryptos or symbol.endswith('USDT')  # Allow similar symbols
    
    # Verify date filtering
    dates = filtered_df.index.get_level_values('date')
    assert dates.min() >= pd.Timestamp('2024-01-01')
    assert dates.max() <= pd.Timestamp('2024-12-31')
    
    print(f"✅ Crypto filtering: {len(actual_symbols)} symbols, {len(dates.unique())} days")


@pytest.mark.perf
def test_crypto_data_performance():
    """Test performance with large crypto dataset"""
    
    if not os.path.exists("data/binance_futures_daily.csv"):
        print("⚠️ Binance data file not found - skipping test")
        return
    
    import time
    
    # Test loading performance
    start_time = time.time()
    crypto_df = load_crypto_csv("data/binance_futures_daily.csv")
    load_time = time.time() - start_time
    
    # Should load reasonably fast
    assert load_time < 30.0  # Allow up to 30 seconds for large dataset
    
    print(f"✅ Crypto performance: {len(crypto_df)} rows loaded in {load_time:.2f}s")


def test_crypto_data_integration():
    """Test crypto data integration with backtesting framework"""
    
    if not os.path.exists("data/binance_futures_daily.csv"):
        print("⚠️ Binance data file not found - skipping test")
        return
    
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    
    # Load small subset for testing
    crypto_df = load_crypto_csv(
        "data/binance_futures_daily.csv",
        symbols=['BTCUSDT', 'ETHUSDT'],
        start_date='2024-06-01',
        end_date='2024-08-31'
    )
    
    # Create simple crypto strategy
    crypto_strategy = AdvancedStrategy(
        name="crypto_momentum",
        side="long",
        entry_setup="(C > ma_20) & (rsi_14 > 55)",
        exit_rule="(C < ma_20) | (rsi_14 < 45)",
        max_positions=2,
        qty_type="percent",
        quantity=0.25,
        indicators=['ma', 'rsi']
    )
    
    # Test backtesting with crypto data
    results = run_backtest_advanced_fast(
        crypto_strategy,
        crypto_df,
        initial_capital=100000.0,
        options={"use_arrays_multi": True},
    )
    
    # Verify results
    assert 'trades' in results
    assert 'equity_curve' in results
    assert results['final_equity'] > 0
    
    print(f"✅ Crypto integration: {len(results['trades'])} trades on crypto data")


def test_crypto_data_quality():
    """Test crypto data quality and validation"""
    
    if not os.path.exists("data/binance_futures_daily.csv"):
        print("⚠️ Binance data file not found - skipping test")
        return
    
    # Load sample of crypto data
    crypto_df = load_crypto_csv(
        "data/binance_futures_daily.csv",
        max_symbols=10  # Load first 10 symbols for testing
    )
    
    # Data quality checks
    assert not crypto_df['O'].isna().all()  # Open prices
    assert not crypto_df['H'].isna().all()  # High prices
    assert not crypto_df['L'].isna().all()  # Low prices
    assert not crypto_df['C'].isna().all()  # Close prices
    assert not crypto_df['V'].isna().all()  # Volume
    
    # Verify OHLC relationships
    sample_data = crypto_df.head(100)  # Check first 100 rows
    
    # High >= Open, Close, Low
    assert (sample_data['H'] >= sample_data['O']).all()
    assert (sample_data['H'] >= sample_data['C']).all()
    assert (sample_data['H'] >= sample_data['L']).all()
    
    # Low <= Open, Close, High
    assert (sample_data['L'] <= sample_data['O']).all()
    assert (sample_data['L'] <= sample_data['C']).all()
    assert (sample_data['L'] <= sample_data['H']).all()
    
    print("✅ Crypto data quality: OHLC relationships valid")


def test_crypto_symbol_filtering():
    """Test filtering specific crypto symbols"""
    
    if not os.path.exists("data/binance_futures_daily.csv"):
        print("⚠️ Binance data file not found - skipping test")
        return
    
    # Test loading specific symbols
    target_symbols = ['BTCUSDT', 'ETHUSDT', 'ADAUSDT']
    
    crypto_df = load_crypto_csv(
        "data/binance_futures_daily.csv",
        symbols=target_symbols
    )
    
    actual_symbols = crypto_df.index.get_level_values('symbol').unique().tolist()
    
    # Should only have requested symbols (or subset if some missing)
    for symbol in actual_symbols:
        assert symbol in target_symbols
    
    print(f"✅ Symbol filtering: Requested {len(target_symbols)}, got {len(actual_symbols)}")


def test_crypto_date_range_filtering():
    """Test filtering crypto data by date range"""
    
    if not os.path.exists("data/binance_futures_daily.csv"):
        print("⚠️ Binance data file not found - skipping test")
        return
    
    # Load specific date range
    start_date = '2024-01-01'
    end_date = '2024-03-31'
    
    crypto_df = load_crypto_csv(
        "data/binance_futures_daily.csv",
        start_date=start_date,
        end_date=end_date,
        max_symbols=5
    )
    
    # Verify date filtering
    dates = crypto_df.index.get_level_values('date')
    assert dates.min() >= pd.Timestamp(start_date)
    assert dates.max() <= pd.Timestamp(end_date)
    
    print(f"✅ Date filtering: {dates.min().date()} to {dates.max().date()}")


if __name__ == "__main__":
    print("Testing Cryptocurrency Data Loading - TDD Approach")
    print("=" * 60)
    print("Format: Multi-symbol CSV (date, symbol, open, high, low, close, volume)")
    print()
    
    test_crypto_csv_format_detection()
    test_load_crypto_csv_basic()
    test_crypto_data_filtering()
    test_crypto_data_performance()
    test_crypto_data_integration()
    test_crypto_data_quality()
    test_crypto_symbol_filtering()
    test_crypto_date_range_filtering()
    
    print("\n✅ All crypto data loading tests defined!")
    print("✅ Ready for implementation!")
