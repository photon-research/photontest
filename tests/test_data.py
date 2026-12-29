"""
Tests for data loading functionality
"""
import pytest
import pandas as pd
import numpy as np
import tempfile
import os
import photontest as pt
from photontest.data import load_csv, prepare_multiindex_data


def create_sample_csv(filename: str, symbol: str = "TEST", days: int = 100):
    """Helper to create sample OHLCV CSV data"""
    dates = pd.date_range('2020-01-01', periods=days, freq='D')
    np.random.seed(42)  # Reproducible data
    
    # Generate realistic OHLCV data
    close_prices = 100 + np.cumsum(np.random.randn(days) * 0.02)
    open_prices = close_prices * (1 + np.random.randn(days) * 0.001)
    high_spread = np.abs(np.random.randn(days)) * 0.01
    low_spread = np.abs(np.random.randn(days)) * 0.01
    data = {
        'date': dates,
        'open': open_prices,
        'high': np.maximum(open_prices, close_prices) * (1 + high_spread),
        'low': np.minimum(open_prices, close_prices) * (1 - low_spread),
        'close': close_prices,
        'volume': np.random.randint(1000, 10000, days)
    }
    
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    return df


def test_load_csv_basic():
    """Test basic CSV loading functionality"""
    tmp = tempfile.NamedTemporaryFile(suffix='.csv', delete=False)
    tmp.close()
    try:
        original_df = create_sample_csv(tmp.name)
        
        # Load the data
        loaded_df = load_csv(tmp.name, symbol='TEST')
        
        # Verify structure
        assert isinstance(loaded_df.index, pd.DatetimeIndex)
        assert 'symbol' in loaded_df.columns
        assert all(col in loaded_df.columns for col in ['O', 'H', 'L', 'C', 'V'])
        assert len(loaded_df) == 100
        assert (loaded_df['symbol'] == 'TEST').all()
    finally:
        os.unlink(tmp.name)


def test_load_csv_missing_columns():
    """Test error handling for missing required columns"""
    tmp = tempfile.NamedTemporaryFile(suffix='.csv', delete=False)
    tmp.close()
    try:
        # Create CSV with missing 'close' column
        df = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=10),
            'open': range(10),
            'high': range(10),
            'low': range(10),
            # Missing 'close'
        })
        df.to_csv(tmp.name, index=False)
        
        with pytest.raises(ValueError, match="has no column for the close"):
            load_csv(tmp.name)
    finally:
        os.unlink(tmp.name)


def test_load_csv_auto_symbol():
    """Test automatic symbol detection from filename"""
    tmp = tempfile.NamedTemporaryFile(suffix='.csv', delete=False, prefix='AAPL_')
    tmp.close()
    try:
        create_sample_csv(tmp.name)
        
        loaded_df = load_csv(tmp.name)  # No symbol provided
        
        # Should derive symbol from filename
        assert 'symbol' in loaded_df.columns
        assert len(loaded_df['symbol'].unique()) == 1
    finally:
        os.unlink(tmp.name)


def test_prepare_multiindex_data():
    """Test combining multiple DataFrames into MultiIndex format"""
    # Create test data for multiple symbols
    with tempfile.TemporaryDirectory() as tmpdir:
        symbols = ['AAPL', 'GOOGL', 'MSFT']
        dfs = []
        
        for symbol in symbols:
            filepath = os.path.join(tmpdir, f'{symbol}.csv')
            create_sample_csv(filepath, symbol, days=50)
            df = load_csv(filepath, symbol=symbol)
            dfs.append(df)
        
        # Combine into MultiIndex
        combined = prepare_multiindex_data(dfs)
        
        # Verify structure
        assert isinstance(combined.index, pd.MultiIndex)
        assert combined.index.names == ['date', 'symbol']
        assert len(combined) == 150  # 50 days * 3 symbols
        assert set(combined.index.get_level_values('symbol')) == set(symbols)


@pytest.mark.parametrize("columns", ["Date,Open,High,Low,Close,Volume", "date,symbol,open,high,low,close,volume", "Date,Symbol,Open,High,Low,Close,Volume"])
def test_a_csv_saved_from_yahoo_loads_with_its_small_faults_repaired(tmp_path, columns):
    """yfinance's adjusted prices hold a few closes a hair above the high. A bar that is far off is still refused."""
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.models import RunSpec

    path, name = tmp_path / "SPY.csv", "SPY," if "ymbol" in columns else ""
    load = lambda: load_data(RunSpec("x", str(path), "1900-01-01", "2100-01-01", engine_options={}))
    path.write_text(f"{columns}\n2024-01-02,{name}100,101,99,100,5\n2024-01-03,{name}100,101,99,101.5,5\n")
    with pytest.warns(UserWarning, match=r"SPY.csv: 1 bar\(s\) had the open or close outside the high-low range \((SPY )?2024-01-03"):
        frame = load()
    assert frame["H"].tolist() == [101, 101.5] and frame["L"].tolist() == [99, 99] and frame["C"].tolist() == [100, 101.5]
    path.write_text(f"{columns}\n2024-01-02,{name}100,101,99,100,5\n2024-01-03,{name}100,101,99,103,5\n")
    rule = pt.AdvancedStrategy(name="S", side="long", entry_setup="C > 0", exit_rule="0", qty_type="shares", quantity=1)
    with pytest.raises(ValueError, match="violates OHLC invariants"):
        pt.run_backtest(rule, load(), 1000.0, options={"core": "rust_only"})
