import pandas as pd
import pytest


def test_seed_initialization_writes_manifest_and_parquet(tmp_path, monkeypatch):
    from photontest.utils.paths import clear_data_dir_cache
    clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

    seed_csv = tmp_path / "seed.csv"
    seed_csv.write_text(
        "date,symbol,open,high,low,close,volume,market_cap\n"
        "2024-01-01,BTCUSDT,100,110,90,105,1000,1\n"
        "2024-01-02,BTCUSDT,105,115,95,110,1200,1\n"
        "2024-01-01,ETHUSDT,50,55,45,52,2000,2\n"
    )

    from photontest.data_sources.binance_vision_seed import ensure_seed_cache_initialized
    report = ensure_seed_cache_initialized(market="um", seed_csv_path=seed_csv)
    assert report["initialized"] is True
    assert report["symbols"] == 2
    assert report["rows"] == 3

    # Verify manifest exists
    manifest_path = tmp_path / "binance_vision" / "um" / "1d" / "manifest.json"
    assert manifest_path.exists()

    # Verify parquet files exist
    btc_path = tmp_path / "binance_vision" / "um" / "1d" / "symbols" / "BTCUSDT.parquet"
    eth_path = tmp_path / "binance_vision" / "um" / "1d" / "symbols" / "ETHUSDT.parquet"
    assert btc_path.exists()
    assert eth_path.exists()

    btc = pd.read_parquet(btc_path)
    assert "C" in btc.columns and "V" in btc.columns and "QV" in btc.columns
    assert len(btc) == 2

    # Provider can load from cache
    from photontest.data_sources.binance_vision import BinanceVisionProvider
    provider = BinanceVisionProvider(market="um")
    df = provider.load("2024-01-01", "2024-01-02", symbols=["BTCUSDT", "ETHUSDT"])
    assert isinstance(df.index, pd.MultiIndex)
    assert set(df.index.names) == {"date", "symbol"}
    assert set(df.index.get_level_values("symbol").unique()) == {"BTCUSDT", "ETHUSDT"}

    clear_data_dir_cache()


def test_seed_init_is_idempotent(tmp_path, monkeypatch):
    from photontest.utils.paths import clear_data_dir_cache
    clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

    seed_csv = tmp_path / "seed.csv"
    seed_csv.write_text(
        "date,symbol,open,high,low,close,volume\n"
        "2024-01-01,BTCUSDT,100,110,90,105,1000\n"
    )

    from photontest.data_sources.binance_vision_seed import ensure_seed_cache_initialized
    r1 = ensure_seed_cache_initialized(market="um", seed_csv_path=seed_csv)
    r2 = ensure_seed_cache_initialized(market="um", seed_csv_path=seed_csv)
    assert r1["initialized"] is True
    assert r2["initialized"] is False
    clear_data_dir_cache()


def test_seed_normalizes_lowercase_quote_volume_alias(tmp_path, monkeypatch):
    from photontest.utils import paths
    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

    seed_csv = tmp_path / "seed.csv"
    seed_csv.write_text(
        "date,symbol,open,high,low,close,volume,qv\n"
        "2024-01-01,BTCUSDT,100,110,90,105,1000,999999\n"
    )

    from photontest.data_sources.binance_vision_seed import ensure_seed_cache_initialized
    ensure_seed_cache_initialized(market="um", seed_csv_path=seed_csv)

    cached = pd.read_parquet(
        tmp_path / "binance_vision" / "um" / "1d" / "symbols" / "BTCUSDT.parquet"
    )
    assert cached.loc[cached.index[0], "QV"] == 999999
    paths.clear_data_dir_cache()


def test_seed_refuses_to_overwrite_unreadable_cache(tmp_path, monkeypatch):
    from photontest.utils import paths
    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

    seed_csv = tmp_path / "seed.csv"
    seed_csv.write_text(
        "date,symbol,open,high,low,close,volume\n"
        "2024-01-01,BTCUSDT,100,110,90,105,1000\n"
    )
    bad_path = (
        tmp_path / "binance_vision" / "um" / "1d" / "symbols" / "BTCUSDT.parquet"
    )
    bad_path.parent.mkdir(parents=True)
    bad_path.write_bytes(b"not a parquet file")

    from photontest.data_sources.binance_vision_seed import ensure_seed_cache_initialized
    with pytest.raises(ValueError, match="Refusing to overwrite unreadable cache"):
        ensure_seed_cache_initialized(market="um", seed_csv_path=seed_csv)
    assert bad_path.read_bytes() == b"not a parquet file"
    paths.clear_data_dir_cache()






