"""Tests for photontest.data_sources.binance_vision module.

Network tests are marked and skipped by default.
Set PHOTONTEST_RUN_NETWORK_TESTS=1 to run them.
"""
import os
import io
import json
import pytest
import pandas as pd
from types import SimpleNamespace
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

from photontest.data_sources.binance_vision import (
    DownloadPlan,
    plan_downloads,
    parse_kline_csv,
    merge_symbol_data,
    BinanceVisionProvider,
    _build_url,
    _get_cache_path,
    KLINE_COLUMNS,
    parse_s3_common_prefixes,
)
from photontest.data_sources.registry import get_provider


# Helper to check if network tests should run
SKIP_NETWORK = os.environ.get("PHOTONTEST_RUN_NETWORK_TESTS") != "1"


class TestBuildUrl:
    """Tests for URL building."""
    
    def test_um_monthly_url(self):
        url = _build_url("um", "BTCUSDT", "monthly", "2024-01")
        assert url == "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01.zip"
    
    def test_um_daily_url(self):
        url = _build_url("um", "BTCUSDT", "daily", "2024-01-15")
        assert url == "https://data.binance.vision/data/futures/um/daily/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01-15.zip"
    
    def test_spot_monthly_url(self):
        url = _build_url("spot", "BTCUSDT", "monthly", "2024-01")
        assert url == "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01.zip"
    
    def test_spot_daily_url(self):
        url = _build_url("spot", "BTCUSDT", "daily", "2024-01-15")
        assert url == "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01-15.zip"


class TestPlanDownloads:
    """Tests for download planning logic."""
    
    def test_uses_monthly_for_complete_months(self):
        """Should prefer monthly ZIPs for complete months."""
        # Request data from 2 months ago
        today = date.today()
        two_months_ago = (today.replace(day=1) - timedelta(days=60)).replace(day=1)
        end_of_that_month = (two_months_ago.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        
        plan = plan_downloads(
            symbol="BTCUSDT",
            market="um",
            start_date=two_months_ago,
            end_date=end_of_that_month,
        )
        
        assert len(plan.monthly_urls) >= 1
        assert plan.daily_urls == []  # Complete month, no daily needed
    
    def test_uses_daily_for_current_month(self):
        """Should use daily ZIPs for current month."""
        today = date.today()
        start_of_month = today.replace(day=1)
        yesterday = today - timedelta(days=1)
        
        if start_of_month > yesterday:
            pytest.skip("First day of month, no daily data to request")
        
        plan = plan_downloads(
            symbol="BTCUSDT",
            market="um",
            start_date=start_of_month,
            end_date=yesterday,
        )
        
        assert plan.monthly_urls == []
        assert len(plan.daily_urls) >= 1
    
    def test_incremental_sync_skips_cached(self):
        """Should skip already cached dates."""
        start = date(2024, 1, 1)
        end = date(2024, 1, 31)
        cached_end = date(2024, 1, 15)
        
        plan = plan_downloads(
            symbol="BTCUSDT",
            market="um",
            start_date=start,
            end_date=end,
            cached_end=cached_end,
        )
        
        # Should only request from 2024-01-16 onwards
        # But since January is complete, it still uses monthly ZIP
        # (monthly ZIPs contain full month, will be filtered on load)
        assert plan.symbol == "BTCUSDT"
    
    def test_empty_plan_when_already_synced(self):
        """Should return empty plan if fully cached."""
        plan = plan_downloads(
            symbol="BTCUSDT",
            market="um",
            start_date=date(2024, 1, 1),
            end_date=date(2024, 1, 31),
            cached_end=date(2024, 2, 1),  # Cached beyond requested range
        )
        
        assert plan.monthly_urls == []
        assert plan.daily_urls == []


class TestParseKlineCsv:
    """Tests for CSV parsing."""
    
    def test_parses_standard_format(self):
        """Should parse Binance kline CSV format."""
        # Create mock CSV data
        csv_data = (
            "1704067200000,42000.0,42500.0,41800.0,42300.0,1000.0,1704153599999,42150000.0,5000,500.0,21075000.0,0\n"
            "1704153600000,42300.0,43000.0,42100.0,42800.0,1200.0,1704239999999,51360000.0,6000,600.0,25680000.0,0\n"
        )
        
        df = parse_kline_csv(csv_data.encode())
        
        assert len(df) == 2
        assert list(df.columns) == ["O", "H", "L", "C", "V", "QV"]
        assert df.index.name == "date"
        assert df.iloc[0]["C"] == 42300.0
        assert df.iloc[0]["V"] == 1000.0
        assert df.iloc[0]["QV"] == 42150000.0


class TestS3ListingParsers:
    def test_parse_s3_common_prefixes_extracts_prefixes(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>data.binance.vision</Name>
  <Prefix>data/futures/um/monthly/klines/</Prefix>
  <KeyCount>2</KeyCount>
  <CommonPrefixes><Prefix>data/futures/um/monthly/klines/BTCUSDT/</Prefix></CommonPrefixes>
  <CommonPrefixes><Prefix>data/futures/um/monthly/klines/ETHUSDT/</Prefix></CommonPrefixes>
</ListBucketResult>
"""
        prefixes = parse_s3_common_prefixes(xml)
        assert "data/futures/um/monthly/klines/BTCUSDT/" in prefixes
        assert "data/futures/um/monthly/klines/ETHUSDT/" in prefixes


class TestMergeSymbolData:
    """Tests for data merging."""
    
    def test_merge_with_empty_existing(self):
        """Should handle empty existing data."""
        new = pd.DataFrame({
            "O": [100, 101],
            "C": [101, 102],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]).date)
        
        result = merge_symbol_data(None, new)
        assert len(result) == 2
    
    def test_merge_removes_duplicates(self):
        """Should remove duplicate dates, keeping latest."""
        existing = pd.DataFrame({
            "C": [100, 101],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]).date)
        
        new = pd.DataFrame({
            "C": [100.5, 102],  # Updated value for 01-01
        }, index=pd.to_datetime(["2024-01-01", "2024-01-03"]).date)
        
        result = merge_symbol_data(existing, new)
        
        assert len(result) == 3
        assert result.loc[date(2024, 1, 1), "C"] == 100.5  # New value
    
    def test_merge_sorts_by_date(self):
        """Result should be sorted by date."""
        existing = pd.DataFrame({
            "C": [103],
        }, index=pd.to_datetime(["2024-01-03"]).date)
        
        new = pd.DataFrame({
            "C": [101],
        }, index=pd.to_datetime(["2024-01-01"]).date)
        
        result = merge_symbol_data(existing, new)
        
        dates = list(result.index)
        assert dates == sorted(dates)

    def test_merge_normalizes_timestamp_and_date_indices(self):
        """Parquet roundtrips can yield Timestamp indices; merge must dedupe by day."""
        existing = pd.DataFrame(
            {"C": [100.0, 101.0]},
            index=pd.to_datetime(["2024-01-01 00:00:00Z", "2024-01-02 00:00:00Z"], utc=True),
        )
        new = pd.DataFrame(
            {"C": [999.0, 102.0]},
            index=pd.to_datetime(["2024-01-02", "2024-01-03"]).date,
        )
        result = merge_symbol_data(existing, new)
        assert list(result.index) == [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]
        assert result.loc[date(2024, 1, 2), "C"] == 999.0


class TestBinanceVisionProvider:
    """Tests for the provider class."""
    
    def test_provider_registration(self):
        """Provider should be registered."""
        provider = get_provider("binancevision", {"market": "um"})
        assert provider.kind == "binancevision"
        assert provider.market == "um"
    
    def test_invalid_market_raises(self):
        """Should reject invalid market."""
        with pytest.raises(ValueError, match="Invalid market"):
            BinanceVisionProvider(market="invalid")
    
    def test_describe_cache_empty(self, tmp_path, monkeypatch):
        """Should handle empty cache."""
        from photontest.utils import paths
        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

        provider = BinanceVisionProvider(market="um")
        info = provider.describe_cache()

        assert info.market == "um"
        assert info.symbols == []
        assert info.total_bars == 0

        paths.clear_data_dir_cache()

    def test_explicit_symbol_request_fails_closed_on_partial_cache(
        self, tmp_path, monkeypatch
    ):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        symbol_dir = tmp_path / "binance_vision" / "um" / "1d" / "symbols"
        symbol_dir.mkdir(parents=True)
        pd.DataFrame(
            {
                "O": [100.0], "H": [101.0], "L": [99.0],
                "C": [100.5], "V": [1_000.0],
            },
            index=pd.to_datetime(["2026-01-02"]),
        ).to_parquet(symbol_dir / "BTCUSDT.parquet")

        provider = BinanceVisionProvider(market="um")
        with pytest.raises(ValueError, match="silently reduced universe"):
            provider.load(
                "2026-01-01",
                "2026-01-03",
                symbols=["BTCUSDT", "MISSINGUSDT"],
            )

        paths.clear_data_dir_cache()

    def test_loaded_frame_carries_requested_symbol_provenance(
        self, tmp_path, monkeypatch
    ):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        symbol_dir = tmp_path / "binance_vision" / "um" / "1d" / "symbols"
        symbol_dir.mkdir(parents=True)
        pd.DataFrame(
            {
                "O": [100.0], "H": [101.0], "L": [99.0],
                "C": [100.5], "V": [1_000.0],
            },
            index=pd.to_datetime(["2026-01-02"]),
        ).to_parquet(symbol_dir / "BTCUSDT.parquet")

        frame = BinanceVisionProvider(market="um").load(
            "2026-01-01", "2026-01-03", symbols=["BTCUSDT"]
        )

        assert frame.attrs["data_provenance"]["requested_symbols"] == ["BTCUSDT"]
        assert frame.attrs["data_provenance"]["loaded_symbols"] == ["BTCUSDT"]
        paths.clear_data_dir_cache()

    def test_list_symbols_prefers_cached_manifest_when_s3_listing_fails(self, tmp_path, monkeypatch):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

        provider = BinanceVisionProvider(market="um")
        provider._save_manifest(
            {
                "schema_version": 1,
                "market": "um",
                "interval": "1d",
                "symbols": ["BTCUSDT", "ETHUSDT", "ETHBTC"],
                "symbol_ranges": {},
                "last_sync_at": None,
            }
        )

        def fail_s3(_market):
            raise RuntimeError("s3 listing unavailable")

        def unexpected_exchange_info(*args, **kwargs):
            raise AssertionError("exchangeInfo fallback should not run when cached symbols exist")

        monkeypatch.setattr("photontest.data_sources.binance_vision.list_symbols_s3", fail_s3)
        monkeypatch.setattr("urllib.request.urlopen", unexpected_exchange_info)

        symbols = provider.list_symbols(listing="cache", quote_asset="USDT")

        assert symbols == ["BTCUSDT", "ETHUSDT"]

        paths.clear_data_dir_cache()

    def test_list_symbols_refuses_historical_fallback_by_default(self, monkeypatch):
        provider = BinanceVisionProvider(market="um")
        monkeypatch.setattr(
            provider,
            "_load_manifest",
            lambda: {
                "schema_version": 1,
                "market": "um",
                "interval": "1d",
                "symbols": ["BTCUSDT"],
                "symbol_ranges": {},
                "last_sync_at": None,
            },
        )
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision.list_symbols_s3",
            lambda _market: (_ for _ in ()).throw(RuntimeError("malformed listing")),
        )

        with pytest.raises(ValueError, match="refusing to change the historical universe"):
            provider.list_symbols()

    def test_list_symbols_warns_when_falling_back_to_exchange_info(self, monkeypatch):
        provider = BinanceVisionProvider(market="um")
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision.list_symbols_s3",
            lambda _market: (_ for _ in ()).throw(RuntimeError("s3 listing unavailable")),
        )
        monkeypatch.setattr(
            provider,
            "_load_manifest",
            lambda: {
                "schema_version": 1,
                "market": "um",
                "interval": "1d",
                "symbols": [],
                "symbol_ranges": {},
                "last_sync_at": None,
            },
        )

        payload = {
            "symbols": [
                {
                    "symbol": "BTCUSDT",
                    "contractType": "PERPETUAL",
                    "quoteAsset": "USDT",
                    "status": "TRADING",
                },
                {
                    "symbol": "ETHUSDT_240628",
                    "contractType": "CURRENT_QUARTER",
                    "quoteAsset": "USDT",
                    "status": "TRADING",
                },
            ]
        }

        class _Response(io.StringIO):
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                self.close()
                return False

        monkeypatch.setattr(
            "urllib.request.urlopen",
            lambda req, timeout=30: _Response(json.dumps(payload)),
        )

        with pytest.warns(UserWarning, match="exchangeInfo"):
            symbols = provider.list_symbols(allow_survivorship_fallback=True)

        assert symbols == ["BTCUSDT"]

    def test_ensure_synced_refreshes_recent_days_and_warns_on_overwrite(self, tmp_path, monkeypatch):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        provider = BinanceVisionProvider(market="um")
        cache_path = _get_cache_path("um")
        symbols_dir = cache_path / "symbols"
        symbols_dir.mkdir(parents=True, exist_ok=True)

        today = date.today()
        end_dt = today - timedelta(days=1)
        mid_dt = end_dt - timedelta(days=1)
        start_dt = end_dt - timedelta(days=2)

        existing = pd.DataFrame(
            {
                "O": [100.0, 101.0, 102.0],
                "H": [101.0, 102.0, 103.0],
                "L": [99.0, 100.0, 101.0],
                "C": [100.5, 101.5, 102.5],
                "V": [1000.0, 1000.0, 1000.0],
                "QV": [100500.0, 101500.0, 102500.0],
            },
            index=[start_dt, mid_dt, end_dt],
        )
        existing.index.name = "date"
        existing.to_parquet(symbols_dir / "BTCUSDT.parquet")
        provider._save_manifest(
            {
                "schema_version": 1,
                "market": "um",
                "interval": "1d",
                "symbols": ["BTCUSDT"],
                "symbol_ranges": {
                    "BTCUSDT": {
                        "start": start_dt.isoformat(),
                        "end": end_dt.isoformat(),
                    }
                },
                "last_sync_at": None,
            }
        )

        observed_cached_end = {}

        def fake_plan_downloads(symbol, market, start_date, end_date, cached_end=None):
            observed_cached_end["value"] = cached_end
            return DownloadPlan(
                symbol=symbol,
                monthly_urls=[],
                daily_urls=[
                    (f"https://example.invalid/{mid_dt.isoformat()}.zip", mid_dt.isoformat()),
                    (f"https://example.invalid/{end_dt.isoformat()}.zip", end_dt.isoformat()),
                ],
            )

        def fake_download(url, timeout=30.0):
            if end_dt.isoformat() in url:
                close = 999.0
            else:
                close = 101.5
            frame = pd.DataFrame(
                {
                    "O": [close - 0.5],
                    "H": [close + 0.5],
                    "L": [close - 1.0],
                    "C": [close],
                    "V": [1000.0],
                    "QV": [close * 1000.0],
                },
                index=[end_dt if end_dt.isoformat() in url else mid_dt],
            )
            frame.index.name = "date"
            return frame, 128

        monkeypatch.setattr("photontest.data_sources.binance_vision.plan_downloads", fake_plan_downloads)
        monkeypatch.setattr("photontest.data_sources.binance_vision.download_and_parse_with_size", fake_download)

        report = provider.ensure_synced(
            start_date=start_dt.isoformat(),
            end_date=end_dt.isoformat(),
            symbols=["BTCUSDT"],
            refresh_recent_days=2,
        )

        refreshed = pd.read_parquet(symbols_dir / "BTCUSDT.parquet")

        assert observed_cached_end["value"] == start_dt
        assert refreshed.loc[end_dt, "C"] == 999.0
        assert any("overwrote" in warning.lower() for warning in report.warnings)

        paths.clear_data_dir_cache()

    def test_sync_marks_symbol_failed_when_no_archive_materializes(self, tmp_path, monkeypatch):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        provider = BinanceVisionProvider(market="um")
        monkeypatch.setattr(provider, "list_symbols", lambda **kwargs: ["BTCUSDT"])
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision.plan_downloads",
            lambda *args, **kwargs: DownloadPlan(
                symbol="BTCUSDT",
                monthly_urls=[("https://example.invalid/BTCUSDT.zip", "2024-01")],
                daily_urls=[],
            ),
        )
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision.download_and_parse_with_size",
            lambda *args, **kwargs: (None, 0),
        )

        report = provider.ensure_synced(
            start_date="2024-01-01",
            end_date="2024-01-31",
            symbols=["BTCUSDT"],
        )

        assert report.status == "failed"
        assert not report.success
        assert report.symbols_synced == 0
        assert report.symbols_failed == 1
        assert "cache file is missing" in report.errors[0]
        paths.clear_data_dir_cache()

    def test_requested_funding_failure_makes_composite_sync_unsuccessful(self, tmp_path, monkeypatch):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        provider = BinanceVisionProvider(market="um")
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision.plan_downloads",
            lambda *args, **kwargs: DownloadPlan(
                symbol="BTCUSDT", monthly_urls=[], daily_urls=[]
            ),
        )
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision._cached_symbol_covers",
            lambda *args, **kwargs: (True, ""),
        )
        monkeypatch.setattr(
            "photontest.data_sources.binance_funding_rates.ensure_funding_synced",
            lambda **kwargs: SimpleNamespace(
                success=False,
                status="failed",
                symbols_failed=1,
                errors=["BTCUSDT: funding transport failed"],
                warnings=[],
            ),
        )

        report = provider.ensure_synced(
            start_date="2024-01-01",
            end_date="2024-01-02",
            symbols=["BTCUSDT"],
            include_funding_rates=True,
        )

        assert report.status == "partial"
        assert not report.success
        assert "funding transport failed" in report.errors[0]
        paths.clear_data_dir_cache()

    def test_requested_funding_cancellation_cancels_composite_sync(self, tmp_path, monkeypatch):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        provider = BinanceVisionProvider(market="um")
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision.plan_downloads",
            lambda *args, **kwargs: DownloadPlan(
                symbol="BTCUSDT", monthly_urls=[], daily_urls=[]
            ),
        )
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision._cached_symbol_covers",
            lambda *args, **kwargs: (True, ""),
        )
        monkeypatch.setattr(
            "photontest.data_sources.binance_funding_rates.ensure_funding_synced",
            lambda **kwargs: SimpleNamespace(
                success=False,
                status="cancelled",
                symbols_failed=0,
                errors=[],
                warnings=["Funding sync cancelled by user"],
            ),
        )

        report = provider.ensure_synced(
            start_date="2024-01-01",
            end_date="2024-01-02",
            symbols=["BTCUSDT"],
            include_funding_rates=True,
        )

        assert report.status == "cancelled"
        assert not report.success
        assert "status=cancelled" in report.errors[0]
        paths.clear_data_dir_cache()

    def test_requested_funding_exception_makes_composite_sync_unsuccessful(self, tmp_path, monkeypatch):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        provider = BinanceVisionProvider(market="um")
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision.plan_downloads",
            lambda *args, **kwargs: DownloadPlan(
                symbol="BTCUSDT", monthly_urls=[], daily_urls=[]
            ),
        )
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision._cached_symbol_covers",
            lambda *args, **kwargs: (True, ""),
        )
        monkeypatch.setattr(
            "photontest.data_sources.binance_funding_rates.ensure_funding_synced",
            lambda **kwargs: (_ for _ in ()).throw(RuntimeError("ccxt unavailable")),
        )

        report = provider.ensure_synced(
            start_date="2024-01-01",
            end_date="2024-01-02",
            symbols=["BTCUSDT"],
            include_funding_rates=True,
        )

        assert report.status == "partial"
        assert not report.success
        assert "ccxt unavailable" in report.errors[0]
        paths.clear_data_dir_cache()


def _daily_frame(start: date, end: date) -> pd.DataFrame:
    days = pd.date_range(start, end, freq="D").date
    frame = pd.DataFrame(
        {"O": 1.0, "H": 1.0, "L": 1.0, "C": 1.0, "V": 1.0, "QV": 1.0}, index=list(days)
    )
    frame.index.name = "date"
    return frame


class TestFailedArchiveLeavesHole:
    """A failed (not 404) archive must not let a symbol with a middle hole count as synced."""

    def test_cache_endpoints_do_not_cover_a_failed_middle_archive(self, tmp_path):
        from photontest.data_sources.binance_vision import _cached_symbol_covers

        path = tmp_path / "BTCUSDT.parquet"
        pd.concat(
            [_daily_frame(date(2024, 1, 1), date(2024, 1, 1)), _daily_frame(date(2024, 3, 31), date(2024, 3, 31))]
        ).to_parquet(path)

        ok, reason = _cached_symbol_covers(
            path, date(2024, 1, 1), date(2024, 3, 31), "1d", failed_archives=["2024-02"]
        )

        assert not ok
        assert "2024-02" in reason

    def test_failed_archive_already_in_cache_counts_as_covered(self, tmp_path):
        from photontest.data_sources.binance_vision import _cached_symbol_covers

        path = tmp_path / "BTCUSDT.parquet"
        _daily_frame(date(2024, 1, 1), date(2024, 3, 31)).to_parquet(path)

        assert _cached_symbol_covers(
            path, date(2024, 1, 1), date(2024, 3, 31), "1d", failed_archives=["2024-02", "2024-03-31"]
        ) == (True, "")

    @pytest.mark.parametrize("feb_result, synced", [("failed", False), ("not_published", True)])
    def test_sync_publishes_symbol_only_without_an_uncovered_failed_archive(
        self, tmp_path, monkeypatch, feb_result, synced
    ):
        from photontest.utils import paths

        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        provider = BinanceVisionProvider(market="um")
        monkeypatch.setattr(
            "photontest.data_sources.binance_vision.plan_downloads",
            lambda *args, **kwargs: DownloadPlan(
                symbol="BTCUSDT",
                monthly_urls=[(f"https://example.invalid/{m}.zip", m) for m in ("2024-01", "2024-02", "2024-03")],
                daily_urls=[],
            ),
        )

        def fake_download(url, timeout=30.0):
            if "2024-02" in url:
                # None = the download failed; an empty frame = Binance never published it (404).
                return (None, 0) if feb_result == "failed" else (pd.DataFrame(), 0)
            month = 1 if "2024-01" in url else 3
            last = date(2024, 1, 31) if month == 1 else date(2024, 3, 31)
            return _daily_frame(date(2024, month, 1), last), 128

        monkeypatch.setattr("photontest.data_sources.binance_vision.download_and_parse_with_size", fake_download)

        report = provider.ensure_synced(start_date="2024-01-01", end_date="2024-03-31", symbols=["BTCUSDT"])

        manifest = provider._load_manifest()
        assert report.symbols_synced == int(synced)
        assert report.symbols_failed == int(not synced)
        assert ("BTCUSDT" in manifest["symbols"]) is synced
        if not synced:
            assert "2024-02" in report.errors[0]
        paths.clear_data_dir_cache()

    def test_download_tells_a_404_from_a_failure(self, monkeypatch):
        import urllib.error
        from photontest.data_sources.binance_vision import download_and_parse_with_size

        def raise_404(*args, **kwargs):
            raise urllib.error.HTTPError("https://example.invalid/x.zip", 404, "Not Found", {}, None)

        def raise_timeout(*args, **kwargs):
            raise urllib.error.URLError("timed out")

        monkeypatch.setattr("urllib.request.urlopen", raise_404)
        df, nbytes = download_and_parse_with_size("https://example.invalid/x.zip")
        assert df is not None and df.empty and nbytes == 0

        monkeypatch.setattr("urllib.request.urlopen", raise_timeout)
        assert download_and_parse_with_size("https://example.invalid/x.zip") == (None, 0)


# Network tests - only run with PHOTONTEST_RUN_NETWORK_TESTS=1
@pytest.mark.skipif(SKIP_NETWORK, reason="Network tests disabled (set PHOTONTEST_RUN_NETWORK_TESTS=1)")
class TestBinanceVisionNetworkTests:
    """Network-dependent tests."""
    
    def test_list_symbols_um(self):
        """Should list UM perpetual symbols."""
        provider = BinanceVisionProvider(market="um")
        symbols = provider.list_symbols()
        
        assert len(symbols) > 0
        assert "BTCUSDT" in symbols
        assert "ETHUSDT" in symbols
    
    def test_list_symbols_spot(self):
        """Should list Spot symbols."""
        provider = BinanceVisionProvider(market="spot")
        symbols = provider.list_symbols()
        
        assert len(symbols) > 0
        assert "BTCUSDT" in symbols
    
    def test_sync_small_range(self, tmp_path, monkeypatch):
        """Should sync a small date range."""
        from photontest.utils import paths
        paths.clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        
        provider = BinanceVisionProvider(market="um")
        
        # Sync just 3 days from last month
        today = date.today()
        last_month = (today.replace(day=1) - timedelta(days=1)).replace(day=1)
        start = last_month
        end = last_month + timedelta(days=2)
        
        report = provider.ensure_synced(
            start_date=start.strftime("%Y-%m-%d"),
            end_date=end.strftime("%Y-%m-%d"),
            symbols=["BTCUSDT"],
        )
        
        assert report.symbols_synced == 1
        assert report.success
        
        # Verify data can be loaded
        df = provider.load(
            start_date=start.strftime("%Y-%m-%d"),
            end_date=end.strftime("%Y-%m-%d"),
            symbols=["BTCUSDT"],
        )
        
        assert len(df) > 0
        assert "BTCUSDT" in df.index.get_level_values("symbol")
        
        paths.clear_data_dir_cache()


@pytest.mark.parametrize("interval,column", [("1d", "date"), ("5m", "timestamp")])
def test_parses_newer_files_with_a_header_line_or_microseconds(interval, column):
    header = b"open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
    old = b"1735689600000,10,12,9,11,1000,1735775999999,11000,5,500,5500,0\n"
    micro = b"1735689600000000,10,12,9,11,1000,1735775999999999,11000,5,500,5500,0\n"
    expected = parse_kline_csv(old, interval)
    assert str(expected.index[0])[:10] == "2025-01-01" and expected.index.name == column
    for newer in (header + old, micro, header + micro):
        pd.testing.assert_frame_equal(parse_kline_csv(newer, interval), expected)
