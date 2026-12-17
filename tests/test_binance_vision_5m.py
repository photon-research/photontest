"""Focused tests for Binance Vision interval-aware 5m support."""

from datetime import date, datetime, timedelta, timezone
import io
import json
import zipfile

import pandas as pd

from photontest.data_sources.binance_vision import (
    BinanceVisionProvider,
    _build_url,
    _get_cache_path,
    _get_manifest_path,
    merge_symbol_data,
    parse_kline_csv,
    plan_downloads,
)


def _csv_payload(start: datetime, count: int, step_minutes: int = 5) -> bytes:
    rows = []
    for i in range(count):
        opened = start + timedelta(minutes=step_minutes * i)
        open_ms = int(opened.timestamp() * 1000)
        close_ms = open_ms + 5 * 60 * 1000 - 1
        value = 100.0 + i
        rows.append(
            f"{open_ms},{value},{value + 2},{value - 1},{value + 1},"
            f"{10 + i},{close_ms},{1000 + i},10,5,500,0"
        )
    return ("\n".join(rows) + "\n").encode()


def test_5m_url_and_interval_scoped_cache_paths(tmp_path, monkeypatch):
    from photontest.utils import paths

    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
    url = _build_url("um", "BTCUSDT", "daily", "2024-01-15", interval="5m")

    assert url == (
        "https://data.binance.vision/data/futures/um/daily/klines/"
        "BTCUSDT/5m/BTCUSDT-5m-2024-01-15.zip"
    )
    assert str(_get_cache_path("um", "5m")).endswith("binance_vision/um/5m")
    assert str(_get_manifest_path("um", "5m")).endswith(
        "binance_vision/um/5m/manifest.json"
    )
    paths.clear_data_dir_cache()


def test_5m_parse_keeps_utc_open_timestamps():
    parsed = parse_kline_csv(
        _csv_payload(datetime(2024, 1, 1, tzinfo=timezone.utc), 288),
        interval="5m",
    )

    assert len(parsed) == 288
    assert parsed.index.name == "timestamp"
    assert str(parsed.index.tz) == "UTC"
    assert parsed.index[0] == pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    assert parsed.index[-1] == pd.Timestamp("2024-01-01 23:55:00", tz="UTC")
    assert parsed.iloc[0]["C"] == 101.0


def test_5m_merge_deduplicates_by_full_timestamp():
    first = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    second = pd.Timestamp("2024-01-01 00:05:00", tz="UTC")
    existing = pd.DataFrame({"C": [101.0, 102.0]}, index=[first, second])
    replacement = pd.DataFrame({"C": [999.0]}, index=[first])

    merged = merge_symbol_data(existing, replacement, interval="5m")

    assert list(merged.index) == [first, second]
    assert merged.loc[first, "C"] == 999.0


def test_5m_download_wrapper_parses_zip_with_utc_timestamps(monkeypatch):
    from urllib.request import Request

    csv_bytes = _csv_payload(datetime(2024, 1, 1, tzinfo=timezone.utc), 2)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("BTCUSDT-5m-2024-01-01.csv", csv_bytes)

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return archive.getvalue()

    seen = {}

    def fake_urlopen(request: Request, timeout: float):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    from photontest.data_sources.binance_vision import download_and_parse

    parsed = download_and_parse(
        "https://example.invalid/BTCUSDT-5m-2024-01-01.zip", interval="5m"
    )

    assert seen["url"].endswith("BTCUSDT-5m-2024-01-01.zip")
    assert parsed is not None
    assert str(parsed.index.tz) == "UTC"
    assert len(parsed) == 2


def test_5m_download_plan_uses_interval_in_archive_urls():
    plan = plan_downloads(
        "BTCUSDT",
        "um",
        date(2024, 1, 1),
        date(2024, 1, 31),
        interval="5m",
    )

    assert len(plan.monthly_urls) == 1
    assert "/5m/" in plan.monthly_urls[0][0]
    assert "-5m-2024-01.zip" in plan.monthly_urls[0][0]


def test_5m_provider_load_preserves_utc_timestamps_and_interval_namespace(
    tmp_path, monkeypatch
):
    from photontest.utils import paths

    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
    symbol_dir = tmp_path / "binance_vision" / "um" / "5m" / "symbols"
    symbol_dir.mkdir(parents=True)
    frame = parse_kline_csv(
        _csv_payload(datetime(2024, 1, 1, tzinfo=timezone.utc), 2),
        interval="5m",
    )
    frame.to_parquet(symbol_dir / "BTCUSDT.parquet")

    provider = BinanceVisionProvider(market="um", interval="5m")
    provider._save_manifest(
        {
            "schema_version": 1,
            "market": "um",
            "interval": "5m",
            "symbols": ["BTCUSDT"],
            "symbol_ranges": {"BTCUSDT": {"start": "2024-01-01", "end": "2024-01-01"}},
            "last_sync_at": None,
        }
    )

    loaded = provider.load("2024-01-01", "2024-01-01", symbols=["BTCUSDT"])

    assert provider.interval == "5m"
    assert loaded.index.names == ["timestamp", "symbol"]
    assert str(loaded.index.get_level_values("timestamp").tz) == "UTC"
    assert len(loaded) == 2
    assert loaded.attrs["data_provenance"]["interval"] == "5m"
    paths.clear_data_dir_cache()


def test_5m_sync_threads_interval_and_writes_date_manifest(tmp_path, monkeypatch):
    from photontest.utils import paths
    from photontest.data_sources.binance_vision import DownloadPlan
    import photontest.data_sources.binance_vision as binance_vision

    paths.clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
    provider = BinanceVisionProvider(market="um", interval="5m")
    start = date.today() - timedelta(days=3)
    observed = {}

    def fake_plan(symbol, market, start_date, end_date, cached_end=None, interval="1d"):
        observed["plan_interval"] = interval
        return DownloadPlan(
            symbol=symbol,
            monthly_urls=[],
            daily_urls=[("https://example.invalid/data.zip", start.isoformat())],
        )

    def fake_download(url, timeout=30.0, interval="1d"):
        observed["download_interval"] = interval
        frame = parse_kline_csv(
            _csv_payload(datetime(start.year, start.month, start.day, tzinfo=timezone.utc), 1),
            interval="5m",
        )
        return frame, 10

    monkeypatch.setattr(binance_vision, "plan_downloads", fake_plan)
    monkeypatch.setattr(binance_vision, "download_and_parse_with_size", fake_download)

    report = provider.ensure_synced(
        start_date=start.isoformat(),
        end_date=start.isoformat(),
        symbols=["BTCUSDT"],
    )

    with (tmp_path / "binance_vision" / "um" / "5m" / "manifest.json").open() as fh:
        manifest = json.load(fh)
    assert report.success
    assert observed == {"plan_interval": "5m", "download_interval": "5m"}
    assert manifest["interval"] == "5m"
    assert manifest["symbol_ranges"]["BTCUSDT"] == {
        "start": start.isoformat(),
        "end": start.isoformat(),
    }
    paths.clear_data_dir_cache()


def test_1d_parse_golden_remains_date_normalized():
    parsed = parse_kline_csv(
        _csv_payload(
            datetime(2024, 1, 1, tzinfo=timezone.utc),
            2,
            step_minutes=24 * 60,
        )
    )

    assert list(parsed.index) == [date(2024, 1, 1), date(2024, 1, 2)]
    assert parsed.index.name == "date"
    assert list(parsed.columns) == ["O", "H", "L", "C", "V", "QV"]
