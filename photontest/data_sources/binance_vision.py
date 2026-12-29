"""Binance Vision data source provider.

Downloads and caches klines from Binance Vision public data.
Supports UM (USDT-M futures) and Spot markets.

URL patterns:
- UM monthly: https://data.binance.vision/data/futures/um/monthly/klines/{SYMBOL}/1d/{SYMBOL}-1d-YYYY-MM.zip
- UM daily:   https://data.binance.vision/data/futures/um/daily/klines/{SYMBOL}/1d/{SYMBOL}-1d-YYYY-MM-DD.zip
- Spot monthly: https://data.binance.vision/data/spot/monthly/klines/{SYMBOL}/1d/{SYMBOL}-1d-YYYY-MM.zip
- Spot daily:   https://data.binance.vision/data/spot/daily/klines/{SYMBOL}/1d/{SYMBOL}-1d-YYYY-MM-DD.zip
- UM monthly 5m: https://data.binance.vision/data/futures/um/monthly/klines/{SYMBOL}/5m/{SYMBOL}-5m-YYYY-MM.zip
- UM daily 5m:   https://data.binance.vision/data/futures/um/daily/klines/{SYMBOL}/5m/{SYMBOL}-5m-YYYY-MM-DD.zip
"""
from __future__ import annotations
import io
import os
import re
import time
import warnings
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Callable, Sequence, Tuple, Any
from urllib.parse import urljoin
from xml.etree import ElementTree
import pandas as pd
import numpy as np

from photontest.data_sources.registry import (
    DataSourceProvider, SyncReport, CacheInfo, register_provider
)
from photontest.utils.paths import get_cache_dir
from photontest.utils.atomic_io import atomic_write_json, atomic_write_parquet, load_json_safe
from photontest.utils.lockfile import file_lock

# Base URL for Binance Vision data
BASE_URL = "https://data.binance.vision"
S3_LISTING_BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"

# Binance kline columns (from CSV in ZIP files)
KLINE_COLUMNS = [
    "open_time",  # Unix timestamp ms
    "O",          # Open
    "H",          # High
    "L",          # Low
    "C",          # Close
    "V",          # Volume (base asset)
    "close_time", # Unix timestamp ms
    "QV",         # Quote volume
    "trades",     # Number of trades
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]

# Columns to keep in cache
CACHE_COLUMNS = ["O", "H", "L", "C", "V", "QV"]

def _s3_list_url(prefix: str, delimiter: str = "/") -> str:
    # S3 list-type=2 supports CommonPrefixes with delimiter
    return f"{S3_LISTING_BASE}?list-type=2&prefix={prefix}&delimiter={delimiter}"


def _fetch_text(url: str, timeout: float = 30.0) -> str:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "photontest/1.0", "Accept": "application/xml, text/xml, */*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def parse_s3_common_prefixes(xml_text: str) -> List[str]:
    """Parse S3 ListObjectsV2 XML and return CommonPrefixes Prefix strings."""
    try:
        root = ElementTree.fromstring(xml_text)
    except Exception as exc:
        raise ValueError("Malformed Binance Vision S3 listing XML") from exc
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    out: List[str] = []
    for elem in root.findall(".//s3:CommonPrefixes/s3:Prefix", ns):
        if elem.text:
            out.append(elem.text)
    if not out:
        for elem in root.findall(".//CommonPrefixes/Prefix"):
            if elem.text:
                out.append(elem.text)
    return out


def _symbols_from_prefixes(prefixes: List[str]) -> List[str]:
    syms: List[str] = []
    for p in prefixes:
        m = re.search(r"/([A-Z0-9]+)/$", p or "")
        if m:
            syms.append(m.group(1))
    return sorted(set(syms))


def _filter_symbols_by_quote_asset(symbols: List[str], quote_asset: Optional[str]) -> List[str]:
    filtered = [str(symbol) for symbol in symbols if str(symbol)]
    if quote_asset:
        qa = str(quote_asset).upper()
        filtered = [symbol for symbol in filtered if symbol.upper().endswith(qa)]
    return sorted(set(filtered))


def list_symbols_s3(market: str) -> List[str]:
    """List symbols available in Binance Vision archives (includes delisted)."""
    if market == "um":
        prefix = "data/futures/um/monthly/klines/"
    elif market == "spot":
        # Spot daily klines exist, but monthly/klines is the more stable listing root.
        prefix = "data/spot/monthly/klines/"
    else:
        raise ValueError(f"Unknown market: {market}")
    xml_text = _fetch_text(_s3_list_url(prefix))
    symbols = _symbols_from_prefixes(parse_s3_common_prefixes(xml_text))
    if not symbols:
        raise ValueError("Binance Vision S3 listing contained no symbols")
    return symbols


@dataclass
class DownloadPlan:
    """Plan for downloading kline data."""
    symbol: str
    monthly_urls: List[Tuple[str, str]]  # (url, month_str YYYY-MM)
    daily_urls: List[Tuple[str, str]]    # (url, date_str YYYY-MM-DD)


def _get_cache_path(market: str, interval: str = "1d") -> Path:
    """Get the cache directory for a market/interval."""
    return get_cache_dir(f"binance_vision/{market}/{interval}")


def _get_manifest_path(market: str, interval: str = "1d") -> Path:
    """Get the manifest file path."""
    return _get_cache_path(market, interval) / "manifest.json"


def _get_symbol_path(market: str, symbol: str, interval: str = "1d") -> Path:
    """Get the parquet file path for a symbol."""
    return _get_cache_path(market, interval) / "symbols" / f"{symbol}.parquet"


def _build_url(
    market: str,
    symbol: str,
    granularity: str,
    date_part: str,
    interval: str = "1d",
) -> str:
    """Build a Binance Vision kline URL.
    
    Args:
        market: "um" or "spot"
        symbol: e.g., "BTCUSDT"
        granularity: "monthly" or "daily"
        date_part: "YYYY-MM" for monthly, "YYYY-MM-DD" for daily
    """
    if interval == "1d":
        if market == "um":
            base = f"{BASE_URL}/data/futures/um/{granularity}/klines/{symbol}/1d/"
        elif market == "spot":
            base = f"{BASE_URL}/data/spot/{granularity}/klines/{symbol}/1d/"
        else:
            raise ValueError(f"Unknown market: {market}")
        return base + f"{symbol}-1d-{date_part}.zip"
    if interval != "5m":
        raise ValueError(f"Unsupported Binance Vision interval: {interval}")
    if market == "um":
        base = f"{BASE_URL}/data/futures/um/{granularity}/klines/{symbol}/{interval}/"
    elif market == "spot":
        base = f"{BASE_URL}/data/spot/{granularity}/klines/{symbol}/{interval}/"
    else:
        raise ValueError(f"Unknown market: {market}")
    
    filename = f"{symbol}-5m-{date_part}.zip"
    return base + filename


def plan_downloads(
    symbol: str,
    market: str,
    start_date: date,
    end_date: date,
    cached_end: Optional[date] = None,
    interval: str = "1d",
) -> DownloadPlan:
    """Plan which monthly/daily files to download.
    
    Strategy:
    - Use monthly ZIPs for complete months in the range
    - Use daily ZIPs for incomplete months (current month, partial gaps)
    - Skip already-cached date ranges
    
    Args:
        symbol: Symbol name
        market: "um" or "spot"
        start_date: Start of range to sync
        end_date: End of range to sync
        cached_end: Last cached date (to enable incremental sync)
    """
    monthly_urls = []
    daily_urls = []
    
    # Adjust start if we have cached data
    effective_start = start_date
    if cached_end and cached_end >= start_date:
        # Start from day after cached end
        effective_start = cached_end + timedelta(days=1)
    
    if effective_start > end_date:
        # Nothing to download
        return DownloadPlan(symbol=symbol, monthly_urls=[], daily_urls=[])
    
    # Determine current month (incomplete, use daily); Binance days are UTC days
    today = datetime.now(timezone.utc).date()
    current_month_start = today.replace(day=1)
    
    # Iterate through months in range
    cursor = effective_start.replace(day=1)
    while cursor <= end_date:
        month_end = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        
        # Determine the actual range within this month we need
        month_start_clipped = max(cursor, effective_start)
        month_end_clipped = min(month_end, end_date)
        
        if cursor < current_month_start:
            # Past month: use monthly ZIP only when we need the full month.
            full_month_requested = (month_start_clipped == cursor) and (month_end_clipped == month_end)
            if full_month_requested:
                month_str = cursor.strftime("%Y-%m")
                url = _build_url(market, symbol, "monthly", month_str, interval=interval)
                monthly_urls.append((url, month_str))
            else:
                # Partial month range: use daily to avoid re-downloading full monthly archive.
                day_cursor = month_start_clipped
                while day_cursor <= month_end_clipped:
                    date_str = day_cursor.strftime("%Y-%m-%d")
                    url = _build_url(market, symbol, "daily", date_str, interval=interval)
                    daily_urls.append((url, date_str))
                    day_cursor += timedelta(days=1)
        else:
            # Current/future month - use daily ZIPs
            day_cursor = month_start_clipped
            while day_cursor <= month_end_clipped and day_cursor <= today - timedelta(days=1):
                date_str = day_cursor.strftime("%Y-%m-%d")
                url = _build_url(market, symbol, "daily", date_str, interval=interval)
                daily_urls.append((url, date_str))
                day_cursor += timedelta(days=1)
        
        # Move to next month
        cursor = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
    
    return DownloadPlan(symbol=symbol, monthly_urls=monthly_urls, daily_urls=daily_urls)


def parse_kline_csv(csv_bytes: bytes, interval: str = "1d") -> pd.DataFrame:
    """Parse Binance kline CSV data.
    
    Args:
        csv_bytes: Raw CSV bytes from ZIP
        
    Returns:
        DataFrame with date index and OHLCV + QV columns
    """
    df = pd.read_csv(
        io.BytesIO(csv_bytes),
        header=None,
        names=KLINE_COLUMNS,
        skiprows=0 if csv_bytes[:1].isdigit() else 1,  # perpetual files since 2022 begin with a header line
    )
    df["open_time"] = df["open_time"].where(df["open_time"] < 10**14, df["open_time"] // 1000)  # spot since 2025: microseconds
    
    if interval == "5m":
        # Intraday data keeps the UTC open timestamp as the cache key.
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)

        # Select and reorder columns
        df = df[["timestamp"] + CACHE_COLUMNS].copy()

        # Ensure numeric types
        for col in CACHE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.set_index("timestamp")
        return df

    if interval != "1d":
        raise ValueError(f"Unsupported Binance Vision interval: {interval}")

    # Convert open_time to date
    df["date"] = pd.to_datetime(df["open_time"], unit="ms").dt.date

    # Select and reorder columns
    df = df[["date"] + CACHE_COLUMNS].copy()
    
    # Ensure numeric types
    for col in CACHE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    df = df.set_index("date")
    return df


def download_and_parse(
    url: str,
    timeout: float = 30.0,
    interval: str = "1d",
) -> Optional[pd.DataFrame]:
    """Download a ZIP and parse the kline CSV inside.
    
    Args:
        url: URL to the ZIP file
        timeout: Request timeout in seconds
        
    Returns:
        DataFrame or None if download failed
    """
    import urllib.request
    import urllib.error
    
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "photontest/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            zip_bytes = resp.read()
        
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            # Usually one CSV file inside
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                return None
            csv_bytes = zf.read(csv_names[0])
        
        return parse_kline_csv(csv_bytes, interval=interval)
    
    except (urllib.error.URLError, urllib.error.HTTPError, zipfile.BadZipFile) as e:
        # File doesn't exist or is corrupted
        return None


def download_and_parse_with_size(
    url: str,
    timeout: float = 30.0,
    interval: str = "1d",
) -> tuple[Optional[pd.DataFrame], int]:
    """Download a ZIP and parse it, returning (df, bytes_downloaded).

    df is None when the download failed, and an empty frame when Binance never published the file (404).
    """
    import urllib.request
    import urllib.error
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "photontest/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            zip_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                return (None, len(zip_bytes))
            csv_bytes = zf.read(csv_names[0])
        return (parse_kline_csv(csv_bytes, interval=interval), len(zip_bytes))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return (pd.DataFrame(), 0)
        return (None, 0)
    except (urllib.error.URLError, zipfile.BadZipFile):
        return (None, 0)


def _normalize_daily_date_index(df: pd.DataFrame) -> pd.DataFrame:
    """Best-effort normalize an index into plain datetime.date values.

    We want cache indices to be comparable and manifest-friendly (YYYY-MM-DD),
    even if parquet roundtrips produce Timestamp/DatetimeIndex types.
    """
    if df is None or df.empty:
        return df
    idx = df.index
    if isinstance(idx, pd.RangeIndex):
        return df
    # Fast-path for DatetimeIndex (common after parquet reads)
    if isinstance(idx, pd.DatetimeIndex):
        out = df.copy()
        out.index = idx.date
        out.index.name = "date"
        return out
    from datetime import date as _date, datetime as _datetime
    import numpy as _np

    def _as_date(v):
        if v is None:
            return None
        if isinstance(v, _datetime):
            return v.date()
        # datetime.date (but not datetime.datetime)
        if isinstance(v, _date) and not isinstance(v, _datetime):
            return v
        if isinstance(v, pd.Timestamp):
            return v.date()
        if isinstance(v, _np.datetime64):
            try:
                return pd.Timestamp(v).date()
            except Exception:
                return None
        if isinstance(v, str):
            s = v.strip()
            if len(s) >= 10:
                try:
                    return _date.fromisoformat(s[:10])
                except Exception:
                    pass
        try:
            return pd.Timestamp(v).date()
        except Exception:
            return None

    dates = [_as_date(v) for v in list(idx)]
    keep_mask = [d is not None for d in dates]
    if not any(keep_mask):
        return df
    out = df.iloc[keep_mask].copy()
    out.index = pd.Index([d for d in dates if d is not None], name="date")
    return out


def _normalize_intraday_timestamp_index(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a 5m cache index to tz-aware UTC timestamps."""
    if df is None or df.empty:
        return df
    out = df.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index, utc=True), name="timestamp")
    return out


def _cached_symbol_covers(
    path: Path,
    start_date: date,
    end_date: date,
    interval: str,
    failed_archives: Sequence[str] = (),
) -> tuple[bool, str]:
    """Validate that a symbol cache contains the requested date span.

    A failed archive ("YYYY-MM" or "YYYY-MM-DD") counts as covered only when the cache already has rows
    for every day of it within the request.
    """
    if not path.exists():
        return False, "cache file is missing"
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        return False, f"cache file could not be read: {exc}"
    if frame is None or frame.empty:
        return False, "cache file is empty"
    if interval == "1d":
        index = _normalize_daily_date_index(frame).index
        first = min(index)
        last = max(index)
    elif interval == "5m":
        index = _normalize_intraday_timestamp_index(frame).index
        first = index.min().date()
        last = index.max().date()
    else:
        return False, f"unsupported interval: {interval}"
    if first > start_date or last < end_date:
        return False, (
            f"cache coverage {first.isoformat()}..{last.isoformat()} does not cover "
            f"requested {start_date.isoformat()}..{end_date.isoformat()}"
        )
    cached_days = {d.date() if isinstance(d, datetime) else d for d in index}
    for label in failed_archives:
        archive_start = date.fromisoformat(label if len(label) == 10 else f"{label}-01")
        archive_end = archive_start
        if len(label) == 7:
            archive_end = (archive_start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        day = max(archive_start, start_date)
        while day <= min(archive_end, end_date):
            if day not in cached_days:
                return False, f"archive {label} failed to download and the cache has no rows for {day.isoformat()}"
            day += timedelta(days=1)
    return True, ""


def merge_symbol_data(
    existing: Optional[pd.DataFrame],
    new: pd.DataFrame,
    interval: str = "1d",
) -> pd.DataFrame:
    """Merge new data into existing cached data.
    
    - Removes duplicates (keeps latest)
    - Sorts by date
    """
    if interval == "5m":
        if existing is None or existing.empty:
            return _normalize_intraday_timestamp_index(new).sort_index()
        existing2 = _normalize_intraday_timestamp_index(existing)
        new2 = _normalize_intraday_timestamp_index(new)
        combined = pd.concat([existing2, new2])
        combined = combined[~combined.index.duplicated(keep="last")]
        return combined.sort_index()

    if interval != "1d":
        raise ValueError(f"Unsupported Binance Vision interval: {interval}")

    if existing is None or existing.empty:
        new2 = _normalize_daily_date_index(new)
        return new2.sort_index()
    
    existing2 = _normalize_daily_date_index(existing)
    new2 = _normalize_daily_date_index(new)
    combined = pd.concat([existing2, new2])
    # Remove duplicates, keeping last (new data overwrites old)
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def _adjust_cached_end_for_refresh_window(
    cached_end: Optional[date],
    requested_end: date,
    refresh_recent_days: int,
) -> Optional[date]:
    if cached_end is None or refresh_recent_days <= 0:
        return cached_end
    refresh_cutoff = requested_end - timedelta(days=int(refresh_recent_days))
    return min(cached_end, refresh_cutoff)


def _count_overwritten_cached_rows(
    existing: Optional[pd.DataFrame],
    new: Optional[pd.DataFrame],
    interval: str = "1d",
) -> int:
    if existing is None or new is None or existing.empty or new.empty:
        return 0
    if interval == "5m":
        existing2 = _normalize_intraday_timestamp_index(existing)
        new2 = _normalize_intraday_timestamp_index(new)
        common_idx = existing2.index.intersection(new2.index)
        if common_idx.empty:
            return 0
        common_cols = [col for col in CACHE_COLUMNS if col in existing2.columns and col in new2.columns]
        if not common_cols:
            return 0
        existing_slice = existing2.loc[common_idx, common_cols]
        new_slice = new2.loc[common_idx, common_cols]
        changed = (existing_slice != new_slice) & ~(existing_slice.isna() & new_slice.isna())
        return int(changed.any(axis=1).sum())
    if interval != "1d":
        raise ValueError(f"Unsupported Binance Vision interval: {interval}")
    existing2 = _normalize_daily_date_index(existing)
    new2 = _normalize_daily_date_index(new)
    if existing2.empty or new2.empty:
        return 0
    common_idx = existing2.index.intersection(new2.index)
    if common_idx.empty:
        return 0
    common_cols = [col for col in CACHE_COLUMNS if col in existing2.columns and col in new2.columns]
    if not common_cols:
        return 0
    existing_slice = existing2.loc[common_idx, common_cols]
    new_slice = new2.loc[common_idx, common_cols]
    changed = (existing_slice != new_slice) & ~(existing_slice.isna() & new_slice.isna())
    return int(changed.any(axis=1).sum())


class BinanceVisionProvider(DataSourceProvider):
    """Provider for Binance Vision daily or 5m klines."""
    
    def __init__(self, market: str = "um", interval: str = "1d", **kwargs):
        """Initialize the provider.
        
        Args:
            market: "um" (USDT-M futures) or "spot"
        """
        if market not in ("um", "spot"):
            raise ValueError(f"Invalid market: {market}. Use 'um' or 'spot'.")
        if interval not in ("1d", "5m"):
            raise ValueError(f"Unsupported Binance Vision interval: {interval}")
        self.market = market
        self.interval = interval
    
    @property
    def kind(self) -> str:
        return "binancevision"
    
    def _load_manifest(self) -> Dict[str, Any]:
        """Load the manifest file."""
        path = _get_manifest_path(self.market, self.interval)
        return load_json_safe(path, default={
            "schema_version": 1,
            "market": self.market,
            "interval": self.interval,
            "symbols": [],
            "symbol_ranges": {},
            "last_sync_at": None,
        })
    
    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        """Save the manifest file atomically."""
        path = _get_manifest_path(self.market, self.interval)
        atomic_write_json(path, manifest)
    
    def _get_cached_range(self, symbol: str, manifest: Dict[str, Any]) -> Optional[Tuple[date, date]]:
        """Get the cached date range for a symbol."""
        ranges = manifest.get("symbol_ranges", {})
        if symbol not in ranges:
            return None
        r = ranges[symbol]
        try:
            start = datetime.strptime(r["start"], "%Y-%m-%d").date()
            end = datetime.strptime(r["end"], "%Y-%m-%d").date()
            return (start, end)
        except (KeyError, ValueError):
            return None
    
    def list_symbols(self, **filters) -> List[str]:
        """List available symbols from Binance exchange info.
        
        Args:
            quote_asset: Filter by quote asset (default: "USDT")
            status: Filter by status (default: "TRADING")
            
        Returns:
            List of symbol strings
        """
        listing = (filters.get("listing") or "s3").lower()
        allow_survivorship_fallback = bool(filters.get("allow_survivorship_fallback", False))
        quote_asset = filters.get("quote_asset", "USDT")
        status = filters.get("status", "TRADING")
        manifest_symbols = _filter_symbols_by_quote_asset(
            list(self._load_manifest().get("symbols", []) or []),
            quote_asset,
        )
        s3_listing_error: Optional[Exception] = None

        if listing in {"cache", "manifest"}:
            if not manifest_symbols:
                raise ValueError("No cached Binance Vision symbols available")
            return manifest_symbols

        # Prefer Binance Vision S3 listing by default: includes delisted symbols (reduces survivorship bias).
        if listing == "s3":
            try:
                symbols = list_symbols_s3(self.market)
                symbols = _filter_symbols_by_quote_asset(symbols, quote_asset)
                if symbols:
                    return symbols
                raise ValueError("Binance Vision S3 listing contained no matching symbols")
            except Exception as exc:
                s3_listing_error = exc
                if not allow_survivorship_fallback:
                    raise ValueError(
                        "Binance Vision historical S3 listing failed; refusing to change the "
                        "historical universe. Pass allow_survivorship_fallback=True to opt "
                        "into a survivorship-degraded fallback."
                    ) from exc
                warnings.warn(
                    "Binance Vision S3 listing failed; using an explicitly requested "
                    "survivorship-degraded fallback.",
                    UserWarning,
                    stacklevel=2,
                )
                if manifest_symbols:
                    return manifest_symbols

        import urllib.request
        import json
        
        if self.market == "um":
            url = "https://fapi.binance.com/fapi/v1/exchangeInfo"
        else:
            url = "https://api.binance.com/api/v3/exchangeInfo"
        
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "photontest/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
        except Exception as e:
            # Fall back to cached symbols if available
            if manifest_symbols:
                return manifest_symbols
            raise ValueError(f"Failed to fetch symbol list: {e}")

        if s3_listing_error is not None:
            warnings.warn(
                "Binance Vision S3 listing failed; falling back to current exchangeInfo listing, "
                "which may exclude delisted symbols.",
                UserWarning,
                stacklevel=2,
            )
        
        symbols = []
        for s in data.get("symbols", []):
            if self.market == "um":
                # Futures: filter perpetuals
                if s.get("contractType") != "PERPETUAL":
                    continue
                if s.get("quoteAsset") != quote_asset:
                    continue
                if s.get("status") != status:
                    continue
            else:
                # Spot
                if s.get("quoteAsset") != quote_asset:
                    continue
                if s.get("status") != status:
                    continue
            symbols.append(s["symbol"])
        
        return sorted(symbols)
    
    def ensure_synced(
        self,
        start_date: str,
        end_date: str,
        symbols: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        max_concurrent: int = 5,
        **kwargs,
    ) -> SyncReport:
        """Sync data to local cache.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            symbols: Symbols to sync (None = all available)
            progress_callback: Optional callback(status, current, total)
            max_concurrent: Max concurrent downloads (not used in v1)
        """
        start_time = time.time()
        report = SyncReport()
        cancelled = False
        include_funding_rates = bool(kwargs.get("include_funding_rates", False))
        refresh_recent_days = max(0, int(kwargs.get("refresh_recent_days", 7) or 0))
        
        start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        
        # Clamp end_date to yesterday (today, a UTC day, is incomplete)
        yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
        if end_dt > yesterday:
            end_dt = yesterday
            report.warnings.append(f"End date clamped to {end_dt} (today is incomplete)")
        
        # Get symbols to sync
        if symbols is None:
            try:
                listing_filters = {
                    key: kwargs[key]
                    for key in ("listing", "quote_asset", "status", "allow_survivorship_fallback")
                    if key in kwargs
                }
                symbols = self.list_symbols(**listing_filters)
            except Exception as e:
                report.errors.append(f"Failed to list symbols: {e}")
                report.status = "failed"
                return report
        
        cache_path = _get_cache_path(self.market, self.interval)
        # Lock name should be stable and not end up as "*.lock.lock"
        lock_target = cache_path / "sync"
        
        with file_lock(lock_target, timeout=300):
            manifest = self._load_manifest()
            total = len(symbols)
            for i, symbol in enumerate(symbols):
                if should_cancel and should_cancel():
                    cancelled = True
                    report.warnings.append("Sync cancelled by user")
                    break
                if progress_callback:
                    progress_callback(f"Syncing {symbol}", i, total)
                
                try:
                    # Get cached range
                    cached_range = self._get_cached_range(symbol, manifest)
                    cached_end = cached_range[1] if cached_range else None
                    cached_end = _adjust_cached_end_for_refresh_window(
                        cached_end,
                        end_dt,
                        refresh_recent_days,
                    )
                    
                    # Plan downloads
                    if self.interval == "1d":
                        # Preserve the established daily call path and its interfaces.
                        plan = plan_downloads(symbol, self.market, start_dt, end_dt, cached_end)
                    else:
                        plan = plan_downloads(
                            symbol,
                            self.market,
                            start_dt,
                            end_dt,
                            cached_end,
                            interval=self.interval,
                        )
                    
                    # Load existing data
                    symbol_path = _get_symbol_path(self.market, symbol, self.interval)
                    if symbol_path.exists():
                        existing = pd.read_parquet(symbol_path)
                    else:
                        existing = None
                    
                    # Download and merge
                    new_dfs = []
                    failed_archives = []
                    
                    for url, label in plan.monthly_urls:
                        if should_cancel and should_cancel():
                            cancelled = True
                            report.warnings.append("Sync cancelled by user")
                            break
                        if self.interval == "1d":
                            df, nbytes = download_and_parse_with_size(url)
                        else:
                            df, nbytes = download_and_parse_with_size(
                                url, interval=self.interval
                            )
                        if df is None:
                            failed_archives.append(label)
                        elif not df.empty:
                            new_dfs.append(df)
                        report.bytes_downloaded += nbytes
                    if should_cancel and should_cancel():
                        cancelled = True
                        break
                    
                    for url, label in plan.daily_urls:
                        if should_cancel and should_cancel():
                            cancelled = True
                            report.warnings.append("Sync cancelled by user")
                            break
                        if self.interval == "1d":
                            df, nbytes = download_and_parse_with_size(url)
                        else:
                            df, nbytes = download_and_parse_with_size(
                                url, interval=self.interval
                            )
                        if df is None:
                            failed_archives.append(label)
                        elif not df.empty:
                            new_dfs.append(df)
                        report.bytes_downloaded += nbytes
                    if should_cancel and should_cancel():
                        cancelled = True
                        break
                    
                    if new_dfs:
                        combined = pd.concat(new_dfs)
                        if self.interval == "1d":
                            overwritten_rows = _count_overwritten_cached_rows(existing, combined)
                            merged = merge_symbol_data(existing, combined)
                        else:
                            overwritten_rows = _count_overwritten_cached_rows(
                                existing, combined, interval=self.interval
                            )
                            merged = merge_symbol_data(
                                existing, combined, interval=self.interval
                            )
                        
                        # Save atomically
                        atomic_write_parquet(symbol_path, merged)
                        report.files_written += 1
                        if overwritten_rows > 0:
                            report.warnings.append(
                                f"{symbol}: overwrote {overwritten_rows} cached row(s) during refresh"
                            )
                        
                        # Update manifest only after the merged cache proves the requested
                        # symbol/date coverage. Partial archives remain on disk but are not
                        # advertised as synced.
                        coverage_ok, coverage_reason = _cached_symbol_covers(
                            symbol_path, start_dt, end_dt, self.interval, failed_archives
                        )
                        if not coverage_ok:
                            report.symbols_failed += 1
                            report.errors.append(f"{symbol}: {coverage_reason}")
                            continue

                        if self.interval == "1d":
                            range_start = str(merged.index.min())
                            range_end = str(merged.index.max())
                        else:
                            range_start = pd.Timestamp(merged.index.min()).date().isoformat()
                            range_end = pd.Timestamp(merged.index.max()).date().isoformat()
                        manifest["symbol_ranges"][symbol] = {
                            "start": range_start,
                            "end": range_end,
                        }
                        manifest.setdefault("symbol_sync_meta", {})[symbol] = {
                            "last_synced_at": datetime.now(timezone.utc).isoformat(),
                            "refresh_recent_days": int(refresh_recent_days),
                            "sources": {
                                "monthly": int(len(plan.monthly_urls)),
                                "daily": int(len(plan.daily_urls)),
                            },
                            "overwritten_rows": int(overwritten_rows),
                        }
                        if symbol not in manifest["symbols"]:
                            manifest["symbols"].append(symbol)

                        report.symbols_synced += 1
                    else:
                        coverage_ok, coverage_reason = _cached_symbol_covers(
                            symbol_path, start_dt, end_dt, self.interval, failed_archives
                        )
                        if coverage_ok and not plan.monthly_urls and not plan.daily_urls:
                            report.symbols_synced += 1
                        else:
                            report.symbols_failed += 1
                            report.errors.append(
                                f"{symbol}: {coverage_reason or 'no usable Binance Vision archive materialized'}"
                            )
                
                except Exception as e:
                    report.symbols_failed += 1
                    report.errors.append(f"{symbol}: {e}")
            
            # Save manifest
            manifest["symbols"] = sorted(set(manifest.get("symbols", [])))
            manifest["last_sync_at"] = datetime.now(timezone.utc).isoformat()
            manifest["last_sync_policy"] = {
                "refresh_recent_days": int(refresh_recent_days),
            }
            self._save_manifest(manifest)
        
        if cancelled and not any("cancel" in w.lower() for w in report.warnings):
            report.warnings.append("Sync cancelled by user")

        if cancelled:
            report.status = "cancelled"
        elif report.symbols_failed:
            report.status = "partial" if report.symbols_synced else "failed"
        
        # Optional: sync funding rates (UM only, via CCXT). This is an enrichment step; OHLCV sync can still be useful alone.
        if include_funding_rates and (not cancelled):
            if self.market != "um":
                report.warnings.append("Funding rates requested but market is not 'um' (skipping funding rates).")
            else:
                try:
                    from photontest.data_sources.binance_funding_rates import ensure_funding_synced
                    f_rep = ensure_funding_synced(
                        market="um",
                        start_date=start_date,
                        end_date=end_date,
                        symbols=[str(s).upper() for s in (symbols or [])],
                        should_cancel=should_cancel,
                    )
                    if not f_rep.success:
                        funding_errors = list(f_rep.errors or [
                            f"funding sync ended with status={f_rep.status}"
                        ])
                        report.errors.extend(
                            f"Funding rates: {error}" for error in funding_errors
                        )
                        if f_rep.status == "cancelled":
                            report.status = "cancelled"
                        elif report.status == "completed":
                            report.status = "partial" if report.symbols_synced else "failed"
                except Exception as e:
                    report.errors.append(f"Funding rates requested but could not sync: {e}")
                    if report.status == "completed":
                        report.status = "partial" if report.symbols_synced else "failed"

        report.elapsed_seconds = time.time() - start_time
        
        if progress_callback and report.status == "completed":
            progress_callback("Sync complete", total, total)
        
        return report
    
    def load(
        self,
        start_date: str,
        end_date: str,
        symbols: Optional[List[str]] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Load data from cache.
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            symbols: Symbols to load (None = all cached)
            include_funding_rates: Defaults to available cached rates on USD-M.
                True requires funding for every symbol. False skips the join.
            
        Returns:
            DataFrame with MultiIndex(date, symbol) and OHLCV+ columns
        """
        include_funding_rates = kwargs.get("include_funding_rates")
        default_funding = include_funding_rates is None and self.market == "um"
        start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        explicitly_requested = symbols is not None
        
        manifest = self._load_manifest()
        
        if symbols is None:
            symbols = manifest.get("symbols", [])
        
        if not symbols:
            raise ValueError("No symbols specified and no cached symbols found")
        
        requested_symbols = [str(symbol) for symbol in symbols]
        dfs = []
        missing_symbols = []
        empty_range_symbols = []
        loaded_symbols = []
        for symbol in symbols:
            path = _get_symbol_path(self.market, symbol, self.interval)
            if not path.exists():
                missing_symbols.append(symbol)
                continue
            
            try:
                df = pd.read_parquet(path)
            except Exception as e:
                missing_symbols.append(f"{symbol} (read error: {e})")
                continue
            
            if self.interval == "1d":
                # Preserve the established daily date normalization and filtering.
                if hasattr(df.index, 'date'):
                    # Index is datetime, convert to date
                    df.index = pd.to_datetime(df.index).date

                # Filter date range
                mask = (df.index >= start_dt) & (df.index <= end_dt)
                df = df.loc[mask]
            else:
                # 5m caches retain every UTC open timestamp through load.
                df.index = pd.DatetimeIndex(
                    pd.to_datetime(df.index, utc=True), name="timestamp"
                )
                start_ts = pd.Timestamp(start_dt, tz="UTC")
                end_ts = pd.Timestamp(end_dt + timedelta(days=1), tz="UTC")
                df = df.loc[(df.index >= start_ts) & (df.index < end_ts)]
            
            if df.empty:
                empty_range_symbols.append(symbol)
                continue
            
            # Add symbol column for MultiIndex
            df = df.copy()
            df["symbol"] = symbol
            df = df.reset_index()
            if "date" not in df.columns and "index" in df.columns:
                df = df.rename(columns={"index": "date"})
            dfs.append(df)
            loaded_symbols.append(symbol)

        if explicitly_requested and (missing_symbols or empty_range_symbols):
            details = []
            if missing_symbols:
                details.append(f"missing/read failures={missing_symbols}")
            if empty_range_symbols:
                details.append(f"no rows in requested range={empty_range_symbols}")
            raise ValueError(
                "Requested Binance Vision symbol set was only partially available; "
                "refusing to run a silently reduced universe. " + "; ".join(details)
            )
        
        if not dfs:
            msg = "No data found for specified symbols/date range"
            if missing_symbols:
                msg += f". Missing/failed symbols: {missing_symbols[:5]}"
            raise ValueError(msg)
        
        result = pd.concat(dfs, ignore_index=True)
        index_name = "date" if self.interval == "1d" else "timestamp"
        result = result.set_index([index_name, "symbol"])
        result = result.sort_index()
        if include_funding_rates or default_funding:
            if self.market != "um":
                raise ValueError("Funding rates are only available for Binance Vision market='um'.")
            try:
                from photontest.data_sources.binance_funding_rates import (
                    _warn_funding_gaps, _warn_missing_funding, load_daily_funding_rates, load_intraday_funding_rates,
                )
                if self.interval == "1d":
                    funding = load_daily_funding_rates(
                        market="um",
                        start_date=start_date,
                        end_date=end_date,
                        symbols=loaded_symbols if default_funding else symbols,
                        _allow_missing=default_funding,
                    )
                else:
                    # Intraday bars get each settlement on its own bar (UTC open-time labels).
                    funding = load_intraday_funding_rates(
                        market="um", bars=result.index, bar_label="start", interval=self.interval,
                        _allow_missing=default_funding,
                    )
                # Left join keeps OHLCV rows even if funding missing
                if not funding.empty:
                    result = result.join(funding, how="left")
            except Exception as e:
                raise ValueError(
                    "Funding rates requested but not available. "
                    "Sync funding first with the agent/MCP sync_binancevision_daily tool "
                    "and include_funding_rates=True.\n"
                    f"Details: {e}"
                )
            if default_funding:
                covered = result["funding_rate"].dropna().index.get_level_values("symbol") if not funding.empty else ()
                _warn_missing_funding(set(loaded_symbols).difference(covered))
            _warn_funding_gaps(result.index)

        result.attrs["data_provenance"] = {
            "provider": "binance_vision",
            "market": self.market,
            "interval": self.interval,
            "requested_symbols": requested_symbols,
            "loaded_symbols": loaded_symbols,
            "start_date": start_date,
            "end_date": end_date,
        }
        return result
    
    def describe_cache(self) -> CacheInfo:
        """Describe current cache state."""
        manifest = self._load_manifest()
        
        symbols = manifest.get("symbols", [])
        ranges = manifest.get("symbol_ranges", {})
        
        # Calculate overall date range
        all_starts = []
        all_ends = []
        for sym, r in ranges.items():
            try:
                all_starts.append(r["start"])
                all_ends.append(r["end"])
            except KeyError:
                pass
        
        date_range = None
        if all_starts and all_ends:
            date_range = (min(all_starts), max(all_ends))
        
        # Calculate disk usage
        cache_path = _get_cache_path(self.market, self.interval)
        disk_bytes = 0
        total_bars = 0
        symbols_dir = cache_path / "symbols"
        if symbols_dir.exists():
            for f in symbols_dir.glob("*.parquet"):
                disk_bytes += f.stat().st_size
                try:
                    df = pd.read_parquet(f)
                    total_bars += len(df)
                except:
                    pass
        
        return CacheInfo(
            market=self.market,
            interval=self.interval,
            symbols=symbols,
            date_range=date_range,
            total_bars=total_bars,
            disk_bytes=disk_bytes,
            last_sync_at=manifest.get("last_sync_at"),
        )


# Register the provider
register_provider("binancevision", BinanceVisionProvider)
