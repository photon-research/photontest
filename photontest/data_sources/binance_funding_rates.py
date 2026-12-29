"""Binance funding rates cache (optional enrichment for Binance Vision OHLCV).

This module mirrors the proven approach used in oedata:
- Fetch funding-rate history via CCXT (Binance swap markets)
- Cache per-symbol parquet
- Provide a daily-aggregated series suitable for joining into a (date, symbol) OHLCV panel

Funding rates are typically paid every 8 hours. For daily bars, we aggregate as:
  funding_rate_daily = sum(funding_rate_8h within UTC day)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import warnings

import pandas as pd

from photontest.utils.atomic_io import atomic_write_json, atomic_write_parquet, load_json_safe
from photontest.utils.lockfile import file_lock
from photontest.utils.paths import get_data_dir


def _cache_root(market: str) -> Path:
    # Keep reads of an absent funding cache from creating directories. Sync creates them.
    return get_data_dir() / "binance_vision" / market / "funding_rates"


def _manifest_path(market: str) -> Path:
    return _cache_root(market) / "manifest.json"


def _symbol_path(market: str, symbol: str) -> Path:
    return _cache_root(market) / "symbols" / f"{symbol}.parquet"


def _require_ccxt():
    try:
        import ccxt  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Funding rates require the optional dependency 'ccxt'. "
            "Install with: pip install -e \".[crypto]\""
        ) from e
    return ccxt


def _normalize_symbol(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise ValueError(f"symbol must be str, got {type(symbol)}")
    s = symbol.strip().upper()
    s = s.split(":", 1)[0]
    for ch in ("/", "-", "_"):
        s = s.replace(ch, "")
    for suffix in ("PERP", "PERPETUAL", "SWAP", "FUTURE", "FUT", "CONT"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    return s


def _to_utc_ts(v: Any) -> pd.Timestamp:
    ts = pd.to_datetime(v, utc=True, errors="raise")
    if isinstance(ts, pd.Timestamp):
        return ts
    return pd.Timestamp(ts)


def _resolve_funding_market_symbol(exchange: Any, symbol: str) -> Optional[str]:
    """Resolve BTCUSDT/BTC/USDT etc into a CCXT swap/future market symbol."""
    norm = _normalize_symbol(symbol)
    markets: Dict[str, Any] = getattr(exchange, "markets", {}) or {}
    # 1) Exact normalized match in swap/future markets
    for market_symbol, m in markets.items():
        if m.get("type") in ("swap", "future") and m.get("active", True):
            if _normalize_symbol(market_symbol) == norm:
                return market_symbol
    # 2) Try constructing common Binance swap formats
    # BTCUSDT -> BTC/USDT
    base = None
    quote = None
    common_quotes = ("USDT", "USDC", "BUSD", "USD", "BTC", "ETH", "BNB")
    for q in common_quotes:
        if norm.endswith(q) and len(norm) > len(q):
            quote = q
            base = norm[: -len(q)]
            break
    if base and quote:
        candidates = (
            f"{base}/{quote}:{quote}",
            f"{base}/{quote}:USD",
            f"{base}-PERP",
            f"{base}{quote}-PERP",
            f"{base}/{quote}",
        )
        for c in candidates:
            m = markets.get(c)
            if m and m.get("type") in ("swap", "future"):
                return c
    return None


def _fetch_funding_history(
    exchange: Any,
    market_symbol: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    limit: int = 1000,
    sleep_ms: int = 0,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> pd.DataFrame:
    """Fetch funding history as a UTC-indexed DataFrame (8h cadence)."""
    start_ts = _to_utc_ts(start_ts)
    end_ts = _to_utc_ts(end_ts)
    if end_ts <= start_ts:
        return pd.DataFrame(columns=["funding_rate", "mark_price"])
    since = int(start_ts.value // 1_000_000)  # ms
    end_ms = int(end_ts.value // 1_000_000)
    rows: List[Dict[str, Any]] = []
    last_since = None
    while since < end_ms:
        if should_cancel and should_cancel():
            break
        if last_since is not None and since <= last_since:
            break
        last_since = since
        try:
            batch = exchange.fetch_funding_rate_history(market_symbol, since=since, limit=limit)
        except Exception as exc:
            raise RuntimeError(
                f"funding history request failed for {market_symbol}: {exc}"
            ) from exc
        if not batch:
            break
        rows.extend(batch)
        # Advance since to one ms after the max fundingTime in batch
        max_ms = None
        for r in batch:
            ft = r.get("fundingTime") or r.get("timestamp") or r.get("datetime")
            if ft is None:
                continue
            try:
                ms = int(ft) if isinstance(ft, (int, float)) else int(pd.Timestamp(ft).value // 1_000_000)
            except Exception:
                continue
            if max_ms is None or ms > max_ms:
                max_ms = ms
        if max_ms is None:
            break
        since = max_ms + 1
        if sleep_ms and hasattr(exchange, "sleep"):
            try:
                exchange.sleep(sleep_ms)
            except Exception:
                pass
    if not rows:
        return pd.DataFrame(columns=["funding_rate", "mark_price"])
    out = pd.DataFrame(rows)
    ts_col = None
    for c in ("fundingTime", "timestamp", "datetime"):
        if c in out.columns:
            ts_col = c
            break
    if ts_col is None:
        return pd.DataFrame(columns=["funding_rate", "mark_price"])
    ts = pd.to_datetime(out[ts_col], unit="ms", utc=True, errors="coerce") if ts_col != "datetime" else pd.to_datetime(out[ts_col], utc=True, errors="coerce")
    out = out.assign(timestamp=ts)
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
    out = out.set_index("timestamp")
    # Normalize columns
    fr = out["fundingRate"] if "fundingRate" in out.columns else out.get("funding_rate")
    mp = out["markPrice"] if "markPrice" in out.columns else out.get("mark_price")
    df = pd.DataFrame({"funding_rate": pd.to_numeric(fr, errors="coerce"), "mark_price": pd.to_numeric(mp, errors="coerce")})
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Clip to requested bounds
    return df.loc[(df.index >= start_ts) & (df.index <= end_ts)]


def _merge_existing(existing: Optional[pd.DataFrame], new: pd.DataFrame) -> pd.DataFrame:
    if existing is None or existing.empty:
        return new.sort_index()
    combined = pd.concat([existing, new])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined


@dataclass
class FundingSyncReport:
    success: bool = True
    symbols_synced: int = 0
    symbols_failed: int = 0
    files_written: int = 0
    errors: List[str] = None
    warnings: List[str] = None
    elapsed_seconds: float = 0.0
    status: str = "completed"

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []


def ensure_funding_synced(
    *,
    market: str = "um",
    start_date: str,
    end_date: str,
    symbols: List[str],
    should_cancel: Optional[Callable[[], bool]] = None,
) -> FundingSyncReport:
    """Sync funding rates into local cache (UM only)."""
    import time
    start_t = time.time()
    rep = FundingSyncReport()
    if market != "um":
        rep.success = False
        rep.status = "failed"
        rep.errors.append("Funding rates are only supported for market='um' (USDT-M perps).")
        rep.elapsed_seconds = time.time() - start_t
        return rep
    try:
        ccxt = _require_ccxt()
    except Exception as exc:
        rep.success = False
        rep.status = "failed"
        rep.symbols_failed = len(symbols)
        rep.errors.append(str(exc))
        rep.elapsed_seconds = time.time() - start_t
        return rep
    start_ts = pd.to_datetime(start_date, utc=True)
    end_ts = pd.to_datetime(end_date, utc=True) + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)

    cache_path = _cache_root(market)
    lock_target = cache_path / "sync"
    manifest_path = _manifest_path(market)
    symbols_dir = cache_path / "symbols"
    symbols_dir.mkdir(parents=True, exist_ok=True)

    with file_lock(lock_target, timeout=300):
        manifest = load_json_safe(manifest_path, default={
            "schema_version": 1,
            "market": market,
            "symbols": [],
            "symbol_ranges": {},
            "last_sync_at": None,
        })
        try:
            exchange = ccxt.binance({"enableRateLimit": True, "timeout": 30000, "options": {"defaultType": "swap"}})
            exchange.load_markets()
        except Exception as exc:
            rep.success = False
            rep.status = "failed"
            rep.symbols_failed = len(symbols)
            rep.errors.append(f"failed to initialize funding exchange: {exc}")
            rep.elapsed_seconds = time.time() - start_t
            return rep
        cancelled = False
        for sym in symbols:
            if should_cancel and should_cancel():
                cancelled = True
                rep.warnings.append("Funding sync cancelled by user")
                break
            s = _normalize_symbol(sym)
            try:
                market_symbol = _resolve_funding_market_symbol(exchange, s)
                if not market_symbol:
                    rep.warnings.append(f"{s}: no swap/future market resolved for funding rates")
                    rep.symbols_failed += 1
                    continue
                p = _symbol_path(market, s)
                existing = pd.read_parquet(p) if p.exists() else None
                if existing is not None and not existing.empty:
                    if not isinstance(existing.index, pd.DatetimeIndex):
                        existing.index = pd.to_datetime(existing.index, utc=True, errors="coerce")
                    existing = existing.sort_index()
                new_df = _fetch_funding_history(exchange, market_symbol, start_ts, end_ts, should_cancel=should_cancel)
                if should_cancel and should_cancel():
                    cancelled = True
                    rep.warnings.append("Funding sync cancelled by user")
                    break
                if new_df is None or new_df.empty:
                    rep.warnings.append(f"{s}: no funding data returned")
                    rep.symbols_synced += 1
                    continue
                merged = _merge_existing(existing, new_df)
                atomic_write_parquet(p, merged)
                rep.files_written += 1
                manifest.setdefault("symbol_ranges", {})[s] = {
                    "start": merged.index.min().isoformat(),
                    "end": merged.index.max().isoformat(),
                }
                rep.symbols_synced += 1
                if s not in manifest.get("symbols", []):
                    manifest.setdefault("symbols", []).append(s)
            except Exception as e:
                rep.symbols_failed += 1
                rep.errors.append(f"{sym}: {e}")
        manifest["symbols"] = sorted(set(manifest.get("symbols", [])))
        manifest["last_sync_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(manifest_path, manifest)
    rep.elapsed_seconds = time.time() - start_t
    if cancelled:
        rep.status = "cancelled"
        rep.success = False
    elif rep.symbols_failed:
        rep.status = "partial" if rep.symbols_synced else "failed"
        rep.success = False
    else:
        rep.status = "completed"
        rep.success = True
    return rep


def _settlement_times(events: pd.DataFrame) -> pd.DataFrame:
    """The cached events with their settlement times floored to the whole second, at read time.

    Binance stamps a settlement a few milliseconds after its boundary (08:00:00.005; up to 47 ms in the
    stored CCXT and Binance Vision files), which a right-closed bar ``(start, end]`` would put in the next
    bar. The stored files keep the raw times; every reader of the cache (intraday coverage and binning, the
    daily and shifted-daily grouping) uses these. FlexData's ``funding`` dataset floors the same way.
    """
    if not isinstance(events.index, pd.DatetimeIndex):
        events.index = pd.to_datetime(events.index, utc=True, errors="coerce")
    events.index = events.index.floor("s")
    return events


def funding_rate_per_bar(
    events: pd.DataFrame,
    bar_index: pd.DatetimeIndex,
    bar_label: str,
) -> pd.Series:
    """Sum raw event rates over right-closed intraday bar intervals in UTC.

    A start-labelled 07:00 hourly bar and an end-labelled 08:00 bar both
    contain the 08:00 settlement. Naive timestamps mean UTC. The index must
    describe a regular fixed-duration grid; a singleton needs its ``freq``.
    Events outside that grid are dropped. This returns rates, not cash fees
    (mark_price is not used), and does not infer positions within a bar.
    """
    if bar_label not in {"start", "end"}:
        raise ValueError("bar_label must be 'start' or 'end'")
    bars = pd.DatetimeIndex(bar_index)
    result = pd.Series(0.0, index=bars, name="funding_rate")
    if bars.empty:
        return result
    if bars.hasnans or not bars.is_monotonic_increasing or not bars.is_unique:
        raise ValueError("bar_index must be a regular, strictly increasing grid")
    utc_bars = pd.to_datetime(bars, utc=True)
    frequency = bars.freq
    if frequency is None:
        if len(bars) < 2:
            raise ValueError("a single bar needs an explicit frequency")
        interval = utc_bars[1] - utc_bars[0]
        if not ((utc_bars[1:] - utc_bars[:-1]) == interval).all():
            raise ValueError("bar_index must have a regular fixed frequency")
    else:
        interval = pd.Timedelta(frequency)
    if not pd.Timedelta(0) < interval < pd.Timedelta(days=1):
        raise ValueError("bar_index must have a fixed intraday frequency")
    if events.empty:
        return result
    events = events.dropna(subset=["funding_rate"])
    # one unit for both sides: pandas 3 grids default to microseconds and refuse a lossy searchsorted
    event_times = pd.to_datetime(events.index, utc=True).as_unit("ns")
    ends = (utc_bars + interval if bar_label == "start" else utc_bars).as_unit("ns")
    positions = ends.searchsorted(event_times, side="left")
    in_range = positions < len(ends)
    positions = positions[in_range]
    rates = events["funding_rate"].to_numpy()[in_range]
    inside = event_times[in_range] > ends.take(positions) - interval
    grouped = pd.Series(rates[inside], index=positions[inside]).groupby(level=0).sum()
    result.iloc[grouped.index] = grouped.to_numpy()
    return result


def load_intraday_funding_rates(
    *,
    market: str = "um",
    bars: pd.MultiIndex,
    bar_label: str,
    interval: str,
    _allow_missing: bool = False,
) -> pd.DataFrame:
    """Funding rate per intraday bar from the cached raw settlement events.

    ``bars`` is the loaded (timestamp, symbol) index; each symbol's events are placed by
    ``funding_rate_per_bar`` on the regular ``interval`` grid spanning its own bars (a
    settlement whose bar is missing is dropped). Returns ``funding_rate`` on ``bars``.
    """
    if market != "um":
        raise ValueError("Funding rates are only supported for market='um'.")
    frame = bars.to_frame(index=False)
    time_name, symbol_name = bars.names
    parts = []
    missing = []
    for symbol, rows in frame.groupby(symbol_name, sort=False):
        path = _symbol_path(market, _normalize_symbol(symbol))
        try:
            events = pd.read_parquet(path) if path.exists() else None
        except Exception:
            if not _allow_missing:
                raise
            events = None  # a default run goes on and names the symbol in its warning
        if events is None or events.empty:
            missing.append(str(symbol))
            continue
        events = _settlement_times(events)
        stamps = pd.DatetimeIndex(rows[time_name])
        duration = pd.Timedelta(interval)
        grid = pd.date_range(stamps.min(), stamps.max(), freq=duration)
        if _allow_missing:
            start, end = pd.to_datetime([grid[0], grid[-1]], utc=True)
            if bar_label == "start":
                end += duration
            else:
                start -= duration
            times = pd.to_datetime(events.index, utc=True)
            if not ((times > start) & (times <= end) & events["funding_rate"].notna()).any():
                missing.append(str(symbol))
                continue
        rates = funding_rate_per_bar(events.sort_index(), grid, bar_label).reindex(stamps)
        parts.append(pd.DataFrame({time_name: stamps, symbol_name: symbol, "funding_rate": rates.to_numpy()}))
    if missing and not _allow_missing:
        raise ValueError(f"Requested funding universe is partial; missing symbols: {sorted(missing)}")
    if not parts:
        if _allow_missing:
            return pd.DataFrame({"funding_rate": pd.Series(dtype=float)}, index=bars[:0])
        raise ValueError("No funding data found for requested symbols/date range.")
    return pd.concat(parts).set_index([time_name, symbol_name]).sort_index()


def load_daily_funding_rates(
    *,
    market: str = "um",
    start_date: str,
    end_date: str,
    symbols: Optional[Iterable[str]] = None,
    bar_offset_minutes: int | None = None,
    _allow_missing: bool = False,
) -> pd.DataFrame:
    """Load daily funding rates as a MultiIndex(date, symbol) DataFrame.

    Aggregation: sum of events within each UTC date, or right-closed shifted
    interval when an offset is supplied (indexed by its close timestamp).
    """
    if market != "um":
        raise ValueError("Funding rates are only supported for market='um'.")
    start_d = pd.to_datetime(start_date, utc=True).date()
    end_d = pd.to_datetime(end_date, utc=True).date()
    if bar_offset_minutes is not None:
        from photontest.offset_bars import shifted_session_date, validate_bar_offset
        offset = validate_bar_offset(bar_offset_minutes)

    manifest = load_json_safe(_manifest_path(market), default={})
    if symbols is None:
        symbols = manifest.get("symbols", []) or []
    symbols_list = [_normalize_symbol(s) for s in symbols]
    if not symbols_list:
        raise ValueError("No cached funding symbols found (sync first).")

    requested_set = set(symbols_list)
    loaded_symbols: set[str] = set()
    parts: List[pd.DataFrame] = []
    for sym in symbols_list:
        p = _symbol_path(market, sym)
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p)
        except Exception:
            if not _allow_missing:
                raise
            continue  # a default run goes on and names the symbol in its warning
        if df is None or df.empty:
            continue
        df = _settlement_times(df)  # moves an event only across a shifted-day boundary on a settlement hour
        df = df.dropna(subset=["funding_rate"])
        if df.empty:
            continue
        df = df.sort_index()
        day = df.index.date if bar_offset_minutes is None else [
            shifted_session_date(ts, offset) for ts in pd.to_datetime(df.index, utc=True)
        ]
        daily = df.groupby(day, sort=True)["funding_rate"].sum().to_frame()
        daily.index.name = "date"
        daily = daily.loc[(daily.index >= start_d) & (daily.index <= end_d)]
        if daily.empty:
            continue
        if bar_offset_minutes is not None:
            daily.index = pd.DatetimeIndex(pd.to_datetime(daily.index, utc=True)) + pd.Timedelta(days=1, minutes=offset)
            daily.index.name = "date"
        loaded_symbols.add(sym)
        daily["symbol"] = sym
        daily = daily.reset_index().set_index(["date", "symbol"]).sort_index()
        parts.append(daily)
    missing_symbols = sorted(requested_set - loaded_symbols)
    if missing_symbols and not _allow_missing:
        raise ValueError(
            "Requested funding universe is partial; missing symbols: "
            f"{missing_symbols}"
        )
    if not parts:
        if _allow_missing:
            index = pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"])
            return pd.DataFrame({"funding_rate": pd.Series(dtype=float)}, index=index)
        raise ValueError("No funding data found for requested symbols/date range.")
    return pd.concat(parts).sort_index()


def _warn_missing_funding(symbols: Iterable[str]) -> None:
    missing = sorted(set(symbols))
    if missing:
        preview = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
        warnings.warn(
            f"Cached Binance USD-M funding is missing for {len(missing)} symbol(s): {preview}.",
            stacklevel=3,
        )


def _warn_funding_gaps(bars: pd.MultiIndex) -> None:
    """Name the symbols whose (time, symbol) bars begin or end more than a day outside their stored settlements."""
    spans, gaps = load_json_safe(_manifest_path("um"), default={}).get("symbol_ranges", {}), []
    for name, times in pd.Series(pd.to_datetime(bars.get_level_values(0), utc=True), bars.get_level_values(1)).groupby(level=0):
        first, last = (pd.Timestamp(spans.get(_normalize_symbol(name), {}).get(edge)) for edge in ("start", "end"))
        gaps += [f"{name} {word} {str(edge)[:10]}" for word, edge, gap in (("before", first, first - times.min()), ("after", last, times.max() - last))
                 if gap > pd.Timedelta(days=1)]
    if gaps:
        warnings.warn(f"No stored Binance funding for {', '.join(gaps[:20] + ['...'] * (len(gaps) > 20))}: charged as 0. Sync funding too.", stacklevel=3)
