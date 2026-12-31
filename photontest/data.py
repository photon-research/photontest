"""
Data loading and preparation utilities.

Loaders return DataFrames with MultiIndex (date, symbol) and uppercase OHLCV
columns (O, H, L, C, V).  Each loader normalises its source into this contract
so that the rest of photontest (SharedDataCache, engines, strategies) can consume
data uniformly.

Supported sources:
  - CSV (single / multi-symbol)
  - Yahoo Finance (yfinance)
  - flexdata local parquet store (load_flexdata)

Gotchas:
  - flexdata uses lowercase columns (open, close …) and index level "time";
    load_flexdata() renames both.  FlexDataProvider in photontest_live does NOT
    rename columns because the live SnapshotBuilder expects lowercase — the
    EngineAdapter handles the rename there.
  - Single-symbol flexdata calls must be wrapped in a list to force MultiIndex
    output (fd.get("AAPL") returns DatetimeIndex, not MultiIndex).
    - yfinance helpers are convenience loaders, not silent integrity surfaces:
        multi-symbol loads now surface `symbols_failed` in the returned DataFrame
        attrs and warn on partial failure so callers do not have to infer skipped
        symbols from logs alone.
"""
from functools import lru_cache
import hashlib
import os
import re
import sys
import tempfile
import time
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Callable, Mapping, Optional, Union, List
from datetime import datetime, timedelta
from urllib.parse import quote
import warnings
import logging

from .data_validation import validate_ohlcv_frame
from .offset_bars import aggregate_offset_daily, validate_bar_offset

logger = logging.getLogger(__name__)

_SUPPORTED_PARTIAL_INPUT_POLICIES = frozenset(
    {"exclude_symbol_with_artifact", "fail_closed_run"}
)


def _get_yfinance():
    try:
        import yfinance as yf_module
    except ModuleNotFoundError as exc:
        raise ImportError(
            "load_yfinance/load_yfinance_multiple require the optional "
            "yfinance dependency. Install with `pip install 'photontest[yfinance]'` "
            "or `pip install 'photontest[data]'`."
        ) from exc
    return yf_module


class _YFinanceProxy:
    """Lazy proxy retained for tests and callers that monkeypatch photontest.data.yf."""

    def Ticker(self, *args, **kwargs):
        return _get_yfinance().Ticker(*args, **kwargs)


yf = _YFinanceProxy()


def normalize_ohlcv_columns(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    """Return a copy with accepted OHLCV aliases renamed to O/H/L/C/V.

    ``copy=False`` is for a caller that owns ``df`` (a frame it just built): the result shares its data.
    """
    normalized = df.copy() if copy else df
    aliases = {
        "O": ("O", "Open", "open"),
        "H": ("H", "High", "high"),
        "L": ("L", "Low", "low"),
        "C": ("C", "Close", "close"),
        "V": ("V", "Volume", "volume"),
    }
    rename = {}
    for canonical, accepted in aliases.items():
        if canonical in normalized.columns:
            continue
        alias = next((name for name in accepted if name in normalized.columns), None)
        if alias is not None:
            rename[alias] = canonical
    if not copy:
        return normalized.rename(columns=rename, copy=False) if rename else normalized
    return normalized.rename(columns=rename)


def _read_price_csv(path: str, *, symbols: bool, csv_date_format: Optional[str] = None) -> pd.DataFrame:
    """A CSV of prices with its columns named ``date``, ``symbol`` (for several symbols), O, H, L, C and V, and real dates. A file
    that lacks one is refused by what it lacks and what it has."""
    from photontest.user_frame import DATE_NAMES, SYMBOL_NAMES, column_named, number_dates

    name = os.path.basename(str(path))
    with open(path, "rb") as handle:
        given = pd.read_csv(handle)
    if len(given.columns) == 1 and ";" in str(given.columns[0]):
        raise ValueError(f"{name} separates its columns with semicolons. Save it with commas, or read it in an Import section with "
                         "CSVDelim: Semicolon, and CSVNumFmt: Comma when its prices look like 98,54")
    df = normalize_ohlcv_columns(given)
    wanted = {"date": DATE_NAMES, **({"symbol": SYMBOL_NAMES} if symbols else {})}
    df = df.rename(columns={found: plain for plain, names in wanted.items() if plain not in df.columns
                            and (found := column_named(df.columns, names)) is not None})
    words = {"date": "date", "symbol": "symbol", "O": "open", "H": "high", "L": "low", "C": "close"}
    missing = [word for column, word in words.items() if column not in df.columns and (symbols or column != "symbol")]
    if missing:
        raise ValueError(f"{name} has no column for the {', the '.join(missing)}. A price file needs Date, Open, High, Low and Close, and "
                         f"Symbol when it holds several symbols; this one has {', '.join(map(str, given.columns))}")
    if "V" not in df.columns:
        df["V"] = 0
    if pd.api.types.is_numeric_dtype(df["date"]):
        return df.assign(date=number_dates(pd.Index(df["date"])))
    try:
        df["date"] = (pd.to_datetime(df["date"]) if csv_date_format is None else
                      pd.to_datetime(df["date"], format="mixed", dayfirst=csv_date_format == "DMY"))
    except ValueError as error:
        if "timezone" not in str(error).lower():
            raise
        raise ValueError(f"the dates of {name} hold times with a time zone. Write the exchange's own times without a zone") from None
    return df


def load_csv(path: str, symbol: Optional[str] = None, *,
             csv_date_format: Optional[str] = None) -> pd.DataFrame:
    """
    Load OHLCV data from CSV file and return properly indexed DataFrame
    
    Args:
        path: Path to CSV file with columns: date, open, high, low, close, volume
        symbol: Symbol name. If None, uses filename without extension
        csv_date_format: Optional declared CSVDateFmt (MDY or DMY)
        
    Returns:
        DataFrame with datetime index and OHLCV columns
    """
    if csv_date_format is not None:
        csv_date_format = str(csv_date_format).strip().upper()
        if csv_date_format not in {'MDY', 'DMY'}:
            raise ValueError('CSVDateFmt must be MDY or DMY for local CSV imports')
    df = _read_price_csv(path, symbols=False, csv_date_format=csv_date_format).set_index('date').sort_index()
    df['symbol'] = symbol if symbol is not None else os.path.splitext(os.path.basename(path))[0]

    # Standardize required OHLCV column names but KEEP any additional columns.
    base_cols = ['symbol', 'O', 'H', 'L', 'C', 'V']
    extra_cols = [c for c in df.columns if c not in base_cols and c != 'symbol']
    return widen_bar_ranges(df[base_cols + extra_cols], os.path.basename(path))


def _widen_yahoo_bar_ranges(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    return widen_bar_ranges(df, f"load_yfinance({symbol})", "Yahoo bar(s)", limit=np.inf)


def widen_bar_ranges(df: pd.DataFrame, source: str, bars: str = "bar(s)", limit: float = 0.01) -> pd.DataFrame:
    """Repair bars whose open or close sits outside their own high-low range, with a warning.

    Yahoo's adjusted daily bars carry a few such bars (SPY and QQQ have three between 2007 and 2012), and one of
    them used to reject the whole download, or a CSV saved from it. The bar's high becomes the largest and its low the smallest of its own
    O, H, L and C: same-bar data only, so no look-ahead, and the open and close are never changed. Repaired
    bars are named in the warning; float rounding is repaired without one. Bars with missing, non-finite or non-positive prices are left
    for the validator, and so are bars further off than ``limit``, a share of the price.
    """
    prices = df[['O', 'H', 'L', 'C']].apply(pd.to_numeric, errors='coerce')
    if not any((prices[name] > prices['H']).any() or (prices[name] < prices['L']).any() for name in 'OC'):
        return df  # quick, for millions of rows
    usable = np.isfinite(prices).all(axis=1) & (prices > 0).all(axis=1)
    top = prices.max(axis=1)
    bottom = prices.min(axis=1)
    gap = np.maximum((top - prices['H']) / top, (prices['L'] - bottom) / bottom)
    bad = usable & (gap > 0) & (gap <= limit)
    if not bool(bad.any()):
        return df
    rows, gap = prices.loc[bad], gap[bad]
    shown = "; ".join(
        f"{f'{ts[1]} {ts[0].date()}' if isinstance(ts, tuple) else pd.Timestamp(ts).date()}: O={r.O:.6g} H={r.H:.6g} L={r.L:.6g} C={r.C:.6g}"
        for ts, r in rows.head(5).iterrows()
    )
    more = f" and {len(rows) - 5} more" if len(rows) > 5 else ""
    message = (
        f"{source}: {len(rows)} {bars} had the open or close outside the high-low range "
        f"({shown}{more}; largest gap {100 * float(gap.max()):.3g}%). Their high and low were widened to cover "
        f"the open and close; the rest of the data is unchanged."
    )
    if float(gap.max()) > 1e-6:  # float rounding of the adjusted prices is not worth a notice
        warnings.warn(message, UserWarning, stacklevel=3)
        logger.warning(message)
    df = df.copy()
    df['H'] = np.where(bad, top, prices['H'])
    df['L'] = np.where(bad, bottom, prices['L'])
    return df


#: What a loaded Yahoo frame says about its bars, for a run's notes (``stale_yahoo_note``).
YAHOO_ATTRS = ("yahoo_stale", "yahoo_quoted", "yahoo_missing")
#: For how long a day that Yahoo's list lacks is asked for.
YAHOO_WAIT = pd.Timedelta(days=15)


@lru_cache(maxsize=64)  # asked once a symbol
def _new_york_sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """The closes of the New York sessions from ``start`` to ``end``, by day."""
    import pandas_market_calendars as mcal

    return mcal.get_calendar("NYSE").schedule(start, end)["market_close"]


@lru_cache(maxsize=None)
def _yahoo_zone(symbol: str) -> str:
    """The time zone of the symbol's exchange, for a download of several symbols, which does not say it."""
    ticker = yf.Ticker(yahoo_name(symbol))
    ticker.history(period="5d")
    return ticker.history_metadata["exchangeTimezoneName"]


#: From when on Yahoo's daily close of a New York session is taken as final. After the close of 2026-12-23 half of 26 stocks, ETFs
#: and indexes had another close than later, by up to 0.044%; the last one settled between 26 and 31 minutes.
CLOSE_SETTLES = pd.Timedelta(minutes=45)


def close_settles(day: pd.Timestamp) -> pd.Timestamp | None:
    """When the closes of the New York session of ``day`` are final; None for a day without one."""
    closes = _new_york_sessions(day, day)
    return closes.iloc[0] + CLOSE_SETTLES if len(closes) else None


def _quote_time(meta: Mapping) -> pd.Timestamp:
    when = meta["regularMarketTime"]
    when = pd.Timestamp(when, unit="s", tz="UTC") if isinstance(when, (int, float)) else pd.Timestamp(when)
    return when.tz_convert("America/New_York")


def _quoted_last_bar(ticker, day: pd.Timestamp) -> list[float] | None:
    """The newest bar as traded, with the last price of its session as close. Only when the quote is about that very session: its
    time is at or after the close, its high, low and volume are the bar's, and its price lies between them."""
    bar, meta = ticker.history(period="5d", interval="1d", auto_adjust=False).iloc[-1], ticker.history_metadata
    when = _quote_time(meta)
    close = _new_york_sessions(day, day)
    price, high, low = (float(meta[f"regularMarket{name}"]) for name in ("Price", "DayHigh", "DayLow"))
    near = max(0.006, 1e-6 * price)  # the quote is rounded
    same = (meta["exchangeTimezoneName"] == "America/New_York" and meta["instrumentType"] in {"EQUITY", "ETF", "INDEX"}
            and bar.name.tz_localize(None).normalize() == when.tz_localize(None).normalize() == day
            and len(close) == 1 and when >= close.iloc[0] and pd.isna(bar["Close"])
            and abs(high - bar["High"]) <= near and abs(low - bar["Low"]) <= near and low - near <= price <= high + near
            and abs(meta["regularMarketVolume"] - bar["Volume"]) <= 0.01 * bar["Volume"])
    return [*bar[["Open", "High", "Low"]].astype(float), price, float(bar["Volume"])] if same else None


def days_without_close(df: pd.DataFrame, symbol: str, zone: Optional[str] = None, known: Optional[pd.Index] = None) -> List[pd.Timestamp]:
    """The days of ``df`` (O, H, L, C, V by day) without a close: bars that lack it, and sessions of the last two weeks that lack the
    whole bar. Only New York's calendar is known here, so an exchange elsewhere has no such session. ``zone`` is the exchange's time
    zone when the download says it; ``known`` are days that need no such proof."""
    prices = ["O", "H", "L", "C"]
    listed, whole = df.index[df[[*prices, "V"]].notna().any(axis=1)], df.index[df[prices].notna().all(axis=1)]
    if not len(listed) or not len(whole):
        return []
    newest = pd.Timestamp(listed[-1])
    gone = _new_york_sessions(max(newest - YAHOO_WAIT, pd.Timestamp(whole[0])), newest).index.difference(whole).difference(listed)
    unsure = gone if known is None else gone.difference(known)
    if len(unsure) and zone is None:
        try:
            zone = _yahoo_zone(symbol)
        except Exception:  # Yahoo does not answer: a day too many is said rather than one too few
            zone = "America/New_York"
    if len(unsure) and zone not in {"America/New_York", "America/Chicago"}:
        gone = gone.difference(unsure)
    return sorted({*listed.difference(whole), *gone})


def fill_yahoo_closes(df: pd.DataFrame, symbol: str, kept: Optional[pd.DataFrame] = None, zone: Optional[str] = None) -> pd.DataFrame:
    """``df`` (O, H, L, C, V by day) with the bars whose close Yahoo's daily list lacks (``days_without_close``).

    Before the open of 2026-12-23 the list had every US bar of the day before without its close, and after the open it had none
    of that day at all. Such a bar comes from ``kept``, what this computer read before, and the newest one else from the quote
    (``_quoted_last_bar``). ``attrs["yahoo_quoted"]`` names these days with their closes, and ``attrs["yahoo_missing"]`` the days
    before the newest bar that stay out."""
    days = days_without_close(df, symbol, zone, None if kept is None else kept.index)
    if not days:
        return df
    prices, quoted, missing = ["O", "H", "L", "C"], {}, []
    df, whole, newest = df.copy(), df.index[df[prices].notna().all(axis=1)], df.index[df[[*prices, "V"]].notna().any(axis=1)][-1]
    for day in days:
        bar, before = None, whole[whole < day][-1:]
        if kept is not None and day in kept.index and len(before) and before[0] in kept.index:  # a later dividend moved both
            bar = [*(kept.loc[day, prices] * (df.at[before[0], "C"] / kept.at[before[0], "C"])), kept.at[day, "V"]]
        for _ in range(2 if day == newest and not bar else 0):  # Yahoo now and then answers with nothing
            try:
                bar = bar or _quoted_last_bar(yf.Ticker(yahoo_name(symbol)), day)
            except Exception:  # no internet, or an answer of another shape: the close stays missing
                pass
        if bar:
            df.loc[day, [*prices, "V"]] = bar
            quoted[str(day.date())] = float(bar[3])
        elif day != newest:
            missing.append(str(day.date()))
    df = df.sort_index()
    df.attrs.update({name: value for name, value in (("yahoo_quoted", quoted), ("yahoo_missing", missing)) if value})
    return df


def yahoo_quoted_note(quoted: Mapping[str, Mapping[str, float]]) -> str | None:
    """In words, for a run's notes: the closes ``fill_yahoo_closes`` found elsewhere, ``{symbol: {day: close}}``."""
    days = {day for closes in quoted.values() for day in closes}
    names = [f"{symbol} {close:g}" for symbol, closes in quoted.items() for close in closes.values()]
    return (f"Yahoo Finance's daily list lacks the close of {' and '.join(sorted(days))}. Used instead, from its quote or an earlier "
            f"download: {', '.join(names[:10])}" + (f" and {len(names) - 10} more" if len(names) > 10 else "")) if names else None


def yahoo_missing_note(missing: Mapping[str, List[str]]) -> str | None:
    """In words: the days ``fill_yahoo_closes`` had to leave out, ``{symbol: [day]}``."""
    days, symbols = sorted({day for gone in missing.values() for day in gone}), [symbol for symbol, gone in missing.items() if gone]
    short = lambda names: ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    return (f"Yahoo Finance has no close of {short(days)} for {short(symbols)}, so there is no bar of it, and on the next day C[1] reads "
            "the day before it") if days else None


def yahoo_close_moved(symbol: str, day: str, was: tuple[float, float], now: tuple[float, float]) -> str | None:
    """What to say when the real close came and is another than the quoted one; ``was`` and ``now`` are (open, close) of the
    day, since a later dividend moves both."""
    real = now[1] * was[0] / now[0]
    return (f"Yahoo Finance's close of {symbol} on {day} came as {real:.2f}; until now {was[1]:.2f} from its quote was used."
            if abs(real - was[1]) > 0.011 else None)


def load_yfinance(
    symbol: Union[str, List[str]],
    start: Optional[Union[str, datetime]] = None,
    end: Optional[Union[str, datetime]] = None,
    period: str = "1y",
    interval: str = "1d",
    # Fails closed. KNOWN_BUGS Bug 8 records this as fixed and states the default raises,
    # and `load_yfinance_multiple` below already defaulted to False — but this single-symbol
    # entry point was missed, so the documented protection did not exist here. A silent
    # random-walk substitution behind `warnings.warn` is the worst possible failure for a
    # backtester: the run completes, the numbers look plausible, and they mean nothing.
    allow_synthetic: bool = False,
) -> pd.DataFrame:
    """
    Load OHLCV data from Yahoo Finance using yfinance

    Args:
        symbol: Stock/crypto symbol (e.g., "AAPL", "BTC-USD"), or a list of symbols
        start: Start date (YYYY-MM-DD format or datetime object)
        end: End date (YYYY-MM-DD format or datetime object); Yahoo leaves the end day itself out
        period: Period to download (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
        interval: Data interval (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)
        
    Returns:
        One symbol: DataFrame with datetime index and OHLCV columns. A list: the (date, symbol) frame of
        ``load_yfinance_multiple``.
    """
    if not isinstance(symbol, str):
        frame = load_yfinance_multiple(symbol, start, end, period, interval, allow_synthetic)
        if missing := frame.attrs["symbols_failed"]:  # running on the others would change rankings and trades
            raise ValueError(f"Yahoo Finance has no prices for {', '.join(map(str, missing))}. Check the spelling, take "
                             "it out of the list, or use load_yfinance_multiple to go on without it.")
        return frame
    df = _yfinance_bars(symbol, start, end, period, interval, allow_synthetic)
    if interval == "1d":  # today's unfinished bar is no daily bar
        df = df.loc[df.index.tz_localize(None).normalize() <= _finished_day()(df)]
    validate_ohlcv_frame(df, context=f"load_yfinance({symbol})")
    return df


def _yfinance_bars(symbol, start, end, period, interval, allow_synthetic, kept=None) -> pd.DataFrame:
    """``load_yfinance``'s bars for one symbol, before the price checks. ``kept``: see ``fill_yahoo_closes``."""
    fetch_error: Optional[Exception] = None
    # Create ticker object and attempt download
    try:
        ticker = yf.Ticker(yahoo_name(symbol))
        if start is not None or end is not None:
            # yfinance gives an end alone only the month before it. Ask for the daily history up to it (Yahoo refuses
            # old intraday bars).
            first = "1900-01-01" if start is None and not interval.endswith(("m", "h")) else start
            df = ticker.history(start=first, end=end, period=None, interval=interval)
        else:
            df = ticker.history(period=period, interval=interval)
    except ModuleNotFoundError as e:
        raise ImportError(
            "load_yfinance/load_yfinance_multiple require the optional "
            "yfinance dependency. Install with `pip install 'photontest[yfinance]'` "
            "or `pip install 'photontest[data]'`."
        ) from e
    except ImportError:
        raise
    except Exception as e:
        fetch_error = e
        df = pd.DataFrame()
    
    if df.empty:
        if not allow_synthetic:
            if fetch_error is not None:
                raise ValueError(
                    f"yfinance load failed for {symbol}: {fetch_error}; synthetic fallback is disabled"
                ) from fetch_error
            raise ValueError(
                f"yfinance returned no data for {symbol}; synthetic fallback is disabled"
            )
        if fetch_error is not None:
            warnings.warn(f"yfinance error for {symbol}: {fetch_error}; using synthetic fallback")
        else:
            warnings.warn(f"yfinance returned no data for {symbol}; using synthetic fallback")
        df = _synthetic_series_for_yf(symbol, start=start, end=end, period=period, interval=interval)
    
    # Clean up the data
    df = df.copy()
    # yfinance names an intraday index 'Datetime'
    if isinstance(df.index, pd.DatetimeIndex) and 'Date' not in df.columns:
        df = df.rename_axis('Date')

    # Reset index to get date as column, then set it back as datetime index
    df = df.reset_index()
    # Handle both yfinance ('Date') and synthetic ('index') naming
    if 'Date' not in df.columns and 'index' in df.columns:
        df = df.rename(columns={'index': 'Date'})
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date').sort_index()
    else:
        # Already has a DatetimeIndex from synthetic generator
        if not isinstance(df.index, pd.DatetimeIndex):
            # Try to coerce a 'date' column if present
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date').sort_index()

    # Yahoo stamps bars in the exchange's time zone. A daily or longer bar is a date, so return it plain, like
    # load_csv and the flexdata daily loaders; intraday bars keep the zone for the session code.
    daily_or_longer = interval in {"1d", "5d", "1wk", "1mo", "3mo"}
    zone = str(getattr(df.index, "tz", None) or "") or None
    money = None if fetch_error or allow_synthetic else (getattr(ticker, "history_metadata", None) or {}).get("currency")
    if daily_or_longer and isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    # Add symbol column if not present
    if 'symbol' not in df.columns:
        df['symbol'] = symbol
    
    # Rename columns to match our standard format if needed
    if {'Open', 'High', 'Low', 'Close'}.issubset(set(df.columns)):
        df = df.rename(columns={
            'Open': 'O', 'High': 'H', 'Low': 'L', 'Close': 'C'
        })
    if 'Volume' in df.columns and 'V' not in df.columns:
        df = df.rename(columns={'Volume': 'V'})

    if interval == "1d" and {"O", "H", "L", "C"} <= set(df.columns):
        df = fill_yahoo_closes(df, symbol, kept, zone)
    # yfinance can expose an in-progress trailing bar with missing OHLC values.
    # Drop incomplete price rows so downstream engines only see tradable bars.
    required_ohlc = ['O', 'H', 'L', 'C']
    present_ohlc = [col for col in required_ohlc if col in df.columns]
    if present_ohlc:
        incomplete_mask = df[present_ohlc].isna().any(axis=1)
        if bool(incomplete_mask.any()):
            df = df.loc[~incomplete_mask].copy()
    
    # Ensure we have the required columns but KEEP any additional columns for advanced workflows.
    for col in ['O', 'H', 'L', 'C']:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in loaded data for {symbol}")
    if 'V' not in df.columns:
        df['V'] = 0  # Add volume if missing
    df = _widen_yahoo_bar_ranges(df, symbol)
    base_cols = ['symbol', 'O', 'H', 'L', 'C', 'V']
    extra_cols = [c for c in df.columns if c not in base_cols and c != 'symbol']
    df = df[base_cols + extra_cols]
    if money:  # what the prices are quoted in, for Settings Currency: GBp in London is a hundredth of GBP
        df.attrs["symbol_currency"] = {symbol: money}
    return df


def _infer_days_from_period(period: str) -> int:
    mapping = {
        '1d': 1,
        '5d': 5,
        '1mo': 21,
        '3mo': 63,
        '6mo': 126,
        '1y': 252,
        '2y': 504,
        '5y': 1260,
        '10y': 2520,
        'ytd': 180,
        'max': 2520,
    }
    return mapping.get(str(period), 60)


def _synthetic_series_for_yf(symbol: str, start=None, end=None, period: str = '3mo', interval: str = '1d') -> pd.DataFrame:
    """Generate a deterministic synthetic OHLCV series as offline fallback."""
    # Determine date range
    if start is not None and end is not None:
        idx = pd.date_range(pd.to_datetime(start), pd.to_datetime(end), freq='B')
    else:
        n = _infer_days_from_period(period)
        idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n, freq='B')
    n = len(idx)
    # Deterministic RNG per symbol
    seed_material = "\0".join(
        (str(symbol), str(start), str(end), str(period), str(interval))
    ).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.02, size=n)
    C = 100.0 * np.exp(np.cumsum(rets))
    O = C * (1 + rng.normal(0, 0.001, size=n))
    H = np.maximum(O, C) * (1.005 + rng.normal(0, 0.0005, size=n))
    L = np.minimum(O, C) * (0.995 + rng.normal(0, 0.0005, size=n))
    V = rng.integers(500_000, 5_000_000, size=n)
    df = pd.DataFrame({'O': O, 'H': H, 'L': L, 'C': C, 'V': V}, index=idx)
    df['symbol'] = symbol
    return df[['symbol', 'O', 'H', 'L', 'C', 'V']]


def load_yfinance_multiple(
    symbols: List[str],
    start: Optional[Union[str, datetime]] = None,
    end: Optional[Union[str, datetime]] = None,
    period: str = "1y",
    interval: str = "1d",
    allow_synthetic: bool = False,
) -> pd.DataFrame:
    """
    Load OHLCV data for multiple symbols from Yahoo Finance
    
    Args:
        symbols: List of symbols to download
        start: Start date
        end: End date  
        period: Period to download
        interval: Data interval
        
    Returns:
        DataFrame with (date, symbol) MultiIndex
    """
    dfs = []
    failed_symbols = []
    
    for symbol in symbols:
        try:
            df = load_yfinance(
                symbol,
                start=start,
                end=end,
                period=period,
                interval=interval,
                allow_synthetic=allow_synthetic,
            )
            dfs.append(df)
        except Exception as e:
            failed_symbols.append(symbol)
            logger.warning("Failed to load data for %s: %s", symbol, e)
    
    if not dfs:
        if failed_symbols:
            raise ValueError(
                "No data could be loaded for any of the provided symbols; "
                f"failed symbols: {failed_symbols}"
            )
        raise ValueError("No data could be loaded for any of the provided symbols")
    
    if failed_symbols:
        warning_message = (
            f"Failed to load data for {len(failed_symbols)} symbol(s): {', '.join(failed_symbols)}"
        )
        warnings.warn(warning_message, UserWarning)
        logger.warning("Loaded %s symbols; failed: %s", len(dfs), failed_symbols)

    combined = prepare_multiindex_data(dfs)
    combined.attrs["symbol_currency"] = {symbol: code for df in dfs for symbol, code in (df.attrs.get("symbol_currency") or {}).items()}
    combined.attrs["symbols_requested"] = list(symbols)
    combined.attrs["symbols_fetched"] = [str(symbol) for symbol in symbols if symbol not in failed_symbols]
    combined.attrs["symbols_failed"] = list(failed_symbols)
    return combined


def yahoo_symbols(source) -> List[str]:
    """The symbols of a ``yahoo:SPY,QQQ`` (or ``yfinance:SPY,QQQ``) data source; empty for any other source."""
    kind, _, symbols = str(source or "").partition(":")
    if kind.strip().lower() not in {"yahoo", "yfinance"}:
        return []
    return [symbol.strip() for symbol in symbols.split(",") if symbol.strip()]


def yahoo_name(symbol: str) -> str:
    """Yahoo's writing of a symbol. A class share is BRK-B there, and BRK.B everywhere else (Alpaca, PhotonData, PhotonOMS, which asks IBKR for BRK B)."""
    return re.sub(r"\A([A-Z]{1,4})\.([AB])\Z", r"\1-\2", symbol)


def yahoo_folder() -> Path:
    """Where downloaded Yahoo prices are kept, one Parquet file per symbol."""
    return Path.home() / "PhotonTest" / "data" / "yahoo"


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def completed_sessions(start, now: Optional[pd.Timestamp] = None, calendar: str = "NYSE") -> pd.DatetimeIndex:
    """Sessions of ``calendar`` from ``start`` whose close has already passed."""
    import pandas_market_calendars as mcal

    now = _utc_now() if now is None else now
    exchange = mcal.get_calendar(calendar)
    schedule = exchange.schedule(start, now.tz_convert(exchange.tz).date())
    return pd.DatetimeIndex(schedule.index[schedule["market_close"] < now])


def save_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame`` to ``path``; another reader sees the old file or the whole new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        frame.to_parquet(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _download_yahoo(symbol: str) -> pd.DataFrame:
    """The whole daily history of one symbol; LookupError when Yahoo has none, ConnectionError when it is not reached."""
    log = logging.getLogger("yfinance")
    level = log.level
    log.setLevel(logging.CRITICAL)  # its own notices; the errors here say what to do
    # yfinance otherwise reports a dead connection as a symbol without prices
    debug = getattr(getattr(sys.modules.get("yfinance") or _get_yfinance(), "config", None), "debug", None)
    hidden = getattr(debug, "hide_exceptions", None)
    if hidden is not None:
        debug.hide_exceptions = False
    try:
        path = saved_yahoo_path(symbol)
        kept = pd.read_parquet(path) if path.is_file() else None
        return _yfinance_bars(symbol, None, None, "max", "1d", False, kept).drop(columns="symbol")
    except ValueError as exc:
        cause = exc.__cause__
        if cause is None or type(cause).__name__ in {"YFTzMissingError", "YFPricesMissingError"}:
            raise LookupError(f"Yahoo Finance has no prices for {symbol}.") from exc
        raise ConnectionError(f"Could not reach Yahoo Finance for {symbol} ({str(cause).split(' See ')[0]}). Check the "
                              "internet connection and try again; prices already downloaded are kept.") from exc
    finally:
        log.setLevel(level)
        if hidden is not None:
            debug.hide_exceptions = hidden


def _finished_day() -> Callable[[pd.DataFrame], pd.Timestamp]:
    """The last day whose daily bar is finished, for a frame indexed by date."""
    now = _utc_now()
    session = completed_sessions((now - pd.Timedelta(days=10)).date(), now)[-1]
    yesterday = now.tz_localize(None).normalize() - pd.Timedelta(days=1)
    # weekend bars: a market that never closes, whose day ends at midnight UTC
    return lambda frame: yesterday if (frame.index.day_of_week >= 5).any() else session


def saved_yahoo_path(symbol: str) -> Path:
    return yahoo_folder() / f"{quote(symbol.upper(), safe='^=')}_1d.parquet"


def _yahoo_bars_to(symbol: str, day: pd.Timestamp) -> pd.DataFrame:
    """A symbol's saved Yahoo bars when they reach ``day``, else the ones ``load_saved_yahoo`` gets: what is over does not change, so
    simulated history (``photontest.long_history``) asks Yahoo once."""
    path = saved_yahoo_path(symbol)
    saved = pd.read_parquet(path) if path.is_file() else None
    return saved if saved is not None and saved.index[-1] >= day else load_saved_yahoo([symbol]).xs(symbol, level="symbol")


def load_saved_yahoo(symbols: List[str], long_history: bool = False) -> pd.DataFrame:
    """Daily (date, symbol) bars from Yahoo Finance, whole history, adjusted for splits and dividends.

    Each symbol is saved in ``yahoo_folder()`` and downloaded again only when a session has closed since its last bar
    (at most once in 50 minutes while Yahoo has not published that close; ``stale_yahoo`` names those symbols). A new
    dividend changes every older adjusted price, so a download replaces the whole file, unless it holds less history
    than the file has. An unfinished bar is never saved. A close that the list lacked (``fill_yahoo_closes``) is asked for
    again in the same way, and the run says so when the real one is another. A close read before it was final (``CLOSE_SETTLES``)
    is used, and asked for once more when it is. A symbol Yahoo does not
    have raises, naming every such symbol: running on the others would change rankings and trades.

    ``long_history`` puts simulated bars before the first real one of each fund in ``photontest.long_history.FUNDS``;
    ``attrs["yahoo_simulated"]`` says for each symbol up to which day, and from what. They are never saved.
    """
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise ImportError("PhotonTest saves Yahoo prices as Parquet, which needs pyarrow. Install it with "
                          "`pip install 'photontest[data]'`.") from exc
    finished, bars, unknown, stale = _finished_day(), {}, [], {}
    for symbol in symbols:
        path = saved_yahoo_path(symbol)
        saved = pd.read_parquet(path) if path.is_file() else None

        missing = saved is None or saved.index[-1] < finished(saved) or any(
            pd.Timestamp(day) >= saved.index[-1] - YAHOO_WAIT for name in YAHOO_ATTRS[1:] for day in saved.attrs.get(name) or ())
        settles = None if saved is None else close_settles(saved.index[-1])
        early = settles is not None and path.stat().st_mtime < settles.timestamp() and settles <= _utc_now()
        if early or missing and (saved is None or time.time() - path.stat().st_mtime > 3000):
            try:
                frame = _download_yahoo(symbol.upper())
                frame = frame.loc[:finished(frame)]
                if frame.empty:
                    raise LookupError(f"Yahoo Finance has no finished daily bar for {symbol}.")
            except (LookupError, ConnectionError) as exc:
                if saved is not None:
                    warnings.warn(f"{exc} This run uses the saved prices of {symbol} through {saved.index[-1].date()}.")
                elif isinstance(exc, LookupError):
                    unknown.append(symbol)
                    continue
                else:
                    raise ValueError(str(exc)) from exc
            else:
                # Read again: another run may have saved newer prices during the download.
                saved = pd.read_parquet(path) if path.is_file() else None
                lost = [] if saved is None else saved.index.difference(frame.index)
                # A shorter answer is a fault of the moment. A few days gone from the middle are Yahoo's correction or a
                # gap the next refresh closes, since each one takes the whole history: kept, they would end every update.
                keep = len(lost) > 0 and (lost[0] == saved.index[0] or lost[-1] == saved.index[-1] or len(lost) > len(saved) // 100)
                if len(lost):
                    warnings.warn(f"Yahoo Finance's new prices for {symbol} lack {len(lost)} saved day(s), the first {lost[0].date()}; "
                                  + (f"the saved prices are kept. Delete {path} to take the new ones." if keep else "the new prices are used."))
                if keep:
                    path.touch()  # ask again in an hour, not on every run
                else:
                    for day, close in (saved.attrs.get("yahoo_quoted") or {}).items() if saved is not None else ():
                        if day not in frame.attrs.get("yahoo_quoted", {}) and pd.Timestamp(day) in frame.index and (
                                said := yahoo_close_moved(symbol, day, (saved.at[day, "O"], close), tuple(frame.loc[day, ["O", "C"]]))):
                            warnings.warn(said)
                    save_parquet(frame, path)
                    saved = frame
        if saved.index[-1] < finished(saved):
            stale[symbol] = saved.index[-1].date().isoformat()
        bars[symbol] = saved
    if unknown:
        raise ValueError(f"Yahoo Finance has no prices for {', '.join(unknown)}. Check the spelling on "
                         "finance.yahoo.com, or take the symbol out of the list.")
    made = {}
    if long_history:
        from photontest.long_history import described, simulated_bars

        for symbol, real in bars.items():
            try:
                before = simulated_bars(symbol, real, _yahoo_bars_to)
            except ValueError as exc:
                raise ValueError(f"LongHistory: True needs the prices that {symbol} is simulated from. {exc}") from exc
            if before is not None:
                bars[symbol], made[symbol] = pd.concat([before, real]), described(symbol, before, _yahoo_bars_to)
                bars[symbol].attrs = real.attrs  # what Yahoo said of the fund, its currency among it
    panel = pd.concat(bars, names=["symbol", "date"]).swaplevel().sort_index()
    said = {name: {symbol: frame.attrs[name] for symbol, frame in bars.items() if frame.attrs.get(name)} for name in YAHOO_ATTRS[1:]}
    panel.attrs = {name: value for name, value in {"yahoo_stale": stale, **said, "yahoo_simulated": made}.items() if value}
    # None: the file is older than this fact; ``yahoo_currency`` asks when a run needs it
    panel.attrs["symbol_currency"] = {symbol: (frame.attrs.get("symbol_currency") or {}).get(symbol.upper()) for symbol, frame in bars.items()}
    return panel


def yahoo_currency(symbol: str) -> str:
    """The currency Yahoo quotes ``symbol`` in, also written into its saved prices."""
    path = saved_yahoo_path(symbol)
    try:
        ticker = yf.Ticker(yahoo_name(symbol.upper()))
        ticker.history(period="5d")
        money = ticker.history_metadata["currency"]
    except Exception as exc:
        raise ValueError(f"Could not ask Yahoo Finance for the currency of {symbol}. Check the internet connection and try again.") from exc
    if path.is_file():
        frame, times = pd.read_parquet(path), path.stat()
        frame.attrs["symbol_currency"] = {symbol.upper(): money}
        save_parquet(frame, path)
        os.utime(path, (times.st_atime, times.st_mtime))  # the age of the prices decides when they are asked for again
    return money


def mixed_currency_note(data: pd.DataFrame) -> str | None:
    """Yahoo prices in several currencies in a run that converts nothing."""
    quoted = {symbol: code for symbol, code in (data.attrs.get("symbol_currency") or {}).items() if code}
    if len(set(quoted.values())) < 2 or "import_currencies" in data.attrs:
        return None
    first = {code: symbol for symbol, code in reversed(quoted.items())}
    shown = ", ".join(f"{symbol} ({code})" for code, symbol in list(reversed(first.items()))[:4])
    return f"The prices are in several currencies and are counted as one: {shown}. Write Currency: USD, or your account's, in Settings to convert them"


def stale_yahoo(data: pd.DataFrame) -> dict:
    """``{symbol: last date}`` for the symbols of a loaded Yahoo frame that lacked the last finished session when it
    was loaded. Empty for other data, and for a frame cut before the missing bar."""
    stale = data.attrs.get("yahoo_stale") or {}
    end = data.index.get_level_values(0).max() if stale else None
    return {symbol: last for symbol, last in stale.items() if pd.Timestamp(last) <= end}


def symbol_ends(data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(each symbol's last day with a close, whether the symbol has ended), also for Yahoo symbols without a bar in the frame.

    It has ended when its prices stop more than two weeks before the newest ones: it left the market, or nobody updates it.
    A later stop is an update still missing, or another market's holiday."""
    priced, date, symbol = data["C"].notna().to_numpy(), data.index.names.index("date"), data.index.names.index("symbol")
    days = pd.DatetimeIndex(data.index.levels[date]).tz_localize(None).normalize()[data.index.codes[date][priced]]
    last = pd.Series(days).groupby(data.index.codes[symbol][priced]).max()
    late = pd.to_datetime(pd.Series(data.attrs.get("yahoo_stale") or {}, dtype=object))
    last = pd.Series({**late, **dict(zip(data.index.levels[symbol][last.index], last))})
    return last, last < last.max() - pd.Timedelta(days=14)


def stale_yahoo_note(data: pd.DataFrame) -> str | None:
    """``stale_yahoo`` in words, for a run's notes, after the closes found elsewhere and the days left out; None when all is there."""
    end = str(data.index.get_level_values(0).max())
    shown = lambda name: {symbol: days for symbol, days in (data.attrs.get(name) or {}).items() if min(days) <= end}
    stale, words = stale_yahoo(data), [*filter(None, (yahoo_quoted_note(shown("yahoo_quoted")), yahoo_missing_note(shown("yahoo_missing"))))]
    for gone, text in ((False, "Yahoo Finance has not published the last close yet for {}; run again later"),
                       (True, "The Yahoo prices of {} have ended")) if stale else ():
        ended = symbol_ends(data)[1]
        names = [f"{symbol} (last {last})" for symbol, last in stale.items() if ended[symbol] == gone]
        words += [text.format(", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else ""))] if names else []
    return ". ".join(words) or None


def load_crypto_csv(
    path: str,
    symbols: list = None,
    start_date: str = None,
    end_date: str = None,
    max_symbols: int = None,
    partial_input_policy: str = "fail_closed_run",
    validation_mode: str = "strict",
) -> pd.DataFrame:
    """
    Load multi-symbol cryptocurrency data from CSV
    
    Supports Binance futures format: date,symbol,open,high,low,close,volume
    
    Args:
        path: Path to multi-symbol CSV file
        symbols: List of symbols to load (None for all)
        start_date: Start date filter (YYYY-MM-DD)
        end_date: End date filter (YYYY-MM-DD)
        max_symbols: Maximum number of symbols to load (for testing)
        partial_input_policy: Explicitly permit a partial requested universe with
            ``exclude_symbol_with_artifact``. The default fails closed.
        validation_mode: ``strict`` stops at an impossible bar, ``warn`` only warns, ``off`` does not look.
        
    Returns:
        MultiIndex DataFrame with (date, symbol) index and OHLCV columns
        
    Performance: Optimized for large crypto datasets
    """
    partial_input_policy = str(partial_input_policy or "fail_closed_run").strip().lower()
    if partial_input_policy not in _SUPPORTED_PARTIAL_INPUT_POLICIES:
        supported = ", ".join(sorted(_SUPPORTED_PARTIAL_INPUT_POLICIES))
        raise ValueError(f"partial_input_policy must be one of: {supported}")

    requested_symbols = list(symbols) if symbols else None

    df = _read_price_csv(path, symbols=True)

    # Filter by symbols if specified
    if requested_symbols:
        df = df[df['symbol'].isin(requested_symbols)]
        if len(df) == 0:
            raise ValueError(f"No data found for symbols: {requested_symbols}")
    
    # Filter by date range if specified
    if start_date:
        df = df[df['date'] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df['date'] <= pd.to_datetime(end_date)]
    
    # Limit symbols if specified (for testing large datasets)
    if max_symbols:
        available_symbols = df['symbol'].unique()[:max_symbols]
        df = df[df['symbol'].isin(available_symbols)]

    if requested_symbols:
        loaded_symbols = {
            str(symbol) for symbol in df["symbol"].dropna().unique()
        }
        missing_symbols = [
            symbol for symbol in requested_symbols if str(symbol) not in loaded_symbols
        ]
        if missing_symbols and partial_input_policy == "fail_closed_run":
            raise ValueError(
                "Crypto CSV data is missing requested symbols: "
                f"{missing_symbols}"
            )
    
    # Set MultiIndex (date, symbol)
    df = df.set_index(['date', 'symbol'])
    
    # Sort index for performance
    df = df.sort_index()
    
    # Validate data quality
    if df.empty:
        raise ValueError("No data loaded after filtering")
    
    # Check for required columns
    for col in ['O', 'H', 'L', 'C']:
        if col not in df.columns:
            raise ValueError(f"Missing OHLC column: {col}")
    df = widen_bar_ranges(df, os.path.basename(path))
    validate_ohlcv_frame(df.reset_index(drop=False), context=f"load_crypto_csv({path})", mode=validation_mode)
    
    logger.info(
        "Loaded crypto data: %s symbols, %s dates",
        len(df.index.get_level_values('symbol').unique()),
        len(df.index.get_level_values('date').unique()),
    )
    
    return df


def load_multi_symbol_csv(path: str, **kwargs) -> pd.DataFrame:
    """
    Alias for load_crypto_csv - general multi-symbol CSV loader
    
    Args:
        path: Path to multi-symbol CSV file
        **kwargs: Additional arguments for load_crypto_csv
        
    Returns:
        MultiIndex DataFrame with (date, symbol) index
    """
    return load_crypto_csv(path, **kwargs)


_FLEXDATA_COL_MAP = {"open": "O", "high": "H", "low": "L", "close": "C", "volume": "V"}
_FLEXDATA_MANAGED_KEYS = frozenset({"start", "end", "timeframe", "market", "realtime", "stack"})


def bind_realtest_stock_data(panel: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply the same supplied stock-data bindings on managed and frozen inputs."""
    if not isinstance(config, dict):
        config = config.to_dict()
    source = config.get("realtest_source") or {}
    options = config.get("engine_options") or {}
    bindings = options.get("realtest_data_bindings") or {}
    recipes = source.get("import_sources") or []
    files = {"syminfofile": [], "eventlistfile": []}
    event_date_formats = []
    settings = source.get("execution_settings", {}).get("raw_fields", {})
    date_input = next((value for key, value in settings.items() if str(key).casefold() == "dateinput"), "MDY")
    for recipe in recipes:
        date_format = next((str(value).strip().upper() for key, value in recipe.items()
                            if str(key).casefold() == "csvdatefmt"), "")
        for key, values in recipe.items():
            name = str(key).casefold()
            if name == "syminfo":
                name = "syminfofile"
            if name in files:
                paths = values if isinstance(values, list) else [values]
                files[name].extend(paths)
                if name == "eventlistfile":
                    event_date_formats.extend([date_format] * len(paths))
    if not bindings and not any(files.values()):
        return panel
    from .data_sources.symbol_info import attach_sym_info_columns, read_sym_info_files
    from .data_sources.events import build_realtest_event_series, event_column

    out = panel
    metadata = read_sym_info_files(files["syminfofile"]) if files["syminfofile"] else {}
    if bindings.get("metadata"):
        out = attach_sym_info_columns(out, metadata,
                                      [item for item in bindings["metadata"] if item.get("kind") != "instrument"])
    requests = [(int(item["type"]), bool(item["latest"])) for item in bindings.get("events", [])]
    separate_actions = str(options.get("corporate_action_policy") or options.get("dividend_policy") or "none").lower() in {
        "separate_actions", "separate_cash_actions", "raw_with_separate_actions"}
    if separate_actions and files["eventlistfile"] and (-1, False) not in requests:
        requests.append((-1, False))
    tables = []
    for path, date_format in zip(files["eventlistfile"], event_date_formats):
        import csv
        from .realtest_execution import _normalize_csv_date_tokens

        if date_format not in {"", "MDY", "DMY"}:
            raise ValueError("CSVDateFmt must be MDY or DMY for EventList CSV imports")
        with open(path, encoding="utf-8-sig", newline="") as stream:
            header = next((row for row in csv.reader(stream) if any(column.strip() for column in row)), [])
            columns = [column.strip().casefold() for column in header]
            if len(set(columns)) != len(columns):
                raise ValueError(f"{path}: EventList requires unique Symbol, Date, Type, Value headers")
            stream.seek(0)
            table = pd.read_csv(stream, dtype=str, keep_default_na=False)
        # Validate each file's named schema before combining differently ordered headers.
        table.columns = [str(column).strip().casefold() for column in table.columns]
        if len(set(table.columns)) != len(table.columns) or not {"symbol", "date", "type", "value"} <= set(table.columns):
            raise ValueError(f"{path}: EventList requires unique Symbol, Date, Type, Value headers")
        table["date"] = _normalize_csv_date_tokens(table["date"], date_format, date_input=date_input)
        if "time" not in table:
            table["time"] = "0"
        tables.append(table)
    dividend_columns = [column for column in panel if str(column).casefold() in {"dividend", "dividends", "div"}]
    table = (pd.concat(tables, ignore_index=True) if tables else
             pd.DataFrame(columns=["symbol", "date", "type", "value", "time"]))
    has_dividend_events = pd.to_numeric(table["type"], errors="raise").eq(-1).any()
    if any(code == -1 for code, _ in requests) and dividend_columns and not has_dividend_events:
        values = pd.to_numeric(panel[dividend_columns[0]], errors="raise").fillna(0)
        dividends = panel.index.to_frame(index=False).loc[values.to_numpy() != 0].copy()
        days = pd.DatetimeIndex(dividends["date"])
        if days.tz is not None:
            days = days.tz_convert("America/New_York").tz_localize(None)
        dividends["date"] = days.strftime("%Y-%m-%d")
        dividends["type"], dividends["value"], dividends["time"] = -1, values[values != 0].to_numpy(), 0
        table = pd.concat([table, dividends], ignore_index=True) if not table.empty else dividends
    if not requests and not tables:
        return out
    exact_dividend_requested = (-1, False) in requests
    validation_requests = requests.copy()
    if any(code == -1 for code, _ in requests) and not exact_dividend_requested:
        validation_requests.append((-1, False))
    series = build_realtest_event_series(out, table, validation_requests,
        source=", ".join(map(str, files["eventlistfile"])) or "supplied dividend column",
        calendar=str(options.get("calendar") or "NYSE"))
    dividend_key = event_column(-1, False)
    if dividend_key in series:
        amounts = series[dividend_key]
        if dividend_columns:
            for column in dividend_columns:
                supplied = pd.to_numeric(panel[column], errors="raise").fillna(0)
                if not np.array_equal(supplied.to_numpy(), amounts.to_numpy()):
                    raise ValueError(f"Conflicting authoritative dividend series: {column} and Event(-1)")
        if exact_dividend_requested and "dividend" not in out.columns:
            out = out.copy()
            out["dividend"] = amounts
        if not exact_dividend_requested:
            series = series.drop(columns=[dividend_key])
    for column in series:
        if column in out:
            raise ValueError(f"RealTest binding column collides with supplied input: {column}")
    joined = out.join(series)
    joined.attrs = {**out.attrs, "events_timed": bool(tables) and table["time"].astype(str).str.strip().isin(("", "0")).sum() == 0}
    return joined


def load_realtest_stock_recipe(
    recipe: dict, *, start=None, end=None, bindings: dict | None = None,
    supplied_lists=None, identity_coverage=None, bar_coverage=None,
    flexdata_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Read the explicitly supplied stock subset from an existing FlexData store.

    Provider watchlist names are not emulated. A historical provider union must
    have independent entity identities and expected bar keys supplied by its caller.
    This reader never refreshes constituents, profiles, actions or prices.
    """
    from .realtest_execution import read_ordered_csv_symbol_lists, normalize_csv_symbol, _normalize_source_bar_size
    from .realtest_source_models import RealTestSourceModel

    settings = {str(key).casefold(): value for key, value in recipe.items()}
    if str(settings.get("datasource") or "FlexData").casefold() == "norgate":
        raise ValueError("Norgate source parity requires native watchlist and complete adjustment/dividend controls; automatic mapping is deferred")
    if str(settings.get("datasource") or "FlexData").casefold() not in {"flexdata", "csv"}:
        raise ValueError("Stock recipe requires explicitly supplied FlexData or CSV identities; other native providers are unproved")
    for name in ("update", "fundamentals", "classification", "keepnonincluded", "extra"):
        if name in settings:
            raise ValueError(f"Stock recipe {name} requires an evidenced native provider mapping and is deferred")
    if settings.get("adjustment") is not None:
        raise ValueError("Native Adjustment modes require a proved price/action basis; use explicitly supplied FlexData bar options")
    for control in ("RemoveLatest", "NoWeekends", "StartDate", "EndDate", "ExcludeIf"):
        if control.casefold() in settings:
            raise ValueError(f"Stock recipe {control} is not applied by the supplied FlexData loader; use CSV admission")
    declarations = settings.get("includelist", [])
    if isinstance(declarations, str):
        declarations = [declarations]
    historical = any("current" in str(value).casefold() and "past" in str(value).casefold()
                     for value in declarations)
    if historical and (supplied_lists is None or identity_coverage is None or bar_coverage is None):
        raise ValueError("Current & Past historical provider unions require independently supplied identity and bar coverage")
    if supplied_lists is None:
        includes, excludes, ordered = read_ordered_csv_symbol_lists(settings)
        if includes is None:
            raise ValueError("Stock recipe requires explicit literal/file or supplied provider lists; native watchlist aliases are unproved")
        symbols = [spelling for key, spelling in includes.items() if key not in excludes]
    else:
        model = RealTestSourceModel(ordered_include_lists=supplied_lists)
        ordered = model.ordered_include_lists
        _, excludes, _ = read_ordered_csv_symbol_lists({"excludelist": settings.get("excludelist", [])})
        symbols = list({normalize_csv_symbol(symbol): symbol for item in ordered for symbol in item.symbols
                        if normalize_csv_symbol(symbol) not in excludes}.values())
    if not symbols:
        raise ValueError("Stock recipe resolved no included symbols")
    kwargs = dict(flexdata_kwargs or {})
    if settings.get("barsize"):
        declared = _normalize_source_bar_size(settings["barsize"])
        if "timeframe" in kwargs and _normalize_source_bar_size(kwargs["timeframe"]) != declared:
            raise ValueError("Stock recipe BarSize conflicts with the supplied FlexData timeframe")
        kwargs["timeframe"] = declared
    if kwargs.get("sync") or kwargs.get("realtime"):
        raise ValueError("RTS stock recipes are read-only: sync and realtime must be False")
    if any(key in kwargs for key in ("universe", "universe_kwargs", "fundamentals")):
        raise ValueError("RTS stock recipes require explicit symbols; implicit universes and fundamental acquisition are refused")
    kwargs.pop("realtime", None)
    kwargs["sync"] = False
    panel = load_flexdata(symbols, start=start, end=end, realtime=False, **kwargs)
    requested = {normalize_csv_symbol(symbol) for symbol in symbols}
    resolved = {normalize_csv_symbol(symbol) for symbol in panel.index.get_level_values("symbol")}
    if requested != resolved:
        raise ValueError(f"Stock source omitted or changed requested identities: missing={sorted(requested - resolved)}, extra={sorted(resolved - requested)}")
    if historical:
        if set(identity_coverage) != requested or len(set(identity_coverage.values())) != len(requested):
            raise ValueError("Historical provider union identity coverage is incomplete or ambiguous")
        if not isinstance(bar_coverage, pd.MultiIndex) or bar_coverage.has_duplicates:
            raise ValueError("Historical provider union requires independently supplied unique bar keys")
        if not panel.index.equals(bar_coverage.sort_values()):
            raise ValueError("Historical provider union does not match independently supplied bar coverage")
    constituency = settings.get("constituency")
    if bindings and bindings.get("membership") and not constituency:
        raise ValueError("Membership binding requires explicit Constituency: $SPX")
    if constituency and str(constituency).strip().upper() != "$SPX":
        raise ValueError("Only independently evidenced $SPX/GSPC.INDX membership is supported")
    if constituency and bindings and bindings.get("membership"):
        dates = pd.DatetimeIndex(panel.index.get_level_values("date")).unique()
        if dates.tz is not None:
            dates = dates.tz_convert("America/New_York").tz_localize(None)
        coverage = bindings["membership"]
        if not isinstance(coverage, dict) or "dates" not in coverage:
            raise ValueError("Historical membership requires independently supplied covered session dates")
        covered_dates = pd.DatetimeIndex(pd.to_datetime(coverage["dates"])).normalize()
        if not dates.normalize().isin(covered_dates).all():
            raise ValueError("Historical membership date coverage is incomplete for the requested bars")
        import photondata as fd
        membership = fd.index_membership("GSPC.INDX", dates=dates.normalize(),
                                        offline=True, cache=True, refresh=False)
        if membership is None:
            raise ValueError("$SPX membership history is unavailable in the existing offline cache")
        if not isinstance(membership, pd.MultiIndex) or list(membership.names) != ["date", "symbol"]:
            raise ValueError("$SPX membership history must be evidenced (date, symbol) member pairs")
        panel = panel.copy()
        keys = pd.MultiIndex.from_arrays([
            pd.DatetimeIndex(panel.index.get_level_values("date")).tz_convert("America/New_York").tz_localize(None).normalize()
            if panel.index.get_level_values("date").tz is not None else panel.index.get_level_values("date").normalize(),
            panel.index.get_level_values("symbol").map(normalize_csv_symbol)], names=["date", "symbol"])
        members = pd.MultiIndex.from_arrays([membership.get_level_values("date"),
                    membership.get_level_values("symbol").map(normalize_csv_symbol)], names=["date", "symbol"])
        panel["InSPX"] = keys.isin(members).astype(float)
    panel.attrs["realtest_data_source"] = settings.get("datasource")
    panel.attrs["ordered_include_lists"] = [dict(name=item.name, symbols=item.symbols) for item in ordered]
    return panel


def load_flexdata(
    symbols=None,
    *,
    start=None,
    end=None,
    timeframe: str = "1d",
    market: Optional[str] = None,
    realtime: bool = False,
    universe: Optional[object] = None,
    universe_kwargs: Optional[dict] = None,
    datasets=None,
    prices=None,
    close_auction: bool = False,
    **fd_kwargs,
) -> pd.DataFrame:
    """
    Load OHLCV data from a local flexdata store into photontest format.

    Intraday equity bars load adjusted unless ``adjusted=False``; without an explicit ``adjusted`` one warning says
    that live trades raw bars. ``df.attrs["adjusted"]`` keeps the basis of an equity load.
    ``close_auction=True`` (intraday equities, ``adjusted=False`` only, not with ``universe_kwargs``) adds each symbol's
    official closing auction price as the column ``close_auction`` on the bar that holds the session's scheduled close
    only; a timely ``exit_time: session_close`` fills there (``df.attrs["close_auction_missing"]`` counts those bars
    without a print). It is a fill price: a formula that reads it is refused.

    ``datasets=[(name, field), ...]`` also adds each catalog dataset field as the column
    ``sv__<name>__<field>`` by the one read rule of ``StoreValue`` (``data_sources.datasets``).
    ``prices="mark_1h"`` swaps each bar's O H L C for that catalog dataset's, as ``Prices: mark_1h``
    (a bar without an exact record becomes a missing bar; ``df.attrs["prices_missing"]`` counts them).

    Three mutually exclusive modes:
      - **Symbol list**: ``load_flexdata(["AAPL", "MSFT"], start="2015-01-01")``
      - **Dynamic universe**: ``load_flexdata(universe_kwargs=dict(top=500), start="2015-01-01")``
      - **Universe in get()**: ``load_flexdata(universe="sp500", start="2015-01-01")``

    Returns:
        MultiIndex (date, symbol) DataFrame with columns O, H, L, C, V
        (plus any extras like ``vwap`` preserved as-is).

    Invariants:
      - flexdata is imported lazily — it is NOT a hard dependency of photontest.
      - Historical/reproducible data is the default (``realtime=False``); callers
        must opt in explicitly to a partial current-day bar.
      - A string ``symbols`` arg is always wrapped in a list so that flexdata
        returns MultiIndex (single-symbol fd.get returns plain DatetimeIndex).
      - ``stack=True`` is enforced so output shape is always long-form
        MultiIndex (date, symbol) as required by photontest.
      - ``market``/``timeframe`` are used for symbol-list mode and for
        ``universe=...`` (routes to ``fd.get(universe=...)``).
      - ``universe_kwargs`` routes to ``fd.universe(**universe_kwargs)`` which
        does not accept ``market``; pass any universe-specific controls inside
        ``universe_kwargs`` for that legacy path (``adjusted`` too: beside it, it has no effect).
      - Futures ``<root>.n.0`` requests fetch their FlexData root and retain the
        continuous identity in the returned symbol index.
    """
    provided = [symbols is not None, universe_kwargs is not None, universe is not None]
    if sum(int(x) for x in provided) != 1:
        raise ValueError("Provide exactly one of: symbols, universe_kwargs, universe")
    equities = market is None or str(market).casefold() in {"equities", "equity", "stocks"}
    # fd.universe() gets only universe_kwargs: its bars and price basis come from there.
    basis = fd_kwargs if universe_kwargs is None else universe_kwargs
    loaded_timeframe = timeframe if universe_kwargs is None else universe_kwargs.get("timeframe", "1d")
    intraday_equities = equities and str(loaded_timeframe).casefold() not in {"1d", "1w", "1mo", "1y"}
    if close_auction and universe_kwargs is not None:
        raise ValueError("close_auction=True is not supported with universe_kwargs; load symbols=... or universe=...")
    if close_auction and not (intraday_equities and basis.get("adjusted") is False):
        raise ValueError("close_auction=True needs intraday equity bars loaded raw (adjusted=False): the official "
                         "close print is a raw price")
    if intraday_equities and "adjusted" not in basis:
        warnings.warn("load_flexdata: intraday equity bars load adjusted by default, but live trades raw bars; pass "
                      "adjusted=False to test on live's basis (adjusted=True keeps this and ends the warning)",
                      UserWarning, stacklevel=2)

    # One authoritative session control (S6 / Bug 32). A session request travels to `fd.get`
    # in the symbol-list and `universe=` modes, in whichever spelling it arrives (the nested
    # kwarg collapses into `fd_kwargs`, so there is exactly one channel). The legacy
    # `fd.universe` mode does not accept a session — refusing beats silently dropping it,
    # which is how loaded bars and recorded semantics got to disagree.
    session = fd_kwargs.get("session")
    continuous_roots = {}
    explicit_continuous_roots = set()
    if universe_kwargs is not None:
        nested_universe_session = universe_kwargs.get("session")
        if session is not None or nested_universe_session is not None:
            raise ValueError(
                "session is not supported with universe_kwargs: fd.universe() cannot filter "
                "by session, and silently ignoring the request would record semantics the "
                "loaded bars do not have. Use symbols=... or universe=... for session-aware "
                "loads."
            )

    from .data_sources.flexdata_capability import require_flexdata_capability

    require_flexdata_capability()
    import photondata as fd

    if universe_kwargs is not None:
        kw = dict(start=start, end=end, realtime=realtime)
        kw.update(universe_kwargs)
        df = fd.universe(**kw)
    elif universe is not None:
        fd_kwargs_clean = {k: v for k, v in fd_kwargs.items() if k not in _FLEXDATA_MANAGED_KEYS | {"universe"}}
        df = fd.get(
            universe=universe,
            start=start, end=end, timeframe=timeframe,
            market=market, realtime=realtime, stack=True, **fd_kwargs_clean,
        )
    else:
        if isinstance(symbols, str):
            symbols = [symbols]
        fd_kwargs_clean = {k: v for k, v in fd_kwargs.items() if k not in _FLEXDATA_MANAGED_KEYS}
        if str(market).casefold() == "futures" and isinstance(symbols, (list, tuple)):
            for symbol in symbols:
                if isinstance(symbol, str) and symbol.casefold().endswith(".n.0"):
                    root = symbol[:-4].strip()
                    if root:
                        continuous_roots.setdefault(root.casefold(), (root, f"{root.upper()}.N.0"))
            if continuous_roots:
                explicit_roots = {
                    symbol.strip().casefold(): symbol
                    for symbol in symbols
                    if isinstance(symbol, str) and not symbol.casefold().endswith(".n.0")
                }
                explicit_continuous_roots = set(explicit_roots) & set(continuous_roots)
                request_symbols = []
                seen = set()
                for symbol in symbols:
                    if isinstance(symbol, str) and symbol.casefold().endswith(".n.0"):
                        root = symbol[:-4].strip()
                        key = root.casefold()
                        if not root:
                            request_symbols.append(symbol)
                            continue
                        request_symbol = explicit_roots.get(key, root)
                    else:
                        request_symbol = symbol
                        key = symbol.strip().casefold() if isinstance(symbol, str) else None
                    if key in continuous_roots and key in seen:
                        continue
                    if key in continuous_roots:
                        seen.add(key)
                    request_symbols.append(request_symbol)
            else:
                request_symbols = symbols
        else:
            request_symbols = symbols
        df = fd.get(
            request_symbols, start=start, end=end, timeframe=timeframe,
            market=market, realtime=realtime, stack=True, **fd_kwargs_clean,
        )

    if df.empty:
        return df

    if not isinstance(df.index, pd.MultiIndex) or len(df.index.names) < 2:
        raise ValueError("flexdata output must be MultiIndex with date and symbol levels (stack=True)")

    original_attrs = df.attrs.copy()
    # Rename the labels without copying the bars (a 10m crypto panel is tens of millions of rows).
    df = df.copy(deep=False)
    df.rename(columns=_FLEXDATA_COL_MAP, inplace=True)
    df.rename_axis(index=["date", "symbol"], inplace=True)
    required = ("O", "H", "L", "C")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"flexdata output missing required OHLC columns after normalization: {missing}")
    if "V" not in df.columns:
        df["V"] = 0
    if continuous_roots:
        symbol_values = df.index.get_level_values("symbol")
        aliases = []
        replace_root_rows = np.zeros(len(df), dtype=bool)
        for root, logical_symbol in continuous_roots.values():
            root_mask = np.asarray(
                symbol_values.map(lambda value: str(value).casefold() == root.casefold()),
                dtype=bool,
            )
            root_rows = df.loc[root_mask].copy()
            if root_rows.empty:
                continue
            if root.casefold() not in explicit_continuous_roots:
                replace_root_rows |= root_mask
            root_rows.index = pd.MultiIndex.from_arrays(
                [root_rows.index.get_level_values("date"), [logical_symbol] * len(root_rows)],
                names=df.index.names,
            )
            aliases.append(root_rows)
        if replace_root_rows.any():
            df = df.loc[~replace_root_rows]
        if aliases:
            df = pd.concat([df, *aliases])
    df.attrs.update(original_attrs)
    metadata = original_attrs.get("instrument_metadata_by_symbol")
    if continuous_roots and isinstance(metadata, dict):
        remapped = dict(metadata)
        for root, logical_symbol in continuous_roots.values():
            key = next((key for key in metadata if str(key).casefold() == root.casefold()), None)
            if key is not None:
                remapped[logical_symbol] = metadata[key]
                if root.casefold() not in explicit_continuous_roots:
                    remapped.pop(key)
        df.attrs["instrument_metadata_by_symbol"] = remapped
    df.attrs["timeframe"] = timeframe  # secondary hint; options["timeframe"] is primary
    if equities:
        df.attrs["adjusted"] = bool(basis.get("adjusted", True))
    if close_auction:
        prints = load_flexdata(
            sorted({str(symbol) for symbol in df.index.get_level_values("symbol")}), start=start, end=end,
            timeframe="1d", market=market, adjusted=False, get_true_open_close_auction_prices=True,
            **{key: fd_kwargs[key] for key in ("source",) if key in fd_kwargs})
        df = _with_close_prints(df, prints, timeframe)
    if datasets or prices:
        from .data_sources.datasets import bind_frame, frame_clock, resolve_binding

        crypto = str(market).casefold() == "crypto"  # FlexData's Binance bars are stamped with their open time
        if frame_clock(df)["timeframe"] != "1d" and not df.attrs.get("bar_label") and not crypto:
            raise ValueError("load_flexdata(datasets=..., prices=...) on intraday bars needs the bars' label: set "
                             "df.attrs['bar_label'] or bind with data_sources.datasets.bind_datasets")
        df = bind_frame(df, resolve_binding(datasets or (), prices=prices), flexdata_crypto=crypto)
    return df


def _with_close_prints(df: pd.DataFrame, prints: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """``df`` with the daily official close print (``prints["close_auction"]``) on the bar that holds the session's
    scheduled close only (XNYS calendar, half days too; bars are labelled at their start unless
    ``df.attrs["bar_label"]`` says otherwise). A symbol without that bar gets none (it fills at its last close)."""
    from .bar_context import resolve_calendar_trading_windows
    from .engine.strategy_clock import _INTRADAY_TIMEFRAME_MINUTES, _normalize_timeframe_code

    dates = pd.DatetimeIndex(df.index.get_level_values("date"))
    local = dates if dates.tz is None else dates.tz_convert("America/New_York").tz_localize(None)
    days = local.normalize()
    closes = resolve_calendar_trading_windows("XNYS", days.min(), days.max())["end"]
    closes = pd.DatetimeIndex(closes).tz_convert("America/New_York").tz_localize(None)
    close = pd.DatetimeIndex(pd.Series(closes, index=closes.normalize()).reindex(days))
    width = pd.Timedelta(minutes=_INTRADAY_TIMEFRAME_MINUTES[_normalize_timeframe_code(timeframe,
                                                                                       field_name="timeframe")])
    starts = local - width if str(df.attrs.get("bar_label") or "").casefold() in {"end", "close"} else local
    final = np.asarray((starts < close) & (close <= starts + width))
    column = np.full(len(df), np.nan)
    if not prints.empty and "close_auction" in prints.columns:
        daily = pd.DatetimeIndex(prints.index.get_level_values(0))
        daily = (daily if daily.tz is None else daily.tz_convert("America/New_York").tz_localize(None)).normalize()
        values = pd.Series(pd.to_numeric(prints["close_auction"], errors="coerce").to_numpy(dtype=float),
                           index=pd.MultiIndex.from_arrays([daily, prints.index.get_level_values(1).astype(str)]))
        keys = pd.MultiIndex.from_arrays([days[final], df.index.get_level_values("symbol")[final].astype(str)])
        column[final] = values[~values.index.duplicated()].reindex(keys).to_numpy(dtype=float)
    out = df.copy(deep=False)
    out["close_auction"] = column
    out.attrs.update(df.attrs)
    out.attrs["close_auction_missing"] = int(np.count_nonzero(final & ~np.isfinite(column)))
    return out


def load_binance_vision_offset_daily(
    symbols: list[str],
    offset_minutes: int,
    start: str,
    end: str,
    market: str = "spot",
    sync: bool = True,
    **bv_kwargs,
) -> pd.DataFrame:
    """Load Binance Vision 5m bars and aggregate them into shifted daily bars."""
    return load_binance_vision_offset_daily_many(
        symbols, [offset_minutes], start, end, market=market, sync=sync,
        chunk_size=max(1, len(symbols)), **bv_kwargs,
    )[validate_bar_offset(offset_minutes)]


def load_binance_vision_offset_daily_many(
    symbols: list[str],
    offsets: list[int],
    start: str,
    end: str,
    market: str = "um",
    sync: bool = True,
    chunk_size: int = 1,
    include_funding_rates: bool | None = None,
    **bv_kwargs,
) -> dict[int, pd.DataFrame]:
    """Sync once, aggregate all offsets per symbol chunk, then release raw bars."""
    from .data_sources.registry import get_provider
    from .data_sources.binance_funding_rates import _warn_missing_funding, load_daily_funding_rates

    offsets = list(dict.fromkeys(validate_bar_offset(o) for o in offsets))
    if not offsets:
        raise ValueError("offsets cannot be empty")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if include_funding_rates and market != "um":
        raise ValueError("Funding rates require market='um'")
    default_funding = include_funding_rates is None and market == "um"
    requested_symbols = list(symbols)
    provider = get_provider(
        "binancevision",
        {"market": market, "interval": "5m"},
    )

    if sync:
        if include_funding_rates:
            bv_kwargs["include_funding_rates"] = True
        sync_report = provider.ensure_synced(
            start_date=start,
            end_date=end,
            symbols=requested_symbols,
            **bv_kwargs,
        )
        if sync_report is not None and (
            getattr(sync_report, "success", True) is False
            or getattr(sync_report, "status", "completed") != "completed"
        ):
            details = "; ".join(str(item) for item in getattr(sync_report, "errors", ()))
            status = getattr(sync_report, "status", "failed")
            raise ValueError(
                f"Binance Vision 5m sync failed with status={status}"
                + (f": {details}" if details else "")
            )

    parts = {o: [] for o in offsets}
    missing_funding = set()
    for start_idx in range(0, len(requested_symbols), chunk_size):
        chunk = requested_symbols[start_idx : start_idx + chunk_size]
        raw = provider.load(start_date=start, end_date=end, symbols=chunk, include_funding_rates=False)
        for offset in offsets:
            aggregated = _aggregate_binance_offset_chunk(raw, chunk, offset)
            if include_funding_rates or default_funding:
                funding = load_daily_funding_rates(
                    market=market, start_date=start, end_date=end, symbols=chunk,
                    bar_offset_minutes=offset, _allow_missing=default_funding,
                )
                if not funding.empty:
                    aggregated = aggregated.join(funding, how="left")
                if default_funding:
                    covered = aggregated["funding_rate"].dropna().index.get_level_values("symbol") if not funding.empty else ()
                    missing_funding.update(set(chunk).difference(covered))
            parts[offset].append(aggregated)
        del raw
    result = {}
    for offset, frames in parts.items():
        if not frames:
            raise ValueError("symbols cannot be empty")
        result[offset] = pd.concat(frames).sort_index()
        result[offset].attrs = {"timeframe": "1d", "bar_offset_minutes": offset}
        if (include_funding_rates or default_funding) and "funding_rate" in result[offset]:
            result[offset].attrs["data_provenance"] = {"provider": "binance_vision", "market": market}
    _warn_missing_funding(missing_funding)
    return result


def _aggregate_binance_offset_chunk(raw, requested_symbols, offset):
    if not isinstance(raw, pd.DataFrame):
        raise ValueError("Binance Vision 5m provider returned a non-DataFrame")

    if isinstance(raw.index, pd.MultiIndex) and raw.index.nlevels == 2:
        available_symbols = {
            str(value) for value in raw.index.get_level_values(1).unique()
        }
    elif len(requested_symbols) == 1 and not raw.empty:
        available_symbols = {str(requested_symbols[0])}
    else:
        available_symbols = set()
    missing_symbols = [
        symbol for symbol in requested_symbols if str(symbol) not in available_symbols
    ]
    if missing_symbols:
        raise ValueError(
            "Binance Vision 5m data is missing requested symbols: "
            f"{missing_symbols}"
        )

    canonical_columns = ["O", "H", "L", "C", "V"]
    if set(canonical_columns).issubset(raw.columns):
        ohlcv = raw.loc[:, canonical_columns]
    else:
        lowercase_columns = ["open", "high", "low", "close", "volume"]
        if not set(lowercase_columns).issubset(raw.columns):
            raise ValueError(
                "Binance Vision 5m data is missing required OHLCV columns"
            )
        ohlcv = raw.loc[:, lowercase_columns]

    aggregated = aggregate_offset_daily(ohlcv, offset)
    if not isinstance(aggregated.index, pd.MultiIndex):
        if len(requested_symbols) != 1:
            raise ValueError(
                "Binance Vision 5m data must include a symbol level for multiple symbols"
            )
        aggregated = aggregated.copy()
        aggregated["symbol"] = requested_symbols[0]
        aggregated = (
            aggregated.rename_axis("date").reset_index()
            .set_index(["date", "symbol"])
            .sort_index()
        )
    else:
        aggregated = aggregated.sort_index()
    aggregated.attrs = {
        "timeframe": "1d",
        "bar_offset_minutes": offset,
    }
    return aggregated


def detect_csv_format(path: str) -> dict:
    """
    Detect CSV format (single-symbol vs multi-symbol)
    
    Args:
        path: Path to CSV file
        
    Returns:
        Dictionary with format information
    """
    # Read first few rows to detect format
    sample_df = pd.read_csv(path, nrows=100)
    
    has_symbol_column = 'symbol' in sample_df.columns
    
    if has_symbol_column:
        symbols = sample_df['symbol'].unique().tolist()
        return {
            'type': 'multi_symbol',
            'has_symbol_column': True,
            'symbols': symbols,
            'columns': list(sample_df.columns)
        }
    else:
        return {
            'type': 'single_symbol', 
            'has_symbol_column': False,
            'symbols': [],
            'columns': list(sample_df.columns)
        }


def prepare_multiindex_data(dfs: list) -> pd.DataFrame:
    """
    Combine multiple single-symbol DataFrames into MultiIndex format
    
    Args:
        dfs: List of DataFrames from load_csv() or load_yfinance()
        
    Returns:
        DataFrame with (date, symbol) MultiIndex
    """
    combined = pd.concat(dfs)
    combined_reset = combined.reset_index()
    
    # Find the date column name after reset_index
    date_column = None
    for col in combined_reset.columns:
        if col in ['Date', 'date', 'index'] or pd.api.types.is_datetime64_any_dtype(combined_reset[col]):
            date_column = col
            break
    
    if date_column is None:
        # If no date column found, use the first column that looks like dates
        for col in combined_reset.columns:
            if combined_reset[col].dtype == 'object':
                try:
                    pd.to_datetime(combined_reset[col].iloc[0])
                    date_column = col
                    break
                except:
                    continue
    
    if date_column is None:
        raise ValueError("Could not identify date column in combined data")
    
    # Set the multi-index
    combined = combined_reset.set_index([date_column, 'symbol']).sort_index()
    # Ensure the index is named correctly
    combined.index.names = ['date', 'symbol']
    return combined
