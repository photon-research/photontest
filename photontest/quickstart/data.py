"""Daily ETF bars for the quickstart book: a Yahoo Finance download, or clearly made-up prices for offline use."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = ("SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "SHY")
START = "2006-01-01"
SOURCE = "Yahoo Finance"
MADE_UP_SOURCE = "made-up prices (random, seeded)"
_FIELDS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


class QuickstartDataError(RuntimeError):
    """The prices could not be downloaded or failed a check. ``retry``: trying again later may help."""

    def __init__(self, message: str, *, retry: bool = True):
        super().__init__(message)
        self.retry = retry


def require_parquet() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise QuickstartDataError("PhotonTest saves the prices as Parquet, which needs pyarrow. Install it with "
                            "python -m pip install \"photontest[data]\" (source checkout: "
                            "python -m pip install -e \".[data]\")", retry=False) from exc


def completed_sessions(start: str = START, now: pd.Timestamp | None = None) -> pd.DatetimeIndex:
    """NYSE sessions from ``start`` whose close has already passed."""
    import pandas_market_calendars as mcal

    now = pd.Timestamp.now(tz="UTC") if now is None else now
    today = now.tz_convert("America/New_York").date()
    schedule = mcal.get_calendar("NYSE").schedule(start, today)
    return pd.DatetimeIndex(schedule.index[schedule["market_close"] < now])


def clean_download(raw: pd.DataFrame, sessions: pd.DatetimeIndex, *, max_trailing: int = 5, max_lost: int = 3) -> pd.DataFrame:
    """Check a yfinance ``group_by="ticker"`` frame and return the (date, symbol) O/H/L/C/V panel.

    Every symbol must have a valid bar on every completed NYSE session from the first date all of them traded
    to the last session they all completed. Yahoo leaves the newest close empty for hours after the bell, so up
    to ``max_trailing`` incomplete sessions at the end are left out. Now and then its list loses a whole day: up to
    ``max_lost`` such days are left out for every fund and named in ``attrs["lost_days"]``; more is an error.
    O/H/L/C are scaled by Adj Close / Close, so prices include dividends; volume stays as reported.
    """
    present = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
    if not any(symbol in present and not raw[symbol].dropna(how="all").empty for symbol in SYMBOLS):
        raise QuickstartDataError("Yahoo Finance sent no prices for any fund. Most often there is no internet connection, "
                            "a proxy or firewall blocks finance.yahoo.com, or Yahoo is limiting requests from this "
                            "address")
    bars = {}
    for symbol in SYMBOLS:
        if symbol not in present:
            raise QuickstartDataError(f"Yahoo returned no bars for {symbol}")
        frame = raw[symbol][_FIELDS].dropna(how="all")
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
        if frame.empty:
            raise QuickstartDataError(f"Yahoo returned no bars for {symbol}")
        if frame.index.has_duplicates:
            raise QuickstartDataError(f"{symbol} has duplicate dates")
        bars[symbol] = frame
    first = max(frame.index.min() for frame in bars.values())
    common = sessions[sessions >= first]
    valid = {}
    for symbol, frame in bars.items():
        values = frame.reindex(common).to_numpy(dtype=float)
        valid[symbol] = np.isfinite(values).all(axis=1) & (values[:, :5] > 0).all(axis=1) & (values[:, 5] >= 0)
    complete = np.logical_and.reduce(list(valid.values()))
    if not complete.any():
        raise QuickstartDataError("Yahoo returned no session with a complete bar for every fund")
    last = int(np.flatnonzero(complete)[-1])
    if len(common) - 1 - last > max_trailing:
        raise QuickstartDataError(f"Yahoo's newest bars stop at {common[last].date()}, "
                            f"{len(common) - 1 - last} sessions before the last close")
    common = common[:last + 1]
    if len(common) < 300:
        raise QuickstartDataError("Yahoo returned too little shared history (the book needs at least a year)")
    lost = common[~complete[:last + 1]]
    if len(lost) > max_lost:
        symbol = next(symbol for symbol, ok in valid.items() if not ok[:last + 1].all())
        raise QuickstartDataError(f"{len(lost)} days lack a valid bar, the first for {symbol} on "
                            f"{common[~valid[symbol][:last + 1]][0].date()}")
    common = common.difference(lost)
    panel = {}
    for symbol, frame in bars.items():
        frame = frame.loc[common]
        prices = frame[["Open", "High", "Low", "Close"]].mul(frame["Adj Close"] / frame["Close"], axis=0)
        prices.columns = list("OHLC")
        panel[symbol] = prices.assign(V=frame["Volume"].astype(float))
    out = pd.concat(panel, names=["symbol", "date"]).swaplevel().sort_index()
    # Four decimals: two downloads minutes apart differ in the last float digits, which can flip a close-to-close
    # tie and move a trade; a cent-and-better price keeps runs on the same data the same.
    out[["O", "H", "L", "C"]] = out[["O", "H", "L", "C"]].round(4)
    out = out[["O", "H", "L", "C", "V"]]
    out.attrs["lost_days"] = [f"{day:%Y-%m-%d}" for day in lost]
    return out


def lost_days_note(panel: pd.DataFrame) -> str:
    """In words: the days ``clean_download`` had to leave out; empty when there are none."""
    days = panel.attrs.get("lost_days") or []
    return (f"Yahoo Finance has no complete prices for {' and '.join(days)}, so "
            f"{'this day is' if len(days) == 1 else 'these days are'} left out") if days else ""


def download(path: str | Path, *, retries: int = 1) -> pd.DataFrame:
    """Download the book's bars from Yahoo Finance, check them and write them to ``path`` (parquet)."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise QuickstartDataError(
            "PhotonTest downloads the prices with yfinance, which is not installed. Install it with "
            "python -m pip install \"photontest[data]\" (source checkout: python -m pip install -e \".[data]\")",
            retry=False,
        ) from exc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sessions = completed_sessions()
    end = (sessions[-1] + pd.Timedelta(days=1)).date().isoformat()
    cache = path.parent / ".yfinance-cache"
    cache.mkdir(exist_ok=True)
    yf.set_tz_cache_location(str(cache))
    import logging

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # its per-symbol noise; failures are reported below
    error: Exception | None = None
    # threads=False: yfinance's parallel mode shares one SQLite cache and fails with 'database is locked'.
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(5)
        try:
            raw = yf.download(list(SYMBOLS), start=START, end=end, interval="1d", auto_adjust=False,
                              group_by="ticker", progress=False, threads=False, timeout=30)
            panel = clean_download(raw, sessions)
            break
        except QuickstartDataError as exc:
            error = exc
        except Exception as exc:  # yfinance raises many types (network, rate limit, parsing)
            error = QuickstartDataError(f"{type(exc).__name__}: {exc}")
    else:
        raise error
    import tempfile

    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        panel.to_parquet(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return panel


def made_up_panel(seed: int = 7) -> pd.DataFrame:
    """Generated prices for the book's nine symbols. They look like markets and say nothing about them."""
    sessions = completed_sessions("2006-02-06")
    # (annual drift, annual volatility) loosely shaped like each asset class; the numbers are invented.
    shapes = {"SPY": (.08, .18), "QQQ": (.10, .24), "EFA": (.05, .18), "EEM": (.06, .25), "TLT": (.03, .14),
              "IEF": (.025, .07), "GLD": (.06, .16), "DBC": (.01, .20), "SHY": (.015, .015)}
    frames = {}
    for number, symbol in enumerate(SYMBOLS):
        # One stream per fund and series, so a longer history (a later date) only adds days at the end.
        close_rng, gap_rng, range_rng = (np.random.default_rng([seed, number, k]) for k in range(3))
        drift, vol = shapes[symbol]
        daily = close_rng.normal(drift / 252 - vol ** 2 / 504, vol / np.sqrt(252), len(sessions))
        close = 50.0 * np.exp(np.cumsum(daily))
        gap = gap_rng.normal(0.0, vol / np.sqrt(252) / 4, len(sessions))
        open_ = close * np.exp(-gap)
        wiggle = np.abs(range_rng.normal(0.0, vol / np.sqrt(252) / 2, len(sessions)))
        frames[symbol] = pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * (1 + wiggle),
                                       "L": np.minimum(open_, close) * (1 - wiggle), "C": close,
                                       "V": 1_000_000.0}, index=sessions)
    out = pd.concat(frames, names=["symbol", "date"]).swaplevel().sort_index()
    out.index = out.index.set_names(["date", "symbol"])
    return out
