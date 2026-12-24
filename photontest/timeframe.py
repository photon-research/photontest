"""Timeframe metadata and utilities for intraday strategy support."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from photontest.offset_bars import validate_bar_offset

BARS_PER_SESSION: dict[tuple[str, str], int] = {
    # (timeframe, market) -> bars per regular trading session
    # Equity: 6.5h regular session (09:30–16:00 ET)
    # Crypto: 24h continuous
    ("1d",  "equity"): 1,  ("1d",  "crypto"): 1,
    ("4h",  "equity"): 2,  ("4h",  "crypto"): 6,
    ("1h",  "equity"): 7,  ("1h",  "crypto"): 24,
    ("15m", "equity"): 26, ("15m", "crypto"): 96,
    ("5m",  "equity"): 78, ("5m",  "crypto"): 288,
    ("1m",  "equity"): 390, ("1m", "crypto"): 1440,
    ("2m",  "equity"): 195, ("2m", "crypto"): 720,
    ("10m", "equity"): 39, ("10m", "crypto"): 144,
    ("20m", "equity"): 20, ("20m", "crypto"): 72,
    ("30m", "equity"): 13, ("30m", "crypto"): 48,
    ("8h",  "equity"): 1, ("8h", "crypto"): 3,
}

for _timeframe, _market in tuple(BARS_PER_SESSION):
    if _market == "crypto" and _timeframe != "1d":
        for _crypto_market in ("um", "cm", "spot"):
            BARS_PER_SESSION[(_timeframe, _crypto_market)] = BARS_PER_SESSION[
                (_timeframe, "crypto")
            ]


_INTRADAY_TIMEFRAMES = frozenset(tf for tf, _market in BARS_PER_SESSION if tf != "1d")


def _distinct_dates(index: Any) -> Any:
    """The dates of a ``(date, symbol)`` index, each once and without expanding every row; another index as it is."""
    if isinstance(index, pd.MultiIndex) and len(index) and index.codes[0].min() >= 0:
        return index.levels[0][pd.unique(index.codes[0])]
    return index.get_level_values(0) if isinstance(index, pd.MultiIndex) else index


def infer_market_from_index(index: Any) -> str | None:
    """Infer 24/7 crypto only from evenly spaced, subdaily weekend bars."""
    try:
        timestamps = pd.DatetimeIndex(pd.to_datetime(_distinct_dates(index), errors="coerce"))
    except (TypeError, ValueError, OverflowError):
        return None
    if timestamps.isna().any():
        return None
    timestamps = timestamps.unique().sort_values()
    if len(timestamps) < 2 or not (timestamps.day_of_week >= 5).any():
        return None
    # Nearly every step, not every step: 24/7 files still have rare exchange outages,
    # while session markets (even with weekend sessions) have a gap every day.
    differences = np.diff(timestamps.as_unit("ns").asi8)  # pandas 3 defaults to microseconds
    step = np.median(differences)
    if step >= pd.Timedelta(days=1).value or np.mean(differences == step) < 0.99:
        return None
    return "crypto"


#: Minutes a bar -> its bar size, for the sizes the engines know.
_SIZE_OF_MINUTES = {1: "1m", 2: "2m", 5: "5m", 10: "10m", 15: "15m", 20: "20m", 30: "30m", 60: "1h", 240: "4h", 480: "8h"}


def bar_size(stamps: Any) -> str | None:
    """The bar size of one symbol, read from its bars' times: ``1d`` with at most one bar a day, else the step between most
    bars of a day. None when the times do not make it clear."""
    times = pd.DatetimeIndex(stamps).unique().sort_values()
    if times.isna().any() or len(times) < 2:
        return None
    days = np.asarray(times.tz_localize(None) if times.tz is not None else times, dtype="datetime64[D]")
    steps = np.diff(times.as_unit("ns").asi8)[days[1:] == days[:-1]]
    if not len(steps):
        return "1d"
    lengths, counts = np.unique(steps, return_counts=True)
    step, share = lengths[np.argmax(counts)], counts.max() / len(steps)
    # A gap is a whole number of bars. A day's odd last bar (15:30 to 16:00) is not, and is rare enough.
    if share < 0.75 and not (share >= 0.4 and (steps % step == 0).all()):
        return None
    minutes, rest = divmod(int(step), pd.Timedelta(minutes=1).value)
    return None if rest else _SIZE_OF_MINUTES.get(minutes)


def size_words(size: str) -> str:
    """A bar size as a person says it: daily, 4-hour, 1-minute."""
    return {"1d": "daily", "1w": "weekly", "1mo": "monthly"}.get(size) or size.replace("m", "-minute").replace("h", "-hour")


def how_often(size: str) -> str:
    """How often a strategy on bars of this size decides: once a day, once an hour, every 30 minutes."""
    return {"1h": "once an hour", "1d": "once a day", "1w": "once a week", "1mo": "once a month"}.get(size) or (
        "every " + size.replace("m", " minutes").replace("h", " hours"))


@dataclass(frozen=True)
class TimeframeConfig:
    timeframe: str
    trading_days_per_year: int   # 252 for equities, 365 for crypto
    bars_per_session: int        # 1 for daily, 7 for 1h equity, 24 for 1h crypto
    is_intraday: bool            # Declared intraday duration, even one bar per session

    @property
    def periods_per_year(self) -> int:
        return self.trading_days_per_year * self.bars_per_session


def make_timeframe_config(
    timeframe: str = "1d",
    trading_days_per_year: int = 252,
    market: str = "equity",
    bars_per_session: Optional[int] = None,
    *,
    strict: bool = False,
) -> TimeframeConfig:
    """Build a TimeframeConfig.

    Unknown timeframe strings warn and fall back to daily (bars_per_session=1)
    unless ``strict`` is true.
    bars_per_session override takes precedence over BARS_PER_SESSION lookup.
    """
    timeframe = str(timeframe).strip().lower()
    market = str(market).strip().lower()
    trading_days_per_year = int(trading_days_per_year)
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be > 0")
    if bars_per_session is not None:
        bars_per_session = int(bars_per_session)
        if bars_per_session <= 0:
            raise ValueError("bars_per_session override must be > 0")
    bps = bars_per_session or BARS_PER_SESSION.get((timeframe, market))
    if bps is None:
        message = f"Unknown timeframe '{timeframe}' for market '{market}'"
        if strict:
            raise ValueError(
                f"{message}; provide a supported pair or explicit bars_per_session"
            )
        warnings.warn(
            f"{message}, defaulting to daily",
            UserWarning, stacklevel=2,
        )
        bps = 1
    return TimeframeConfig(
        timeframe=timeframe,
        trading_days_per_year=trading_days_per_year,
        bars_per_session=bps,
        is_intraday=(timeframe in _INTRADAY_TIMEFRAMES or bps > 1),
    )


_TIMEFRAME_OPTION_KEYS = (
    "timeframe",
    "market",
    "bars_per_session",
    "trading_days_per_year",
    "session_boundary_time",
    "bar_offset_minutes",
)


def resolve_timeframe_options(
    options: Mapping[str, Any] | None,
    data: Any,
) -> dict[str, Any]:
    """Apply explicit-option > data-attribute > default precedence.

    Only the public timeframe/session metadata keys are inherited. This keeps
    arbitrary DataFrame/cache metadata out of the engine option surface.
    """

    resolved = dict(options or {})
    attrs: Mapping[str, Any] = {}
    raw_attrs = getattr(data, "attrs", None)
    if isinstance(raw_attrs, Mapping):
        attrs = raw_attrs
    elif isinstance(getattr(data, "build_metadata", None), Mapping):
        attrs = getattr(data, "build_metadata")
    for key in _TIMEFRAME_OPTION_KEYS:
        if key in resolved and resolved[key] not in (None, ""):
            continue
        value = attrs.get(key)
        if value not in (None, ""):
            resolved[key] = value
    resolved["bar_offset_minutes"] = validate_bar_offset(
        resolved.get("bar_offset_minutes", 0)
    )
    return resolved


def validate_time_index_shape(
    data: Any,
    timeframe_config: TimeframeConfig,
    *,
    mode: str = "warn",
    session_boundary_time: str | None = None,
    calendar: str | None = None,
    bar_label: str | None = None,
) -> None:
    """Validate chronological/index assumptions shared by Photon and V1.

    Intraday bars are counted per engine session (on a declared ``calendar`` an
    overnight session is one session, labelled by its trading date). The expected
    count is the calendar session's length in bars when a calendar is declared,
    else ``timeframe_config.bars_per_session``.
    """

    guard_mode = str(mode or "warn").strip().lower()
    if guard_mode not in {"off", "warn", "strict"}:
        guard_mode = "warn"
    if guard_mode == "off":
        return

    seen: set[str] = set()

    def issue(message: str) -> None:
        if guard_mode == "strict":
            raise ValueError(message)
        if message in seen:
            return
        seen.add(message)
        warnings.warn(message, UserWarning, stacklevel=3)

    source = type(data).__name__
    if isinstance(data, pd.DataFrame):
        index = data.index
        # A panel that is doubled or unsorted stops the run by itself, so only the strict guard reads all its rows for that.
        rows_matter = guard_mode == "strict" or not isinstance(index, pd.MultiIndex)
        if rows_matter and index.has_duplicates:
            issue(
                f"Input {source} has duplicate index rows (same timestamp/symbol). "
                "This can break alignment assumptions."
            )
        if rows_matter and not index.is_monotonic_increasing:
            issue(
                f"Input {source} index is not sorted ascending. "
                "Backtest alignment assumes chronological order."
            )
        raw_dates = _distinct_dates(index)
    else:
        raw_dates = getattr(data, "all_dates", None)
        if raw_dates is None:
            raw_dates = getattr(data, "dates", None)
        if raw_dates is None:
            return

    try:
        timestamps = pd.DatetimeIndex(pd.to_datetime(raw_dates, errors="coerce"))
    except (TypeError, ValueError, OverflowError):
        issue(f"Input {source} contains an unreadable date index.")
        return
    if timestamps.isna().any():
        issue(f"Input {source} contains non-datetime/NaT timestamps in its date index.")
        return

    if not isinstance(data, pd.DataFrame):
        if timestamps.has_duplicates:
            issue(f"Input {source} has duplicate timestamps in all_dates.")
        if not timestamps.is_monotonic_increasing:
            issue(f"Input {source} all_dates are not sorted ascending.")

    unique_timestamps = timestamps.unique().sort_values()
    if len(unique_timestamps) < 2:
        return
    if not timeframe_config.is_intraday:
        if detect_intraday((unique_timestamps.tz_localize(None) if unique_timestamps.tz else unique_timestamps).to_numpy()):
            issue(
                "the bars come several times a day, but the run takes each for a day, so its yearly numbers (Sharpe, "
                "volatility) are wrong. Say the bar size, for example options={'timeframe': '1h'} (in a script: "
                "BarSize: Hourly under Settings)"
            )
        return

    from photontest.bar_context import engine_session_ids, scheduled_session_bar_counts

    session_ids = engine_session_ids(
        unique_timestamps,
        session_boundary_time,
        calendar=calendar or None,
        timeframe=timeframe_config.timeframe,
        bar_label=bar_label,
    )
    session_counts = pd.Series(session_ids).value_counts().sort_index()
    scheduled = (
        scheduled_session_bar_counts(calendar, session_counts.index, timeframe_config.timeframe)
        if calendar else None
    )
    if scheduled is None:
        expected = pd.Series(int(timeframe_config.bars_per_session), index=session_counts.index)
        expected_text = str(timeframe_config.bars_per_session)
    else:
        # A bar outside every declared window belongs to no scheduled session.
        expected = pd.Series([scheduled.get(int(sid), 0) for sid in session_counts.index],
                             index=session_counts.index)
        expected_text = f"the {calendar} session length"
    irregular = session_counts[session_counts != expected]
    if len(irregular) == 0:
        return
    sample = ", ".join(
        f"{str(int(session_id))[:4]}-{str(int(session_id))[4:6]}-"
        f"{str(int(session_id))[6:8]}={int(count)}"
        + ("" if scheduled is None else f"/{int(expected[session_id])}")
        for session_id, count in irregular.iloc[:5].items()
    )
    issue(
        f"Input {source} has {len(irregular)} session(s) with bar count != expected "
        f"{expected_text} for timeframe="
        f"'{timeframe_config.timeframe}'. Sample: {sample}. This may indicate "
        "missing intraday bars or irregular sessions. If your sessions really hold a different number of bars "
        "(extended hours, 24-hour data), declare bars_per_session (or a calendar): a Daily, Weekly or Monthly "
        "clock decides at a session's last bar only when the session holds the declared count, else on the "
        "next session's first bar."
    )


def detect_intraday(all_dates: np.ndarray) -> bool:
    """Return True if multiple timestamps share the same calendar date.

    Safe for empty and single-element arrays (returns False). The vectorized
    day conversion scans the full timeline so late intraday segments are not
    missed after a long daily prefix.
    """
    if len(all_dates) < 2:
        return False
    try:
        arr = np.asarray(all_dates, dtype="datetime64[ns]")
        day_arr = arr.astype("datetime64[D]")
        return np.unique(day_arr).size < day_arr.size
    except Exception:
        dates_only = {pd.Timestamp(d).date() for d in all_dates}
        return len(dates_only) < len(all_dates)


def daily_bars(period: int, timeframe: str, market: str = "equity") -> int:
    """Convert a period expressed in calendar days to bar count.

    Example: daily_bars(20, '1h') -> 140  (20 days × 7 bars/day for equities)
    Returns period * 1 for unknown timeframes (safe fallback).
    """
    period = int(period)
    if period < 0:
        raise ValueError("period must be >= 0")
    tf = str(timeframe).strip().lower()
    mk = str(market).strip().lower()
    return period * BARS_PER_SESSION.get((tf, mk), 1)
