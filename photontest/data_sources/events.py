"""P4-E2: events / earnings — PIT flag builder.

Pure data logic (no engine edits, no external fetch here). Turns a table of earnings dates into a
POINT-IN-TIME (date, symbol) `has_earnings_today` flag matrix (1.0 on an earnings date, else 0.0) —
the flag lands on the EOD earnings date itself (available next bar), never look-ahead. Auto-encoded
by SharedDataCache as a numeric extra (PRE-1 plumbing).
"""
from __future__ import annotations

from typing import Optional
import re
import warnings
from bisect import bisect_right

import numpy as np
import pandas as pd


def ny_session_dates(values) -> pd.DatetimeIndex:
    """New York session date (naive midnight) of each timestamp; naive input is New York time."""
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    return idx.normalize()


def normalize_events(df: pd.DataFrame, *, date_column: str = "earnings_date",
                     symbol_column: str = "symbol") -> pd.DataFrame:
    """Canonicalize a raw events table to (date, symbol) rows; drop unparseable dates / empty
    symbols; de-dup. Raises only on missing required columns."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["date", "symbol"])
    if date_column not in df.columns or symbol_column not in df.columns:
        raise ValueError(f"events require '{date_column}' and '{symbol_column}' columns")
    work = pd.DataFrame({
        "date": pd.to_datetime(df[date_column], errors="coerce"),
        "symbol": df[symbol_column].astype(str),
    })
    work["date"] = ny_session_dates(work["date"])
    work = work[work["date"].notna() & (work["symbol"] != "")]
    return work.drop_duplicates().sort_values(["date", "symbol"]).reset_index(drop=True)


def build_earnings_flags(df: pd.DataFrame, dates, symbols, **kwargs) -> dict:
    """Return {'has_earnings_today': (len(dates) x len(symbols)) float matrix} — 1.0 on every bar
    of the New York session an earnings event falls on, else 0.0. Off-grid events ignored; binary
    (multiple events on the same (date,symbol) stay 1.0). PIT: flag on the event date only."""
    dates = list(dates)
    symbols = list(symbols)
    flags = np.zeros((len(dates), len(symbols)), dtype=np.float64)
    clean = normalize_events(df, **kwargs)
    if clean.empty:
        return {"has_earnings_today": flags}
    session = ny_session_dates(dates)
    sym_to_col = {s: j for j, s in enumerate(symbols)}
    for _, r in clean.iterrows():
        j = sym_to_col.get(str(r["symbol"]))
        if j is not None:
            flags[session == r["date"], j] = 1.0
    return {"has_earnings_today": flags}


_EARNINGS_TIMINGS = {"before_open", "after_close"}


def earnings_days(events: pd.DataFrame, dates, symbols, *, max_ahead: int = 10,
                  assumed_schedule: Optional[int] = None) -> pd.DataFrame:
    """Sessions to the next and since the last earnings report, point in time, on a (date, symbol) index.

    `events` has the FlexData `earnings_events` columns `symbol`, `report_date` and optional `timing`
    ('before_open', 'after_close', or empty when unknown), plus two optional columns:
    `known_date`, the date by whose close that report date was public (dated evidence of the schedule),
    and `period_end`, which groups the rows of one report so that a later row is a schedule revision.
    `dates` are the sessions; counts are in those sessions.

    The reaction session is the report date for before_open and the next session for after_close.
    With unknown timing, `days_since_earnings` uses the next session (the report is surely out by then)
    and `days_to_earnings` uses the report date (the earliest it can move the price).

    - `days_since_earnings`: sessions since the latest reaction session on or before the date (0 on it),
      NaN before the first report inside `dates`. A report date replaced by a later revision never counts as a report.
    - `days_to_earnings`: sessions to the next report date known on that date, NaN beyond `max_ahead`.
      A row counts from its `known_date` until its revision becomes known. Without a `known_date` the
      value is unavailable (NaN): a final report date alone does not show when the schedule was public.
    - `assumed_schedule=n` (research proxy, not point in time): rows without a `known_date` are assumed
      public n sessions before their report date, and a column `assumed_schedule` is 1.0 where
      `days_to_earnings` rests on that assumption.
    """
    missing = {"symbol", "report_date"} - set(events.columns)
    if missing:
        raise ValueError(f"earnings_days: events need columns symbol and report_date; missing {sorted(missing)}")
    if int(max_ahead) != max_ahead or max_ahead < 0:
        raise ValueError("earnings_days: max_ahead must be a whole number of sessions, 0 or more")
    if assumed_schedule is not None and (int(assumed_schedule) != assumed_schedule or assumed_schedule < 0):
        raise ValueError("earnings_days: assumed_schedule must be a whole number of sessions, 0 or more")
    index_dates = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    sessions = ny_session_dates(index_dates).to_numpy("datetime64[ns]")
    n = len(sessions)
    if n > 1 and not (np.diff(sessions) > np.timedelta64(0)).all():
        raise ValueError("earnings_days: dates must be strictly increasing sessions")
    symbols = [str(s) for s in symbols]
    col_of = {s: j for j, s in enumerate(symbols)}
    if "known_date" not in events.columns and assumed_schedule is None:
        warnings.warn("earnings_days: events have no known_date column, so days_to_earnings is unavailable (NaN); "
                      "pass assumed_schedule=n for a labelled research proxy", UserWarning, stacklevel=2)

    def timing_of(value):
        if value is None or (not isinstance(value, str) and pd.isna(value)) or str(value).strip() == "":
            return ""
        text = str(value).strip().casefold()
        if text not in _EARNINGS_TIMINGS:
            raise ValueError(f"earnings_days: timing must be before_open, after_close or empty, not {value!r}")
        return text

    def day_column(name):
        if name not in events.columns:
            return pd.DatetimeIndex([pd.NaT] * len(events))
        return ny_session_dates(pd.to_datetime(events[name], errors="coerce"))

    work = pd.DataFrame({
        "symbol": events["symbol"].astype(str).to_numpy(),
        "report": day_column("report_date"),
        "timing": [timing_of(v) for v in events["timing"]] if "timing" in events.columns else "",
        "known": day_column("known_date"),
        "period": day_column("period_end"),
    })
    work = work[work["report"].notna() & work["symbol"].isin(col_of)].drop_duplicates()
    if n:
        work = work[work["report"] >= sessions[0]]
    work = work.reset_index(drop=True)
    work["event"] = np.arange(len(work))
    grouped = work["period"].notna()
    if grouped.any():
        work.loc[grouped, "event"] = work[grouped].groupby(["symbol", "period"]).ngroup().to_numpy() + len(work)
    undated = work["known"].isna().groupby(work["event"]).agg(["sum", "size"])
    if ((undated["sum"] > 0) & (undated["size"] > 1)).any():
        raise ValueError("earnings_days: one report (symbol, period_end) has several rows and one has no "
                         "known_date; give every revision a known_date")
    work = work.sort_values(["event", "known"], kind="mergesort").reset_index(drop=True)

    report = work["report"].to_numpy("datetime64[ns]")
    p = np.searchsorted(sessions, report, "left")
    on_grid = (p < n) & (sessions[np.minimum(p, max(n - 1, 0))] == report) if n else np.zeros(len(p), bool)
    after = (work["timing"] == "after_close").to_numpy()
    unknown = (work["timing"] == "").to_numpy()
    reaction = p + ((after | unknown) & on_grid)
    target = p + (after & on_grid)
    col = work["symbol"].map(col_of).to_numpy()
    last_revision = ~work["event"].duplicated(keep="last").to_numpy()

    since = np.full((n, len(symbols)), np.nan)
    rows = np.arange(n)
    for j in range(len(symbols)):
        r = np.sort(reaction[last_revision & (col == j) & (reaction < n)])
        k = np.searchsorted(r, rows, "right") - 1
        since[k >= 0, j] = rows[k >= 0] - r[k[k >= 0]]

    dated = work["known"].notna().to_numpy()
    known = np.searchsorted(sessions, work["known"].to_numpy("datetime64[ns]"), "left")
    next_known = np.where(last_revision, n, np.roll(known, -1))

    def days_to(mask, start, stop):
        out = np.full((n, len(symbols)), np.inf)
        lo = np.maximum(start, target - max_ahead)[mask]
        hi = np.minimum(stop - 1, target)[mask]
        keep = target[mask] < n
        lo, hi, t, c = lo[keep], hi[keep], target[mask][keep], col[mask][keep]
        length = np.maximum(hi - lo + 1, 0)
        which = np.repeat(np.arange(len(lo)), length)
        pos = lo[which] + np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length)
        np.minimum.at(out, (pos, c[which]), (t[which] - pos).astype(np.float64))
        return out

    to_known = days_to(dated, known, next_known)
    columns = {"days_to_earnings": to_known, "days_since_earnings": since}
    if assumed_schedule is not None:
        to_assumed = days_to(~dated, np.maximum(target - int(assumed_schedule), 0), np.full(len(work), n))
        columns["days_to_earnings"] = np.minimum(to_known, to_assumed)
        columns["assumed_schedule"] = (to_assumed < to_known).astype(np.float64)
    days_to_all = columns["days_to_earnings"]
    days_to_all[np.isinf(days_to_all)] = np.nan
    index = pd.MultiIndex.from_product([index_dates, symbols], names=["date", "symbol"])
    return pd.DataFrame({name: values.ravel() for name, values in columns.items()}, index=index)


def event_column(event_type: int, latest: bool = False) -> str:
    code = str(event_type) if event_type >= 0 else f"m{-event_type}"
    return f"_rt_event_{code}_{int(latest)}"


def build_realtest_event_series(
    panel: pd.DataFrame, events: pd.DataFrame, requests: list[tuple[int, bool]], *,
    source: str = "EventList", date_format: str = "MDY", calendar: str = "NYSE",
) -> pd.DataFrame:
    """Bind typed events to existing physical daily bars, without adding price rows.

    This-bar events default to zero; latest carries event values including zero.
    Conflicting collisions remain refused until an unrewritten native control
    settles precedence. In-range off-grid events update latest on the next
    physical bar, while exact stays zero; no event is back-stamped.
    """
    from photontest.realtest_execution import normalize_csv_symbol
    from photontest.rts_import import _normalize_rts_date

    columns = {str(key).strip().casefold(): key for key in events.columns}
    if len(columns) != len(events.columns) or not {"symbol", "date", "type", "value"} <= set(columns):
        raise ValueError(f"{source}: EventList requires unique Symbol, Date, Type, Value headers")
    if str(panel.attrs.get("timeframe", "1d")).casefold() not in {"1d", "daily"}:
        raise ValueError(f"{source}: EventList supports only daily completed-bar decisions; intraday is unsettled")
    dates = pd.DatetimeIndex(panel.index.get_level_values("date"))
    if dates.tz is not None:
        dates = dates.tz_convert("America/New_York").tz_localize(None)
    if (dates != dates.normalize()).any():
        raise ValueError(f"{source}: EventList supports only daily completed-bar decisions")
    symbols = [normalize_csv_symbol(value) for value in panel.index.get_level_values("symbol")]
    physical: dict[str, list[tuple[pd.Timestamp, int]]] = {}
    for index, (day, symbol, close) in enumerate(zip(dates, symbols, panel["C"].to_numpy())):
        if not np.isfinite(close):
            continue
        physical.setdefault(symbol, []).append((day, index))
    for symbol, bars in physical.items():
        bars.sort()
        if len({day for day, _ in bars}) != len(bars):
            raise ValueError(f"{source}: duplicate or colliding symbol/date identity {symbol}")
    positions = {symbol: {day: number for number, (day, _) in enumerate(bars)}
                 for symbol, bars in physical.items()}
    close_times = None

    def time_value(raw, row):
        text = str(raw).strip().casefold()
        if text in {"before_open", "after_close"}:
            return 0 if text == "before_open" else 160001
        if re.fullmatch(r"\d{1,6}(?:\.0+)?", text):
            number = int(float(text))
        elif re.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?", text):
            parts = list(map(int, text.split(":")))
            number = parts[0] * 10000 + parts[1] * 100 + (parts[2] if len(parts) == 3 else 0)
        else:
            raise ValueError(f"{source} row {row}: invalid Time; supply before_open or after_close when known")
        hour, minute, second = number // 10000, number // 100 % 100, number % 100
        if hour > 23 or minute > 59 or second > 59:
            raise ValueError(f"{source} row {row}: invalid Time {raw!r}")
        return number

    aligned: dict[tuple[int, int], float] = {}
    latest_updates: dict[tuple[int, int], tuple[pd.Timestamp, float]] = {}
    off_grid: dict[tuple[str, pd.Timestamp, int], float] = {}

    def update_latest(key, day, value):
        previous = latest_updates.get(key)
        if previous is None or day > previous[0]:
            latest_updates[key] = (day, value)
        elif day == previous[0] and value != previous[1]:
            raise ValueError(f"{source}: conflicting duplicate event; native precedence is unsettled")

    for row_number, row in enumerate(events.to_dict("records"), start=2):
        raw_day = row[columns["date"]]
        day = _normalize_rts_date(str(raw_day), date_input=date_format)
        if day is None:
            raise ValueError(f"{source} row {row_number}: invalid Date {raw_day!r}")
        day = pd.Timestamp(day)
        if day != day.normalize():
            raise ValueError(f"{source} row {row_number}: Date must be date-only; supply announcement Time separately")
        raw_type, raw_value = row[columns["type"]], row[columns["value"]]
        try:
            code, value = float(raw_type), float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source} row {row_number}: invalid Type or Value") from exc
        if not np.isfinite(code) or not code.is_integer() or code == 0:
            raise ValueError(f"{source} row {row_number}: Type must be a nonzero integer")
        if not np.isfinite(value):
            raise ValueError(f"{source} row {row_number}: Value must be finite")
        time = time_value(row[columns["time"]], row_number) if "time" in columns else 0
        symbol = normalize_csv_symbol(row[columns["symbol"]])
        position = positions.get(symbol, {}).get(day)
        if position is None:
            warnings.warn(f"{source} row {row_number}: no matching symbol/date bar for {symbol} {day.date()}",
                          UserWarning, stacklevel=2)
            bars = physical.get(symbol, [])
            if bars and bars[0][0] < day < bars[-1][0]:
                source_key = (symbol, day, int(code))
                if source_key in off_grid and off_grid[source_key] != value:
                    raise ValueError(f"{source} row {row_number}: conflicting duplicate event; native precedence is unsettled")
                off_grid[source_key] = value
                next_bar = bisect_right([bar_day for bar_day, _ in bars], day)
                update_latest((bars[next_bar][1], int(code)), day, value)
            continue
        if 0 < time <= 160000:
            if close_times is None:
                from photontest.bar_context import resolve_calendar_trading_windows
                windows = resolve_calendar_trading_windows(calendar, dates.min(), dates.max())
                close_times = {int(session): close.tz_convert("America/New_York")
                               for session, close in windows.groupby("session_id")["end"].max().items()}
            close = close_times.get(int(day.strftime("%Y%m%d")))
            if close is None:
                raise ValueError(f"{source} row {row_number}: timed event on an unverified market session")
            if time > close.hour * 10000 + close.minute * 100 + close.second:
                raise ValueError(f"{source} row {row_number}: early-close Time alignment would expose an announcement before the completed bar")
        bars = physical[symbol]
        if time > 160000:
            position += 1
        if position >= len(bars):
            warnings.warn(f"{source} row {row_number}: after-close event beyond terminal bar for {symbol}",
                          UserWarning, stacklevel=2)
            continue
        key = (bars[position][1], int(code))
        if key in aligned and aligned[key] != value:
            raise ValueError(f"{source} row {row_number}: conflicting duplicate event; native precedence is unsettled")
        aligned[key] = value
        update_latest(key, day, value)

    out = pd.DataFrame(index=panel.index)
    for code, latest in dict.fromkeys(requests):
        values = np.zeros(len(panel), dtype=np.float64)
        for bars in physical.values():
            previous = 0.0
            for _, index in bars:
                key = (index, code)
                if key in latest_updates:
                    previous = latest_updates[key][1]
                values[index] = previous if latest else aligned.get(key, 0.0)
        out[event_column(code, latest)] = values
    return out
