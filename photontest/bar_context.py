"""Bar-level calendar/session context helpers for expression evaluation."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .timeframe import make_timeframe_config


def resolve_calendar_trading_windows(
    calendar: str, start_date: Any, end_date: Any
) -> pd.DataFrame:
    """Resolve declared trading windows in UTC without live services.

    One session can have multiple windows (lunch or scheduled interruptions).
    Session IDs follow the calendar's trading date, including overnight venues.
    These are scheduled bounds, not evidence that supplied prices cover them.
    The process keeps its last 64 answers (a live minute event asks the same one
    about ten times, at 0.13 s each); the caller gets its own copy.
    """
    # The text tells one instant's two civil dates apart (equal timestamps in two timezones).
    return _trading_windows(calendar, start_date, end_date, (str(start_date), str(end_date))).copy()


@lru_cache(maxsize=64)
def _trading_windows(calendar: str, start_date: Any, end_date: Any, _text: tuple[str, str]) -> pd.DataFrame:
    try:
        import pandas_market_calendars as mcal
    except ImportError as exc:
        raise ImportError(
            "Declared clock calendars require pandas-market-calendars"
        ) from exc
    try:
        market_calendar = mcal.get_calendar(calendar)
    except (RuntimeError, KeyError) as exc:
        raise ValueError(f"Unknown clock calendar {calendar!r}") from exc
    schedule = market_calendar.schedule(
        start_date=start_date, end_date=end_date, tz="UTC", interruptions=True
    )
    break_columns = [("break_start", "break_end")]
    break_columns.extend(
        (column, column.replace("interruption_start_", "interruption_end_", 1))
        for column in schedule.columns
        if column.startswith("interruption_start_")
    )
    rows = []
    for session_date, session in schedule.iterrows():
        start, end = session["market_open"], session["market_close"]
        closures = sorted(
            (max(start, session[left]), min(end, session[right]))
            for left, right in break_columns
            if left in session and right in session
            and pd.notna(session[left]) and pd.notna(session[right])
            and session[right] > start and session[left] < end
        )
        cursor = start
        session_id = int(session_date.strftime("%Y%m%d"))
        for left, right in closures:
            if left > cursor:
                rows.append((session_id, cursor, left))
            cursor = max(cursor, right)
        if cursor < end:
            rows.append((session_id, cursor, end))
    result = pd.DataFrame(rows, columns=["session_id", "start", "end"])
    return result.astype({
        "session_id": "int32",
        "start": "datetime64[ns, UTC]",
        "end": "datetime64[ns, UTC]",
    })


@lru_cache(maxsize=64)
def calendar_sessions(calendar: str, first: np.datetime64, last: np.datetime64) -> np.ndarray:
    """The days (``datetime64[D]``) from ``first`` to ``last`` on which the exchange ``calendar`` has a session."""
    import pandas_market_calendars as mcal

    try:
        days = mcal.get_calendar(calendar).valid_days(pd.Timestamp(first), pd.Timestamp(last))
    except (RuntimeError, KeyError) as exc:
        raise ValueError(f"Unknown clock calendar {calendar!r}") from exc
    return days.tz_localize(None).values.astype("datetime64[D]")


def parse_session_boundary_minutes(session_boundary_time: str | None) -> int:
    """Parse session boundary clock time (`HH:MM`) into minutes from midnight."""
    if session_boundary_time is None:
        return 0
    raw = str(session_boundary_time).strip()
    if not raw:
        return 0
    if ":" not in raw:
        raise ValueError("session_boundary_time must use HH:MM format (e.g. '18:00').")
    hh, mm = raw.split(":", 1)
    hour = int(hh)
    minute = int(mm)
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        raise ValueError("session_boundary_time must be between 00:00 and 23:59.")
    return hour * 60 + minute


def _intraday_minutes(timeframe: str | None) -> int | None:
    if timeframe is None or not str(timeframe).strip():
        return None
    from photontest.engine.strategy_clock import _INTRADAY_TIMEFRAME_MINUTES, _normalize_timeframe_code
    try:
        code = _normalize_timeframe_code(timeframe, field_name="timeframe")
    except ValueError:
        return None
    return _INTRADAY_TIMEFRAME_MINUTES.get(code)


def _calendar_timezone(calendar: str) -> str:
    import pandas_market_calendars as mcal

    return str(mcal.get_calendar(calendar).tz)


def _to_datetime_index(all_dates: Any) -> pd.DatetimeIndex:
    idx = pd.to_datetime(all_dates, errors="coerce")
    dt = pd.DatetimeIndex(idx)
    if dt.isna().any():
        raise ValueError("all_dates contains invalid datetime entries.")
    return dt


def _coerce_period_bound(value: Any, *, end_inclusive: bool) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    if end_inclusive and isinstance(value, str):
        raw = value.strip()
        if raw and len(raw) <= 10 and " " not in raw and "T" not in raw:
            ts = ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return pd.Timestamp(ts)


def _resolve_scheduled_bars_per_session(
    *,
    timeframe: str | None,
    market: str,
    bars_per_session: int | None,
) -> int | None:
    if bars_per_session is not None:
        bars = int(bars_per_session)
        if bars <= 0:
            raise ValueError("bars_per_session must be > 0")
        if timeframe is None or not str(timeframe).strip():
            return bars
    if timeframe is None or not str(timeframe).strip():
        return None
    cfg = make_timeframe_config(
        timeframe=str(timeframe),
        market=str(market or "equity"),
        bars_per_session=bars_per_session,
    )
    return int(cfg.bars_per_session)


def build_period_selected_mask(
    all_dates: Any,
    *,
    analysis_start: Any | None = None,
    analysis_end: Any | None = None,
    start_date: Any | None = None,
    end_date: Any | None = None,
) -> np.ndarray:
    """Build the canonical PeriodSelected mask from engine date-window options."""
    dt = _to_datetime_index(all_dates)
    if len(dt) == 0:
        return np.zeros(0, dtype=bool)
    start_bound = _coerce_period_bound(analysis_start if analysis_start is not None else start_date, end_inclusive=False)
    end_bound = _coerce_period_bound(analysis_end if analysis_end is not None else end_date, end_inclusive=True)
    if dt.tz is not None:
        start_bound, end_bound = (
            bound.tz_localize(dt.tz) if bound is not None and bound.tzinfo is None else bound
            for bound in (start_bound, end_bound)
        )
    mask = np.ones(len(dt), dtype=bool)
    if start_bound is not None:
        mask &= dt >= start_bound
    if end_bound is not None:
        mask &= dt <= end_bound
    return mask


def session_start_instants(days: pd.DatetimeIndex, boundary_minutes: int, timezone: Any) -> pd.DatetimeIndex:
    """Real start instant of each session day: its boundary time in ``timezone``.

    A boundary repeated by a fall-back change starts at its first occurrence, and
    one skipped by a spring-forward change at the first real instant after it.
    """
    nominal = pd.DatetimeIndex(days) + pd.Timedelta(minutes=int(boundary_minutes))
    first = np.ones(len(nominal), dtype=bool)
    starts = nominal.tz_localize(timezone, ambiguous=first, nonexistent="NaT")
    skipped = np.flatnonzero(starts.isna())
    if skipped.size == 0:
        return starts
    # The clock change itself: pandas' "shift_forward" rounds to a whole hour and
    # "shift_backward" is wrong for some zones, so search the gap's real seconds.
    values = starts.as_unit("ns").asi8.copy()
    day = pd.Timedelta(days=1)
    for i in skipped:
        wall = nominal[i]
        before = (wall - day).tz_localize(timezone, nonexistent="shift_forward").utcoffset()
        after = (wall + day).tz_localize(timezone, nonexistent="shift_forward").utcoffset()
        grid = pd.date_range((wall - after).tz_localize("UTC"), (wall - before).tz_localize("UTC"), freq="s")
        first_after = int(np.argmax(grid.tz_convert(timezone).tz_localize(None) >= wall))
        values[i] = grid[first_after].as_unit("ns").value
    return pd.DatetimeIndex(values.view("datetime64[ns]")).tz_localize("UTC").tz_convert(timezone)


def compute_session_ids(all_dates: Any, session_boundary_time: str | None = None) -> np.ndarray:
    """Return integer session IDs (YYYYMMDD), optionally boundary-shifted.

    A timezone-aware bar belongs to the session whose start instant is at or
    before it and whose next start instant is after it, so a clock change cannot
    put a later bar back into an earlier session. Naive stamps compare wall time.
    """
    dt = _to_datetime_index(all_dates)
    if len(dt) == 0:
        return np.zeros(0, dtype=np.int32)
    boundary_minutes = parse_session_boundary_minutes(session_boundary_time)
    if dt.tz is not None:
        days = dt.tz_localize(None).normalize().as_unit("ns")
        unique_days, row_day = np.unique(days.asi8, return_inverse=True)
        unique_days = pd.DatetimeIndex(unique_days)
        start = session_start_instants(unique_days, boundary_minutes, dt.tz).as_unit("ns").asi8[row_day]
        next_start = session_start_instants(
            unique_days + pd.Timedelta(days=1), boundary_minutes, dt.tz
        ).as_unit("ns").asi8[row_day]
        stamps = dt.as_unit("ns").asi8
        shift_days = (stamps >= next_start).astype(np.int64) - (stamps < start).astype(np.int64)
        session_dates = days + pd.to_timedelta(shift_days, unit="D")
    elif boundary_minutes <= 0:
        session_dates = dt
    else:
        minute_of_day = dt.hour.to_numpy() * 60 + dt.minute.to_numpy()
        shift_days = (minute_of_day < boundary_minutes).astype(np.int64)
        session_dates = dt - pd.to_timedelta(shift_days, unit="D")
    return session_dates.strftime("%Y%m%d").astype(np.int32).to_numpy()


def _edge_label(bar_label: str | None) -> str | None:
    label = None if bar_label is None else str(bar_label).strip().lower()
    return {"open": "start", "close": "end"}.get(label, label)


def _calendar_sessions(
    dt: pd.DatetimeIndex,
    session_id: np.ndarray,
    calendar: str | None,
    minutes: int | None,
    label: str | None,
) -> tuple[np.ndarray, pd.DataFrame | None, np.ndarray | None, np.ndarray | None]:
    """Return (session ids, calendar windows, UTC bar stamps, settled mask) on a declared calendar."""
    if not calendar:
        return session_id, None, None, None
    civil_dates = pd.to_datetime(np.unique(session_id).astype(str), format="%Y%m%d")
    windows = resolve_calendar_trading_windows(
        calendar, civil_dates[0] - pd.Timedelta(days=7), civil_dates[-1] + pd.Timedelta(days=40)
    )
    if minutes is None:
        return session_id, windows, None, None
    # A bar inside a declared window belongs to that window's session,
    # which an overnight venue labels by its trading date; a bar outside
    # every window keeps its own date.
    all_starts = windows["start"].array.asi8
    all_ends = windows["end"].array.asi8
    all_ids = windows["session_id"].to_numpy(dtype=np.int32)
    local = dt if dt.tz is not None else dt.tz_localize(_calendar_timezone(calendar))
    stamps = local.tz_convert("UTC").as_unit("ns").asi8

    def owner(points: np.ndarray) -> np.ndarray:
        index = np.searchsorted(all_starts, points, side="right") - 1
        inside = (index >= 0) & (points < all_ends[np.maximum(index, 0)])
        return np.where(inside, all_ids[np.maximum(index, 0)], session_id).astype(np.int32)

    if label in {"start", "end"}:
        # A point inside each bar: its start, or just before its end.
        return owner(stamps - (1 if label == "end" else 0)), windows, stamps, None
    # Without the bar's edge only a timestamp on a window boundary is
    # ambiguous: it settles where both readings give one session.
    as_start, as_end = owner(stamps), owner(stamps - 1)
    settled = as_start == as_end
    return np.where(settled, as_start, session_id).astype(np.int32), windows, stamps, settled


def _bar_ends(dt: pd.DatetimeIndex, minutes: int, windows: pd.DataFrame | None, stamps: np.ndarray | None) -> pd.DatetimeIndex:
    """When bars stamped at their start end; on a declared calendar a session's last, shortened bar ends at the close."""
    if windows is None or stamps is None:
        return dt + pd.Timedelta(minutes=minutes)
    closes = windows["end"].array.asi8
    at = np.searchsorted(windows["start"].array.asi8, stamps, side="right") - 1
    closing = np.where((at >= 0) & (stamps < closes[np.maximum(at, 0)]), closes[np.maximum(at, 0)], np.iinfo(np.int64).max)
    early = np.maximum(stamps + minutes * 60_000_000_000 - closing, 0)
    return dt.as_unit("ns") + pd.Timedelta(minutes=minutes) - pd.to_timedelta(early, unit="ns")


def engine_session_ids(
    all_dates: Any,
    session_boundary_time: str | None = None,
    *,
    calendar: str | None = None,
    timeframe: str | None = None,
    bar_label: str | None = None,
) -> np.ndarray:
    """Return the engine's session id (the session's trading date, YYYYMMDD) for each bar.

    The same key as ``SessionId`` in :func:`build_bar_context_vectors`: on a declared
    calendar an intraday bar belongs to the session whose trading window holds it (an
    overnight session is labelled by its trading date); otherwise the bar's date,
    shifted by ``session_boundary_time``. Reporting groups intraday results by it.
    """
    dt = _to_datetime_index(all_dates)
    session_id = compute_session_ids(dt, session_boundary_time=session_boundary_time)
    if len(dt) == 0:
        return session_id
    return _calendar_sessions(dt, session_id, calendar, _intraday_minutes(timeframe), _edge_label(bar_label))[0]


def scheduled_session_bar_counts(calendar: str, session_ids: Any, timeframe: str | None) -> dict[int, int] | None:
    """Bars each declared calendar session should hold at ``timeframe`` (its trading windows' length).

    A CME equity-futures session (17:00-16:00) holds 23 hourly bars; an early close holds fewer.
    Returns None when the timeframe has no fixed bar length.
    """
    minutes = _intraday_minutes(timeframe)
    ids = np.unique(np.asarray(session_ids)).astype(int)
    if minutes is None or ids.size == 0:
        return None
    civil = pd.to_datetime(ids.astype(str), format="%Y%m%d")
    windows = resolve_calendar_trading_windows(
        calendar, civil[0] - pd.Timedelta(days=7), civil[-1] + pd.Timedelta(days=7)
    )
    length = (windows["end"] - windows["start"]).dt.total_seconds() / 60.0
    per_session = length.groupby(windows["session_id"].to_numpy()).sum()
    return {int(session): int(np.ceil(total / minutes - 1e-9)) for session, total in per_session.items()}


def build_bar_context_vectors(
    all_dates: Any,
    session_boundary_time: str | None = None,
    *,
    timeframe: str | None = None,
    market: str = "equity",
    bars_per_session: int | None = None,
    analysis_start: Any | None = None,
    analysis_end: Any | None = None,
    start_date: Any | None = None,
    end_date: Any | None = None,
    include_week: bool = False,
    calendar: str | None = None,
    bar_label: str | None = None,
    timezone: str | None = None,
) -> dict[str, np.ndarray]:
    """Build per-bar vectors used by compile and engine calendar contexts.

    Every value at a bar depends only on that bar, earlier bars and a schedule,
    never on whether a later bar exists. ``calendar`` names a declared exchange
    calendar: period ends then follow its sessions (holidays included), and an
    intraday bar is placed in its session's scheduled hours by its timestamp
    (``bar_label`` start/open or end/close says which edge the timestamp marks;
    naive timestamps are exchange-local), so a missing earlier bar does not hide
    the closing bar and half days end early. Without a calendar the schedule is
    Monday to Friday (every day for ``market='crypto'``): ``EndOfWeek`` is the
    last weekday of the ISO week, ``EndOfMonth`` the last weekday of the month,
    and so on, so a weekday holiday at a period's end shows no flag.
    """
    dt = _to_datetime_index(all_dates)
    d_len = len(dt)
    scheduled_bars_per_session = _resolve_scheduled_bars_per_session(
        timeframe=timeframe,
        market=market,
        bars_per_session=bars_per_session,
    )
    if d_len == 0:
        result = {
            "BarNum": np.zeros(0, dtype=np.int32),
            "BarDate": np.zeros(0, dtype=np.int32),
            "DayOfWeek": np.zeros(0, dtype=np.int8),
            "DateMonth": np.zeros(0, dtype=np.int8),
            "DateYear": np.zeros(0, dtype=np.int16),
            "Day": np.zeros(0, dtype=np.int8),
            "BarTime": np.zeros(0, dtype=np.int32),
            "SessionId": np.zeros(0, dtype=np.int32),
            "TradingDayOfMonth": np.zeros(0, dtype=np.int32),
            "TradingDaysLeftInMonth": np.zeros(0, dtype=np.float32),
            "PeriodSelected": np.zeros(0, dtype=bool),
            "DateBars": np.zeros(0, dtype=np.int32),
            "BarsLeft": np.zeros(0, dtype=np.int32),
            "SessionBarNum": np.zeros(0, dtype=np.int32),
            "EndOfDay": np.zeros(0, dtype=np.float32),
            "EndOfMonth": np.zeros(0, dtype=np.float32),
            "EndOfQuarter": np.zeros(0, dtype=np.float32),
            "EndOfWeek": np.zeros(0, dtype=np.float32),
            "EndOfYear": np.zeros(0, dtype=np.float32),
        }
        if include_week:
            result["RTWeek"] = np.zeros(0, dtype=np.int16)
        return result
    session_id = compute_session_ids(dt, session_boundary_time=session_boundary_time)
    bar_num = np.arange(1, d_len + 1, dtype=np.int32)
    period_selected = build_period_selected_mask(
        dt,
        analysis_start=analysis_start,
        analysis_end=analysis_end,
        start_date=start_date,
        end_date=end_date,
    )
    # A calendar value at a bar uses only that bar, earlier bars and a declared
    # schedule: never the existence or date of a later bar (truncating data or
    # dropping a later bar must not move an earlier flag).
    scheduled_sessions = None
    windows_by_session = None
    minutes = _intraday_minutes(timeframe)
    label = _edge_label(bar_label)
    session_id, windows, stamps, settled = _calendar_sessions(dt, session_id, calendar, minutes, label)
    # Every word that names a bar's time or date names the time the bar ends, as Hour, Minute and BarDateTime do.
    named = _bar_ends(dt, minutes, windows, stamps) if label == "start" and minutes is not None else dt
    zone = _calendar_timezone(calendar) if calendar else timezone  # as Hour: a calendar says the zone, else the run does
    if zone and named.tz is not None:  # stamps without a zone are its local time already
        named = named.tz_convert(zone)
    bar_date = named.strftime("%Y%m%d").astype(np.int32).to_numpy()
    day_of_week = (named.day_of_week.to_numpy(dtype=np.int32) + 1).astype(np.int8)
    date_month = named.month.to_numpy(dtype=np.int8)
    date_year = named.year.to_numpy(dtype=np.int16)
    day = named.day.to_numpy(dtype=np.int8)
    bar_time = (named.hour.to_numpy(dtype=np.int32) * 100 + named.minute.to_numpy(dtype=np.int32)).astype(np.int32)
    if windows is not None:
        scheduled_sessions = np.unique(windows["session_id"].to_numpy(dtype=np.int64))
        if minutes is not None:
            windows_by_session = {
                int(key): (group["start"].array.asi8, group["end"].array.asi8)
                for key, group in windows.groupby("session_id", sort=False)
            }
    session_bar_num = np.ones(d_len, dtype=np.int32)
    for i in range(1, d_len):
        session_bar_num[i] = 1 if session_id[i] != session_id[i - 1] else session_bar_num[i - 1] + 1
    session_starts = np.flatnonzero(np.r_[True, session_id[1:] != session_id[:-1]])
    session_ends = np.r_[session_starts[1:], d_len]
    session_dates = pd.to_datetime(session_id[session_starts].astype(str), format="%Y%m%d")
    one_bar_sessions = bool(np.all(session_ends - session_starts == 1)) and minutes is None
    # Intraday sessions without a declared length cannot place their end: those
    # fields are NaN (unplaceable) and refuse where a strategy reads them. On a
    # calendar without the timestamp's bar edge, the scheduled session count is
    # known (where the session is) but the bar's slot is not.
    unplaceable = scheduled_bars_per_session is None and windows_by_session is None and not one_bar_sessions
    slot_unknown = windows_by_session is not None and label not in {"start", "end"}
    no_slot = unplaceable or slot_unknown
    date_bars = np.full(d_len, np.nan, dtype=np.float32) if no_slot else np.ones(d_len, dtype=np.int32)
    bars_left = np.full(d_len, np.nan, dtype=np.float32) if no_slot else np.zeros(d_len, dtype=np.int32)
    end_of_day = np.full(d_len, np.nan, dtype=np.float32) if no_slot else np.zeros(d_len, dtype=np.float32)
    points = None
    if windows_by_session is not None and not slot_unknown:
        # A session's last, shortened bar ends at the close.
        points = stamps - (1 if label == "end" else 0)
    for start, end in zip(session_starts, session_ends, strict=True):
        if unplaceable:
            break
        scheduled = None if windows_by_session is None else windows_by_session.get(int(session_id[start]))
        if scheduled is not None:
            # Slot of each bar inside its session's scheduled windows, by timestamp:
            # missing observations never renumber later slots.
            step = minutes * 60_000_000_000
            window_starts, window_ends = scheduled
            slots = -(-(window_ends - window_starts) // step)
            expected = int(slots.sum())
            if slot_unknown:
                date_bars[start:end] = np.where(settled[start:end], expected, np.nan)
                continue
            before = np.r_[0, np.cumsum(slots)[:-1]]
            begin = points[start:end]
            index = np.searchsorted(window_starts, begin, side="right") - 1
            inside_index = np.maximum(index, 0)
            offset = np.minimum((begin - window_starts[inside_index]) // step + 1, slots[inside_index])
            slot = np.where(index >= 0, before[inside_index] + offset, 0)
            inside = (index >= 0) & (begin < window_ends[inside_index])
            date_bars[start:end] = expected
            bars_left[start:end] = np.maximum(expected - slot, 0)
            end_of_day[start:end] = (inside & (slot == expected)).astype(np.float32)
            continue
        if slot_unknown:
            continue
        expected = 1 if scheduled_bars_per_session is None else scheduled_bars_per_session
        seen = session_bar_num[start:end]
        date_bars[start:end] = int(expected)
        bars_left[start:end] = np.maximum(int(expected) - seen, 0)
        end_of_day[start:end] = (seen == int(expected)).astype(np.float32)
    # The next scheduled session after each session: from the declared calendar,
    # else the next day of a weekday schedule (every day for crypto). Never the
    # next observed session, whose existence is future data.
    session_numbers = session_id[session_starts].astype(np.int64)
    # TradingDaysLeftInMonth counts the same schedule's sessions after each session up to the month end (0 on
    # the month's last session, so EndOfMonth == (TradingDaysLeftInMonth == 0)); NaN where the declared schedule
    # stops before the month ends (EndOfMonth is 0 there).
    if scheduled_sessions is not None:
        position = np.searchsorted(scheduled_sessions, session_numbers, side="right")
        following = scheduled_sessions[np.minimum(position, len(scheduled_sessions) - 1)]
        following = np.where(position < len(scheduled_sessions), following, -1)
        next_dates = pd.to_datetime(np.where(following > 0, following, 19700101).astype(str), format="%Y%m%d")
        next_known = following > 0
        days_left = _scheduled_days_left_in_month(scheduled_sessions, session_numbers)
    else:
        days = session_dates.to_numpy().astype("datetime64[D]")
        month_end = (days.astype("datetime64[M]") + 1).astype("datetime64[D]")
        if str(market or "").strip().lower() == "crypto":
            following_days = days + np.timedelta64(1, "D")
            days_left = (month_end - days).astype(np.int64) - 1
        else:
            following_days = np.busday_offset(days, 1, roll="backward")
            days_left = np.busday_count(days + np.timedelta64(1, "D"), month_end)
        next_dates = pd.DatetimeIndex(following_days.astype("datetime64[ns]"))
        next_known = np.ones(len(session_dates), dtype=bool)
    month = session_dates.month.to_numpy(dtype=np.int16)
    next_month = next_dates.month.to_numpy(dtype=np.int16)
    year = session_dates.year.to_numpy(dtype=np.int16)
    next_year = next_dates.year.to_numpy(dtype=np.int16)
    iso, next_iso = session_dates.isocalendar(), next_dates.isocalendar()
    period_change = {
        "EndOfMonth": (month != next_month) | (year != next_year),
        "EndOfQuarter": ((month - 1) // 3 != (next_month - 1) // 3) | (year != next_year),
        "EndOfWeek": (iso.week.to_numpy() != next_iso.week.to_numpy())
        | (iso.year.to_numpy() != next_iso.year.to_numpy()),
        "EndOfYear": year != next_year,
    }
    period_flags = {}
    owner = np.repeat(np.arange(len(session_starts)), session_ends - session_starts)
    for name, change in period_change.items():
        period_flags[name] = (end_of_day * (change & next_known)[owner]).astype(np.float32)
    end_of_month = period_flags["EndOfMonth"]
    end_of_quarter = period_flags["EndOfQuarter"]
    end_of_week = period_flags["EndOfWeek"]
    end_of_year = period_flags["EndOfYear"]
    trading_day_of_month = np.ones(d_len, dtype=np.int32)
    month_key = None
    month_day = 0
    for start, end in zip(session_starts, session_ends, strict=False):
        sid = str(int(session_id[start]))
        current_key = (sid[:4], sid[4:6])
        if current_key != month_key:
            month_key = current_key
            month_day = 1
        else:
            month_day += 1
        trading_day_of_month[start:end] = month_day
    trading_days_left = np.repeat(np.asarray(days_left, dtype=np.float32), session_ends - session_starts)
    result = {
        "BarNum": bar_num,
        "BarDate": bar_date,
        "DayOfWeek": day_of_week,
        "DateMonth": date_month,
        "DateYear": date_year,
        "Day": day,
        "BarTime": bar_time,
        "SessionId": session_id,
        "TradingDayOfMonth": trading_day_of_month,
        "TradingDaysLeftInMonth": trading_days_left,
        "PeriodSelected": period_selected,
        "DateBars": date_bars,
        "BarsLeft": bars_left,
        "SessionBarNum": session_bar_num,
        "EndOfDay": end_of_day,
        "EndOfMonth": end_of_month,
        "EndOfQuarter": end_of_quarter,
        "EndOfWeek": end_of_week,
        "EndOfYear": end_of_year,
    }
    if include_week:
        result["RTWeek"] = realtest_week_numbers(dt)
    return result


def _scheduled_days_left_in_month(scheduled_sessions: np.ndarray, session_numbers: np.ndarray) -> np.ndarray:
    """Scheduled YYYYMMDD sessions after each session in its month; NaN when the schedule stops inside the month."""
    scheduled = np.asarray(scheduled_sessions, dtype=np.int64)
    current = np.asarray(session_numbers, dtype=np.int64)
    after = np.searchsorted(scheduled, current, side="right")
    month_last = np.searchsorted(scheduled, current // 100 * 100 + 99, side="right")
    known = len(scheduled) > 0 and scheduled[-1] // 100 > current // 100
    return np.where(known, month_last - after, np.nan)


UNPLACEABLE_CALENDAR_MESSAGE = (
    "{names} needs a declared session end: pass timeframe with bars_per_session, or a calendar "
    "with bar_label ('start' or 'end'). Without one, the end of an intraday session is only known "
    "from later bars."
)


def refuse_unplaceable_calendar_reads(calendar: dict[str, np.ndarray], names: Any) -> None:
    """Raise when a read calendar value is NaN (unplaceable without a schedule)."""
    lowered = {str(name).lower() for name in names}
    bad = sorted(key for key, values in calendar.items()
                 if key.lower() in lowered and np.issubdtype(np.asarray(values).dtype, np.floating)
                 and np.isnan(np.asarray(values)).any())
    if bad:
        raise ValueError(UNPLACEABLE_CALENDAR_MESSAGE.format(names=", ".join(bad)))


def run_calendar(dates: Any, options: Any, read: Any, data: Any) -> dict[str, np.ndarray]:
    """``build_bar_context_vectors`` for a run's options and its data as given: the frame's attrs or the cache's build_metadata say
    how the bars are stamped (label, zone) where the options do not. ``read``: the names its formulas use (``RTWeek`` is built
    only when it is one). A run, its probe and a Scan all place their calendar names here."""
    facts = getattr(data, "attrs", None) or getattr(data, "build_metadata", None) or {}
    return build_bar_context_vectors(
        dates, session_boundary_time=options.get("session_boundary_time"), timeframe=options.get("timeframe"),
        market=str(options.get("market", "equity") or "equity"), bars_per_session=options.get("bars_per_session"),
        calendar=options.get("calendar") or None, bar_label=options.get("bar_label") or facts.get("bar_label"),
        timezone=options.get("timezone") or facts.get("timezone"),
        include_week="rtweek" in {str(name).lower() for name in read},
        **{key: options.get(key) for key in ("analysis_start", "analysis_end", "start_date", "end_date")})


def formula_names(calendar: dict[str, np.ndarray], own: Iterable[str] = ()) -> dict[str, np.ndarray]:
    """A calendar with the short names a formula may use, as on the Rust core: every place that gives a formula its calendar asks here.
    A data column of that name (``own``) wins."""
    taken = {str(name).casefold() for name in own}
    return {**calendar, **{short: calendar[name] for short, name in (("Month", "DateMonth"), ("Year", "DateYear"))
                           if name in calendar and short.casefold() not in taken}}


def calendar_matrices(calendar: dict[str, np.ndarray], shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """The formula names of ``build_bar_context_vectors`` as read-only (bars, symbols) matrices."""
    matrices = {}
    for name in ("BarNum", "BarDate", "DayOfWeek", "DateMonth", "DateYear", "RTWeek", "Day", "BarTime",
                 "TradingDayOfMonth", "TradingDaysLeftInMonth", "PeriodSelected", "DateBars", "BarsLeft",
                 "SessionBarNum", "EndOfDay", "EndOfMonth", "EndOfQuarter", "EndOfWeek", "EndOfYear"):
        if name in calendar:
            values = np.asarray(calendar[name])
            kind = (bool if values.dtype == np.bool_ else np.int32 if np.issubdtype(values.dtype, np.integer)
                    else np.float32)
            matrices[name] = np.broadcast_to(np.asarray(values, dtype=kind)[:, np.newaxis], shape)
    return formula_names(matrices)


def realtest_week_numbers(all_dates: Any) -> np.ndarray:
    """Excel WEEKNUM(date, 2): week one contains January 1, Monday starts."""
    dates = _to_datetime_index(all_dates)
    first = pd.DatetimeIndex(pd.to_datetime({"year": dates.year, "month": 1, "day": 1}))
    return ((dates.day_of_year.to_numpy() - 1 + first.day_of_week.to_numpy()) // 7 + 1).astype(np.int16)


def build_session_ohl_matrices(
    open_mat: np.ndarray,
    high_mat: np.ndarray,
    low_mat: np.ndarray,
    session_id: np.ndarray,
    *,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build SessionOpen/SessionHigh/SessionLow matrices with session resets."""
    o = open_mat.astype(dtype, copy=False)
    h = high_mat.astype(dtype, copy=False)
    l = low_mat.astype(dtype, copy=False)
    d_len, n_syms = o.shape
    if d_len == 0:
        empty = np.empty((0, n_syms), dtype=dtype)
        return empty, empty, empty
    session_open = np.empty((d_len, n_syms), dtype=dtype)
    session_high = np.empty((d_len, n_syms), dtype=dtype)
    session_low = np.empty((d_len, n_syms), dtype=dtype)
    cur_open = o[0].copy()
    cur_high = h[0].copy()
    cur_low = l[0].copy()
    session_open[0] = cur_open
    session_high[0] = cur_high
    session_low[0] = cur_low
    for r in range(1, d_len):
        if session_id[r] != session_id[r - 1]:
            cur_open = o[r].copy()
            cur_high = h[r].copy()
            cur_low = l[r].copy()
        else:
            cur_high = np.maximum(cur_high, h[r])
            cur_low = np.minimum(cur_low, l[r])
        session_open[r] = cur_open
        session_high[r] = cur_high
        session_low[r] = cur_low
    return session_open, session_high, session_low


def build_session_vwap_matrix(
    high_mat: np.ndarray,
    low_mat: np.ndarray,
    close_mat: np.ndarray,
    volume_mat: np.ndarray,
    session_id: np.ndarray,
    *,
    dtype: np.dtype,
) -> np.ndarray:
    """SessionVWAP: sum(TP x V) / sum(V) since the session start, TP = (H + L + C) / 3.

    Typical price always (a vendor bar ``vwap`` is raw while adjusted OHLC is not). Bars with a
    missing price or volume, or zero volume, are skipped; NaN until the session's first volume.
    """
    h, l, c, v = (np.asarray(m, dtype=np.float64) for m in (high_mat, low_mat, close_mat, volume_mat))
    d_len, n_syms = h.shape
    out = np.empty((d_len, n_syms), dtype=dtype)
    typical = (h + l + c) / 3.0
    used = np.isfinite(typical) & np.isfinite(v) & (v > 0)
    pv = np.where(used, typical * v, 0.0)
    vol = np.where(used, v, 0.0)
    sum_pv = np.zeros(n_syms)
    sum_v = np.zeros(n_syms)
    for r in range(d_len):
        if r and session_id[r] != session_id[r - 1]:
            sum_pv[:] = 0.0
            sum_v[:] = 0.0
        sum_pv += pv[r]
        sum_v += vol[r]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[r] = np.where(sum_v > 0, sum_pv / sum_v, np.nan)
    return out


def expand_named_session_windows(
    windows: Any,
    start_date: Any,
    end_date: Any,
    *,
    timezone: str,
    symbol: str,
    include_lists: Any = None,
    calendar_windows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Expand one parsed named session onto the existing UTC window format.

    Specific symbol rows replace list rows, which replace general rows. Weekdays
    select the starting local day. A midnight end belongs to the day it ends,
    represented by the preceding local date, like a 24:00 label.
    """
    memberships = {str(name).casefold(): members for name, members in dict(include_lists or {}).items()}
    exact = [w for w in windows if w.symbol is not None and w.symbol.upper() == symbol.upper()]
    unknown_lists = {w.list_name for w in windows if w.list_name is not None and w.list_name.casefold() not in memberships}
    if not exact and unknown_lists:
        raise ValueError("named Session requires membership for include list(s): " + ", ".join(sorted(unknown_lists)))
    listed = [w for w in windows if w.list_name is not None and symbol.upper() in
              {str(item).upper() for item in memberships.get(w.list_name.casefold(), ())}]
    selected = exact or listed or [w for w in windows if w.symbol is None and w.list_name is None]
    first = pd.Timestamp(start_date)
    last = pd.Timestamp(end_date)
    if first.tzinfo is not None:
        first = first.tz_convert(timezone).tz_localize(None)
    if last.tzinfo is not None:
        last = last.tz_convert(timezone).tz_localize(None)
    days = pd.date_range(first.normalize() - pd.Timedelta(days=1), last.normalize(), freq="D")
    rows = []
    calendar_starts = calendar_ends = None
    if calendar_windows is not None:
        calendar_starts = pd.DatetimeIndex(calendar_windows["start"]).as_unit("ns").asi8
        calendar_ends = pd.DatetimeIndex(calendar_windows["end"]).as_unit("ns").asi8
    for day in days:
        for window in selected:
            if window.weekdays is not None and day.day_of_week not in window.weekdays:
                continue
            start = day + pd.Timedelta(minutes=window.start_minute)
            end = day + pd.Timedelta(minutes=window.end_minute)
            if end <= start:
                end += pd.Timedelta(days=1)
            identity = end - pd.Timedelta(nanoseconds=1) if end == end.normalize() else end
            session_id = int(identity.strftime("%Y%m%d"))
            start = start.tz_localize(timezone, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
            end = end.tz_localize(timezone, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
            if calendar_windows is None:
                rows.append((session_id, start, end))
            else:
                # Intersections retain real calendar breaks and early closes.
                left_index = np.searchsorted(calendar_ends, start.value, side="right")
                right_index = np.searchsorted(calendar_starts, end.value, side="left")
                for item in calendar_windows.iloc[left_index:right_index].itertuples(index=False):
                    left, right = max(start, item.start), min(end, item.end)
                    if left < right:
                        rows.append((session_id, left, right))
    result = pd.DataFrame(rows, columns=["session_id", "start", "end"]).astype({
        "session_id": "int32", "start": "datetime64[ns, UTC]", "end": "datetime64[ns, UTC]",
    }).sort_values(["start", "end"]).drop_duplicates().reset_index(drop=True)
    if len(result) > 1 and np.any(result["start"].array.asi8[1:] < result["end"].array.asi8[:-1]):
        raise ValueError("named session windows overlap for symbol " + symbol)
    return result
