"""Immutable strategy clocks on a shared source grid and explicit trading windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from photontest.own_bars import STALE_CLOSE, stale_closes


_BAR_SIZE_ALIASES = {
    "d": "daily",
    "day": "daily",
    "daily": "daily",
    "1d": "daily",
    "w": "weekly",
    "week": "weekly",
    "weekly": "weekly",
    "1w": "weekly",
    "mo": "monthly",
    "month": "monthly",
    "monthly": "monthly",
    "1mo": "monthly",
}


# Keep this table local to the clock boundary.  ``tf_resolve`` has a larger
# expression-resolution contract; this helper only needs the authored clock
# spellings and the finite set of codes supported by the MTF contract.
_DECISION_TIMEFRAME_ALIASES = {
    "m1": "1m",
    "m2": "2m",
    "m5": "5m",
    "m10": "10m",
    "m15": "15m",
    "m20": "20m",
    "m30": "30m",
    "h1": "1h",
    "h4": "4h",
    "h8": "8h",
    "d1": "1d",
    "w1": "1w",
    "hourly": "1h",
    # RealTest's bar size names (Data BarSize, Session clocks and `~` Extern selectors share them; a `~4-Hour`
    # selector reaches here as `H4`, realtest_normalize)
    "minute": "1m",
    "1-minute": "1m",
    "2-minute": "2m",
    "5-minute": "5m",
    "10-minute": "10m",
    "15-minute": "15m",
    "20-minute": "20m",
    "30-minute": "30m",
    "hour": "1h",
    "1-hour": "1h",
    "4-hour": "4h",
    "8-hour": "8h",
}
_DECISION_TIMEFRAME_CODES = frozenset(
    {"1m", "2m", "5m", "10m", "15m", "20m", "30m",
     "1h", "4h", "8h", "1d", "1w", "1mo"}
)
_LEGACY_BAR_SIZE_CODES = {
    "daily": "1d",
    "weekly": "1w",
    "monthly": "1mo",
}
_INTRADAY_TIMEFRAME_MINUTES = {
    "1m": 1,
    "2m": 2,
    "5m": 5,
    "10m": 10,
    "15m": 15,
    "20m": 20,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "8h": 480,
}
_CALENDAR_TIMEFRAME_ORDER = {"1d": 0, "1w": 1, "1mo": 2}
# Calendar clocks (scheduled codes and legacy names): RealTest's Daily, Weekly and Monthly bars
CALENDAR_BAR_SIZES = frozenset({"1d", "1w", "1mo", "daily", "weekly", "monthly"})


def _normalize_timeframe_code(value: Any, *, field_name: str) -> str:
    """Normalize one explicit timeframe code or raise a source-located error."""
    if not isinstance(value, str):
        raise ValueError(
            f"{field_name} must be a timeframe code string; got {value!r}"
        )
    key = value.strip().lower()
    if not key:
        raise ValueError(f"{field_name} must be an explicit timeframe code")

    legacy = _BAR_SIZE_ALIASES.get(key)
    if legacy is not None:
        return _LEGACY_BAR_SIZE_CODES[legacy]
    canonical = key if key in _DECISION_TIMEFRAME_CODES else _DECISION_TIMEFRAME_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(sorted(_DECISION_TIMEFRAME_CODES))
        raise ValueError(
            f"{field_name} must be one of {supported}; got {value!r}"
        )
    return canonical


def normalize_strategy_bar_size(value: Any | None) -> str | None:
    """A strategy's authored ``bar_size``: None (not set, also a blank field) runs on the test clock (the data's
    timeframe); ``daily`` is a Daily clock (``normalize_strategy_clock`` writes it as decision_timeframe
    ``1d``); ``weekly`` and ``monthly`` are completed-period calendar clocks."""
    key = "" if value is None else str(value).strip().lower()
    if not key:
        return None
    normalized = _BAR_SIZE_ALIASES.get(key)
    if normalized is None:
        raise ValueError(
            f"strategy bar_size must resolve to daily, weekly, or monthly; got {value!r}"
        )
    return normalized


def normalize_decision_timeframe(
    value: Any | None,
    *,
    bar_size: Any | None = None,
) -> str | None:
    """Normalize an optional authored strategy decision timeframe.

    ``None`` remains absent so callers can distinguish inheritance from an
    explicit ``1d`` override.  An explicit value is normalized to one of the
    supported duration codes (including the existing ``2m`` code).  A set
    ``bar_size`` (daily, weekly, monthly) is a static clock declaration: an
    explicit decision clock must match it exactly.  Empty, non-string, unknown,
    quarterly and yearly values are rejected rather than treated as absent.
    """
    legacy = normalize_strategy_bar_size(bar_size)
    if value is None:
        return None
    normalized = _normalize_timeframe_code(value, field_name="decision_timeframe")
    if legacy is not None and normalized != _LEGACY_BAR_SIZE_CODES[legacy]:
        raise ValueError(
            f"decision_timeframe {value!r} conflicts with bar_size {bar_size!r}"
        )
    return normalized


def normalize_strategy_clock(bar_size: Any | None, decision_timeframe: Any | None) -> tuple[str | None, str | None]:
    """A strategy's authored clock as (bar_size, decision_timeframe).

    ``bar_size='daily'`` is a Daily clock: it is written as ``decision_timeframe='1d'`` (one path; on daily data it
    is the test clock, on intraday data a scheduled Daily clock), so the stored bar_size is None, weekly or monthly.
    """
    legacy = normalize_strategy_bar_size(bar_size)
    decision = normalize_decision_timeframe(decision_timeframe, bar_size=legacy)
    if legacy == "daily":
        return None, "1d"
    return legacy, decision


def resolve_strategy_timeframe(
    bar_size: Any | None,
    decision_timeframe: Any | None,
    *,
    base_timeframe: Any,
) -> str:
    """Resolve one effective strategy clock against the supplied base clock.

    An explicit decision timeframe wins after alias normalization.  With no
    explicit decision timeframe, an unset bar_size inherits the supplied
    test/base timeframe; a set bar_size (daily, weekly, monthly) is that
    calendar clock.  The result is always a canonical supported
    timeframe code.  This helper only resolves authored clock inputs; it does
    not build a schedule or infer missing data.
    """
    base = _normalize_timeframe_code(base_timeframe, field_name="base_timeframe")
    legacy = normalize_strategy_bar_size(bar_size)
    normalized = normalize_decision_timeframe(
        decision_timeframe,
        bar_size=legacy,
    )
    if normalized is not None:
        return normalized
    if legacy is not None:
        return _LEGACY_BAR_SIZE_CODES[legacy]
    return base


def _validate_timeframe_step(
    source: str,
    target: str,
    *,
    source_name: str,
    target_name: str,
) -> None:
    source_minutes = _INTRADAY_TIMEFRAME_MINUTES.get(source)
    target_minutes = _INTRADAY_TIMEFRAME_MINUTES.get(target)
    if source_minutes is not None and target_minutes is not None:
        if target_minutes < source_minutes:
            raise ValueError(
                f"{source_name} {source!r} is coarser than {target_name} {target!r}"
            )
        if target_minutes % source_minutes:
            raise ValueError(
                f"{target_name} {target!r} must be an integer multiple of "
                f"{source_name} {source!r}"
            )
        return
    if source_minutes is not None and target in _CALENDAR_TIMEFRAME_ORDER:
        return
    if source in _CALENDAR_TIMEFRAME_ORDER and target_minutes is not None:
        raise ValueError(
            f"{source_name} {source!r} is a calendar source and cannot derive "
            f"intraday {target_name} {target!r}"
        )
    if source in _CALENDAR_TIMEFRAME_ORDER and target in _CALENDAR_TIMEFRAME_ORDER:
        if source == "1w" and target == "1mo":
            raise ValueError(
                f"calendar boundaries cannot derive {target_name} {target!r} "
                f"from {source_name} {source!r}"
            )
        if _CALENDAR_TIMEFRAME_ORDER[source] > _CALENDAR_TIMEFRAME_ORDER[target]:
            raise ValueError(
                f"{source_name} {source!r} is coarser than {target_name} {target!r}"
            )
        return
    raise ValueError(
        f"cannot derive {target_name} {target!r} from {source_name} {source!r}"
    )


def validate_timeframe_hierarchy(
    source_timeframe: Any,
    test_timeframe: Any,
    strategy_timeframe: Any,
) -> tuple[str, str, str]:
    """Normalize and validate source, test, and strategy timeframe ordering.

    The source must independently derive both the test and strategy clocks.
    Intraday-to-intraday derivation requires an exact integer multiple.  A
    weekly or monthly test clock requires the strategy to use that same clock;
    daily test clocks may feed weekly/monthly strategy clocks.  Intraday data
    may feed a calendar day, week, or month through caller-supplied session
    boundaries; calendar units are never converted to nominal 24-hour, 7-day,
    or 30-day durations.  Source derivation is checked independently for the
    test and strategy clocks, so a fine source can feed both even when the
    strategy is not derived from test bars.  The returned tuple contains
    canonical timeframe codes.  This helper only validates authored
    resolutions; it does not infer a calendar or schedule.
    """
    source = _normalize_timeframe_code(
        source_timeframe, field_name="source_timeframe"
    )
    test = _normalize_timeframe_code(test_timeframe, field_name="test_timeframe")
    strategy = _normalize_timeframe_code(
        strategy_timeframe, field_name="strategy_timeframe"
    )
    _validate_timeframe_step(
        source,
        test,
        source_name="source_timeframe",
        target_name="test_timeframe",
    )
    _validate_timeframe_step(
        source,
        strategy,
        source_name="source_timeframe",
        target_name="strategy_timeframe",
    )
    if test in {"1w", "1mo"} and strategy != test:
        raise ValueError(
            f"strategy_timeframe {strategy!r} must match test_timeframe {test!r}"
        )
    _validate_timeframe_step(
        test,
        strategy,
        source_name="test_timeframe",
        target_name="strategy_timeframe",
    )
    return source, test, strategy


def _readonly(array: np.ndarray) -> np.ndarray:
    value = np.asarray(array)
    value.setflags(write=False)
    return value


def _period_keys(dates: pd.DatetimeIndex, bar_size: str) -> list[tuple[int, int]]:
    if bar_size == "daily":  # the input grid itself: every row decides, so every row is its own bar, also twice on one date
        return [(row, 0) for row in range(len(dates))]
    if bar_size == "weekly":
        iso = dates.isocalendar()
        return [
            (int(year), int(week))
            for year, week in zip(iso["year"].to_numpy(), iso["week"].to_numpy())
        ]
    return [(int(date.year), int(date.month)) for date in dates]


def _leading_boundary_proven(dates: pd.DatetimeIndex, bar_size: str) -> bool:
    if len(dates) == 0 or bar_size == "daily":
        return True
    first = dates[0]
    if bar_size == "weekly":
        return int(first.weekday()) == 0
    return first.normalize() == pd.offsets.BMonthBegin().rollforward(first.normalize().replace(day=1))


@dataclass(frozen=True, slots=True)
class StrategyClockPlan:
    bar_size: str
    period_identity: tuple[str, ...]
    higher_timeframe_row_index: np.ndarray
    available_period_index: np.ndarray
    period_start_base_row: np.ndarray
    period_end_base_row: np.ndarray
    decision_mask: np.ndarray
    next_execution_row: np.ndarray
    bars_per_year: float
    bars_per_quarter: float
    bars_per_month: float
    bars_per_week: float
    leading_incomplete: bool
    trailing_incomplete: bool
    diagnostics: tuple[str, ...]
    scheduled_period_starts: pd.DatetimeIndex | None = None
    scheduled_period_ends: pd.DatetimeIndex | None = None
    period_complete: np.ndarray | None = None

    @property
    def is_daily(self) -> bool:
        return self.bar_size in {"daily", "1d"}

    def metadata(self) -> dict[str, Any]:
        return {
            "bar_size": self.bar_size,
            "bars_per_year": self.bars_per_year,
            "bars_per_quarter": self.bars_per_quarter,
            "bars_per_month": self.bars_per_month,
            "bars_per_week": self.bars_per_week,
            "decision_rows": int(np.count_nonzero(self.decision_mask)),
            "leading_incomplete": self.leading_incomplete,
            "trailing_incomplete": self.trailing_incomplete,
            "diagnostics": list(self.diagnostics),
        }


def _coerce_clock_timestamps(values: Any, *, field_name: str) -> pd.DatetimeIndex:
    """Return a finite timestamp index without changing its timezone convention."""
    try:
        index = values if isinstance(values, pd.DatetimeIndex) else pd.DatetimeIndex(
            pd.to_datetime(values)
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must contain valid timestamps") from exc
    if index.hasnans:
        raise ValueError(f"{field_name} must not contain NaT timestamps")
    try:
        index = index.as_unit("ns")
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} timestamps must fit nanosecond precision") from exc
    return index


def _validate_clock_intervals(
    starts: pd.DatetimeIndex,
    ends: pd.DatetimeIndex,
    *,
    field_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate one ordered non-overlapping interval sequence."""
    if len(starts) != len(ends):
        raise ValueError(f"{field_name} starts and ends must have equal length")
    if (starts.tz is None) != (ends.tz is None):
        raise ValueError(f"{field_name} timestamp awareness must match between starts and ends")
    start_ns = np.asarray(starts.asi8, dtype=np.int64)
    end_ns = np.asarray(ends.asi8, dtype=np.int64)
    if np.any(end_ns <= start_ns):
        raise ValueError(f"{field_name} intervals must have positive length")
    if len(starts) > 1:
        if np.any(start_ns[1:] <= start_ns[:-1]):
            raise ValueError(f"{field_name} starts must be strictly increasing")
        if np.any(start_ns[1:] < end_ns[:-1]):
            raise ValueError(f"{field_name} intervals must not overlap")
    return start_ns, end_ns


def _coerce_scheduled_period_windows(
    values: Any | None,
    period_starts: pd.DatetimeIndex,
    period_ends: pd.DatetimeIndex,
    *,
    period_start_ns: np.ndarray,
    period_end_ns: np.ndarray,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize per-period tradable windows and return their ownership bounds."""
    period_count = len(period_starts)
    if values is None:
        window_starts = period_starts
        window_ends = period_ends
        window_period = np.arange(period_count, dtype=np.int32)
    else:
        try:
            per_period = list(values)
        except TypeError as exc:
            raise ValueError(
                "scheduled_period_windows must contain one window list per period"
            ) from exc
        if len(per_period) != period_count:
            raise ValueError(
                "scheduled_period_windows must contain one window list per period"
            )
        raw_starts: list[Any] = []
        raw_ends: list[Any] = []
        owners: list[int] = []
        for period, entries in enumerate(per_period):
            if entries is None:
                entries = ()
            if isinstance(entries, (str, bytes)):
                raise ValueError(
                    "each scheduled period window list must contain (start, end) pairs"
                )
            try:
                period_entries = list(entries)
            except TypeError as exc:
                raise ValueError(
                    "each scheduled period window list must contain (start, end) pairs"
                ) from exc
            for entry in period_entries:
                if isinstance(entry, (str, bytes)):
                    raise ValueError(
                        "scheduled period windows must contain (start, end) pairs"
                    )
                try:
                    start, end = entry
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "scheduled period windows must contain (start, end) pairs"
                    ) from exc
                raw_starts.append(start)
                raw_ends.append(end)
                owners.append(period)
        window_starts = _coerce_clock_timestamps(
            raw_starts, field_name="scheduled_period_windows"
        )
        window_ends = _coerce_clock_timestamps(
            raw_ends, field_name="scheduled_period_windows"
        )
        window_period = np.asarray(owners, dtype=np.int32)

    window_start_ns, window_end_ns = _validate_clock_intervals(
        window_starts, window_ends, field_name="scheduled period windows"
    )
    if len(window_starts) and len(period_starts):
        if (window_starts.tz is None) != (period_starts.tz is None):
            raise ValueError(
                "scheduled period windows and period timestamp awareness must match"
            )
        if (
            np.any(window_start_ns < period_start_ns[window_period])
            or np.any(window_end_ns > period_end_ns[window_period])
        ):
            raise ValueError(
                "scheduled period windows must be contained within their outer period"
            )

    first_window = np.full(period_count, -1, dtype=np.int32)
    last_window = np.full(period_count, -1, dtype=np.int32)
    if len(window_period):
        windows = np.arange(len(window_period))
        distinct, first = np.unique(window_period, return_index=True)
        first_window[distinct] = windows[first]
        distinct, last = np.unique(window_period[::-1], return_index=True)
        last_window[distinct] = windows[::-1][last]
    if values is not None:
        for period, (first, last) in enumerate(zip(first_window, last_window)):
            if first < 0:
                raise ValueError(
                    "each scheduled period must contain at least one window"
                )
            if (
                window_start_ns[first] != period_start_ns[period]
                or window_end_ns[last] != period_end_ns[period]
            ):
                raise ValueError(
                    "scheduled period windows must span the outer period"
                )
    return window_starts, window_ends, window_period, first_window, last_window


def build_interval_clock_plan(
    source_starts: Any,
    source_ends: Any,
    scheduled_period_starts: Any,
    scheduled_period_ends: Any,
    bar_size: Any,
    periods_per_year: float,
    *,
    scheduled_period_windows: Any | None = None,
    completion_proven: Any | None = None,
    published_next: Any | None = None,
) -> StrategyClockPlan:
    """Build a clock plan from explicit source and scheduled intervals.

    The caller supplies the source and scheduled timestamps, including any
    session/calendar decisions.  By default, each outer period is one
    continuous tradable window.  ``scheduled_period_windows`` may instead be
    a per-period list of real ``(start, end)`` windows inside those outer
    bounds; a known closure then does not invalidate a daily period.  A source
    interval is assigned only when wholly contained in one declared window.
    Intervals that cross an outer period or declared window boundary are
    rejected; intervals wholly outside a window remain unassigned.  A period
    is complete only when every declared window has exact, continuous source
    coverage. ``completion_proven`` can additionally withhold completion when
    an observed session end is not known at its last bar. ``published_next``
    marks periods whose completion becomes known only when the next period's
    first row arrives: such a period decides there (its decision row then
    belongs to the next period), and is incomplete when no later row exists.
    No rows, timestamps, or prices are synthesized.
    """
    source_start_index = _coerce_clock_timestamps(
        source_starts, field_name="source_starts"
    )
    source_end_index = _coerce_clock_timestamps(
        source_ends, field_name="source_ends"
    )
    period_start_index = _coerce_clock_timestamps(
        scheduled_period_starts, field_name="scheduled_period_starts"
    )
    period_end_index = _coerce_clock_timestamps(
        scheduled_period_ends, field_name="scheduled_period_ends"
    )
    source_start_ns, source_end_ns = _validate_clock_intervals(
        source_start_index, source_end_index, field_name="source"
    )
    period_start_ns, period_end_ns = _validate_clock_intervals(
        period_start_index, period_end_index, field_name="scheduled period"
    )
    if len(source_start_index) and len(period_start_index):
        if (source_start_index.tz is None) != (period_start_index.tz is None):
            raise ValueError("source and scheduled period timestamp awareness must match")

    (
        window_start_index,
        window_end_index,
        window_period,
        first_window,
        last_window,
    ) = _coerce_scheduled_period_windows(
        scheduled_period_windows,
        period_start_index,
        period_end_index,
        period_start_ns=period_start_ns,
        period_end_ns=period_end_ns,
    )
    window_start_ns = np.asarray(window_start_index.asi8, dtype=np.int64)
    window_end_ns = np.asarray(window_end_index.asi8, dtype=np.int64)

    normalized_bar_size = _normalize_timeframe_code(
        bar_size, field_name="bar_size"
    )
    if isinstance(periods_per_year, bool):
        raise ValueError("periods_per_year must be a positive finite number")
    try:
        periods_per_year_value = float(periods_per_year)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("periods_per_year must be a positive finite number") from exc
    if not np.isfinite(periods_per_year_value) or periods_per_year_value <= 0:
        raise ValueError("periods_per_year must be a positive finite number")

    source_count = len(source_start_ns)
    period_count = len(period_start_ns)
    proven = np.ones(period_count, dtype=np.bool_) if completion_proven is None else np.asarray(
        completion_proven, dtype=np.bool_
    )
    if proven.shape != (period_count,):
        raise ValueError("completion_proven must have one value per period")
    late = np.zeros(period_count, dtype=np.bool_) if published_next is None else np.asarray(
        published_next, dtype=np.bool_
    )
    if late.shape != (period_count,):
        raise ValueError("published_next must have one value per period")
    period_index = np.full(source_count, -1, dtype=np.int32)
    window_index = np.full(source_count, -1, dtype=np.int32)
    window_count = len(window_start_ns)
    if period_count:
        # Every source row at once; the first offending row names the boundary it straddles.
        candidates = np.searchsorted(period_start_ns, source_start_ns, side="right") - 1
        owner = np.maximum(candidates, 0)
        before = candidates < 0
        inside = ~before & (source_start_ns < period_end_ns[owner])
        following = np.minimum(owner + 1, period_count - 1)
        period_error = np.where(
            before, source_end_ns > period_start_ns[0],
            np.where(inside, source_end_ns > period_end_ns[owner],
                     (owner + 1 < period_count) & (source_end_ns > period_start_ns[following])))
        window_error = np.zeros(source_count, dtype=np.bool_)
        in_window = np.zeros(source_count, dtype=np.bool_)
        if window_count:
            window = np.searchsorted(window_start_ns, source_start_ns, side="right") - 1
            held = np.maximum(window, 0)
            in_window = (inside & (window >= 0) & (window_period[held] == candidates)
                         & (source_start_ns < window_end_ns[held]))
            next_window = np.searchsorted(window_start_ns, source_start_ns, side="left")
            upcoming = np.minimum(next_window, window_count - 1)
            window_error = (in_window & (source_end_ns > window_end_ns[held])) | (
                inside & ~in_window & (next_window < window_count)
                & (window_period[upcoming] == candidates) & (source_end_ns > window_start_ns[upcoming]))
        offending = np.flatnonzero(period_error | window_error)
        if len(offending):
            kind = "period" if period_error[offending[0]] else "window"
            raise ValueError(f"source interval straddles a scheduled {kind} boundary")
        if window_count:
            window_index[in_window] = window[in_window]
            period_index[in_window] = candidates[in_window]

    period_first_row = np.full(period_count, -1, dtype=np.int32)
    period_last_row = np.full(period_count, -1, dtype=np.int32)
    window_first_row = np.full(window_count, -1, dtype=np.int32)
    window_last_row = np.full(window_count, -1, dtype=np.int32)
    rows = np.flatnonzero(window_index >= 0)
    if len(rows):
        # rows ascend: a window's (period's) first row is its first occurrence, its last row its last
        for owners, first_rows, last_rows in (
            (window_index[rows], window_first_row, window_last_row),
            (window_period[window_index[rows]], period_first_row, period_last_row),
        ):
            distinct, first = np.unique(owners, return_index=True)
            first_rows[distinct] = rows[first]
            distinct, last = np.unique(owners[::-1], return_index=True)
            last_rows[distinct] = rows[::-1][last]

    period_start_rows = np.full(source_count, -1, dtype=np.int32)
    period_end_rows = np.full(source_count, -1, dtype=np.int32)
    assigned_rows = np.flatnonzero(period_index >= 0)
    if len(assigned_rows):
        assigned_periods = period_index[assigned_rows]
        period_start_rows[assigned_rows] = period_first_row[assigned_periods]
        period_end_rows[assigned_rows] = period_last_row[assigned_periods]
    # A window is complete with exact, continuous coverage: its first row starts it, its last row ends it, and no
    # row between them leaves a gap to the next.
    gaps = np.concatenate(([0], np.cumsum(source_start_ns[1:] != source_end_ns[:-1])))
    covered = window_first_row >= 0
    first_rows = np.maximum(window_first_row, 0)
    last_rows = np.maximum(window_last_row, 0)
    window_complete = covered & (
        (source_start_ns[first_rows] == window_start_ns) & (source_end_ns[last_rows] == window_end_ns)
        & (gaps[last_rows] == gaps[first_rows])) if source_count else np.zeros(window_count, dtype=np.bool_)

    period_complete = np.zeros(period_count, dtype=np.bool_)
    decision = np.zeros(source_count, dtype=np.bool_)
    next_execution = np.full(source_count, -1, dtype=np.int32)
    decision_rows = np.full(period_count, -1, dtype=np.int32)
    if period_count:
        incomplete = np.concatenate(([0], np.cumsum(~window_complete)))
        first = first_window.astype(np.int64)
        last = last_window.astype(np.int64)
        complete = ((first >= 0) & (period_first_row >= 0) & proven & (last >= first)
                    & (incomplete[np.maximum(last + 1, 0)] == incomplete[np.maximum(first, 0)]))
        # Periods deciding at their own last row first; a late period then takes the next period's first row
        # unless that one-row period already decides there (it supersedes). Late periods never share that row.
        own = complete & ~late
        decision[period_last_row[own]] = True
        decision_rows[own] = period_last_row[own]
        late_rows = np.append(period_first_row[1:], -1)
        late_complete = complete & late & (late_rows >= 0)
        late_complete[late_complete] = ~decision[late_rows[late_complete]]
        decision[late_rows[late_complete]] = True
        decision_rows[late_complete] = late_rows[late_complete]
        period_complete = own | late_complete

        deciding = period_complete[:-1]
        rows_decided = decision_rows[:-1]
        # The next bar after a decision taken inside the following period.
        late_next = deciding & late[:-1] & (rows_decided + 1 < source_count)
        late_next[late_next] = period_index[rows_decided[late_next] + 1] >= 0
        next_execution[rows_decided[late_next]] = rows_decided[late_next] + 1
        following_rows = period_first_row[1:]
        following_windows = first_window[1:]
        own_next = deciding & ~late[:-1] & (following_rows >= 0) & (following_windows >= 0)
        own_next[own_next] = (source_start_ns[following_rows[own_next]]
                              == window_start_ns[following_windows[own_next]])
        next_execution[rows_decided[own_next]] = following_rows[own_next]

    published = np.full(source_count, -1, dtype=np.int32)
    complete_periods = np.flatnonzero(period_complete)
    published[decision_rows[complete_periods]] = complete_periods
    latest = np.maximum.accumulate(np.where(published >= 0, np.arange(source_count), -1)) if source_count else \
        np.zeros(0, dtype=np.int64)
    available = np.where(latest >= 0, published[np.maximum(latest, 0)], -1).astype(np.int32)

    diagnostics = ("scheduled_period_incomplete",) if not np.all(period_complete) else ()
    if bool(np.any(late & period_complete)):
        diagnostics = (*diagnostics, "completion_published_next_period")
    identities = tuple(
        f"{start.isoformat()}..{end.isoformat()}"
        for start, end in zip(period_start_index, period_end_index)
    )
    return StrategyClockPlan(
        bar_size=normalized_bar_size,
        period_identity=identities,
        higher_timeframe_row_index=_readonly(period_index),
        available_period_index=_readonly(available),
        period_start_base_row=_readonly(period_start_rows),
        period_end_base_row=_readonly(period_end_rows),
        decision_mask=_readonly(decision),
        next_execution_row=_readonly(next_execution),
        bars_per_year=periods_per_year_value,
        bars_per_quarter=periods_per_year_value / 4.0,
        bars_per_month=periods_per_year_value / 12.0,
        bars_per_week=periods_per_year_value / 52.0,
        leading_incomplete=bool(period_count and not period_complete[0]),
        trailing_incomplete=bool(period_count and not period_complete[-1]),
        diagnostics=diagnostics,
        scheduled_period_starts=period_start_index,
        scheduled_period_ends=period_end_index,
        period_complete=_readonly(period_complete),
    )


def daily_grid_plan(plan: Any) -> bool:
    """Whether a strategy's plan is the daily input grid's own (unscheduled ``daily``) plan, no clock of its own.

    Every daily strategy of a daily run gets one beside a clock binding (a Data item with its own bar size, an
    Extern(~...) Library item) or a Weekly or Monthly strategy. Such a strategy decides on the grid, as without a
    plan: its NextOpen exit rule needs a bar on its formula row (P7-L M2), and its entry budgets (max_new_entries,
    StatsGroup MaxEntries) reset on each row, not per date (a date can hold two rows).
    """
    return plan is not None and plan.scheduled_period_ends is None and plan.bar_size == "daily"


def daily_grid_plans(plans: Any) -> bool:
    """Whether every strategy's plan is the daily grid's own: a clock binding alone, no Weekly or Monthly strategy.

    Such a run is the grid itself, so "no bar on a row means no setup there" (P7-L M2) holds as without plans. Beside
    a Weekly or Monthly strategy setups keep the old path (the Rust core refuses that case).
    """
    return plans is not None and all(daily_grid_plan(plan) for plan in plans)


def strategy_bar_numbers(owner: Any, completed: np.ndarray) -> np.ndarray:
    """(rows, symbols): twice the number of the strategy's own bars a symbol has begun by a row, plus one on a row of a period without
    a bar of it (or outside every period).

    ``owner`` is the period of each row (-1: outside every period), one column or one per symbol; ``completed`` the rows on
    which a symbol has a bar. A period begins at its first row. BarsHeld of a position is the bar its exit fills in less the bar its
    entry filled in: ``numbers[exit] // 2 - numbers[entry] // 2``. For an order that fills later the first is
    ``(numbers[row] + 1) // 2``: on a day without a bar of the symbol, its next one.
    """
    owner = np.asarray(owner, dtype=np.int64)
    if owner.ndim == 2:
        numbers = np.empty(completed.shape, dtype=np.int32)
        columns, which = np.unique(owner, axis=1, return_inverse=True)
        for k in range(columns.shape[1]):
            numbers[:, which == k] = strategy_bar_numbers(columns[:, k], completed[:, which == k])
        return numbers
    begun, empty = np.zeros(completed.shape, dtype=np.int32), np.ones(completed.shape, dtype=np.bool_)
    rows = np.flatnonzero(owner >= 0)
    if len(rows):
        first = np.flatnonzero(np.r_[True, owner[rows[1:]] != owner[rows[:-1]]])
        has = np.logical_or.reduceat(completed[rows], first, axis=0)
        begun[rows[first]] = has
        empty[rows] = ~np.repeat(has, np.diff(np.r_[first, len(rows)]), axis=0)
    np.cumsum(begun, axis=0, out=begun)
    begun *= 2
    begun += empty
    return begun


def entry_budget_owner_rows(plan: StrategyClockPlan) -> np.ndarray:
    """Owner period of each row for the entry budgets (max_new_entries, StatsGroup MaxEntries).

    The row's own period, except the decision row of a period published on the
    next period's first row (D17/Q6): that row belongs to the period it decides,
    so the decision's fills there do not share the next period's budget.
    """
    owner = np.asarray(plan.higher_timeframe_row_index, dtype=np.int64)
    published = np.asarray(plan.available_period_index, dtype=np.int64)
    late = np.asarray(plan.decision_mask, dtype=np.bool_) & (published >= 0) & (published != owner)
    if not late.any():
        return owner
    owner = owner.copy()
    owner[late] = published[late]
    return owner


def completed_periods_asof(
    plan: StrategyClockPlan,
    timestamp: Any,
) -> int | np.ndarray:
    """Return the latest complete scheduled period visible at a timestamp.

    Period ends at the timestamp are included.  Callers pass a source interval
    start for an open read or its end for a close read; at a shared timestamp,
    the preceding close is already published before the following open.  This
    is a timestamp-only lookup over scheduled ends and completeness flags, with
    no duplicate source-row map.  Legacy daily/weekly/monthly plans do not
    carry scheduled interval metadata and therefore cannot use this helper.
    """
    if plan.scheduled_period_ends is None or plan.period_complete is None:
        raise ValueError("completed_periods_asof requires an interval clock plan")
    period_ends = plan.scheduled_period_ends
    scalar = isinstance(timestamp, (str, bytes, pd.Timestamp, np.datetime64))
    if not scalar:
        try:
            scalar = np.ndim(timestamp) == 0
        except TypeError:
            scalar = False
    timestamp_index = _coerce_clock_timestamps(
        [timestamp] if scalar else timestamp,
        field_name="timestamp",
    )
    if (timestamp_index.tz is None) != (period_ends.tz is None):
        raise ValueError("timestamp awareness must match scheduled period timestamps")
    timestamp_ns = np.asarray(timestamp_index.asi8, dtype=np.int64)
    end_ns = np.asarray(period_ends.asi8, dtype=np.int64)
    complete = np.asarray(plan.period_complete, dtype=np.bool_)
    completed_indices = np.flatnonzero(complete).astype(np.int32, copy=False)
    completed_ends = end_ns[completed_indices]
    positions = np.searchsorted(completed_ends, timestamp_ns, side="right") - 1
    result = np.full(len(timestamp_ns), -1, dtype=np.int32)
    visible = positions >= 0
    result[visible] = completed_indices[positions[visible]]
    return int(result[0]) if scalar else _readonly(result)


def build_strategy_clock_plan(
    dates: Any,
    bar_size: Any | None,
    *,
    trading_days_per_year: int = 252,
) -> StrategyClockPlan:
    normalized = normalize_strategy_bar_size(bar_size) or "daily"  # an unset clock is the daily input grid
    index = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("strategy clock requires unique monotonically increasing daily dates")
    count = len(index)
    keys = _period_keys(index, normalized)
    period_ids: list[tuple[int, int]] = []
    period_index = np.zeros(count, dtype=np.int32)
    starts: list[int] = []
    ends: list[int] = []
    for row, key in enumerate(keys):
        if not period_ids or key != period_ids[-1]:
            if period_ids:
                ends.append(row - 1)
            period_ids.append(key)
            starts.append(row)
        period_index[row] = len(period_ids) - 1
    if period_ids:
        ends.append(count - 1)

    start_rows = np.zeros(count, dtype=np.int32)
    end_rows = np.zeros(count, dtype=np.int32)
    for period, (start, end) in enumerate(zip(starts, ends)):
        mask = period_index == period
        start_rows[mask] = int(start)
        end_rows[mask] = int(end)

    decision = np.zeros(count, dtype=np.bool_)
    next_execution = np.full(count, -1, dtype=np.int32)
    leading_proven = _leading_boundary_proven(index, normalized)
    if normalized == "daily":
        decision[:] = True
        if count > 1:
            next_execution[:-1] = np.arange(1, count, dtype=np.int32)
    else:
        for period, end in enumerate(ends[:-1]):
            if period == 0 and not leading_proven:
                continue
            decision[end] = True
            next_execution[end] = int(end + 1)

    available = np.full(count, -1, dtype=np.int32)
    current = -1
    for row in range(count):
        if decision[row]:
            current = int(period_index[row])
        available[row] = current

    if normalized == "daily":
        bpy = float(trading_days_per_year)
    elif normalized == "weekly":
        bpy = 52.0
    else:
        bpy = 12.0
    diagnostics: list[str] = []
    leading_incomplete = normalized != "daily" and not leading_proven
    trailing_incomplete = normalized != "daily" and bool(period_ids)
    if leading_incomplete:
        diagnostics.append("leading_period_not_proven_complete")
    if trailing_incomplete:
        diagnostics.append("trailing_period_not_proven_complete")

    return StrategyClockPlan(
        bar_size=normalized,
        period_identity=tuple(f"{year:04d}-{part:02d}" for year, part in period_ids),
        higher_timeframe_row_index=_readonly(period_index),
        available_period_index=_readonly(available),
        period_start_base_row=_readonly(start_rows),
        period_end_base_row=_readonly(end_rows),
        decision_mask=_readonly(decision),
        next_execution_row=_readonly(next_execution),
        bars_per_year=bpy,
        bars_per_quarter=bpy / 4.0,
        bars_per_month=bpy / 12.0,
        bars_per_week=bpy / 52.0,
        leading_incomplete=leading_incomplete,
        trailing_incomplete=trailing_incomplete,
        diagnostics=tuple(diagnostics),
    )


def aggregate_daily_cache(
    cache: Any,
    plan: StrategyClockPlan,
    symbols: list[str],
) -> pd.DataFrame:
    """Aggregate daily cache OHLCV into strategy periods without calendar inference."""
    if plan.scheduled_period_ends is not None:
        aggregates, _valid = _scheduled_period_aggregates(cache, plan)
        period_ends = plan.scheduled_period_ends
        index = pd.MultiIndex.from_product(
            [period_ends, symbols], names=["date", "symbol"]
        )
        return pd.DataFrame(
            {
                name: aggregates[name].reshape(-1)
                for name in "OHLCV"
            },
            index=index,
        )

    period_count = len(plan.period_identity)
    records: list[tuple[Any, ...]] = []
    dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(getattr(cache, "all_dates"))))
    matrices = {name: np.asarray(getattr(cache, name), dtype=np.float64) for name in "OHLCV"}
    for period in range(period_count):
        rows = np.flatnonzero(plan.higher_timeframe_row_index == period)
        if len(rows) == 0:
            continue
        start = int(rows[0])
        for symbol_index, symbol in enumerate(symbols):
            # A symbol that lists or misses days inside the period aggregates over the rows
            # it actually has (RealTest, job 2ca04cb7: a week without its
            # Friday closes at the symbol's last day); without any row it has no bar.
            observed = rows[np.all(
                [np.isfinite(matrices[name][rows, symbol_index]) for name in "OHLCV"], axis=0,
            )]
            if not len(observed):
                # a live feed miss stays a real bar with an unknown value on this clock too
                close = STALE_CLOSE if stale_closes(matrices["C"][rows, symbol_index]).any() else np.nan
                records.append((dates[start], symbol, np.nan, np.nan, np.nan, close, np.nan))
                continue
            o = matrices["O"][observed[0], symbol_index]
            h_values = matrices["H"][observed, symbol_index]
            l_values = matrices["L"][observed, symbol_index]
            c = matrices["C"][observed[-1], symbol_index]
            v_values = matrices["V"][observed, symbol_index]
            records.append(
                (
                    dates[start], symbol, o,
                    np.nanmax(h_values),
                    np.nanmin(l_values),
                    c,
                    np.nansum(v_values) if np.isfinite(v_values).any() else np.nan,
                )
            )
    panel = pd.DataFrame(
        records, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])
    # Extras and validity matrices use the caller's symbol axis, including
    # later listings whose first-seen order differs from alphabetical order.
    return panel.reindex(pd.MultiIndex.from_product(
        [panel.index.get_level_values("date").unique(), symbols],
        names=["date", "symbol"],
    ))


def _scheduled_period_aggregates(
    cache: Any,
    plan: StrategyClockPlan,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Aggregate scheduled periods while retaining empty periods and symbol gaps."""
    if plan.scheduled_period_ends is None or plan.period_complete is None:
        raise ValueError("scheduled aggregation requires interval clock metadata")
    period_count = len(plan.scheduled_period_ends)
    period_index = np.asarray(plan.higher_timeframe_row_index, dtype=np.int32)
    matrices = {
        name: np.asarray(getattr(cache, name), dtype=np.float64)
        for name in "OHLCV"
    }
    symbols = matrices["C"].shape[1]
    aggregates = {
        name: np.full((period_count, symbols), np.nan, dtype=np.float64)
        for name in "OHLCV"
    }
    valid = np.zeros((period_count, symbols), dtype=np.bool_)
    assigned_rows = np.flatnonzero(period_index >= 0)
    assigned_periods = period_index[assigned_rows]
    period_numbers = np.arange(period_count, dtype=np.int32)
    group_starts = np.searchsorted(assigned_periods, period_numbers, side="left")
    group_ends = np.searchsorted(assigned_periods, period_numbers, side="right")
    complete = np.asarray(plan.period_complete, dtype=np.bool_)
    calendar = plan.bar_size in CALENDAR_BAR_SIZES
    # A complete period of one base bar is that bar where all of OHLCV are finite, as in
    # the loop below: max and min of one value are the value, and its sum is 0.0 + value.
    single = complete & (group_ends - group_starts == 1)
    if single.any():
        from photontest.engine.setup_scheduler import take_rows

        periods = np.flatnonzero(single)
        bars = {name: take_rows(matrices[name], assigned_rows[group_starts[periods]]) for name in "OHLCV"}
        present = np.ones((len(periods), symbols), dtype=np.bool_)
        for name in "OHLCV":
            present &= np.isfinite(bars[name])
        valid[periods] = present
        for name in "OHLC":
            aggregates[name][periods] = np.where(present, bars.pop(name), np.nan)
        aggregates["V"][periods] = np.where(present, 0.0 + bars.pop("V"), np.nan)
    for period, (start, end) in enumerate(zip(group_starts, group_ends)):
        if start == end or not complete[period] or single[period]:
            continue
        rows = assigned_rows[start:end]
        # RealTest (job 4d94b0d5) builds a symbol's Daily (Weekly, Monthly) bar
        # from the base bars it has in the period: the first open, the highest high, the lowest
        # low, the last close and the summed volume; a symbol without any bar there has no
        # period bar. An intraday clock (no RealTest counterpart) needs every base bar.
        present = np.ones((len(rows), symbols), dtype=np.bool_)
        for name in "OHLCV":
            present &= np.isfinite(matrices[name][rows])
        has_bar = present.any(axis=0) if calendar else present.all(axis=0)
        if not has_bar.any():
            continue
        valid[period] = has_bar
        if present[:, has_bar].all():
            aggregates["O"][period, has_bar] = matrices["O"][rows[0], has_bar]
            aggregates["H"][period, has_bar] = np.max(matrices["H"][rows][:, has_bar], axis=0)
            aggregates["L"][period, has_bar] = np.min(matrices["L"][rows][:, has_bar], axis=0)
            aggregates["C"][period, has_bar] = matrices["C"][rows[-1], has_bar]
            aggregates["V"][period, has_bar] = np.sum(matrices["V"][rows][:, has_bar], axis=0)
            continue
        columns = np.flatnonzero(has_bar)
        block = present[:, columns]
        first = np.argmax(block, axis=0)
        last = len(rows) - 1 - np.argmax(block[::-1], axis=0)
        aggregates["O"][period, columns] = matrices["O"][rows[first], columns]
        aggregates["H"][period, columns] = np.max(
            np.where(block, matrices["H"][rows][:, columns], -np.inf), axis=0
        )
        aggregates["L"][period, columns] = np.min(
            np.where(block, matrices["L"][rows][:, columns], np.inf), axis=0
        )
        aggregates["C"][period, columns] = matrices["C"][rows[last], columns]
        aggregates["V"][period, columns] = np.sum(
            np.where(block, matrices["V"][rows][:, columns], 0.0), axis=0
        )
    stale_rows, stale_columns = np.nonzero(stale_closes(matrices["C"]))
    for row, column in zip(stale_rows, stale_columns):
        period = period_index[row]
        if period >= 0 and not valid[period, column]:  # a feed miss stays a real bar with an unknown value
            aggregates["C"][period, column] = STALE_CLOSE
    return aggregates, valid


@njit(cache=True, nogil=True)
def _broadcast_period_rows(values, valid, periods, source_periods, scheduled, columns, source_bars, out):
    """out[r, j] = values[p, j] where period p = periods[r] is usable and valid, else NaN, in one pass."""
    for r in range(out.shape[0]):
        period = periods[r]
        usable = period >= 0 and (not scheduled or source_periods[r] >= 0)
        for k in range(columns.shape[0]):
            j = columns[k]
            if usable and valid[period, j] and (source_bars is None or source_bars[r, j]):
                out[r, j] = values[period, j]
            else:
                out[r, j] = np.nan


def own_period_values(values: np.ndarray, valid: np.ndarray, plan: StrategyClockPlan,
                      columns: Any = None, source_close: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Resolve each visible period to its last own completed period before masking source rows.

    A clock with one source row per period uses its own row. A live feed miss counts as an
    own period with an unknown value. Decision gates continue to use ``period_end_validity``.
    Carry the last own completed period until another completes. The caller masks
    cross-clock reads to source bars and keeps strategy decision gates separate.
    """
    published_rows = np.asarray(plan.available_period_index)
    if not np.any((published_rows[1:] == published_rows[:-1]) & (published_rows[1:] >= 0)):
        return values, valid
    selected = np.arange(valid.shape[1]) if columns is None else np.asarray(columns, dtype=np.intp)
    visible_count = int(published_rows.max()) + 1
    present = valid[:visible_count, selected]
    if present.all():
        return values, valid
    unknown = _stale_periods(source_close, plan, valid)
    own = present if unknown is None else present | unknown[:visible_count, selected]
    last = np.maximum.accumulate(np.where(own, np.arange(visible_count)[:, None], -1), axis=0)
    rows, slots = np.nonzero(~own & (last >= 0))
    previous, cols = last[rows, slots], selected[slots]
    fill = valid[previous, cols]
    if not fill.any():
        return values, valid
    read, published = np.array(values), np.array(valid)
    read[rows[fill], cols[fill]] = values[previous[fill], cols[fill]]
    published[rows[fill], cols[fill]] = True
    return read, published


def _stale_periods(source_close: Any, plan: StrategyClockPlan, valid: np.ndarray) -> np.ndarray | None:
    """The (period, symbol) cells with a live feed miss and no real bar, or None."""
    if source_close is None:
        return None
    rows, columns = np.nonzero(stale_closes(source_close))
    if not rows.size:
        return None
    periods = np.asarray(plan.higher_timeframe_row_index)[rows]
    unknown = np.zeros(valid.shape, dtype=bool)
    unknown[periods[periods >= 0], columns[periods >= 0]] = True
    return unknown & ~valid


def broadcast_completed_period_values(
    period_values: np.ndarray,
    plan: StrategyClockPlan,
    period_end_valid: np.ndarray,
    *,
    output: np.ndarray | None = None,
    columns: np.ndarray | None = None,
    source_bars: np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(period_values, dtype=np.float64)
    valid = np.asarray(period_end_valid, dtype=np.bool_)
    rows = len(plan.available_period_index)
    symbols = values.shape[1]
    out = np.full((rows, symbols), np.nan, dtype=np.float64) if output is None else output
    selected = (
        slice(None)
        if columns is None or (
            len(columns) == symbols and np.array_equal(columns, np.arange(symbols))
        ) else columns
    )
    if out.shape != (rows, symbols) or out.dtype not in (np.float32, np.float64):
        raise ValueError("clock broadcast output must be a float32/float64 source-grid matrix")
    scheduled = plan.scheduled_period_ends is not None
    source_periods = np.asarray(plan.higher_timeframe_row_index, dtype=np.int32)
    periods = np.asarray(plan.available_period_index, dtype=np.int64)
    if values.shape[0] == 0:
        out[:, selected] = np.nan
    elif rows:
        # The kernel does not bounds-check: keep NumPy's IndexError for out-of-range reads.
        usable = periods >= 0
        if scheduled:
            usable &= source_periods[:rows] >= 0
        top = int(periods[usable].max()) if usable.any() else -1
        if valid.ndim != 2 or valid.shape[1] < symbols or top >= min(values.shape[0], valid.shape[0]):
            raise IndexError("clock broadcast period index is out of range")
        _broadcast_period_rows(
            values, valid, periods, source_periods if scheduled else periods, scheduled,
            np.arange(symbols, dtype=np.int64)[selected], source_bars, out.view(np.ndarray),
        )
    if output is None:
        out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True)
class ClockRows:
    """Completed producer values at changes on the shared source clock.

    The first event exists whenever source bars exist; missing periods occupy
    an all-NaN event row, so ``bar_to_row`` never uses a negative sentinel.
    """

    values: np.ndarray
    bar_to_row: np.ndarray

    ndim = 2

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.bar_to_row), self.values.shape[1]

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float64)

    @property
    def nbytes(self) -> int:
        return self.values.nbytes + self.bar_to_row.nbytes

    def scalar(self, bar: int, column: int) -> float:
        return float(self.values[self.bar_to_row[bar], column])

    def row(self, bar: int) -> np.ndarray:
        return _readonly(self.values[self.bar_to_row[bar]].astype(np.float64, copy=False))

    def column(self, column: int) -> ClockColumn:
        return ClockColumn(self.values[:, column], self.bar_to_row)

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, tuple):
            if len(index) != 2:
                raise IndexError("ClockRows expects source-row and symbol indexes")
            bars, columns = index
            if isinstance(bars, slice) and not isinstance(columns, (slice, int, np.integer)):
                return self.values[:, columns][self.bar_to_row[bars]].astype(np.float64, copy=False)
            return self.values[self.bar_to_row[bars], columns].astype(np.float64, copy=False)
        if isinstance(index, np.ndarray) and index.ndim == 1 and index.dtype.kind in "iu":
            from photontest.engine.setup_scheduler import take_rows

            return take_rows(self.values, self.bar_to_row[index]).astype(np.float64, copy=False)
        return self.values[self.bar_to_row[index]].astype(np.float64, copy=False)

    def dense(self) -> np.ndarray:
        from photontest.engine.setup_scheduler import take_rows

        return _readonly(take_rows(self.values, self.bar_to_row).astype(np.float64, copy=False))

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        dense = self.dense()
        return np.asarray(dense, dtype=dtype) if copy is None else np.array(
            dense, dtype=dtype, copy=copy
        )

    def iter_dense_chunks(self, chunk_rows: int = 1024):
        """Yield logical source rows in contiguous bounded arrays."""
        if chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive")
        for start in range(0, self.shape[0], chunk_rows):
            yield np.ascontiguousarray(
                self.values[self.bar_to_row[start : start + chunk_rows]], dtype=np.float64,
            )

    @classmethod
    def from_groups(
        cls,
        groups: tuple[tuple[StrategyClockPlan, np.ndarray, np.ndarray, np.ndarray], ...],
        source_shape: tuple[int, int],
        *,
        dtype: Any = np.float64,
        source_bars: np.ndarray | None = None,
    ) -> ClockRows:
        """Combine disjoint symbol groups without retaining source-grid matrices."""
        bars, symbols = source_shape
        events = np.zeros(bars, dtype=np.bool_)
        if bars:
            events[0] = True
        if source_bars is not None:
            # A bar can disappear or return while the published period stays the same.
            events[1:] |= np.any(source_bars[1:] != source_bars[:-1], axis=1)
        effective_groups = []
        occupied = np.zeros(symbols, dtype=np.bool_)
        for plan, columns, period_values, period_end_valid in groups:
            cols = np.asarray(columns, dtype=np.intp)
            values = np.asarray(period_values, dtype=np.float64)
            valid = np.asarray(period_end_valid, dtype=np.bool_)
            if (
                cols.ndim != 1 or np.any((cols < 0) | (cols >= symbols))
                or len(np.unique(cols)) != len(cols)
                or np.any(occupied[cols])
                or values.shape != (len(plan.period_identity), symbols)
                or valid.shape != values.shape
                or len(plan.available_period_index) != bars
            ):
                raise ValueError("clock groups must have disjoint columns and matching shapes")
            occupied[cols] = True
            periods = np.asarray(plan.available_period_index, dtype=np.int32).copy()
            if plan.scheduled_period_ends is not None:
                periods[np.asarray(plan.higher_timeframe_row_index) < 0] = -1
            if bars > 1:
                events[1:] |= periods[1:] != periods[:-1]
            effective_groups.append((cols, values, valid, periods))

        event_bars = np.flatnonzero(events)
        event_values = np.full((len(event_bars), symbols), np.nan, dtype=dtype)
        for cols, values, valid, periods in effective_groups:
            visible = periods[event_bars]
            present = visible >= 0
            if not np.any(present):
                continue
            chosen = visible[present]
            usable = valid[np.ix_(chosen, cols)]
            if source_bars is not None:
                usable &= source_bars[np.ix_(event_bars[present], cols)]
            event_values[np.ix_(present, cols)] = np.where(
                usable,
                values[np.ix_(chosen, cols)],
                np.nan,
            )
        bar_to_row = np.cumsum(events, dtype=np.int32) - 1
        return cls(_readonly(event_values), _readonly(bar_to_row))


@dataclass(frozen=True, slots=True)
class ClockColumn:
    """One symbol's source-bar view of compact completed-clock values."""

    values: np.ndarray
    bar_to_row: np.ndarray

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float64)

    @property
    def ndim(self) -> int:
        return 1

    @property
    def shape(self) -> tuple[int]:
        return (len(self),)

    def __len__(self) -> int:
        return len(self.bar_to_row)

    def __getitem__(self, index: Any) -> Any:
        return self.values[self.bar_to_row[index]].astype(np.float64, copy=False)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        dense = self[:]
        return np.asarray(dense, dtype=dtype) if copy is None else np.array(
            dense, dtype=dtype, copy=copy
        )


def period_end_validity(cache: Any, plan: StrategyClockPlan) -> np.ndarray:
    if plan.scheduled_period_ends is not None:
        _aggregates, valid = _scheduled_period_aggregates(cache, plan)
        valid.setflags(write=False)
        return valid

    period_count = len(plan.period_identity)
    close = np.asarray(cache.C, dtype=np.float64)
    valid = np.zeros((period_count, close.shape[1]), dtype=np.bool_)
    for period in range(period_count):
        rows = np.flatnonzero(plan.higher_timeframe_row_index == period)
        if len(rows):
            # the symbol has a period bar when it has any row there (aggregate_daily_cache)
            valid[period] = np.logical_and.reduce([
                np.isfinite(np.asarray(getattr(cache, name))[rows]) for name in "OHLCV"
            ]).any(axis=0)
    valid.setflags(write=False)
    return valid


__all__ = [
    "StrategyClockPlan",
    "aggregate_daily_cache",
    "broadcast_completed_period_values",
    "build_strategy_clock_plan",
    "build_interval_clock_plan",
    "completed_periods_asof",
    "normalize_decision_timeframe",
    "own_period_values",
    "normalize_strategy_bar_size",
    "normalize_strategy_clock",
    "period_end_validity",
    "resolve_strategy_timeframe",
    "validate_timeframe_hierarchy",
]
