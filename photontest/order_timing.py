"""Shared normalization helpers for order timing keywords.

Invariants:
- `entry_time` accepts all documented entry timings.
- Timing keywords are normalized once to snake_case strings so parser/import,
  strategy models, compiler outputs, and runtime logic all speak the same
  contract.
- `exit_time` only accepts market-exit timings.
- `exit_limit_time` / `exit_stop_time` also accept `intraday`.

Gotchas:
- RealTest/PTS inputs often use `ThisClose` / `NextOpen` / `NextClose` casing;
  those are normalized here, not preserved verbatim.
- `None` and blank strings stay unset so the driver can still apply family
  defaults (`next_open` for ExitRule, `intraday` for ExitLimit/ExitStop).
"""

from __future__ import annotations

import warnings

from typing import Iterable

import numpy as np
import pandas as pd
from numba import njit


RTS_EXIT_RULE_TIME_VALUES = ("this_close", "next_open", "next_close")
EXIT_RULE_TIME_VALUES = (*RTS_EXIT_RULE_TIME_VALUES, "session_close")
EXIT_ORDER_TIME_VALUES = ("this_close", "intraday", "next_open", "next_close")
ENTRY_TIME_VALUES = ("this_close", "intraday", "next_open", "next_close")
ORDER_TIF_VALUES = ("bar", "day")
REALTEST_DEFAULT_MARKET_ENTRY_TIME = "next_open"
REALTEST_DEFAULT_PRICE_ORDER_ENTRY_TIME = "intraday"

_TIMING_ALIASES = {
    "thisclose": "this_close",
    "this_close": "this_close",
    "this-close": "this_close",
    "sessionclose": "session_close",
    "session-close": "session_close",
    "nextopen": "next_open",
    "next_open": "next_open",
    "next-open": "next_open",
    "nextclose": "next_close",
    "next_close": "next_close",
    "next-close": "next_close",
    "intraday": "intraday",
    "intra_day": "intraday",
    "intra-day": "intraday",
}

_TIMING_RENDER = {
    "this_close": "ThisClose",
    "session_close": "SessionClose",
    "intraday": "Intraday",
    "next_open": "NextOpen",
    "next_close": "NextClose",
}


def _normalize_keyword(raw: object | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    key = text.lower().replace(" ", "_")
    return _TIMING_ALIASES.get(key, key)


def normalize_timing_value(
    raw: object | None,
    *,
    allowed: Iterable[str],
    default: str | None = None,
    field_name: str = "timing",
) -> str | None:
    normalized = _normalize_keyword(raw)
    if normalized is None:
        return default
    allowed_set = {str(v) for v in allowed}
    if normalized not in allowed_set:
        raise ValueError(f"{field_name} must be one of {sorted(allowed_set)}, got {raw!r}")
    return normalized


def normalize_entry_time(raw: object | None, *, default: str | None = None) -> str | None:
    return normalize_timing_value(
        raw,
        allowed=ENTRY_TIME_VALUES,
        default=default,
        field_name="entry_time",
    )


def resolve_entry_time(
    raw: object | None,
    *,
    has_price_order: bool = False,
    apply_realtest_defaults: bool = False,
    default: str | None = None,
) -> str | None:
    normalized = normalize_entry_time(raw, default=None)
    if normalized is not None:
        return normalized
    if apply_realtest_defaults:
        if has_price_order:
            return REALTEST_DEFAULT_PRICE_ORDER_ENTRY_TIME
        return REALTEST_DEFAULT_MARKET_ENTRY_TIME
    return default


def normalize_exit_rule_time(
    raw: object | None, *, default: str | None = None, rts: bool = False,
) -> str | None:
    return normalize_timing_value(
        raw,
        allowed=RTS_EXIT_RULE_TIME_VALUES if rts else EXIT_RULE_TIME_VALUES,
        default=default,
        field_name="exit_time",
    )


def normalize_exit_order_time(
    raw: object | None,
    *,
    default: str | None = None,
    field_name: str = "exit_order_time",
) -> str | None:
    return normalize_timing_value(
        raw,
        allowed=EXIT_ORDER_TIME_VALUES,
        default=default,
        field_name=field_name,
    )


def normalize_order_tif(
    raw: object | None,
    *,
    default: str | None = None,
    field_name: str = "order_tif",
) -> str | None:
    """Normalize an order lifetime while preserving an omitted default.

    ``bar`` is the existing one-bar behavior and ``day`` is the session-resting
    lifetime.  Numeric and boolean values are rejected instead of being
    stringified; ``gtc`` is deliberately outside this contract.
    """
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise TypeError(f"{field_name} must be a string 'bar' or 'day', got {type(raw).__name__}")
    value = raw.strip().lower()
    if not value:
        return default
    if value not in ORDER_TIF_VALUES:
        raise ValueError(f"{field_name} must be one of {ORDER_TIF_VALUES}, got {raw!r}")
    return value


# DECISIONS 196: the IBKR execution algos a strategy may name (PhotonOMS checks their params).
ORDER_EXEC_ALGOS = ("Adaptive", "ArrivalPx", "Vwap", "Twap")


def normalize_order_exec(
    raw: object | None, *, entry_stop: object | None = None, entry_time: str | None = None
) -> dict | None:
    """A strategy's ``exec = {"algo": name, "params": {IBKR name: text}}`` or None.

    It rides the strategy's market and limit entries only: the backtest ignores it and PhotonOMS
    sends it to IBKR. A stop entry or a close (auction) entry cannot carry it, so it is refused here.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict) or "algo" not in raw or set(raw) - {"algo", "params"}:
        raise ValueError("exec must be {'algo': name, 'params': {IBKR parameter: text}}")
    if raw["algo"] not in ORDER_EXEC_ALGOS:
        raise ValueError(f"exec algo must be one of {', '.join(ORDER_EXEC_ALGOS)}, got {raw['algo']!r}")
    params = raw.get("params", {})
    if not isinstance(params, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in params.items()
    ):
        raise ValueError("exec params must map IBKR parameter names to text values")
    if entry_stop not in (None, ""):
        raise ValueError("exec rides market and limit entries; a stop entry (entry_stop) cannot carry it")
    if entry_time in ("this_close", "next_close"):
        raise ValueError(f"exec cannot ride a close auction entry (entry_time {entry_time!r})")
    return {"algo": raw["algo"], "params": dict(params)}


def order_exec_json(exec_: dict | None) -> str:
    """The canonical text of a normalized exec as a live order carries it ("" when unset)."""
    import json

    return json.dumps(exec_, sort_keys=True, separators=(",", ":")) if exec_ else ""


def render_timing_value(raw: object | None) -> str | None:
    normalized = _normalize_keyword(raw)
    if normalized is None:
        return None
    return _TIMING_RENDER.get(normalized, str(raw))


_SOURCE_ROW_ERRORS = {
    1: "scheduled NextOpen execution row must follow its decision row",
    2: "multiple scheduled decisions resolve to one execution row",
}


@njit(cache=True, nogil=True)
def _next_open_source_rows_per_symbol(decisions, destinations, available, decision_available,
                                      first_rows, bar_rows, carry_missing, out):
    rows, columns = available.shape
    valid_rows = np.empty(rows, dtype=np.int64)
    for column in range(columns):
        n_valid = 0
        for row in range(rows):
            if available[row, column]:
                valid_rows[n_valid] = row
                n_valid += 1
        for source_row in range(rows):
            if not (decisions[source_row]
                    and _has_period_bar(decision_available, first_rows[source_row], bar_rows[source_row], column)):
                continue
            execution_row = destinations[source_row]
            if execution_row < 0:
                continue
            if execution_row >= rows or execution_row <= source_row:
                return 1
            if not available[execution_row, column]:
                if not carry_missing:
                    continue
                next_valid = np.searchsorted(valid_rows[:n_valid], execution_row)
                if next_valid == n_valid:
                    continue
                carried = valid_rows[next_valid]
                # A later decision of this symbol before the carried fill supersedes the order.
                later = source_row + 1
                while later < carried and not (decisions[later] and _has_period_bar(
                        decision_available, first_rows[later], bar_rows[later], column)):
                    later += 1
                if later < carried:
                    continue
                execution_row = carried
            if out[execution_row, column] >= 0:
                return 2
            out[execution_row, column] = source_row
    return 0


@njit(cache=True, nogil=True)
def _next_open_source_rows(decisions, destinations, out):
    rows = out.shape[0]
    for source_row in range(rows):
        if not decisions[source_row]:
            continue
        execution_row = destinations[source_row]
        if execution_row < 0:
            continue
        if execution_row >= rows or execution_row <= source_row:
            return 1
        if out[execution_row] >= 0:
            return 2
        out[execution_row] = source_row
    return 0


def build_next_open_source_rows(
    decision_mask: object,
    next_execution_row: object,
    *,
    bar_available: object | None = None,
    carry_missing: bool = False,
    decision_period_rows: tuple[object, object] | None = None,
    decision_bar_available: np.ndarray | None = None,
) -> np.ndarray:
    """Map each scheduled execution row back to its completed decision row.

    With ``bar_available`` a decision needs the symbol's bar on its decision row, or, when
    ``decision_period_rows`` (first, last) is given, any bar of the symbol in the period it decides
    (a coarse clock's period is built from the bars the symbol has, as RealTest decides).
    A separate decision mask can accept a supplied close on a non-executable row."""
    decisions = np.asarray(decision_mask, dtype=np.bool_)
    destinations = np.asarray(next_execution_row, dtype=np.int64)
    if decisions.ndim != 1 or destinations.ndim != 1:
        raise ValueError("scheduled decision and execution rows must be one-dimensional")
    if decisions.shape != destinations.shape:
        raise ValueError("scheduled decision and execution rows must have matching shapes")

    if bar_available is not None:
        available = np.asarray(bar_available, dtype=np.bool_)
        if available.ndim != 2 or available.shape[0] != decisions.size:
            raise ValueError("bar availability must have shape (rows, symbols)")
        source_rows = np.full(available.shape, -1, dtype=np.int32)
        if decision_period_rows is None:
            first_rows = bar_rows = np.arange(decisions.size, dtype=np.int64)
        else:
            first_rows, bar_rows = (np.asarray(rows, dtype=np.int64) for rows in decision_period_rows)
        available = np.ascontiguousarray(available)
        decision_available = available
        if decision_bar_available is not None:
            decision_available = np.ascontiguousarray(decision_bar_available, dtype=np.bool_)
            if decision_available.shape != available.shape:
                raise ValueError("decision bar availability must match bar availability")
        error = _next_open_source_rows_per_symbol(
            decisions, destinations, available, decision_available,
            first_rows, bar_rows, bool(carry_missing), source_rows,
        )
    else:
        source_rows = np.full(decisions.shape, -1, dtype=np.int32)
        error = _next_open_source_rows(decisions, destinations, source_rows)
    if error:
        raise ValueError(_SOURCE_ROW_ERRORS[int(error)])
    source_rows.setflags(write=False)
    return source_rows


def decision_period_rows(decision_mask: object, higher_timeframe_row_index: object,
                         available_period_index: object) -> tuple[np.ndarray, np.ndarray]:
    """First and last row of the period each decision row decides: its own period up to that row,
    or, for a decision published on the next period's first row (Q6), the whole period it decides
    (whose last row is where RealTest decides). Other rows map to themselves."""
    decisions = np.asarray(decision_mask, dtype=np.bool_)
    owner = np.asarray(higher_timeframe_row_index, dtype=np.int64)
    published = np.asarray(available_period_index, dtype=np.int64)
    rows = np.arange(decisions.size, dtype=np.int64)
    first, last = rows.copy(), rows.copy()
    owned = owner >= 0
    decided = np.flatnonzero(decisions & (published >= 0))
    if decided.size and owned.any():
        size = int(owner.max()) + 1
        lo, hi = np.full(size, decisions.size, dtype=np.int64), np.full(size, -1, dtype=np.int64)
        np.minimum.at(lo, owner[owned], rows[owned])
        np.maximum.at(hi, owner[owned], rows[owned])
        period = published[decided]
        first[decided] = np.minimum(lo[period], decided)
        last[decided] = np.where(period != owner[decided], hi[period], decided)
    return first, last


@njit(cache=True, nogil=True)
def _has_period_bar(available, first_row, last_row, column):
    for row in range(first_row, last_row + 1):
        if available[row, column]:
            return True
    return False


@njit(cache=True, nogil=True)
def _missing_bar_source_rows(decisions, destinations, period_index, period_start, period_end,
                             period_decision, published, decided_start, decided_end, late, available, next_close,
                             carry_periods, out, unavailable):
    rows, columns = available.shape
    for column in range(columns):
        for source_row in range(rows):
            if not (decisions[source_row]
                    and _has_period_bar(available, decided_start[source_row], decided_end[source_row], column)):
                continue
            target = -1
            if next_close and late[source_row]:
                # Published on the next period's first row (Q6): its NextClose is the next period's
                # publication, whatever row that is.
                period = published[source_row] + 1
                target = period_decision[period] if period < period_decision.size else -1
                if target < 0:
                    continue
            elif next_close:
                # the symbol's last bar of the period holding its next bar. RealTest places no
                # order ("no data") when the symbol lacks that period's first bar; a missing
                # opening bar does not make the close unavailable, so PhotonTest fills it.
                row = period_end[source_row] + 1
                while row < rows and not (period_index[row] >= 0 and available[row, column]):
                    row += 1
                if row == rows:
                    continue
                if period_decision[period_index[row]] < 0:
                    if period_end[row] + 1 < rows:
                        unavailable[0] += 1  # that period ended incomplete, so it has no close
                    continue
                if not carry_periods and period_index[row] != period_index[source_row] + 1:
                    continue  # AllowMissingBar False: the symbol lacks the next period
                if period_index[period_decision[period_index[row]]] != period_index[row]:
                    target = period_decision[period_index[row]]  # that period publishes late (Q6)
                else:
                    row = period_end[row]
                    while not available[row, column]:
                        row -= 1
            if target >= 0:
                # A period published on a later period's first row: its close is known there, so the
                # symbol fills at its first bar from there (never earlier: the earlier bar does not
                # know the period ended), before the decision after it.
                row = target
                while row < rows and not (row > target and decisions[row]) and not available[row, column]:
                    row += 1
                if row == rows or (row > target and decisions[row]):
                    continue
            elif not next_close:
                # the symbol's first bar from the next period's first row on
                row = destinations[source_row]
                if row < 0:
                    continue
                if row >= rows or row <= source_row:
                    return 1
                first = row
                while row < rows and not available[row, column]:
                    row += 1
                if row == rows:
                    continue
                if not carry_periods and period_index[row] != period_index[first]:
                    continue  # AllowMissingBar False: the symbol lacks the next period
                if late[source_row]:
                    # Q6: not past the next decision row, whose own NextOpen starts after it
                    after = source_row + 1
                    while after < rows and not decisions[after]:
                        after += 1
                    if row > after:
                        continue
            if out[row, column] >= 0:
                return 2
            out[row, column] = source_row
        # a decision period without any bar of the symbol keeps the common row (the symbol has
        # no period bar there, so no setup reads it)
        for source_row in range(rows):
            if not decisions[source_row] or _has_period_bar(
                    available, decided_start[source_row], decided_end[source_row], column):
                continue
            if next_close:
                period = published[source_row] + 1
                row = period_decision[period] if period < period_decision.size else -1
            else:
                row = destinations[source_row]
            if row >= 0 and out[row, column] < 0:
                out[row, column] = source_row
    return 0


def build_missing_bar_source_rows(
    decision_mask: object,
    next_execution_row: object,
    higher_timeframe_row_index: object,
    period_start_base_row: object,
    period_end_base_row: object,
    bar_available: object,
    *,
    entry_time: str,
    carry_periods: bool = True,
    available_period_index: object | None = None,
) -> np.ndarray:
    """Per-symbol execution rows of a coarse (e.g. Daily on hourly bars) NextOpen or NextClose
    market entry for symbols that lack some base bars (RealTest 2.0.99.22, f7a job c9cc5c25,
    S5-2 jobs 0ca286b3, 2f6eb95b): a NextOpen fills at the symbol's first bar from the next
    period's first row on; a NextClose fills at the symbol's last bar of the period holding its
    next bar (RealTest places no order, "no data", when the symbol lacks that period's first
    bar; PhotonTest fills it, docs/PHOTONTEST_AND_REALTEST.md).
    A decision counts when the symbol has any bar in the decision period: RealTest builds its
    period bar from the bars it has and decides at the period's end (job 4d94b0d5).
    ``carry_periods`` False (RealTest AllowMissingBar: False, job 0ef0d6d4) places no order
    when the symbol lacks every bar of the next period (RealTest "missing bar"); else the
    order carries to the next period it trades (job 42d93552, the default).
    With every bar present this is build_scheduled_entry_source_rows for each symbol.
    ``available_period_index`` identifies decisions published on the next period's first row
    (Q6, no declared session end): their decision period is the one they publish."""
    if entry_time not in {"next_open", "next_close"}:
        raise ValueError(f"unsupported missing-bar entry timing {entry_time!r}")
    decisions = np.asarray(decision_mask, dtype=np.bool_)
    available = np.ascontiguousarray(np.asarray(bar_available, dtype=np.bool_))
    if decisions.ndim != 1 or available.ndim != 2 or available.shape[0] != decisions.size:
        raise ValueError("missing-bar source rows need 1-D decisions and (rows, symbols) availability")
    period_index = np.asarray(higher_timeframe_row_index, dtype=np.int64)
    published = period_index if available_period_index is None else np.asarray(available_period_index, dtype=np.int64)
    period_decision = _decision_row_by_period(decisions, period_index, published, int(period_index.max(initial=-1)) + 1)
    period_start = np.asarray(period_start_base_row, dtype=np.int64)
    rows = np.arange(decisions.size, dtype=np.int64)
    decided_start, decided_end = period_start.copy(), rows.copy()
    late = decisions & (published != period_index)
    if bool(late.any()):
        for row in np.flatnonzero(late):
            owned = np.flatnonzero(period_index == published[row])
            decided_start[row], decided_end[row] = owned[0], owned[-1]
    source_rows = np.full(available.shape, -1, dtype=np.int32)
    unavailable = np.zeros(1, dtype=np.int64)
    error = _missing_bar_source_rows(
        decisions,
        np.asarray(next_execution_row, dtype=np.int64),
        period_index,
        period_start,
        np.asarray(period_end_base_row, dtype=np.int64),
        period_decision,
        published,
        decided_start,
        decided_end,
        late,
        available,
        entry_time == "next_close",
        bool(carry_periods),
        source_rows,
        unavailable,
    )
    if error:
        raise ValueError(_SOURCE_ROW_ERRORS[int(error)])
    if unavailable[0]:
        warnings.warn(
            f"{int(unavailable[0])} NextClose order(s) were not placed: the period holding the "
            "symbol's next bar ended incomplete, so its close is unavailable",
            UserWarning,
            stacklevel=2,
        )
    source_rows.setflags(write=False)
    return source_rows


def _decision_row_by_period(decisions, period_index, published, size):
    """The decision row of each decided period. A decision decides the period it publishes: its own
    owner period, or (Q6) the period before the next period's first row it is published on, so a
    late week and the following week's own decision share an owner period but not a decided one."""
    by_period = np.full(max(int(size), int(published.max(initial=-1)) + 1), -1, dtype=np.int64)
    for row in np.flatnonzero(decisions):
        if period_index[row] < 0 or published[row] < 0:
            raise ValueError("scheduled decision row must belong to an owner period")
        if by_period[published[row]] >= 0:
            raise ValueError("multiple scheduled decisions resolve within one owner period")
        by_period[published[row]] = row
    return by_period


def build_next_close_source_rows(
    decision_mask: object,
    higher_timeframe_row_index: object,
    available_period_index: object | None = None,
    *,
    exits: bool = False,
) -> np.ndarray:
    """Map a decision to the close of the period after the one it decides: that period's decision
    row (its own last row, or with ``available_period_index`` a later period's first row, Q6).
    An entry decided before a period without a decision row (an incomplete period, an empty
    weekend period of an intraday clock such as 4h) is not placed, as RealTest places no order
    without that close. A position is never held because a period lacks a row: with ``exits`` an
    exit decision fills at the close of the next period that has one (8c)."""
    decisions = np.asarray(decision_mask, dtype=np.bool_)
    period_index = np.asarray(higher_timeframe_row_index, dtype=np.int64)
    if decisions.ndim != 1 or period_index.ndim != 1:
        raise ValueError("scheduled decisions and period ownership must be one-dimensional")
    if decisions.shape != period_index.shape:
        raise ValueError("scheduled decisions and period ownership must have matching shapes")
    published = period_index if available_period_index is None else np.asarray(available_period_index, dtype=np.int64)
    by_period = _decision_row_by_period(decisions, period_index, published, int(period_index.max(initial=-1)) + 1)
    periods = np.flatnonzero(by_period >= 0)
    decided = by_period[periods]
    if bool(np.any(np.diff(decided) <= 0)):
        raise ValueError("scheduled decision rows must follow their periods' order")

    source_rows = np.full(decisions.shape, -1, dtype=np.int32)
    follows = np.ones(max(len(decided) - 1, 0), dtype=bool) if exits else np.diff(periods) == 1
    source_rows[decided[1:][follows]] = decided[:-1][follows]
    source_rows.setflags(write=False)
    return source_rows


def build_scheduled_entry_source_rows(
    decision_mask: object,
    next_execution_row: object,
    *,
    entry_time: str,
    higher_timeframe_row_index: object | None = None,
    available_period_index: object | None = None,
) -> np.ndarray:
    """Map scheduled entry rows to the decision row that created each candidate."""
    if entry_time in {"next_open", "intraday"}:
        return build_next_open_source_rows(decision_mask, next_execution_row)
    if entry_time == "next_close":
        if higher_timeframe_row_index is None:
            raise ValueError("scheduled NextClose requires owner-period rows")
        return build_next_close_source_rows(
            decision_mask, higher_timeframe_row_index, available_period_index
        )
    if entry_time != "this_close":
        raise ValueError(f"unsupported scheduled market entry timing {entry_time!r}")

    decisions = np.asarray(decision_mask, dtype=np.bool_)
    if decisions.ndim != 1:
        raise ValueError("scheduled decision rows must be one-dimensional")
    source_rows = np.full(decisions.shape, -1, dtype=np.int32)
    decision_rows = np.flatnonzero(decisions)
    source_rows[decision_rows] = decision_rows.astype(np.int32, copy=False)
    source_rows.setflags(write=False)
    return source_rows


def build_scheduled_order_expiry_rows(
    source_starts: object,
    scheduled_period_ends: object,
    higher_timeframe_row_index: object,
) -> np.ndarray:
    """Return the first source row at or beyond each row's owner-period end."""
    starts = pd.DatetimeIndex(source_starts)
    period_ends = pd.DatetimeIndex(scheduled_period_ends)
    period_index = np.asarray(higher_timeframe_row_index, dtype=np.int64)
    if period_index.ndim != 1 or len(period_index) != len(starts):
        raise ValueError("scheduled period ownership must match source rows")
    if (starts.tz is None) != (period_ends.tz is None):
        raise ValueError("source starts and scheduled period ends must use matching timezones")
    expiry = np.full(len(starts), -1, dtype=np.int32)
    assigned = period_index >= 0
    if bool(np.any(period_index[assigned] >= len(period_ends))):
        raise ValueError("scheduled period ownership is out of range")
    if bool(np.any(assigned)):
        starts_ns = starts.as_unit("ns").asi8
        ends_ns = period_ends.as_unit("ns").asi8
        expiry[assigned] = np.searchsorted(
            starts_ns,
            ends_ns[period_index[assigned]],
            side="left",
        ).astype(np.int32, copy=False)
    expiry.setflags(write=False)
    return expiry


def build_scheduled_window_maps(
    source_starts: object,
    trading_windows: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Map eligible rows to their logical session and its Day expiry row."""
    starts = pd.DatetimeIndex(source_starts)
    if not isinstance(trading_windows, pd.DataFrame):
        raise TypeError("scheduled trading windows must be a pandas DataFrame")
    if not {"start", "end", "session_id"}.issubset(trading_windows.columns):
        raise ValueError(
            "scheduled trading windows require start, end, and session_id columns"
        )
    window_starts = pd.DatetimeIndex(trading_windows["start"])
    window_ends = pd.DatetimeIndex(trading_windows["end"])
    if (starts.tz is None) != (window_starts.tz is None) or (
        starts.tz is None
    ) != (window_ends.tz is None):
        raise ValueError("source starts and strategy windows must use matching timezones")
    if len(window_starts) and bool(np.any(window_ends.asi8 <= window_starts.asi8)):
        raise ValueError("scheduled trading windows must have positive duration")

    session_index = np.full(len(starts), -1, dtype=np.int32)
    expiry = np.full(len(starts), -1, dtype=np.int32)
    if len(starts) and len(window_starts):
        starts_ns = starts.as_unit("ns").asi8
        window_starts_ns = window_starts.as_unit("ns").asi8
        window_ends_ns = window_ends.as_unit("ns").asi8
        session_codes, unique_sessions = pd.factorize(
            trading_windows["session_id"], sort=False
        )
        if bool(np.any(session_codes < 0)):
            raise ValueError("scheduled trading windows require non-missing session_id")
        session_ends_ns = np.full(len(unique_sessions), np.iinfo(np.int64).min)
        np.maximum.at(session_ends_ns, session_codes, window_ends_ns)
        candidates = np.searchsorted(window_starts_ns, starts_ns, side="right") - 1
        eligible = candidates >= 0
        eligible_rows = np.flatnonzero(eligible)
        if len(eligible_rows):
            candidate_windows = candidates[eligible_rows]
            inside = starts_ns[eligible_rows] < window_ends_ns[candidate_windows]
            eligible_rows = eligible_rows[inside]
            candidate_windows = candidate_windows[inside]
            row_sessions = session_codes[candidate_windows]
            session_index[eligible_rows] = row_sessions.astype(np.int32, copy=False)
            expiry[eligible_rows] = np.searchsorted(
                starts_ns,
                session_ends_ns[row_sessions],
                side="left",
            ).astype(np.int32, copy=False)
    session_index.setflags(write=False)
    expiry.setflags(write=False)
    return session_index, expiry


__all__ = [
    "ENTRY_TIME_VALUES",
    "EXIT_ORDER_TIME_VALUES",
    "EXIT_RULE_TIME_VALUES",
    "REALTEST_DEFAULT_MARKET_ENTRY_TIME",
    "REALTEST_DEFAULT_PRICE_ORDER_ENTRY_TIME",
    "normalize_entry_time",
    "normalize_exit_order_time",
    "normalize_exit_rule_time",
    "resolve_entry_time",
    "normalize_timing_value",
    "render_timing_value",
    "build_next_close_source_rows",
    "build_next_open_source_rows",
    "build_scheduled_order_expiry_rows",
    "build_scheduled_window_maps",
    "build_scheduled_entry_source_rows",
]
