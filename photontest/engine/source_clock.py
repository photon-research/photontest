"""Source/test clock metadata resolution for explicit mixed-timeframe runs."""

from __future__ import annotations

import copy
from dataclasses import dataclass, is_dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.bar_context import (
    _intraday_minutes,
    compute_session_ids,
    parse_session_boundary_minutes,
    session_start_instants,
    resolve_calendar_trading_windows,
)
from photontest.engine.strategy_clock import (
    _INTRADAY_TIMEFRAME_MINUTES,
    _coerce_clock_timestamps,
    _validate_clock_intervals,
    _normalize_timeframe_code,
    StrategyClockPlan,
    build_interval_clock_plan,
    build_strategy_clock_plan,
    resolve_strategy_timeframe,
    validate_timeframe_hierarchy,
)
from photontest.reconciliation_manifest import resolve_session_option
from photontest.normalize import normalize_expression
from photontest.timeframe import make_timeframe_config


@dataclass(frozen=True, slots=True)
class SourceClockMetadata:
    """Resolved source/test facts for an explicit decision-clock run."""

    source_timeframe: str
    test_timeframe: str
    bar_label: str
    timezone: str | None
    calendar: str | None
    session: str | None
    session_boundary_time: str | None
    provenance: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScheduledClockContext:
    """In-memory source/calendar clocks for one explicit decision-clock run."""

    metadata: SourceClockMetadata
    source_starts: pd.DatetimeIndex
    source_ends: pd.DatetimeIndex
    trading_windows: pd.DataFrame
    calendar_timezone: str | None
    test_plan: StrategyClockPlan
    strategy_plans: tuple[StrategyClockPlan, ...]
    strategy_windows: tuple[pd.DataFrame, ...] = ()
    strategy_symbol_plans: tuple[tuple[StrategyClockPlan, ...] | None, ...] = ()
    strategy_symbol_windows: tuple[tuple[pd.DataFrame, ...] | None, ...] = ()


def _declared(value: Any) -> bool:
    return value is not None and value != ""


def _first_declared(
    candidates: Sequence[tuple[str, Any]],
) -> tuple[Any, str] | tuple[None, None]:
    for origin, value in candidates:
        if _declared(value):
            return value, origin
    return None, None


def _source_mappings(data_or_cache: Any) -> tuple[tuple[str, Mapping[str, Any]], ...]:
    attrs = getattr(data_or_cache, "attrs", None)
    build_metadata = getattr(data_or_cache, "build_metadata", None)
    return (
        ("attrs", attrs if isinstance(attrs, Mapping) else {}),
        (
            "cache.build_metadata",
            build_metadata if isinstance(build_metadata, Mapping) else {},
        ),
    )


def _source_timeframe(
    data_or_cache: Any, options: Mapping[str, Any], *, required: bool = True
) -> tuple[str | None, str | None]:
    candidates = [
        (f"{origin}.timeframe", values.get("timeframe"))
        for origin, values in _source_mappings(data_or_cache)
    ]
    # Managed adapters often strip this before the engine call, so loaders also
    # stamp attrs["timeframe"]. Direct callers may still provide this fallback.
    candidates.append(("options.flexdata_timeframe", options.get("flexdata_timeframe")))
    declarations: list[tuple[str, str]] = []
    for origin, value in candidates:
        if not _declared(value):
            continue
        try:
            value = _normalize_timeframe_code(value, field_name=origin)
        except ValueError as exc:
            raise ValueError(f"invalid source timeframe declaration at {origin}: {exc}") from exc
        declarations.append((origin, value))
    if not declarations:
        if not required:
            return None, None
        raise ValueError(
            "explicit decision_timeframe requires a declared source timeframe "
            "in data.attrs['timeframe'], cache build_metadata['timeframe'], "
            "or options['flexdata_timeframe']"
        )
    if len({value for _, value in declarations}) > 1:
        detail = ", ".join(f"{origin}={value!r}" for origin, value in declarations)
        raise ValueError(f"conflicting source timeframe declarations: {detail}")
    origin, value = declarations[0]
    return value, origin



_CLOCK_CONTEXT_FUNCTIONS = frozenset({
    "extern", "relvol", "samebaravg", "samebarsum", "samebarmin",
    "samebarmax", "samebarmed", "mostrecent",
})
#: A bar's own time, which needs no session and no other bar.
BAR_TIME_READS = frozenset({"hour", "minute", "bardatetime"})
_CLOCK_CONTEXT_VARIABLES = frozenset({"sessionmin", "sessionbar"}) | BAR_TIME_READS
#: Those that count within a day: without the bar size there is none to count in.
SESSION_CONTEXT_READS = frozenset({"sessionmin", "sessionbar", "relvol", "samebaravg", "samebarsum", "samebarmin",
                                   "samebarmax", "samebarmed"})


def expression_has_clock_context(expression: Any, *, besides: frozenset[str] = frozenset()) -> bool:
    """Whether an expression reads an intraday context value (``besides`` these) or a timeframe Extern."""
    from photontest.expr_ast import FuncCall, UnaryOp, Variable, walk
    from photontest.expr_parser import parse_expression
    if isinstance(expression, str):
        if not any(name in expression.lower()
                   for name in _CLOCK_CONTEXT_FUNCTIONS | _CLOCK_CONTEXT_VARIABLES):
            return False
        expression = parse_expression(normalize_expression(expression))
    for node in walk(expression):
        if isinstance(node, Variable) and node.name.lower() in _CLOCK_CONTEXT_VARIABLES - besides:
            return True
        if isinstance(node, FuncCall) and node.name.lower() in _CLOCK_CONTEXT_FUNCTIONS - {"extern"}:
            return True
        if (isinstance(node, FuncCall) and node.name.lower() == "extern"
                and len(node.args) == 2 and isinstance(node.args[0], UnaryOp)
                and node.args[0].op == "~"):
            return True
    return False


def has_expression_clock_bindings(strategies: Sequence[Any], options: Mapping[str, Any], *,
                                  besides: frozenset[str] = frozenset()) -> bool:
    """Whether authored Data or timeframe Extern needs producer contexts."""
    if options.get("data_definitions") or any(getattr(strategy, "session", None) for strategy in strategies) or any(
        getattr(strategy, "daily_setup", None) not in {None, ""} for strategy in strategies
    ):
        return True
    from photontest.dsl_field_contract import get_preparable_expression_fields, target_event_formulas
    expressions = list(dict(options.get("library") or {}).values())
    expressions.extend(getattr(strategy, name, None)
                       for strategy in strategies for name in get_preparable_expression_fields())
    expressions.extend(text for strategy in strategies for _, text in target_event_formulas(strategy))
    return any(isinstance(expression, str) and expression_has_clock_context(expression, besides=besides)
               for expression in expressions)


def formula_words(strategies: Sequence[Any], options: Mapping[str, Any]) -> set[str]:
    """The words in the texts of the strategies, the Library and the Data items, in lower case."""
    import re

    texts = [str(value) for st in strategies for value in vars(st).values() if isinstance(value, str)]
    texts += [str(value) for value in dict(options.get("library") or {}).values()]
    texts += [str(item.get("expression") or "") for item in dict(options.get("data_definitions") or {}).values()
              if isinstance(item, Mapping)]
    return {word.lower() for text in texts for word in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", text)}


def bar_time_is_unsaid(strategies: Sequence[Any], options: Mapping[str, Any], data_or_cache: Any) -> bool:
    """Whether formulas read the time of an intraday bar and nobody said what the time means (``bar_label``)."""
    facts = [options, *(values for _origin, values in _source_mappings(data_or_cache))]
    return (not any(_declared(values.get(key)) for values in facts for key in ("bar_label", "session_policy"))
            and _intraday_minutes(next((values["timeframe"] for values in facts if _declared(values.get("timeframe"))), "1d")) is not None
            and bool(formula_words(strategies, options) & (BAR_TIME_READS | {"bartime", "time"})))


def takes_times_as_stamped(strategies: Sequence[Any], options: Mapping[str, Any], data_or_cache: Any) -> bool:
    """Whether formulas read Hour, Minute or BarDateTime, nobody said what a bar's time means, and nothing else in the run needs to know."""
    return (bar_time_is_unsaid(strategies, options, data_or_cache)
            and not any(getattr(strategy, "decision_timeframe", None) is not None for strategy in strategies)
            and not _uses_named_session(list(strategies), options)
            and has_expression_clock_bindings(strategies, options)
            and not has_expression_clock_bindings(strategies, options, besides=BAR_TIME_READS))


def normalize_existing_clock_path(
    strategies: Sequence[Any], data_or_cache: Any, *, options: Mapping[str, Any]
) -> list[Any]:
    """Lower equivalent declarations onto existing single-grid/calendar paths.

    With no source declaration, the old API's input grid is the test grid.
    An actual finer source declaration prevents this shortcut.
    """
    result = list(strategies)
    if not any(getattr(strategy, "decision_timeframe", None) is not None for strategy in result):
        return result
    base = _normalize_timeframe_code(options.get("timeframe", "1d"), field_name="timeframe")
    # Weekly/monthly test grids do not yet have an equivalent public engine
    # path; do not turn an unsupported coarse grid into the daily fallback.
    if base not in _INTRADAY_TIMEFRAME_MINUTES and base != "1d":
        return result
    if base in _INTRADAY_TIMEFRAME_MINUTES and has_expression_clock_bindings(result, options):
        return result
    targets = [resolve_strategy_timeframe(
        getattr(strategy, "bar_size", None),
        getattr(strategy, "decision_timeframe", None), base_timeframe=base,
    ) for strategy in result]
    # The lowered bar_size: unset (None) is the base grid; weekly/monthly keep the calendar path.
    legacy_sizes = {"1d": None, "1w": "weekly", "1mo": "monthly"}
    if all(target == base for target in targets):
        bar_sizes = [None] * len(result)
    elif base == "1d" and all(target in legacy_sizes for target in targets):
        bar_sizes = [legacy_sizes[target] for target in targets]
    else:
        return result
    source, _ = _source_timeframe(data_or_cache, options, required=False)
    if source is not None and source != base:
        return result
    normalized = []
    for strategy, bar_size in zip(result, bar_sizes, strict=True):
        if (getattr(strategy, "decision_timeframe", None) is None
                and getattr(strategy, "bar_size", None) == bar_size):
            normalized.append(strategy)
            continue
        updates = {"decision_timeframe": None, "bar_size": bar_size}
        if is_dataclass(strategy):
            normalized.append(replace(strategy, **updates))
        else:
            clone = copy.copy(strategy)
            for name, value in updates.items():
                setattr(clone, name, value)
            normalized.append(clone)
    return normalized


def _index_timezone(data_or_cache: Any) -> str | None:
    if isinstance(data_or_cache, pd.DataFrame):
        raw = data_or_cache.index
        if isinstance(raw, pd.MultiIndex):
            dates = raw.levels[0]
            raw = dates if isinstance(dates, pd.DatetimeIndex) else raw.get_level_values(0)
    else:
        raw = getattr(data_or_cache, "all_dates", None)
        if raw is None:
            raw = getattr(data_or_cache, "dates", None)
    if raw is None:
        return None
    try:
        index = raw if isinstance(raw, pd.DatetimeIndex) else pd.DatetimeIndex(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("source date index is invalid; cannot resolve timezone") from exc
    return str(index.tz) if index.tz is not None else None


def resolve_source_timezone(data_or_cache: Any, options: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    """The source's timezone and its origin: options, frame attrs, cache metadata, session_policy, else the index's."""
    mappings = _source_mappings(data_or_cache)
    policy_value, policy_origin = _first_declared(
        [(f"{origin}.session_policy", values.get("session_policy")) for origin, values in mappings]
    )
    policy = policy_value if isinstance(policy_value, Mapping) else {}
    value, origin = _first_declared(
        [("options.timezone", dict(options or {}).get("timezone"))]
        + [(f"{name}.timezone", values.get("timezone")) for name, values in mappings]
        + [(f"{policy_origin}.timezone", policy.get("timezone"))]
    )
    if _declared(value):
        return str(value), origin
    timezone = _index_timezone(data_or_cache)
    return timezone, ("index.timezone" if timezone is not None else None)


def _uses_named_session(strategies: Sequence[Any], options: Mapping[str, Any]) -> bool:
    return any(getattr(strategy, "session", None) for strategy in strategies) or any(
        isinstance(value, Mapping) and value.get("session")
        for value in dict(options.get("data_definitions") or {}).values()
    )


def resolve_source_clock_metadata(
    data_or_cache: Any,
    *,
    options: Mapping[str, Any] | None,
    strategies: Sequence[Any],
) -> SourceClockMetadata | None:
    """Resolve metadata only for the explicit decision-clock path.

    Legacy portfolios without an explicit ``decision_timeframe`` return before
    reading source metadata, preserving their existing interpretation.
    """

    strategy_list = list(strategies or ())
    opts = dict(options or {})
    expression_schedule = (
        has_expression_clock_bindings(strategy_list, opts)
        and _normalize_timeframe_code(opts.get("timeframe", "1d"), field_name="timeframe")
        in _INTRADAY_TIMEFRAME_MINUTES
    )
    named_schedule = _uses_named_session(strategy_list, opts)
    if not expression_schedule and not named_schedule and not any(
        getattr(strategy, "decision_timeframe", None) is not None
        for strategy in strategy_list
    ):
        return None

    source_timeframe, source_origin = _source_timeframe(data_or_cache, opts)
    try:
        test_timeframe = _normalize_timeframe_code(
            opts.get("timeframe", "1d"), field_name="test_timeframe"
        )
    except ValueError as exc:
        raise ValueError(f"invalid test timeframe declaration: {exc}") from exc

    # Derive each clock from source, while retaining the documented
    # strategy/test compatibility constraints.
    for strategy in strategy_list:
        effective = resolve_strategy_timeframe(
            getattr(strategy, "bar_size", None),
            getattr(strategy, "decision_timeframe", None),
            base_timeframe=test_timeframe,
        )
        validate_timeframe_hierarchy(source_timeframe, test_timeframe, effective)

    mappings = _source_mappings(data_or_cache)
    source_adjustment, _ = _first_declared([
        (origin, values.get("adjustment_policy", values.get("adjustment")))
        for origin, values in mappings
    ])
    # load_flexdata's price basis (attrs / cache.build_metadata "adjusted")
    source_adjusted = next((values["adjusted"] for _, values in mappings if values.get("adjusted") is not None), None)
    for timeframe, supplied in dict(opts.get("tf_data") or {}).items():
        attrs = getattr(supplied, "attrs", {})
        adjustment = attrs.get("adjustment_policy", attrs.get("adjustment"))
        if (_declared(source_adjustment) and _declared(adjustment)
                and str(source_adjustment).casefold() != str(adjustment).casefold()):
            raise ValueError(
                f"tf_data[{timeframe!r}] adjustment basis {adjustment!r} conflicts "
                f"with execution source {source_adjustment!r}"
            )
        if (source_adjusted is not None and attrs.get("adjusted") is not None
                and bool(attrs["adjusted"]) != bool(source_adjusted)):
            raise ValueError(f"tf_data[{timeframe!r}] adjusted={bool(attrs['adjusted'])} conflicts with the "
                             f"execution source's adjusted={bool(source_adjusted)}")
    policy_value, policy_origin = _first_declared(
        [
            (f"{origin}.session_policy", values.get("session_policy"))
            for origin, values in mappings
        ]
    )
    policy = policy_value if isinstance(policy_value, Mapping) else {}

    def pick(key: str, *policy_keys: str) -> tuple[Any, str | None]:
        return _first_declared(
            [(f"options.{key}", opts.get(key))]
            + [(f"{origin}.{key}", values.get(key)) for origin, values in mappings]
            + [(f"{policy_origin}.{name}", policy.get(name)) for name in policy_keys]
        )

    label_value, label_origin = pick("bar_label")
    if not _declared(label_value):
        if source_timeframe == "1d":
            # Daily source rows are nominal session-date labels. This marker
            # is internal and is not an accepted authored bar_label value.
            bar_label = "date"
            label_origin = "daily_date_label"
        else:
            raise ValueError(
                "SessionMin, SessionBar, RelVol, the SameBar functions, Extern(~...), Data items, Sessions and decision_timeframe "
                "need to know what a bar's time means: in an RTS script declare Import BarTimes (FlexData's crypto bars are Start), in "
                "Python add bar_label='start' (the bar begins then) or 'end' as the bar_label option or df.attrs['bar_label']"
            )
    else:
        label = str(label_value).strip().lower()
        if label in {"start", "open"}:
            bar_label = "start"
        elif label in {"end", "close"}:
            bar_label = "end"
        else:
            raise ValueError(
                f"source bar_label at {label_origin} must be one of start/open or "
                f"end/close; got {label_value!r}"
            )

    timezone, timezone_origin = resolve_source_timezone(data_or_cache, opts)

    calendar_value, calendar_origin = pick("calendar", "calendar")
    calendar = str(calendar_value) if _declared(calendar_value) else None

    session_value = resolve_session_option(opts)
    session_origin = "options.session" if _declared(session_value) else None
    if not _declared(session_value):
        session_value, session_origin = pick("session", "session", "kind")
    session = str(session_value) if _declared(session_value) else None

    boundary_value, boundary_origin = pick(
        "session_boundary_time", "boundary", "boundary_time"
    )
    if _declared(boundary_value):
        try:
            minutes = parse_session_boundary_minutes(str(boundary_value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid session boundary at {boundary_origin}: {exc}") from exc
        session_boundary_time = f"{minutes // 60:02d}:{minutes % 60:02d}"
    else:
        session_boundary_time = None

    provenance = [
        f"source_timeframe:{source_origin}",
        "test_timeframe:options.timeframe" if "timeframe" in opts else "test_timeframe:engine_default",
        f"bar_label:{label_origin}",
    ]
    for name, origin in (
        ("timezone", timezone_origin),
        ("calendar", calendar_origin),
        ("session", session_origin),
        ("session_boundary_time", boundary_origin),
    ):
        provenance.append(f"{name}:{origin or 'unavailable'}")

    return SourceClockMetadata(
        source_timeframe=source_timeframe,
        test_timeframe=test_timeframe,
        bar_label=bar_label,
        timezone=timezone,
        calendar=calendar,
        session=session,
        session_boundary_time=session_boundary_time,
        provenance=tuple(provenance),
    )


def _coerce_trading_windows(
    trading_windows: pd.DataFrame,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    if not isinstance(trading_windows, pd.DataFrame):
        raise TypeError("trading_windows must be a pandas DataFrame")
    required = {"start", "end"}
    missing = sorted(required.difference(trading_windows.columns))
    if missing:
        raise ValueError(
            "trading_windows is missing required column(s): " + ", ".join(missing)
        )
    window_starts = _coerce_clock_timestamps(
        trading_windows["start"], field_name="trading_windows.start"
    )
    window_ends = _coerce_clock_timestamps(
        trading_windows["end"], field_name="trading_windows.end"
    )
    _validate_clock_intervals(window_starts, window_ends, field_name="trading_windows")
    if window_starts.tz is None:
        raise ValueError("trading_windows start/end must be timezone-aware timestamps")
    window_starts = window_starts.tz_convert("UTC")
    window_ends = window_ends.tz_convert("UTC")
    return window_starts, window_ends


def _build_expected_intraday_grid(
    window_starts: pd.DatetimeIndex,
    window_ends: pd.DatetimeIndex,
    timeframe: str,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    duration_minutes = _INTRADAY_TIMEFRAME_MINUTES.get(timeframe)
    if duration_minutes is None:
        raise ValueError(
            "calendar-aligned intervals require an intraday timeframe; "
            f"got {timeframe!r}"
        )
    duration = pd.Timedelta(minutes=duration_minutes)
    expected_start_parts: list[pd.DatetimeIndex] = []
    expected_end_parts: list[pd.DatetimeIndex] = []
    for window_start, window_end in zip(window_starts, window_ends, strict=True):
        starts = pd.date_range(
            window_start,
            window_end,
            freq=duration,
            inclusive="left",
        ).as_unit("ns")
        if len(starts) == 0:
            continue
        ends = (starts + duration).where(starts + duration <= window_end, window_end)
        expected_start_parts.append(starts)
        expected_end_parts.append(pd.DatetimeIndex(ends))
    if expected_start_parts:
        return (
            pd.DatetimeIndex(
                np.concatenate([part.asi8 for part in expected_start_parts]), tz="UTC"
            ),
            pd.DatetimeIndex(
                np.concatenate([part.asi8 for part in expected_end_parts]), tz="UTC"
            ),
        )
    return pd.DatetimeIndex([], tz="UTC"), pd.DatetimeIndex([], tz="UTC")


def _calendar_periods_from_trading_windows(
    trading_windows: pd.DataFrame,
    window_starts: pd.DatetimeIndex,
    window_ends: pd.DatetimeIndex,
    timeframe: str,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, list[list[tuple[pd.Timestamp, pd.Timestamp]]]]:
    if "session_id" not in trading_windows.columns:
        raise ValueError("daily calendar clock requires trading_windows.session_id")
    session_ids = trading_windows["session_id"].to_numpy()
    if any(pd.isna(session_id) for session_id in session_ids):
        raise ValueError("trading_windows.session_id must not contain missing values")

    period_starts: list[pd.Timestamp] = []
    period_ends: list[pd.Timestamp] = []
    period_windows: list[list[tuple[pd.Timestamp, pd.Timestamp]]] = []
    seen: set[Any] = set()
    current: Any = None
    for session_id, start, end in zip(
        session_ids, window_starts, window_ends, strict=True
    ):
        session_id = session_id.item() if hasattr(session_id, "item") else session_id
        try:
            session_date = pd.to_datetime(str(session_id), format="%Y%m%d")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "trading_windows.session_id must use YYYYMMDD calendar dates"
            ) from exc
        if timeframe == "1d":
            period_key = (int(session_date.year), int(session_date.day_of_year))
        elif timeframe == "1w":
            iso = session_date.isocalendar()
            period_key = (int(iso.year), int(iso.week))
        else:
            period_key = (int(session_date.year), int(session_date.month))
        if current is None or period_key != current:
            if period_key in seen:
                raise ValueError(
                    "trading_windows calendar-period groups must be contiguous and ordered"
                )
            seen.add(period_key)
            current = period_key
            period_starts.append(start)
            period_ends.append(end)
            period_windows.append([])
        period_ends[-1] = end
        period_windows[-1].append((start, end))
    return (
        pd.DatetimeIndex(period_starts, tz="UTC"),
        pd.DatetimeIndex(period_ends, tz="UTC"),
        period_windows,
    )


def build_scheduled_clock_plan(
    source_starts: Any,
    source_ends: Any,
    *,
    trading_windows: pd.DataFrame,
    timeframe: Any,
    periods_per_year: float,
    observed_daily_close: bool = False,
) -> StrategyClockPlan:
    """Build an interval clock plan against a full declared calendar schedule.

    Intraday target periods are generated independently inside each trading
    window.  Daily, weekly, and monthly targets own all fine windows in their
    calendar period, so declared breaks and holidays remain distinct from
    missing source coverage.  The caller must provide a schedule covering the
    complete target periods.

    ``observed_daily_close`` is for a named session on uncalendared data: a
    Daily period then spans the bars observed inside its declared windows, as
    on the first-observed path. A day that reaches its declared end completes
    at its own last bar; a day missing its tail is known complete only once
    the next session starts, so it decides on that session's first bar (D17:
    a later session is never proof back at the earlier last bar).  The
    caller's windows are not changed.
    """
    try:
        target_timeframe = _normalize_timeframe_code(timeframe, field_name="timeframe")
    except ValueError as exc:
        raise ValueError(f"invalid target timeframe: {exc}") from exc
    if target_timeframe not in _INTRADAY_TIMEFRAME_MINUTES and target_timeframe not in {
        "1d",
        "1w",
        "1mo",
    }:
        raise ValueError(
            "calendar clock plans currently support intraday, 1d, 1w, and 1mo "
            f"timeframes; got {target_timeframe!r}"
        )

    window_starts, window_ends = _coerce_trading_windows(trading_windows)
    if target_timeframe in _INTRADAY_TIMEFRAME_MINUTES:
        period_starts, period_ends = _build_expected_intraday_grid(
            window_starts, window_ends, target_timeframe
        )
        return build_interval_clock_plan(
            source_starts,
            source_ends,
            period_starts,
            period_ends,
            target_timeframe,
            periods_per_year,
        )

    declared_ends = None
    if observed_daily_close and target_timeframe == "1d":
        trading_windows, declared_ends = _observed_daily_windows(
            source_starts, source_ends, trading_windows, window_starts, window_ends
        )
        window_starts, window_ends = _coerce_trading_windows(trading_windows)
    period_starts, period_ends, period_windows = _calendar_periods_from_trading_windows(
        trading_windows, window_starts, window_ends, target_timeframe
    )
    published_next = None
    if declared_ends is not None:
        published_next = period_ends.as_unit("ns").asi8 != declared_ends
    return build_interval_clock_plan(
        source_starts,
        source_ends,
        period_starts,
        period_ends,
        target_timeframe,
        periods_per_year,
        scheduled_period_windows=period_windows,
        published_next=published_next,
    )


def _observed_daily_windows(source_starts, source_ends, trading_windows, window_starts, window_ends):
    """Clip each declared window to the source bars wholly inside it.

    Windows without bars are dropped, so unobserved days leave the Daily axis.
    Returns the clipped windows and, per observed session in order, its
    declared end (the last declared window end of that session).
    """
    starts = pd.DatetimeIndex(source_starts).tz_convert("UTC").as_unit("ns").asi8
    ends = pd.DatetimeIndex(source_ends).tz_convert("UTC").as_unit("ns").asi8
    declared_starts = window_starts.as_unit("ns").asi8
    declared_ends = window_ends.as_unit("ns").asi8
    first = np.searchsorted(starts, declared_starts, side="left")
    stop = np.searchsorted(ends, declared_ends, side="right")
    # Keep the declared-boundary contract: a bar may not cross a window edge.
    before, after = first - 1, stop
    if len(starts) and (np.any((before >= 0) & (ends[np.maximum(before, 0)] > declared_starts)) or np.any(
        (after < len(starts)) & (starts[np.minimum(after, len(starts) - 1)] < declared_ends)
    )):
        raise ValueError("source interval straddles a scheduled window boundary")
    keep = first < stop
    session_ids = trading_windows["session_id"].to_numpy()
    observed = pd.DataFrame({
        "session_id": session_ids[keep],
        "start": pd.DatetimeIndex(starts[first[keep]], tz="UTC"),
        "end": pd.DatetimeIndex(ends[stop[keep] - 1], tz="UTC"),
    })
    session_ends = pd.Series(declared_ends).groupby(session_ids).max()
    return observed, session_ends.loc[pd.unique(session_ids[keep])].to_numpy(dtype=np.int64)


def build_scheduled_source_intervals(
    timestamps: Any,
    *,
    source_timeframe: Any,
    bar_label: Any,
    trading_windows: pd.DataFrame,
    timezone: str | None = None,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Match supplied source labels to a declared calendar's bar grid.

    ``trading_windows`` is the internal UTC schedule produced by
    ``resolve_calendar_trading_windows``.  The expected grid is built once per
    contiguous trading window; only labels actually present in ``timestamps``
    are returned.  Missing source bars therefore remain missing and cannot make
    a lunch break or an incomplete opening period look covered.
    """

    try:
        source_code = _normalize_timeframe_code(
            source_timeframe, field_name="source_timeframe"
        )
    except ValueError as exc:
        raise ValueError(f"invalid source timeframe: {exc}") from exc
    if source_code not in _INTRADAY_TIMEFRAME_MINUTES:
        raise ValueError(
            "calendar-aligned source intervals require an intraday source_timeframe; "
            f"got {source_code!r}"
        )

    label = str(bar_label).strip().lower() if bar_label is not None else ""
    if label in {"start", "open"}:
        label = "start"
    elif label in {"end", "close"}:
        label = "end"
    else:
        raise ValueError(
            "bar_label must be one of start/open or end/close; "
            f"got {bar_label!r}"
        )

    window_starts, window_ends = _coerce_trading_windows(trading_windows)
    expected_starts, expected_ends = _build_expected_intraday_grid(
        window_starts, window_ends, source_code
    )

    try:
        supplied = pd.DatetimeIndex(pd.to_datetime(timestamps, errors="raise"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("timestamps must be a valid datetime sequence") from exc
    if supplied.hasnans:
        raise ValueError("timestamps must not contain NaT")
    if supplied.tz is None:
        if timezone is None:
            raise ValueError(
                "naive source timestamps require timezone when trading_windows are timezone-aware"
            )
        try:
            supplied = supplied.tz_localize(
                timezone,
                ambiguous="raise",
                nonexistent="raise",
            )
        except Exception as exc:
            raise ValueError(
                f"could not localize naive source timestamps with timezone {timezone!r}"
            ) from exc
    supplied = supplied.tz_convert("UTC").as_unit("ns")
    supplied_ns = supplied.asi8
    if supplied.has_duplicates:
        raise ValueError("source timestamps must be unique")
    if not supplied.is_monotonic_increasing:
        raise ValueError("source timestamps must be monotonically increasing")

    expected_labels = expected_starts if label == "start" else expected_ends
    positions = expected_labels.asi8.searchsorted(supplied_ns, side="left")
    valid = positions < len(expected_labels)
    if np.any(valid):
        valid[valid] = expected_labels.asi8[positions[valid]] == supplied_ns[valid]
    if not np.all(valid):
        bad = int(np.flatnonzero(~valid)[0])
        raise ValueError(
            f"source timestamp {supplied[bad].isoformat()} is off-grid for "
            f"{source_code} {label}-labelled bars"
        )

    return expected_starts.take(positions), expected_ends.take(positions)


def _source_timestamp_index(data_or_cache: Any) -> pd.DatetimeIndex:
    if isinstance(data_or_cache, pd.DataFrame):
        raw = data_or_cache.index
    elif isinstance(data_or_cache, pd.MultiIndex):
        raw = data_or_cache
    elif isinstance(data_or_cache, pd.DatetimeIndex):
        raw = data_or_cache
    else:
        raw = getattr(data_or_cache, "all_dates", None)
        if raw is None:
            raise ValueError(
                "scheduled clock resolution requires source dates from a DataFrame/MultiIndex "
                "or cache.all_dates"
            )
    if isinstance(data_or_cache, (pd.DataFrame, pd.MultiIndex)) and isinstance(raw, pd.MultiIndex):
        level = raw.levels[0]
        if isinstance(level, pd.DatetimeIndex):
            # Keep the first-seen order, including NaT for the validation below.
            raw = level.take(pd.unique(raw.codes[0]), fill_value=pd.NaT)
        else:
            raw = raw.get_level_values(0)
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(raw, errors="raise"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("source dates must be valid timestamps") from exc
    if dates.hasnans:
        raise ValueError("source dates must not contain NaT")
    dates = dates.drop_duplicates().as_unit("ns")
    if len(dates) == 0:
        raise ValueError("scheduled clock resolution requires at least one source date")
    if not dates.is_monotonic_increasing:
        raise ValueError("source dates must be monotonically increasing")
    return dates


def _declared_calendar_timezone(calendar: str) -> str:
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
    timezone = getattr(market_calendar, "tz", None)
    if timezone is None:
        raise ValueError(f"Declared clock calendar {calendar!r} has no timezone")
    return str(timezone)


def _calendar_local_dates(
    source_dates: pd.DatetimeIndex,
    *,
    source_timezone: str | None,
    calendar_timezone: str,
) -> pd.DatetimeIndex:
    local_dates = source_dates
    if local_dates.tz is None:
        if source_timezone is None:
            raise ValueError(
                "declared-calendar clock resolution requires timezone for naive source timestamps"
            )
        try:
            local_dates = local_dates.tz_localize(
                source_timezone,
                ambiguous="raise",
                nonexistent="raise",
            )
        except Exception as exc:
            raise ValueError(
                f"could not localize naive source dates with timezone {source_timezone!r}"
            ) from exc
    try:
        return local_dates.tz_convert(calendar_timezone).tz_localize(None).normalize()
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"source dates cannot be converted to calendar timezone {calendar_timezone!r}"
        ) from exc


def _calendar_period_bounds(
    local_dates: pd.DatetimeIndex,
    timeframe: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    first = pd.Timestamp(local_dates.min())
    last = pd.Timestamp(local_dates.max())
    if timeframe == "1w":
        first = first - pd.Timedelta(days=int(first.day_of_week))
        last = last + pd.Timedelta(days=int(6 - last.day_of_week))
    elif timeframe == "1mo":
        first = first.replace(day=1)
        last = (last + pd.offsets.MonthEnd(0)).normalize()
    return first.normalize(), last.normalize()


def _filter_calendar_windows(
    trading_windows: pd.DataFrame,
    bounds: tuple[pd.Timestamp, pd.Timestamp],
) -> pd.DataFrame:
    if "session_id" not in trading_windows.columns:
        raise ValueError("calendar trading windows must contain session_id")
    start, end = bounds
    try:
        session_dates = pd.to_datetime(
            trading_windows["session_id"].astype(str),
            format="%Y%m%d",
            errors="raise",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("calendar trading windows session_id must use YYYYMMDD") from exc
    mask = (session_dates >= start) & (session_dates <= end)
    return trading_windows.loc[mask].reset_index(drop=True)


def _coalesce_calendar_sessions(trading_windows: pd.DataFrame) -> pd.DataFrame:
    """Collapse scheduled windows to one outer interval per session.

    A supplied daily bar is already an aggregate for its full session.  It
    must therefore cover a lunch/interruption as closed time instead of being
    treated as an intraday interval that crosses that window boundary.
    """
    window_starts, window_ends = _coerce_trading_windows(trading_windows)
    if "session_id" not in trading_windows.columns:
        raise ValueError("trading_windows must contain session_id")
    rows: list[tuple[int, pd.Timestamp, pd.Timestamp]] = []
    positions: dict[int, int] = {}
    for raw_session, start, end in zip(
        trading_windows["session_id"], window_starts, window_ends, strict=True
    ):
        session = int(raw_session)
        position = positions.get(session)
        if position is None:
            positions[session] = len(rows)
            rows.append((session, pd.Timestamp(start), pd.Timestamp(end)))
        else:
            prior_session, prior_start, _prior_end = rows[position]
            rows[position] = (prior_session, prior_start, pd.Timestamp(end))
    return pd.DataFrame(rows, columns=["session_id", "start", "end"]).astype(
        {"session_id": "int32", "start": "datetime64[ns, UTC]", "end": "datetime64[ns, UTC]"}
    )


def _daily_source_label_dates(source_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return nominal source dates without shifting aware date labels.

    Daily providers commonly stamp a bar at UTC midnight.  Converting that
    timestamp to an exchange timezone would move it to the prior local date;
    daily source labels are therefore interpreted by their written date.
    """
    labels = _coerce_clock_timestamps(source_dates, field_name="daily source timestamps")
    if labels.tz is not None:
        labels = labels.tz_localize(None)
    labels = labels.normalize()
    if labels.has_duplicates:
        raise ValueError("daily source timestamps must identify unique session dates")
    return labels


def _daily_source_intervals(
    source_dates: pd.DatetimeIndex,
    *,
    daily_windows: pd.DataFrame,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Represent each supplied daily aggregate by its full scheduled session."""
    labels = _daily_source_label_dates(source_dates)
    try:
        session_dates = pd.to_datetime(
            daily_windows["session_id"].astype(str),
            format="%Y%m%d",
            errors="raise",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("calendar trading windows session_id must use YYYYMMDD") from exc
    by_date: dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp]] = {
        pd.Timestamp(date): (pd.Timestamp(start), pd.Timestamp(end))
        for date, start, end in zip(
            session_dates,
            daily_windows["start"],
            daily_windows["end"],
            strict=True,
        )
    }
    missing = [date for date in labels if date not in by_date]
    if missing:
        raise ValueError(
            f"daily source date {missing[0].date()} is not a declared calendar session"
        )
    intervals = [by_date[date] for date in labels]
    return (
        pd.DatetimeIndex([start for start, _end in intervals]),
        pd.DatetimeIndex([end for _start, end in intervals]),
    )


def _source_labels_utc(
    labels: pd.DatetimeIndex,
    *,
    timezone: str | None,
) -> pd.DatetimeIndex:
    """Normalize source labels for schedule ownership checks."""
    labels = _coerce_clock_timestamps(labels, field_name="source timestamps")
    if labels.tz is None:
        if timezone is None:
            raise ValueError(
                "naive source timestamps require timezone for calendar session ownership"
            )
        try:
            labels = labels.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
        except Exception as exc:
            raise ValueError(
                f"could not localize source timestamps with timezone {timezone!r}"
            ) from exc
    return labels.tz_convert("UTC").as_unit("ns")


def _session_ids_for_source_labels(
    labels: pd.DatetimeIndex,
    *,
    trading_windows: pd.DataFrame,
    bar_label: str,
    timezone: str | None,
) -> np.ndarray:
    """Find each supplied source label's declared calendar session."""
    window_starts, window_ends = _coerce_trading_windows(trading_windows)
    source_labels = _source_labels_utc(labels, timezone=timezone)
    if bar_label == "start":
        positions = np.searchsorted(window_starts.asi8, source_labels.asi8, side="right") - 1
        valid = positions >= 0
        valid[valid] &= source_labels.asi8[valid] < window_ends.asi8[positions[valid]]
    else:
        positions = np.searchsorted(window_ends.asi8, source_labels.asi8, side="left")
        valid = positions < len(window_ends)
        valid[valid] &= source_labels.asi8[valid] > window_starts.asi8[positions[valid]]
    if np.any(valid):
        if bar_label == "start":
            valid[valid] &= source_labels.asi8[valid] >= window_starts.asi8[positions[valid]]
        else:
            valid[valid] &= source_labels.asi8[valid] <= window_ends.asi8[positions[valid]]
    if not np.all(valid):
        bad = int(np.flatnonzero(~valid)[0])
        raise ValueError(
            f"source timestamp {source_labels[bad].isoformat()} is outside declared "
            "calendar trading windows"
        )
    session_ids = trading_windows["session_id"].to_numpy()
    return session_ids[positions]


def _periods_per_year_for_target(
    target_timeframe: str,
    options: Mapping[str, Any],
    trading_windows: pd.DataFrame,
    *,
    allow_bars_per_session: bool = True,
) -> float:
    raw_days = options.get("trading_days_per_year", 252)
    try:
        trading_days = float(raw_days)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("options['trading_days_per_year'] must be positive") from exc
    if not np.isfinite(trading_days) or trading_days <= 0:
        raise ValueError("options['trading_days_per_year'] must be positive")
    if target_timeframe == "1d":
        return trading_days
    if target_timeframe == "1w":
        return 52.0
    if target_timeframe == "1mo":
        return 12.0
    explicit_bars = options.get("bars_per_session") if allow_bars_per_session else None
    if explicit_bars not in (None, ""):
        try:
            bars = float(explicit_bars)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("options['bars_per_session'] must be positive") from exc
        if not np.isfinite(bars) or bars <= 0:
            raise ValueError("options['bars_per_session'] must be positive")
        return trading_days * bars
    if len(trading_windows) == 0:
        return trading_days
    window_starts, window_ends = _coerce_trading_windows(trading_windows)
    duration = pd.Timedelta(minutes=_INTRADAY_TIMEFRAME_MINUTES[target_timeframe])
    counts_by_session: dict[Any, int] = {}
    for session_id, start, end in zip(
        trading_windows["session_id"], window_starts, window_ends, strict=True
    ):
        count = len(pd.date_range(start, end, freq=duration, inclusive="left"))
        counts_by_session[session_id] = counts_by_session.get(session_id, 0) + count
    # Use the largest observed session count so half-days do not understate
    # the annualization basis when a regular session is present.
    return trading_days * float(max(counts_by_session.values(), default=1))


def _resolve_declared_daily_source_clocks(
    source_dates: pd.DatetimeIndex,
    *,
    metadata: SourceClockMetadata,
    options: Mapping[str, Any],
    strategy_timeframes: tuple[str, ...],
) -> ScheduledClockContext:
    """Resolve calendar periods from authoritative full-session daily bars."""
    target_timeframes = tuple(dict.fromkeys((metadata.test_timeframe,) + strategy_timeframes))
    unsupported = [
        timeframe for timeframe in target_timeframes
        if timeframe not in {"1d", "1w", "1mo"}
    ]
    if unsupported:
        raise ValueError(
            "daily source clocks require daily, weekly, or monthly targets; "
            f"intraday target(s) cannot be derived from daily source: {', '.join(unsupported)}"
        )

    calendar_timezone = _declared_calendar_timezone(metadata.calendar)
    label_dates = _daily_source_label_dates(source_dates)
    target_bounds = {
        timeframe: _calendar_period_bounds(label_dates, timeframe)
        for timeframe in target_timeframes
    }
    first_month = pd.Timestamp(label_dates.min()).replace(day=1).normalize()
    next_month = (
        pd.Timestamp(label_dates.max()).replace(day=1) + pd.offsets.MonthBegin(1)
    ).normalize()
    query_start = min(
        min(start for start, _ in target_bounds.values()), first_month
    ) - pd.Timedelta(days=7)
    query_end = max(
        max(end for _, end in target_bounds.values()),
        next_month + pd.Timedelta(days=7),
    )
    trading_windows = resolve_calendar_trading_windows(
        metadata.calendar,
        query_start.date(),
        query_end.date(),
    )
    daily_windows = _coalesce_calendar_sessions(trading_windows)
    source_starts, source_ends = _daily_source_intervals(
        source_dates,
        daily_windows=daily_windows,
    )
    plans_by_timeframe: dict[str, StrategyClockPlan] = {}
    for timeframe in target_timeframes:
        plan_windows = _filter_calendar_windows(daily_windows, target_bounds[timeframe])
        plans_by_timeframe[timeframe] = build_scheduled_clock_plan(
            source_starts,
            source_ends,
            trading_windows=plan_windows,
            timeframe=timeframe,
            periods_per_year=_periods_per_year_for_target(
                timeframe,
                options,
                trading_windows,
                allow_bars_per_session=timeframe == metadata.test_timeframe,
            ),
        )

    daily_metadata = replace(
        metadata,
        provenance=metadata.provenance + ("clock_schedule:calendar_daily_source",),
    )
    return ScheduledClockContext(
        metadata=daily_metadata,
        source_starts=source_starts,
        source_ends=source_ends,
        trading_windows=trading_windows,
        calendar_timezone=calendar_timezone,
        test_plan=plans_by_timeframe[metadata.test_timeframe],
        strategy_plans=tuple(plans_by_timeframe[timeframe] for timeframe in strategy_timeframes),
    )


def _first_observed_source_intervals(
    source_dates: pd.DatetimeIndex,
    *,
    source_timeframe: str,
    bar_label: str,
    timezone: str | None,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, str | None]:
    """Resolve fixed source intervals while retaining an uncalendared wall clock."""
    duration_minutes = _INTRADAY_TIMEFRAME_MINUTES.get(source_timeframe)
    if duration_minutes is None:
        raise ValueError(
            "first-observed clocks currently require an intraday source timeframe; "
            f"got {source_timeframe!r}"
        )
    labels = source_dates
    if labels.tz is None and timezone is not None:
        try:
            labels = labels.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
        except Exception as exc:
            raise ValueError(
                f"could not localize naive source timestamps with timezone {timezone!r}"
            ) from exc
    elif labels.tz is not None and timezone is not None:
        try:
            labels = labels.tz_convert(timezone)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"source timestamps cannot be converted to timezone {timezone!r}"
            ) from exc
    duration = pd.Timedelta(minutes=duration_minutes)
    if bar_label == "start":
        starts = labels
        ends = labels + duration
    else:
        ends = labels
        days, gaps = (labels - pd.Timedelta(1, "ns")).normalize(), np.diff(labels.as_unit("ns").asi8)
        same_day = np.asarray(days[1:] == days[:-1])
        last = np.r_[~same_day[1:], True][:len(gaps)]
        close = np.flatnonzero(same_day & ~last & (gaps > 0) & (gaps < duration.value))
        if close.size:
            one, two = labels[close[0]], labels[close[0] + 1]
            raise ValueError(f"the bars that end at {one:%H:%M} and {two:%H:%M} on {two:%Y-%m-%d} are closer together than "
                             f"{source_timeframe}, the size of the bars; only the last bar of a day may be shorter. Say the size that they "
                             "have (BarSize in Import, timeframe in Python)")
        # The last bar of a day may be shorter (15:30 to 16:00): it starts a whole number of bars after the one before it ended.
        length = np.where(same_day & last & (gaps > 0) & (gaps % duration.value != 0), gaps % duration.value, duration.value)
        starts = (labels - pd.to_timedelta(np.r_[duration.value, length][:len(labels)], unit="ns")).as_unit(labels.unit)
    _validate_clock_intervals(starts, ends, field_name="source")
    wall_timezone = str(labels.tz) if labels.tz is not None else None
    return starts, ends, wall_timezone


def _first_observed_windows(
    source_starts: pd.DatetimeIndex,
    source_ends: pd.DatetimeIndex,
    *,
    session_boundary_time: str | None,
) -> pd.DataFrame:
    """Group observed intervals without treating gaps as scheduled closures."""
    # End timestamps own the session, with an exact boundary closing the
    # previous session. Keep a source bar crossing midnight whole.
    session_ids = compute_session_ids(
        source_ends - pd.Timedelta(nanoseconds=1),
        session_boundary_time=session_boundary_time,
    )
    starts = np.flatnonzero(np.r_[True, session_ids[1:] != session_ids[:-1]])
    ends = np.r_[starts[1:], len(session_ids)]
    rows = [
        (int(session_ids[start]), source_starts[start], source_ends[end - 1], int(end - start))
        for start, end in zip(starts, ends, strict=True)
    ]
    return pd.DataFrame(rows, columns=["session_id", "start", "end", "bars"])


# Provenance tag: some observed session meets no declared session end, so its
# coarse period publishes its completion on the next period's first bar.
NEXT_SESSION_COMPLETION = "clock_completion:next_session"


def next_session_completion_clocks(context: Any, options: Mapping[str, Any]) -> list[str]:
    """Daily/Weekly/Monthly clocks of a run that publish completion on the next session."""
    if context is None or NEXT_SESSION_COMPLETION not in context.metadata.provenance:
        return []
    names = {"1d": "Daily", "1w": "Weekly", "1mo": "Monthly"}
    sizes = {plan.bar_size for plan in (context.test_plan, *context.strategy_plans)
             if plan is not None and "completion_published_next_period" in plan.diagnostics}
    for item in dict(options.get("data_definitions") or {}).values():
        if isinstance(item, Mapping) and not item.get("session") and item.get("bar_size"):
            try:
                sizes.add(_normalize_timeframe_code(str(item["bar_size"]), field_name="Data BarSize"))
            except ValueError:
                continue
    return [names[size] for size in ("1d", "1w", "1mo") if size in sizes]


def _first_observed_session_bars(metadata: SourceClockMetadata, options: Mapping[str, Any]) -> int | None:
    """Declared source bars per session: bars_per_session (on the test clock) or the market default."""
    source_minutes = _INTRADAY_TIMEFRAME_MINUTES[metadata.source_timeframe]
    explicit = options.get("bars_per_session")
    if explicit not in (None, "") and metadata.test_timeframe in _INTRADAY_TIMEFRAME_MINUTES:
        return max(1, int(round(
            int(explicit) * _INTRADAY_TIMEFRAME_MINUTES[metadata.test_timeframe] / source_minutes
        )))
    try:
        config = make_timeframe_config(
            timeframe=metadata.source_timeframe,
            market=str(options.get("market", "equity") or "equity"),
            strict=True,
        )
    except ValueError:
        return None
    return int(config.bars_per_session)


def _first_observed_sessions_complete(
    observed_windows: pd.DataFrame, session_boundary_time: str | None, session_bars: int | None
) -> np.ndarray:
    """Whether each observed session is known complete at its own last bar.

    Known only from a declaration: the session reached its logical day boundary,
    or holds the declared number of source bars. A later session existing is not
    proof (it is future data), so a session missing its tail stays incomplete.
    """
    if observed_windows.empty:
        return np.zeros(0, dtype=bool)
    ends = pd.DatetimeIndex(observed_windows["end"])
    days = pd.to_datetime(observed_windows["session_id"].astype(str), format="%Y%m%d")
    next_days = pd.DatetimeIndex(days) + pd.Timedelta(days=1)
    minutes = parse_session_boundary_minutes(session_boundary_time)
    if ends.tz is not None:
        boundary = session_start_instants(next_days, minutes, ends.tz)
    else:
        boundary = next_days + pd.Timedelta(minutes=minutes)
    complete = np.asarray(ends == boundary, dtype=bool)
    if session_bars is not None:
        complete |= observed_windows["bars"].to_numpy() == session_bars
    return complete


def _scheduled_last_sessions(session_ids: np.ndarray, timeframe: str, market: str) -> np.ndarray:
    """Whether each session is the last one of its week or month on the weekday schedule.

    Monday to Friday (every day for crypto), as the calendar values without a
    calendar: a week whose Friday is missing is not known to have ended on Thursday.
    """
    days = pd.to_datetime(pd.Series(session_ids).astype(str), format="%Y%m%d").to_numpy().astype("datetime64[D]")
    if str(market or "").strip().lower() == "crypto":
        following = days + np.timedelta64(1, "D")
    else:
        following = np.busday_offset(days, 1, roll="backward")
    days, following = pd.DatetimeIndex(days), pd.DatetimeIndex(following)
    if timeframe == "1w":
        iso, next_iso = days.isocalendar(), following.isocalendar()
        return ((iso.week.to_numpy() != next_iso.week.to_numpy())
                | (iso.year.to_numpy() != next_iso.year.to_numpy()))
    return (days.month.to_numpy() != following.month.to_numpy()) | (days.year.to_numpy() != following.year.to_numpy())


def _windows_around_breaks(
    source_starts: pd.DatetimeIndex, source_ends: pd.DatetimeIndex, observed_windows: pd.DataFrame,
) -> list[list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Each observed session as the windows it trades in: cut at hours without bars that no earlier session had bars in
    (a lunch break). Where an earlier session had one, the hole is missing data and stays inside its window, so the
    session is incomplete; so is a hole in the first session, which has none before it to tell. Only earlier sessions count: a later one
    never changes how this one completes."""
    first = np.searchsorted(source_starts.asi8, pd.DatetimeIndex(observed_windows["start"]).as_unit(source_starts.unit).asi8)
    session = np.searchsorted(first, np.arange(len(source_starts)), side="right") - 1
    minute = np.asarray(source_starts.hour * 60 + source_starts.minute)
    seen_since = np.full(2 * 1440, len(first))  # by minute of the day, twice for a gap over midnight: the first session with a bar
    np.minimum.at(seen_since, minute, session)
    seen_since[1440:] = seen_since[:1440]
    windows = [[(start, end)] for start, end in zip(observed_windows["start"], observed_windows["end"], strict=True)]
    gaps = np.flatnonzero((source_starts[1:] != source_ends[:-1]) & (session[1:] == session[:-1])) + 1
    begins = np.asarray(source_ends.hour * 60 + source_ends.minute)[gaps - 1]
    stops = begins + (source_starts[gaps] - source_ends[gaps - 1]) // pd.Timedelta(minutes=1)
    for row, begin, stop in zip(gaps.tolist(), begins.tolist(), stops.tolist(), strict=True):
        if session[row] > 0 and seen_since[begin:stop].min(initial=len(first)) >= session[row]:
            parts = windows[session[row]]
            start, end = parts.pop()
            parts += [(start, source_ends[row - 1]), (source_starts[row], end)]
    return windows


def _periods_per_year_for_first_observed(
    target_timeframe: str,
    options: Mapping[str, Any],
    *,
    allow_bars_per_session: bool,
) -> float:
    if target_timeframe == "1w":
        return 52.0
    if target_timeframe == "1mo":
        return 12.0
    raw_bars = options.get("bars_per_session") if allow_bars_per_session else None
    config = make_timeframe_config(
        timeframe=target_timeframe,
        trading_days_per_year=int(options.get("trading_days_per_year", 252)),
        market=str(options.get("market", "equity") or "equity"),
        bars_per_session=raw_bars if raw_bars not in (None, "") else None,
        strict=True,
    )
    return float(config.periods_per_year)


def _build_first_observed_clock_plan(
    source_starts: pd.DatetimeIndex,
    source_ends: pd.DatetimeIndex,
    observed_windows: pd.DataFrame,
    *,
    timeframe: str,
    periods_per_year: float,
    session_boundary_time: str | None = None,
    session_bars: int | None = None,
    market: str = "equity",
) -> StrategyClockPlan:
    """Build periods anchored to observed sessions without calendar padding.

    Each session on its own: it is known complete at its own last bar only from
    a declaration (it reaches the session boundary or holds the declared bars
    per session). A session that does not meet it (no declaration describes
    it, or it misses its tail) is known complete only when it becomes
    observable: a Daily, Weekly or Monthly period's completion is then published
    on the next period's first bar (one bar later than RealTest, which decides
    at the last bar because the next session exists). A later session is never
    proof back at the earlier last bar, and later sessions never change how an
    earlier one completes.
    """
    session_complete = _first_observed_sessions_complete(
        observed_windows, session_boundary_time, session_bars
    )
    published_next = None
    session_windows = _windows_around_breaks(source_starts, source_ends, observed_windows) if timeframe in {"1d", "1w", "1mo"} else []
    if timeframe == "1d":
        period_starts = pd.DatetimeIndex(observed_windows["start"])
        period_ends = pd.DatetimeIndex(observed_windows["end"])
        completion_proven = np.ones(len(period_starts), dtype=bool)
        published_next = ~session_complete
        period_windows = session_windows
    elif timeframe in {"1w", "1mo"}:
        session_dates = pd.DatetimeIndex(
            pd.to_datetime(
                observed_windows["session_id"].astype(str),
                format="%Y%m%d",
                errors="raise",
            )
        )
        legacy_size = "weekly" if timeframe == "1w" else "monthly"
        legacy_plan = build_strategy_clock_plan(session_dates, legacy_size)
        period_index = np.asarray(legacy_plan.higher_timeframe_row_index)
        period_starts: list[pd.Timestamp] = []
        period_ends: list[pd.Timestamp] = []
        period_windows: list[list[tuple[pd.Timestamp, pd.Timestamp]]] = []
        for period in range(len(legacy_plan.period_identity)):
            rows = np.flatnonzero(period_index == period)
            first, last = int(rows[0]), int(rows[-1])
            period_starts.append(pd.Timestamp(observed_windows.iloc[first]["start"]))
            period_ends.append(pd.Timestamp(observed_windows.iloc[last]["end"]))
            period_windows.append([window for row in rows for window in session_windows[row]])
        completion_proven = np.ones(len(period_starts), dtype=bool)
        if len(completion_proven) and legacy_plan.leading_incomplete:
            completion_proven[0] = False
        last_sessions = np.asarray([int(np.flatnonzero(period_index == period)[-1])
                                    for period in range(len(period_starts))], dtype=np.int64)
        # A period ends at its last bar only when its last observed session is known
        # complete there and is the schedule's last one; otherwise (a missing Friday,
        # a Friday missing its tail) it is known to have ended when the next period starts.
        published_next = ~(session_complete[last_sessions] & _scheduled_last_sessions(
            observed_windows["session_id"].to_numpy()[last_sessions], timeframe, market
        ))
        if len(completion_proven):
            completion_proven[-1] = False
    else:
        duration = pd.Timedelta(minutes=_INTRADAY_TIMEFRAME_MINUTES[timeframe])
        starts: list[pd.Timestamp] = []
        ends: list[pd.Timestamp] = []
        for session_index, (session_start, session_end) in enumerate(
            zip(observed_windows["start"], observed_windows["end"], strict=True)
        ):
            session_start = pd.Timestamp(session_start)
            session_end = pd.Timestamp(session_end)
            elapsed = session_end - session_start
            count = max(1, int(np.ceil(elapsed / duration)))
            for period_index in range(count):
                start = session_start + period_index * duration
                end = start + duration
                if session_complete[session_index] and period_index == count - 1:
                    end = min(end, session_end)
                starts.append(start)
                ends.append(end)
        period_starts = pd.DatetimeIndex(starts)
        period_ends = pd.DatetimeIndex(ends)
        completion_proven = np.ones(len(period_starts), dtype=bool)
        period_windows = None
    return build_interval_clock_plan(
        source_starts,
        source_ends,
        period_starts,
        period_ends,
        timeframe,
        periods_per_year,
        scheduled_period_windows=period_windows,
        completion_proven=completion_proven,
        published_next=published_next,
    )


def _resolve_first_observed_clocks(
    source_dates: pd.DatetimeIndex,
    *,
    metadata: SourceClockMetadata,
    options: Mapping[str, Any],
    strategy_timeframes: tuple[str, ...],
) -> ScheduledClockContext:
    target_timeframes = tuple(dict.fromkeys((metadata.test_timeframe,) + strategy_timeframes))
    unsupported = [
        timeframe for timeframe in target_timeframes
        if timeframe not in {"1d", "1w", "1mo"}
        and timeframe not in _INTRADAY_TIMEFRAME_MINUTES
    ]
    if unsupported:
        raise ValueError(
            "first-observed clocks currently support intraday, 1d, 1w, and 1mo targets; "
            f"unsupported target timeframe(s): {', '.join(unsupported)}"
        )
    source_starts, source_ends, wall_timezone = _first_observed_source_intervals(
        source_dates,
        source_timeframe=metadata.source_timeframe,
        bar_label=metadata.bar_label,
        timezone=metadata.timezone,
    )
    observed_windows = _first_observed_windows(
        source_starts,
        source_ends,
        session_boundary_time=metadata.session_boundary_time,
    )
    plans: dict[str, StrategyClockPlan] = {}
    session_bars = _first_observed_session_bars(metadata, options)
    for timeframe in target_timeframes:
        plans[timeframe] = _build_first_observed_clock_plan(
            source_starts,
            source_ends,
            observed_windows,
            timeframe=timeframe,
            session_boundary_time=metadata.session_boundary_time,
            session_bars=session_bars,
            market=str(options.get("market", "equity") or "equity"),
            periods_per_year=_periods_per_year_for_first_observed(
                timeframe,
                options,
                allow_bars_per_session=timeframe == metadata.test_timeframe,
            ),
        )
    provenance = ("clock_schedule:first_observed",)
    # A session before the last that meets no declaration publishes its day late.
    if not _first_observed_sessions_complete(
        observed_windows, metadata.session_boundary_time, session_bars
    )[:-1].all():
        provenance += (NEXT_SESSION_COMPLETION,)
    observed_metadata = replace(metadata, provenance=metadata.provenance + provenance)
    return ScheduledClockContext(
        metadata=observed_metadata,
        source_starts=source_starts,
        source_ends=source_ends,
        trading_windows=observed_windows,
        calendar_timezone=wall_timezone,
        test_plan=plans[metadata.test_timeframe],
        strategy_plans=tuple(plans[timeframe] for timeframe in strategy_timeframes),
    )


def resolve_scheduled_clocks(
    data_or_cache: Any,
    *,
    options: Mapping[str, Any] | None,
    strategies: Sequence[Any],
) -> ScheduledClockContext | None:
    """Resolve source intervals and calendar-backed test/strategy clock plans."""
    strategy_list = list(strategies or ())
    metadata = resolve_source_clock_metadata(
        data_or_cache,
        options=options,
        strategies=strategy_list,
    )
    if metadata is None:
        return None
    opts = dict(options or {})
    source_dates = _source_timestamp_index(data_or_cache)
    strategy_timeframes = tuple(
        resolve_strategy_timeframe(
            getattr(strategy, "bar_size", None),
            getattr(strategy, "decision_timeframe", None),
            base_timeframe=metadata.test_timeframe,
        )
        for strategy in strategy_list
    )
    if not metadata.calendar and metadata.timezone is None and _uses_named_session(strategy_list, opts):
        # Named session windows live on a UTC axis; a naive uncalendared source
        # has no zone, so its wall clock is read as UTC (no DST, same instants).
        metadata = replace(metadata, timezone="UTC")
    if not metadata.calendar:
        context = _resolve_first_observed_clocks(
            source_dates,
            metadata=metadata,
            options=opts,
            strategy_timeframes=strategy_timeframes,
        )
        return _apply_named_strategy_windows(context, data_or_cache, strategy_list, opts)

    if metadata.source_timeframe == "1d":
        context = _resolve_declared_daily_source_clocks(
            source_dates,
            metadata=metadata,
            options=opts,
            strategy_timeframes=strategy_timeframes,
        )

        return _apply_named_strategy_windows(context, data_or_cache, strategy_list, opts)

    calendar_timezone = _declared_calendar_timezone(metadata.calendar)
    local_dates = _calendar_local_dates(
        source_dates,
        source_timezone=metadata.timezone,
        calendar_timezone=calendar_timezone,
    )

    target_timeframes = tuple(dict.fromkeys((metadata.test_timeframe,) + strategy_timeframes))
    initial_target_bounds = {
        timeframe: _calendar_period_bounds(local_dates, timeframe)
        for timeframe in target_timeframes
    }
    # Include a modest lookbehind/lookahead so an overnight source bar is
    # owned by the following calendar session, and so the final supplied
    # session can be compared with the next scheduled session for end flags.
    first_month = pd.Timestamp(local_dates.min()).replace(day=1).normalize()
    next_month = (pd.Timestamp(local_dates.max()).replace(day=1) + pd.offsets.MonthBegin(1)).normalize()
    query_start = min(
        min(start for start, _ in initial_target_bounds.values()), first_month
    ) - pd.Timedelta(days=7)
    query_end = max(
        max(end for _, end in initial_target_bounds.values()),
        next_month + pd.Timedelta(days=7),
    )
    trading_windows = resolve_calendar_trading_windows(
        metadata.calendar,
        query_start.date(),
        query_end.date(),
    )

    source_session_ids = _session_ids_for_source_labels(
        source_dates,
        trading_windows=trading_windows,
        bar_label=metadata.bar_label,
        timezone=metadata.timezone,
    )
    try:
        owning_dates = pd.DatetimeIndex(
            pd.to_datetime(source_session_ids.astype(str), format="%Y%m%d", errors="raise")
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("calendar trading windows session_id must use YYYYMMDD") from exc
    target_bounds = {
        timeframe: _calendar_period_bounds(owning_dates, timeframe)
        for timeframe in target_timeframes
    }
    # A source bar at a month/week boundary can move the owning period beyond
    # the raw local-date period. Expand the direct schedule query to cover the
    # actual owning periods before constructing any plans.
    required_start = min(start for start, _ in target_bounds.values()) - pd.Timedelta(days=7)
    required_end = max(end for _, end in target_bounds.values()) + pd.Timedelta(days=7)
    if required_start < query_start or required_end > query_end:
        query_start = min(query_start, required_start)
        query_end = max(query_end, required_end)
        trading_windows = resolve_calendar_trading_windows(
            metadata.calendar,
            query_start.date(),
            query_end.date(),
        )

    source_starts, source_ends = build_scheduled_source_intervals(
        source_dates,
        source_timeframe=metadata.source_timeframe,
        bar_label=metadata.bar_label,
        trading_windows=trading_windows,
        timezone=metadata.timezone,
    )

    plans_by_timeframe: dict[str, StrategyClockPlan] = {}
    for timeframe in target_timeframes:
        plan_windows = _filter_calendar_windows(trading_windows, target_bounds[timeframe])
        plans_by_timeframe[timeframe] = build_scheduled_clock_plan(
            source_starts,
            source_ends,
            trading_windows=plan_windows,
            timeframe=timeframe,
            periods_per_year=_periods_per_year_for_target(
                timeframe,
                opts,
                trading_windows,
                allow_bars_per_session=timeframe == metadata.test_timeframe,
            ),
        )

    context = ScheduledClockContext(
        metadata=metadata,
        source_starts=source_starts,
        source_ends=source_ends,
        trading_windows=trading_windows,
        calendar_timezone=calendar_timezone,
        test_plan=plans_by_timeframe[metadata.test_timeframe],
        strategy_plans=tuple(plans_by_timeframe[timeframe] for timeframe in strategy_timeframes),
    )

    return _apply_named_strategy_windows(context, data_or_cache, strategy_list, opts)


def _whole_day_session(definition: Any) -> bool:
    """One 0:00-24:00 window every day for every symbol."""
    from photontest.realtest_source_models import parse_named_session

    try:
        windows = parse_named_session(definition)
    except (TypeError, ValueError):
        return False
    return len(windows) == 1 and all(w.symbol is None and w.list_name is None and w.weekdays is None
                                     and w.start_minute == 0 and w.end_minute in (0, 1440) for w in windows)


def drop_whole_day_sessions(strategies: list[Any], options: dict[str, Any], data_or_cache: Any) -> list[Any]:
    """Remove a whole-day named Session (0:00 - 24:00) on start-labelled, uncalendared UTC intraday bars.

    Its days are the source's UTC calendar days, so the plain clocks build the same periods (a stock book's daily + 1h
    book trades identically with and without it on the Python engine). Expanding it per symbol costs minutes
    on a large panel, and the Rust core then needs no named clock. ``options`` loses the definitions no
    strategy or Data item uses any more.
    """
    definitions = {str(k).casefold(): v for k, v in dict(options.get("sessions") or {}).items()}
    whole = {name for name, value in definitions.items() if _whole_day_session(value)}
    if not whole:
        return strategies
    try:
        metadata = resolve_source_clock_metadata(data_or_cache, options=options, strategies=strategies)
    except (TypeError, ValueError):
        return strategies
    if (metadata is None or metadata.calendar or metadata.timezone not in (None, "UTC")
            or metadata.bar_label != "start" or metadata.session_boundary_time
            or metadata.source_timeframe not in _INTRADAY_TIMEFRAME_MINUTES):
        return strategies
    # Keep it when a formula reads a session flag (declared schedule) or, without a coarser strategy clock (whose
    # scheduled context keeps bar-end calendar values), a calendar value.
    names = formula_words(strategies, options)
    if names & {"endofday", "endofweek", "endofmonth", "endofquarter", "endofyear", "barsleft", "datebars",
                "sessionbarnum", "sessionopen", "sessionhigh", "sessionlow", "sessionvwap",
                "tradingdaysleftinmonth"}:
        return strategies
    coarser = any(getattr(st, "decision_timeframe", None)
                  or str(getattr(st, "bar_size", "") or "").lower() in {"weekly", "1w", "monthly", "1mo"}
                  for st in strategies)
    if not coarser and names & {"hour", "minute", "time", "bartime", "date", "bardate", "day", "dayofweek", "month",
                                "year", "datemonth", "dateyear", "dateday"}:
        return strategies
    out = []
    for strategy in strategies:
        if str(getattr(strategy, "session", None) or "").casefold() in whole:
            strategy = copy.copy(strategy)
            strategy.session = None
        out.append(strategy)
    data = options.get("data_definitions")
    if isinstance(data, Mapping):
        options["data_definitions"] = {
            key: ({k: v for k, v in item.items() if k != "session"}
                  if isinstance(item, Mapping) and str(item.get("session") or "").casefold() in whole else item)
            for key, item in data.items()}
    used = {str(getattr(st, "session", None) or "").casefold() for st in out}
    used |= {str(item.get("session") or "").casefold() for item in (options.get("data_definitions") or {}).values()
             if isinstance(item, Mapping)}
    remaining = {k: v for k, v in dict(options.get("sessions") or {}).items() if str(k).casefold() in used}
    if remaining:
        options["sessions"] = remaining
    else:
        options.pop("sessions", None)
    return out


def resolve_named_symbol_windows(context, symbols, name, options):
    """Resolve a common named calculation view without changing source data."""
    from photontest.bar_context import expand_named_session_windows
    from photontest.realtest_source_models import parse_named_session

    definitions = {str(key).casefold(): value for key, value in dict(options.get("sessions") or {}).items()}
    if len(definitions) != len(options.get("sessions") or {}):
        raise ValueError("Session names must be unique ignoring case")
    if str(name).casefold() not in definitions:
        raise ValueError(f"unknown Session {name!r}")
    parsed = parse_named_session(definitions[str(name).casefold()])

    def expand(symbol):
        def windows(start, end):
            return expand_named_session_windows(
                parsed, start, end, timezone=context.calendar_timezone, symbol=str(symbol),
                include_lists=options.get("include_lists"),
                calendar_windows=context.trading_windows if context.metadata.calendar else None,
            )

        last = context.source_ends.max()
        view = windows(context.source_starts.min(), last)
        # The schedule only (never prices) past the last bar, into the next month: month counters
        # (build_scheduled_bar_context) then do not depend on how far the data runs.
        try:
            tail = windows(last + pd.Timedelta(days=1), last + pd.Timedelta(days=62))
        except ValueError:  # a later window falls in a DST gap: no tail, the counter is unknown at the data end
            return view
        # A tuple, as pandas compares attrs when it concatenates frames.
        view.attrs["schedule_session_ids"] = tuple(int(session) for session in np.union1d(
            view["session_id"].to_numpy(dtype=np.int64), tail["session_id"].to_numpy(dtype=np.int64)))
        return view

    if symbols and not any(w.symbol is not None or w.list_name is not None for w in parsed):
        # Without symbol or list rows every symbol gets the same windows: expand them once.
        shared = expand(symbols[0])
        views = [shared.copy() for _ in symbols]
    else:
        views = [expand(symbol) for symbol in symbols]
    if not views:
        raise ValueError("named Session requires at least one symbol")
    return tuple(views)


def _apply_named_strategy_windows(context, data_or_cache, strategies, options):
    if not any(getattr(strategy, "session", None) for strategy in strategies):
        return context
    if context.metadata.source_timeframe not in _INTRADAY_TIMEFRAME_MINUTES:
        raise ValueError("named Session requires intraday source bars")
    if isinstance(data_or_cache, pd.DataFrame):
        symbols = list(data_or_cache.index.get_level_values(1).unique())
    else:
        symbols = list(data_or_cache.symbols)
    plans, windows_by_strategy, symbol_plans, symbol_windows = [], [], [], []
    for strategy, existing_plan in zip(strategies, context.strategy_plans):
        name = getattr(strategy, "session", None)
        if not name:
            plans.append(existing_plan)
            windows_by_strategy.append(context.trading_windows)
            symbol_plans.append(None)
            symbol_windows.append(None)
            continue
        if existing_plan.bar_size not in _INTRADAY_TIMEFRAME_MINUTES and not existing_plan.is_daily:
            raise ValueError("named Session requires an intraday or Daily strategy clock")
        views = resolve_named_symbol_windows(context, symbols, name, options)
        distinct = {}
        resolved = []
        for windows in views:
            key = pd.util.hash_pandas_object(windows, index=False).values.tobytes()
            if key not in distinct:
                distinct[key] = build_scheduled_clock_plan(
                    context.source_starts, context.source_ends, trading_windows=windows,
                    timeframe=existing_plan.bar_size,
                    periods_per_year=_periods_per_year_for_target(existing_plan.bar_size, options, windows),
                    observed_daily_close=not context.metadata.calendar,
                )
            resolved.append(distinct[key])
        plans.append(resolved[0])
        windows_by_strategy.append(views[0])
        symbol_plans.append(tuple(resolved) if len(distinct) > 1 else None)
        symbol_windows.append(views if len(distinct) > 1 else None)
    return replace(context, strategy_plans=tuple(plans), strategy_windows=tuple(windows_by_strategy),
                   strategy_symbol_plans=tuple(symbol_plans), strategy_symbol_windows=tuple(symbol_windows))



def build_scheduled_bar_context(
    period_ends: Any,
    *,
    trading_windows: pd.DataFrame,
    calendar_timezone: str,
) -> dict[str, np.ndarray]:
    """Build calendar variables from scheduled session ownership.

    ``period_ends`` are target-clock timestamps, while ``trading_windows`` is
    the complete internal schedule query.  Session identity is taken from the
    schedule rather than inferred from local wall-clock midnight or an input
    file's final row.
    """
    from photontest.bar_context import build_bar_context_vectors

    ends = _coerce_clock_timestamps(period_ends, field_name="scheduled period ends")
    if ends.tz is None:
        raise ValueError("scheduled period ends must be timezone-aware")
    ends = ends.tz_convert("UTC").as_unit("ns")
    window_starts, window_ends = _coerce_trading_windows(trading_windows)
    positions = np.searchsorted(window_ends.asi8, ends.asi8, side="left")
    valid = positions < len(window_ends)
    if np.any(valid):
        valid[valid] &= ends.asi8[valid] > window_starts.asi8[positions[valid]]
        valid[valid] &= ends.asi8[valid] <= window_ends.asi8[positions[valid]]
    if not np.all(valid):
        bad = int(np.flatnonzero(~valid)[0])
        raise ValueError(
            f"scheduled period end {ends[bad].isoformat()} is outside declared "
            "calendar trading windows"
        )

    session_ids = trading_windows["session_id"].to_numpy()[positions]
    if any(pd.isna(value) for value in session_ids):
        raise ValueError("calendar trading windows session_id must not contain missing values")
    try:
        session_dates_by_window = pd.to_datetime(
            trading_windows["session_id"].astype(str),
            format="%Y%m%d",
            errors="raise",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("calendar trading windows session_id must use YYYYMMDD") from exc

    local_ends = ends.tz_convert(calendar_timezone)
    calendar = build_bar_context_vectors(local_ends, session_boundary_time=None)
    if len(ends) == 0:
        return calendar

    # Keep the local wall-clock fields from the target period end, but replace
    # session-sensitive fields with the calendar's owning session sequence.
    calendar["SessionId"] = np.asarray(session_ids, dtype=np.int32)
    session_change = np.r_[True, session_ids[1:] != session_ids[:-1]]
    session_starts = np.flatnonzero(session_change)
    session_ends = np.r_[session_starts[1:], len(session_ids)]
    calendar["SessionBarNum"] = np.empty(len(session_ids), dtype=np.int32)
    calendar["DateBars"] = np.empty(len(session_ids), dtype=np.int32)
    calendar["BarsLeft"] = np.empty(len(session_ids), dtype=np.int32)
    calendar["EndOfDay"] = np.zeros(len(session_ids), dtype=np.float32)
    for start, end in zip(session_starts, session_ends, strict=True):
        count = int(end - start)
        calendar["SessionBarNum"][start:end] = np.arange(1, count + 1, dtype=np.int32)
        calendar["DateBars"][start:end] = count
        calendar["BarsLeft"][start:end] = np.arange(count - 1, -1, -1, dtype=np.int32)
        calendar["EndOfDay"][end - 1] = 1.0

    # The schedule query deliberately includes lookahead sessions.  A final
    # supplied period is therefore an end flag only when the next scheduled
    # session proves the relevant calendar transition.
    ordered_sessions = pd.unique(trading_windows["session_id"])
    next_session: dict[Any, Any] = {
        current: following
        for current, following in zip(ordered_sessions[:-1], ordered_sessions[1:], strict=True)
    }
    unique_session_dates = {}
    for session, date in zip(trading_windows["session_id"], session_dates_by_window, strict=True):
        unique_session_dates.setdefault(session, pd.Timestamp(date))

    calendar["EndOfMonth"] = np.zeros(len(session_ids), dtype=np.float32)
    calendar["EndOfQuarter"] = np.zeros(len(session_ids), dtype=np.float32)
    calendar["EndOfWeek"] = np.zeros(len(session_ids), dtype=np.float32)
    calendar["EndOfYear"] = np.zeros(len(session_ids), dtype=np.float32)
    for start, end in zip(session_starts, session_ends, strict=True):
        session = session_ids[start]
        following = next_session.get(session)
        if following is None:
            continue
        current_date = unique_session_dates[session]
        following_date = unique_session_dates[following]
        row = end - 1
        calendar["EndOfMonth"][row] = float(
            (current_date.year, current_date.month)
            != (following_date.year, following_date.month)
        )
        calendar["EndOfQuarter"][row] = float(
            (current_date.year, (current_date.month - 1) // 3)
            != (following_date.year, (following_date.month - 1) // 3)
        )
        current_iso = current_date.isocalendar()
        following_iso = following_date.isocalendar()
        calendar["EndOfWeek"][row] = float(
            (current_iso.year, current_iso.week)
            != (following_iso.year, following_iso.week)
        )
        calendar["EndOfYear"][row] = float(current_date.year != following_date.year)

    # Compute the ordinal from the complete schedule order, rather than the
    # subset of target rows, so missing source bars do not renumber sessions.
    month_session_number: dict[Any, int] = {}
    month_counts: dict[tuple[int, int], int] = {}
    for session in ordered_sessions:
        date = unique_session_dates[session]
        key = (date.year, date.month)
        month_counts[key] = month_counts.get(key, 0) + 1
        month_session_number[session] = month_counts[key]
    calendar["TradingDayOfMonth"] = np.asarray(
        [month_session_number[session] for session in session_ids], dtype=np.int32
    )
    # Scheduled sessions left in the month, from the same schedule as EndOfMonth (bar_context).
    from photontest.bar_context import _scheduled_days_left_in_month

    # A named Session's windows end at the data; its schedule past the data rides along (resolve_named_symbol_windows).
    schedule = trading_windows.attrs.get("schedule_session_ids")
    schedule = np.asarray(ordered_sessions if schedule is None else schedule, dtype=np.int64)
    calendar["TradingDaysLeftInMonth"] = _scheduled_days_left_in_month(
        np.sort(schedule), np.asarray(session_ids, dtype=np.int64)
    ).astype(np.float32)
    return calendar


__all__ = [
    "ScheduledClockContext",
    "SourceClockMetadata",
    "build_scheduled_clock_plan",
    "build_scheduled_bar_context",
    "build_scheduled_source_intervals",
    "resolve_source_clock_metadata",
    "normalize_existing_clock_path",
    "resolve_scheduled_clocks",
]


def source_bar_intervals(
    labels: Any,
    *,
    timeframe: Any,
    bar_label: Any = None,
    timezone: str | None = None,
    calendar: str | None = None,
    bar_offset_minutes: int = 0,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Each source bar's (start, end) in UTC, for the bars labelled ``labels``, by the clock rules above.

    Intraday bars: start- or end-labelled fixed intervals (``_first_observed_source_intervals``), or the
    declared ``calendar``'s grid, whose session ends shorten the last bar (``build_scheduled_source_intervals``).
    Daily bars: the UTC day; with ``bar_offset_minutes`` k the shifted day D (D-1 24:00+k, D 24:00+k]
    (``offset_bars``); with a ``calendar`` the session's scheduled window (``_daily_source_intervals``).
    Naive labels are in ``timezone``, else the calendar's timezone, else UTC. Used to bind catalog datasets to bars (data_sources.datasets).
    """
    from photontest.offset_bars import validate_bar_offset

    code = _normalize_timeframe_code(timeframe, field_name="timeframe")
    index = pd.DatetimeIndex(pd.to_datetime(labels))
    offset = validate_bar_offset(int(bar_offset_minutes or 0))
    if offset and (code != "1d" or calendar):
        raise ValueError("bar_offset_minutes applies to uncalendared daily bars only")
    if code == "1d":
        if calendar:
            label_dates = _daily_source_label_dates(index)
            windows = resolve_calendar_trading_windows(
                calendar, (label_dates.min() - pd.Timedelta(days=7)).date(),
                (label_dates.max() + pd.Timedelta(days=7)).date())
            starts, ends = _daily_source_intervals(index, daily_windows=_coalesce_calendar_sessions(windows))
        else:
            days = pd.DatetimeIndex(index.tz_localize(None) if index.tz is not None else index).normalize()
            starts = (days + pd.Timedelta(minutes=offset)).tz_localize("UTC")
            ends = starts + pd.Timedelta(days=1)
    elif code in _INTRADAY_TIMEFRAME_MINUTES:
        label = str(bar_label or "").strip().lower()
        label = {"open": "start", "close": "end"}.get(label, label)
        if label not in {"start", "end"}:
            raise ValueError(f"intraday bars need bar_label start or end; got {bar_label!r}")
        if calendar:
            first = index.min().tz_localize(None) if index.tz is not None else index.min()
            last = index.max().tz_localize(None) if index.tz is not None else index.max()
            windows = resolve_calendar_trading_windows(
                calendar, (first - pd.Timedelta(days=7)).date(), (last + pd.Timedelta(days=7)).date())
            starts, ends = build_scheduled_source_intervals(
                index, source_timeframe=code, bar_label=label, trading_windows=windows,
                timezone=timezone or _declared_calendar_timezone(calendar))
        else:
            starts, ends, _ = _first_observed_source_intervals(
                index, source_timeframe=code, bar_label=label, timezone=timezone)
            if starts.tz is None:
                starts, ends = starts.tz_localize("UTC"), ends.tz_localize("UTC")
    else:
        raise ValueError(f"{code} source bars are not supported here (daily or intraday bars only)")
    return pd.DatetimeIndex(starts).tz_convert("UTC"), pd.DatetimeIndex(ends).tz_convert("UTC")
