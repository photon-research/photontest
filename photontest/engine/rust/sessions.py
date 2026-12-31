"""Static source/session normalization; formulas and execution stay in the native core."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def _clock_unique_plans(clock):
    return clock["plans"] if isinstance(clock, dict) else clock


def _clock_symbol_plan(clock, j: int):
    if isinstance(clock, dict):
        return clock["plans"][clock["symbol_plan"][j]]
    return clock[j]


@dataclass
class SessionInputs:
    frame: Any
    clock_ids: dict
    clocks: list
    strategy_ids: list
    context: Any = None
    coarse: Any = None
    plans: Any = ()  # each clock's representative plan
    default_execution_symbols: list[str] | None = None
    # Row 5: a supplied unscoped Daily source (Import Parent without a Session) owns the unscoped Daily clock's
    # producer for every symbol ([PY] expression_preparation._supplied_daily_context): clock id -> per symbol
    # (calendar, {column: values per period}).
    producers: Any = None


def _timeframe_extern_sizes(strategies, options) -> list[str]:
    """The clocks of the timeframe Externs (`Extern(~4h, x)`) in the strategies' fields, Library and Data items."""
    from photontest.engine.rust.lower import LOWERED_FIELDS, canonical_clock
    from photontest.expr_ast import FuncCall, UnaryOp, Variable, walk
    from photontest.expr_parser import parse_expression

    from photontest.dsl_field_contract import target_event_formulas

    texts = [getattr(st, name, None) for st in strategies for name in LOWERED_FIELDS]
    texts += [text for st in strategies for _, text in target_event_formulas(st)]
    texts += list(dict(options.get("library") or {}).values())
    texts += [item.get("expression") for item in (options.get("data_definitions") or {}).values() if isinstance(item, dict)]
    sizes = []
    for text in texts:
        if not isinstance(text, str) or "~" not in text:
            continue
        try:
            tree = parse_expression(text)
        except Exception:  # noqa: BLE001 - the lowering reports it
            continue
        sizes += [canonical_clock(node.args[0].operand.name) for node in walk(tree)
                  if isinstance(node, FuncCall) and node.name.lower() == "extern" and len(node.args) == 2
                  and isinstance(node.args[0], UnaryOp) and node.args[0].op == "~"
                  and isinstance(node.args[0].operand, Variable)]
    return sizes


def prepare(frame, strategies, options):
    """Resolve authored clock windows once, using the shared source normalization."""
    from photontest.engine.rust.lower import canonical_clock, strategy_clock
    from photontest.engine.rust.spec import _NEW_BAR_SIZES, BAR_MS, INTRADAY
    from photontest.engine.source_clock import _source_timeframe, has_expression_clock_bindings, resolve_scheduled_clocks

    if options.get("session_boundary_time"):
        from photontest.bar_context import parse_session_boundary_minutes
        parse_session_boundary_minutes(options["session_boundary_time"])
    definitions = options.get("data_definitions") or {}
    timeframe = canonical_clock(options.get("timeframe") or "1d")
    named = bool(options.get("sessions") or any(getattr(st, "session", None) for st in strategies))
    boundary_clock = bool(options.get("session_boundary_time") and any(strategy_clock(st) for st in strategies))
    expression_clock = (timeframe in INTRADAY
                        and has_expression_clock_bindings(strategies, options))
    supplied_sources = options.get("tf_data")
    # Row 5 (Import Parent): an unscoped supplied Daily source on an intraday test is the unscoped Daily clock's
    # producer for every symbol ([PY] _supplied_daily_context); that clock runs [PY]'s own plan.
    producer = bool(supplied_sources) and not named
    if producer and (timeframe not in INTRADAY or set(supplied_sources) != {"1d"}
                     or not isinstance(supplied_sources["1d"], pd.DataFrame)
                     or supplied_sources["1d"].attrs.get("session")):
        from photontest.engine.rust.dispatch import RustUnsupported
        raise RustUnsupported("supplied timeframe sources without a named Session are not supported yet")
    # A coarser strategy clock on an intraday test puts the Python engine on its scheduled clock context, whose
    # first-observed bar context also supplies the calendar reads (bar-end time); use the same context.
    # The data's bars are finer than the test's (1-minute bars under an hourly or a Daily test): a row is no test bar, so
    # every strategy runs on the plan [PY] builds (normalize_existing_clock_path), or the run is refused by name. The
    # core never counts its own rows there.
    clocks = [canonical_clock(strategy_clock(st)) for st in strategies if strategy_clock(st)]
    try:
        source, _ = _source_timeframe(frame, options, required=False)
    except ValueError:
        if clocks:
            raise
        source = None  # only a clock needs the size: without one a row is a bar, whatever its size is called ("custom")
    finer_source = source in INTRADAY and BAR_MS[source] < BAR_MS.get(timeframe, BAR_MS["1d"])
    if finer_source:
        # The core's calendar is in UTC days of whole test bars, so it cannot tile these sizes from smaller bars.
        planned = timeframe not in _NEW_BAR_SIZES
        if timeframe not in INTRADAY and (clocks or has_expression_clock_bindings(strategies, options)):
            # A Daily test has such a plan for named Sessions and for a declared session boundary only.
            planned = boundary_clock or all([getattr(st, "session", None) for st in strategies]
                                            + [item.get("session") for item in definitions.values() if isinstance(item, dict)])
        dates = pd.DatetimeIndex(frame.index.levels[0])
        if not planned and len(dates.normalize().unique()) < len(dates):
            from photontest.engine.rust.dispatch import RustUnsupported
            from photontest.timeframe import size_words
            resolve_scheduled_clocks(frame, options=options, strategies=strategies)  # bars that no engine can read: its own words
            raise RustUnsupported(f"this script tests {size_words(timeframe)} bars on {size_words(source)} data, which the fast "
                                  "engine cannot do yet")
    mixed_clock = timeframe in INTRADAY and bool(clocks) and (finer_source or any(clock not in ("", timeframe) for clock in clocks))
    if timeframe == "1d" and not named and not boundary_clock and not producer:
        legacy = _legacy_daily_clocks(frame, strategies, options, definitions)
        if legacy is not None:
            return legacy
    if not named and not boundary_clock and not expression_clock and not mixed_clock and not producer:
        return SessionInputs(frame, {}, [], [None] * len(strategies))
    # Data-only clocks participate in the same resolver without becoming executable strategies.
    requested = list(strategies)
    keys = [(str(getattr(st, "session", None) or "").casefold(),
             canonical_clock(strategy_clock(st) or options.get("timeframe") or "1d")) for st in strategies]
    from photontest import AdvancedStrategy
    for item in definitions.values():
        if isinstance(item, dict) and item.get("session"):
            key = (str(item["session"]).casefold(), canonical_clock(item.get("bar_size") or options.get("timeframe")))
            if key not in keys:
                keys.append(key)
                requested.append(AdvancedStrategy(name=f"__clock_{len(keys)}", side="long", entry_setup="False",
                                                  exit_rule="False", session=item["session"], decision_timeframe=key[1]))
    context = resolve_scheduled_clocks(frame, options=options, strategies=requested)
    if context is None:
        return SessionInputs(frame, {}, [], [None] * len(strategies))
    # D17/Q6: clock.rs's DayPlan decides a declared first-observed UTC day at its own last bar. Where [PY] publishes
    # a period on the next period's first bar (no declared session end), for a declared calendar's sessions, on
    # [PY]'s local session days (a source whose local time is not UTC, or a session boundary), and for
    # Weekly/Monthly clocks on intraday bars (a week or month whose last session is not the schedule's last day
    # publishes late), the core runs [PY]'s own plans (build_interval_clock_plan, published_next) as it does a named
    # Session's.
    native = set()
    if timeframe in INTRADAY:
        from photontest.engine.source_clock import NEXT_SESSION_COMPLETION, _windows_around_breaks
        days_from_plan = (producer or bool(context.metadata.calendar)
                          or NEXT_SESSION_COMPLETION in context.metadata.provenance
                          or finer_source)  # clock.rs counts rows of the test's bar size
        if not days_from_plan:
            from photontest.bar_context import compute_session_ids
            # [PY]'s session of each bar (source_clock._first_observed_windows, local dates and local midnight)
            # against the UTC day of its end instant
            instants = pd.DatetimeIndex(context.source_ends) - pd.Timedelta(1, "ns")
            utc = instants.tz_convert("UTC").tz_localize(None) if instants.tz is not None else instants
            days_from_plan = bool(
                (instants.tz is not None and np.any(instants.tz_localize(None) != utc))
                or np.any(compute_session_ids(instants, context.metadata.session_boundary_time)
                          != utc.strftime("%Y%m%d").astype(np.int32).to_numpy())
                # clock.rs takes a lunch break for missing bars
                or any(len(windows) > 1 for windows in _windows_around_breaks(
                    context.source_starts, context.source_ends, context.trading_windows)))
        native = {"1w", "1mo"} | ({"1d"} if days_from_plan else set())
        # Data clocks, and with Daily days from [PY]'s plan any Daily read (Data or a timeframe Extern), read the
        # same native clocks.
        sizes = [canonical_clock(item["bar_size"]) for item in definitions.values()
                 if isinstance(item, dict) and not item.get("session") and item.get("bar_size")]
        # R1.3: a coarser intraday producer (a 4-hour Data clock or `Extern(~4-Hour, x)` on an hourly test) runs
        # [PY]'s own interval plan too, also without a strategy on that clock
        sizes += _timeframe_extern_sizes(strategies, options)
        native |= {size for size in sizes if size in INTRADAY and BAR_MS[size] > BAR_MS[timeframe]
                   and BAR_MS[size] % BAR_MS[timeframe] == 0}
        added = [size for size in dict.fromkeys(sizes + (["1d"] if days_from_plan else []))
                 if size in native and ("", size) not in keys]
        for size in added:
            keys.append(("", size))
            requested.append(AdvancedStrategy(name=f"__clock_{len(keys)}", side="long", entry_setup="False",
                                              exit_rule="False", decision_timeframe=size))
        if added:
            context = resolve_scheduled_clocks(frame, options=options, strategies=requested)
        # A coarser intraday strategy clock (4h on 1h bars, 1h on 30m bars) runs [PY]'s own interval plan too.
        base = timeframe
        native |= {key[1] for key in keys[:len(strategies)] if key[1] in INTRADAY and key[1] != base}
        # Row 37(e): [PY]'s test plan tiles each session with periods, so an hour missing from the whole grid is a
        # period without a row (a NaN bar; lookbacks across it read NaN). Beside a coarser strategy clock the
        # test-clock strategies then run that plan too, as a native clock.
        if (len(context.test_plan.scheduled_period_starts) != len(context.source_starts)
                and (finer_source or any(key[1] != base for key in keys[:len(strategies)]))):
            native.add(base)
    if not context.metadata.calendar:
        from photontest.engine.expression_preparation import _reject_observed_forecasts
        from photontest.expr_parser import parse_expression
        from photontest.engine.rust.lower import lowered_fields
        for st, key in zip(requested, keys):
            if key[1] == "1d":
                from photontest.dsl_field_contract import target_event_formulas
                for field, text in [*((name, getattr(st, name, None)) for name in lowered_fields(st)),
                                    *target_event_formulas(st)]:
                    if isinstance(text, str) and text.strip():
                        _reject_observed_forecasts(parse_expression(text), f"strategy {st.name!r} field {field!r}",
                                                   frame.columns)
        for item in definitions.values():
            if (isinstance(item, dict) and str(item.get("bar_size")) == "1d"
                    and "#datavaluefile" not in str(item.get("expression") or "").lower()):
                _reject_observed_forecasts(parse_expression(str(item.get("expression") or "0")), "Data clock expression",
                                           frame.columns)
    coarse = None
    default_execution_symbols = None
    supplied_daily_session = None
    producers = None
    if producer:
        from photontest.engine.rust.dispatch import RustUnsupported
        from photontest.engine.run import coerce_to_cache, _prepare_coarse_execution_bindings
        # [PY]'s own checks of the supplied source (an intraday strategy naming a Daily-only symbol raises there)
        _, daily_only, _, _ = _prepare_coarse_execution_bindings(
            requested, coerce_to_cache(frame, options, strategies=strategies), options, context)
        if daily_only is not None:
            raise RustUnsupported("supplied Daily source with Daily-only execution symbols requires a named Session")
        producers = {}
    elif options.get("tf_data"):
        from photontest.engine.rust.dispatch import RustUnsupported
        supplied = options["tf_data"]
        primary = set(frame.index.get_level_values(1))
        if set(supplied) != {"1d"} or not isinstance(supplied["1d"], pd.DataFrame):
            raise RustUnsupported("supplied timeframe sources currently require one Daily DataFrame")
        if primary.intersection(supplied["1d"].index.get_level_values("symbol")):
            raise RustUnsupported("supplied Daily values for primary-source symbols are not supported yet")
        if "is_in_universe" in frame.columns and not (frame["is_in_universe"].astype("float64") > 0).all():
            raise RustUnsupported("symbols that have daily bars only cannot be joined to data with a membership column (is_in_universe): "
                                  "the daily bars do not say when such a symbol is a member")
        from photontest.engine.run import coerce_to_cache, _prepare_coarse_execution_bindings
        cache = coerce_to_cache(frame, options, strategies=strategies)
        cache, coarse, execution_mask, context = _prepare_coarse_execution_bindings(requested, cache, options, context)
        if coarse is None:
            raise RustUnsupported("supplied Daily source requires explicit Daily-only execution symbols")
        if coarse is not None:
            # These are real phase events; O/H/L/C stay NaN away from their own eligibility.
            dates, symbols = pd.DatetimeIndex(cache.all_dates), list(cache.symbols)
            default_execution_symbols = [str(symbol) for symbol, allowed in zip(symbols, execution_mask) if allowed]
            supplied_daily_session = str(supplied["1d"].attrs.get("session") or "").casefold()
            values = {key: np.asarray(getattr(cache, key), dtype=np.float64).copy() for key in "OHLCV"}
            for k, j in enumerate(coarse.symbol_indices):
                for key, array in zip("OHLC", (coarse.open_prices, coarse.high_prices,
                                                coarse.low_prices, coarse.close_prices)):
                    values[key][:, j] = array[:, k]
                if coarse.volumes is not None:
                    values["V"][:, j] = coarse.volumes[:, k]
            extras = dict(cache.extra_matrices or {})
            index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
            attrs = dict(frame.attrs)
            frame = pd.DataFrame({key: value.reshape(-1) for key, value in values.items()}, index=index)
            for key, value in extras.items():
                if key != "is_in_universe":
                    frame[key] = np.asarray(value).reshape(-1)
            frame.attrs = attrs
    from photontest.engine.rust.source_cache import level_unique
    symbols = list(level_unique(frame.index, 1))
    from photontest.order_timing import build_scheduled_order_expiry_rows
    from photontest.engine.strategy_clock import CALENDAR_BAR_SIZES
    clock_ids, clocks, strategy_ids, plans_by_clock = {}, [], [], []
    supplied_rows = None
    calendars = []

    def supplied_calendar(period_ends, windows):
        # Daily-only symbols on the same periods and windows share one session calendar: build each once.
        key = pd.DatetimeIndex(period_ends)
        for ends, built_windows, calendar in calendars:
            if ends.dtype == key.dtype and ends.equals(key) and built_windows.equals(windows):
                return calendar
        from photontest.engine.source_clock import build_scheduled_bar_context
        calendar = build_scheduled_bar_context(period_ends, trading_windows=windows,
                                               calendar_timezone=context.calendar_timezone or "UTC")
        calendars.append((key, windows, calendar))
        return calendar
    for si, key in enumerate(keys):
        # Preserve the ordinary no-session clock unless the run's coarse source needs native ownership.
        if not key[0] and coarse is None and not boundary_clock and key[1] not in native:
            if si < len(strategies):
                strategy_ids.append(None)
            continue
        if key not in clock_ids:
            ident = len(clocks)
            clock_ids[key] = ident
            representative = context.strategy_plans[si]
            per_symbol = context.strategy_symbol_plans[si] if context.strategy_symbol_plans else None
            plans = per_symbol or (representative,) * len(symbols)
            if producers is not None and key == ("", "1d"):
                clocks.append(_supplied_producer_clock(plans, context, options, symbols, producers, ident))
                plans_by_clock.append(representative)
                if si < len(strategies):
                    strategy_ids.append(ident)
                continue
            try:
                import photon_rust_core as _rust_core
                share_plans = bool(getattr(_rust_core, "supports_shared_named_clocks", False))
            except ImportError:  # no core: the per-symbol form every core reads
                share_plans = False
            base_plan_cache: dict[int, dict[str, Any]] = {}
            def _encode_base_plan(plan):
                pid = id(plan)
                cached = base_plan_cache.get(pid)
                if cached is not None:
                    return cached
                expiry = build_scheduled_order_expiry_rows(context.source_starts, plan.scheduled_period_ends,
                                                          plan.higher_timeframe_row_index)
                item = dict(owner=plan.higher_timeframe_row_index.tolist(), available=plan.available_period_index.tolist(),
                            decision=plan.decision_mask.tolist(), next_execution=plan.next_execution_row.tolist(),
                            expiry=expiry.tolist(), starts=(pd.DatetimeIndex(plan.scheduled_period_starts).as_unit("ns").asi8 // 1_000_000).tolist(),
                            ends=(pd.DatetimeIndex(plan.scheduled_period_ends).as_unit("ns").asi8 // 1_000_000).tolist(),
                            complete=plan.period_complete.tolist(),
                            # a Daily/Weekly/Monthly bar is built from the bars a symbol has in the period
                            # (strategy_clock aggregate_scheduled CALENDAR_BAR_SIZES); an intraday one needs them all
                            daily=plan.bar_size in CALENDAR_BAR_SIZES)
                base_plan_cache[pid] = item
                return item
            if share_plans:
                unique_plans: list[dict[str, Any]] = []
                plan_index: dict[tuple[int, bool], int] = {}
                symbol_plan: list[int] = []
                for j, plan in enumerate(plans):
                    base_item = _encode_base_plan(plan)
                    if coarse is not None and j in coarse.symbol_indices:
                        # Supplied Daily OHLCV is a native producer, independent of sparse execution events.
                        if supplied_rows is None:
                            supplied_rows = _supplied_daily_rows(options["tf_data"]["1d"])
                        lookup, rows = supplied_rows.get(str(symbols[j]), ({}, None))
                        windows = (context.strategy_symbol_windows[si][j] if context.strategy_symbol_windows[si]
                                   else context.strategy_windows[si])
                        cal = supplied_calendar(plan.scheduled_period_ends, windows)
                        # A missing value (no volume column, a phase-only field) is null: JSON has no NaN.
                        item = dict(base_item)
                        item["supplied"] = [[v if np.isfinite(v) else None for v in rows[lookup[str(sid)]].tolist()]
                                            if str(sid) in lookup else [None] * 5 for sid in cal["SessionId"]]
                        symbol_plan.append(len(unique_plans))
                        unique_plans.append(item)
                    else:
                        override_incomplete = (key[1] == "1d" and key[0].split(":", 1)[0] == supplied_daily_session)
                        pkey = (id(plan), override_incomplete)
                        pidx = plan_index.get(pkey)
                        if pidx is None:
                            if override_incomplete:
                                item = dict(base_item)
                                # A matching supplied Daily source owns the whole producer. The primary symbols are absent
                                # from that source, so their fine bars must not create Daily decisions on this clock.
                                item["complete"] = [False] * len(plan.period_complete)
                            else:
                                item = base_item
                            pidx = len(unique_plans)
                            plan_index[pkey] = pidx
                            unique_plans.append(item)
                        symbol_plan.append(pidx)
                clocks.append({"plans": unique_plans, "symbol_plan": symbol_plan})
            else:
                encoded = []
                for j, plan in enumerate(plans):
                    item = dict(_encode_base_plan(plan))
                    if coarse is not None and j in coarse.symbol_indices:
                        if supplied_rows is None:
                            supplied_rows = _supplied_daily_rows(options["tf_data"]["1d"])
                        lookup, rows = supplied_rows.get(str(symbols[j]), ({}, None))
                        windows = (context.strategy_symbol_windows[si][j] if context.strategy_symbol_windows[si]
                                   else context.strategy_windows[si])
                        cal = supplied_calendar(plan.scheduled_period_ends, windows)
                        item["supplied"] = [[v if np.isfinite(v) else None for v in rows[lookup[str(sid)]].tolist()]
                                            if str(sid) in lookup else [None] * 5 for sid in cal["SessionId"]]
                    elif key[1] == "1d" and key[0].split(":", 1)[0] == supplied_daily_session:
                        item["complete"] = [False] * len(plan.period_complete)
                    encoded.append(item)
                clocks.append(encoded)
            plans_by_clock.append(representative)
        if si < len(strategies):
            strategy_ids.append(clock_ids[key])
    return SessionInputs(frame, clock_ids, clocks, strategy_ids, context, coarse, plans_by_clock,
                         default_execution_symbols, producers or None)


_LEGACY_READ = None


def _legacy_daily_clocks(frame, strategies, options, definitions):
    """Row 37(a, b): Weekly and Monthly clocks on a Daily test ([PY]'s unscheduled path: strategies with a
    Weekly/Monthly `bar_size` and no decision_timeframe, and Extern(~Weekly/~Monthly) / Data items of those sizes)
    run [PY]'s own legacy plans (strategy_clock.build_strategy_clock_plan over the daily input dates, as
    expression_preparation does) as native clocks: each period's bar aggregates the symbol's days in it (also the
    unpublished leading and trailing periods), a period is published at its decision row, executions are the daily
    bars. None when the run is not on that path."""
    import re
    from photontest.engine.rust.dispatch import _LIVE_RUN
    from photontest.engine.rust.lower import canonical_clock, strategy_clock
    from photontest.engine.source_clock import resolve_source_clock_metadata

    global _LEGACY_READ
    if _LEGACY_READ is None:
        _LEGACY_READ = re.compile(r"~\s*([A-Za-z0-9]+)")
    # A target sleeve on a Weekly/Monthly clock decides on its own clock's rows (target.rs boundary, row 46), not on a
    # legacy native plan: it neither asks for one nor takes one's clock id
    target = [str(getattr(st, "position_mode", "orders")) == "target" for st in strategies]
    wanted = {canonical_clock(strategy_clock(st)) for st, tg in zip(strategies, target) if strategy_clock(st) and not tg}
    texts = [str(value) for st in strategies for value in vars(st).values() if isinstance(value, str)]
    texts += [str(value) for value in (options.get("library") or {}).values()]
    for item in definitions.values():
        if isinstance(item, dict):
            texts.append(str(item.get("expression") or ""))
            wanted.add(canonical_clock(item.get("bar_size") or ""))
    wanted |= {canonical_clock(name) for text in texts for name in _LEGACY_READ.findall(text)}
    sizes = [size for size in ("1w", "1mo") if size in wanted]
    if not sizes:
        return None
    # [PY] run.py lowers an explicit decision_timeframe of 1w/1mo on a Daily test without a declared source
    # timeframe onto the legacy bar_size first (normalize_existing_clock_path), then resolves the clock metadata
    from photontest.engine.source_clock import normalize_existing_clock_path
    strategies = normalize_existing_clock_path(strategies, frame, options=options)
    if resolve_source_clock_metadata(frame, options=options, strategies=strategies) is not None:
        return None
    from photontest.engine.expression_preparation import check_legacy_clock_slice
    from photontest.engine.rust.source_cache import level_unique
    from photontest.engine.strategy_clock import build_strategy_clock_plan, normalize_strategy_bar_size

    # [PY] expression_preparation raises these for the unscheduled clock slice: the same errors here
    check_legacy_clock_slice(strategies, [normalize_strategy_bar_size(getattr(st, "bar_size", None)) or "daily"
                                          for st in strategies])
    dates = pd.DatetimeIndex(sorted(level_unique(frame.index, 0)))
    symbols = list(level_unique(frame.index, 1))
    ms = dates.as_unit("ns").asi8 // 1_000_000
    prices = frame[list("OHLC")].to_numpy(dtype=np.float64)
    whole = (np.isfinite(prices) & (prices > 0)).all(axis=1)
    has_bar = np.zeros((len(dates), len(symbols)), dtype=bool)
    has_bar[dates.get_indexer(frame.index.get_level_values(0)),
            pd.Index(symbols).get_indexer(frame.index.get_level_values(1))] = whole
    # A strategy of such a clock that trades at a close: [PY] sells at a symbol's last close on a decision day without its bar (a weekend beside a
    # coin, a halt); the core waits for the next decision. A test keeps the earlier route then; live has no order for such a day, and waits.
    alive = np.maximum.accumulate(has_bar, axis=0) & np.maximum.accumulate(has_bar[::-1], axis=0)[::-1]
    if not _LIVE_RUN.get() and np.any(alive & ~has_bar) and any(
            strategy_clock(st) and not tg and {st.entry_time, st.exit_time} & {"this_close", "next_close"} for st, tg in zip(strategies, target)):
        return None
    try:
        import photon_rust_core as _rust_core
        share_plans = bool(getattr(_rust_core, "supports_shared_named_clocks", False))
    except ImportError:
        share_plans = False
    clock_ids, clocks, plans = {}, [], []
    for size in sizes:
        plan = build_strategy_clock_plan(dates, {"1w": "weekly", "1mo": "monthly"}[size],
                                         trading_days_per_year=int(options.get("trading_days_per_year", 252)))
        owner = np.asarray(plan.higher_timeframe_row_index, dtype=np.int64)
        periods = int(owner.max()) + 1 if len(owner) else 0
        first = np.zeros(periods, dtype=np.int64)
        last = np.zeros(periods, dtype=np.int64)
        for period in range(periods):
            rows = np.flatnonzero(owner == period)
            first[period], last[period] = rows[0], rows[-1]
        item = dict(owner=owner.tolist(), available=np.asarray(plan.available_period_index).tolist(),
                    decision=np.asarray(plan.decision_mask).tolist(),
                    next_execution=np.asarray(plan.next_execution_row).tolist(),
                    # an order of a period expires at the first row after the period
                    expiry=(last[owner] + 1).tolist(),
                    starts=ms[first].tolist(), ends=(ms[last] + 86_400_000).tolist(),
                    # [PY] aggregate_daily_cache builds every period's bar (publication is the decision mask)
                    complete=[True] * periods, daily=True)
        clock_ids[("", size)] = len(clocks)
        clocks.append({"plans": [item], "symbol_plan": [0] * len(symbols)} if share_plans else [item] * len(symbols))
        plans.append(plan)
    strategy_ids = [None if tg else clock_ids.get(("", canonical_clock(strategy_clock(st) or "")))
                    for st, tg in zip(strategies, target)]
    return SessionInputs(frame, clock_ids, clocks, strategy_ids, None, None, tuple(plans))


def _supplied_producer_clock(plans, context, options, symbols, producers, ident):
    """Row 5: the unscoped Daily clock whose producer is the supplied Daily source ([PY] expression_preparation
    _supplied_daily_context, view None): each distinct plan shifted by the supplied history before the first fine
    session (owner/available/ends/complete), the supplied OHLCV of every symbol on its periods (`producer`; NaN
    where the source has no row) and, for spec.py, the supplied calendar and extra columns. Executions stay on the
    fine bars (`supplied` is the Daily-only execution source, not set here)."""
    from photontest.engine.expression_preparation import _supplied_daily_context
    from photontest.order_timing import build_scheduled_order_expiry_rows
    from photontest.engine.strategy_clock import CALENDAR_BAR_SIZES

    built: dict[int, tuple] = {}
    encoded, per_symbol = [], []
    for j, plan in enumerate(plans):
        if id(plan) not in built:
            supplied = _supplied_daily_context(plan, context.trading_windows, context, options, symbols, None)
            if supplied is None:
                from photontest.engine.rust.dispatch import RustUnsupported
                raise RustUnsupported("a supplied Daily source this Daily clock does not read")
            shifted, frame, _valid, calendar = supplied
            expiry = build_scheduled_order_expiry_rows(context.source_starts, shifted.scheduled_period_ends,
                                                      shifted.higher_timeframe_row_index)
            base = dict(owner=np.asarray(shifted.higher_timeframe_row_index).tolist(),
                        available=np.asarray(shifted.available_period_index).tolist(),
                        decision=np.asarray(shifted.decision_mask).tolist(),
                        next_execution=np.asarray(shifted.next_execution_row).tolist(), expiry=expiry.tolist(),
                        starts=(pd.DatetimeIndex(shifted.scheduled_period_starts).as_unit("ns").asi8
                                // 1_000_000).tolist(),
                        ends=(pd.DatetimeIndex(shifted.scheduled_period_ends).as_unit("ns").asi8
                              // 1_000_000).tolist(),
                        complete=np.asarray(shifted.period_complete).tolist(),
                        daily=shifted.bar_size in CALENDAR_BAR_SIZES)
            periods = len(shifted.scheduled_period_ends)
            columns = {name: np.asarray(frame[name].to_numpy(dtype=np.float64)).reshape(periods, len(symbols))
                       for name in frame.columns}
            built[id(plan)] = (base, columns, calendar)
        base, columns, calendar = built[id(plan)]
        item = dict(base)
        # A missing value (no volume column, no row that session) is null: JSON has no NaN.
        rows = np.column_stack([columns[name][:, j] for name in "OHLCV"])
        item["producer"] = [[v if np.isfinite(v) else None for v in row] for row in rows.tolist()]
        encoded.append(item)
        per_symbol.append((calendar, {name: values[:, j] for name, values in columns.items()
                                      if name not in ("O", "H", "L", "C", "V")}))
    producers[ident] = per_symbol
    return encoded


def _supplied_daily_rows(daily):
    """Each supplied Daily symbol's session-day -> row lookup over its OHLCV values (the last row of a day wins),
    built in one pass over the whole source. Columns and symbols are read as the coarse cache normalizes them
    (long-form names, symbol text); O/H/L/C are required and a source without volume has NaN volume."""
    from photontest.engine.run import _normalize_df_for_cache

    daily = _normalize_df_for_cache(daily)
    values = daily[list("OHLC")].to_numpy(dtype=np.float64)
    volume = daily["V"].to_numpy(dtype=np.float64) if "V" in daily.columns else np.full(len(daily), np.nan)
    values = np.column_stack([values, volume])
    days = pd.DatetimeIndex(daily.index.get_level_values("date")).strftime("%Y%m%d")
    codes, names = pd.factorize(daily.index.get_level_values("symbol"))
    out = {}
    for code, positions in pd.Series(codes).groupby(codes).indices.items():
        if code >= 0:
            out[str(names[code])] = (dict(zip(days[positions], range(len(positions)))), values[positions])
    return out


def daily_periods(sessions):
    """The native unscoped Daily clock ([PY]'s own Daily plan): its id, each period's session date (the calendar
    SessionId [PY] aligns Daily value files on), each grid row's period and whether each period is complete, or
    None without one."""
    k = sessions.clock_ids.get(("", "1d"))
    if k is None:
        return None
    from photontest.engine.rust.dispatch import RustUnsupported
    unique = _clock_unique_plans(sessions.clocks[k])
    first_owner = unique[0]["owner"]
    first_complete = unique[0]["complete"]
    if any(item["owner"] != first_owner or item["complete"] != first_complete
           for item in unique[1:]):
        raise RustUnsupported("Daily value files on per-symbol Daily plans are not supported yet")
    plan, context = sessions.plans[k], sessions.context
    if context.metadata.calendar:
        from photontest.engine.source_clock import build_scheduled_bar_context
        calendar = build_scheduled_bar_context(plan.scheduled_period_ends, trading_windows=context.trading_windows,
                                               calendar_timezone=context.calendar_timezone or "UTC")
    else:
        from photontest.engine.expression_preparation import _first_observed_bar_context
        calendar = _first_observed_bar_context(plan, context)
    dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(calendar["SessionId"]).astype(str), format="%Y%m%d"))
    return k, dates, np.asarray(first_owner, dtype=np.int64), np.asarray(first_complete, dtype=bool)


def _scheduled_context(frame, strategies, options, context):
    """run.py's clock context and its E.4 unscheduled flags (run.py:2264-2290): ``context`` is the resolved clock
    context this run already uses (named sessions, supplied sources); without one, the plans are resolved as
    run.py does, trackers included."""
    from photontest.engine.source_clock import (normalize_existing_clock_path, resolve_scheduled_clocks,
                                                resolve_source_clock_metadata)

    if context is None:
        context = resolve_scheduled_clocks(frame, options=options,
                                           strategies=normalize_existing_clock_path(strategies, frame, options=options))
    if context is None:
        return None, [True] * len(strategies)
    unscheduled = [False] * len(strategies)
    reals = [st for st in strategies if not getattr(st, "is_tracker", False)]
    if (reals and len(reals) < len(strategies)
            and context.metadata.source_timeframe == context.metadata.test_timeframe
            and resolve_source_clock_metadata(frame, options=options, strategies=normalize_existing_clock_path(
                reals, frame, options=options)) is None):
        unscheduled = [not getattr(st, "is_tracker", False) for st in strategies]
    return context, unscheduled


def clock_warnings(frame, strategies, options, context):
    """The scheduled_period_incomplete ClockWarning and data_ends_before_session_close info payloads of run.py
    (D7), and its session_completion_next_session info line (D17/Q6), from the same clock plans."""
    context, unscheduled = _scheduled_context(frame, strategies, options, context)
    if context is None:
        return []
    warnings = []
    for si, strategy in enumerate(strategies):
        if unscheduled[si] or si >= len(context.strategy_plans) or context.strategy_plans[si] is None:
            continue
        plans = context.strategy_symbol_plans[si] if si < len(context.strategy_symbol_plans) else None
        incomplete, trailing = set(), set()
        for plan in plans or (context.strategy_plans[si],):
            if not plan.is_daily or plan.period_complete is None:
                continue
            # D7: the period holding the data's last bar (and any after it) is an info line, not a gap
            periods = np.asarray(plan.higher_timeframe_row_index)
            last_data_period = int(periods.max()) if periods.size else -1
            for period, (date, complete) in enumerate(zip(plan.scheduled_period_ends, plan.period_complete)):
                if not complete:
                    (trailing if period >= last_data_period else incomplete).add(str(pd.Timestamp(date).date()))
        trailing -= incomplete
        if trailing:
            warnings.append({"stage": "info", "handler": "data_ends_before_session_close", "strategy": strategy.name,
                             "exception_type": "Info", "fallback_action": "skip_incomplete_period_decisions",
                             "message": ("data ends before the last session close on " + ", ".join(sorted(trailing))
                                         + "; no Daily decision there")})
        if incomplete:
            warnings.append({"stage": "clock", "handler": "scheduled_period_incomplete", "strategy": strategy.name,
                             "exception_type": "ClockWarning", "fallback_action": "skip_incomplete_period_decisions",
                             "message": f"{len(incomplete)} incomplete Daily period(s); decisions skipped on "
                                        + ", ".join(sorted(incomplete))})
    from dataclasses import replace
    from photontest.engine.source_clock import next_session_completion_clocks
    # the run's own strategies' plans (prepare appends Data and Daily read clocks after them)
    late = next_session_completion_clocks(replace(context, strategy_plans=tuple(context.strategy_plans)[:len(strategies)]),
                                          options)
    if late:  # run.py, D17/Q6: one info line per run naming the clocks published on the next session
        warnings.append({"stage": "info", "handler": "session_completion_next_session", "exception_type": "Info",
                         "fallback_action": "decide_on_next_session_first_bar",
                         "message": (f"{'/'.join(late)} clock on intraday bars: a session that does not reach the "
                                     "session boundary or hold bars_per_session (no declared session end, or a "
                                     "missing tail) publishes its period's completion on the next session's first "
                                     "bar, one bar later than RealTest; declare bars_per_session, "
                                     "session_boundary_time or a calendar to decide at the session's last bar")})
    return warnings


def shadow_warnings(source, strategies, options):
    """D10 (run.py): a data column named like an indicator is read as the column; an info line names each one a
    formula references, in name order."""
    from photontest.engine.indicator_registry import indicator_name_to_request
    from photontest.engine.run import _field_asts
    from photontest.expr_ast import Variable, walk
    from photontest.expr_parser import parse_expression

    columns = (list(source.columns) if isinstance(source, pd.DataFrame)
               else list((getattr(source, "extra_matrices", None) or {}).keys()))
    shadowed = {str(name).lower(): str(name) for name in columns
                if str(name) not in {"O", "H", "L", "C", "V"} and indicator_name_to_request(str(name).lower()) is not None}
    if not shadowed:
        return []
    library = {key: parse_expression(value) for key, value in (options.get("library") or {}).items()
               if isinstance(value, str)}
    referenced = {node.name.lower() for tree in _field_asts(strategies, library, tuple(shadowed))
                  for node in walk(tree) if isinstance(node, Variable)}
    return [{"stage": "info", "handler": "data_column_shadows_indicator", "expression": column,
             "exception_type": "Info", "fallback_action": "read_data_column",
             "message": (f"{column} is read from the data column of that name, not the computed "
                         f"indicator {low}; rename the column to use the indicator")}
            for low, column in sorted(shadowed.items()) if low in referenced]


_DAY_MS = 86_400_000


def _week_calendar(calendars, data, sessions, op) -> None:
    """The 1w calendar leaves over daily bars (one row per ISO week, its closing day), built once into
    ``calendars["1w"]``. BarDateTime is [PY]'s unscheduled producer stamp: the week's closing day's bar stamp
    (expression_preparation calendar_stamp keeps its time of day, e.g. 16:00 on daily bars stamped at the close);
    a closing day with bars at more than one time is refused for BarDateTime only."""
    from photontest.bar_context import build_bar_context_vectors
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import BAR_MS, bar_days
    if "1w" not in calendars:
        zone = pd.DatetimeIndex(sessions.frame.index.levels[0]).tz
        if zone is not None and str(zone) not in ("UTC", "Etc/UTC"):
            raise RustUnsupported(f"calendar leaf {op} on 1w with a {zone} source index is not supported yet")
        days = pd.to_datetime(np.unique(bar_days(data["t"], BAR_MS["1d"])), unit="ms")
        iso = days.isocalendar()
        keys = (iso["year"].to_numpy() * 100 + iso["week"].to_numpy()).astype(np.int64)
        last = np.r_[keys[1:] != keys[:-1], True]
        calendars["1w"] = build_bar_context_vectors(days[last])
        stamps = np.unique(np.asarray(data["t"], dtype=np.int64))
        stamp_days = bar_days(stamps, BAR_MS["1d"])
        closing = [stamps[stamp_days == day] for day in days[last].values.astype("datetime64[ms]").astype(np.int64)]
        calendars["1w"]["BarDateTime"] = None if any(len(at) != 1 for at in closing) else \
            _bar_datetime(pd.to_datetime(np.asarray([at[0] for at in closing]), unit="ms"))
    if op.removeprefix("synth:") == "bardatetime" and calendars["1w"]["BarDateTime"] is None:
        raise RustUnsupported("BarDateTime of a week whose closing day has bars at more than one time")


def _bar_datetime(stamps, timezone=None) -> np.ndarray:
    """[PY] expression_preparation: BarDateTime is yyyymmddhhmm of the producer period's stamp (its end on a scheduled
    clock, the closing day on the unscheduled Daily cache), in the calendar timezone."""
    stamps = pd.DatetimeIndex(stamps)
    if stamps.tz is not None and timezone:
        stamps = stamps.tz_convert(timezone)
    return (stamps.year.to_numpy(np.int64) * 100000000 + stamps.month.to_numpy(np.int64) * 1000000
            + stamps.day.to_numpy(np.int64) * 10000 + stamps.hour.to_numpy(np.int64) * 100
            + stamps.minute.to_numpy(np.int64)).astype(np.float64)


_DATE_WORDS = {"date", "bardate", "dayofweek", "day", "month", "year", "datemonth", "dateyear", "bardatetime"}
_TIME_WORDS = {"time", "bartime", "hour", "minute"}


def _daily_word(node, options) -> bool:
    """A calendar word that the core's own Daily clock has; the time of day only where a day is made of shorter bars."""
    name = node.op.removeprefix("synth:")
    return name in _DATE_WORDS or name in _TIME_WORDS and str(options.get("timeframe") or "1d").lower() != "1d"


def _daily_calendar(calendars, data, options, name) -> dict:
    """The calendar words of the core's own Daily clock, built once into ``calendars["1d"]``: the day's date, and for the
    time of day the end of the day's last bar."""
    from photontest.bar_context import build_bar_context_vectors
    from photontest.engine.rust.spec import BAR_MS, bar_days

    if "1d" not in calendars:
        timeframe = str(options.get("timeframe") or "1d").lower()
        days = np.unique(bar_days(data["t"], BAR_MS.get(timeframe, BAR_MS["1d"])))
        calendars["1d"] = build_bar_context_vectors(pd.to_datetime(days, unit="ms"))
    calendar = calendars["1d"]
    if name in _TIME_WORDS | {"bardatetime"} and "BarDateTime" not in calendar:
        stamp = calendar["BarDateTime"] = _daily_bar_datetime(data, options)
        time = calendar["BarTime"] = np.asarray(stamp) % 10000
        calendar["hour"], calendar["minute"] = time // 100, time % 100
    return calendar


def _daily_bar_datetime(data, options) -> np.ndarray:
    """[PY]'s Daily producer period of an intraday test without a session declaration ends with its day's last bar
    when the day is complete; the core gives the next UTC midnight, so only where every day but the data's last
    ends there (24-hour data), else it falls back."""
    from photontest.engine.rust.spec import BAR_MS, bar_days

    bar_ms = BAR_MS.get(str(options.get("timeframe") or "1d").lower(), BAR_MS["1d"])
    t = np.asarray(data["t"], dtype=np.int64)
    ends = pd.Series(t + bar_ms).groupby(bar_days(t, bar_ms)).max()
    days = ends.index.to_numpy(np.int64)
    if bar_ms < _DAY_MS and (options.get("bars_per_session") or np.any(ends.to_numpy()[:-1] != days[:-1] + _DAY_MS)):
        from photontest.engine.rust.dispatch import RustUnsupported
        raise RustUnsupported("The time of a Daily period whose last bar ends before midnight (the period ends "
                              "with its last bar)")
    return _bar_datetime(pd.to_datetime(days + _DAY_MS, unit="ms"))


def supplied_input_columns(program, sessions):
    """Row 5: lowering reads a data column onto the supplied Daily producer clock as `clock_read(input)|bar` (the
    column at the symbol's last real fine bar of the period). [PY] reads the supplied source's own column there
    (_supplied_daily_context includes its extra columns, history prefix too): rewrite each such read into a
    `supplied_input` node whose prepared values are that column per period (NaN where the source has none)."""
    from photontest.engine.rust.lower import Node, _COLUMN_READ

    out = {}
    for ident, node in enumerate(program.nodes):
        if not (node.op == "clock_read" and node.attr == _COLUMN_READ and node.clock.startswith("named:")):
            continue
        k = int(node.clock.split(":")[1])
        source = program.nodes[node.args[0]]
        if k not in sessions.producers or source.op != "input":
            continue
        columns = []
        for _calendar, extras in sessions.producers[k]:
            found = {str(name).casefold(): values for name, values in extras.items()}.get(str(source.attr).casefold())
            if found is None:
                from photontest.engine.rust.dispatch import RustUnsupported
                raise RustUnsupported(f"data column {source.attr!r} on the supplied Daily clock: the supplied source "
                                      "has no such column")
            columns.append(np.asarray(found, dtype=np.float64).tolist())
        replaced = Node("supplied_input", (), source.attr, node.clock)
        program._index.pop(node, None)
        program._index[replaced] = ident
        program.nodes[ident] = replaced
        out[ident] = columns
    return out


# Calendar leaves a Weekly/Monthly clock of a Daily test (row 37, [PY]'s legacy plan) reads: the fields of each
# period's closing day, as main's own 1w calendar
_LEGACY_CALENDAR_LEAVES = frozenset({"date", "bardate", "dayofweek", "day", "month", "year", "datemonth", "dateyear",
                                     "bardatetime"})


def calendar_columns(program, data, options, sessions):
    """Calendar leaves are resolved facts; cumulative price leaves remain native nodes."""
    from photontest.bar_context import build_bar_context_vectors
    from photontest.engine.source_clock import build_scheduled_bar_context

    aliases = {"date": "BarDate", "bardate": "BarDate", "time": "BarTime", "bartime": "BarTime",
               "dayofweek": "DayOfWeek", "day": "Day", "month": "DateMonth", "year": "DateYear",
               "datemonth": "DateMonth", "dateyear": "DateYear",
               "sessionbarnum": "SessionBarNum", "endofday": "EndOfDay", "endofweek": "EndOfWeek",
               "endofmonth": "EndOfMonth", "endofquarter": "EndOfQuarter", "endofyear": "EndOfYear",
               "barsleft": "BarsLeft", "datebars": "DateBars", "tradingdayofmonth": "TradingDayOfMonth",
               "tradingdaysleftinmonth": "TradingDaysLeftInMonth", "bardatetime": "BarDateTime"}
    requested = [(i, n) for i, n in enumerate(program.nodes)
                 if n.op == "calendar" or n.op.removeprefix("synth:") in aliases or n.op in {"synth:hour", "synth:minute", "synth:is_in_universe"}]
    if not requested:
        return {}
    if sessions.context is not None and not sessions.context.metadata.calendar:
        from photontest.engine.expression_preparation import _reject_observed_forecasts
        from photontest.expr_ast import Variable

        for _, node in requested:
            if not node.clock:
                name = str(node.attr) if node.op == "calendar" else node.op.removeprefix("synth:")
                _reject_observed_forecasts(Variable(name), "calendar expression")
    if sessions.context is not None:
        context, plan = sessions.context, sessions.context.test_plan
        if (context.metadata.source_timeframe != context.metadata.test_timeframe
                and any(not node.clock for _, node in requested)):
            from photontest.engine.rust.dispatch import RustUnsupported
            raise RustUnsupported("unnamed calendar reads with distinct source/test clocks are not supported yet")
        # Reuse Python's completed-bar wall time, timezone and owning-session
        # counters; midnight closes the preceding session.
        if context.metadata.calendar:
            base = build_scheduled_bar_context(plan.scheduled_period_ends, trading_windows=context.trading_windows,
                                               calendar_timezone=context.calendar_timezone)
        else:
            from photontest.engine.expression_preparation import _first_observed_bar_context
            base = _first_observed_bar_context(plan, context)
        base = {**base, "BarDateTime": _bar_datetime(plan.scheduled_period_ends, context.calendar_timezone)}
        base = {name: np.asarray(values)[plan.higher_timeframe_row_index] for name, values in base.items()}
    else:
        dates = pd.DatetimeIndex(data["grid"])
        timezone = pd.DatetimeIndex(sessions.frame.index.levels[0]).tz
        if timezone is not None:
            dates = dates.tz_localize("UTC").tz_convert(timezone)
        base = build_bar_context_vectors(dates, session_boundary_time=options.get("session_boundary_time"),
                                         timeframe=options.get("timeframe"), market=options.get("market", "equity"),
                                         bars_per_session=options.get("bars_per_session"),
                                         calendar=options.get("calendar") or None,
                                         bar_label=options.get("bar_label"),
                                         timezone=options.get("timezone") or sessions.frame.attrs.get("timezone"))
        # [PY]'s unscheduled producer stamps each period with its closing day (expression_preparation)
        base["BarDateTime"] = _bar_datetime(dates)
        from photontest.bar_context import refuse_unplaceable_calendar_reads
        refuse_unplaceable_calendar_reads(base, {aliases.get(n.op.removeprefix("synth:"), str(n.attr))
                                                 for _, n in requested if not n.clock})
    try:
        import photon_rust_core
        supports_grid = bool(getattr(photon_rust_core, "supports_grid_columns", False))
        supports_f32 = bool(getattr(photon_rust_core, "supports_float32_inputs", False))
    except ImportError:
        supports_grid = False
        supports_f32 = False
    out, calendars, named_windows = {}, {}, {}
    for ident, node in requested:
        name = str(node.attr) if node.op == "calendar" else node.op.removeprefix("synth:")
        # Fast path: clock-uniform calendar leaves (everything except is_in_universe and per-symbol named clocks)
        # depend only on the clock's 1D timestamp grid, not per-symbol data. Send a single 1D float64 grid array
        # instead of N_syms Python lists (saves 1-5+ GB on large stock/intraday panels).
        if supports_grid and not node.clock and name != "is_in_universe":
            if name in {"hour", "minute"}:
                values = np.asarray(base["BarTime"])
                values = values // 100 if name == "hour" else values % 100
            else:
                values = base[aliases.get(name, name)]
            out[ident] = ("grid", np.ascontiguousarray(values, dtype=np.float64))
            continue
        if not node.clock and name == "is_in_universe":
            # Flat array on base clock (1 byte/4 bytes vs 32 bytes/elem in Python list[list[float]]).
            dtype = np.float32 if supports_f32 else np.float64
            out[ident] = np.isfinite(data["C"]).astype(dtype, copy=False)
            continue
        if supports_grid and node.clock == "1d" and _daily_word(node, options):
            values = _daily_calendar(calendars, data, options, name)[aliases.get(name, name)]
            out[ident] = ("grid", np.ascontiguousarray(values, dtype=np.float64))
            continue
        if supports_grid and node.clock == "1w" and str(options.get("timeframe") or "1d").lower() == "1d" and \
                node.op.removeprefix("synth:") in {"date", "bardate", "dayofweek", "day", "month", "year",
                                                   "datemonth", "dateyear", "bardatetime"}:
            _week_calendar(calendars, data, sessions, node.op)
            values = calendars["1w"][aliases.get(name, name)]
            out[ident] = ("grid", np.ascontiguousarray(values, dtype=np.float64))
            continue
        columns = []
        for j, (a, b) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
            if node.clock.startswith("named:"):
                k = int(node.clock.split(":")[1])
                if sessions.context is None and name.lower() not in _LEGACY_CALENDAR_LEAVES:
                    # IsInUniverse, SessionId (SessionOpen/High/Low: [PY] raises, a period spans several sessions) and
                    # the other fields: not on the legacy clock
                    from photontest.engine.rust.dispatch import RustUnsupported
                    raise RustUnsupported(f"calendar leaf {node.op} on a Weekly/Monthly clock of a Daily test is not "
                                          "supported yet")
                if sessions.context is None and (k, j) not in calendars:
                    # Row 37: a Weekly/Monthly clock of a Daily test runs [PY]'s legacy plan; its unscheduled path
                    # (expression_preparation) stamps each period with its closing day, calendar fields and
                    # BarDateTime alike (the core's own 1w calendar above, R1.4, does the same on ISO weeks); one
                    # plan for every symbol
                    if ("legacy", k) not in calendars:
                        from photontest.engine.rust.source_cache import level_unique
                        days = pd.DatetimeIndex(sorted(level_unique(sessions.frame.index, 0)))
                        if days.tz is not None and str(days.tz) not in ("UTC", "Etc/UTC"):
                            from photontest.engine.rust.dispatch import RustUnsupported
                            raise RustUnsupported(f"calendar leaf {node.op} on a Weekly/Monthly clock of a Daily test "
                                                  f"with a {days.tz} source index is not supported yet")
                        owner = np.asarray(sessions.plans[k].higher_timeframe_row_index, dtype=np.int64)
                        # each period's closing day ([PY] daily_dates[rows[-1]], as _legacy_daily_clocks' periods)
                        closing = days[[np.flatnonzero(owner == period)[-1] for period in range(int(owner.max()) + 1)]]
                        calendars["legacy", k] = {**build_bar_context_vectors(closing),
                                                  "BarDateTime": _bar_datetime(closing)}
                    calendars[k, j] = calendars["legacy", k]
                if sessions.context is not None and sessions.producers and k in sessions.producers and \
                        aliases.get(name, name) == "BarDateTime":
                    # Row 5's supplied Daily calendar has no BarDateTime ([PY] stamps the supplied period ends):
                    # not compared yet
                    from photontest.engine.rust.dispatch import RustUnsupported
                    raise RustUnsupported("BarDateTime on the supplied Daily clock (Import Parent without a Session) "
                                          "is not supported yet")
                if (k, j) not in calendars:
                    si = next(si for si, value in enumerate(sessions.strategy_ids) if value == k) if k in sessions.strategy_ids else None
                    key = next(key for key, value in sessions.clock_ids.items() if value == k)
                    if sessions.producers and k in sessions.producers:
                        # Row 5: [PY] _supplied_daily_context's calendar of the supplied session labels
                        # (history prefix included), build_bar_context_vectors(all_labels)
                        calendars[k, j] = sessions.producers[k][j][0]
                        calendar = calendars[k, j]
                        windows = None
                    elif not key[0] and not sessions.context.metadata.calendar:
                        # An unnamed first-observed clock (D17/Q6): [PY]'s observed-prefix calendar fields
                        # (expression_preparation, view None).
                        from photontest.engine.expression_preparation import _first_observed_bar_context
                        calendar = _first_observed_bar_context(sessions.plans[k], sessions.context)
                        calendar["BarDateTime"] = _bar_datetime(sessions.plans[k].scheduled_period_ends,
                                                                sessions.context.calendar_timezone)
                        windows = None
                    elif not key[0]:
                        windows = sessions.context.trading_windows
                    elif si is None:
                        from photontest.engine.source_clock import resolve_named_symbol_windows
                        if k not in named_windows:
                            named_windows[k] = resolve_named_symbol_windows(sessions.context, data["symbols"], key[0], options)
                        windows = named_windows[k][j]
                    else:
                        symbol_windows = sessions.context.strategy_symbol_windows[si]
                        windows = symbol_windows[j] if symbol_windows else sessions.context.strategy_windows[si]
                    if windows is not None:
                        ends = pd.to_datetime(_clock_symbol_plan(sessions.clocks[k], j)["ends"], unit="ms", utc=True)
                        calendar = build_scheduled_bar_context(ends, trading_windows=windows,
                                                              calendar_timezone=sessions.context.calendar_timezone or "UTC")
                        # R1.4: the period's own end, before the Daily session date below replaces BarDate
                        calendar["BarDateTime"] = _bar_datetime(ends, sessions.context.calendar_timezone or "UTC")
                    if key[1] == "1d" and (k, j) not in calendars:
                        daily = build_bar_context_vectors(pd.to_datetime(calendar["SessionId"].astype(str), format="%Y%m%d"))
                        for name in ("BarDate", "DayOfWeek", "DateMonth", "DateYear", "Day"):
                            calendar[name] = daily[name]
                    calendars[k, j] = calendar
                calendar = calendars[k, j]
                row = slice(None)
            elif node.clock == "1d" and _daily_word(node, options):
                calendar = _daily_calendar(calendars, data, options, name)
                row = slice(None)
            elif node.clock == "1w" and str(options.get("timeframe") or "1d").lower() == "1d" and \
                    node.op.removeprefix("synth:") in {"date", "bardate", "dayofweek", "day", "month", "year",
                                                       "datemonth", "dateyear", "bardatetime"}:
                _week_calendar(calendars, data, sessions, node.op)
                calendar = calendars["1w"]
                row = slice(None)
            elif node.clock:
                from photontest.engine.rust.dispatch import RustUnsupported
                raise RustUnsupported(f"calendar leaf {node.op} on {node.clock} is not supported yet")
            else:
                calendar, row = base, data["rows"][a:b]
            leaf_name = str(node.attr) if node.op == "calendar" else node.op.removeprefix("synth:")
            if leaf_name in {"hour", "minute"}:
                values = np.asarray(calendar["BarTime"])
                values = values // 100 if leaf_name == "hour" else values % 100
            elif leaf_name == "is_in_universe" and node.clock.startswith("named:") and \
                    {"supplied", "producer"} & _clock_symbol_plan(sessions.clocks[int(node.clock.split(":")[1])], j).keys():
                plan = _clock_symbol_plan(sessions.clocks[int(node.clock.split(":")[1])], j)
                supplied = plan.get("supplied") or plan["producer"]
                values = np.isfinite(np.array([r[3] for r in supplied], dtype=np.float64))
                row = slice(None)
            elif leaf_name == "is_in_universe" and node.clock.startswith("named:"):
                plan = _clock_symbol_plan(sessions.clocks[int(node.clock.split(":")[1])], j)
                owner = np.asarray(plan["owner"], dtype=np.int64)[np.asarray(data["rows"][a:b])]
                real = np.logical_and.reduce([np.isfinite(data[f][a:b]) for f in "OHLCV"])
                periods = len(plan["ends"])
                inside = owner >= 0
                rows_in = np.bincount(owner[inside], minlength=periods)[:periods]
                real_in = np.bincount(owner[inside & real], minlength=periods)[:periods]
                every = np.bincount(np.asarray(plan["owner"], dtype=np.int64)[np.asarray(plan["owner"]) >= 0],
                                    minlength=periods)[:periods]
                values = (np.asarray(plan["complete"], dtype=bool)
                          & ((real_in > 0) if plan["daily"] else (real_in == every) & (rows_in == every)))
                row = slice(None)
            elif leaf_name == "is_in_universe":
                values = np.isfinite(data["C"][a:b])
                row = slice(None)
            else:
                values = calendar[aliases.get(leaf_name, leaf_name)]
            columns.append(np.asarray(values, dtype=np.float64)[row].tolist())
        out[ident] = columns
    return out
