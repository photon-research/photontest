"""Orders mode: the orders a backtest would place on the next bar (plan section 6).

A finished backtest cannot say what it would do next: some decisions only exist
once a row of the next period exists (scheduled clocks, first-observed daily,
weekly and monthly clocks, EndOf* flags, which are always 1 on the last row), and
stop and limit entries are created inside the bar that fills them. Orders mode
therefore appends one synthetic next bar and runs the ordinary pipeline over it.
By default the Python loop runs the synthetic bar. An explicit ``core="rust_only"``
runs the market-only subset on Rust. On the synthetic bar:

- market entries and exits fill at the synthetic price through the normal path,
  so slots, cash and sizing follow the backtest, and each fill is an order;
- the zero-volume gate (``allow_no_volume=False``, ``rt_skip_zero_volume_fills``) applies to
  real fills only, so the copied volume does not veto an order (H-70); a ``max_volume_participation``
  cap still sizes from that last real row, so after a zero-volume row it refuses the entry;
- stop and limit orders, entries and exits, are recorded as resting orders and
  never checked against the synthetic bar; they hold capacity as the normal
  working-order rule says;
- end-of-data effects (``liquidate_on_end``) are skipped.

The synthetic bar, per symbol that has the last bar: O, H, L and C are the last
close, V is the last volume, other columns carry over from the last bar, and
corporate-action and roll columns are neutral. Quantities sized on the fill
price therefore use the last close.

Real next-bar orders are the ``boundary="open"`` market orders and the
``boundary="intraday"`` resting stop and limit orders. ``boundary="close"`` rows
are fills decided on the synthetic close; they are returned for inspection, not
to be sent. Each order has an ``order_key`` (``engine.step_inputs.order_key``:
owner, symbol, target bar, action, buy/sell, type) that a later run's
``fill_corrections`` names it by.

For live cycles (live plan L2) the result also carries the book before the next
bar (``positions``, one row per owner and symbol) and ``targets``: per owner and
symbol the quantity held and the target after the next bar's open market
orders, with each symbol's net target, so a net position that flips through
zero across owners keeps who holds what. Resting stop and limit orders are
conditional and stay out of the targets.

An Orders run inside a ``StepSession`` (``StepSession(lambda end:
emit_next_bar_orders(...))``) resumes from the session's snapshot like any run,
so a live cycle is "advance one bar, read the orders"; the run options
``seed``, ``fill_corrections`` and ``account_value`` (``engine.step_inputs``)
carry reality into it.

A live step or its replay on the Rust core (the private run option ``_live_step``, set only by
``photontest_live.cycle_log.step_options``) gets a slim ``result``: one row of ``strategy_name``, ``bar_dates``,
``engine_warning_details``, ``fallback_events``, ``allocator_trace`` (None) and ``core_path``; the orders, book and
seed are in the capture. Every other run, step inputs or not, returns the full result.

Stage 5 close inputs (``engine.step_inputs``): with ``close_decision_bar`` the
result's ``close_decisions`` holds that bar's close-phase decisions (columns
``_CLOSE_DECISION_COLUMNS``, one row per owner, symbol and action; exits carry the
held quantity and the position's entry bar and price, a valid-empty exit has
quantity 0); it is empty otherwise. With ``close_settlements``,
``basis["close_settlements"]`` lists each leg on the bars the run simulated:
``close_event``, ``owner``, ``symbol``, ``bar``, ``action``, ``settled``, ``status``
(applied or failed) and ``reason``. Neither adds rows to ``orders``.

A stop-limit entry is one row: ``order_type="stop_limit"`` with both
``stop_price`` and ``limit_price``, key type ``stop_limit``. Live sends it on a
PhotonOMS route for one bar; its fill corrections keep that key and cap the leg the
fill resolved to (a broker fill on a bar that missed the trigger books as the limit).

``price_entry_children`` (RTS Orders only, default off) adds the same-day
ExitStop/ExitLimit children of each resting stop or limit entry row: one row per
priced level with ``action="exit"``, the entry's ``side``, ``order_type`` "stop" or
"limit", ``boundary="intraday"``, the entry's ``quantity`` and ``determined``,
``attached=True``, the level in ``stop_price`` or ``limit_price``, priced as if
the entry filled at its order price (limit, else stop) from the last real bar's
formula row; the parent is the entry row with the same strategy and symbol. With it
off nothing is evaluated; live cycles never set it (cycle output drops
``attached``, so the rows must not reach it). ``entry_children_refusal`` names the
strategies it cannot price; the run raises before it starts.

Non-goals: submitting orders; fill-time price-entry capacity, spill remainders,
Day orders and same-bar re-entry (the open semantics of plan section 6). The
driver refuses the loop features whose orders it does not record.
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterator

import numpy as np
import pandas as pd

from photontest.bar_context import (
    _calendar_timezone,
    compute_session_ids,
    engine_session_ids,
    resolve_calendar_trading_windows,
)
from photontest.dsl_field_contract import STRATEGY_EXPRESSION_FIELDS, target_event_formulas
from photontest.engine.source_clock import _source_timeframe
from photontest.engine.step_inputs import order_key
from photontest.engine.strategy_clock import _INTRADAY_TIMEFRAME_MINUTES, _normalize_timeframe_code

__all__ = [
    "NextBarOrders", "OrdersCapture", "append_synthetic_bar", "emit_next_bar_orders",
    "entry_children_refusal", "next_bar_orders", "next_bar_timestamp", "prepare_run",
]

# Corporate actions and rolls happen on a real bar; the synthetic bar has none.
_NEUTRAL_EVENT_COLUMNS = {
    "split_ratio": 1.0,
    "dividend": 0.0, "dividends": 0.0, "Dividends": 0.0, "DIV": 0.0,
    "futures_roll_cost": 0.0, "FuturesRollCost": 0.0,
}
# Items whose value on a bar depends on whether the next bar starts a new period.
_PERIOD_ITEMS = re.compile(r"\b(EndOf(?:Day|Week|Month|Quarter|Year)|BarsLeft|DateBars)\b", re.IGNORECASE)
_COLUMNS = [
    "timestamp", "strategy", "symbol", "action", "side", "order_type", "boundary",
    "quantity", "reference_price", "stop_price", "limit_price", "attached", "determined",
    "order_key", "origin_key", "last_bar",
]
_POSITION_COLUMNS = ["owner", "symbol", "quantity", "entry_ts", "entry_price"]
_TARGET_COLUMNS = ["symbol", "owner", "held", "target", "net_target"]
_CLOSE_DECISION_COLUMNS = ["bar", "owner", "symbol", "action", "side", "quantity", "price", "held",
                           "entry_ts", "entry_price", "order_key"]


@dataclass(frozen=True)
class NextBarOrders:
    """Orders for the bar after the data's last bar.

    ``orders`` has one row per order (columns ``_COLUMNS``). ``undetermined`` maps
    a strategy name to the reason its orders depend on an uncertain next period.
    ``without_bar`` lists positions and working entries on symbols that have no
    last bar, so no synthetic bar and no orders. ``basis`` states how the
    synthetic bar and the quantities were formed, and includes completed
    account cash when captured. ``positions`` is the book
    before the next bar (signed quantities, entry bar and execution price);
    ``targets`` adds each owner's quantity after the next bar's open market
    orders and the symbol's net target.

    An order's key names the next bar. Its origin key names its first live bar
    and its last bar is the expiry label, when the clock supplies one.

    Target strategies share these fields: signed owner positions come from
    their actual per-symbol side, and each target fill's FIFO close/open legs
    produce ordinary exit/entry market rows with the same stable order keys.
    """

    timestamp: pd.Timestamp
    timestamp_rule: str
    last_timestamp: pd.Timestamp
    orders: pd.DataFrame
    undetermined: dict[str, str]
    without_bar: pd.DataFrame
    basis: dict[str, Any]
    result: Any
    positions: pd.DataFrame
    targets: pd.DataFrame
    # Feature-provider outputs on the data's last two bars, as the run computed them:
    # {"symbols": [...], "rows": {timestamp: {name_lower: values}}}; None without providers.
    feature_values: dict[str, Any] | None = None
    # The close_decision_bar's close-phase decisions (engine.step_inputs); empty without it.
    close_decisions: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=_CLOSE_DECISION_COLUMNS))
    # A live weights step's blocks, one per weights column (``photontest.tree._live``); None otherwise.
    weights: dict[str, Any] | None = None
    # A live step's series inputs: {name: facts} (``OrdersCapture.series``); None without series.
    series: dict[str, Any] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Pickled (a live checkpoint) without ``weights`` or ``series`` when there are none, so other books' state
        is unchanged."""
        state = dict(self.__dict__)
        for name in ("weights", "series"):
            if state.get(name) is None:
                state.pop(name, None)
        return state


def _wall(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_localize(None) if ts.tz is not None else ts


def next_bar_timestamp(
    dates: pd.DatetimeIndex,
    *,
    timeframe: str,
    bars_per_session: int | None = None,
    calendar: str | None = None,
    session_boundary_time: str | None = None,
    timezone: str | None = None,
) -> tuple[pd.Timestamp, str, bool]:
    """Return ``(timestamp, rule, certain)`` for the bar after ``dates[-1]``.

    Day steps are in wall time of ``timezone`` (else the data's own), so a DST
    change cannot shift a label; a step inside a session is in real time. Without a calendar, weekday guesses may land on
    holidays and an unfinished intraday session may already be at a half-day
    close. Those guesses are uncertain; a supplied calendar or an observed
    every-day market establishes the next timestamp.
    """
    dates = pd.DatetimeIndex(dates).sort_values().unique()
    data_tz = dates.tz
    local = dates.tz_convert(timezone) if data_tz is not None and timezone else dates
    wall = local.tz_localize(None) if local.tz is not None else local

    def back(ts: pd.Timestamp) -> pd.Timestamp:
        if local.tz is None:
            return ts
        return ts.tz_localize(local.tz, ambiguous="raise", nonexistent="raise").tz_convert(data_tz)

    every_day = bool((wall.day_of_week == 5).any() and (wall.day_of_week == 6).any())
    if timeframe == "1d":
        day = wall[-1].normalize()
        certain = True
        if calendar:
            sessions = _calendar_sessions(calendar, day, days=20).index.normalize()
            next_day, rule = sessions[sessions > day][0], f"calendar:{calendar}"
        elif every_day:
            next_day, rule = day + pd.Timedelta(days=1), "every_day"
        else:
            next_day, rule = day + pd.offsets.BDay(1), "business_day"
            certain = False
        return back(next_day + (wall[-1] - day)), rule, certain
    if timeframe not in _INTRADAY_TIMEFRAME_MINUTES:
        raise ValueError(
            f"Orders mode cannot derive the next {timeframe!r} bar; pass next_timestamp"
        )
    step = pd.Timedelta(minutes=_INTRADAY_TIMEFRAME_MINUTES[timeframe])
    if every_day:
        return dates[-1] + step, "every_day", True
    if calendar:
        return _next_calendar_intraday_bar(calendar, local, step), f"calendar:{calendar}", True
    session_ids = compute_session_ids(local, session_boundary_time=session_boundary_time)
    in_last = session_ids == session_ids[-1]
    certain = bars_per_session is not None
    if certain:
        limit = int(bars_per_session)
    else:
        limit = int(np.max(np.unique(session_ids, return_counts=True)[1]))
    if int(np.count_nonzero(in_last)) < limit:
        # Inside a session the next bar is one step later in real time (naive data: wall time).
        return dates[-1] + step, "same_session", False
    # The trade date is the date of the session's last bar, so an overnight
    # session that ends on Friday reopens on Sunday evening.
    trade_date = wall[-1].normalize()
    first_bar = trade_date + pd.offsets.BDay(1) + (wall[in_last][0] - trade_date)
    return back(first_bar), "next_business_day_session", False


@lru_cache(maxsize=32)
def _calendar_sessions(calendar: str, start: pd.Timestamp, *, days: int) -> pd.DataFrame:
    import pandas_market_calendars as mcal

    schedule = mcal.get_calendar(calendar).schedule(
        start_date=(start - pd.Timedelta(days=5)).date(),
        end_date=(start + pd.Timedelta(days=days)).date(),
    )
    if schedule.empty:
        raise ValueError(f"calendar {calendar!r} has no sessions near {start}")
    return schedule


def _next_calendar_intraday_bar(
    calendar: str, dates: pd.DatetimeIndex, step: pd.Timedelta
) -> pd.Timestamp:
    """The next bar inside the last bar's session, else the next session's first bar.

    A session's first bar sits where the last session's first bar sat relative
    to its open, so session-aligned and clock-aligned bars both work.
    """
    if dates.tz is None:
        raise ValueError("Orders mode with a calendar needs timezone-aware intraday timestamps")
    last = dates[-1]
    schedule = _calendar_sessions(calendar, last.tz_convert("UTC").tz_localize(None).normalize(), days=20)
    opens = pd.DatetimeIndex(schedule["market_open"]).tz_convert(dates.tz)
    closes = pd.DatetimeIndex(schedule["market_close"]).tz_convert(dates.tz)
    current = int(np.searchsorted(opens, last, side="right")) - 1
    if current < 0 or last > closes[current]:
        raise ValueError(f"the last bar {last} is outside calendar {calendar!r} sessions")
    first_bar = dates[dates >= opens[current]][0]
    offset = first_bar - opens[current]
    if last + step <= closes[current] and last + step - offset < closes[current]:
        return last + step
    return opens[current + 1] + offset


# A session_close exit's live route, timed from the session's close (photontest_live/domain/venue.py
# close_decision_times: the MOC send deadline M and the market-order budget X).
SESSION_CLOSE_MOC_LEAD = pd.Timedelta(minutes=11, seconds=30)
SESSION_CLOSE_MARKET_LEAD = pd.Timedelta(minutes=3)


def session_close_ranges(
    dates: pd.DatetimeIndex, sessions: np.ndarray, options: dict[str, Any], *, orders: bool,
) -> tuple[list[tuple[int, int]], pd.Timestamp | None, np.ndarray]:
    """Regular-session row ranges, the scheduled close of an unfinished Orders tail, and each row's
    session_close route (owner 608): how an exit decided on that row fills, the same way live sends it, by the
    time its bar ends. 0: at the session close (live: a MOC before close - 11:30); 1: at the next bar's open (live:
    a market order until close - 3:00); 2: at the next session's open (live: held to the next open)."""
    routes = np.zeros(len(dates), dtype=np.int8)
    if not len(dates):
        return [], None, routes
    starts = np.r_[0, np.flatnonzero(sessions[1:] != sessions[:-1]) + 1]
    stops = np.r_[starts[1:], len(dates)]
    ranges = [(int(first), int(stop)) for first, stop in zip(starts, stops)]
    timeframe = options.get("timeframe", "1d")
    calendar = options.get("calendar")
    step = pd.Timedelta(minutes=_INTRADAY_TIMEFRAME_MINUTES[timeframe])
    end_label = options.get("bar_label") in {"end", "close"}
    pending = None
    closes = []
    if calendar:
        civil = pd.to_datetime(sessions[starts].astype(str), format="%Y%m%d")
        windows = resolve_calendar_trading_windows(calendar, civil.min(), civil.max())
        bounds = windows.groupby("session_id").agg({"start": "min", "end": "max"})
        original_tz = dates.tz
        if dates.tz is None:
            dates = dates.tz_localize(_calendar_timezone(calendar))
        ranges = []
        for first, stop in zip(starts, stops):
            session = sessions[first]
            if session not in bounds.index:
                continue
            start, end = bounds.loc[session]
            left = max(first, dates.searchsorted(start, side="right" if end_label else "left"))
            right = min(stop, dates.searchsorted(end, side="right" if end_label else "left"))
            if left < right:
                ranges.append((int(left), int(right)))
                closes.append(end)
                if orders and stop == len(dates):
                    anchor = dates[left]
                    last_bar = end if end_label else anchor + ((end - anchor - pd.Timedelta(1, "ns")) // step) * step
                    if dates[-1] < last_bar:
                        pending = last_bar.tz_convert(dates.tz)
                        if original_tz is None:
                            pending = pending.tz_localize(None)
    else:
        # No calendar: a session closes when its last bar ends (an unfinished Orders tail: its scheduled last bar).
        closes = [dates[stop - 1] for _, stop in ranges]
        if orders:
            from photontest.timeframe import make_timeframe_config

            first, stop = ranges[-1]
            bars = options.get("bars_per_session") or max(
                (end - start for start, end in ranges[:-1]),
                default=make_timeframe_config(timeframe=timeframe, market=options.get("market") or "equity").bars_per_session,
            )
            last_bar = dates[first] + (int(bars) - 1) * step
            if dates[-1] < last_bar:
                pending = last_bar
                closes[-1] = last_bar
        closes = [close if end_label else close + step for close in closes]
    for (first, stop), close in zip(ranges, closes):
        ends = dates[first:stop] if end_label else dates[first:stop] + step
        routes[first:stop] = np.where(ends < close - SESSION_CLOSE_MOC_LEAD, 0,
                                      np.where(ends < close - SESSION_CLOSE_MARKET_LEAD, 1, 2))
    return ranges, pending, routes


def append_synthetic_bar(frame: pd.DataFrame, timestamp: pd.Timestamp,
                         *, terminal_symbols: set[str] | None = None) -> pd.DataFrame:
    """Append a synthetic bar for the symbols that can trade past the last real row."""
    columns = {str(c).lower(): c for c in frame.columns}
    names = {key: columns.get(key.lower()) or columns.get(full) for key, full in
             (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"), ("V", "volume"))}
    if any(value is None for value in names.values()):
        raise ValueError("Orders mode needs O/H/L/C/V (or open/high/low/close/volume) columns")
    dates = frame.index.get_level_values(0)
    last = frame[dates == dates.max()]
    if terminal_symbols:
        eligible = ~last.index.get_level_values(1).map(str).isin(terminal_symbols)
        if eligible.any():
            last = last.loc[eligible]
        else:
            # Preserve the Orders timestamp even when every symbol settled.
            last = pd.DataFrame(np.nan, index=last.index[:1], columns=last.columns)
    bar = last.copy()
    for key in ("O", "H", "L"):
        bar[names[key]] = last[names["C"]]
    for column, neutral in _NEUTRAL_EVENT_COLUMNS.items():
        if column in bar.columns:
            bar[column] = neutral
    bar.index = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex([timestamp] * len(bar)), bar.index.get_level_values(1)],
        names=frame.index.names,
    )
    extended = pd.concat([frame, bar])
    extended.attrs = dict(frame.attrs)
    return extended


def _pad_option_rows(options: dict[str, Any]) -> None:
    """Row-aligned event inputs passed as options get one neutral row (run_backtest refuses
    options cash flows, MM-13)."""
    if options.get("split_matrix") is not None:
        split = np.asarray(options["split_matrix"], dtype=np.float64)
        options["split_matrix"] = np.vstack([split, np.ones((1, split.shape[1]))])


def _session_dependent(
    strategy: Any, base_timeframe: str, library: dict[str, Any] | None = None
) -> str | None:
    clock = getattr(strategy, "decision_timeframe", None)
    if clock is not None and str(clock) != base_timeframe:
        return f"decision clock {clock} on a {base_timeframe} base"
    reached = [str(getattr(strategy, field, "") or "")
               for field in (*STRATEGY_EXPRESSION_FIELDS, "daily_setup")]
    reached += [text for _, text in target_event_formulas(strategy)]
    pending = {str(name): str(text) for name, text in (library or {}).items() if isinstance(text, str)}
    while True:  # library items the strategy reaches, directly or through other items
        used = [name for name in pending
                if any(re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE) for text in reached)]
        if not used:
            break
        reached.extend(pending.pop(name) for name in used)
    match = next((m for m in map(_PERIOD_ITEMS.search, reached) if m), None)
    return f"uses {match.group(1)}" if match else None


def entry_children_refusal(
    strategy: Any,
    *,
    entry_time: str | None,
    exit_stop_time: str,
    exit_limit_time: str,
    prior_bar_levels: bool,
    same_bar_exits: bool,
) -> str | None:
    """Why ``price_entry_children`` cannot price this compiled strategy's children, else None.

    None also when the strategy has no stop or limit entry or no ExitStop/ExitLimit.
    Supported: an unclocked intraday stop or limit entry (not stop-limit) whose
    intraday ExitStop/ExitLimit levels read bar data and FillPrice only, from the
    completed bar, and close the whole position.
    """
    if getattr(strategy, "is_tracker", False):
        return None
    stop_entry = getattr(strategy, "entry_stop", None) is not None
    limit_entry = getattr(strategy, "entry_limit", None) is not None
    families = [
        family for family in ("stop", "limit")
        if any(getattr(strategy, f"exit_{family}{suffix}", None) is not None
               for suffix in ("_matrix", "_ast", "_fallback_ast"))
    ]
    if not (stop_entry or limit_entry) or not families:
        return None
    if stop_entry and limit_entry:
        return "stop-limit entries (native child pricing is unknown)"
    if entry_time not in (None, "intraday"):
        return f"entry time {entry_time} (only intraday stop or limit entries)"
    if any(getattr(strategy, name, None) is not None
           for name in ("entry_source_rows", "execution_source_rows", "next_open_source_rows")):
        return "a strategy clock"
    if not prior_bar_levels:
        return "exit levels read the current bar (exit_order_expr_timing current_bar)"
    if not same_bar_exits:
        return "same-bar exits are off"
    for family in families:
        label = f"Exit{family.title()}"
        mode = exit_stop_time if family == "stop" else exit_limit_time
        if mode != "intraday":
            return f"{label} time {mode} (only intraday)"
        for ast in (getattr(strategy, f"exit_{family}_ast", None),
                    getattr(strategy, f"exit_{family}_fallback_ast", None)):
            reads = _position_state_reads(ast)
            if reads:
                return f"{label} reads position state ({', '.join(reads)})"
        quantity = getattr(strategy, f"exit_{family}_qty_ast", None)
        if quantity is None:
            quantity = getattr(strategy, "exit_qty_ast", None)
        if quantity is not None and not _whole_quantity(quantity):
            return f"{label} closes a partial or formula quantity"
    return None


def _position_state_reads(ast: Any) -> list[str]:
    """Runtime state other than FillPrice that a compiled level reads."""
    from photontest.engine import codes
    from photontest.engine.types import FlatExpr

    if ast is None:
        return []
    if isinstance(ast, FlatExpr):
        runtime = {value: name[len("OP_RUNTIME_"):].lower() for name, value in vars(codes).items()
                   if name.startswith("OP_RUNTIME_") and isinstance(value, int)}
        ops = {int(op) for op in ast.node_ops[: int(ast.n_nodes)]}
        return sorted(runtime[op] for op in ops if op in runtime and op != codes.OP_RUNTIME_FILL_PRICE)
    from photontest.dsl_field_contract import canonical_runtime_identifier
    from photontest.engine.compiler import _RUNTIME_TRADE_ALIAS_NAMES, _RUNTIME_VAR_TO_OPCODE
    from photontest.expr_ast import Variable, walk

    reads = set()
    for node in walk(ast):
        if isinstance(node, Variable):
            name = str(node.name).lower()
            runtime = (canonical_runtime_identifier(name) is not None or name in _RUNTIME_VAR_TO_OPCODE
                       or name in _RUNTIME_TRADE_ALIAS_NAMES)
            if runtime and name not in {"fill_price", "fillprice"}:
                reads.add(str(node.name))
    return sorted(reads)


def _whole_quantity(ast: Any) -> bool:
    """A constant exit quantity of at least 100% (the engine clips it to the position)."""
    from photontest.engine import codes
    from photontest.engine.types import FlatExpr
    from photontest.expr_ast import Number

    if isinstance(ast, FlatExpr):
        return (int(ast.n_nodes) == 1 and int(ast.node_ops[0]) == codes.OP_CONST
                and float(ast.node_values[0]) >= 1.0)
    return isinstance(ast, Number) and float(ast.value) >= 1.0


class OrdersCapture:
    """One backtest run's next-bar orders, filled in by ``engine.run.run_backtest``."""

    def __init__(self, next_timestamp: Any | None = None, *, price_entry_children: bool = False) -> None:
        self.next_timestamp = next_timestamp
        self.price_entry_children = bool(price_entry_children)
        self.events: list[dict[str, Any]] = []
        self.timestamp: pd.Timestamp | None = None
        self.timestamp_rule = ""
        self.last_timestamp: pd.Timestamp | None = None
        self.timeframe = ""
        self.undetermined: dict[str, str] = {}
        self.seed: dict[str, Any] | None = None
        self.completed_cash: float | None = None
        self.feature_values: dict[str, Any] | None = None
        self.close_events: list[dict[str, Any]] = []  # close decisions and settlement legs
        self.settlement_input = False
        # A live weights step (``photontest.columns``): each weights column's block, and per reading alias the
        # decision rows its owners are reduce-only on (the Rust glue's ``target_reduce_only``).
        self.weights: dict[str, dict[str, Any]] = {}
        self.weights_reduce_only: dict[str, list[str]] = {}
        # A live step's series inputs (``photontest.series``): per name the decision row's facts (date, value, asof
        # used and whether it was stale).
        self.series: dict[str, dict[str, Any]] = {}

    def prepare(self, strategies: Any, data: Any, options: dict[str, Any] | None) -> tuple[pd.DataFrame, dict[str, Any]]:
        from photontest.engine.run import coerce_strategies

        if self.timestamp is not None:
            raise RuntimeError("an Orders request covers exactly one backtest run")
        if not (isinstance(data, pd.DataFrame) and isinstance(data.index, pd.MultiIndex)):
            raise ValueError("Orders mode needs a (date, symbol) MultiIndex DataFrame")
        opts = dict(options or {})
        dates = pd.DatetimeIndex(pd.to_datetime(data.index.get_level_values(0).unique())).sort_values()
        last = dates[-1]
        for key in ("analysis_end", "end_date"):
            if opts.get(key) is not None:
                if pd.Timestamp(opts[key]) < _wall(last).normalize():
                    raise ValueError(f"options[{key!r}] ends before the data; Orders mode needs the last bar")
                opts.pop(key)
        source_tf, _ = _source_timeframe(data, opts, required=False)
        timeframe = source_tf or _normalize_timeframe_code(opts.get("timeframe", "1d"), field_name="timeframe")
        self.dates = dates
        self.bar_label = opts.get("bar_label") or data.attrs.get("bar_label")
        self.clock = {
            "timeframe": timeframe,
            "bars_per_session": opts.get("bars_per_session"),
            "calendar": opts.get("calendar") or data.attrs.get("calendar"),
            "session_boundary_time": opts.get("session_boundary_time"),
            "timezone": opts.get("timezone") or data.attrs.get("timezone"),
        }
        if self.next_timestamp is not None:
            timestamp, rule, certain = pd.Timestamp(self.next_timestamp), "supplied", True
            if timestamp <= last:
                raise ValueError(f"next_timestamp {timestamp} is not after the last bar {last}")
        else:
            timestamp, rule, certain = next_bar_timestamp(dates, **self.clock)
        if not certain:
            for strategy in coerce_strategies(strategies)[0]:
                reason = _session_dependent(strategy, timeframe, opts.get("library"))
                if reason:
                    self.undetermined[str(getattr(strategy, "name", ""))] = (
                        f"next bar's period uncertain ({rule}) and {reason}"
                    )
        self.timestamp, self.timestamp_rule = timestamp, rule
        self.last_timestamp, self.timeframe = last, timeframe
        opts["_orders_bar_sink"] = self.events.append
        opts.pop("_close_sink", None)  # set here only, never by callers
        if opts.get("close_decision_bar") is not None or opts.get("close_settlements"):
            opts["_close_sink"] = self.close_events.append
        self.settlement_input = bool(opts.get("close_settlements"))
        opts.pop("_orders_entry_children", None)  # set here only, never by callers
        if self.price_entry_children:
            opts["_orders_entry_children"] = True
        _pad_option_rows(opts)
        terminal_symbols = set()
        for symbol, info in (opts.get("instrument_metadata_by_symbol") or {}).items():
            delist = info.get("delist_date", info.get("DelistDate"))
            delist_day = pd.to_datetime(delist, errors="coerce").date() if delist not in (None, "") else None
            # Terminal only when the next bar falls after the delist day: an intraday bar later the same day trades.
            if delist_day == last.date() and pd.Timestamp(timestamp).date() > delist_day:
                terminal_symbols.add(str(symbol))
        data_bar = timestamp if dates.tz is None else timestamp.tz_convert(dates.tz)
        return append_synthetic_bar(data, data_bar, terminal_symbols=terminal_symbols), opts

    def orders(self, result: Any = None) -> NextBarOrders:
        if self.timestamp is None:
            raise RuntimeError("no backtest ran under this Orders request")
        rows: list[dict[str, Any]] = []
        without_bar: list[dict[str, Any]] = []
        positions: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str]] = set()
        data_bar = self.timestamp if self.dates.tz is None else self.timestamp.tz_convert(self.dates.tz)
        future_bars: list[pd.Timestamp | None] = [data_bar]
        origins: dict[pd.Timestamp, pd.Timestamp] = {}
        day_expiry = None
        undetermined = dict(self.undetermined)
        for event in self.events:
            if event["action"] == "note":
                undetermined.setdefault(event["strategy"], event["reason"])
        for event in self.events:
            if event["action"] == "seed":
                self.seed = event["seed"]
                self.completed_cash = event["completed_cash"]
                continue
            if event["action"] == "note" or event["tracker"]:
                continue
            if event["action"] == "book":
                positions.append({
                    "owner": event["strategy"],
                    "symbol": event["symbol"],
                    "quantity": event["quantity"] if event["side"] == "long" else -event["quantity"],
                    "entry_ts": event["entry_ts"],
                    "entry_price": event["entry_price"],
                })
                continue
            if event["action"] == "no_bar":
                without_bar.append({key: event[key] for key in ("strategy", "symbol", "side", "order_type", "quantity")})
                continue
            if event["quantity"] <= 0.0:
                continue
            key = (event["strategy"], event["symbol"], event["action"], event["order_type"])
            if event["boundary"] == "intraday":
                # Existing positions are checked before and after allocation; the first check rules.
                if key in seen:
                    continue
                seen.add(key)
            stop = event.get("stop_price")
            limit = event.get("limit_price")
            if event["action"] == "exit" and event["order_type"] in {"stop", "limit"}:
                stop = event["price"] if event["order_type"] == "stop" else None
                limit = event["price"] if event["order_type"] == "limit" else None
            side = "buy" if (event["side"] == "long") == (event["action"] == "entry") else "sell"
            session_close = event["boundary"] == "session_close"
            origin = event.get("origin_bar", self.timestamp)
            if session_close:
                decision = pd.Timestamp(event["decision_bar"])
                if decision not in origins:
                    origins[decision] = self.timestamp if decision == self.last_timestamp else next_bar_timestamp(
                        self.dates[:self.dates.searchsorted(decision, side="right")], **self.clock,
                    )[0]
                origin = origins[decision]
                last_bar = event["last_bar"]
            else:
                offset = event.get("expiry_offset", 0)
                if offset is None:
                    calendar = self.clock["calendar"]
                    if day_expiry is None and calendar and self.timeframe in _INTRADAY_TIMEFRAME_MINUTES:
                        dates = self.dates.append(pd.DatetimeIndex([data_bar]))
                        ids = engine_session_ids(dates, self.clock["session_boundary_time"], calendar=calendar,
                                                 timeframe=self.timeframe, bar_label=self.bar_label)
                        ranges, unfinished, _ = session_close_ranges(
                            dates, ids, {**self.clock, "bar_label": self.bar_label}, orders=True)
                        if ranges and ranges[-1][1] == len(dates):
                            day_expiry = unfinished if unfinished is not None else self.timestamp
                    last_bar = day_expiry
                else:
                    # The next-bar key may come from an explicit timestamp. Walk the same clock from there.
                    while len(future_bars) <= offset and future_bars[-1] is not None:
                        if self.timeframe != "1d" and self.timeframe not in _INTRADAY_TIMEFRAME_MINUTES:
                            break
                        dates = self.dates.append(pd.DatetimeIndex(future_bars))
                        try:
                            bar, rule, certain = next_bar_timestamp(dates, **self.clock)
                        except ValueError:  # this clock cannot place it (naive stamps with a calendar)
                            future_bars.append(None)
                            break
                        if self.dates.tz is not None:
                            bar = bar.tz_convert(self.dates.tz)
                        future_bars.append(bar if certain or rule == "same_session" else None)
                    last_bar = future_bars[offset] if offset < len(future_bars) else None
            origin = pd.Timestamp(origin)
            if origin.tz is not None and self.timestamp.tz is not None:
                origin = origin.tz_convert(self.timestamp.tz)
            if last_bar is not None and last_bar.tz is not None and self.timestamp.tz is not None:
                last_bar = last_bar.tz_convert(self.timestamp.tz)
            key_parts = (event["action"], side, event["order_type"])
            rows.append({
                "order_key": order_key(
                    event["strategy"], event["symbol"], self.timestamp, *key_parts,
                ),
                "origin_key": order_key(event["strategy"], event["symbol"], origin, *key_parts),
                "timestamp": self.timestamp,
                "last_bar": last_bar,
                "strategy": event["strategy"],
                "symbol": event["symbol"],
                "action": event["action"],
                "side": event["side"],
                "order_type": event["order_type"],
                "boundary": event["boundary"],
                "quantity": event["quantity"],
                "reference_price": event.get("price") if event["order_type"] == "market" else None,
                "stop_price": stop,
                "limit_price": limit,
                "attached": bool(event.get("attached", False)),
                "determined": session_close or (not event["synthetic"] and event["strategy"] not in undetermined),
            })
        basis = {
            "seed": self.seed,
            "synthetic_bar": "O=H=L=C=last close, V=last volume, other columns carried, events neutral",
            "quantity_price": "last close for quantities sized on the fill price",
            "timestamp_rule": self.timestamp_rule,
            "timeframe": self.timeframe,
            "determined": (
                "False when the order was decided, priced or sized on the synthetic bar's data, "
                "or its strategy is in `undetermined`"
            ),
        }
        if self.completed_cash is not None:
            basis["completed_cash"] = self.completed_cash
        if self.settlement_input:
            basis["close_settlements"] = [
                {key: value for key, value in event.items() if key != "kind"}
                for event in self.close_events if event["kind"] == "settlement"
            ]
        close_decisions = pd.DataFrame(
            [{key: event[key] for key in _CLOSE_DECISION_COLUMNS}
             for event in self.close_events if event["kind"] == "decision"],
            columns=_CLOSE_DECISION_COLUMNS,
        )
        orders = pd.DataFrame(rows, columns=_COLUMNS)
        orders["last_bar"] = pd.Series((row["last_bar"] for row in rows), dtype=object)
        book = pd.DataFrame(positions, columns=_POSITION_COLUMNS)
        return NextBarOrders(
            timestamp=self.timestamp,
            timestamp_rule=self.timestamp_rule,
            last_timestamp=self.last_timestamp,
            orders=orders,
            undetermined=undetermined,
            without_bar=pd.DataFrame(without_bar, columns=["strategy", "symbol", "side", "order_type", "quantity"]),
            basis=basis,
            result=result,
            positions=book,
            targets=_targets(book, orders),
            feature_values=self.feature_values,
            close_decisions=close_decisions,
            weights=self.weights or None,
            series=self.series or None,
        )


def _targets(book: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Per owner and symbol: held, after the next bar's open market orders, and the net."""
    held: dict[tuple[str, str], float] = {}
    for row in book.itertuples(index=False):
        held[(row.symbol, row.owner)] = float(row.quantity)
    target = dict(held)
    sent = orders[(orders["boundary"] == "open") & (orders["order_type"] == "market")]
    for row in sent.itertuples(index=False):
        sign = (1.0 if row.side == "long" else -1.0) * (1.0 if row.action == "entry" else -1.0)
        key = (row.symbol, row.strategy)
        held.setdefault(key, 0.0)
        target[key] = target.get(key, 0.0) + sign * float(row.quantity)
    net: dict[str, float] = {}
    for (symbol, _), quantity in target.items():
        net[symbol] = net.get(symbol, 0.0) + quantity
    return pd.DataFrame(
        [
            {"symbol": symbol, "owner": owner, "held": held[(symbol, owner)],
             "target": target[(symbol, owner)], "net_target": net[symbol]}
            for symbol, owner in sorted(target)
        ],
        columns=_TARGET_COLUMNS,
    )


_ACTIVE: ContextVar[OrdersCapture | None] = ContextVar("photontest_orders_mode", default=None)


@contextmanager
def next_bar_orders(
    *, next_timestamp: Any | None = None, price_entry_children: bool = False
) -> Iterator[OrdersCapture]:
    """Turn the one backtest run inside the block into an Orders run.

    Works for any caller of ``engine.run.run_backtest`` (research code, the
    managed run path): ``with next_bar_orders() as capture: ...`` then
    ``capture.orders()``.
    """
    capture = OrdersCapture(next_timestamp, price_entry_children=price_entry_children)
    token = _ACTIVE.set(capture)
    try:
        yield capture
    finally:
        _ACTIVE.reset(token)


def prepare_run(strategies: Any, data: Any, options: dict[str, Any] | None) -> tuple[Any, Any]:
    """Prepare the common input before core dispatch when an Orders request is active."""
    capture = _ACTIVE.get()
    if capture is None:
        return data, options
    return capture.prepare(strategies, data, options)


def record_feature_values(dates: Any, symbols: Any, outputs: dict[str, Any]) -> None:
    """Called by ``engine.run.run_backtest`` with the feature-provider outputs; keeps their rows on the
    last two bars (the decision bar and the synthetic one) for live exit protection."""
    capture = _ACTIVE.get()
    if capture is None or not outputs:
        return
    dates = list(dates)
    capture.feature_values = {
        "symbols": [str(symbol) for symbol in symbols],
        "rows": {pd.Timestamp(dates[row]): {str(name).lower(): np.array(matrix[row], copy=True)
                                           for name, matrix in outputs.items()}
                 for row in range(max(0, len(dates) - 2), len(dates))},
    }


def emit_next_bar_orders(
    strategies: Any,
    data: pd.DataFrame,
    initial_capital: float,
    options: dict[str, Any] | None = None,
    *,
    next_timestamp: Any | None = None,
    price_entry_children: bool = False,
) -> NextBarOrders:
    """Run the backtest over ``data`` plus one synthetic bar and return its orders."""
    from photontest.engine.run import run_backtest

    with next_bar_orders(next_timestamp=next_timestamp, price_entry_children=price_entry_children) as capture:
        result = run_backtest(strategies, data, initial_capital, options)
    return capture.orders(result)
