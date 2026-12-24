"""Live step inputs: seed, fill corrections, account value, stale symbols and close settlement.

These run options let a live cycle run the backtest engine on reality (L0 design
note 4.1, 4.2, 4.3, 4.4, 4.10; Stage 5 design v3 sections 2-3). Each input belongs
to one bar and acts inside that bar of the Python loop; the compiled core and the
Rust core run only the bars before the first input. A run without them is unchanged.

``seed``
    ``{"bar": ts, "positions": [...], "account_value": float | None}`` (or an
    object with those attributes). Each position has ``owner_key`` (strategy
    name), ``symbol``, signed ``quantity``, ``entry_ts`` and ``entry_price``.
    The caller supplies quantity, price, lots and carried lifecycle in the seed
    bar's split units, even if the entry predates a split. At
    the end of bar ``bar``, before its equity mark, the book of the real
    strategies is replaced by the seed without recording trades: a model
    position equal to its seed position (side, quantity, entry bar and entry
    execution price) is kept as it is; any other model position is removed and
    any other seed position is created, its bars held, trailing highs and lows
    and excursions rebuilt from the entry bar, the entry price and the price
    history. Seeding keeps each strategy's equity; the optional
    ``account_value`` then sets the account.

    Target positions may also contain ``lots``: FIFO rows with positive
    ``quantity``, ``entry_ts``, ``entry_price``, optional ``formula_price`` and
    ``entry_commission`` and signed accrued ``dividends``. They must reconcile
    to the position's quantity and execution basis. An identical held position keeps its lots when omitted;
    a changed position without lots starts with one seed lot. Optional seed
    ``prior_targets`` and ``working_orders`` replace real target owners' planner
    maps, as rows of ``owner_key``, ``symbol`` and signed ``quantity``; omitted
    maps retain the model's planner state. Real account positions never seed trackers.
    Optional ``per_owner_equity`` maps real owner names to their boundary equity,
    preserving sleeve capital when a deploy or panel expansion reopens simulation.
    The account-value input then applies any fresh broker-equity difference.

    A completed-boundary continuation may carry ``strategy_history`` by owner
    name: closed trades, last-trade facts, equity curves, equity peak/drawdown
    age, commission/carry totals and completed-bar entry/exit/win/loss counts
    and percentage accumulators. ``accounting_basis`` identifies the net
    reporting basis of that captured history. ``tracker_positions`` preserves the
    separate analytic tracker book without moving account cash. Position
    ``lifecycle`` carries original fill quantity, exit count, formula price,
    excursions, remaining entry costs and frozen per-contract futures collateral.
    These fields come from the Orders
    boundary capture; trade symbols and dates remain independent of panel
    indices. They preserve consumed decisions when simulation resumes there.

``fill_corrections``
    An iterable of fills, each with ``order_key`` (see ``order_key``),
    ``filled_quantity`` (final cumulative, >= 0), ``average_fill_price`` and
    optional ``physical_quantity`` (broker executions only, defaults to zero)
    (``photontest_live.reconcile.OrderFill`` has this shape). A bar named by any
    fill is covered: the live side reports every order it sent for that bar,
    zero fills included. On a covered bar an entry fills at most its order's
    filled quantity, and an entry with no fill (an order never sent) fills
    nothing, so a missed entry cannot free room for an unsent candidate. The
    broker's exit fills of a strategy's position on a bar (all order types, at
    their quantity-weighted price) that exceed the model's exits of it on that
    bar (all kinds) close the difference. A shortfall on an exit changes
    nothing: the model stays flat and the reconciler completes the exit (L0
    4.8). When a limit or stop entry for an ordinary owner misses its price
    test on a covered bar with data for its symbol, the normal entry path
    books up to its physical fill at the broker's finite, positive average
    price, or at the order price when that price is unavailable. A fill explicitly
    deferred while its symbol has no usable bar carries ``deferred_entry_ts``;
    on its next good bar the seed-position path adopts that proven quantity
    using its original entry time and the first good bar's model open.
    An exit fill marked ``deferred_exit_ts`` (a close exit whose own bar had no usable
    close) is closed at the start of the bar it lands on, at its fill price, before that
    bar's native exits decide the rest of the position (W5 #2); the bar's excess rule then
    counts it as one of the model's exits. A target owner keeps the excess rule.
    Deferred quantities are in execution-bar units. A fill marked
    ``deferred_at_fill_price`` uses its execution price in those units.
    Its entry bar's close contributes to the trailing close marks unless the
    fill occurred between stored bars (``deferred_in_gap``).
    Entries that pass the price test keep model pricing, including internally
    crossed entries.
    A target deferred entry
    preserves its signed side and existing FIFO lots; an entry opposing a held
    target position requires its close first and is refused otherwise.

    Target adjustments cap each owner's close and open legs to the reported
    market exits and entries before account netting. Unsent legs fill zero,
    including reductions; a reversal opens only after its close leg fills.
    Unfilled quantities remain working. Excess broker exits use the same
    correction rule above, closing FIFO lots rather than ordinary positions.

``account_value``
    ``{bar ts: value}``: the real account value at that bar's close. At the end
    of the bar, before its equity mark, the account's cash moves by the
    difference to the model's equity, split over the real strategies in
    proportion to their equity, so sizing from the next bar uses it.

``stale_symbols``
    ``{bar ts: [symbol, ...]}``: symbols whose bar is missing at that bar because of a
    fetch or sanity failure (L0 4.2 ``symbol_data_stale``), not because the symbol ended.
    A symbol's lifetime runs through its stale bars, so a held position is kept through
    them with no end-of-data exit, marked at its last finite close (adjusted for splits);
    any other missing tail ends the symbol as in the
    backtest. A stale symbol must have no bar there. A mark before the run's first
    simulated bar only shapes the own-bar lookbacks (a live session that keeps less history).

``close_decision_bar``
    One bar ts: the close decision of a provisional live step. On that bar only, a
    ThisClose entry is not capped or refused by fill feedback (its order is decided
    at this close, so the bar's coverage cannot report it), and an Orders run records
    every close-phase decision of the bar in ``NextBarOrders.close_decisions``: one
    row per owner, symbol and action for each close-phase entry and exit fill
    (exits with the closed position's entry bar and price), and a valid-empty exit
    row (quantity 0) for each position a close-exit strategy held into the close with
    a usable bar there and no exit. Nothing else changes; the synthetic bar's orders
    keep their rows and keys. Requires the RealTest selector when the program has
    close entries (they are then deferred to the close phase).

``close_settlements``
    ``{bar ts: [leg, ...]}``, each leg with ``close_event``, ``owner``, ``symbol``,
    ``action`` (entry or exit), ``side`` (long or short, the position side),
    ``settled`` (>= 0, the proven quantity), ``intended`` (>= 0) and ``order_key``
    (``order_key(owner, symbol, bar, action, buy/sell, "market")``). A leg names its
    (owner, symbol) cell on that bar; only named cells change, every other cell stays
    native. A named cell takes no native close-phase action: it is left out of the
    close-timed exits, the close entry batches, the ThisClose release and the re-entry
    passes. An exit leg then closes ``settled`` shares at the native close price as a
    market exit before the close-timed exits (0 closes nothing, so a named
    valid-empty cell keeps its position). An entry leg with ``settled`` > 0 is
    committed before the close entry batches through the native entry commit at the
    native close price and cost model with exactly ``settled`` shares: never resized
    or refused by the fill cap, MaxPositions, groups, volume participation,
    maintenance, the exposure-blocked flag or zero volume; it needs a vacant slot. A
    leg that does not resolve to a real cell fails and names no cell (an unknown,
    tracker or target-mode owner, an owner without ThisClose entries for an entry leg, a
    side that does not fit the owner, an unknown symbol; the Python engine refuses every
    target owner's leg, ``target_position_owner``); a leg of a real cell fails, and
    leaves its named cell unchanged, for a symbol with no physical close on the bar, an
    occupied slot or a position the account model refuses (entry) or ``settled`` above the
    held quantity (exit). The run refuses the inputs with pyramiding, rebalancing, volume
    spill, exit participation or fill latency (as Orders mode does). An exit's proven shares
    are not compared with the bar's ``fill_corrections`` exit fills. Each leg is reported
    in ``NextBarOrders.basis["close_settlements"]`` (``status`` applied or failed,
    with a ``reason``) for the bars the run simulates. Requires the RealTest selector
    when the program has close entries.

    Target owners due at the close (``this_close`` or ``target_events``; Rust core only,
    stage 1c): on the ``close_decision_bar`` their ThisClose batch is not capped by the
    bar's fill coverage and each fill reports a decision row per leg (the close leg an exit
    with the held position's entry bar and price, the open leg an entry). On every other
    live close bar (one with fill coverage or settlements) they first drop their working
    remainders (those orders ended at the broker) and do not decide again: each (owner,
    symbol) cell books the signed sum of its settled legs (exits close first), and per
    symbol the cells' net is priced once at the native close as a target batch prices it,
    each cell booked at that price through the target accounting with the net's commission
    on the net-side cells (none on the internal part); no sizing, cap or volume rule, and a
    sum of zero changes nothing. A leg that does not fit the cell's holding (an exit above
    it, an opening leg before the whole close) fails, and its cell is unchanged.

``missed_open_rows``
    ``[bar ts, ...]``: bars whose pre-open orders were never sent. On such a bar the
    open-phase exits (NextOpen rule, limit and stop decisions, all market orders at the
    open, and queued market exits) do not fill: each stays a pending market exit with its
    quantity and fills at the next open that is not named (on the synthetic bar, a
    next-open order). Entries are not touched: fill coverage already zeroes them.

``missed_entry_rows``
    ``[bar ts, ...]``: bars PROVED to have had no order sent for them (the live cycle asks its
    store). With ``missed_entry_window_rows`` set, a Daily strategy's decided NextOpen MARKET
    entry on such a bar does not fill there: it waits for the first later open that is NOT named,
    takes one attempt, and is dropped past the window or at the end of its own day. Separate from
    ``missed_open_rows`` on purpose: that one is also named for reasons that do not prove an order
    was never sent (an opening from realized holdings), and an entry must never be offered twice.

Every timestamp must be a bar of the data at or after the run's first simulated
bar and before its last bar (in Orders mode the last bar is the synthetic one).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import pandas as pd

from photontest.engine.target_state import TargetLot
from photontest.order_timing import normalize_entry_time
from photontest.target_planning import compensated_sum

_LOG = logging.getLogger(__name__)

__all__ = [
    "STEP_INPUT_OPTIONS",
    "SettlementLeg",
    "StepInputs",
    "bar_clock_timezone",
    "first_changed_input_row",
    "order_key",
    "parse_order_key",
    "resolve_step_inputs",
]

SEED_ACCOUNTING_BASIS = "gross_plus_position_carry_less_direct_costs"
STEP_INPUT_OPTIONS = ("seed", "fill_corrections", "account_value", "stale_symbols",
                      "close_decision_bar", "close_settlements", "missed_open_rows",
                      "missed_entry_rows")
SEED_STATE_FIELDS = ("entry_fill_qty", "exit_num", "bars_held", "fill_price", "high_since_entry",
                     "low_since_entry", "close_high_since_entry", "close_low_since_entry",
                     "trade_mae", "trade_mfe", "pyramid_level", "pyramid_best_px", "prev_exit_stop", "prev_exit_limit")
SEED_CARRY_FIELDS = ("entry_commission_open", "raw_entry_open", "entry_qty_price_open",
                    "entry_allocation_open", "entry_fraction_allocation_open", "entry_target_shares", "entry_was_reduced",
                    "funding_accrued_open", "roll_accrued_open", "dividend_accrued_open",
                    "futures_margin_unit", "entry_trade_value_open",
                    # the stop and limit a clock froze for the seed bar's period: without a price, one that filled its
                    # part or was never set
                    "scheduled_exit_stop_px", "scheduled_exit_stop_qty_pct", "scheduled_exit_limit_px",
                    "scheduled_exit_limit_qty_pct")
# A previous exit level's own bar (None: no level yet) and the run row it resolves to. Exported only for a book that
# reads PrevExitStop/PrevExitLimit; its presence says the seed knows the level.
SEED_LEVEL_BARS = {"prev_exit_stop_bar": "prev_exit_stop_row", "prev_exit_limit_bar": "prev_exit_limit_row"}
_ACTIONS = ("entry", "exit")
_SIDES = ("buy", "sell")
_ORDER_TYPES = ("market", "stop", "limit", "stop_limit")


def separate_actions_enabled(options: Mapping[str, Any]) -> bool:
    policy = str(options.get("corporate_action_policy") or options.get("dividend_policy") or "none")
    return policy.strip().lower() in {"separate_actions", "separate_cash_actions", "raw_with_separate_actions"}


def order_key(strategy: str, symbol: str, bar: Any, action: str, side: str, order_type: str) -> str:
    """The identity of one next-bar order: owner, symbol, target bar, action, side, type."""
    for name, value in (("strategy", strategy), ("symbol", symbol)):
        if "|" in str(value):
            raise ValueError(f"{name} {value!r} contains '|' and cannot form an order key")
    if action not in _ACTIONS or side not in _SIDES or order_type not in _ORDER_TYPES:
        raise ValueError(f"invalid order key parts: {action!r}, {side!r}, {order_type!r}")
    return "|".join((str(strategy), str(symbol), pd.Timestamp(bar).isoformat(), action, side, order_type))


def parse_order_key(key: str) -> tuple[str, str, pd.Timestamp, str, str, str]:
    parts = str(key).split("|")
    if len(parts) != 6:
        raise ValueError(f"order key {key!r} is not strategy|symbol|bar|action|side|type")
    strategy, symbol, bar, action, side, order_type = parts
    if action not in _ACTIONS or side not in _SIDES or order_type not in _ORDER_TYPES:
        raise ValueError(f"order key {key!r} has an invalid action, side or type")
    return strategy, symbol, pd.Timestamp(bar), action, side, order_type


@dataclass(frozen=True)
class SettlementLeg:
    """One resolved ``close_settlements`` leg; ``si``/``j`` are -1 when the owner or symbol
    does not resolve, and ``failure`` names a reason the leg cannot apply on any bar."""

    close_event: str
    owner: str
    symbol: str
    action: str
    side: int
    settled: float
    intended: float
    order_key: str
    si: int
    j: int
    failure: str | None


@dataclass(frozen=True)
class StepInputs:
    """Inputs resolved against one program: rows, strategy and symbol indices.

    ``seed`` holds ``(si, j, signed quantity, entry row, entry price)``;
    ``entry_caps`` maps ``(row, si, j, side, order type)`` to the filled quantity
    (side +1 long, -1 short); ``physical_entries`` uses the same key for the
    executed quantity and optional execution price; ``fill_rows`` are the bars fill feedback covers;
    ``exit_fills`` maps a row to ``(si, j, side, kind, quantity, price)``: the broker's
    exit fills of one strategy and symbol on that bar, summed over order types, at
    their quantity-weighted price (None when a filled order has none) and the type
    of the largest; ``stale`` maps a row to the symbols missing there for a data
    failure; ``close_decision_row`` is the provisional close decision bar;
    ``deferred_entries`` maps a row to (strategy, symbol, signed quantity, entry row, real price, kind,
    whether the fill came before that bar began, optional execution parts, whether the fill was in a gap), with no real price or kind
    for legacy model-open entries. A part is (execution row, unsigned quantity, fill price or None).
    ``deferred_exits`` maps a row to the ``deferred_exit_ts`` exit fills of ordinary owners
    booked there, ``(si, j, side, kind, quantity, price, execution row or -1)``, quantity and price in
    the execution row's units; they also stay in ``exit_fills``;
    ``close_settlements`` maps a row to its settlement legs in input order;
    ``missed_open_rows`` are the bars without pre-open orders; ``rows`` holds every input
    by the bar it acts in, for sessions to see which bars changed.
    """

    seed_row: int | None
    seed: tuple[tuple[int, int, float, int, float], ...]
    target_lots: dict[tuple[int, int], tuple[TargetLot, ...]]
    prior_targets: dict[tuple[int, int], float] | None
    working_orders: dict[tuple[int, int], float] | None
    per_owner_equity: dict[int, float]
    position_lifecycle: dict[tuple[int, int], dict]
    strategy_history: dict[int, dict]
    tracker_seed_owners: frozenset[int]
    account_values: dict[int, float]
    entry_caps: dict[tuple[int, int, int, int, str], float]
    physical_entries: dict[tuple[int, int, int, int, str], tuple[float, float | None]]
    target_caps: dict[tuple[int, int, int, str, int, str], float]
    fill_rows: frozenset[int]
    exit_fills: dict[int, tuple[tuple[int, int, int, str, float, float | None], ...]]
    deferred_entries: dict[int, tuple[tuple[
        int, int, float, int, float | None, str | None, bool,
        tuple[tuple[int, float, float | None], ...], bool,
    ], ...]]
    stale: dict[int, tuple[int, ...]]
    rows: dict[int, tuple]
    close_decision_row: int | None = None
    close_settlements: dict[int, tuple[SettlementLeg, ...]] | None = None
    missed_open_rows: frozenset[int] = frozenset()
    missed_entry_rows: frozenset[int] = frozenset()
    deferred_exits: dict[int, tuple[tuple[int, int, int, str, float, float, int], ...]] = field(default_factory=dict)

    @property
    def first_row(self) -> int:
        return min(self.rows)


def _get(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _finite(value: Any, what: str, *, positive: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {value!r}") from None
    if not math.isfinite(number) or (positive and number <= 0.0):
        raise ValueError(f"{what} must be finite{' and positive' if positive else ''}, got {value!r}")
    return number


def bar_clock_timezone(options: Mapping[str, Any] | None) -> str:
    """The clock of timezone-naive bar labels: a declared timezone, else UTC for crypto and New
    York otherwise. A broker time (with a timezone) is read on this clock against them."""
    opts = options or {}
    return str(opts.get("timezone") or (
        "UTC" if str(opts.get("market", "equity")).lower() == "crypto" else "America/New_York"))


def resolve_step_inputs(options: Mapping[str, Any] | None, portfolio: Any) -> StepInputs | None:
    """Resolve the run options' step inputs against a compiled portfolio, or None."""
    opts = options or {}
    raw_seed = opts.get("seed")
    raw_fills = tuple(opts.get("fill_corrections") or ())
    raw_accounts = dict(opts.get("account_value") or {})
    raw_stale = dict(opts.get("stale_symbols") or {})
    raw_decision = opts.get("close_decision_bar")
    raw_settlements = dict(opts.get("close_settlements") or {})
    raw_missed = opts.get("missed_open_rows") or ()
    if isinstance(raw_missed, (str, pd.Timestamp)):
        raw_missed = [raw_missed]
    raw_missed = list(raw_missed)
    raw_entry_missed = opts.get("missed_entry_rows") or ()
    if isinstance(raw_entry_missed, (str, pd.Timestamp)):
        raw_entry_missed = [raw_entry_missed]
    raw_entry_missed = list(raw_entry_missed)
    if (raw_seed is None and not raw_fills and not raw_accounts and not raw_stale
            and raw_decision is None and not raw_settlements and not raw_missed
            and not raw_entry_missed):
        return None

    bar_dates = [pd.Timestamp(value) for value in (getattr(portfolio, "bar_dates", None) or [])]
    row_by_bar = {bar: row for row, bar in enumerate(bar_dates)}
    # Broker fill times carry a timezone; daily bar labels usually do not. Compare on the bar
    # calendar's clock (``bar_clock_timezone``).
    naive_bars = bool(bar_dates) and bar_dates[0].tzinfo is None
    bar_timezone = bar_clock_timezone(opts)

    def on_bar_clock(value: Any) -> pd.Timestamp:
        stamp = pd.Timestamp(value)
        if naive_bars and stamp.tzinfo is not None:
            return stamp.tz_convert(bar_timezone).tz_localize(None)
        return stamp
    first = int(getattr(portfolio, "start_idx", 0) or 0)
    last = len(bar_dates) - 1
    strategies = list(portfolio.strategies)
    names = [str(getattr(strategy, "name", f"strategy_{si}")) for si, strategy in enumerate(strategies)]
    symbols = [str(symbol) for symbol in (getattr(portfolio, "symbols", None) or [])]
    sides = [int(side) for side in portfolio.sides]
    targets = [str(getattr(strategy, "position_mode", "orders")) == "target" for strategy in strategies]

    def row_of(value: Any, what: str) -> int:
        bar = pd.Timestamp(value)
        row = row_by_bar.get(bar)
        if row is None:
            raise ValueError(f"{what} {bar} is not a bar of the data")
        if row < first:
            raise ValueError(f"{what} {bar} is before the run's first simulated bar")
        if row >= last:
            raise ValueError(f"{what} {bar} is the data's last bar; inputs need a following bar")
        return row

    def strategy_of(name: Any, what: str, *, allow_tracker: bool = False) -> int:
        matches = [si for si, candidate in enumerate(names) if candidate == str(name)]
        if len(matches) != 1:
            raise ValueError(f"{what}: strategy {name!r} is {'ambiguous' if matches else 'unknown'}")
        si = matches[0]
        strategy = strategies[si]
        if bool(getattr(strategy, "is_tracker", False)) and not allow_tracker:
            raise ValueError(f"{what}: strategy {name!r} is a tracker, not an account owner")
        return si

    def symbol_of(name: Any, what: str) -> int:
        try:
            return symbols.index(str(name))
        except ValueError:
            raise ValueError(f"{what}: unknown symbol {name!r}") from None

    rows: dict[int, list] = {}
    account_values: dict[int, float] = {}
    for bar, value in raw_accounts.items():
        row = row_of(bar, "account_value bar")
        account_values[row] = _finite(value, f"account_value at {bar}", positive=True)
        rows.setdefault(row, []).append(("account", account_values[row]))

    stale: dict[int, tuple[int, ...]] = {}
    for bar, listed in raw_stale.items():
        if row_by_bar.get(pd.Timestamp(bar), first) < first:
            continue
        row = row_of(bar, "stale_symbols bar")
        if isinstance(listed, str):
            listed = [listed]
        stale[row] = tuple(sorted({symbol_of(symbol, f"stale_symbols at {bar}") for symbol in listed}))
        rows.setdefault(row, []).extend(("stale", j) for j in stale[row])

    close_decision_row = None
    if raw_decision is not None:
        close_decision_row = row_of(raw_decision, "close_decision_bar")
        rows.setdefault(close_decision_row, []).append(("close_decision",))

    missed_open: set[int] = set()
    for bar in raw_missed:
        row = row_of(bar, "missed_open_rows bar")
        if row not in missed_open:
            missed_open.add(row)
            rows.setdefault(row, []).append(("missed_open",))
    missed_entry: set[int] = set()
    for bar in raw_entry_missed:
        row = row_of(bar, "missed_entry_rows bar")
        if row not in missed_entry:
            missed_entry.add(row)
            rows.setdefault(row, []).append(("missed_entry",))

    close_settlements: dict[int, tuple[SettlementLeg, ...]] = {}
    for bar, raw_legs in raw_settlements.items():
        row = row_of(bar, "close_settlements bar")
        if row in close_settlements:
            raise ValueError(f"close_settlements names bar {bar_dates[row]} twice")
        legs: list[SettlementLeg] = []
        seen_legs: set[tuple[str, str, str]] = set()
        for raw_leg in raw_legs or ():
            legs.append(_settlement_leg(raw_leg, bar_dates[row], names, strategies, symbols, sides, targets,
                                        seen_legs))
        if legs:
            close_settlements[row] = tuple(legs)
            # one item in application order: reordered legs are a changed input
            rows.setdefault(row, []).append(("close_settlement", tuple(
                (leg.close_event, leg.owner, leg.symbol, leg.action, leg.side, leg.settled, leg.intended,
                 leg.order_key) for leg in legs)))

    seed_row = None
    seed: list[tuple[int, int, float, int, float]] = []
    target_lots: dict[tuple[int, int], tuple[TargetLot, ...]] = {}
    target_maps: dict[str, dict | None] = {"prior_targets": None, "working_orders": None}
    per_owner_equity: dict[int, float] = {}
    position_lifecycle: dict[tuple[int, int], dict] = {}
    strategy_history: dict[int, dict] = {}
    tracker_seed_owners: set[int] = set()
    if raw_seed is not None:
        seed_row = row_of(_get(raw_seed, "bar"), "seed bar")
        seed_value = _get(raw_seed, "account_value")
        if seed_value is not None:
            value = _finite(seed_value, "seed account_value", positive=True)
            if account_values.get(seed_row, value) != value:
                raise ValueError("seed account_value differs from account_value at the seed bar")
            if seed_row not in account_values:
                account_values[seed_row] = value
                rows.setdefault(seed_row, []).append(("account", value))
        seen: set[tuple[int, int]] = set()
        position_rows = [(position, False) for position in (_get(raw_seed, "positions", ()) or ())]
        position_rows += [(position, True) for position in (_get(raw_seed, "tracker_positions", ()) or ())]
        for position, tracker in position_rows:
            what = "seed position"
            si = strategy_of(_get(position, "owner_key"), what, allow_tracker=tracker)
            if tracker != bool(getattr(strategies[si], "is_tracker", False)):
                raise ValueError("seed tracker position must name a tracker")
            if tracker:
                tracker_seed_owners.add(si)
            j = symbol_of(_get(position, "symbol"), what)
            if (si, j) in seen:
                raise ValueError(f"{what}: two positions for {names[si]!r} on {symbols[j]!r}")
            seen.add((si, j))
            quantity = float(_get(position, "quantity"))
            if not math.isfinite(quantity) or quantity == 0.0 or (
                not targets[si] and (quantity > 0) != (sides[si] > 0)
            ):
                raise ValueError(
                    f"{what}: quantity {quantity!r} does not fit {names[si]!r} (side {sides[si]:+d})"
                )
            entry_ts = on_bar_clock(_get(position, "entry_ts"))
            if not bar_dates or entry_ts < bar_dates[0]:
                raise ValueError(f"{what}: entry {entry_ts} is before the data's first bar")
            entry_row = int(pd.DatetimeIndex(bar_dates).searchsorted(entry_ts, side="right")) - 1
            if entry_row > seed_row:
                raise ValueError(f"{what}: entry {entry_ts} is after the seed bar")
            price = _finite(_get(position, "entry_price"), f"{what} entry_price", positive=True)
            seed.append((si, j, quantity, entry_row, price))
            lifecycle = dict(_get(position, "lifecycle", {}) or {})
            unknown = set(lifecycle) - set((*SEED_STATE_FIELDS, *SEED_CARRY_FIELDS, *SEED_LEVEL_BARS,
                                               "entry_kind_open"))
            if unknown:
                raise ValueError("unknown seed lifecycle fields: " + ",".join(sorted(unknown)))
            resolved_lifecycle = {name: _finite(value, f"seed lifecycle {name}")
                                  for name, value in lifecycle.items()
                                  if name != "entry_kind_open" and name not in SEED_LEVEL_BARS}
            for name in ("exit_num", "bars_held", "pyramid_level"):
                if name in resolved_lifecycle and (resolved_lifecycle[name] < 0 or not resolved_lifecycle[name].is_integer()):
                    raise ValueError(f"seed lifecycle {name} must be a nonnegative integer")
            if "entry_kind_open" in lifecycle:
                resolved_lifecycle["entry_kind_open"] = str(lifecycle["entry_kind_open"])
            for name, row_name in SEED_LEVEL_BARS.items():
                if name in lifecycle:
                    set_ts = None if lifecycle[name] is None else on_bar_clock(lifecycle[name])
                    # -1 also for a bar before this run's history: the level keeps its value, and its bar for the
                    # next seed
                    set_row = -1 if set_ts is None else int(
                        pd.DatetimeIndex(bar_dates).searchsorted(set_ts, side="right")) - 1
                    if set_row < 0 and set_ts is not None:
                        resolved_lifecycle[name] = set_ts
                    if set_row > seed_row:
                        raise ValueError(f"seed lifecycle {name}: {set_ts} is after the seed bar")
                    resolved_lifecycle[row_name] = set_row
            if resolved_lifecycle:
                position_lifecycle[(si, j)] = resolved_lifecycle
            raw_lots = _get(position, "lots")
            if raw_lots is not None:
                if not targets[si]:
                    raise ValueError(f"{what}: lots require a target-position strategy")
                lots = []
                for lot in raw_lots:
                    lot_ts = on_bar_clock(_get(lot, "entry_ts"))
                    if pd.isna(lot_ts) or lot_ts < bar_dates[0]:
                        raise ValueError("seed lot: entry is before the data's first bar or missing")
                    lot_row = int(pd.DatetimeIndex(bar_dates).searchsorted(lot_ts, side="right")) - 1
                    if lot_row > seed_row:
                        raise ValueError("seed lot: entry is after the seed bar")
                    lot_price = _finite(_get(lot, "entry_price"), "seed lot entry_price", positive=True)
                    lots.append(TargetLot(
                        side=1 if quantity > 0 else -1,
                        quantity=_finite(_get(lot, "quantity"), "seed lot quantity", positive=True),
                        formula_price=_finite(_get(lot, "formula_price", lot_price), "seed lot formula_price", positive=True),
                        execution_price=lot_price, opened_bar=lot_row,
                        entry_commission=_finite(_get(lot, "entry_commission", 0.0), "seed lot entry_commission"),
                        dividends=_finite(_get(lot, "dividends", 0.0), "seed lot dividends"),
                    ))
                total = compensated_sum(lot.quantity for lot in lots)
                if not math.isclose(total, abs(quantity), rel_tol=0.0, abs_tol=1e-10):
                    raise ValueError("seed lots do not reconcile to position quantity")
                basis = compensated_sum(lot.quantity * lot.execution_price for lot in lots) / total
                if not math.isclose(basis, price, rel_tol=1e-12, abs_tol=1e-10):
                    raise ValueError("seed lots do not reconcile to position entry_price")
                target_lots[(si, j)] = tuple(lots)
        for name in target_maps:
            raw_map = _get(raw_seed, name)
            if raw_map is None:
                continue
            resolved = {}
            for item in raw_map:
                si = strategy_of(_get(item, "owner_key"), f"seed {name}")
                j = symbol_of(_get(item, "symbol"), f"seed {name}")
                if not targets[si]:
                    raise ValueError(f"seed {name}: requires a target-position strategy")
                if (si, j) in resolved:
                    raise ValueError(f"seed {name}: duplicate owner/symbol")
                resolved[(si, j)] = _finite(_get(item, "quantity"), f"seed {name} quantity")
            target_maps[name] = resolved
            rows.setdefault(seed_row, []).append((name, tuple(resolved.items())))
        if target_lots:
            rows.setdefault(seed_row, []).append(("lots", tuple(target_lots.items())))
        seed.sort()
        rows.setdefault(seed_row, []).append(("seed", tuple(seed)))
        for owner, value in dict(_get(raw_seed, "per_owner_equity", {}) or {}).items():
            si = strategy_of(owner, "seed per_owner_equity")
            per_owner_equity[si] = _finite(value, f"seed equity for {owner!r}")
        if per_owner_equity:
            rows.setdefault(seed_row, []).append(("per_owner_equity", tuple(sorted(per_owner_equity.items()))))
        if position_lifecycle:
            rows.setdefault(seed_row, []).append(("position_lifecycle", tuple(position_lifecycle.items())))
        bar_index = pd.DatetimeIndex(bar_dates)

        dropped: dict[str, int] = {}

        def historical_row(value, what):
            """The bar row of a strategy-history time, or None (dropped, warned): this history is optional
            (stats, equity curve), never positions or stops (owner 12-20, DECISIONS 651: warn and carry on)."""
            stamp = pd.Timestamp(value)
            row = row_by_bar.get(stamp)
            if row is None and (stamp.tzinfo is None) == (bar_index.tz is None):
                # The bar at or before it, as positions and stops are placed: after a bar-size change (days
                # stamped 23:20 to hours on the hour) the running version's history names times this run's
                # bars lack. Never a later bar: it would carry prices the history did not see.
                at = int(bar_index.searchsorted(stamp, side="right")) - 1
                row = at if at >= 0 else None
            if row is None or row > seed_row:
                dropped[what] = dropped.get(what, 0) + 1
                return None
            return row

        def trade_record(value):
            record = dict(value)
            record["symbol_idx"] = symbol_of(record.pop("symbol"), "seed trade history")
            for name in ("entry_date", "exit_date"):
                record[name] = historical_row(record[name], f"trade {name}")
                if record[name] is None:
                    return None
            for name in ("entry_timestamp", "exit_timestamp"):
                if record.get(name) is not None:
                    record[name] = pd.Timestamp(record[name])
            return record
        for owner, raw_history in dict(_get(raw_seed, "strategy_history", {}) or {}).items():
            si = strategy_of(owner, "seed strategy history", allow_tracker=True)
            if bool(getattr(strategies[si], "is_tracker", False)):
                tracker_seed_owners.add(si)
            history = dict(raw_history)
            history["trades"] = [record for record in map(trade_record, history.get("trades", ()))
                                 if record is not None]
            history["last_trades"] = [item for item in ((symbol_of(item["symbol"], "seed last trade"),
                _finite(item["profit"], "seed last trade profit"), _finite(item["bars"], "seed last trade bars"),
                trade_record(item["record"])) for item in history.get("last_trades", ())) if item[3] is not None]
            history["equity_curve"] = [item for item in ((historical_row(item[0], "equity curve point"),
                _finite(item[1], "seed historical equity"), _finite(item[2], "seed historical net equity"))
                for item in history.get("equity_curve", ())) if item[0] is not None]
            for name in ("equity", "equity_peak", "drawdown_bars", "commission_paid", "analytic_carry"):
                history[name] = _finite(history[name], f"seed historical {name}")
            for name in ("period_entries", "period_exits", "period_wins", "period_losses",
                         "period_win_pct", "period_loss_pct", "period_win_pct_alloc", "period_loss_pct_alloc"):
                if name in history:
                    history[name] = _finite(history[name], f"seed historical {name}")
            strategy_history[si] = history
        if dropped:
            _LOG.warning("seed strategy history: dropped %s (no bar of this run at or before them, or after the "
                         "seed bar); positions and stops are unaffected", ", ".join(
                             f"{count} {what}" for what, count in sorted(dropped.items())))
        if strategy_history:
            rows.setdefault(seed_row, []).append(("strategy_history", strategy_history))

    entry_caps: dict[tuple[int, int, int, int, str], float] = {}
    physical_entries: dict[tuple[int, int, int, int, str], tuple[float, float | None]] = {}
    target_caps: dict[tuple[int, int, int, str, int, str], float] = {}
    fill_rows: set[int] = set()
    exits: dict[tuple[int, int, int, int], list] = {}
    deferred_entries: dict[int, list] = {}
    deferred_exits: dict[int, list] = {}
    keys: set[str] = set()
    for fill in raw_fills:
        key = str(_get(fill, "order_key"))
        if key in keys:
            raise ValueError(f"fill correction for order {key!r} given twice")
        keys.add(key)
        strategy, symbol, bar, action, side, order_type = parse_order_key(key)
        what = f"fill correction {key!r}"
        if order_type == "stop_limit" and action != "entry":
            raise ValueError(f"{what}: a stop-limit order is an entry")
        si = strategy_of(strategy, what)
        j = symbol_of(symbol, what)
        row = row_of(bar, f"{what} target bar")
        quantity = _finite(_get(fill, "filled_quantity"), f"{what} filled_quantity")
        if quantity < 0.0:
            raise ValueError(f"{what}: filled_quantity must not be negative")
        buying = side == "buy"
        position_side = (1 if buying else -1) if action == "entry" else (-1 if buying else 1)
        if not targets[si] and position_side != sides[si]:
            raise ValueError(f"{what}: side does not fit strategy {strategy!r}")
        fill_rows.add(row)
        deferred_ts = _get(fill, "deferred_entry_ts") if action == "entry" else None
        deferred_price = (
            _finite(_get(fill, "average_fill_price"), f"{what} price", positive=True)
            if deferred_ts is not None and _get(fill, "deferred_at_fill_price") else None
        )
        if targets[si] and deferred_ts is None and _get(fill, "deferred_exit_ts") is None:
            # (a target exit fill of an earlier no-close bar is no capacity of this bar's orders: it books through
            # the excess rule at its own price)
            target_caps[(row, si, j, action, position_side, order_type)] = quantity
            rows.setdefault(row, []).append(("target_fill", si, j, action, position_side, order_type, quantity))
        if action == "entry":
            # (a float leftover of the live side's netting is no fill: the feedback's 1e-12 dust rule,
            # as the exit corrections in driver._apply_step_inputs)
            if deferred_ts is not None and quantity > 1e-12:
                def execution_row(value: Any) -> int:
                    entered = on_bar_clock(value)
                    if pd.isna(entered) or entered < bar_dates[0] or entered > bar:
                        raise ValueError(f"{what}: deferred entry time is outside the received history")
                    return int(pd.DatetimeIndex(bar_dates).searchsorted(entered, side="right")) - 1

                entry_row = execution_row(deferred_ts)
                position = (si, j, position_side * quantity, entry_row)
                # A stop-limit's fill the bars cannot place executed as its limit (it works as one once triggered).
                kind = ("limit" if order_type == "stop_limit" else order_type) if deferred_price is not None else None
                before_bar = deferred_price is not None and bool(_get(fill, "deferred_before_bar"))
                in_gap = deferred_price is not None and bool(_get(fill, "deferred_in_gap"))
                parts = tuple((execution_row(ts), _finite(qty, f"{what} part quantity", positive=True),
                               _finite(price, f"{what} part price", positive=True) if deferred_price is not None else None)
                              for ts, qty, price in (_get(fill, "deferred_fill_parts") or ()))
                if parts and not math.isclose(sum(part[1] for part in parts), quantity, rel_tol=1e-12):
                    raise ValueError(f"{what}: deferred parts do not reconcile to filled_quantity")
                deferred_entries.setdefault(row, []).append((*position, deferred_price, kind, before_bar, parts, in_gap))
                rows.setdefault(row, []).append(
                    ("deferred_entry", *position,
                     *((deferred_price, kind) if deferred_price is not None else ()),
                     *((True,) if before_bar else ()), *((parts,) if parts else ()),
                     *(("gap",) if in_gap else ()))
                )
            else:
                entry_key = (row, si, j, position_side, order_type)
                # A stop-limit keeps its own identity (its physical fill below); its cap applies to whichever
                # leg the core resolves the fill to (W2-4 R3; one entry order per owner and symbol a bar).
                for kind in (("stop", "limit") if order_type == "stop_limit" else (order_type,)):
                    entry_caps[(row, si, j, position_side, kind)] = quantity
                rows.setdefault(row, []).append(("entry", si, j, order_type, quantity))
                if deferred_ts is None and not targets[si] and order_type in ("stop", "limit", "stop_limit"):
                    physical = float(_get(fill, "physical_quantity", 0.0))
                    if math.isfinite(physical) and min(physical, quantity) > 1e-12:
                        raw_price = _get(fill, "average_fill_price")
                        price = None if raw_price is None else float(raw_price)
                        if price is not None and not (math.isfinite(price) and price > 0):
                            price = None
                        cap = min(physical, quantity)
                        physical_entries[entry_key] = (cap, price)
                        rows[row].append(("physical_entry", si, j, order_type, cap, price))
        else:
            raw_price = _get(fill, "average_fill_price")
            price = None if raw_price is None else _finite(raw_price, f"{what} price", positive=True)
            # The proven part of a deferred exit (``deferred_exit_quantity`` at
            # ``deferred_exit_price``); without a price it keeps the excess rule.
            proven, proven_price, executed = 0.0, None, -1
            if _get(fill, "deferred_exit_ts") is not None and not targets[si] \
                    and _get(fill, "deferred_exit_price") is not None:
                proven = min(quantity, _finite(_get(fill, "deferred_exit_quantity", quantity), f"{what} deferred quantity"))
                proven_price = _finite(_get(fill, "deferred_exit_price"), f"{what} deferred price", positive=True)
                # The fill's own bar: its quantity and price are in that bar's units, so a split
                # before the booking bar rescales them there, as a deferred entry (-1: none known).
                try:
                    exited = on_bar_clock(_get(fill, "deferred_exit_ts"))
                    if not pd.isna(exited) and bar_dates[0] <= exited <= bar:
                        executed = int(pd.DatetimeIndex(bar_dates).searchsorted(exited, side="right")) - 1
                except (TypeError, ValueError):  # a time on another clock: booked unscaled, as before
                    executed = -1
            exits.setdefault((row, si, j, position_side), []).append((quantity, order_type, price, proven, proven_price))
            rows.setdefault(row, []).append(("exit", si, j, order_type, quantity, price))
            if proven > 1e-12:
                deferred_exits.setdefault(row, []).append((si, j, position_side, order_type, proven, proven_price, executed))
                rows[row].append(("deferred_exit", si, j, proven, proven_price, executed))

    exit_fills: dict[int, list] = {}
    for (row, si, j, side), fills in sorted(exits.items()):
        total = sum(item[0] for item in fills)
        # The excess rule prices only the ordinary fills: a deferred exit's proven part is
        # booked on its own, at its own price (only a pool of proven parts alone uses theirs).
        filled = []
        for quantity, _, price, proven, proven_price in fills:
            ordinary = quantity - proven
            if ordinary > (1e-12 if proven else 0.0):
                filled.append((ordinary, price if not proven or price is None
                               else (quantity * price - proven * proven_price) / ordinary))
        if not filled:
            filled = [(quantity, price) for quantity, _, price, _, _ in fills if quantity > 0.0]
        weight = sum(quantity for quantity, _ in filled)
        price = (
            sum(quantity * price for quantity, price in filled) / weight
            if filled and all(price is not None for _, price in filled) else None
        )
        kind = max(fills, key=lambda item: (item[0], item[1]))[1]
        exit_fills.setdefault(row, []).append((si, j, side, kind, total, price))

    return StepInputs(
        seed_row=seed_row,
        seed=tuple(seed),
        target_lots=target_lots,
        prior_targets=target_maps["prior_targets"],
        working_orders=target_maps["working_orders"],
        per_owner_equity=per_owner_equity,
        position_lifecycle=position_lifecycle,
        strategy_history=strategy_history,
        tracker_seed_owners=frozenset(tracker_seed_owners),
        account_values=account_values,
        entry_caps=entry_caps,
        physical_entries=physical_entries,
        target_caps=target_caps,
        fill_rows=frozenset(fill_rows),
        exit_fills={row: tuple(items) for row, items in exit_fills.items()},
        deferred_entries={row: tuple(items) for row, items in deferred_entries.items()},
        deferred_exits={row: tuple(items) for row, items in deferred_exits.items()},
        stale={row: js for row, js in stale.items() if js},
        rows={row: tuple(sorted(items, key=repr)) for row, items in rows.items()},
        close_decision_row=close_decision_row,
        close_settlements=close_settlements,
        missed_open_rows=frozenset(missed_open),
        missed_entry_rows=frozenset(missed_entry),
    )


def _settlement_leg(raw: Any, bar: pd.Timestamp, names: list[str], strategies: list, symbols: list[str],
                    sides: list[int], targets: list[bool], seen: set[tuple[str, str, str]]) -> SettlementLeg:
    """Resolve one close settlement leg. A malformed leg raises; a leg that is well formed
    but cannot apply to this program (owner, side or symbol) is resolved with a failure."""
    what = f"close settlement at {bar}"
    close_event = _get(raw, "close_event")
    if close_event is None or not str(close_event):
        raise ValueError(f"{what}: a leg needs a close_event")
    owner, symbol = str(_get(raw, "owner")), str(_get(raw, "symbol"))
    action, side_name = str(_get(raw, "action")), str(_get(raw, "side"))
    if action not in _ACTIONS:
        raise ValueError(f"{what}: action {action!r} is not entry or exit")
    if side_name not in ("long", "short"):
        raise ValueError(f"{what}: side {side_name!r} is not long or short")
    side = 1 if side_name == "long" else -1
    settled = _finite(_get(raw, "settled"), f"{what} settled")
    intended = _finite(_get(raw, "intended"), f"{what} intended")
    if settled < 0.0 or intended < 0.0:
        raise ValueError(f"{what}: settled and intended must not be negative")
    key = str(_get(raw, "order_key"))
    buying = (side > 0) == (action == "entry")
    if parse_order_key(key) != (owner, symbol, bar, action, "buy" if buying else "sell", "market"):
        raise ValueError(f"{what}: order key {key!r} does not name this leg's market order")
    if (owner, symbol, action) in seen:
        raise ValueError(f"{what}: two {action} legs for {owner!r} on {symbol!r}")
    seen.add((owner, symbol, action))
    matches = [si for si, name in enumerate(names) if name == owner]
    si = matches[0] if len(matches) == 1 else -1
    j = symbols.index(symbol) if symbol in symbols else -1
    failure = None
    if si < 0:
        failure = "ambiguous_owner" if matches else "unknown_owner"
    elif bool(getattr(strategies[si], "is_tracker", False)):
        failure = "tracker_owner"
    elif targets[si]:
        # A target owner trades either side; its legs settle only where it decides at the close (the Rust core;
        # the Python engine refuses them, ``target_position_owner``).
        due = (getattr(strategies[si], "target_events", None) is not None
               or normalize_entry_time(getattr(strategies[si], "entry_time", None)) == "this_close")
        failure = None if due else "target_owner_not_at_close"
        if failure is None and j < 0:
            failure = "unknown_symbol"
    elif side != sides[si]:
        failure = "side_mismatch"
    elif action == "entry" and normalize_entry_time(getattr(strategies[si], "entry_time", None)) != "this_close":
        failure = "owner_without_this_close_entries"
    elif j < 0:
        failure = "unknown_symbol"
    return SettlementLeg(str(close_event), owner, symbol, action, side, settled, intended, key, si, j, failure)


def first_changed_input_row(previous: Mapping[int, tuple], current: Mapping[int, tuple]) -> int | None:
    """The earliest bar whose inputs differ between two runs, or None."""
    changed = [row for row in set(previous) | set(current) if previous.get(row) != current.get(row)]
    return min(changed) if changed else None
