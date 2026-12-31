"""Photon engine results builder (Task 10 bootstrap)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite, nan
import re
from typing import Any, Callable

import numpy as np
import pandas as pd

from photontest.engine.types import CompiledPortfolio, SimulationState
from photontest.engine.step_inputs import SEED_ACCOUNTING_BASIS
from photontest.result_contract import (
    RESULT_SCHEMA_VERSION,
    TARGET_RESULT_SCHEMA_VERSION,
    build_account_summary,
)
from photontest.shared_cache import decode_extra_matrix_value


def _as_list_floats(x: Any) -> list[float]:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        arr = arr.reshape((-1,))
    return arr.tolist()


SIDE_MAP = {1: "long", -1: "short"}
REFUSED_ENTRIES_MAX_ROWS = 10_000


def _compact_refused_entries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one refusal per setup and bar, followed by a truncation marker."""
    compacted = []
    seen = set()
    omitted = 0
    for row in rows:
        key = (row["date"], row["strategy"], row["symbol"])
        if key in seen:
            continue
        seen.add(key)
        if len(compacted) < REFUSED_ENTRIES_MAX_ROWS:
            compacted.append(row)
        else:
            omitted += 1
    if omitted:
        compacted.append({
            "truncated": omitted,
            "reason": f"truncated: {omitted} more",
        })
    return compacted


NONFINITE_QUANTITY_MAX_SYMBOLS = 10


def attach_nonfinite_quantity(rows: list[dict[str, Any]], events: Any, symbols: list[str],
                              dates: Any) -> None:
    """A3c: on each strategy row, ``nonfinite_quantity`` counts the entries refused because Quantity was NaN or
    infinite (one per setup and bar), with the first 10 symbols and the first date; absent when there were none.
    ``events`` are the cores' (bar, strategy, symbol) records in bar order."""
    seen = set()
    for t, si, j in events or ():
        key = (int(t), int(si), int(j))
        if key in seen:
            continue
        seen.add(key)
        t, si, j = key
        report = rows[si].setdefault("nonfinite_quantity", {
            "count": 0, "symbols": [], "first_date": str(dates[t]) if dates is not None else str(t)})
        report["count"] += 1
        symbol = symbols[j] if j < len(symbols) else f"SYM{j}"
        if symbol not in report["symbols"] and len(report["symbols"]) < NONFINITE_QUANTITY_MAX_SYMBOLS:
            report["symbols"].append(symbol)


class DataNotice(UserWarning):
    """A warning about the data that the result says as well (its warning_events, a script's notes, the report)."""


def dropped_entries_event(entries: Any, rows: list[dict[str, Any]], symbols: Any, dates: Any,
                          bars_of: Callable[[int], np.ndarray]) -> dict[str, Any] | None:
    """The one notice about entries lost because their symbol had no bar on the row after the signal; None without any. ``entries``
    are each engine's (row, strategy, symbol) records, ``bars_of`` gives the rows on which a symbol has a bar."""
    entries, targets = sorted(tuple(map(int, event)) for event in entries or ()), sorted(_dropped_targets(rows, symbols, bars_of))
    if not entries and not targets:
        return None

    def which(events: list) -> tuple[str, str]:
        names = list(dict.fromkeys(str(symbols[event[-1]]) for event in events))
        when = pd.Timestamp(dates[events[0][0]])
        return (", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else ""),
                f"{'first on ' if len(events) > 1 else ''}{when:%Y-%m-%d}{f' {when:%H:%M}' if when != when.normalize() else ''}")

    lines = []
    if entries:
        names, when = which(entries)
        lines.append(f"{len(entries)} {'entry was' if len(entries) == 1 else 'entries were'} dropped: {names} had no bar on the row after the signal "
                     f"({when}). To let an entry wait for its symbol's next bar, write AllowMissingBar: True (allow_missing_bar=True in Python)")
    if targets:
        names, when = which(targets)
        lines.append(f"{len(targets)} {'target was' if len(targets) == 1 else 'targets were'} dropped: {names} had no bar on the row after the decision "
                     f"({when}), and the next decision no longer asked for it. A target that stands is bought then")
    return {"stage": "info", "handler": "dropped_entries", "bar": min(event[0] for event in (*entries, *targets)), "exception_type": "Info",
            "fallback_action": "entry_dropped", "message": ". ".join(lines)}


def _dropped_targets(rows: list[dict[str, Any]], symbols: Any, bars_of: Callable[[int], np.ndarray]) -> list[tuple[int, str, int]]:
    """(row, strategy, symbol) of each target of a weights strategy that was to be bought on a row without a bar of its symbol, and
    that the strategy's first decision after the symbol's next bar did not ask for again."""
    books = [row["target"] for row in rows if row.get("target") and row.get("strategy_name") != "PORTFOLIO"]
    gappy = {str(symbol): (j, own) for j, symbol in enumerate(symbols)
             if len(own := bars_of(j)) and own[-1] - own[0] + 1 != len(own)} if books else {}
    dropped = []
    for book in books if gappy else ():
        orders = [order for order in book["orders"] if order["symbol"] in gappy and order["intent"] == "entry"]
        asked = {(order["symbol"], order["bar_index"]) for order in orders}
        decided = sorted({int(decision["bar_index"]) for decision in book["decisions"]}) if orders else []
        for order in orders:
            row, (j, own) = int(order["bar_index"]), gappy[order["symbol"]]
            at = int(np.searchsorted(own, row))
            if 0 < at < len(own) and own[at] != row:
                again = int(np.searchsorted(decided, own[at], side="right"))
                if again < len(decided) and (order["symbol"], decided[again]) not in asked:
                    dropped.append((row, str(order["strategy_name"]), j))
    return dropped


def big_contract_line(book: dict[str, Any], options: Any) -> str | None:
    """A trade in a contract worth more than twice the account, unless a free-cash floor made the run check the margin."""
    if options.get("min_free_cash") is not None or "min_free_cash" in str(options.get("stats_groups")):
        return None
    money = f"{options['currency']} " if options.get("currency") else "$"
    for trade in book.get("trades") or ():
        if (trade.get("point_value", 1) != 1 and trade["shares"] >= 1
                and (worth := trade["entry_price"] * trade["point_value"] * trade.get("entry_rate", 1.0))
                > 2 * (held := book["equity_curve"][max(trade["entry_date"] - 1, 0)])):
            return (f"{trade['symbol']}: one contract, traded on {pd.Timestamp(book['bar_dates'][trade['entry_date']]):%Y-%m-%d}, is worth {money}{worth:,.0f}, "
                    f"and the account held {money}{held:,.0f}. To let the run check the margin, write FuturesMargin and MinFreeCash: 0")


def borrowed_line(book: dict[str, Any], options: Any) -> str | None:
    """A script's book that held stocks for more than twice the account on borrowed money; futures and target books do that on purpose."""
    net, long = (np.asarray(book.get(key) or [0.0], dtype=float) for key in ("net_exposure_frac", "long_exposure_frac"))
    if (not options.get("rt_source_lifecycle") or not (net > 2).any() or book.get("target")
            or any(trade.get("point_value", 1) != 1 for trade in book.get("trades") or ())):
        return None
    row = int(np.nanargmax(net))
    paid = any(options.get(key) for key in ("margin_interest_rate_annual", "MarginIntPct", "risk_free_rate_series"))
    return (f"On {pd.Timestamp(book['bar_dates'][row]):%Y-%m-%d} the book held {long[row]:.1f} times the account"
            f"{'' if paid else ', and no interest was charged'}. AccountType: Cash stops borrowing")


def empty_days_line(strategies: Any, data: Any) -> str | None:
    """Daily stocks beside a coin, in a formula whose average counts the weekends, as no script's does (Average-Counts-Empty-Days-1)."""
    found = re.search(r"(?<!\w)(MA|Avg|SMA|Sum|ATR|ADX|PDI|MDI|CCI|BBTop|HVOL)(_?\d|\s*\()", str([getattr(s, "__dict__", s) for s in strategies]), re.I)
    index = getattr(data, "index", None)
    if (not found or not isinstance(index, pd.MultiIndex) or not isinstance(index.levels[0], pd.DatetimeIndex)
            or (index.levels[0].day_of_week >= 5).mean() < 0.02 or index.levels[0].hour.any()):
        return None
    (days, names), count = index.codes, len(index.levels[1])  # the places in the sorted levels: quick, a sweep asks at every test
    weekend = (index.levels[0].day_of_week >= 5)[days]
    if not weekend.any():
        return None
    between = (days > days[weekend].min()) & (days < days[weekend].max())
    stocks = index.levels[1][(np.bincount(names[between], minlength=count) > 0) & (np.bincount(names[weekend], minlength=count) == 0)]
    return (f"{found[1]} counts weekends as days in this run, and {stocks[0]} has no bar on them: 20 days are about 14 bars. "
            "Write rt_ma(C, 20) for MA(C, 20), or test stocks and coins in separate runs") if len(stocks) else None


def dropped_entries_lines(rows: Any) -> list[str]:
    """That notice as the rows of a result carry it, once, and the other notices about the run's data."""
    said = list(dict.fromkeys(str(event["message"]) for row in rows or () for event in
                              row.get("warning_events") or row.get("engine_warning_details") or () if event.get("handler") in ("dropped_entries", "data_notice")))
    return said + list(dict.fromkeys(row["tests_only"] for row in rows or () if row.get("tests_only")))


def python_dropped_entries_event(portfolio: Any, state: Any, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """``dropped_entries_event`` of a run of the Python engine."""
    closes = (getattr(portfolio, "matrices", None) or {}).get("C")
    if closes is None or portfolio.symbols is None or portfolio.bar_dates is None:
        return None
    return dropped_entries_event(python_dropped_entries(portfolio, state, rows), rows, portfolio.symbols, portfolio.bar_dates,
                                 lambda j: np.flatnonzero(np.isfinite(closes[:, j])))


def python_dropped_entries(portfolio: Any, state: Any, rows: list[dict[str, Any]]) -> list[tuple[int, int, int]]:
    """The Python engine's (row, strategy, symbol) records for ``dropped_entries_event``: a setup whose symbol has no bar on the
    row after it but a later one, that does not wait for it, while the strategy does not hold the symbol and has a free slot.
    The Rust engine counts the same in its own loop."""
    # A bar with a price missing or not positive fills no order, so an entry due on it is lost as well.
    has_bar = np.logical_and.reduce([np.isfinite(portfolio.matrices[name]) & (portfolio.matrices[name] > 0) for name in "OHLC"])
    before, after = np.logical_or.accumulate(has_bar), np.logical_or.accumulate(has_bar[::-1])[::-1]
    gaps = ~has_bar & before & after
    gaps[:max(int(portfolio.start_idx), 0)] = False
    if portfolio.entry_signals_packed is None or not gaps.any():
        return []
    column = {str(symbol): j for j, symbol in enumerate(portfolio.symbols)}
    events = []
    for si, strategy in enumerate(portfolio.strategies):
        if (strategy.is_tracker or strategy.position_mode == "target" or strategy.allow_missing_bar is False
                or strategy.entry_time in ("this_close", "next_close")  # the switch does not cover those
                or strategy.entry_setup_fallback_ast is not None or getattr(strategy, "entry_setup_static_gate", None) is not None):
            continue
        signals = np.argwhere(np.asarray(portfolio.entry_signals_packed[si], dtype=bool) & gaps)
        if not len(signals):
            continue
        held = [(column[str(trade["symbol"])], trade["entry_date"], trade["exit_date"]) for trade in rows[si].get("trades") or ()]
        held += [(j, state.entry_bar_idx[si, j], len(gaps)) for j in np.flatnonzero(state.active[si])]
        symbol, entry, end = np.asarray(held, dtype=np.int64).reshape(-1, 3).T
        for t, j in signals.tolist():
            own = np.unique(symbol[(entry <= t) & (end > t)])
            if j not in own and len(own) < int(strategy.max_positions):
                events.append((t, si, j))
    return events


@dataclass(frozen=True, slots=True)
class ResultInputs:
    """Plain producer data for result finalization; D bars, S strategies, N symbols."""

    strategies: tuple[dict[str, Any], ...]  # S name, allocation, tracker and RealTest settings.
    symbols: list[str]  # N symbol labels, including inferred SYM labels.
    bar_dates: list[Any] | None  # D reporting dates, or absent.
    initial_capital: float  # Initial account capital.
    equity_curves: np.ndarray | None  # (D, S+1) account then gross strategy curves.
    strategy_net_equity_curves: np.ndarray | None  # (D, S) net attribution, or absent.
    strategy_initial_capital: np.ndarray | None  # (S,) starting sleeve capitals, or absent.
    has_strategy_cash: bool  # Whether attribution has a per-strategy cash book.
    final_account_cash: float | None  # Last account cash balance, or absent.
    account_position_mark: float | None  # Open real-position mark from the ledger, or absent.
    account_ledger_evidence_hash: str | None  # Account-summary ledger evidence hash.
    trades: tuple[list[dict[str, Any]], ...]  # S completed raw trade-piece lists.
    trade_annotations: tuple[list[dict[str, Any]], ...]  # Contract/roll labels aligned with trades.
    entry_signal_matches: tuple[int, ...]  # S post-start signal counts, without packed signals.
    exposure_notional: tuple[np.ndarray, ...] | None  # S arrays (D, 2), long/short notional.
    open_positions: tuple[tuple[int, int, int], ...]  # Active (strategy, symbol, entry row) records.
    cash_in_out: np.ndarray  # (D,) normalized account cash flows for native reporting.
    realtest_use_combined_equity: bool  # Default RealTest allocation-basis policy.
    selector_snapshots: dict[str, dict[str, Any]]  # Compact snapshots keyed by scope ID.
    selector_scope_ids: tuple[str | None, ...]  # S selector scope IDs, or absent per strategy.
    roll_provenance: dict[str, Any] | None  # Futures roll provenance, or absent.
    roll_cost_policy: str | None  # Effective apply/none roll-cost policy, or absent.
    roll_cost_source: str | None  # Effective roll-cost source, or absent.
    beta_payload: dict[str, Any] | None  # Beta exposure records and constraint summary.
    allocator_trace: list[dict[str, Any]] | None  # Optional allocator debug records.
    symbol_data_endings: list[dict[str, Any]]  # Symbol-end settlement records.
    maintenance_decisions: list[dict[str, Any]] | None  # Plain account maintenance decisions.
    maintenance_terminal_status: str | None  # Account maintenance outcome, or absent.
    # Target records; mask (S,), quantities/held mask (S,N), marks/point values (N,).
    target: dict[str, Any] | None
    # (D, S) owner CashList deposits and withdrawals (in the owner's net curve, not P&L), or absent.
    owner_cash_flows: np.ndarray | None = None
    shared_cash: bool = True  # False: every strategy has its own cash.


def result_inputs_from_engine(
    state: SimulationState,
    portfolio: CompiledPortfolio,
    *,
    point_value: float | np.ndarray | None = None,
) -> ResultInputs:
    """Extract the small result contract; this is the sole engine-object reader."""
    matrices = getattr(portfolio, "matrices", None)
    matrix_metadata = dict(getattr(portfolio, "matrix_metadata", None) or {})
    symbols = getattr(portfolio, "symbols", None)
    if isinstance(symbols, (list, tuple)) and len(symbols) > 0:
        symbols = [str(symbol) for symbol in symbols]
    else:
        count = 0
        if isinstance(matrices, dict):
            for value in matrices.values():
                if (
                    isinstance(value, np.ndarray)
                    and value.ndim == 2
                    and value.shape[1] >= 0
                ):
                    count = int(value.shape[1])
                    break
        symbols = [f"SYM{i}" for i in range(count)]
    strategies = tuple(
        {
            "name": str(getattr(strategy, "name", f"strategy_{i}")),
            "trade_name": str(getattr(strategy, "name", i)),
            "allocation": float(getattr(strategy, "allocation", 0.0) or 0.0),
            "is_tracker": bool(getattr(strategy, "is_tracker", False)),
            "realtest_compounded": getattr(strategy, "realtest_compounded", None),
            "realtest_drawdown_compounded": getattr(
                strategy, "realtest_drawdown_compounded", None
            ),
            "allocation_basis": getattr(strategy, "allocation_basis", None),
            "allocation_scale": getattr(strategy, "allocation_scale", 1.0),
        }
        for i, strategy in enumerate(portfolio.strategies)
    )
    account_rows = [
        i for i, strategy in enumerate(strategies) if not strategy["is_tracker"]
    ] or list(range(len(strategies)))
    active = getattr(state, "active", None)
    account_position_mark = None
    if active is None or not bool(np.any(np.asarray(active)[account_rows])):
        account_position_mark = 0.0
    elif getattr(state, "account_ledger_events", None):
        account_position_mark = float(
            sum(
                float(getattr(event, "position_mark_delta", 0.0))
                for event in state.account_ledger_events or ()
            )
        )
    state_cash = getattr(state, "cash", None)
    final_account_cash = (
        float(state_cash[0]) if state_cash is not None and len(state_cash) else None
    )
    raw_trades = getattr(state, "trades", ())
    trades = tuple(
        [
            dict(trade)
            for trade in (raw_trades[i] if i < len(raw_trades) else ())
            if isinstance(trade, dict)
        ]
        for i in range(len(strategies))
    )
    trade_annotations = tuple(
        [
            _trade_annotations(trade, matrices, matrix_metadata)
            for trade in strategy_trades
        ]
        for strategy_trades in trades
    )
    signal_owner = getattr(portfolio, "entry_signals_packed", None)
    if signal_owner is None:
        # The legacy metadata helper also accepts a reporting-only engine snapshot.
        entry_signal_matches = (0,) * len(strategies)
    else:
        execution_start = min(max(0, int(portfolio.start_idx)), signal_owner.shape[1])
        entry_signal_matches = tuple(
            int(
                np.count_nonzero(
                    np.asarray(signal_owner[i], dtype=np.bool_)[execution_start:]
                )
            )
            for i in range(len(strategies))
        )
    open_positions = (
        tuple(
            (i, int(symbol), int(state.entry_bar_idx[i, symbol]))
            for i in range(len(strategies))
            for symbol in np.flatnonzero(active[i])
        )
        if active is not None
        else ()
    )
    equity_curves = getattr(state, "equity_curves", None)
    n_bars = len(equity_curves) if equity_curves is not None else 0
    # The driver's account cash flows: a 1-D series only (a (D, N) matrix of that name is a data column).
    flows = next((matrices[key] for key in ("cash_in_out", "CashInOut") if isinstance(matrices, dict)
                  and matrices.get(key) is not None and np.ndim(matrices[key]) != 2), None)
    flows = (
        np.asarray(flows, dtype=float).ravel()
        if hasattr(flows, "shape")
        else np.zeros(n_bars)
    )
    if len(flows) != n_bars:
        flows = np.zeros(n_bars)
    snapshots = matrix_metadata.get("selector_snapshots")
    selector_snapshots = (
        {
            str(scope_id): dict(snapshot)
            for scope_id, snapshot in snapshots.items()
            if isinstance(snapshot, dict)
        }
        if isinstance(snapshots, dict)
        else {}
    )
    strategy_objs = getattr(portfolio, "strategy_objs", None)
    scope_ids = []
    for i in range(len(strategies)):
        contract = (
            getattr(strategy_objs[i], "_selector_contract", None)
            if isinstance(strategy_objs, list) and i < len(strategy_objs)
            else None
        )
        if hasattr(contract, "to_dict") and callable(contract.to_dict):
            contract = contract.to_dict()
        scope_id = contract.get("scope_id") if isinstance(contract, dict) else None
        scope_ids.append(str(scope_id) if scope_id is not None else None)
    roll_provenance = (
        dict(matrices.get("futures_roll_provenance") or {})
        if isinstance(matrices, dict)
        and isinstance(matrices.get("futures_roll_provenance"), dict)
        else None
    )
    roll_cost_policy = (
        str(matrix_metadata.get("roll_cost_policy") or matrices.get("roll_cost_policy"))
        if isinstance(matrices, dict)
        and (
            matrix_metadata.get("roll_cost_policy") or matrices.get("roll_cost_policy")
        )
        in {"apply", "none"}
        else None
    )
    roll_cost_source = (
        "explicit_none"
        if roll_cost_policy == "none"
        else (
            str(
                (roll_provenance or {}).get("cost_source")
                or matrices.get("roll_cost_source")
            )
            if roll_cost_policy == "apply" and isinstance(matrices, dict)
            else None
        )
    )
    if roll_cost_policy is not None and matrix_metadata.get("roll_cost_source"):
        roll_cost_source = str(matrix_metadata["roll_cost_source"])
    beta_payload = None
    beta_calculation = getattr(portfolio, "beta_calculation", None)
    if beta_calculation is not None:
        from photontest.engine.beta_policy import BETA_POLICY_SCHEMA

        policy = beta_calculation.policy
        beta_payload = {
            "beta_policy_schema": BETA_POLICY_SCHEMA,
            "beta_exposure_series": list(state.beta_exposure_series or []),
            "beta_constraint_summary": {
                "min_net_beta_exposure": policy.min_net_beta_exposure,
                "max_net_beta_exposure": policy.max_net_beta_exposure,
                "max_gross_beta_exposure": policy.max_gross_beta_exposure,
                **dict(state.beta_constraint_counts or {}),
            },
        }
    target = None
    target_state = getattr(state, "target_state", None)
    if target_state is not None and any(target_state.strategy_mask):
        close = np.asarray(portfolio.matrices.get("C"), dtype=float)
        if close.ndim == 2 and len(close):
            finite = np.isfinite(close)
            priced = np.flatnonzero(finite.any(axis=0))
            last_row = len(close) - 1 - np.argmax(finite[:, priced][::-1], axis=0)
            last_prices = np.zeros(close.shape[1])
            last_prices[priced] = close[last_row, priced]
        else:
            last_prices = np.zeros(len(symbols))
        fixed_sides = np.asarray(portfolio.sides, dtype=np.int8)
        side_rows = np.broadcast_to(fixed_sides[:, None], state.shares.shape).copy()
        side_rows[target_state.strategy_mask, :] = target_state.sides[
            target_state.strategy_mask, :
        ]
        target = {
            "strategy_mask": np.asarray(target_state.strategy_mask, dtype=bool).copy(),
            "adjustments": target_state.payload_adjustments(),
            "orders": [dict(order) for order in target_state.orders],
            "fills": [dict(fill) for fill in target_state.fills],
            "episodes": target_state.payload_episodes(),
            "decisions": [dict(decision) for decision in target_state.decisions],
            "last_prices": last_prices,
            "quantities": side_rows * state.shares,
            "held_positions": state.shares != 0,
            "prior_targets": dict(target_state.prior_targets),
            "point_value": point_value,
        }
    exposure = getattr(state, "exposure_notional", None)
    maintenance = getattr(state, "maintenance_decisions", None)
    dates = getattr(portfolio, "bar_dates", None)
    return ResultInputs(
        strategies=strategies,
        symbols=symbols,
        bar_dates=list(dates) if dates is not None else None,
        initial_capital=float(getattr(portfolio, "initial_capital", 0.0) or 0.0),
        equity_curves=equity_curves,
        strategy_net_equity_curves=getattr(state, "strategy_net_equity_curves", None),
        strategy_initial_capital=getattr(state, "strategy_initial_capital", None),
        has_strategy_cash=getattr(state, "cash_strat", None) is not None,
        shared_cash=getattr(state, "cash_strat", None) is None,
        final_account_cash=final_account_cash,
        account_position_mark=account_position_mark,
        account_ledger_evidence_hash=getattr(
            state, "account_ledger_evidence_hash", None
        ),
        trades=trades,
        trade_annotations=trade_annotations,
        entry_signal_matches=entry_signal_matches,
        exposure_notional=(
            tuple(exposure[:, i].copy() for i in range(len(strategies)))
            if exposure is not None
            else None
        ),
        open_positions=open_positions,
        cash_in_out=flows,
        realtest_use_combined_equity=bool(
            matrix_metadata.get("realtest_use_combined_equity", True)
        ),
        selector_snapshots=selector_snapshots,
        selector_scope_ids=tuple(scope_ids),
        roll_provenance=roll_provenance,
        roll_cost_policy=roll_cost_policy,
        roll_cost_source=roll_cost_source,
        beta_payload=beta_payload,
        allocator_trace=getattr(state, "allocator_trace", None),
        symbol_data_endings=[
            dict(item) for item in (getattr(state, "symbol_data_endings", None) or ())
        ],
        maintenance_decisions=(
            [asdict(decision) for decision in maintenance]
            if maintenance is not None
            else None
        ),
        maintenance_terminal_status=getattr(state, "maintenance_terminal_status", None),
        owner_cash_flows=(
            np.stack([np.zeros(len(equity_curves)) if st.owner_cash_in_out is None
                      else np.asarray(st.owner_cash_in_out, dtype=float) for st in portfolio.strategies], axis=1)
            if equity_curves is not None and any(getattr(st, "owner_cash_in_out", None) is not None
                                                 for st in portfolio.strategies)
            else None
        ),
        target=target,
    )


def _trade_annotations(
    t: dict[str, Any],
    matrices: dict[str, np.ndarray] | None,
    matrix_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """Decode the contract endpoints and held-period roll IDs, without retaining matrices."""
    entry_date = t.get("entry_date", -1)
    exit_date = t.get("exit_date", -1)
    try:
        entry_i = int(entry_date)
    except Exception:
        entry_i = -1
    try:
        exit_i = int(exit_date)
    except Exception:
        exit_i = entry_i
    try:
        sym_idx = int(t.get("symbol_idx", -1))
    except Exception:
        sym_idx = -1
    out: dict[str, Any] = {}
    entry_contract = decode_extra_matrix_value(
        matrices, matrix_metadata, "contract", entry_i, sym_idx
    )
    exit_contract = decode_extra_matrix_value(
        matrices, matrix_metadata, "contract", exit_i, sym_idx
    )
    if entry_contract is not None:
        out["entry_contract"] = entry_contract
    if exit_contract is not None:
        out["exit_contract"] = exit_contract
    if isinstance(matrices, dict) and "futures_roll_event_id" in matrices:
        roll_event_ids: list[str] = []
        for bar_index in range(max(0, entry_i + 1), exit_i + 1):
            value = decode_extra_matrix_value(
                matrices, matrix_metadata, "futures_roll_event_id", bar_index, sym_idx
            )
            text = str(value or "").strip()
            if text and text not in roll_event_ids:
                roll_event_ids.append(text)
        if roll_event_ids:
            out["roll_event_ids"] = roll_event_ids
    return out


def _finite_float(value: Any) -> float | None:
    """The value as a finite float, or None (nan, infinite, or not a number: a restored history may hold None)."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) else None


def _trade_to_v1(
    t: dict[str, Any],
    symbols: list[str],
    annotations: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Runs once per trade piece: plain float math only, a numpy call on one number costs as much as ten lines here.
    get = t.get
    entry_i, exit_i, sym_idx = int(get("entry_date", -1)), int(get("exit_date", -1)), int(get("symbol_idx", -1))
    symbol = symbols[sym_idx] if 0 <= sym_idx < len(symbols) else f"SYM{max(sym_idx, 0)}"
    side_i = int(get("side", 1) or 1)
    entry_px, exit_px = float(get("entry_price", nan)), float(get("exit_price", nan))
    entry_finite, exit_finite = isfinite(entry_px), isfinite(exit_px)
    shares = float(get("shares", 0.0) or 0.0)
    # WS3.4.a: PnL is per-point * point_value (contract multiplier). Default 1.0 for equities/crypto
    # => byte-identical; the engine carries point_value on the trade record so this recompute matches
    # the in-engine equity (otherwise backtest and recon disagree on futures).
    point_value = float(get("point_value", 1.0) or 1.0)
    entry_rate, exit_rate = float(get("entry_rate", 1.0)), float(get("exit_rate", 1.0))
    gross_pnl = (exit_px - entry_px) * shares * side_i * point_value if entry_finite and exit_finite else 0.0
    if "entry_value" in t:
        gross_pnl = (float(t["exit_value"]) - float(t["entry_value"])) * side_i
    entry_commission = float(get("entry_commission", 0.0) or 0.0)
    exit_commission = float(get("exit_commission", get("commission", 0.0)) or 0.0)
    direct_costs = entry_commission + exit_commission
    net_pnl = _finite_float(get("pnl"))
    if net_pnl is None:
        net_pnl = gross_pnl - direct_costs
    raw_entry_px, raw_exit_px = _finite_float(get("raw_entry_price")), _finite_float(get("raw_exit_price"))
    slippage = 0.0
    if raw_entry_px is not None and raw_exit_px is not None and entry_finite and exit_finite:
        # WS3.4.a: slippage is a per-contract dollar cost: scale by point_value like pnl.
        slippage = ((exit_px - raw_exit_px) * exit_rate - (entry_px - raw_entry_px) * entry_rate) * shares * side_i * point_value
    out = {
        "entry_date": entry_i,
        "exit_date": exit_i,
        "symbol": symbol,
        "side": SIDE_MAP.get(side_i, "long"),
        "entry_price": entry_px if entry_finite else 0.0,
        "exit_price": exit_px if exit_finite else 0.0,
        "shares": shares,
        "gross_pnl": gross_pnl,
        "direct_costs": direct_costs,
        "pnl": net_pnl,
        # Driver `bars` is the fill-bar holding period (exit - entry); same-bar exits are 0.
        "bars_held": int(t["bars"]) if "bars" in t else exit_i - entry_i,
        "slippage": slippage,
    }
    if "entry_timestamp" in t:
        out["entry_timestamp"] = t["entry_timestamp"]
    if "exit_timestamp" in t:
        out["exit_timestamp"] = t["exit_timestamp"]
    for name, source, extreme in (("mae_pnl", "mae", min), ("mfe_pnl", "mfe", max)):
        excursion = _finite_float(t[source]) if source in t else None
        if excursion is not None:
            if entry_px and isfinite(exit_px / entry_px):  # the exit is a point too
                excursion = extreme(excursion, side_i * ((t["exit_value"] / t["entry_value"] if t.get("entry_value") else exit_px / entry_px) - 1.0))
            out[name] = excursion
    for name in ("allocation_basis", "fraction", "raw_entry_price", "raw_exit_price", "roll_costs"):
        if name in t:
            try:
                out[name] = float(t[name])
            except (TypeError, ValueError):
                out[name] = nan
    if "entry_commission" in t:
        out["entry_commission"] = entry_commission
    if "exit_commission" in t:
        out["exit_commission"] = exit_commission
    for name in ("entry_kind", "exit_kind", "entry_timing_basis", "exit_timing_basis"):
        if name in t:
            out[name] = str(t[name] or "")
    if "partial" in t:
        out["partial"] = bool(t["partial"])
    if get("tracker"):
        out["tracker"] = True
    # WS3.4.a: carry the contract multiplier + exited/entered quantities through so callers/tests can
    # read them (the v1 trade dict otherwise drops qty_in/qty_out). point_value defaults to 1.0.
    if "qty_out" in t:
        out["qty_out"] = float(t["qty_out"] or 0.0)
    if "qty_in" in t:
        out["qty_in"] = float(t["qty_in"] or 0.0)
    out["point_value"] = point_value
    if "entry_value" in t:
        out.update({key: float(t[key]) for key in ("entry_value", "exit_value", "entry_rate", "exit_rate")})
    if "dividends" in t:
        out["dividends"] = float(t["dividends"])
    if "funding_accrual" in t:
        funding_accrual = float(t["funding_accrual"] or 0.0)
        out["funding_accrual"] = funding_accrual
        out["pnl_incl_funding"] = net_pnl + funding_accrual
    if annotations:
        out.update(annotations)
    for name in ("value_in", "value_out", "reason_code"):
        if name in t:
            out[name] = t[name]
    return out


def _holds_unallocated_cash(net_residual: np.ndarray, port_curve: list[float] | np.ndarray) -> bool:
    """Whether the account remainder is real cash, not float rounding of the attribution.

    The tolerance scales with the account: a 1e-8 remainder on a million-sized book
    is noise, and as its own curve it showed a -300% drawdown.
    """
    scale = max(1.0, float(np.max(np.abs(np.asarray(port_curve, dtype=float)))))
    return bool(np.any(np.abs(net_residual) > 1e-9 * scale))


def _sizing_money(inputs: ResultInputs, si: int, own, account, offset: float, compounded: bool = True):
    """The money strategy ``si`` sizes its trades from, the base of its percentages, at the bars of its own net curve
    ``own`` and the ``account`` curve, before any leverage factor. None: its own capital, as it stands. ``offset``
    moves that capital onto the account's start when no strategy declares an allocation."""
    strategy = inputs.strategies[si]
    basis, scale = strategy["allocation_basis"], float(strategy["allocation_scale"])
    shares_account = (inputs.shared_cash and inputs.realtest_use_combined_equity and not strategy["is_tracker"])
    if (strategy["realtest_compounded"] is None and not strategy["is_tracker"] and inputs.target is not None
            and inputs.target["strategy_mask"][si]):
        return account * (strategy["allocation"] or 1.0)  # a weight book: that part of the whole account
    if basis == "combined" or basis is None and compounded and shares_account:
        return account * scale
    if basis == "own":
        return (own + offset) * scale
    if basis == "start" or not compounded:
        return np.full(len(account), (float(inputs.strategy_initial_capital[si]) + offset) * scale)
    return None


def _account_offsets(inputs: ResultInputs) -> np.ndarray:
    """Per strategy the account's start less its own; zero for a tracker or a strategy that trades on its own cash."""
    starts = np.asarray(inputs.strategy_initial_capital, dtype=float)
    own = np.array([strategy["allocation_basis"] is None and (strategy["is_tracker"] or not inputs.shared_cash)
                    for strategy in inputs.strategies])
    declared = any(float(strategy["allocation"] or 0.) for strategy in inputs.strategies if not strategy["is_tracker"])
    return np.zeros(len(starts)) if declared else np.where(own, 0.0, float(inputs.initial_capital) - starts)


def _percent_curve(inputs: ResultInputs, si: int, row: dict[str, Any], net: np.ndarray, start: float,
                   offset: float) -> tuple[float, np.ndarray]:
    """The money ``_sizing_money`` starts at and its growth at each bar's profit over that bar's money, NaN from the
    first bar that earns or loses on money that is not above zero. A script row keeps the periods RealTest's rules gave it."""
    from photontest.metrics.calculator import bar_returns

    if row.get("realtest_compounded") is not None:
        profit, money = (np.asarray(row[key], dtype=float) for key in ("realtest_period_profit", "realtest_period_allocation"))
        fixed = not row["realtest_compounded"]
        first = float(money[0]) if fixed else float(row["realtest_start_equity"])
    else:
        account = np.asarray(inputs.equity_curves[:, 0], dtype=float)
        money = _sizing_money(inputs, si, np.r_[start, net[:-1]], np.r_[float(inputs.initial_capital), account[:-1]], offset)
        money = np.r_[start, net[:-1]] if money is None else money
        fixed, first = False, float(money[0])
        profit = np.diff(net, prepend=start)
        if inputs.owner_cash_flows is not None:
            profit = profit - np.asarray(inputs.owner_cash_flows, dtype=float)[:, si]
    returns = bar_returns(profit, money)
    if fixed:
        return first, first + np.cumsum(np.where(np.isnan(returns), np.nan, profit))
    return first, first * np.cumprod(1.0 + returns)


def _exposure_series(notional: np.ndarray, curve: list[float] | np.ndarray) -> dict[str, list[float]]:
    equity = curve if isinstance(curve, np.ndarray) and curve.dtype == np.float64 else np.asarray(curve, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        long = notional[:, 0] / equity
        short = notional[:, 1] / equity
    return {
        "gross_exposure_frac": (long + short).tolist(),
        "net_exposure_frac": (long - short).tolist(),
        "long_exposure_frac": long.tolist(),
        "short_exposure_frac": short.tolist(),
    }


def _realtest_result_metadata(state, portfolio, result, members, combined=False):
    """Existing helper entry point; all engine reads go through the shared adapter."""
    _realtest_metadata_from_inputs(
        result_inputs_from_engine(state, portfolio), result, members, combined=combined
    )


def _realtest_shared_context(inputs: ResultInputs) -> dict[str, Any] | None:
    strategies = inputs.strategies
    if not any(strategy['realtest_compounded'] is not None for strategy in strategies):
        return None
    capital = float(inputs.initial_capital)
    starts = np.asarray(inputs.strategy_initial_capital, dtype=float)
    real = [i for i, strategy in enumerate(strategies) if not strategy['is_tracker']]
    offset = _account_offsets(inputs)
    account = np.asarray(inputs.equity_curves[:, 0], dtype=float)
    account_previous = np.r_[capital, account[:-1]]
    flows = inputs.cash_in_out
    owner_flows = (np.asarray(inputs.owner_cash_flows, dtype=float)
                   if inputs.owner_cash_flows is not None else None)
    owner_total = 0.0 if owner_flows is None else owner_flows[:, real].sum(axis=1)
    return {
        "capital": capital, "starts": starts, "real": real, "offset": offset,
        "account": account, "account_previous": account_previous, "flows": flows,
        "owner_flows": owner_flows, "owner_total": owner_total,
    }


def realtest_period_profit(inputs: Any, ctx: Mapping[str, Any], si: int) -> tuple[np.ndarray, np.ndarray]:
    """Strategy ``si``'s profit in dollars after costs at each bar, and the money its row stood at the bar before."""
    capital, real, account_previous, flows = ctx["capital"], ctx["real"], ctx["account_previous"], ctx["flows"]
    starts, owner_flows = ctx["starts"], ctx["owner_flows"]
    native_start = float(starts[si] + ctx["offset"][si])
    net = np.asarray(inputs.strategy_net_equity_curves[:, si], dtype=float)
    previous = np.r_[starts[si], net[:-1]]
    if real == [si] and abs(native_start - capital) <= 1e-9 * max(1.0, abs(capital)):
        # The sole real strategy owns the account: its row is the account, including
        # account-owned interest (native interest_margin, sole_stock_pct_comp).
        return ctx["account"] - account_previous - flows - ctx["owner_total"], account_previous
    profits = net - previous - (0.0 if owner_flows is None else owner_flows[:, si])
    if inputs.has_strategy_cash and si in real:
        # The driver assigns the rounding remainder to the final real sleeve.
        share = flows / len(real)
        if si == real[-1]:
            share = flows - share * (len(real) - 1)
        profits = profits - share
    return profits, previous


def _realtest_metadata_from_inputs(inputs: ResultInputs, result, members, combined=False, _shared: dict[str, Any] | None = None):
    """Derive native reporting periods from completed net curves; sizing is untouched."""
    strategies = inputs.strategies
    ctx = _shared if _shared is not None else _realtest_shared_context(inputs)
    if ctx is None:
        return
    capital = ctx["capital"]
    starts = ctx["starts"]
    offset = ctx["offset"]
    native_start = capital if combined else float(starts[members[0]] + offset[members[0]])
    flag = any(bool(strategies[i]['realtest_compounded']) for i in members)
    dd_flag = any(bool(strategies[i]['realtest_drawdown_compounded'] if strategies[i]['realtest_drawdown_compounded'] is not None else strategies[i]['realtest_compounded']) for i in members)
    account = ctx["account"]
    account_previous = ctx["account_previous"]
    flows = ctx["flows"]
    # CashList amounts are in their owner's curve and the account; no period profit (native wave_v/cashlist).
    owner_total = ctx["owner_total"]
    if combined:
        profits = account - account_previous - flows - owner_total
        allocations = account_previous if flag else np.full(len(account), native_start)
    else:
        si = members[0]
        profits, previous = realtest_period_profit(inputs, ctx, si)
        allocations = _sizing_money(inputs, si, previous, account_previous, offset[si], dd_flag)
        if allocations is None:
            allocations = previous + offset[si]
    entries = [int(trade['entry_date']) for trade in result.get('trades', [])]
    entries.extend(entry_row for si, symbol, entry_row in inputs.open_positions if si in members)
    # a target sleeve has no trades: its first fill opens its first position
    target_info = inputs.target
    if target_info is not None:
        first_fill = target_info.get("first_fill_bar")
        if first_fill is not None:
            entries.extend(first_fill[si] for si in members if si in first_fill)
        else:
            entries.extend(int(fill["bar_index"]) for fill in target_info.get("fills", ())
                           if fill.get("strategy_index") is not None and int(fill["strategy_index"]) in members
                           and fill.get("bar_index") is not None)
    first = min(entries, default=-1)
    dates = inputs.bar_dates
    result.update(realtest_compounded=flag, realtest_drawdown_compounded=dd_flag,
                  realtest_start_equity=native_start,
                  realtest_period_profit=profits.tolist(), realtest_period_allocation=allocations.tolist(),
                  realtest_first_entry_date=str(dates[first]) if dates is not None and first >= 0 else None)


def _pnl_attribution(state, portfolio, recording, account_rows):
    """Arithmetic contributions from position economics, with an account remainder.

    StatsGroups may overlap: they are views of member P&L, not an additive partition.
    Cash deposits/withdrawals are reported separately and excluded from P&L.
    """
    account_rows = [i for i in account_rows if not portfolio.strategies[i].is_tracker]
    equity = np.asarray(state.equity_curves[:, 0], dtype=float)
    previous = np.r_[float(portfolio.initial_capital), equity[:-1]]
    flows = recording["external_flows"]
    portfolio_pnl = equity - previous - flows
    profit = recording["position_profit"]
    daily = np.diff(profit, axis=0, prepend=np.zeros_like(profit[:1]))
    by_strategy = {str(portfolio.strategies[i].name): daily[:, i].sum(axis=1)
                   for i in account_rows}
    by_side = {name: daily[:, account_rows, side].sum(axis=1)
               for side, name in enumerate(("long", "short"))}
    group_members = np.asarray(portfolio.stats_group_members, dtype=bool)
    groups = {str(name): sum((daily[:, i].sum(axis=1) for i in account_rows
                            if group_members[g, i]), np.zeros(len(equity)))
              for g, name in enumerate(portfolio.stats_group_names)}
    residual = portfolio_pnl - sum(by_strategy.values(), np.zeros(len(equity)))
    # Within a session every bar uses the previous daily close. At the daily
    # close this is exactly arithmetic daily P&L / prior portfolio equity.
    # The sessions are the daily rows' (recording["symbol_day"]).
    session_day = np.asarray(recording["symbol_day"])
    first = np.r_[True, session_day[1:] != session_day[:-1]]
    starts = np.maximum.accumulate(np.where(first, np.arange(len(equity)), 0))
    contribution_base = previous[starts]

    symbol_start = int(recording["symbol_start_bar"])
    symbol_day = int(recording["symbol_day"][symbol_start]) if symbol_start < len(equity) else len(recording["symbol_dates"])
    symbol_daily = np.diff(recording["symbol_profit"][symbol_day:], axis=0,
                           prepend=recording["symbol_baseline"][None, :])
    symbols = portfolio.symbols or [f"SYM{j}" for j in range(symbol_daily.shape[1])]

    def contribution(values):
        return np.cumsum(np.divide(values, contribution_base, out=np.zeros_like(values), where=contribution_base != 0)).tolist()

    # Exposure at each session's last bar, sessions as daily_by_symbol: closing notional / that bar's closing
    # account equity. Stored notionals are positive on both sides; short is reported negative (0.0 - x keeps +0.0).
    last = np.flatnonzero(np.r_[session_day[1:] != session_day[:-1], True])[symbol_day:]
    with np.errstate(divide="ignore", invalid="ignore"):
        fractions = np.asarray(state.exposure_notional, dtype=float)[last] / equity[last][:, None, None]
    long_frac, short_frac = fractions[..., 0], 0.0 - fractions[..., 1]

    def exposure(long, short):
        return {"gross": (long - short).tolist(), "net": (long + short).tolist(),
                "long": long.tolist(), "short": short.tolist()}
    zero = np.zeros(len(last))
    return {
        "basis": "position_net_pnl_plus_account_residual",
        "contribution_basis": "cumulative_sum_of_daily_pnl_divided_by_prior_daily_portfolio_equity",
        "contribution_prior_equity": contribution_base.tolist(),
        "dates": [str(date) for date in (portfolio.bar_dates or range(len(equity)))],
        "portfolio_pnl": portfolio_pnl.tolist(), "external_flows": flows.tolist(),
        "by_strategy": {k: v.tolist() for k, v in by_strategy.items()},
        "by_side": {k: v.tolist() for k, v in by_side.items()},
        "by_stats_group": {k: v.tolist() for k, v in groups.items()},
        "account_residual": residual.tolist(),
        "daily_by_symbol": {
            "dates": recording["symbol_dates"][symbol_day:],
            "pnl": {str(symbol): values.tolist() for symbol, values in zip(symbols, symbol_daily.T)},
        },
        "contributions": {
            "portfolio": contribution(portfolio_pnl),
            "by_strategy": {k: contribution(v) for k, v in by_strategy.items()},
            "by_side": {k: contribution(v) for k, v in by_side.items()},
            "by_stats_group": {k: contribution(v) for k, v in groups.items()},
            "account_residual": contribution(residual),
        },
        "exposure": {
            "basis": "fraction_of_current_daily_portfolio_equity",
            "dates": recording["symbol_dates"][symbol_day:],
            "by_strategy": {str(portfolio.strategies[i].name): exposure(long_frac[:, i], short_frac[:, i])
                            for i in account_rows},
            "by_stats_group": {
                str(name): exposure(sum((long_frac[:, i] for i in account_rows if group_members[g, i]), zero),
                                    sum((short_frac[:, i] for i in account_rows if group_members[g, i]), zero))
                for g, name in enumerate(portfolio.stats_group_names)},
        },
    }


def build_results(
    state: SimulationState,
    portfolio: CompiledPortfolio,
    *,
    include_orders: bool = False,
    include_allocator_debug: bool = False,
    include_portfolio_records: bool = True,
    result_recording: dict[str, Any] | None = None,
    point_value: float | np.ndarray | None = None,
) -> list[dict[str, Any]]:
    inputs = result_inputs_from_engine(state, portfolio, point_value=point_value)
    out = build_results_from_inputs(
        inputs,
        include_orders=include_orders,
        include_allocator_debug=include_allocator_debug,
        include_portfolio_records=include_portfolio_records,
    )
    attach_nonfinite_quantity(out, getattr(state, "nonfinite_quantity_events", None), inputs.symbols,
                              inputs.bar_dates)
    if result_recording is not None:
        # Requested recordings read the engine state; they are attached to the PORTFOLIO row (and to the
        # single row run_backtest returns for a one-strategy book).
        port_res = out[-1]
        account_rows = [i for i, strategy in enumerate(inputs.strategies) if not strategy["is_tracker"]] or list(
            range(len(inputs.strategies)))
        if "position_profit" in result_recording:
            attribution = _pnl_attribution(state, portfolio, result_recording, account_rows)
            port_res["pnl_attribution"] = attribution
            if len(portfolio.strategies) == 1:
                out[0]["pnl_attribution"] = attribution
        if "refused_entries" in result_recording:
            refused_entries = _compact_refused_entries(result_recording["refused_entries"])
            port_res["refused_entries"] = refused_entries
            if len(portfolio.strategies) == 1:
                out[0]["refused_entries"] = refused_entries
    return out


def build_results_from_inputs(
    inputs: ResultInputs,
    *,
    include_orders: bool = False,
    include_allocator_debug: bool = False,
    include_portfolio_records: bool = True,
) -> list[dict[str, Any]]:
    """Finalize results using only plain producer data. ``include_portfolio_records=False``: the caller returns a
    one-strategy book's own row alone, so the PORTFOLIO row holds no trades and no target payload."""
    _ = include_orders
    port_arr = np.asarray(inputs.equity_curves[:, 0], dtype=np.float64) if inputs.equity_curves is not None else None
    port_curve = _as_list_floats(port_arr) if port_arr is not None else []
    rt_shared = _realtest_shared_context(inputs)
    offsets = _account_offsets(inputs) if inputs.strategy_initial_capital is not None else None
    symbols = inputs.symbols
    selector_snapshots = inputs.selector_snapshots
    final_account_cash = inputs.final_account_cash
    account_rows = [i for i, strategy in enumerate(inputs.strategies) if not strategy["is_tracker"]] or list(range(len(inputs.strategies)))
    account_position_mark = inputs.account_position_mark
    roll_provenance = inputs.roll_provenance
    roll_cost_policy = inputs.roll_cost_policy
    roll_cost_source = inputs.roll_cost_source
    beta_payload = inputs.beta_payload
    entry_signal_matches = inputs.entry_signal_matches
    out: list[dict[str, Any]] = []
    for i, strat in enumerate(inputs.strategies):
        curve_arr = np.asarray(inputs.equity_curves[:, i + 1], dtype=np.float64) if inputs.equity_curves is not None else None
        curve = _as_list_floats(curve_arr) if curve_arr is not None else []
        net_arr = (
            np.asarray(inputs.strategy_net_equity_curves[:, i], dtype=np.float64)
            if inputs.strategy_net_equity_curves is not None
            else curve_arr
        )
        net_curve = (
            _as_list_floats(net_arr)
            if inputs.strategy_net_equity_curves is not None
            else list(curve)
        )
        strategy_name = strat["name"]
        trades = [
            _trade_to_v1(trade, symbols, annotations)
            for trade, annotations in zip(inputs.trades[i], inputs.trade_annotations[i])
        ]
        initial_capital = inputs.initial_capital
        n_strats = max(1, len(account_rows))
        # D.1: use allocation weight if set, otherwise equal split
        alloc_w = strat["allocation"]
        # Initial capital is independent of trading on the first bar. Keep the
        # declared allocation for the account-coverage check below.
        declared_init = (
            float(initial_capital * alloc_w)
            if alloc_w > 0.0
            else float(initial_capital / float(n_strats))
        )
        per_strat_init = declared_init
        if inputs.strategy_initial_capital is not None:
            per_strat_init = float(inputs.strategy_initial_capital[i])
        # Bug 29: strategy count alone is the wrong gate. The substitution below is only sound
        # when the single strategy actually *covers the account* -- with `allocation=0.5` the
        # attribution column starts at half the capital, so swapping in the full-account curve
        # would pair a 100,000 equity series with a 50,000 `initial_capital` and any consumer
        # computing return from those public fields would get roughly double the truth.
        # A tracker observes the book rather than holding it, so presenting its attribution
        # column as the account curve overstates what it represents -- the same error as the
        # half-allocated case, from the other direction. This guard was written earlier and
        # reverted because it never fired: `is_tracker` was not a constructor field, so it never
        # reached the compiled strategy. It does now.
        solo_covers_account = (
            n_strats == 1
            and not strat["is_tracker"]
            and abs(declared_init - float(initial_capital))
            <= 1e-9 * max(1.0, abs(float(initial_capital)))
        )
        curve_role = "account" if solo_covers_account else "strategy_attribution"
        # G-1: a solo run's headline curve must be the ACCOUNT curve, not the attribution one.
        #
        # `curve` is the per-strategy attribution column, which `driver.py` builds as
        # init + realized + unrealized where realized is GROSS — commissions are debited
        # straight from cash instead. Labelling that "account" for n_strats == 1 meant the
        # commonest research shape reported equity overstated by the entire commission bill:
        # measured at exactly +1,200.00 on a run that paid 1,200.00, with
        # `closure_residual` reporting -1,200.00 and nobody reading it.
        #
        # `port_curve` is the real account curve and is already computed right here, so this
        # selects the correct existing array rather than changing any economics. The gross
        # column stays available as `equity_curve_alloc`, which is what attribution consumers
        # actually want.
        # 8a: a strategy row's headline curve pays its own direct costs. In a shared account
        # the attribution column is gross (runtime StrategyEquity reads that basis), so the
        # row shows the net attribution curve; the rows then sum to the account curve (the
        # account-owned remainder, if any, is the UNALLOCATED_CASH row). Separate-cash and
        # tracker columns are already net, so this changes nothing there.
        account_curve = net_curve
        final_equity = float(net_curve[-1]) if net_curve else per_strat_init
        if solo_covers_account and port_curve:
            # `port_curve` as-is, NOT re-converted. Passing it through `_as_list_floats`
            # produced values differing in the last ulp from the same array stored under
            # `portfolio_equity_curve`, which broke 44 tests that compare the two for
            # equality. They are the same series and must be the same numbers.
            account_curve = port_curve
            final_equity = float(account_curve[-1])
        res: dict[str, Any] = {
            "result_schema_version": RESULT_SCHEMA_VERSION,
            "entry_signal_matches": entry_signal_matches[i],
            "trades": trades,
            "equity_curve": account_curve,
            # Real attribution keeps its existing basis; tracker analytics include costs.
            "equity_curve_alloc": curve,
            "equity_curve_alloc_net": net_curve,
            "equity_curve_role": curve_role,
            "order_history": [],
            "position_history": [],
            "gross_exposure_frac": [],
            "net_exposure_frac": [],
            "long_exposure_frac": [],
            "short_exposure_frac": [],
            "final_equity": float(final_equity),
            "initial_capital": float(per_strat_init),
            "strategy_name": strategy_name,
            "is_tracker": strat["is_tracker"],
            "equity_curve_alloc_basis": (
                "gross_before_direct_costs"
                if not inputs.has_strategy_cash and not strat["is_tracker"]
                else "net"
            ),
            # Position-owner carry belongs to net attribution; account-owned flows
            # remain in the account remainder. Trade PnL/direct costs are unchanged.
            "equity_curve_alloc_net_basis": SEED_ACCOUNTING_BASIS,
            **({"equity_curve_basis": "net"}
               if strat["is_tracker"] else {}),
            "engine": "photon",
            "symbols": list(symbols),
            "name": strategy_name,
            "portfolio_equity_curve": port_curve,
            "portfolio": {"equity_curve": port_curve, "engine": "photon"},
        }
        _realtest_metadata_from_inputs(inputs, res, [i], _shared=rt_shared)
        base = None
        if net_arr is not None and offsets is not None and not solo_covers_account:
            compounded = strat["realtest_compounded"]
            base = _sizing_money(inputs, i, net_arr, port_arr, offsets[i], compounded is None or bool(compounded))
            if base is None and len(net_arr) and np.min(net_arr) <= 0.0:
                base = net_arr  # its own capital ran out: the row says where its percentages stop
        if solo_covers_account:  # a script row's percentages use its Allocation, which may be a part of the account
            money = res.get("realtest_period_allocation") or [initial_capital]
            of_account = bool(np.isclose(money[0], initial_capital))
        else:
            of_account = base is not None and np.array_equal(base, port_arr)
        res["percent_base"] = "account" if of_account else "allocation"
        if base is not None or solo_covers_account and not of_account:
            res["percent_start"], grown = _percent_curve(inputs, i, res, net_arr, per_strat_init, offsets[i])
            res["equity_curve_percent"] = grown.tolist()
        if solo_covers_account and not of_account:
            base = _sizing_money(inputs, i, port_arr, port_arr, offsets[i], bool(strat["realtest_compounded"]))
        if inputs.exposure_notional is not None:
            res.update(_exposure_series(inputs.exposure_notional[i], base if base is not None
                                        else net_arr if net_arr is not None else net_curve))
        # Same gate as the curve substitution above. Gating this on strategy count alone paired
        # the account's initial equity with a strategy-attribution final equity whenever the solo
        # strategy did not actually cover the account.
        if solo_covers_account:
            res["account_summary"] = build_account_summary(
                initial_equity=initial_capital,
                final_equity=final_equity,
                free_cash=(
                    final_account_cash
                    if final_account_cash is not None
                    else final_equity
                ),
                position_mark_value=account_position_mark,
                curve_role="account",
                ledger_evidence_hash=inputs.account_ledger_evidence_hash,
            )
        if include_allocator_debug and inputs.allocator_trace:
            res["allocator_trace"] = [
                rec for rec in inputs.allocator_trace if str(rec.get("strategy")) == strategy_name
            ]
        if inputs.bar_dates is not None:
            res["bar_dates"] = list(inputs.bar_dates)  # type: ignore[arg-type]
        selector_scope_id = inputs.selector_scope_ids[i]
        if selector_scope_id is not None and selector_scope_id in selector_snapshots:
            res["selector_scope_id"] = selector_scope_id
            res["selector_snapshot"] = dict(selector_snapshots[selector_scope_id])
        if roll_provenance is not None:
            res["futures_roll_provenance"] = dict(roll_provenance)
        if roll_cost_policy is not None:
            res["roll_cost_policy"] = roll_cost_policy
            res["roll_cost_source"] = roll_cost_source
        take_target = not include_portfolio_records and len(inputs.strategies) == 1
        target_payload = _target_result_payload(inputs, {i}, take=take_target)
        if target_payload is not None:
            res["target"] = target_payload
        if beta_payload is not None:
            res.update(beta_payload)
        out.append(res)
    if len(account_rows) > 1 and port_curve and out:
        # The real strategy rows' curves summed per bar; with only trackers the whole account is the remainder.
        real_idx = [i for i, item in enumerate(out) if not item.get("is_tracker", False)]
        gross_mat = np.asarray(inputs.equity_curves[:, [i + 1 for i in real_idx]], dtype=np.float64).T
        net_mat = (np.asarray(inputs.strategy_net_equity_curves[:, real_idx], dtype=np.float64).T
                   if inputs.strategy_net_equity_curves is not None else gross_mat)
        residual_curve = port_arr - np.sum(gross_mat, axis=0)
        net_residual_curve = port_arr - np.sum(net_mat, axis=0)
        # Gross attribution omits direct costs; only the net remainder is cash.
        if _holds_unallocated_cash(net_residual_curve, port_arr):
            out.append({
                "result_schema_version": RESULT_SCHEMA_VERSION,
                "trades": [],
                "equity_curve": net_residual_curve.tolist(),
                "equity_curve_alloc": residual_curve.tolist(),
                "equity_curve_alloc_net": net_residual_curve.tolist(),
                "equity_curve_alloc_basis": "gross_before_direct_costs",
                "equity_curve_alloc_net_basis": "account_remainder_after_net_attribution",
                "equity_curve_role": "strategy_attribution",
                "order_history": [],
                "position_history": [],
                "final_equity": float(net_residual_curve[-1]),
                "initial_capital": float(net_residual_curve[0]),
                "strategy_name": "UNALLOCATED_CASH",
                "symbols": [],
                "name": "UNALLOCATED_CASH",
                "engine": "photon",
                "portfolio_equity_curve": port_curve,
                "portfolio": {"equity_curve": port_curve, "engine": "photon"},
            })
    # Add a combined portfolio result entry for compatibility with legacy tooling.
    initial_capital = inputs.initial_capital
    port_final = float(port_curve[-1]) if port_curve else initial_capital
    port_res: dict[str, Any] = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "entry_signal_matches": sum(
            entry_signal_matches[i]
            for i, strategy in enumerate(inputs.strategies)
            if not strategy["is_tracker"]
        ),
        "trades": [
            {**trade, "strategy": inputs.strategies[i]["trade_name"]}
            for i, strategy_trades in enumerate(out[:len(inputs.strategies)] if include_portfolio_records else ())
            if not inputs.strategies[i]["is_tracker"]
            for trade in strategy_trades.get("trades", [])
        ],
        "equity_curve": port_curve,
        "equity_curve_role": "account",
        "order_history": [],
        "position_history": [],
        "gross_exposure_frac": [],
        "net_exposure_frac": [],
        "long_exposure_frac": [],
        "short_exposure_frac": [],
        "final_equity": float(port_final),
        "initial_capital": float(initial_capital),
        "strategy_name": "PORTFOLIO",
        "engine": "photon",
        "symbols": list(symbols),
        "name": "PORTFOLIO",
        "portfolio": {"equity_curve": port_curve, "engine": "photon"},
    }
    _realtest_metadata_from_inputs(inputs, port_res, account_rows, combined=True, _shared=rt_shared)
    if inputs.exposure_notional is not None:
        # Preserve the former advanced-indexed layout and its summation order. The account holds the real
        # strategies only: a run of trackers alone has no account exposure.
        real_rows = [i for i, strategy in enumerate(inputs.strategies) if not strategy["is_tracker"]]
        account_notional = np.sum(
            np.stack([inputs.exposure_notional[i] for i in real_rows], axis=0)
            .transpose(1, 0, 2),
            axis=1,
        ) if real_rows else np.zeros_like(np.asarray(inputs.exposure_notional[0], dtype=np.float64))
        account_exposure = _exposure_series(account_notional, port_arr if port_arr is not None else port_curve)
        port_res.update(account_exposure)
        for result in out[:len(inputs.strategies)]:
            for key, values in account_exposure.items():
                result["portfolio_" + key] = values
    final_cash = (
        final_account_cash
        if final_account_cash is not None
        else float(port_final)
    )
    port_res["account_summary"] = build_account_summary(
        initial_equity=initial_capital,
        final_equity=port_final,
        free_cash=final_cash,
        position_mark_value=account_position_mark,
        curve_role="account",
        ledger_evidence_hash=inputs.account_ledger_evidence_hash,
    )
    if inputs.bar_dates is not None:
        port_res["bar_dates"] = list(inputs.bar_dates)  # type: ignore[arg-type]
    if include_allocator_debug and inputs.allocator_trace:
        port_res["allocator_trace"] = list(inputs.allocator_trace)
    if selector_snapshots:
        port_res["selector_snapshots"] = selector_snapshots
    if roll_provenance is not None:
        port_res["futures_roll_provenance"] = dict(roll_provenance)
    if roll_cost_policy is not None:
        port_res["roll_cost_policy"] = roll_cost_policy
        port_res["roll_cost_source"] = roll_cost_source
    if include_portfolio_records:
        target_payload = _target_result_payload(
            inputs,
            {
                i for i, strategy in enumerate(inputs.strategies)
                if not strategy["is_tracker"]
            },
            take=True,
        )
        if target_payload is not None:
            port_res["target"] = target_payload
    if beta_payload is not None:
        port_res.update(beta_payload)
    out.append(port_res)
    for result in out:
        result["symbol_data_endings"] = [dict(item) for item in (inputs.symbol_data_endings or ())]
    # Maintenance belongs to the account; expose the same decisions on every
    # result, including the single-strategy result returned by run_backtest.
    if inputs.maintenance_decisions is not None:
        decisions = [dict(decision) for decision in inputs.maintenance_decisions]
        for result in out:
            result["maintenance_decisions"] = decisions
            result["maintenance_terminal_status"] = inputs.maintenance_terminal_status
    return out


__all__ = ["ResultInputs", "result_inputs_from_engine", "build_results_from_inputs", "build_results"]


def _target_position_metrics(
    inputs: ResultInputs,
    target_state: dict[str, Any],
    strategy_indices: set[int] | frozenset[int],
    fills: list[dict[str, Any]],
) -> tuple[float, float, float, float, float, float]:
    """Terminal external/internal notional exposures and tracking error for ``strategy_indices``."""
    last_prices = target_state["last_prices"]
    quantities = target_state["quantities"]
    point_value = target_state["point_value"]
    if point_value is None:
        point_value = float(fills[-1].get("point_value", 1.0) if fills else 1.0)
    point_values = point_value
    account_rows = np.asarray([
        not strategy["is_tracker"]
        for strategy in inputs.strategies
    ])
    account_quantities = np.sum(quantities[account_rows], axis=0)
    account_notionals = account_quantities * last_prices * point_values
    external_long = float(np.nansum(np.maximum(account_notionals, 0.0)))
    external_short = float(np.nansum(np.maximum(-account_notionals, 0.0)))
    external_gross = external_long + external_short
    external_net = float(np.nansum(account_notionals))
    pv_is_arr = isinstance(point_values, np.ndarray)
    target_indices = [index for index in strategy_indices if target_state["strategy_mask"][index]]
    if target_indices:
        held = target_state["held_positions"][target_indices]
        if np.any(held):
            contrib = np.abs(quantities[target_indices]) * last_prices * point_values
            internal_gross = float(sum(contrib[held].tolist()))
        else:
            internal_gross = 0.0
    else:
        internal_gross = 0.0
    tracking_error_notional = 0.0
    prior_targets = target_state["prior_targets"]
    if prior_targets:
        target_set = set(target_indices)
        # Iterate in (index, symbol_index) order to match the dense loop's exact summation order.
        for (index, symbol_index), target in sorted(prior_targets.items()):
            if index not in target_set:
                continue
            actual = float(quantities[index, symbol_index])
            target_f = float(target)
            if target_f == actual:
                continue
            pv = float(point_values[symbol_index]) if pv_is_arr else float(point_values)
            tracking_error_notional += abs(target_f - actual) * float(last_prices[symbol_index]) * pv
    return external_long, external_short, external_gross, external_net, internal_gross, tracking_error_notional


def _copy_adjustment(item: dict[str, Any]) -> dict[str, Any]:
    copy = dict(item)
    policy = copy.get("policy")
    if isinstance(policy, dict):
        copy["policy"] = dict(policy) if policy else {}
    return copy


def _copy_order(order: dict[str, Any]) -> dict[str, Any]:
    copy = dict(order)
    metadata = copy.get("metadata")
    if isinstance(metadata, dict):
        copy["metadata"] = dict(metadata)
    return copy


def _copy_decision(decision: dict[str, Any]) -> dict[str, Any]:
    copy = dict(decision)
    names_list = copy.get("strategy_names")
    if isinstance(names_list, list):
        copy["strategy_names"] = list(names_list)
    diagnostics = copy.get("diagnostics")
    if isinstance(diagnostics, dict):  # its nested dicts and lists too (exposure and beta residuals)
        copy["diagnostics"] = {key: dict(value) if isinstance(value, dict) else list(value)
                               if isinstance(value, list) else value for key, value in diagnostics.items()}
    return copy


def _prebuilt_target_result_payload(
    inputs: ResultInputs,
    target_state: dict[str, Any],
    strategy_indices: set[int],
    *,
    take: bool = False,
) -> dict[str, Any] | None:
    """Fast path for prebuilt Rust target payloads with NumPy-computed metrics.

    Every result row owns its own lists, record dicts, nested mutable fields, and metrics dict; only the final
    consumer (``take=True``) takes ownership of the prebuilt dicts without copying.
    """
    mask = target_state["strategy_mask"]
    target_subset = frozenset(index for index in strategy_indices if mask[index])
    if not target_subset:
        return None
    names = {inputs.strategies[index]["name"] for index in target_subset}
    all_target_names = {
        inputs.strategies[index]["name"]
        for index in range(len(inputs.strategies))
        if mask[index] and not inputs.strategies[index]["is_tracker"]
    }
    all_targets = int(np.count_nonzero(mask)) == len(target_subset)
    all_real = names == all_target_names
    if take:
        if all_targets:
            adjustments = target_state["adjustments"]
            orders = target_state["orders"]
            fills = target_state["fills"]
            episodes = target_state["trade_episodes"]
        else:
            adjustments = [item for item in target_state["adjustments"] if item["strategy_name"] in names]
            orders = [order for order in target_state["orders"] if str(order.get("strategy_name")) in names]
            fills = [fill for fill in target_state["fills"] if fill["strategy_index"] in target_subset]
            episodes = [ep for ep in target_state["trade_episodes"] if ep["strategy_index"] in target_subset]
        external_fills = target_state["external_fills"] if all_real else []
        decisions = [
            decision for decision in target_state["decisions"]
            if names.intersection(str(name) for name in decision.get("strategy_names", ()))
        ]
    else:
        if all_targets:
            adjustments = [_copy_adjustment(item) for item in target_state["adjustments"]]
            orders = [_copy_order(order) for order in target_state["orders"]]
            fills = [dict(fill) for fill in target_state["fills"]]
            episodes = [dict(ep) for ep in target_state["trade_episodes"]]
        else:
            adjustments = [
                _copy_adjustment(item) for item in target_state["adjustments"]
                if item["strategy_name"] in names
            ]
            orders = [
                _copy_order(order) for order in target_state["orders"]
                if str(order.get("strategy_name")) in names
            ]
            fills = [dict(fill) for fill in target_state["fills"] if fill["strategy_index"] in target_subset]
            episodes = [dict(ep) for ep in target_state["trade_episodes"] if ep["strategy_index"] in target_subset]
        external_fills = [dict(fill) for fill in target_state["external_fills"]] if all_real else []
        decisions = [
            _copy_decision(decision) for decision in target_state["decisions"]
            if names.intersection(str(name) for name in decision.get("strategy_names", ()))
        ]
    counted = target_state["numpy_metrics"][target_subset]
    filled_notional = counted["filled_notional"]
    fill_count = len(external_fills) if all_real else len(fills)
    (
        external_long, external_short, external_gross, external_net,
        internal_gross, tracking_error_notional,
    ) = _target_position_metrics(inputs, target_state, target_subset, fills)
    capital = float(inputs.initial_capital)
    metrics = {
        "requested_notional": float(counted["requested_notional"]),
        "ordered_notional": float(counted["ordered_notional"]),
        "filled_notional": float(filled_notional),
        "turnover": float(filled_notional / capital) if capital > 0.0 else None,
        "tracking_error_notional": float(tracking_error_notional),
        "tracking_error_weight": (
            float(tracking_error_notional / capital) if capital > 0.0 else None
        ),
        "suppression_count": counted["suppression_count"],
        "decision_count": len(decisions),
        "adjustment_count": len(adjustments),
        "order_count": len(orders),
        "fill_count": fill_count,
        "attribution_fill_count": counted["attribution_fill_count"],
        "error_count": sum(1 for decision in decisions if decision.get("status") == "error"),
        "external_long_notional": external_long,
        "external_short_notional": external_short,
        "external_gross_notional": external_gross,
        "external_net_notional": external_net,
        "internal_contributed_gross_notional": internal_gross,
    }
    return {
        "schema_version": TARGET_RESULT_SCHEMA_VERSION,
        "decisions": decisions,
        "adjustments": adjustments,
        "orders": orders,
        "fills": fills,
        "external_fills": external_fills,
        "trade_episodes": episodes,
        "metrics": metrics,
    }


def _target_result_payload(
    inputs: ResultInputs,
    strategy_indices: set[int],
    *,
    take: bool = False,
) -> dict[str, Any] | None:
    """The ``target`` payload of the results of ``strategy_indices``. Each result gets its own copies of the
    records, except with ``take`` (the last read of ``inputs.target``): that payload keeps the records themselves."""
    target_state = inputs.target
    if target_state is None or not any(
        target_state["strategy_mask"][index] for index in strategy_indices
    ):
        return None
    if target_state.get("prebuilt"):
        return _prebuilt_target_result_payload(inputs, target_state, strategy_indices, take=take)
    own_adjustment = (lambda record: record) if take else _copy_adjustment
    own_order = (lambda record: record) if take else _copy_order
    own_fill = (lambda record: record) if take else dict
    own_decision = (lambda record: record) if take else _copy_decision
    names = {
        inputs.strategies[index]["name"] for index in strategy_indices
        if target_state["strategy_mask"][index]
    }
    symbols = inputs.symbols
    adjustments = [
        own_adjustment(adjustment) for name, adjustment in target_state["adjustments"]
        if name in names
    ]
    orders = [
        own_order(order) for order in target_state["orders"]
        if str(order.get("strategy_name")) in names
    ]
    fills = [
        own_fill(fill)
        for fill in target_state["fills"]
        if fill.get("strategy_index") is not None
        and int(fill["strategy_index"]) in strategy_indices
    ]
    all_target_names = {
        inputs.strategies[index]["name"]
        for index in range(len(inputs.strategies))
        if target_state["strategy_mask"][index]
        and not inputs.strategies[index]["is_tracker"]
    }
    external_fills = (
        [
            own_fill(fill)
            for fill in target_state["fills"]
            if fill.get("record_type") == "target_external_fill"
        ]
        if names == all_target_names
        else []
    )
    episodes = [
        {
            **episode,
            "strategy_name": str(
                inputs.strategies[int(episode["strategy_index"])]["name"]
            ),
            "symbol": symbols[int(episode["symbol_index"])],
            "net_pnl": float(
                episode["gross_pnl"] - episode["entry_commission"]
                - episode["exit_commission"] + episode["dividends"]
            ),
            "record_role": "secondary_target_trade_episode",
        }
        for episode in target_state["episodes"]
        if int(episode["strategy_index"]) in strategy_indices
    ]
    decisions = [
        own_decision(decision) for decision in target_state["decisions"]
        if names.intersection(str(name) for name in decision.get("strategy_names", ()))
    ]
    for decision in decisions:
        # The event the decision trades at, and the label of the bar whose data its formulas read (the open decides
        # on the previous bar, as NextClose does; ThisClose on its own bar). The bar's end follows the data's labels.
        boundary, bar = decision["execution_boundary"], int(decision["bar_index"])
        row = bar if boundary == "this_close" else bar - 1
        decision["event"] = "open" if boundary == "next_open" else "close"
        decision["decision_bar"] = (
            pd.Timestamp(inputs.bar_dates[row]).isoformat()
            if inputs.bar_dates is not None and 0 <= row < len(inputs.bar_dates) else None
        )

    requested_notional = sum(
        abs(float(item["requested_delta"]))
        * float(item.get("reference_price", item.get("price", 0.0)))
        * float(item.get("point_value", 1.0))
        for item in adjustments
    )
    ordered_notional = sum(
        abs(float(item["approved_delta"]))
        * float(item.get("reference_price", item.get("price", 0.0)))
        * float(item.get("point_value", 1.0))
        for item in adjustments
    )
    metric_fills = (
        external_fills
        if names == all_target_names
        else [
            fill for fill in fills
            if fill.get("record_type") != "target_external_fill"
        ]
    )
    filled_notional = sum(
        abs(float(fill["signed_quantity"]))
        * float(fill["execution_price"])
        * float(fill.get("point_value", 1.0))
        for fill in metric_fills
    )

    (
        external_long, external_short, external_gross, external_net,
        internal_gross, tracking_error_notional,
    ) = _target_position_metrics(inputs, target_state, strategy_indices, fills)
    capital = float(inputs.initial_capital)
    metrics = {
        "requested_notional": float(requested_notional),
        "ordered_notional": float(ordered_notional),
        "filled_notional": float(filled_notional),
        "turnover": float(filled_notional / capital) if capital > 0.0 else None,
        "tracking_error_notional": float(tracking_error_notional),
        "tracking_error_weight": (
            float(tracking_error_notional / capital) if capital > 0.0 else None
        ),
        "suppression_count": sum(
            1 for item in adjustments if item.get("reason") != "planned"
        ),
        "decision_count": len(decisions),
        "adjustment_count": len(adjustments),
        "order_count": len(orders),
        "fill_count": len(metric_fills),
        "attribution_fill_count": sum(
            1 for fill in fills
            if fill.get("record_type") == "target_attribution_fill"
        ),
        "error_count": sum(
            1 for decision in decisions if decision.get("status") == "error"
        ),
        "external_long_notional": external_long,
        "external_short_notional": external_short,
        "external_gross_notional": external_gross,
        "external_net_notional": external_net,
        "internal_contributed_gross_notional": internal_gross,
    }
    return {
        "schema_version": TARGET_RESULT_SCHEMA_VERSION,
        "decisions": decisions,
        "adjustments": adjustments,
        "orders": orders,
        "fills": fills,
        "external_fills": external_fills,
        "trade_episodes": episodes,
        "metrics": metrics,
    }
