"""Photon engine results builder (Task 10 bootstrap)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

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


def _trade_to_v1(
    t: dict[str, Any],
    symbols: list[str],
    annotations: dict[str, Any] | None = None,
) -> dict[str, Any]:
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
    symbol = symbols[sym_idx] if 0 <= sym_idx < len(symbols) else f"SYM{sym_idx if sym_idx >= 0 else 0}"
    side_i = int(t.get("side", 1) or 1)
    entry_px = float(t.get("entry_price", np.nan))
    exit_px = float(t.get("exit_price", np.nan))
    shares = float(t.get("shares", 0.0) or 0.0)
    # WS3.4.a: PnL is per-point * point_value (contract multiplier). Default 1.0 for equities/crypto
    # => byte-identical; the engine carries point_value on the trade record so this recompute matches
    # the in-engine equity (otherwise backtest and recon disagree on futures).
    point_value = float(t.get("point_value", 1.0) or 1.0)
    gross_pnl = (
        float((exit_px - entry_px) * shares * float(side_i) * point_value)
        if np.isfinite(entry_px) and np.isfinite(exit_px)
        else 0.0
    )
    entry_commission = float(t.get("entry_commission", 0.0) or 0.0)
    exit_commission = float(t.get("exit_commission", t.get("commission", 0.0)) or 0.0)
    direct_costs = entry_commission + exit_commission
    raw_net_pnl = t.get("pnl")
    try:
        net_pnl = float(raw_net_pnl)
    except (TypeError, ValueError):
        net_pnl = float("nan")
    if not np.isfinite(net_pnl):
        net_pnl = float(gross_pnl - direct_costs)
    # Driver `bars` is the fill-bar holding period (exit - entry); same-bar exits are 0.
    bars_held = int(t.get("bars")) if "bars" in t else exit_i - entry_i
    raw_entry_px = t.get("raw_entry_price", np.nan)
    raw_exit_px = t.get("raw_exit_price", np.nan)
    try:
        raw_entry_px_f = float(raw_entry_px)
    except Exception:
        raw_entry_px_f = np.nan
    try:
        raw_exit_px_f = float(raw_exit_px)
    except Exception:
        raw_exit_px_f = np.nan
    slippage = 0.0
    if np.isfinite(raw_entry_px_f) and np.isfinite(raw_exit_px_f) and np.isfinite(entry_px) and np.isfinite(exit_px):
        # WS3.4.a: slippage is a per-contract dollar cost — scale by point_value like pnl.
        slippage = float(((exit_px - raw_exit_px_f) - (entry_px - raw_entry_px_f)) * shares * float(side_i) * point_value)
    out = {
        "entry_date": entry_i,
        "exit_date": exit_i,
        "symbol": symbol,
        "side": SIDE_MAP.get(side_i, "long"),
        "entry_price": float(entry_px) if np.isfinite(entry_px) else 0.0,
        "exit_price": float(exit_px) if np.isfinite(exit_px) else 0.0,
        "shares": float(shares),
        "gross_pnl": float(gross_pnl),
        "direct_costs": float(direct_costs),
        "pnl": float(net_pnl),
        "bars_held": int(bars_held),
        "slippage": float(slippage),
    }
    if "entry_timestamp" in t:
        out["entry_timestamp"] = t["entry_timestamp"]
    if "exit_timestamp" in t:
        out["exit_timestamp"] = t["exit_timestamp"]
    for output_key, source_keys in (
        ("mae_pnl", ("mae_pnl", "mae")),
        ("mfe_pnl", ("mfe_pnl", "mfe")),
        ("r_multiple", ("r_multiple", "r", "R")),
    ):
        for source_key in source_keys:
            if source_key not in t:
                continue
            try:
                excursion = float(t[source_key])
            except (TypeError, ValueError):
                continue
            if np.isfinite(excursion):
                out[output_key] = excursion
                break
    for optional_float in ("allocation_basis", "fraction", "raw_entry_price", "raw_exit_price", "roll_costs"):
        if optional_float in t:
            try:
                out[optional_float] = float(t.get(optional_float, np.nan))
            except Exception:
                out[optional_float] = float("nan")
    for component in ("entry_commission", "exit_commission"):
        if component in t:
            try:
                out[component] = float(t.get(component, 0.0) or 0.0)
            except Exception:
                out[component] = float("nan")
    for component in ("entry_kind", "exit_kind"):
        if component in t:
            out[component] = str(t.get(component, "") or "")
    for component in ("entry_timing_basis", "exit_timing_basis"):
        if component in t:
            out[component] = str(t.get(component, "") or "")
    if "partial" in t:
        out["partial"] = bool(t.get("partial", False))
    if t.get("tracker", False):
        out["tracker"] = True
    # WS3.4.a: carry the contract multiplier + exited/entered quantities through so callers/tests can
    # read them (the v1 trade dict otherwise drops qty_in/qty_out). point_value defaults to 1.0.
    if "qty_out" in t:
        out["qty_out"] = float(t.get("qty_out", shares) or 0.0)
    if "qty_in" in t:
        out["qty_in"] = float(t.get("qty_in", shares) or 0.0)
    out["point_value"] = float(point_value)
    if "dividends" in t:
        out["dividends"] = float(t["dividends"])
    if "funding_accrual" in t:
        funding_accrual = float(t.get("funding_accrual", 0.0) or 0.0)
        out["funding_accrual"] = funding_accrual
        out["pnl_incl_funding"] = float(net_pnl + funding_accrual)
    out.update(annotations or {})
    for field_ in ("value_in", "value_out", "reason_code"):
        if field_ in t:
            out[field_] = t[field_]
    return out


def _holds_unallocated_cash(net_residual: np.ndarray, port_curve: list[float] | np.ndarray) -> bool:
    """Whether the account remainder is real cash, not float rounding of the attribution.

    The tolerance scales with the account: a 1e-8 remainder on a million-sized book
    is noise, and as its own curve it showed a -300% drawdown.
    """
    scale = max(1.0, float(np.max(np.abs(np.asarray(port_curve, dtype=float)))))
    return bool(np.any(np.abs(net_residual) > 1e-9 * scale))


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
    offset = capital - starts if all(not float(strategies[i]['allocation'] or 0.) for i in real) else np.zeros(len(starts))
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


def _realtest_metadata_from_inputs(inputs: ResultInputs, result, members, combined=False, _shared: dict[str, Any] | None = None):
    """Derive native reporting periods from completed net curves; sizing is untouched."""
    strategies = inputs.strategies
    ctx = _shared if _shared is not None else _realtest_shared_context(inputs)
    if ctx is None:
        return
    capital = ctx["capital"]
    starts = ctx["starts"]
    real = ctx["real"]
    offset = ctx["offset"]
    native_start = capital if combined else float(starts[members[0]] + offset[members[0]])
    flag = any(bool(strategies[i]['realtest_compounded']) for i in members)
    dd_flag = any(bool(strategies[i]['realtest_drawdown_compounded'] if strategies[i]['realtest_drawdown_compounded'] is not None else strategies[i]['realtest_compounded']) for i in members)
    account = ctx["account"]
    account_previous = ctx["account_previous"]
    flows = ctx["flows"]
    # CashList amounts are in their owner's curve and the account; no period profit (native wave_v/cashlist).
    owner_flows = ctx["owner_flows"]
    owner_total = ctx["owner_total"]
    if combined:
        profits = account - account_previous - flows - owner_total
        allocations = account_previous if flag else np.full(len(account), native_start)
    else:
        si = members[0]
        strategy = strategies[si]
        net = np.asarray(inputs.strategy_net_equity_curves[:, si], dtype=float)
        previous = np.r_[starts[si], net[:-1]]
        profits = net - previous - (0.0 if owner_flows is None else owner_flows[:, si])
        if real == [si] and abs(native_start - capital) <= 1e-9 * max(1.0, abs(capital)):
            # The sole real strategy owns the account: its row is the account, including
            # account-owned interest (native interest_margin, sole_stock_pct_comp).
            previous = account_previous
            profits = account - account_previous - flows - owner_total
        elif inputs.has_strategy_cash and si in real:
            # The driver assigns the rounding remainder to the final real sleeve.
            share = flows / len(real)
            if si == real[-1]:
                share = flows - share * (len(real) - 1)
            profits = profits - share
        basis = strategy['allocation_basis']
        use_combined = inputs.realtest_use_combined_equity
        if basis == 'combined' or basis is None and dd_flag and use_combined and not strategy['is_tracker']:
            allocations = account_previous.copy()
        elif basis == 'own' or basis is None and dd_flag:
            allocations = previous + offset[si]
        else:
            allocations = np.full(len(account), native_start)
        if basis is not None:
            allocations = allocations * float(strategy['allocation_scale'])
    entries = [int(trade['entry_date']) for trade in result.get('trades', [])]
    entries.extend(entry_row for si, symbol, entry_row in inputs.open_positions if si in members)
    # a target sleeve has no trades: its first fill opens its first position
    entries.extend(int(fill["bar_index"]) for fill in (inputs.target or {}).get("fills", ())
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
    result_recording: dict[str, Any] | None = None,
    point_value: float | np.ndarray | None = None,
) -> list[dict[str, Any]]:
    inputs = result_inputs_from_engine(state, portfolio, point_value=point_value)
    out = build_results_from_inputs(
        inputs,
        include_orders=include_orders,
        include_allocator_debug=include_allocator_debug,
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
) -> list[dict[str, Any]]:
    """Finalize results using only plain producer data."""
    _ = include_orders
    port_arr = np.asarray(inputs.equity_curves[:, 0], dtype=np.float64) if inputs.equity_curves is not None else None
    port_curve = _as_list_floats(port_arr) if port_arr is not None else []
    rt_shared = _realtest_shared_context(inputs)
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
        if inputs.exposure_notional is not None:
            res.update(_exposure_series(inputs.exposure_notional[i], net_arr if net_arr is not None else net_curve))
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
        target_payload = _target_result_payload(inputs, {i})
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
            for i, strategy_trades in enumerate(out[:len(inputs.strategies)])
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
    target_payload = _target_result_payload(
        inputs, {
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


def _target_result_payload(
    inputs: ResultInputs,
    strategy_indices: set[int],
    *,
    take: bool = False,
) -> dict[str, Any] | None:
    """The ``target`` payload of the results of ``strategy_indices``. Each result gets its own copies of the
    records, except with ``take`` (the last read of ``inputs.target``): that payload keeps the records themselves."""
    target_state = inputs.target
    own = (lambda record: record) if take else dict
    if target_state is None or not any(
        target_state["strategy_mask"][index] for index in strategy_indices
    ):
        return None
    names = {
        inputs.strategies[index]["name"] for index in strategy_indices
        if target_state["strategy_mask"][index]
    }
    symbols = inputs.symbols
    adjustments = [
        own(adjustment) for name, adjustment in target_state["adjustments"]
        if name in names
    ]
    orders = [
        own(order) for order in target_state["orders"]
        if str(order.get("strategy_name")) in names
    ]
    fills = [
        own(fill)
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
            own(fill)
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
        own(decision) for decision in target_state["decisions"]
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
    internal_gross = float(
        sum(
            abs(float(quantities[index, symbol_index]))
            * float(last_prices[symbol_index])
            * (float(point_values[symbol_index]) if isinstance(point_values, np.ndarray) else point_values)
            for index in strategy_indices
            if target_state["strategy_mask"][index]
            for symbol_index in range(len(symbols))
            if target_state["held_positions"][index, symbol_index]
        )
    )
    tracking_error_notional = 0.0
    for index in strategy_indices:
        if not target_state["strategy_mask"][index]:
            continue
        for symbol_index in range(len(symbols)):
            actual = float(quantities[index, symbol_index])
            target = float(target_state["prior_targets"].get((index, symbol_index), actual))
            if target == actual:
                continue
            tracking_error_notional += (
                abs(target - actual) * float(last_prices[symbol_index]) * (float(point_values[symbol_index]) if isinstance(point_values, np.ndarray) else point_values)
            )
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
