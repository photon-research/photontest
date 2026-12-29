"""Mark-to-market accounting math for the Photon engine driver (WS5.2 driver split).

`equity_at_px` is the canonical portfolio-equity identity lifted verbatim from
`driver.py`. Pure: reads only `state.shares` / `state.cash[0]` plus the price and
side arrays, so it co-locates the accounting identity with where the money-path
audit (`tests/test_accounting_identity.py`) references it. No logic change.
"""

from __future__ import annotations

from .target_execution import symbol_point_value, point_value_is_vector

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import re
from typing import Literal

from numba import njit
import numpy as np

from photontest.engine.allocator import cap_breached_above, cap_breached_below
from photontest.engine.types import SimulationState
from photontest.target_planning import compensated_sum


_ACCOUNT_COMPONENTS = frozenset(
    {
        "trade_principal", "realized_pnl", "fee", "dividend", "funding",
        "cash_interest_credit", "margin_interest_debit", "short_borrow_debit",
        "short_proceeds_interest_credit", "roll_cost", "external_flow",
        "external_fee", "mark", "maintenance_observation", "liquidation",
    }
)


@njit(cache=True)
def advance_realtest_statistics(out, profit, allocation, compounded, native_start=np.nan, drawdown_compounded=False):
    """Advance completed native statistics once, using net PnL and that period's allocation."""
    values = out
    pct = profit / allocation if allocation != 0.0 else 0.0
    values[1] = pct
    native = np.isfinite(native_start)
    values[0] = values[0] * (1.0 + pct) if compounded or not native else values[0] + profit
    values[2] += profit
    values[3] = max(values[3], values[2])
    values[4] = max(values[4], values[0])
    values[6] = values[3] - values[2]
    if native:
        values[5] = ((values[4] - values[0]) / values[4] if values[4] != 0.0 else 0.0) if drawdown_compounded else (values[6] / native_start if native_start != 0.0 else 0.0)
    else:
        values[5] = ((values[4] - values[0]) / values[4] if values[4] != 0.0 else 0.0) if compounded else (values[6] / allocation if allocation != 0.0 else 0.0)
    values[7] = values[7] + 1.0 if values[6] > 0.0 else 0.0
    values[8] = max(values[8], values[5])
    values[9] = max(values[9], values[6])
    values[10] = max(values[10], values[7])


@njit(cache=True)
def flow_free_profit(profit, current, previous):
    """A statistic period's profit once a cash flow (owner CashList, account CashInOut) came out of it. The flow sits
    inside the curve's own sums, so taking it back out can leave a rounding residual of a few ulps of the curve (1000.01
    deposited on 100000: -5.2e-12) that S.DDBars would count as a drawdown bar. That residual is no profit: zero.
    Rust stats.rs flow_free_profit is the same."""
    scale = max(abs(current), abs(previous))
    return 0.0 if abs(profit) <= 8.0 * 2.220446049250313e-16 * scale else profit


def trade_principal_cash_delta(
    signed_quantity: float,
    execution_price: float,
    point_value: float = 1.0,
) -> float:
    """Cash movement for a signed fill; buys are negative and sells positive."""
    return float(-float(signed_quantity) * float(execution_price) * float(point_value))


def realized_position_pnl(
    *,
    side: int,
    quantity: float,
    entry_execution_price: float,
    exit_execution_price: float,
    point_value: float = 1.0,
) -> float:
    """Gross realized PnL shared by ordinary closes and target reductions."""
    return float(
        int(side)
        * float(quantity)
        * (float(exit_execution_price) - float(entry_execution_price))
        * float(point_value)
    )


@dataclass(frozen=True)
class AccountPolicy:
    """Versioned policy identity for pure account projections."""

    account_type: Literal["cash", "margin"] = "cash"
    cash_sharing: Literal["shared", "non_shared"] = "shared"
    financing_convention: Literal["explicit_only"] = "explicit_only"
    maintenance_policy: Literal[
        "warn_only", "propose_conservative", "schedule_conservative"
    ] = "warn_only"
    period_convention: Literal["per_processed_bar"] = "per_processed_bar"
    non_trading_gap_policy: Literal["no_extra_accrual"] = "no_extra_accrual"
    event_timing: Literal["after_fills_and_marks"] = "after_fills_and_marks"
    model_version: Literal["account_ledger_v1"] = "account_ledger_v1"


@dataclass(frozen=True)
class AccountSnapshot:
    """Read-only projection of authoritative simulation or broker state."""

    observed_at: datetime
    free_cash: float = 0.0
    borrowed_cash: float = 0.0
    segregated_short_proceeds: float = 0.0
    position_mark_value: float = 0.0
    position_marks: tuple[tuple[str, float, float], ...] = ()
    accrued_pnl: float = 0.0
    accrued_financing: float = 0.0
    reserved_buying_power: float = 0.0
    equity: float = 0.0
    provenance: str = "simulation_state"


@dataclass(frozen=True)
class AccountInterestPolicy:
    periods_per_year: float = 252.0
    margin_debit_basis: Literal["borrowed_cash", "long_notional"] = "borrowed_cash"
    cash_credit_rate_annual: float = 0.0
    margin_debit_rate_annual: float = 0.0
    short_borrow_debit_rate_annual: float = 0.0
    short_proceeds_credit_rate_annual: float = 0.0


@dataclass(frozen=True)
class AccountInterestSnapshot:
    free_cash: float = 0.0
    borrowed_cash: float = 0.0
    long_notional: float = 0.0
    short_notional: float = 0.0
    short_proceeds: float = 0.0


@dataclass(frozen=True)
class LedgerEntry:
    component: str
    cash_delta: float


@dataclass(frozen=True)
class LedgerTransition:
    entries: tuple[LedgerEntry, ...] = ()
    next_snapshot: AccountSnapshot | None = None
    reconciliation: AccountLedgerReconciliation | None = None
    warnings: tuple[str, ...] = ()
    violations: tuple[str, ...] = ()
    proposed_actions: tuple[MaintenanceReductionAction, ...] = ()

    @property
    def cash_delta(self) -> float:
        return compensated_sum(float(entry.cash_delta) for entry in self.entries)

    @property
    def component_totals(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for entry in self.entries:
            totals[entry.component] = totals.get(entry.component, 0.0) + float(
                entry.cash_delta
            )
        return totals


@dataclass(frozen=True)
class AccountLedgerEvent:
    transition_id: str
    observed_at: datetime
    component: str
    cash_delta: float = 0.0
    pnl_delta: float = 0.0
    position_mark_delta: float = 0.0
    cash_bucket: Literal["free_cash", "segregated_short_proceeds"] = "free_cash"


AccountEvent = AccountLedgerEvent


@dataclass(frozen=True)
class AccountLedgerReconciliation:
    events: tuple[AccountLedgerEvent, ...]
    cash_delta: float
    pnl_delta: float
    position_mark_delta: float
    cash_component_totals: dict[str, float]
    pnl_component_totals: dict[str, float]
    position_mark_component_totals: dict[str, float]
    evidence_hash: str
    cash_identity_residual: float | None = None
    pnl_identity_residual: float | None = None
    equity_identity_residual: float | None = None


def ledger_source_text(value: object) -> str:
    """An event's source id as text: None and NaN are no source (ROLL-5), not "None"/"nan"."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def reconcile_account_events(
    events: tuple[AccountLedgerEvent, ...],
) -> AccountLedgerReconciliation:
    """Validate and reconcile ordered balance/attribution events."""
    seen_ids: set[str] = set()
    previous_at: datetime | None = None
    cash_totals: dict[str, float] = {}
    pnl_totals: dict[str, float] = {}
    mark_totals: dict[str, float] = {}
    canonical: list[dict[str, object]] = []
    for event in events:
        transition_id = str(event.transition_id).strip()
        component = str(event.component).strip()
        observed_at = event.observed_at
        cash_delta = float(event.cash_delta)
        pnl_delta = float(event.pnl_delta)
        position_mark_delta = float(event.position_mark_delta)
        cash_bucket = str(event.cash_bucket)
        if (
            not transition_id
            or component not in _ACCOUNT_COMPONENTS
            or observed_at.tzinfo is None
            or observed_at.utcoffset() is None
            or not math.isfinite(cash_delta)
            or not math.isfinite(pnl_delta)
            or not math.isfinite(position_mark_delta)
            or cash_bucket not in {"free_cash", "segregated_short_proceeds"}
        ):
            raise ValueError(
                "account ledger event requires non-empty identity/component, "
                "timezone-aware timestamp, and finite deltas"
            )
        at_utc = observed_at.astimezone(timezone.utc)
        if transition_id in seen_ids:
            raise ValueError("account ledger events require unique transition_id")
        if previous_at is not None and at_utc < previous_at:
            raise ValueError("account ledger events must preserve timestamp order")
        seen_ids.add(transition_id)
        previous_at = at_utc
        if cash_delta != 0.0:
            cash_totals[component] = cash_totals.get(component, 0.0) + cash_delta
        if pnl_delta != 0.0:
            pnl_totals[component] = pnl_totals.get(component, 0.0) + pnl_delta
        if position_mark_delta != 0.0:
            mark_totals[component] = (
                mark_totals.get(component, 0.0) + position_mark_delta
            )
        canonical.append(
            {
                "cash_delta": cash_delta,
                "component": component,
                "observed_at": at_utc.isoformat(),
                "pnl_delta": pnl_delta,
                "transition_id": transition_id,
                **(
                    {"cash_bucket": cash_bucket}
                    if cash_bucket != "free_cash"
                    else {}
                ),
                **(
                    {"position_mark_delta": position_mark_delta}
                    if position_mark_delta != 0.0
                    else {}
                ),
            }
        )
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return AccountLedgerReconciliation(
        events=events,
        cash_delta=float(sum(cash_totals.values())),
        pnl_delta=float(sum(pnl_totals.values())),
        position_mark_delta=float(sum(mark_totals.values())),
        cash_component_totals=cash_totals,
        pnl_component_totals=pnl_totals,
        position_mark_component_totals=mark_totals,
        evidence_hash=hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    )


def project_account_transition(
    snapshot: AccountSnapshot,
    events: tuple[AccountLedgerEvent, ...],
    policy: AccountPolicy,
) -> LedgerTransition:
    """Project ordered events without creating a second mutable account store."""
    if snapshot.observed_at.tzinfo is None or snapshot.observed_at.utcoffset() is None:
        raise ValueError("account snapshot observed_at must be timezone-aware")
    if not str(snapshot.provenance).strip():
        raise ValueError("account snapshot requires provenance")
    if (
        policy.account_type not in {"cash", "margin"}
        or policy.cash_sharing not in {"shared", "non_shared"}
        or policy.financing_convention != "explicit_only"
        or policy.maintenance_policy
        not in {"warn_only", "propose_conservative", "schedule_conservative"}
        or policy.period_convention != "per_processed_bar"
        or policy.non_trading_gap_policy != "no_extra_accrual"
        or policy.event_timing != "after_fills_and_marks"
        or policy.model_version != "account_ledger_v1"
    ):
        raise ValueError("unsupported account policy")
    numeric = (
        snapshot.free_cash,
        snapshot.borrowed_cash,
        snapshot.segregated_short_proceeds,
        snapshot.position_mark_value,
        snapshot.accrued_pnl,
        snapshot.accrued_financing,
        snapshot.reserved_buying_power,
        snapshot.equity,
    )
    if any(not math.isfinite(float(value)) for value in numeric):
        raise ValueError("account snapshot requires finite balances and identities")
    if snapshot.borrowed_cash < 0.0 or snapshot.reserved_buying_power < 0.0:
        raise ValueError("borrowed cash and reserved buying power must be non-negative")

    reconciliation = reconcile_account_events(events)
    snapshot_at = snapshot.observed_at.astimezone(timezone.utc)
    if events and events[0].observed_at.astimezone(timezone.utc) < snapshot_at:
        raise ValueError("account events cannot predate the authoritative snapshot")
    free_delta = sum(
        float(event.cash_delta)
        for event in events
        if event.cash_bucket == "free_cash"
    )
    segregated_delta = sum(
        float(event.cash_delta)
        for event in events
        if event.cash_bucket == "segregated_short_proceeds"
    )
    next_available_cash = float(
        snapshot.free_cash - snapshot.borrowed_cash + free_delta
    )
    next_snapshot = AccountSnapshot(
        observed_at=(
            events[-1].observed_at.astimezone(timezone.utc)
            if events
            else snapshot.observed_at.astimezone(timezone.utc)
        ),
        free_cash=max(0.0, next_available_cash),
        borrowed_cash=max(0.0, -next_available_cash),
        segregated_short_proceeds=float(
            snapshot.segregated_short_proceeds + segregated_delta
        ),
        position_mark_value=float(
            snapshot.position_mark_value + reconciliation.position_mark_delta
        ),
        position_marks=snapshot.position_marks,
        accrued_pnl=float(snapshot.accrued_pnl + reconciliation.pnl_delta),
        accrued_financing=float(snapshot.accrued_financing),
        reserved_buying_power=float(snapshot.reserved_buying_power),
        equity=float(
            max(0.0, next_available_cash)
            + snapshot.segregated_short_proceeds
            + segregated_delta
            - max(0.0, -next_available_cash)
            + snapshot.position_mark_value
            + reconciliation.position_mark_delta
        ),
        provenance=snapshot.provenance,
    )
    cash_residual = (
        next_snapshot.free_cash
        + next_snapshot.segregated_short_proceeds
        - next_snapshot.borrowed_cash
        - snapshot.free_cash
        - snapshot.segregated_short_proceeds
        + snapshot.borrowed_cash
        - reconciliation.cash_delta
    )
    pnl_residual = (
        next_snapshot.accrued_pnl - snapshot.accrued_pnl - reconciliation.pnl_delta
    )
    equity_residual = next_snapshot.equity - (
        next_snapshot.free_cash
        + next_snapshot.segregated_short_proceeds
        - next_snapshot.borrowed_cash
        + next_snapshot.position_mark_value
    )
    projected_reconciliation = AccountLedgerReconciliation(
        events=reconciliation.events,
        cash_delta=reconciliation.cash_delta,
        pnl_delta=reconciliation.pnl_delta,
        position_mark_delta=reconciliation.position_mark_delta,
        cash_component_totals=reconciliation.cash_component_totals,
        pnl_component_totals=reconciliation.pnl_component_totals,
        position_mark_component_totals=(
            reconciliation.position_mark_component_totals
        ),
        evidence_hash=reconciliation.evidence_hash,
        cash_identity_residual=float(cash_residual),
        pnl_identity_residual=float(pnl_residual),
        equity_identity_residual=float(equity_residual),
    )
    violations = (
        ("equity_identity_residual",) if equity_residual != 0.0 else ()
    )
    return LedgerTransition(
        entries=tuple(
            LedgerEntry(component=component, cash_delta=amount)
            for component, amount in reconciliation.cash_component_totals.items()
        ),
        next_snapshot=next_snapshot,
        reconciliation=projected_reconciliation,
        violations=violations,
    )


@dataclass(frozen=True)
class MaintenancePolicy:
    mode: Literal["warn_only", "propose_conservative"] = "warn_only"
    ordering_policy: Literal["none", "relief_per_cost_desc"] = "none"


@dataclass(frozen=True)
class MaintenanceCandidate:
    strategy_index: int
    symbol_index: int
    available_quantity: float
    maintenance_relief: float
    estimated_liquidation_cost: float


@dataclass(frozen=True)
class MaintenanceReductionAction:
    strategy_index: int
    symbol_index: int
    quantity: float
    maintenance_relief: float
    estimated_liquidation_cost: float
    reduction_only: bool = True


@dataclass(frozen=True)
class MaintenanceSnapshot:
    observed_at: int
    equity: float
    requirement: float
    candidates: tuple[MaintenanceCandidate, ...] = ()
    terminal_reason: Literal[
        "market_unavailable", "unpriceable_position", "insolvent"
    ] | None = None


@dataclass(frozen=True)
class MaintenanceDecision:
    status: Literal[
        "satisfied", "breach_warn_only", "actions_proposed", "unrestorable"
    ]
    observed_at: int
    equity: float
    requirement: float
    deficit: float
    ordering_policy: str
    proposed_actions: tuple[MaintenanceReductionAction, ...] = ()
    reason_codes: tuple[str, ...] = ()


def evaluate_maintenance(
    snapshot: MaintenanceSnapshot,
    policy: MaintenancePolicy,
) -> MaintenanceDecision:
    """Classify maintenance facts without scheduling or mutating positions."""
    valid_policy = (
        (policy.mode == "warn_only" and policy.ordering_policy == "none")
        or (
            policy.mode == "propose_conservative"
            and policy.ordering_policy == "relief_per_cost_desc"
        )
    )
    if not valid_policy:
        raise ValueError("unsupported maintenance policy")
    equity = float(snapshot.equity)
    requirement = float(snapshot.requirement)
    if (
        not math.isfinite(equity)
        or not math.isfinite(requirement)
        or requirement < 0.0
    ):
        raise ValueError(
            "maintenance facts require finite equity and finite requirement >= 0"
        )

    deficit = max(0.0, requirement - equity)
    reasons: list[str] = []
    if equity < 0.0:
        reasons.append("negative_equity")
    if deficit > 0.0:
        reasons.append("maintenance_deficit")
    proposed: list[MaintenanceReductionAction] = []
    if snapshot.terminal_reason is not None:
        if snapshot.terminal_reason not in {
            "market_unavailable", "unpriceable_position", "insolvent"
        }:
            raise ValueError("unsupported maintenance terminal_reason")
        reasons.append(snapshot.terminal_reason)
        reasons.append("no_restoring_action")
    elif deficit > 0.0 and policy.mode == "propose_conservative":
        ranked: list[MaintenanceCandidate] = []
        for candidate in snapshot.candidates:
            values = (
                float(candidate.available_quantity),
                float(candidate.maintenance_relief),
                float(candidate.estimated_liquidation_cost),
            )
            if (
                any(not math.isfinite(value) for value in values)
                or values[0] <= 0.0
                or values[1] <= 0.0
                or values[2] < 0.0
            ):
                raise ValueError("maintenance candidates require finite positive quantity/relief and non-negative cost")
            ranked.append(candidate)
        # Relief per cost, highest first; zero-cost candidates (the engine estimates no
        # liquidation cost) come first by relief, largest first (MM-6), then (strategy, symbol).
        ranked.sort(
            key=lambda item: (
                -(
                    math.inf
                    if float(item.estimated_liquidation_cost) == 0.0
                    else float(item.maintenance_relief)
                    / float(item.estimated_liquidation_cost)
                ),
                -float(item.maintenance_relief),
                int(item.strategy_index),
                int(item.symbol_index),
            )
        )
        accumulated_relief = 0.0
        # MM-14: the requirement and the reliefs are sums in different orders, so a full
        # relief can fall short of the deficit by rounding alone; a relative tolerance absorbs it
        shortfall_tol = 1e-12 * requirement
        for candidate in ranked:
            proposed.append(
                MaintenanceReductionAction(
                    strategy_index=int(candidate.strategy_index),
                    symbol_index=int(candidate.symbol_index),
                    quantity=float(candidate.available_quantity),
                    maintenance_relief=float(candidate.maintenance_relief),
                    estimated_liquidation_cost=float(candidate.estimated_liquidation_cost),
                )
            )
            accumulated_relief += float(candidate.maintenance_relief)
            if accumulated_relief >= deficit - shortfall_tol:
                break
        if accumulated_relief < deficit - shortfall_tol:
            proposed.clear()
            reasons.append("no_restoring_action")

    status: Literal[
        "satisfied", "breach_warn_only", "actions_proposed", "unrestorable"
    ]
    if deficit <= 0.0:
        status = "satisfied"
    elif snapshot.terminal_reason is not None:
        status = "unrestorable"
    elif policy.mode == "warn_only":
        status = "breach_warn_only"
    elif proposed:
        status = "actions_proposed"
    else:
        status = "unrestorable"
    return MaintenanceDecision(
        status=status,
        observed_at=int(snapshot.observed_at),
        equity=equity,
        requirement=requirement,
        deficit=deficit,
        ordering_policy=policy.ordering_policy,
        proposed_actions=tuple(proposed),
        reason_codes=tuple(reasons),
    )






def normalize_risk_free_rate_series(values, *, timezone=None):
    """Dated annual percent closes, shared by direct Python and imported RTS runs."""
    import pandas as pd
    from collections.abc import Mapping

    if not isinstance(values, (pd.Series, Mapping)) or len(values) == 0:
        raise ValueError("risk_free_rate_series requires a nonempty dated Series or mapping")
    try:
        series = pd.Series(values, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("risk_free_rate_series requires numeric percent rates") from exc
    if not isinstance(series.index, pd.DatetimeIndex) and any(
        not isinstance(key, (str, datetime, np.datetime64, pd.Timestamp)) for key in series.index
    ):
        raise ValueError("risk_free_rate_series requires date keys")
    try:
        index = pd.DatetimeIndex(pd.to_datetime(series.index, format="mixed"))
        if index.tz is None:
            index = index.tz_localize(timezone or "UTC", ambiguous="raise", nonexistent="raise")
        series.index = index.tz_convert("UTC")
    except (ValueError, TypeError) as exc:
        raise ValueError("risk_free_rate_series requires valid date keys") from exc
    if series.index.hasnans or series.index.has_duplicates or not np.isfinite(series.to_numpy()).all():
        raise ValueError("risk_free_rate_series requires unique finite dates and finite percent rates")
    return series.sort_index()


def bind_risk_free_rate_symbol(frame, symbol, *, options=None):
    """Extract a data-only rate symbol before analysis slicing removes its history."""
    import pandas as pd

    saved = frame.attrs.get("risk_free_rate_source")
    if saved is not None and saved["symbol"] == symbol:
        return frame, saved["rates"]
    if not isinstance(frame.index, pd.MultiIndex) or "symbol" not in frame.index.names:
        raise ValueError(f"RiskFreeRateSym {symbol!r} requires imported symbol data")
    mask = frame.index.get_level_values("symbol").astype(str) == symbol
    if not mask.any():
        raise ValueError(f"RiskFreeRateSym {symbol!r} is not present in imported data")
    rates = frame.loc[mask, "C"].droplevel("symbol").dropna()
    context = {**dict(options or {}), **frame.attrs}
    rates = normalize_risk_free_rate_series(rates, timezone=context.get("timezone"))
    traded = frame.loc[~mask].copy()
    traded.attrs["risk_free_rate_source"] = {"symbol": symbol, "rates": rates.to_dict()}
    return traded, rates


def prior_close_balance_rates(bar_dates, account_rows, options, rows):
    """Freeze the latest prior-calendar-date close on the posting calendar.

    Account dates are the bar dates' own wall-clock dates, exactly as
    balance_accrual_years posts them; rate observations are converted to that
    calendar (the bars' timezone when they carry one, else the run timezone).
    Each date's last rate observation is its close. Both engines consume these
    same arrays. Carry missing dates; never backfill. Native evidence pending.
    """
    import pandas as pd

    balance_accrual_years(bar_dates, rows, account_rows)  # existing dated-grid checks
    dates = pd.DatetimeIndex(bar_dates)
    timezone = dates.tz or options.get("timezone") or "UTC"
    series = normalize_risk_free_rate_series(options["risk_free_rate_series"], timezone=options.get("timezone"))
    series.index = series.index.tz_convert(timezone).tz_localize(None).normalize()
    series = series.groupby(level=0).last()
    dates = dates.tz_localize(None).normalize()
    account = np.flatnonzero(account_rows)
    first = account[~dates[account].duplicated()]
    queries = dates[first]
    indices = series.index.searchsorted(queries, side="left") - 1
    reference = np.full(rows, np.nan)
    for k, row in enumerate(first):
        end = first[k + 1] if k + 1 < len(first) else rows
        if indices[k] >= 0:
            reference[row:end] = series.iloc[indices[k]] / 100.0
    known = np.isfinite(reference)
    cash_spread = float(options.get("cash_interest_rate_annual", 0.0) or 0.0)
    margin_spread = float(options.get("margin_interest_rate_annual", 0.0) or 0.0)
    cash = np.where(known & (cash_spread != 0.0), np.maximum(0.0, reference + cash_spread), 0.0)
    margin = np.where(known, reference + margin_spread, 0.0) if options.get("account_type") == "margin" else np.zeros(rows)
    if np.any(margin < 0.0):
        raise ValueError("risk_free_rate_series produces a negative effective margin rate; balances_v1 requires non-negative debits")
    return cash, margin


def idle_cash_terms(value, currency: str | None = None) -> tuple[bool, float]:
    """``IdleCash`` as (follows the Treasury bill, percent a year): ``TBill``, ``TBill - 0.5`` or a number such as ``4``.
    ``currency``: the money the account counts in, when a script names it."""
    found = re.fullmatch(r"\s*(?:(tbill)\s*(?:([+-])\s*(\d+\.?\d*|\.\d+))?|(\d+\.?\d*|\.\d+))\s*%?\s*", str(value), re.I)
    if found is None:
        raise ValueError(f"IdleCash takes TBill, TBill - 0.5 or a percent a year such as 4, not {value!r}")
    bill, sign, spread, fixed = found.groups()
    if bill and str(currency or "USD").strip().upper() != "USD":
        raise ValueError(f"IdleCash: TBill is the rate of US dollars and the account counts in {str(currency).strip().upper()}: "
                         "write a percent a year instead, such as IdleCash: 2")
    return bool(bill), float(fixed or (sign or "") + (spread or "0"))


@lru_cache(maxsize=1)
def _treasury_bill_yield(_day: str):
    """The 13-week US Treasury bill rate by date, percent a year, from Yahoo's saved prices; read once a day."""
    from photontest.data import load_saved_yahoo

    try:
        quoted = load_saved_yahoo(["^IRX"])["C"].droplevel("symbol").dropna()
    except (ValueError, ImportError, OSError) as exc:
        raise ValueError("IdleCash: TBill needs the Treasury bill rate (^IRX) from Yahoo Finance, and it could not be loaded. "
                         f"Try again later, or write a fixed percent such as IdleCash: 4. ({exc})") from exc
    # Quoted as a discount on 91 days of a 360-day year: 5.00 is a yield of 5.13 a year.
    return 365.0 * quoted / (360.0 - 0.91 * quoted)


def idle_cash_rates(bar_dates, value, rows: int) -> np.ndarray:
    """``IdleCash`` as the annual rate of each row: the bill's last close dated before the row's own date, never below 0."""
    import pandas as pd

    bill, percent = idle_cash_terms(value)
    if not bill:
        return np.full(rows, percent / 100.0)
    rates = _treasury_bill_yield(datetime.now().date().isoformat())
    known = rates.index.searchsorted(pd.DatetimeIndex(bar_dates).tz_localize(None).normalize(), side="left") - 1
    return np.where(known >= 0, np.maximum(0.0, rates.to_numpy()[known] + percent), 0.0) / 100.0


def balance_accrual_years(bar_dates, rows: int, account_rows=None) -> np.ndarray:
    """Causal calendar gap at a date's first account row; no accrual on the first date.

    ``account_rows`` (bool, per row; default all) are the rows the account executes on:
    an event row only a tracker needs never posts interest.
    """
    import pandas as pd

    if bar_dates is None or len(bar_dates) != rows or np.asarray(bar_dates).dtype.kind in "iu":
        raise ValueError("balances_v1 requires portfolio.bar_dates aligned to the bar grid")
    dates = pd.DatetimeIndex(bar_dates).tz_localize(None).normalize().as_unit("ns")
    if dates.hasnans:
        raise ValueError("balances_v1 requires finite bar dates")
    gaps = np.diff(dates.asi8) / (24 * 60 * 60 * 1_000_000_000)
    if np.any(gaps < 0):
        raise ValueError("balances_v1 requires chronological bar dates")
    years = np.zeros(rows, dtype=np.float64)
    posting = (
        np.arange(rows)
        if account_rows is None
        else np.flatnonzero(np.asarray(account_rows, dtype=np.bool_))
    )
    years[posting[1:]] = np.diff(dates.asi8[posting]) / (24 * 60 * 60 * 1_000_000_000) / 365.25
    return years


def calculate_interest_transition(
    snapshot: AccountInterestSnapshot,
    policy: AccountInterestPolicy,
    *,
    elapsed_years: float | None = None,
) -> LedgerTransition:
    """Return classified interest cash deltas without mutating account state."""
    if policy.margin_debit_basis not in {"borrowed_cash", "long_notional"}:
        raise ValueError(
            "margin_debit_basis must be 'borrowed_cash' or 'long_notional'"
        )
    periods = float(policy.periods_per_year)
    rates = (
        float(policy.cash_credit_rate_annual),
        float(policy.margin_debit_rate_annual),
        float(policy.short_borrow_debit_rate_annual),
        float(policy.short_proceeds_credit_rate_annual),
    )
    balances = (
        float(snapshot.free_cash),
        float(snapshot.borrowed_cash),
        float(snapshot.long_notional),
        float(snapshot.short_notional),
        float(snapshot.short_proceeds),
    )
    if (
        not math.isfinite(periods)
        or periods <= 0.0
        or any(not math.isfinite(rate) or rate < 0.0 for rate in rates)
        or any(not math.isfinite(balance) or balance < 0.0 for balance in balances)
    ):
        raise ValueError(
            "interest policy requires finite non-negative annual rates and "
            "finite periods_per_year > 0 and finite non-negative balances"
        )

    if elapsed_years is not None and (not math.isfinite(elapsed_years) or elapsed_years < 0.0):
        raise ValueError("elapsed_years must be finite and non-negative")
    entries: list[LedgerEntry] = []

    def append_interest(
        component: str,
        *,
        balance: float,
        annual_rate: float,
        direction: float,
    ) -> None:
        amount = float(balance)
        rate = float(annual_rate)
        if amount > 0.0 and rate > 0.0:
            entries.append(
                LedgerEntry(
                    component=component,
                    cash_delta=direction * amount * (rate / periods if elapsed_years is None else rate * elapsed_years),
                )
            )

    append_interest(
        "cash_interest_credit",
        balance=snapshot.free_cash,
        annual_rate=policy.cash_credit_rate_annual,
        direction=1.0,
    )
    append_interest(
        "margin_interest_debit",
        balance=(
            snapshot.long_notional
            if policy.margin_debit_basis == "long_notional"
            else snapshot.borrowed_cash
        ),
        annual_rate=policy.margin_debit_rate_annual,
        direction=-1.0,
    )
    append_interest(
        "short_borrow_debit",
        balance=snapshot.short_notional,
        annual_rate=policy.short_borrow_debit_rate_annual,
        direction=-1.0,
    )
    append_interest(
        "short_proceeds_interest_credit",
        balance=snapshot.short_proceeds,
        annual_rate=policy.short_proceeds_credit_rate_annual,
        direction=1.0,
    )
    return LedgerTransition(tuple(entries))


def project_interest_account_transition(
    *,
    account_snapshot: AccountSnapshot,
    interest_snapshot: AccountInterestSnapshot,
    interest_policy: AccountInterestPolicy,
    account_policy: AccountPolicy,
    elapsed_years: float | None = None,
) -> LedgerTransition:
    """Route explicit interest through the canonical account projection seam."""
    interest = calculate_interest_transition(interest_snapshot, interest_policy, elapsed_years=elapsed_years)
    occurrences: dict[str, int] = {}
    events: list[AccountLedgerEvent] = []
    for entry in interest.entries:
        occurrence = occurrences.get(entry.component, 0)
        occurrences[entry.component] = occurrence + 1
        events.append(
            AccountLedgerEvent(
                transition_id=f"interest:{entry.component}:{occurrence}",
                observed_at=account_snapshot.observed_at,
                component=entry.component,
                cash_delta=entry.cash_delta,
                pnl_delta=entry.cash_delta,
                cash_bucket=(
                    "segregated_short_proceeds"
                    if entry.component == "short_proceeds_interest_credit"
                    else "free_cash"
                ),
            )
        )
    return project_account_transition(
        account_snapshot,
        tuple(events),
        account_policy,
    )


@njit(cache=True)
def _fill_position_value_terms(
    side_rows, shares, prices, point_value, marks, longs, shorts, with_parts
):
    # ``side_rows`` is (S,1) for fixed sides or (S,N); the row form keeps the
    # inner loop free of a strided side read.
    row_sides = side_rows.shape[1] == 1
    for i in range(shares.shape[0]):
        side = float(side_rows[i, 0])
        for j in range(shares.shape[1]):
            if not row_sides:
                side = float(side_rows[i, j])
            mark = (side * shares[i, j]) * prices[j]
            pv = symbol_point_value(point_value, j)
            marks[i, j] = 0.0 if mark != mark else mark
            if point_value_is_vector(point_value):
                marks[i, j] *= pv
            if with_parts:
                value = mark * pv
                longs[i, j] = value if value > 0.0 else 0.0
                shorts[i, j] = value if value < 0.0 else 0.0


class PositionValueSums:
    """Exact dense position-value sums without per-call NumPy temporaries.

    ``fill`` makes one compiled pass that writes the same elementwise terms
    NumPy would build, ``side * shares * price`` (NaN -> 0 for equity) and the
    positive/negative parts after the point value, into reusable C-ordered
    buffers. Callers may overwrite individual long/short cells before
    ``long_short``. NumPy's own ``add.reduce`` sums identical arrays, so results
    are bit-identical to ``equity_at_px`` without trackers and to the long/short
    sums of the dense position values.
    """

    def __init__(self, shape: tuple[int, int]) -> None:
        self.marks = np.empty(shape, dtype=np.float64)
        self.longs = np.empty(shape, dtype=np.float64)
        self.shorts = np.empty(shape, dtype=np.float64)

    def fill(
        self,
        side_rows: np.ndarray,
        shares: np.ndarray,
        prices: np.ndarray,
        point_value: float,
        *,
        parts: bool = True,
    ) -> float:
        """Write the terms and return the equity mark sum (before point value).

        ``side_rows`` is (S,1) or (S,N). ``parts=False`` skips the long/short
        buffers for equity-only callers.
        """
        sides = np.asarray(side_rows)
        if sides.ndim == 1:
            sides = sides[:, None]
        if sides.shape[1] != 1:
            sides = np.broadcast_to(sides, shares.shape)
        _fill_position_value_terms(
            sides,
            shares,
            np.asarray(prices, dtype=np.float64),
            point_value,
            self.marks,
            self.longs,
            self.shorts,
            bool(parts),
        )
        return float(np.add.reduce(self.marks, axis=None))

    def long_short(self) -> tuple[float, float]:
        return (
            float(np.add.reduce(self.longs, axis=None)),
            float(np.add.reduce(self.shorts, axis=None)),
        )


def equity_at_px(
    state: SimulationState,
    px: np.ndarray,
    sides: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    *,
    point_value: float = 1.0,
) -> float:
    """Portfolio equity = cash + sum(side * shares * px * point_value), excluding masked strategies (E.4 trackers).

    WS3.4.a: point_value (contract multiplier) scales the position marks so futures equity is in
    dollars-per-point. Default 1.0 => byte-identical (price * 1.0 == price)."""
    raw_sides = np.asarray(sides)
    side_rows = raw_sides[:, None] if raw_sides.ndim == 1 else raw_sides
    try:
        side_rows = np.broadcast_to(side_rows, state.shares.shape)
    except ValueError as exc:
        raise ValueError(
            f"sides must have shape ({state.shares.shape[0]},) or {state.shares.shape}, "
            f"got {raw_sides.shape}"
        ) from exc
    if isinstance(point_value, np.ndarray):
        values = side_rows * state.shares * px[None, :] * point_value
        if exclude_mask is not None and np.any(exclude_mask):
            values = values[~exclude_mask]
        return float(state.cash[0] + np.nansum(values))
    if exclude_mask is not None and np.any(exclude_mask):
        include = ~exclude_mask
        pos_val = float(
            np.nansum(side_rows[include] * state.shares[include] * px[None, :])
        )
    else:
        pos_val = float(np.nansum(side_rows * state.shares * px[None, :]))
    return float(state.cash[0] + pos_val * float(point_value))


def strategy_drawdown_pct(
    *, strategy_equity: float, strategy_equity_peak: float
) -> float:
    peak = float(strategy_equity_peak)
    return 0.0 if peak <= 0.0 else float(1.0 - float(strategy_equity) / peak)




def scale_exposure_caps(
    *,
    max_long: float,
    max_short: float,
    min_net: float,
    max_net: float,
    max_gross: float,
    equity_reference: float,
    use_weight_exposure: bool,
) -> tuple[float, float, float, float, float]:
    """Return cap tuple in driver order, scaling weight caps by safe equity."""
    if not use_weight_exposure:
        return (
            float(max_long),
            float(max_short),
            float(min_net),
            float(max_net),
            float(max_gross),
        )

    equity = float(
        equity_reference
        if np.isfinite(equity_reference) and float(equity_reference) != 0.0
        else 1.0
    )
    return (
        float(max_long * equity),
        float(max_short * equity),
        float(min_net * equity),
        float(max_net * equity),
        float(max_gross * equity),
    )


def exposure_caps_breached(
    *,
    long_value: float,
    short_value: float,
    max_long: float,
    max_short: float,
    min_net: float,
    max_net: float,
    max_gross: float,
    net_change: float,
) -> bool:
    """Return True when long/short/net/gross exposure dollars breach a finite cap.

    The net band is one-sided (owner decision 2026-11-15): only a trade that
    lowers net (``net_change`` < 0) is checked against MinNetExp, only one that raises it
    against MaxNetExp, so a trade moving net back toward the band is never blocked."""
    return bool(
        (np.isfinite(max_long) and cap_breached_above(float(long_value), float(max_long)))
        or (np.isfinite(max_short) and cap_breached_above(-float(short_value), float(max_short)))
        or (
            np.isfinite(min_net) and float(net_change) < 0.0
            and cap_breached_below(float(long_value) + float(short_value), float(min_net))
        )
        or (
            np.isfinite(max_net) and float(net_change) > 0.0
            and cap_breached_above(float(long_value) + float(short_value), float(max_net))
        )
        or (
            np.isfinite(max_gross)
            and cap_breached_above(float(long_value) - float(short_value), float(max_gross))
        )
    )


def exposure_group_cap_breach_reason(
    *,
    current_long: float,
    current_short: float,
    added_value: float,
    max_long: float,
    max_short: float,
    max_net: float,
    max_gross: float,
) -> str | None:
    """Return the first breached exposure-group cap dimension after adding value."""
    long_value = float(
        float(current_long) + (float(added_value) if float(added_value) > 0.0 else 0.0)
    )
    short_value = float(
        float(current_short) + (float(added_value) if float(added_value) < 0.0 else 0.0)
    )
    if cap_breached_above(long_value, float(max_long)):
        return "long"
    if cap_breached_above(-short_value, float(max_short)):
        return "short"
    # One-sided net band: only an addition that moves net further past +/-max_net breaches it.
    if (float(added_value) > 0.0 and cap_breached_above(long_value + short_value, float(max_net))) or (
            float(added_value) < 0.0 and cap_breached_below(long_value + short_value, -float(max_net))):
        return "net"
    if cap_breached_above(long_value - short_value, float(max_gross)):
        return "gross"
    return None


def apply_exposure_group_added_value(
    *,
    long_values: np.ndarray,
    short_values: np.ndarray,
    group_members: np.ndarray,
    strategy_index: int,
    added_value: float,
) -> None:
    """Update exposure-group long/short arrays for a successful signed add."""
    group_count = int(len(long_values))
    for group_index in range(group_count):
        if bool(group_members[group_index, strategy_index]):
            if float(added_value) > 0.0:
                long_values[group_index] += float(added_value)
            else:
                short_values[group_index] += float(added_value)


def compute_exposure_group_values(
    *,
    active: np.ndarray,
    shares: np.ndarray,
    prices: np.ndarray,
    sides: np.ndarray,
    group_members: np.ndarray,
    tracker_mask: np.ndarray | None = None,
    point_value: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate exposure-group long/short dollars from active positions."""
    group_count = int(group_members.shape[0])
    strategy_count = int(group_members.shape[1]) if group_members.ndim >= 2 else 0
    symbol_count = int(len(prices))
    long_values = np.zeros(group_count, dtype=np.float64)
    short_values = np.zeros(group_count, dtype=np.float64)
    raw_sides = np.asarray(sides)
    side_rows = raw_sides[:, None] if raw_sides.ndim == 1 else raw_sides
    side_rows = np.broadcast_to(side_rows, shares.shape)
    for group_index in range(group_count):
        for strategy_index in range(strategy_count):
            if not bool(group_members[group_index, strategy_index]):
                continue
            if tracker_mask is not None and bool(tracker_mask[strategy_index]):
                continue
            for symbol_index in range(symbol_count):
                if bool(active[strategy_index, symbol_index]):
                    position_value = (
                        float(side_rows[strategy_index, symbol_index])
                        * float(shares[strategy_index, symbol_index])
                        * float(prices[symbol_index])
                        * symbol_point_value(point_value, symbol_index)
                    )
                    if not np.isfinite(position_value):
                        continue  # an unvalued position counts nothing (as in the StatsGroup book)
                    if position_value > 0.0:
                        long_values[group_index] += position_value
                    else:
                        short_values[group_index] += position_value
    return long_values, short_values
