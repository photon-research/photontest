"""Pure conversion from signed strategy targets to canonical desired orders.

The module deliberately owns no market-data loading, fills, cash, persistence, or broker
I/O. Backtest and live adapters supply normalized decision inputs and consume the same
immutable plan.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping

from photontest.step_rounding import round_approved_delta, round_to_step
from photontest.orders.spec import (
    OrderIntent,
    OrderPriceType,
    PendingOrderSpec,
    generate_intent_key,
)


def compensated_sum(values) -> float:
    """CPython 3.12's float ``sum()`` (Neumaier-compensated), spelled out so the result does
    not depend on the Python version: 3.10 and 3.11 add plainly. The core mirrors it
    (``_pysum``, ``pysum_map`` and the target-lot sums), so every loop sum it mirrors uses
    this (FUND-3)."""
    total = 0.0
    compensation = 0.0
    first = True
    for value in values:
        if first:
            total = 0.0 + value
            first = False
            continue
        nxt = total + value
        if abs(total) >= abs(value):
            compensation += (total - nxt) + value
        else:
            compensation += (value - nxt) + total
        total = nxt
    if compensation != 0.0 and math.isfinite(compensation):
        total += compensation
    return total


TargetKey = tuple[str, str]


class TargetPlanningError(ValueError):
    """A target decision cannot be converted safely into orders."""


@dataclass(frozen=True)
class TargetContext:
    """Causal decision snapshot passed once to a registered Python target hook."""

    decision_id: str
    managed_symbols: tuple[str, ...]
    prices: Mapping[str, float]
    allocation: float
    attributed_positions: Mapping[str, float]
    previous_targets: Mapping[str, float]


@dataclass(frozen=True)
class TargetPolicy:
    min_delta_weight: float = 0.0
    min_trade_value: float = 0.0
    # hold a same-side position within drift_band * |target| of the target (0: off)
    drift_band: float = 0.0


@dataclass(frozen=True)
class TargetInstrument:
    point_value: float = 1.0
    lot_size: float = 1.0


@dataclass(frozen=True)
class TargetConstraints:
    max_symbol_exposure: float | None = None
    max_long_exposure: float | None = None
    max_short_exposure: float | None = None
    max_gross_exposure: float | None = None
    min_net_exposure: float | None = None
    max_net_exposure: float | None = None


@dataclass(frozen=True)
class TargetBetaConstraints:
    betas: Mapping[str, float]
    sources: Mapping[str, str] = field(default_factory=dict)
    min_net_beta_exposure: float | None = None
    max_net_beta_exposure: float | None = None
    max_gross_beta_exposure: float | None = None


@dataclass(frozen=True)
class TargetStrategyInput:
    name: str
    qty_type: str
    raw_targets: Mapping[str, float]
    allocation: float | None = None
    eligible_symbols: frozenset[str] | None = None
    strategy_score: float = 0.0
    setup_scores: Mapping[str, float] = field(default_factory=dict)
    max_per_turn: int | None = None


@dataclass(frozen=True)
class TargetRequest:
    owner_id: str
    decision_id: str
    execution_boundary: str
    session_id: str
    strategies: tuple[TargetStrategyInput, ...]
    prices: Mapping[str, float]
    capital: float
    attributed_positions: Mapping[TargetKey, float] = field(default_factory=dict)
    working_orders: Mapping[TargetKey, float] = field(default_factory=dict)
    prior_targets: Mapping[TargetKey, float] = field(default_factory=dict)
    instruments: Mapping[str, TargetInstrument] = field(default_factory=dict)
    account_positions: Mapping[str, float] = field(default_factory=dict)
    policy: TargetPolicy = field(default_factory=TargetPolicy)
    constraints: TargetConstraints = field(default_factory=TargetConstraints)
    beta_constraints: TargetBetaConstraints | None = None


@dataclass(frozen=True)
class TargetAdjustment:
    adjustment_id: str
    strategy_name: str
    symbol: str
    projected_quantity: float
    target_quantity: float
    requested_delta: float
    approved_delta: float
    close_quantity: float
    open_quantity: float
    reason: str
    raw_target_quantity: float | None = None
    constrained_target_quantity: float | None = None
    risk_beta: float | None = None
    beta_source: str | None = None


@dataclass(frozen=True)
class TargetPlan:
    adjustments: tuple[TargetAdjustment, ...]
    orders: tuple[PendingOrderSpec, ...]
    diagnostics: Mapping[str, object]
    # each decided cell already at its target (no adjustment): a decision too, its target replaces a prior target
    settled: Mapping[TargetKey, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Candidate:
    strategy: TargetStrategyInput
    symbol: str
    projected: float
    target: float
    requested_delta: float
    rounded_delta: float
    adjustment_id: str


def _stable_id(parts: Mapping[str, object]) -> str:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def _instrument(request: TargetRequest, symbol: str) -> TargetInstrument:
    instrument = request.instruments.get(symbol, TargetInstrument())
    if not math.isfinite(instrument.point_value) or instrument.point_value <= 0:
        raise TargetPlanningError(f"{symbol}: point_value must be finite and positive")
    if not math.isfinite(instrument.lot_size) or instrument.lot_size <= 0:
        raise TargetPlanningError(f"{symbol}: lot_size must be finite and positive")
    return instrument


def _target_quantity(
    request: TargetRequest,
    strategy: TargetStrategyInput,
    symbol: str,
    raw_target: float,
) -> float:
    price = float(request.prices.get(symbol, math.nan))
    if not math.isfinite(price) or price <= 0:
        raise TargetPlanningError(f"{symbol}: price must be finite and positive")
    instrument = _instrument(request, symbol)
    qty_type = str(strategy.qty_type).strip().lower()
    if qty_type == "shares":
        return raw_target
    if qty_type in {"value", "money", "amount"}:
        return raw_target / (price * instrument.point_value)
    if qty_type in {"percent", "weight", "fraction"}:
        allocation = request.capital if strategy.allocation is None else float(strategy.allocation)
        if not math.isfinite(allocation) or allocation <= 0:
            raise TargetPlanningError(f"{strategy.name}: allocation must be finite and positive")
        return raw_target * allocation / (price * instrument.point_value)
    raise TargetPlanningError(f"{strategy.name}: unsupported target qty_type {strategy.qty_type!r}")


def _economic_leg(projected: float, target: float) -> str:
    if projected == 0:
        return "open_long" if target > 0 else "open_short"
    if target == 0 or projected * target > 0:
        return "adjust_long" if projected > 0 else "adjust_short"
    return "reverse_to_long" if target > 0 else "reverse_to_short"


def _round_delta(projected: float, target: float, lot_size: float) -> float:
    if target == 0:
        return -projected

    if projected != 0 and projected * target < 0:
        return round_to_step(round_to_step(target, lot_size), 0.0, 0, projected)
    return round_to_step(target, lot_size, 0, projected)


def _apply_symbol_cap(
    projected: float,
    delta: float,
    *,
    cap_quantity: float | None,
) -> float:
    if cap_quantity is None:
        return delta
    desired = projected + delta
    if desired == 0 or (projected != 0 and projected * desired > 0 and abs(desired) <= abs(projected)):
        return delta
    if projected != 0 and projected * desired < 0:
        capped = math.copysign(min(abs(desired), cap_quantity), desired)
        return capped - projected
    if abs(projected) >= cap_quantity:
        return 0.0
    capped = math.copysign(min(abs(desired), cap_quantity), desired)
    return capped - projected


def _apply_eligibility(projected: float, delta: float) -> float:
    desired = projected + delta
    if projected == 0:
        return 0.0
    if desired == 0:
        return delta
    if projected * desired > 0 and abs(desired) <= abs(projected):
        return delta
    if projected * desired < 0:
        return -projected
    return 0.0


def _managed_symbols(request: TargetRequest, strategy: TargetStrategyInput) -> set[str]:
    symbols = set(strategy.raw_targets)
    if strategy.eligible_symbols is not None:
        symbols.update(strategy.eligible_symbols)
    for mapping in (request.attributed_positions, request.working_orders, request.prior_targets):
        for (strategy_name, symbol), quantity in mapping.items():
            if strategy_name == strategy.name and float(quantity) != 0:
                symbols.add(symbol)
    return symbols


def _leg_quantities(projected: float, delta: float) -> tuple[float, float]:
    if projected != 0 and projected * delta < 0:
        close_quantity = min(abs(projected), abs(delta))
        return close_quantity, max(0.0, abs(delta) - close_quantity)
    return 0.0, abs(delta)


def _risk_increasing_quantity(projected: float, delta: float) -> float:
    desired = projected + delta
    if delta == 0.0:
        return 0.0
    if projected == 0.0:
        return abs(delta)
    if projected * desired < 0.0:
        return max(0.0, abs(delta) - abs(projected))
    if projected * desired > 0.0 and abs(desired) > abs(projected):
        return abs(delta)
    return 0.0


def _account_metrics(
    request: TargetRequest, positions: Mapping[str, float]
) -> dict[str, float]:
    notionals: list[float] = []
    for symbol, quantity in positions.items():
        if quantity == 0:
            continue
        price = float(request.prices.get(symbol, math.nan))
        if not math.isfinite(price) or price <= 0:
            continue  # an unpriced symbol is held: it has no notional to constrain
        notionals.append(quantity * price * _instrument(request, symbol).point_value)
    return {
        "long": compensated_sum(max(value, 0.0) for value in notionals) / request.capital,
        "short": compensated_sum(max(-value, 0.0) for value in notionals) / request.capital,
        "gross": compensated_sum(abs(value) for value in notionals) / request.capital,
        "net": compensated_sum(notionals) / request.capital,
    }


def _portfolio_delta_allowed(
    request: TargetRequest,
    positions: Mapping[str, float],
    *,
    symbol: str,
    delta: float,
) -> bool:
    before = _account_metrics(request, positions)
    after_positions = dict(positions)
    after_positions[symbol] = float(after_positions.get(symbol, 0.0)) + delta
    after = _account_metrics(request, after_positions)
    caps = {
        "long": request.constraints.max_long_exposure,
        "short": request.constraints.max_short_exposure,
        "gross": request.constraints.max_gross_exposure,
    }
    for metric, cap in caps.items():
        if cap is None:
            continue
        if not math.isfinite(cap) or cap < 0:
            raise TargetPlanningError(
                f"max_{metric}_exposure must be finite and nonnegative"
            )
        if after[metric] <= cap + 1e-12:
            continue
        if after[metric] <= before[metric] + 1e-12:
            continue
        return False
    min_net = request.constraints.min_net_exposure
    max_net = request.constraints.max_net_exposure
    for name, bound in (("min_net_exposure", min_net), ("max_net_exposure", max_net)):
        if bound is not None and not math.isfinite(bound):
            raise TargetPlanningError(f"{name} must be finite")
    if min_net is not None and max_net is not None and min_net > max_net:
        raise TargetPlanningError("min_net_exposure cannot exceed max_net_exposure")
    if max_net is not None:
        if after["net"] > max_net + 1e-12 and after["net"] > before["net"] + 1e-12:
            return False
    if min_net is not None:
        if after["net"] < min_net - 1e-12 and after["net"] < before["net"] - 1e-12:
            return False
    return True


def _apply_portfolio_caps(
    request: TargetRequest,
    positions: Mapping[str, float],
    *,
    symbol: str,
    delta: float,
) -> float:
    if _portfolio_delta_allowed(request, positions, symbol=symbol, delta=delta):
        return delta
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2.0
        if _portfolio_delta_allowed(
            request, positions, symbol=symbol, delta=delta * middle
        ):
            low = middle
        else:
            high = middle
    return delta * low


def _order_for_adjustment(request: TargetRequest, adjustment: TargetAdjustment) -> PendingOrderSpec:
    projected = adjustment.projected_quantity
    target = adjustment.projected_quantity + adjustment.approved_delta
    delta = adjustment.approved_delta
    is_reduction = projected != 0 and target * projected >= 0 and abs(target) < abs(projected)
    side = "long" if delta > 0 else "short"
    intent = OrderIntent.ENTRY
    if is_reduction or target == 0:
        side = "long" if projected > 0 else "short"
        intent = OrderIntent.EXIT_RULE
    leg = _economic_leg(projected, target)
    intent_key = generate_intent_key(
        request.owner_id,
        adjustment.strategy_name,
        adjustment.symbol,
        intent,
        request.execution_boundary,
        request.session_id,
        suffix=f"target:{leg}",
    )
    return PendingOrderSpec(
        intent_key=intent_key,
        symbol=adjustment.symbol,
        strategy_name=adjustment.strategy_name,
        side=side,
        quantity=abs(delta),
        price_type=OrderPriceType.MARKET,
        intent=intent,
        execution_boundary=request.execution_boundary,
        session_id=request.session_id,
        setup_score=None,
        metadata={
            "target_adjustment_id": adjustment.adjustment_id,
            "target_projected_quantity": projected,
            "target_quantity": adjustment.target_quantity,
            "target_approved_delta": delta,
            "target_close_quantity": adjustment.close_quantity,
            "target_open_quantity": adjustment.open_quantity,
            "target_economic_leg": leg,
        },
    )


def plan_targets(request: TargetRequest) -> TargetPlan:
    """Return a deterministic immutable plan for one portfolio decision boundary."""
    if not math.isfinite(request.capital) or request.capital <= 0:
        raise TargetPlanningError("capital must be finite and positive")
    min_net = request.constraints.min_net_exposure
    max_net = request.constraints.max_net_exposure
    if min_net is not None and not math.isfinite(min_net):
        raise TargetPlanningError("min_net_exposure must be finite")
    if max_net is not None and not math.isfinite(max_net):
        raise TargetPlanningError("max_net_exposure must be finite")
    if min_net is not None and max_net is not None and min_net > max_net:
        raise TargetPlanningError("min_net_exposure cannot exceed max_net_exposure")

    candidates: list[_Candidate] = []
    unpriced: set[str] = set()
    settled: dict[TargetKey, float] = {}
    for strategy in request.strategies:
        managed_symbols = _managed_symbols(request, strategy)
        missing = managed_symbols.difference(strategy.raw_targets)
        if missing:
            symbol = sorted(missing)[0]
            raise TargetPlanningError(
                f"{strategy.name}: missing target for managed symbol {symbol}"
            )
        for symbol in sorted(managed_symbols):
            raw_target = float(strategy.raw_targets[symbol])
            if math.isnan(raw_target):
                continue
            if not math.isfinite(raw_target):
                raise TargetPlanningError(
                    f"{strategy.name}/{symbol}: target must be finite, zero, or NaN"
                )
            price = float(request.prices.get(symbol, math.nan))
            if not math.isfinite(price) or price <= 0:
                # no reference price: the symbol is held (no adjustment); the others plan
                unpriced.add(symbol)
                continue
            target = _target_quantity(request, strategy, symbol, raw_target)
            key = (strategy.name, symbol)
            projected = float(request.attributed_positions.get(key, 0.0)) + float(
                request.working_orders.get(key, 0.0)
            )
            if math.isclose(projected, 0.0, abs_tol=1e-12):
                projected = 0.0  # cancellation dust must not acquire closing priority
            requested_delta = target - projected
            if math.isclose(requested_delta, 0.0, abs_tol=1e-12):
                settled[key] = target
                continue
            instrument = _instrument(request, symbol)
            adjustment_id = _stable_id(
                {
                    "owner": request.owner_id,
                    "decision": request.decision_id,
                    "strategy": strategy.name,
                    "symbol": symbol,
                    "projected": projected,
                    "target": target,
                }
            )
            candidates.append(
                _Candidate(
                    strategy=strategy,
                    symbol=symbol,
                    projected=projected,
                    target=target,
                    requested_delta=requested_delta,
                    rounded_delta=_round_delta(projected, target, instrument.lot_size),
                    adjustment_id=adjustment_id,
                )
            )

    def descending(score: float) -> tuple[int, float]:
        # a NaN score ranks after every number (a bare NaN key breaks the sort's total order)
        return (1, 0.0) if math.isnan(score) else (0, -score)

    def candidate_order(candidate: _Candidate) -> tuple[Any, ...]:
        close_quantity, _ = _leg_quantities(
            candidate.projected, candidate.rounded_delta
        )
        setup_score = float(candidate.strategy.setup_scores.get(candidate.symbol, 0.0))
        return (
            0 if close_quantity > 0 else 1,
            descending(float(candidate.strategy.strategy_score)),
            descending(setup_score),
            candidate.strategy.name,
            candidate.symbol,
        )

    candidates.sort(key=candidate_order)
    if request.account_positions:
        account_positions = {
            str(symbol): float(quantity)
            for symbol, quantity in request.account_positions.items()
        }
        for (_, symbol), quantity in request.working_orders.items():
            account_positions[symbol] = account_positions.get(symbol, 0.0) + float(
                quantity
            )
    else:
        account_positions: dict[str, float] = {}
        # first-appearance order (attributed, then working): a set's order follows the
        # per-process string hash and moved the account sums between runs
        for key in dict.fromkeys([*request.attributed_positions, *request.working_orders]):
            symbol = key[1]
            account_positions[symbol] = account_positions.get(symbol, 0.0) + float(
                request.attributed_positions.get(key, 0.0)
            ) + float(request.working_orders.get(key, 0.0))
    initial_account_positions = dict(account_positions)

    preliminary: list[tuple[_Candidate, float, bool]] = []
    admitted_increases: dict[str, int] = {}
    for candidate in candidates:
        strategy = candidate.strategy
        symbol = candidate.symbol
        projected = candidate.projected
        target = candidate.target
        requested_delta = candidate.requested_delta
        instrument = _instrument(request, symbol)
        approved_delta = candidate.rounded_delta
        eligibility_constrained = (
            strategy.eligible_symbols is not None
            and symbol not in strategy.eligible_symbols
        )
        if eligibility_constrained:
            approved_delta = _apply_eligibility(projected, approved_delta)
        close_quantity, open_quantity = _leg_quantities(projected, approved_delta)
        max_per_turn = strategy.max_per_turn
        if (
            open_quantity > 0
            and max_per_turn is not None
            and admitted_increases.get(strategy.name, 0) >= max_per_turn
        ):
            approved_delta = -projected if close_quantity > 0 else 0.0
        approved_delta = round_approved_delta(
            projected,
            approved_delta,
            instrument.lot_size,
        )
        if math.isclose(approved_delta, 0.0, abs_tol=1e-12):
            approved_delta = 0.0
        preliminary.append((candidate, approved_delta, eligibility_constrained))
        if _risk_increasing_quantity(projected, approved_delta) > 0.0:
            admitted_increases[strategy.name] = (
                admitted_increases.get(strategy.name, 0) + 1
            )

    approved = [item[1] for item in preliminary]
    constraint_reasons: dict[int, str] = {}
    if request.beta_constraints is not None:
        for index, (candidate, _, _) in enumerate(preliminary):
            beta = float(request.beta_constraints.betas.get(candidate.symbol, math.nan))
            if math.isfinite(beta):
                continue
            projected = candidate.projected
            desired = projected + approved[index]
            if projected == 0.0:
                approved[index] = 0.0
            elif desired == 0.0 or (
                projected * desired > 0.0 and abs(desired) <= abs(projected)
            ):
                pass
            elif projected * desired < 0.0:
                approved[index] = -projected
            else:
                approved[index] = 0.0
            constraint_reasons[index] = "missing_beta"
    grouped: dict[str, list[int]] = {}
    for index, (candidate, _, _) in enumerate(preliminary):
        grouped.setdefault(candidate.symbol, []).append(index)

    forced_breach_symbols: set[str] = set()
    for symbol, indices in grouped.items():
        current = float(account_positions.get(symbol, 0.0))
        net_delta = float(compensated_sum(approved[index] for index in indices))
        instrument = _instrument(request, symbol)
        cap_quantity = None
        symbol_cap = request.constraints.max_symbol_exposure
        if symbol_cap is not None:
            if not math.isfinite(symbol_cap) or symbol_cap < 0:
                raise TargetPlanningError(
                    "max_symbol_exposure must be finite and nonnegative"
                )
            cap_quantity = (
                request.capital
                * symbol_cap
                / (float(request.prices[symbol]) * instrument.point_value)
            )
        allowed_net = _apply_symbol_cap(
            current, net_delta, cap_quantity=cap_quantity
        )
        allowed_net = _apply_portfolio_caps(
            request,
            account_positions,
            symbol=symbol,
            delta=allowed_net,
        )
        allowed_net = round_approved_delta(
            current, allowed_net, instrument.lot_size
        )
        if (
            cap_quantity is not None
            and abs(current) > cap_quantity
            and abs(current + allowed_net) < abs(current)
        ):
            forced_breach_symbols.add(symbol)
        excess = net_delta - allowed_net
        if not math.isclose(excess, 0.0, abs_tol=1e-12):
            direction = math.copysign(1.0, excess)
            remaining = abs(excess)
            for index in reversed(indices):
                candidate = preliminary[index][0]
                delta = approved[index]
                if delta * direction <= 0.0:
                    continue
                reducible = _risk_increasing_quantity(candidate.projected, delta)
                reduction = min(remaining, reducible)
                approved[index] = delta - direction * reduction
                remaining -= reduction
                if remaining <= 1e-12:
                    break
            if remaining > 1e-9:
                # the risk-increasing legs cannot absorb the whole excess: the reduction
                # legs stand and the symbol ends past the cap (a forced breach)
                forced_breach_symbols.add(symbol)
                allowed_net = float(compensated_sum(approved[index] for index in indices))
        account_positions[symbol] = current + allowed_net

    infeasible_reasons: set[str] = set()
    raw_residuals: dict[str, float] = {}
    beta_residuals: dict[str, float] = {}

    def reduce_owned_exposure(
        reason: str, metric: str, bound: float, *, lower: bool = False
    ) -> None:
        """Reduce lowest-priority owned quantities until one account bound is met."""
        for _ in range(len(preliminary) + 1):
            metrics = _account_metrics(request, account_positions)
            current_metric = metrics[metric]
            breach = current_metric < bound - 1e-12 if lower else current_metric > bound + 1e-12
            if not breach:
                return
            required_notional = abs(current_metric - bound) * request.capital
            changed = False
            for index in range(len(preliminary) - 1, -1, -1):
                candidate = preliminary[index][0]
                symbol = candidate.symbol
                owner_quantity = candidate.projected + approved[index]
                account_quantity = float(account_positions.get(symbol, 0.0))
                if (metric == "long" or (metric == "net" and not lower)) and not (
                    owner_quantity > 0.0 and account_quantity > 0.0
                ):
                    continue
                if metric == "short" or (metric == "net" and lower):
                    if not (owner_quantity < 0.0 and account_quantity < 0.0):
                        continue
                if metric == "gross" and (
                    owner_quantity == 0.0 or owner_quantity * account_quantity <= 0.0
                ):
                    continue
                price_notional = (
                    float(request.prices[symbol])
                    * _instrument(request, symbol).point_value
                )
                lot_size = _instrument(request, symbol).lot_size
                removable = min(abs(owner_quantity), abs(account_quantity))
                quantity_needed = round_to_step(
                    max(0.0, required_notional / price_notional - 1e-12), lot_size, True
                )
                remove_quantity = min(removable, quantity_needed)
                if remove_quantity <= 0.0:
                    continue
                signed_reduction = -math.copysign(remove_quantity, owner_quantity)
                approved[index] += signed_reduction
                account_positions[symbol] = account_quantity + signed_reduction
                forced_breach_symbols.add(symbol)
                changed = True
                break
            if not changed:
                break
        current_metric = _account_metrics(request, account_positions)[metric]
        residual = (
            max(0.0, bound - current_metric)
            if lower
            else max(0.0, current_metric - bound)
        )
        if residual > 1e-12:
            infeasible_reasons.add("infeasible_raw_exposure_bounds")
            raw_residuals[reason] = float(residual)

    ordered_bounds = (
        ("max_gross_exposure", "gross", request.constraints.max_gross_exposure, False),
        ("max_long_exposure", "long", request.constraints.max_long_exposure, False),
        ("max_short_exposure", "short", request.constraints.max_short_exposure, False),
        ("max_net_exposure", "net", request.constraints.max_net_exposure, False),
        ("min_net_exposure", "net", request.constraints.min_net_exposure, True),
    )
    for reason, metric, bound, lower in ordered_bounds:
        if bound is not None:
            reduce_owned_exposure(reason, metric, float(bound), lower=lower)

    if request.beta_constraints is not None:
        from photontest.engine.beta_policy import beta_exposure, distance_from_interval

        beta_view = request.beta_constraints
        min_beta = beta_view.min_net_beta_exposure
        max_beta = beta_view.max_net_beta_exposure
        max_gross_beta = beta_view.max_gross_beta_exposure
        if min_beta is not None and max_beta is not None and min_beta > max_beta:
            raise TargetPlanningError(
                "min_net_beta_exposure cannot exceed max_net_beta_exposure"
            )

        def beta_metrics(
            positions: Mapping[str, float] | None = None,
        ) -> tuple[float, float, float]:
            weights: list[float] = []
            betas: list[float] = []
            position_view = account_positions if positions is None else positions
            for symbol, quantity in position_view.items():
                if quantity == 0.0:
                    continue
                weights.append(
                    quantity
                    * float(request.prices[symbol])
                    * _instrument(request, symbol).point_value
                    / request.capital
                )
                betas.append(float(beta_view.betas.get(symbol, math.nan)))
            return beta_exposure(weights, betas)

        initial_net_beta, initial_gross_beta, _ = beta_metrics(
            initial_account_positions
        )
        _, _, remaining_unknown_weight = beta_metrics()
        if remaining_unknown_weight > 1e-12:
            initial_distance = distance_from_interval(
                initial_net_beta, min_beta, max_beta
            )
            if max_gross_beta is None:
                max_gross_beta = initial_gross_beta
            else:
                max_gross_beta = min(float(max_gross_beta), initial_gross_beta)
            if max_beta is not None:
                max_beta = float(max_beta) + initial_distance
            if min_beta is not None:
                min_beta = float(min_beta) - initial_distance

        def reduce_beta_bound(reason: str, bound: float, *, lower: bool = False) -> None:
            for _ in range(len(preliminary) + 1):
                net_beta, gross_beta, _ = beta_metrics()
                current = gross_beta if reason == "max_gross_beta_exposure" else net_beta
                breached = current < bound - 1e-12 if lower else current > bound + 1e-12
                if not breached:
                    return
                required = abs(current - bound)
                changed = False
                for index in range(len(preliminary) - 1, -1, -1):
                    candidate = preliminary[index][0]
                    symbol = candidate.symbol
                    beta = float(beta_view.betas.get(symbol, math.nan))
                    owner_quantity = candidate.projected + approved[index]
                    account_quantity = float(account_positions.get(symbol, 0.0))
                    if not math.isfinite(beta) or owner_quantity * account_quantity <= 0.0:
                        continue
                    contribution_sign = math.copysign(1.0, owner_quantity * beta)
                    if reason != "max_gross_beta_exposure":
                        if lower and contribution_sign >= 0.0:
                            continue
                        if not lower and contribution_sign <= 0.0:
                            continue
                    unit_exposure = (
                        abs(beta)
                        * float(request.prices[symbol])
                        * _instrument(request, symbol).point_value
                        / request.capital
                    )
                    if unit_exposure <= 0.0:
                        continue
                    lot_size = _instrument(request, symbol).lot_size
                    quantity_needed = round_to_step(
                        max(0.0, required / unit_exposure - 1e-12), lot_size, True
                    )
                    remove_quantity = min(
                        abs(owner_quantity),
                        abs(account_quantity),
                        quantity_needed,
                    )
                    if remove_quantity <= 0.0:
                        continue
                    signed_reduction = -math.copysign(remove_quantity, owner_quantity)
                    approved[index] += signed_reduction
                    account_positions[symbol] = account_quantity + signed_reduction
                    forced_breach_symbols.add(symbol)
                    constraint_reasons[index] = reason
                    changed = True
                    break
                if not changed:
                    break
            net_beta, gross_beta, _ = beta_metrics()
            current = gross_beta if reason == "max_gross_beta_exposure" else net_beta
            residual = (
                max(0.0, bound - current)
                if lower
                else max(0.0, current - bound)
            )
            if residual > 1e-12:
                infeasible_reasons.add("infeasible_beta_bounds")
                beta_residuals[reason] = float(residual)

        if max_gross_beta is not None:
            reduce_beta_bound("max_gross_beta_exposure", float(max_gross_beta))
        if max_beta is not None:
            reduce_beta_bound("max_net_beta_exposure", float(max_beta))
        if min_beta is not None:
            reduce_beta_bound("min_net_beta_exposure", float(min_beta), lower=True)

    adjustments: list[TargetAdjustment] = []
    orders: list[PendingOrderSpec] = []
    for index, (candidate, _, eligibility_constrained) in enumerate(preliminary):
        strategy = candidate.strategy
        symbol = candidate.symbol
        projected = candidate.projected
        target = candidate.target
        requested_delta = candidate.requested_delta
        instrument = _instrument(request, symbol)
        approved_delta = round_approved_delta(
            projected,
            approved[index],
            instrument.lot_size,
        )
        constrained = not math.isclose(
            approved_delta, requested_delta, rel_tol=0.0, abs_tol=1e-12
        )
        trade_value = (
            abs(approved_delta)
            * float(request.prices[symbol])
            * instrument.point_value
        )
        delta_weight = trade_value / request.capital
        bypass_minimum = (
            target == 0
            or (projected != 0 and projected * target < 0)
            or symbol in forced_breach_symbols
        )
        drift_band = request.policy.drift_band
        in_drift_band = (
            not bypass_minimum
            and drift_band > 0
            and projected * target > 0
            and abs(target - projected) <= drift_band * abs(target)
        )
        below_minimum = in_drift_band or (
            not bypass_minimum
            and (
                (
                    request.policy.min_delta_weight > 0
                    and delta_weight < request.policy.min_delta_weight
                )
                or (
                    request.policy.min_trade_value > 0
                    and trade_value < request.policy.min_trade_value
                )
            )
        )
        if below_minimum:
            approved_delta = 0.0
        close_quantity, open_quantity = _leg_quantities(projected, approved_delta)
        adjustment = TargetAdjustment(
            adjustment_id=candidate.adjustment_id,
            strategy_name=strategy.name,
            symbol=symbol,
            projected_quantity=projected,
            target_quantity=target,
            requested_delta=requested_delta,
            approved_delta=approved_delta,
            close_quantity=close_quantity,
            open_quantity=open_quantity,
            reason=(
                "below_target_minimum"
                if below_minimum
                else constraint_reasons[index]
                if index in constraint_reasons
                else "ineligible_increase"
                if eligibility_constrained and constrained
                else "constrained"
                if constrained
                else "planned"
            ),
            raw_target_quantity=(
                target if request.beta_constraints is not None else None
            ),
            constrained_target_quantity=(
                projected + approved_delta
                if request.beta_constraints is not None
                else None
            ),
            risk_beta=(
                float(request.beta_constraints.betas.get(symbol, math.nan))
                if request.beta_constraints is not None
                else None
            ),
            beta_source=(
                request.beta_constraints.sources.get(symbol, "missing")
                if request.beta_constraints is not None
                else None
            ),
        )
        adjustments.append(adjustment)
        if approved_delta != 0:
            orders.append(_order_for_adjustment(request, adjustment))

    # Report the constraints against the executable, lot-rounded plan. Earlier
    # projection passes may interact, so this final snapshot is authoritative.
    final_positions = dict(initial_account_positions)
    for adjustment in adjustments:
        final_positions[adjustment.symbol] = (
            float(final_positions.get(adjustment.symbol, 0.0))
            + adjustment.approved_delta
        )
    final_raw = _account_metrics(request, final_positions)
    raw_residuals = {}
    for reason, metric, bound, lower in ordered_bounds:
        if bound is None:
            continue
        residual = (
            max(0.0, float(bound) - final_raw[metric])
            if lower
            else max(0.0, final_raw[metric] - float(bound))
        )
        if residual > 1e-12:
            raw_residuals[reason] = float(residual)

    beta_residuals = {}
    if request.beta_constraints is not None:
        weights: list[float] = []
        betas: list[float] = []
        for symbol, quantity in final_positions.items():
            if quantity == 0.0:
                continue
            weights.append(
                quantity
                * float(request.prices[symbol])
                * _instrument(request, symbol).point_value
                / request.capital
            )
            betas.append(float(request.beta_constraints.betas.get(symbol, math.nan)))
        final_net_beta, final_gross_beta, _ = beta_exposure(weights, betas)
        beta_bounds = (
            (
                "max_gross_beta_exposure",
                final_gross_beta,
                request.beta_constraints.max_gross_beta_exposure,
                False,
            ),
            (
                "max_net_beta_exposure",
                final_net_beta,
                request.beta_constraints.max_net_beta_exposure,
                False,
            ),
            (
                "min_net_beta_exposure",
                final_net_beta,
                request.beta_constraints.min_net_beta_exposure,
                True,
            ),
        )
        for reason, value, bound, lower in beta_bounds:
            if bound is None:
                continue
            residual = (
                max(0.0, float(bound) - value)
                if lower
                else max(0.0, value - float(bound))
            )
            if residual > 1e-12:
                beta_residuals[reason] = float(residual)

    infeasible_reasons = set()
    if raw_residuals:
        infeasible_reasons.add("infeasible_raw_exposure_bounds")
    if beta_residuals:
        infeasible_reasons.add("infeasible_beta_bounds")
    diagnostics: dict[str, object] = {
        "adjustment_count": len(adjustments),
        "order_count": len(orders),
    }
    if infeasible_reasons:
        diagnostics["infeasible_reasons"] = tuple(sorted(infeasible_reasons))
    if raw_residuals:
        diagnostics["raw_exposure_residuals"] = raw_residuals
    if beta_residuals:
        diagnostics["beta_exposure_residuals"] = beta_residuals
    if unpriced:
        diagnostics["unpriced_symbols"] = tuple(sorted(unpriced))
    return TargetPlan(
        adjustments=tuple(adjustments),
        orders=tuple(orders),
        diagnostics=diagnostics,
        settled=settled,
    )
