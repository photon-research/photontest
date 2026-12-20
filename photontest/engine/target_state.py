"""Signed target-position detail layered on the engine's canonical position arrays.

`SimulationState.shares` remains the only quantity authority.  This module stores the
per-symbol side that ordinary fixed-side strategies do not need, plus FIFO lot detail
used to explain reductions and reversals.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

import numpy as np

from photontest.target_planning import compensated_sum

from .driver_accounting import realized_position_pnl, trade_principal_cash_delta


@dataclass(frozen=True, slots=True)
class TargetLot:
    side: int
    quantity: float
    formula_price: float
    execution_price: float
    opened_bar: int
    entry_commission: float = 0.0
    dividends: float = 0.0


@dataclass(frozen=True, slots=True)
class TargetFillLeg:
    action: Literal["close", "open"]
    side: int
    quantity: float


@dataclass(frozen=True, slots=True)
class TargetTradeEpisode:
    strategy_index: int
    symbol_index: int
    side: int
    quantity: float
    entry_execution_price: float
    exit_execution_price: float
    opened_bar: int
    closed_bar: int
    gross_pnl: float
    entry_commission: float
    exit_commission: float
    dividends: float = 0.0

    @property
    def net_pnl(self) -> float:
        return float(self.gross_pnl - self.entry_commission - self.exit_commission + self.dividends)


_EPISODE_FIELDS = tuple(item.name for item in fields(TargetTradeEpisode))


@dataclass(frozen=True, slots=True)
class TargetFillResult:
    signed_quantity: float
    closed_quantity: float
    opened_quantity: float
    principal_cash_delta: float
    commission_cash_delta: float
    realized_pnl: float
    legs: tuple[TargetFillLeg, ...]
    closed_episodes: tuple[TargetTradeEpisode, ...]

    @property
    def cash_delta(self) -> float:
        return float(self.principal_cash_delta + self.commission_cash_delta)


@dataclass(slots=True)
class TargetState:
    strategy_mask: np.ndarray
    sides: np.ndarray
    lots: dict[tuple[int, int], list[TargetLot]] = field(default_factory=dict)
    prior_targets: dict[tuple[int, int], float] = field(default_factory=dict)
    working_orders: dict[tuple[int, int], float] = field(default_factory=dict)
    decisions: list[Any] = field(default_factory=list)
    adjustments: list[Any] = field(default_factory=list)
    adjustment_context: dict[str, dict[str, Any]] = field(default_factory=dict)
    orders: list[dict[str, Any]] = field(default_factory=list)
    fills: list[dict[str, Any]] = field(default_factory=list)
    episodes: list[TargetTradeEpisode] = field(default_factory=list)

    @classmethod
    def allocate(cls, *, strategy_mask: np.ndarray, n_symbols: int) -> "TargetState":
        mask = np.asarray(strategy_mask, dtype=np.bool_)
        if mask.ndim != 1:
            raise ValueError("target strategy mask must be one-dimensional")
        return cls(
            strategy_mask=mask.copy(),
            sides=np.zeros((len(mask), int(n_symbols)), dtype=np.int8),
        )

    def is_target_strategy(self, strategy_index: int) -> bool:
        return bool(self.strategy_mask[int(strategy_index)])

    def side(self, strategy_index: int, symbol_index: int) -> int:
        return int(self.sides[int(strategy_index), int(symbol_index)])

    def payload_adjustments(self) -> list[tuple[str, dict[str, Any]]]:
        """The result payload's adjustments, (strategy name, item): the adjustment's set fields in field order (as
        ``dataclasses.asdict`` without the Nones; its values are immutable, so no copies), then its context."""
        out = []
        for adjustment in self.adjustments:
            item = {key: value for key, value in vars(adjustment).items() if value is not None}
            item.update(self.adjustment_context.get(adjustment.adjustment_id, {}))
            out.append((str(adjustment.strategy_name), item))
        return out

    def payload_episodes(self) -> list[dict[str, Any]]:
        """The result payload's trade episodes: each episode's fields in field order (as ``dataclasses.asdict``)."""
        return [{name: getattr(episode, name) for name in _EPISODE_FIELDS} for episode in self.episodes]

    def accrue_dividend(self, strategy_index: int, symbol_index: int, per_share: float) -> None:
        """Attribute an already-booked cash dividend to the held FIFO lots."""
        key = (int(strategy_index), int(symbol_index))
        self.lots[key] = [
            replace(lot, dividends=lot.dividends + lot.side * lot.quantity * per_share)
            for lot in self.lots[key]
        ]

    def adjust_split(
        self, strategy_index: int, symbol_index: int, ratio: float
    ) -> None:
        """Keep target lots aligned with canonical split-adjusted shares and bases."""
        si, sj = int(strategy_index), int(symbol_index)
        key = (si, sj)
        if key not in self.lots:
            return
        split_ratio = float(ratio)
        if not np.isfinite(split_ratio) or split_ratio <= 0.0:
            raise ValueError("split ratio must be finite and positive")
        self.lots[key] = [
            TargetLot(
                side=lot.side,
                quantity=float(lot.quantity) * split_ratio,
                formula_price=float(lot.formula_price) / split_ratio,
                execution_price=float(lot.execution_price) / split_ratio,
                opened_bar=lot.opened_bar,
                entry_commission=lot.entry_commission,
                dividends=lot.dividends,
            )
            for lot in self.lots[key]
        ]


def effective_sides(fixed_sides: np.ndarray, state: Any) -> np.ndarray:
    """Return an (S,N) side view, substituting target per-symbol sides."""
    fixed = np.asarray(fixed_sides, dtype=np.int8)
    if fixed.ndim != 1 or fixed.shape[0] != state.shares.shape[0]:
        raise ValueError("fixed sides must have one value per strategy")
    combined = np.broadcast_to(fixed[:, None], state.shares.shape).copy()
    target_state = getattr(state, "target_state", None)
    if target_state is not None:
        combined[target_state.strategy_mask, :] = target_state.sides[
            target_state.strategy_mask, :
        ]
    return combined


def effective_side(
    fixed_sides: np.ndarray, state: Any, strategy_index: int, symbol_index: int
) -> int:
    target_state = getattr(state, "target_state", None)
    if target_state is not None and target_state.is_target_strategy(strategy_index):
        return target_state.side(strategy_index, symbol_index)
    return int(np.asarray(fixed_sides)[int(strategy_index)])


def _validate_fill_inputs(
    *,
    signed_quantity: float,
    formula_price: float,
    execution_price: float,
    commission: float,
    point_value: float,
) -> None:
    for name, value in (
        ("signed quantity", signed_quantity),
        ("formula price", formula_price),
        ("execution price", execution_price),
        ("commission", commission),
        ("point value", point_value),
    ):
        if not np.isfinite(float(value)):
            raise ValueError(f"target fill {name} must be finite")
    if float(signed_quantity) == 0.0:
        raise ValueError("target fill signed quantity must be nonzero")
    if float(formula_price) <= 0.0 or float(execution_price) <= 0.0:
        raise ValueError("target fill prices must be positive")
    if float(point_value) <= 0.0:
        raise ValueError("target fill point value must be positive")


def apply_target_fill(
    state: Any,
    *,
    strategy_index: int,
    symbol_index: int,
    signed_quantity: float,
    formula_price: float,
    execution_price: float,
    commission: float = 0.0,
    point_value: float = 1.0,
    bar_index: int = -1,
    account_participant: bool = True,
) -> TargetFillResult:
    """Apply a signed fill; analytic positions share lots but do not mutate cash."""
    from .target_execution import symbol_point_value
    point_value = symbol_point_value(point_value, int(symbol_index))
    _validate_fill_inputs(
        signed_quantity=signed_quantity,
        formula_price=formula_price,
        execution_price=execution_price,
        commission=commission,
        point_value=point_value,
    )
    target_state: TargetState | None = getattr(state, "target_state", None)
    if target_state is None or not target_state.is_target_strategy(strategy_index):
        raise ValueError(f"strategy {strategy_index} is not a target strategy")

    si = int(strategy_index)
    sj = int(symbol_index)
    fill_side = 1 if float(signed_quantity) > 0.0 else -1
    fill_quantity = abs(float(signed_quantity))
    current_side = target_state.side(si, sj)
    current_quantity = float(state.shares[si, sj]) if bool(state.active[si, sj]) else 0.0
    close_quantity = (
        min(current_quantity, fill_quantity)
        if current_quantity > 0.0 and fill_side != current_side
        else 0.0
    )
    open_quantity = float(fill_quantity - close_quantity)
    close_fee = float(commission) * close_quantity / fill_quantity
    open_fee = float(commission) - close_fee
    legs: list[TargetFillLeg] = []
    episodes: list[TargetTradeEpisode] = []
    realized = 0.0
    key = (si, sj)
    lots = target_state.lots.setdefault(key, [])
    if close_quantity < current_quantity or close_quantity == 0.0:
        # Check carried detail before changing it. Full closes retain E10's
        # relative dust check on the final closing lot.
        total = float(compensated_sum(lot.quantity for lot in lots))
        if not np.isclose(total, current_quantity, atol=1e-10, rtol=0.0):
            raise AssertionError("target lots do not reconcile to canonical shares")

    if close_quantity > 0.0:
        legs.append(TargetFillLeg("close", current_side, close_quantity))
        full_close = close_quantity == current_quantity
        remaining = close_quantity
        lot_scale = 0.0
        while remaining > 1e-12 or (full_close and lots):
            if not lots:
                raise AssertionError("target lots do not reconcile to canonical shares")
            lot = lots[0]
            lot_scale = max(lot_scale, float(lot.quantity))
            taken = min(float(lot.quantity), remaining)
            if full_close:
                taken = float(lot.quantity)
                if len(lots) == 1:
                    # Full exits consume every lot. Absorb subtraction dust in
                    # the last episode, up to 1e-12 of the largest closing lot.
                    tolerance = 1e-12 * lot_scale
                    if abs(float(lot.quantity) - remaining) > tolerance:
                        raise AssertionError("target lots do not reconcile to canonical shares")
                    taken = max(0.0, remaining)
            entry_fee = (
                float(lot.entry_commission) if full_close
                else float(lot.entry_commission) * taken / float(lot.quantity)
            )
            exit_fee = close_fee * taken / close_quantity
            dividend = float(lot.dividends) if full_close else float(lot.dividends) * taken / float(lot.quantity)
            gross = realized_position_pnl(
                side=lot.side,
                quantity=taken,
                entry_execution_price=lot.execution_price,
                exit_execution_price=execution_price,
                point_value=point_value,
            )
            episode = TargetTradeEpisode(
                strategy_index=si,
                symbol_index=sj,
                side=lot.side,
                quantity=taken,
                entry_execution_price=lot.execution_price,
                exit_execution_price=float(execution_price),
                opened_bar=lot.opened_bar,
                closed_bar=int(bar_index),
                gross_pnl=gross,
                entry_commission=entry_fee,
                exit_commission=exit_fee,
                dividends=dividend,
            )
            episodes.append(episode)
            realized += gross
            remaining -= taken
            if full_close or taken >= float(lot.quantity) - 1e-12:
                lots.pop(0)
            else:
                lots[0] = TargetLot(
                    side=lot.side,
                    quantity=float(lot.quantity) - taken,
                    formula_price=lot.formula_price,
                    execution_price=lot.execution_price,
                    opened_bar=lot.opened_bar,
                    entry_commission=float(lot.entry_commission) - entry_fee,
                    dividends=float(lot.dividends) - dividend,
                )

    remaining_old = float(current_quantity - close_quantity)
    if open_quantity > 0.0:
        legs.append(TargetFillLeg("open", fill_side, open_quantity))
        lots.append(
            TargetLot(
                side=fill_side,
                quantity=open_quantity,
                formula_price=float(formula_price),
                execution_price=float(execution_price),
                opened_bar=int(bar_index),
                entry_commission=open_fee,
            )
        )

    new_quantity = remaining_old + open_quantity
    if new_quantity <= 1e-12:
        state.active[si, sj] = False
        state.shares[si, sj] = 0.0
        state.fill_price[si, sj] = np.nan
        state.fill_price_exec[si, sj] = np.nan
        # a reopened slot starts its since-entry watermarks afresh (TGT-16)
        state.high_since_entry[si, sj] = np.nan
        state.low_since_entry[si, sj] = np.nan
        state.close_high_since_entry[si, sj] = np.nan
        state.close_low_since_entry[si, sj] = np.nan
        target_state.sides[si, sj] = 0
        target_state.lots.pop(key, None)
    else:
        new_side = current_side if remaining_old > 0.0 else fill_side
        if any(lot.side != new_side for lot in lots):
            raise AssertionError("target fill left mixed-side lots")
        total = float(compensated_sum(lot.quantity for lot in lots))
        state.active[si, sj] = True
        # Use the same quantity total as the FIFO price bases. Incremental
        # (old shares + fill) rounding can drift from this compensated sum.
        state.shares[si, sj] = total
        state.fill_price[si, sj] = float(
            compensated_sum(lot.quantity * lot.formula_price for lot in lots) / total
        )
        state.fill_price_exec[si, sj] = float(
            compensated_sum(lot.quantity * lot.execution_price for lot in lots) / total
        )
        target_state.sides[si, sj] = new_side

    principal_delta = trade_principal_cash_delta(
        float(signed_quantity), float(execution_price), float(point_value)
    )
    fee_delta = -float(commission)
    if account_participant:
        state.cash[0] = float(state.cash[0] + principal_delta + fee_delta)
        if state.cash_strat is not None:
            state.cash_strat[si] = float(state.cash_strat[si] + principal_delta + fee_delta)
    target_state.episodes.extend(episodes)
    return TargetFillResult(
        signed_quantity=float(signed_quantity),
        closed_quantity=close_quantity,
        opened_quantity=open_quantity,
        principal_cash_delta=principal_delta,
        commission_cash_delta=fee_delta,
        realized_pnl=realized,
        legs=tuple(legs),
        closed_episodes=tuple(episodes),
    )


__all__ = [
    "TargetFillLeg",
    "TargetFillResult",
    "TargetLot",
    "TargetState",
    "TargetTradeEpisode",
    "apply_target_fill",
    "effective_side",
    "effective_sides",
]
