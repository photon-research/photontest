from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.driver_accounting import equity_at_px
from photontest.engine.driver import init_state
from photontest.engine.target_execution import scaled_target_increase
from photontest.engine.target_state import (
    TargetState,
    apply_target_fill,
    effective_sides,
)


class _State:
    def __init__(self, *, cash: float = 1_000.0) -> None:
        self.active = np.zeros((1, 1), dtype=np.bool_)
        self.shares = np.zeros((1, 1), dtype=np.float64)
        self.fill_price = np.full((1, 1), np.nan, dtype=np.float64)
        self.fill_price_exec = np.full((1, 1), np.nan, dtype=np.float64)
        self.high_since_entry = np.full((1, 1), np.nan, dtype=np.float64)
        self.low_since_entry = np.full((1, 1), np.nan, dtype=np.float64)
        self.close_high_since_entry = np.full((1, 1), np.nan, dtype=np.float64)
        self.close_low_since_entry = np.full((1, 1), np.nan, dtype=np.float64)
        self.cash = np.asarray([cash], dtype=np.float64)
        self.cash_strat = None
        self.target_state = TargetState.allocate(
            strategy_mask=np.asarray([True]), n_symbols=1
        )


class _Portfolio:
    def __init__(self, modes: list[str]) -> None:
        self.strategies = [type("Strategy", (), {"position_mode": mode})() for mode in modes]
        self.matrices = {"C": np.ones((2, 1), dtype=np.float64)}
        self.initial_capital = 1_000.0
        self.category_values_packed = None
        self.category_matrix_ids = None


def _fill(
    state: _State,
    quantity: float,
    price: float,
    *,
    fee: float = 0.0,
    point_value: float = 1.0,
):
    return apply_target_fill(
        state,
        strategy_index=0,
        symbol_index=0,
        signed_quantity=quantity,
        formula_price=price,
        execution_price=price,
        commission=fee,
        point_value=point_value,
        bar_index=1,
    )


def test_target_state_keeps_quantity_canonical_in_simulation_state() -> None:
    state = _State()
    assert not hasattr(state.target_state, "shares")
    assert not hasattr(state.target_state, "quantity")

    result = _fill(state, 2.0, 100.0)

    assert result.opened_quantity == 2.0
    assert state.shares[0, 0] == 2.0
    assert state.target_state.sides[0, 0] == 1
    assert state.cash[0] == 800.0
    assert equity_at_px(
        state,
        px=np.asarray([100.0]),
        sides=effective_sides(np.asarray([1]), state),
    ) == 1_000.0


def test_flat_target_slot_clears_since_entry_watermarks() -> None:
    # TGT-16: a slot that goes flat must not hand its watermarks to the next position.
    state = _State()
    _fill(state, 2.0, 100.0)
    for name in ("high_since_entry", "low_since_entry", "close_high_since_entry", "close_low_since_entry"):
        getattr(state, name)[0, 0] = 105.0

    _fill(state, -2.0, 101.0)

    assert not state.active[0, 0]
    for name in ("high_since_entry", "low_since_entry", "close_high_since_entry", "close_low_since_entry"):
        assert np.isnan(getattr(state, name)[0, 0]), name


def test_driver_allocates_target_state_only_when_a_target_strategy_exists() -> None:
    ordinary = init_state(_Portfolio(["orders"]))
    assert ordinary.target_state is None

    mixed = init_state(_Portfolio(["orders", "target"]))
    assert mixed.target_state is not None
    assert mixed.target_state.strategy_mask.tolist() == [False, True]
    assert effective_sides(np.asarray([-1, 1]), mixed).tolist() == [[-1], [0]]


def test_separate_accounts_start_at_their_strategy_capitals() -> None:
    # CASH-11: init_state no longer splits the capital evenly over every strategy
    portfolio = _Portfolio(["orders", "orders", "orders"])
    for strategy, allocation, tracker in zip(portfolio.strategies, (0.7, 0.3, 0.0), (False, False, True)):
        strategy.allocation = allocation
        strategy.is_tracker = tracker
    state = init_state(portfolio, shared_cash=False)
    assert state.cash_strat.tolist() == [700.0, 300.0, 500.0]


def test_add_blends_basis_and_partial_reduction_realizes_pnl_fifo() -> None:
    state = _State()
    _fill(state, 2.0, 100.0, fee=2.0)
    _fill(state, 2.0, 120.0, fee=2.0)

    assert state.shares[0, 0] == 4.0
    assert state.fill_price_exec[0, 0] == 110.0

    result = _fill(state, -3.0, 130.0, fee=3.0)

    assert result.closed_quantity == 3.0
    assert result.opened_quantity == 0.0
    assert result.realized_pnl == 70.0
    assert state.shares[0, 0] == 1.0
    assert state.fill_price_exec[0, 0] == 120.0
    assert len(result.closed_episodes) == 2
    assert sum(e.quantity for e in result.closed_episodes) == 3.0


@pytest.mark.parametrize(
    ("first", "reversal", "expected_side"),
    [(2.0, -5.0, -1), (-2.0, 5.0, 1)],
)
def test_reversal_closes_old_side_before_opening_new_side(
    first: float, reversal: float, expected_side: int
) -> None:
    state = _State()
    _fill(state, first, 100.0)
    result = _fill(state, reversal, 110.0)

    assert result.closed_quantity == 2.0
    assert result.opened_quantity == 3.0
    assert [leg.action for leg in result.legs] == ["close", "open"]
    assert state.shares[0, 0] == 3.0
    assert state.target_state.sides[0, 0] == expected_side
    assert state.fill_price_exec[0, 0] == 110.0


def test_partial_reversal_fill_stops_at_flat_until_more_is_filled() -> None:
    state = _State()
    _fill(state, 4.0, 100.0)

    flatten = _fill(state, -4.0, 90.0)
    assert flatten.closed_quantity == 4.0
    assert flatten.opened_quantity == 0.0
    assert not state.active[0, 0]
    assert state.target_state.sides[0, 0] == 0
    assert np.isnan(state.fill_price_exec[0, 0])

    _fill(state, -1.0, 89.0)
    assert state.active[0, 0]
    assert state.target_state.sides[0, 0] == -1


def test_point_value_fees_cash_and_marked_equity_reconcile() -> None:
    state = _State(cash=10_000.0)
    opened = _fill(state, 2.0, 100.0, fee=4.0, point_value=10.0)
    closed = _fill(state, -2.0, 105.0, fee=4.0, point_value=10.0)

    assert opened.cash_delta == -2_004.0
    assert closed.cash_delta == 2_096.0
    assert closed.realized_pnl == 100.0
    assert state.cash[0] == 10_092.0
    assert not state.active[0, 0]


def test_non_target_slot_is_rejected() -> None:
    state = _State()
    state.target_state = TargetState.allocate(
        strategy_mask=np.asarray([False]), n_symbols=1
    )
    with pytest.raises(ValueError, match="not a target strategy"):
        _fill(state, 1.0, 100.0)


@pytest.mark.parametrize("cash_buckets", [False, True])
def test_analytic_target_fill_reuses_lots_without_mutating_account(cash_buckets):
    state = _State()
    if cash_buckets:
        state.cash_strat = np.array([1000.])
    def fill(quantity, price):
        return apply_target_fill(
            state, strategy_index=0, symbol_index=0,
            signed_quantity=quantity, formula_price=price, execution_price=price,
            commission=1., account_participant=False,
        )
    fill(2., 100.)
    trimmed = fill(-1., 110.)
    assert trimmed.realized_pnl == 10.
    assert trimmed.closed_episodes[0].net_pnl == 8.5
    reversed_fill = fill(-2., 120.)
    assert reversed_fill.realized_pnl == 20.
    assert state.shares[0, 0] == 1.
    assert state.target_state.side(0, 0) == -1
    assert state.cash[0] == 1000.
    if cash_buckets:
        assert state.cash_strat[0] == 1000.


def test_full_close_consumes_lot_dust_before_a_reversal() -> None:
    """A fill that closes the whole position closes every lot: float dust in the lots (a
    7e-15 lot beside the position) raised "target fill left mixed-side lots" on a reversal."""
    state = _State(cash=10_000.0)
    _fill(state, 10.0 - 7.105427357601002e-15, 100.0)
    _fill(state, 7.105427357601002e-15, 100.0)
    assert state.shares[0, 0] == 10.0
    assert len(state.target_state.lots[(0, 0)]) == 2
    result = _fill(state, -30.0, 100.0)
    assert result.closed_quantity == 10.0 and result.opened_quantity == 20.0
    assert state.shares[0, 0] == 20.0 and state.target_state.sides[0, 0] == -1
    assert [lot.quantity for lot in state.target_state.lots[(0, 0)]] == [20.0]


@pytest.mark.parametrize("side", [1, -1])
def test_fractional_scaled_increase_then_full_exit_absorbs_fifo_dust(side) -> None:
    # Sequential subtraction leaves a tiny remainder after the last lot.
    state = _State(cash=100_000.0)
    first = 15585.37
    increase = scaled_target_increase(side * first, side * 1754.78, 0.5, 1e-8)
    assert abs(increase) == 877.39
    _fill(state, side * first, 0.25, fee=2.0)
    _fill(state, increase, 0.50, fee=1.0)
    quantity = float(state.shares[0, 0])
    assert quantity == 16462.760000000002
    assert (quantity - first) - abs(increase) > 0

    result = _fill(state, -side * quantity, 0.75, fee=3.0)

    assert state.shares[0, 0] == 0.0
    assert not state.active[0, 0]
    assert state.target_state.side(0, 0) == 0
    assert state.target_state.lots == {}
    assert result.closed_quantity == quantity
    assert result.opened_quantity == 0.0
    assert len(result.closed_episodes) == 2
    assert sum(e.quantity for e in result.closed_episodes) == quantity
    assert sum(e.entry_commission for e in result.closed_episodes) == 3.0
    assert sum(e.exit_commission for e in result.closed_episodes) == pytest.approx(3.0)
    assert state.cash[0] - 100_000.0 == pytest.approx(
        sum(e.net_pnl for e in result.closed_episodes), abs=1e-10
    )


@pytest.mark.parametrize("quantity", [1e-4, 1.0, 1e6])
@pytest.mark.parametrize("relative_mismatch", [-2e-12, 2e-12])
def test_full_exit_rejects_real_fifo_quantity_mismatch(quantity, relative_mismatch) -> None:
    from dataclasses import replace

    state = _State()
    _fill(state, quantity, 100.0)
    lot = state.target_state.lots[(0, 0)][0]
    state.target_state.lots[(0, 0)][0] = replace(
        lot, quantity=quantity * (1.0 + relative_mismatch)
    )

    with pytest.raises(AssertionError, match="target lots do not reconcile"):
        _fill(state, -quantity, 110.0)


@pytest.mark.parametrize("quantity", [1e-4, 1.0, 1e6])
@pytest.mark.parametrize("relative_dust", [-5e-13, 5e-13])
def test_full_exit_absorbs_relative_lot_dust_and_all_entry_fees(quantity, relative_dust) -> None:
    from dataclasses import replace

    state = _State()
    _fill(state, quantity, 100.0, fee=1.0)
    lot = state.target_state.lots[(0, 0)][0]
    state.target_state.lots[(0, 0)][0] = replace(
        lot, quantity=quantity * (1.0 + relative_dust)
    )

    result = _fill(state, -quantity, 110.0, fee=2.0)

    assert state.shares[0, 0] == 0.0
    assert state.target_state.lots == {}
    episode, = result.closed_episodes
    assert episode.quantity == quantity
    assert episode.entry_commission == 1.0
    assert episode.exit_commission == 2.0
    assert episode.gross_pnl == quantity * 10.0
