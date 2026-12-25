"""Three fractional lots reconcile through increases, reductions, and reversals."""
from dataclasses import replace

import pytest

from photontest.target_planning import compensated_sum
from tests.target_lot_invariant import assert_target_lots_reconcile
from tests.test_target_state_accounting import _State, _fill


@pytest.mark.parametrize("side", [1., -1.])
@pytest.mark.parametrize("quantities", [
    (14283.80, 3226.40, 3341.49),
    (15004.65, 2996.16, 1499.19),
])
def test_increases_reductions_and_reversal_keep_exact_fifo_quantity(side, quantities):
    assert (quantities[0] + quantities[1]) + quantities[2] != compensated_sum(quantities)
    state = _State(cash=100_000.)

    def fill(q):
        _fill(state, q, .25, fee=.1)
        assert_target_lots_reconcile(state)
        return float(state.shares[0, 0])

    for q in quantities:
        quantity = fill(side * q)
    assert quantity == compensated_sum(quantities)
    # Cut through the first lot, then close/reverse the complete remainder.
    quantity = fill(-side * (quantities[0] + quantities[1] / 2.))
    assert fill(-side * (quantity + 17.25)) == 17.25
    assert fill(side * 17.25) == 0.


def test_increase_rejects_carried_quantity_corruption():
    state = _State()
    _fill(state, 10., 1.)
    lot = state.target_state.lots[(0, 0)][0]
    state.target_state.lots[(0, 0)][0] = replace(lot, quantity=9.)
    with pytest.raises(AssertionError, match="target lots do not reconcile"):
        _fill(state, 1., 1.)
