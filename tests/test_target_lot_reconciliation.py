"""Three fractional lots reconcile through increases, reductions, and reversals."""
from collections import namedtuple
from dataclasses import replace

import numpy as np
import pytest

from photontest.engine.core import kernel, layout as L
from photontest.target_planning import compensated_sum
from tests.target_lot_invariant import assert_target_lots_reconcile
from tests.test_target_state_accounting import _State, _fill


_CorePosition = namedtuple("CorePosition", "I F LOT AI TE A SF PI SYM_INCOME")
# The ProgramStruct fields _tgt_fill reads (PNL/TRK gate the compiled P&L attribution).
_CoreProgram = namedtuple("CoreProgram", "PV SHARED PNL TRK PV_BY_SYMBOL", defaults=(False, np.zeros(1, np.bool_), None))
_CoreWorkspace = namedtuple("CoreWorkspace", "tg_tfr")


def _core_position():
    state = _CorePosition(
        np.zeros((L.NI, 1, 1), dtype=np.int64),
        np.zeros((L.NF, 1, 1)), np.zeros((16, L.NLT)),
        np.zeros(L.NAI, dtype=np.int64), np.zeros((16, L.NEP)),
        np.zeros(L.NA), np.zeros((L.NSF, 1)), np.zeros((1, 2)), np.zeros(1),
    )
    for plane in (L.I_LOT_SEQ, L.I_LOT_HEAD, L.I_LOT_TAIL):
        state.I[plane] = -1
    state.AI[L.AI_LOT_FREE] = -1
    state.A[L.A_CASH] = 100_000.
    return state


def _core_lots(state):
    k = state.I[L.I_LOT_HEAD, 0, 0]
    lots = []
    while k >= 0:
        lots.append(state.LOT[k, L.LT_Q])
        k = int(state.LOT[k, L.LT_NEXT])
    return lots


@pytest.mark.parametrize("mode", ["loop", "core"])
@pytest.mark.parametrize("side", [1., -1.])
@pytest.mark.parametrize("quantities", [
    (14283.80, 3226.40, 3341.49),
    (15004.65, 2996.16, 1499.19),
])
def test_increases_reductions_and_reversal_keep_exact_fifo_quantity(mode, side, quantities):
    assert (quantities[0] + quantities[1]) + quantities[2] != compensated_sum(quantities)
    state = _State(cash=100_000.) if mode == "loop" else _core_position()
    workspace = _CoreWorkspace(np.zeros(5))

    def fill(q):
        if mode == "loop":
            _fill(state, q, .25, fee=.1)
            assert_target_lots_reconcile(state)
            return float(state.shares[0, 0])
        assert kernel._tgt_fill(_CoreProgram(1., True), state, workspace, 1, 0, 0,
                                q, .25, .25, .1, True)
        quantity = state.F[L.F_SHARES, 0, 0]
        assert compensated_sum(_core_lots(state)) == quantity
        return quantity

    for q in quantities:
        quantity = fill(side * q)
    assert quantity == compensated_sum(quantities)
    # Cut through the first lot, then close/reverse the complete remainder.
    quantity = fill(-side * (quantities[0] + quantities[1] / 2.))
    assert fill(-side * (quantity + 17.25)) == 17.25
    assert fill(side * 17.25) == 0.


@pytest.mark.parametrize("mode", ["loop", "core"])
def test_increase_rejects_carried_quantity_corruption(mode):
    if mode == "loop":
        state = _State()
        _fill(state, 10., 1.)
        lot = state.target_state.lots[(0, 0)][0]
        state.target_state.lots[(0, 0)][0] = replace(lot, quantity=9.)
        with pytest.raises(AssertionError, match="target lots do not reconcile"):
            _fill(state, 1., 1.)
    else:
        state = _core_position()
        workspace = _CoreWorkspace(np.zeros(5))
        program = _CoreProgram(1., True)
        assert kernel._tgt_fill(program, state, workspace, 1, 0, 0, 10., 1., 1., 0., True)
        state.LOT[0, L.LT_Q] = 9.
        assert not kernel._tgt_fill(program, state, workspace, 2, 0, 0, 1., 1., 1., 0., True)
        assert state.AI[L.AI_STATUS_DETAIL] == L.U_TARGET_LOTS
