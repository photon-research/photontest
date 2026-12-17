"""Test-only probe for the first fill that separates FIFO detail from shares."""
from contextlib import contextmanager
from dataclasses import asdict
from unittest.mock import patch

from photontest.engine import driver, target_state
from photontest.target_planning import compensated_sum


def assert_target_lots_reconcile(state):
    for si in range(state.shares.shape[0]):
        if not state.target_state.is_target_strategy(si):
            continue
        for j in range(state.shares.shape[1]):
            lots = state.target_state.lots.get((si, j), ())
            total = compensated_sum(lot.quantity for lot in lots)
            quantity = float(state.shares[si, j])
            assert total == quantity, (si, j, total, quantity, total - quantity)


@contextmanager
def target_fill_invariant(sink=None):
    original = target_state.apply_target_fill
    counts = {"fills_checked": 0}

    def checked(state, **kwargs):
        key = (kwargs["strategy_index"], kwargs["symbol_index"])
        before = [asdict(lot) for lot in state.target_state.lots.get(key, ())]
        shares = float(state.shares[key])
        try:
            result = original(state, **kwargs)
            assert_target_lots_reconcile(state)
            counts["fills_checked"] += 1
        except AssertionError as exc:
            if sink is not None:
                sink({"fill": kwargs, "before_shares": shares, "before_lots": before,
                      "after_shares": float(state.shares[key]),
                      "after_lots": [asdict(lot) for lot in state.target_state.lots.get(key, ())],
                      "error": str(exc)})
            raise
        return result

    with patch.object(driver, "apply_target_fill", checked), patch.object(
        target_state, "apply_target_fill", checked
    ):
        yield counts
