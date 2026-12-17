"""3.8: OrderSum/PositionSum value-aggregate honest-reject (I3).

PositionSum(expr) and OrderSum(expr) are supported in allocator/setup-skip runtime fallback
contexts via callbacks.
The gap closed here: an OrderSum/PositionSum *value aggregate* (e.g. `Shares*Price`) must NOT
silently collapse to a count. Count forms (`OrderSum(1)`) keep working. Review P1-1
(CMP-01): filter and symbol forms (`OrderSum(side<0, symbol)`) raise outside allocator
fields too, since only the total count exists there.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import _rewrite_portfolio_intrinsics, compile_portfolio
from photontest.expr_parser import parse_expression


def _rw(src: str, *, preserve: bool):
    return _rewrite_portfolio_intrinsics(parse_expression(src), preserve_aggregate_funcs=preserve)


# --- count / filter forms keep working (no raise) ------------------------------------------------
def test_ordersum_count_form_collapses_to_pendingcount():
    out = _rw("OrderSum(1)", preserve=False)
    # rewrites to the PendingCount variable; just assert it does not raise and produced a node
    assert out is not None


def test_ordersum_filter_form_is_rejected_outside_allocator_fields():
    with pytest.raises(ValueError, match="OrderSum filter and symbol arguments"):
        _rw("OrderSum(side < 0, symbol)", preserve=False)
    assert _rw("OrderSum(side < 0, symbol)", preserve=True) is not None


def test_positionsum_count_form_kept_and_filter_form_rejected():
    assert _rw("PositionSum(1)", preserve=False) is not None
    with pytest.raises(ValueError, match="PositionSum filter and symbol arguments"):
        _rw("PositionSum(side < 0, symbol)", preserve=False)


# --- value aggregates are rejected (not silently counted) ----------------------------------------
def test_ordersum_value_aggregate_raises():
    with pytest.raises(ValueError, match="OrderSum"):
        _rw("OrderSum(Shares)", preserve=False)
    with pytest.raises(ValueError, match="OrderSum"):
        _rw("OrderSum(C * 2)", preserve=False)


def test_ordersum_value_aggregate_preserved_in_allocator_context():
    # preserve=True keeps OrderSum(expr) for the runtime callback; preserve=False still rejects.
    out = _rw("OrderSum(C * 2)", preserve=True)
    assert out is not None


def test_positionsum_value_aggregate_rejected_in_unsupported_context():
    # preserve=False is the non-allocator collapse path: a value aggregate must raise, not count.
    with pytest.raises(ValueError, match="PositionSum"):
        _rw("PositionSum(C * 2)", preserve=False)


def test_positionsum_value_aggregate_preserved_in_allocator_context():
    # preserve=True keeps PositionSum(expr) for the runtime callback — must NOT raise.
    out = _rw("PositionSum(C * 2)", preserve=True)
    assert out is not None


# --- end-to-end: value aggregates work only in runtime setup_skip fallback ------------------------
def test_positionsum_expr_still_compiles_in_setup_skip():
    d, n = 1, 2
    mats = {
        "C": np.ones((d, n), dtype=np.float64),
        "is_in_universe": np.ones((d, n), dtype=bool),
    }

    class _S:
        name = "s"; side = "long"; max_positions = 5
        qty_type = "shares"; quantity = 1.0
        entry_setup = "C > 0"; setup_score = "1"
        setup_skip = "PositionSum(position_shares * (C > fill_price)) > 0"
        entry_limit = None; entry_stop = None; exit_rule = "0"

    # Should compile without error (PositionSum(expr) is preserved for the runtime callback).
    compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)


def test_ordersum_value_aggregate_compiles_in_setup_skip_runtime_context():
    d, n = 1, 2
    mats = {
        "C": np.ones((d, n), dtype=np.float64),
        "is_in_universe": np.ones((d, n), dtype=bool),
    }

    class _S:
        name = "s"; side = "long"; max_positions = 5
        qty_type = "shares"; quantity = 1.0
        entry_setup = "C > 0"; setup_score = "1"
        setup_skip = "OrderSum(side * fillfraction) > 0"
        entry_limit = None; entry_stop = None; exit_rule = "0"

    compile_portfolio([_S()], mats, options={}, initial_capital=1000.0)
