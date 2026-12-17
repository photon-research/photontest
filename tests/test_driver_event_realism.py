from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.driver_event_realism import (
    event_realism_extra_cost_bps,
    event_realism_fill_block_reason,
    event_realism_matrix_value,
    resolve_event_realism_matrix,
)


def test_resolve_event_realism_matrix_returns_aligned_float_matrix_or_error():
    aligned = np.ones((2, 2), dtype=np.int64)
    matrix, error = resolve_event_realism_matrix(
        {"SpreadBps": aligned},
        "SpreadBps",
        expected_shape=(2, 2),
        required=True,
    )
    assert error is None
    assert matrix is not None
    assert matrix.dtype == np.float64
    assert matrix.tolist() == [[1.0, 1.0], [1.0, 1.0]]

    missing, missing_error = resolve_event_realism_matrix(
        {},
        "HaltState",
        expected_shape=(2, 2),
        required=True,
    )
    assert missing is None
    assert missing_error == "HaltState missing"

    wrong_shape, shape_error = resolve_event_realism_matrix(
        {"SpreadBps": np.ones((1, 2), dtype=np.float64)},
        "SpreadBps",
        expected_shape=(2, 2),
        required=True,
    )
    assert wrong_shape is None
    assert shape_error == "SpreadBps shape (1, 2) != (2, 2)"

    optional, optional_error = resolve_event_realism_matrix(
        {},
        "BorrowFee",
        expected_shape=(2, 2),
        required=False,
    )
    assert optional is None
    assert optional_error is None


def test_event_realism_matrix_value_defaults_missing_and_raises_on_nonfinite_symbol_cell():
    assert (
        event_realism_matrix_value(
            None,
            "SpreadBps",
            bar_index=1,
            symbol_index=0,
            runtime_symbols=["AAA"],
        )
        == 0.0
    )
    assert event_realism_matrix_value(
        np.asarray([[1.0, 2.0]], dtype=np.float64),
        "SpreadBps",
        bar_index=0,
        symbol_index=1,
        runtime_symbols=["AAA", "BBB"],
    ) == pytest.approx(2.0)
    with pytest.raises(
        ValueError,
        match="event_realism requires finite SpreadBps at bar 0 for symbol BBB",
    ):
        event_realism_matrix_value(
            np.asarray([[1.0, np.nan]], dtype=np.float64),
            "SpreadBps",
            bar_index=0,
            symbol_index=1,
            runtime_symbols=["AAA", "BBB"],
        )


def test_event_realism_fill_block_reason_preserves_halt_luld_and_short_order():
    zeros = np.zeros((1, 1), dtype=np.float64)

    assert (
        event_realism_fill_block_reason(
            enabled=False,
            halt_state=np.ones((1, 1), dtype=np.float64),
            luld_state=zeros,
            can_short=zeros,
            ssr_active=zeros,
            bar_index=0,
            symbol_index=0,
            side=-1,
            is_entry=True,
            runtime_symbols=["AAA"],
        )
        is None
    )
    assert (
        event_realism_fill_block_reason(
            enabled=True,
            halt_state=np.ones((1, 1), dtype=np.float64),
            luld_state=zeros,
            can_short=np.ones((1, 1), dtype=np.float64),
            ssr_active=zeros,
            bar_index=0,
            symbol_index=0,
            side=-1,
            is_entry=True,
            runtime_symbols=["AAA"],
        )
        == "halt_state_active"
    )
    assert (
        event_realism_fill_block_reason(
            enabled=True,
            halt_state=zeros,
            luld_state=np.ones((1, 1), dtype=np.float64),
            can_short=np.ones((1, 1), dtype=np.float64),
            ssr_active=zeros,
            bar_index=0,
            symbol_index=0,
            side=-1,
            is_entry=True,
            runtime_symbols=["AAA"],
        )
        == "luld_state_active"
    )
    assert (
        event_realism_fill_block_reason(
            enabled=True,
            halt_state=zeros,
            luld_state=zeros,
            can_short=zeros,
            ssr_active=np.ones((1, 1), dtype=np.float64),
            bar_index=0,
            symbol_index=0,
            side=-1,
            is_entry=True,
            runtime_symbols=["AAA"],
        )
        == "cannot_short"
    )
    assert (
        event_realism_fill_block_reason(
            enabled=True,
            halt_state=zeros,
            luld_state=zeros,
            can_short=np.ones((1, 1), dtype=np.float64),
            ssr_active=np.ones((1, 1), dtype=np.float64),
            bar_index=0,
            symbol_index=0,
            side=-1,
            is_entry=True,
            runtime_symbols=["AAA"],
        )
        == "ssr_active"
    )


def test_event_realism_extra_cost_bps_adds_spread_participation_and_short_borrow_fee():
    cost = event_realism_extra_cost_bps(
        enabled=True,
        spread_bps=np.asarray([[40.0]], dtype=np.float64),
        borrow_fee=np.asarray([[15.0]], dtype=np.float64),
        volume_matrix=np.asarray([[10_000.0]], dtype=np.float64),
        bar_index=0,
        symbol_index=0,
        side=-1,
        is_entry=True,
        shares_context=10.0,
        spread_slippage_factor=0.5,
        participation_bps=50.0,
        runtime_symbols=["AAA"],
    )
    assert cost == pytest.approx(20.05 + 15.0)

    assert (
        event_realism_extra_cost_bps(
            enabled=False,
            spread_bps=np.asarray([[40.0]], dtype=np.float64),
            borrow_fee=np.asarray([[15.0]], dtype=np.float64),
            volume_matrix=np.asarray([[0.0]], dtype=np.float64),
            bar_index=0,
            symbol_index=0,
            side=-1,
            is_entry=True,
            shares_context=10.0,
            spread_slippage_factor=0.5,
            participation_bps=50.0,
            runtime_symbols=["AAA"],
        )
        == 0.0
    )

    # EVT-1: zero volume adds no participation cost (it raised); the fill block keeps
    # gated fills off such a bar, see the block-reason test below
    assert (
        event_realism_extra_cost_bps(
            enabled=True,
            spread_bps=np.asarray([[0.0]], dtype=np.float64),
            borrow_fee=np.asarray([[0.0]], dtype=np.float64),
            volume_matrix=np.asarray([[0.0]], dtype=np.float64),
            bar_index=0,
            symbol_index=0,
            side=1,
            is_entry=True,
            shares_context=10.0,
            spread_slippage_factor=0.0,
            participation_bps=50.0,
            runtime_symbols=["AAA"],
        )
        == 0.0
    )


@pytest.mark.parametrize("volume", [0.0, np.nan])
def test_event_realism_zero_volume_blocks_fills_only_with_participation_cost(volume):
    # EVT-1: with the participation cost on, a zero or NaN volume bar blocks the fill
    kwargs = dict(
        enabled=True,
        halt_state=np.zeros((1, 1)),
        luld_state=np.zeros((1, 1)),
        can_short=None,
        ssr_active=None,
        bar_index=0,
        symbol_index=0,
        side=1,
        is_entry=True,
        runtime_symbols=["AAA"],
        volume_matrix=np.asarray([[volume]], dtype=np.float64),
    )
    assert event_realism_fill_block_reason(**kwargs, participation_bps=25.0) == "zero_volume"
    assert event_realism_fill_block_reason(**kwargs, participation_bps=0.0) is None
