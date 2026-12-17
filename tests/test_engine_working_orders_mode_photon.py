from __future__ import annotations

import numpy as np
import pytest
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.timeframe import daily_bars


def test_working_orders_mode_creation_time_counts_pending_against_capacity():
    d, n = 2, 2
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.ones((d, n), dtype=bool)
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"working_orders_mode": "creation_time", "entry_order_days": 999999})
    assert len(st.trades[0]) == 0
    assert int(np.count_nonzero(st.active)) == 0
    assert int(np.count_nonzero(st.pend_entry)) == 1


def test_creation_time_allocator_trace_records_pending_order_identity():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(
        p,
        selector_mode="realtest",
        options={
            "working_orders_mode": "creation_time",
            "entry_order_days": 999999,
            "trace_strategies": ["s"],
            "slippage_bps": 1000.0,
        },
    )

    bar1_allocation = next(
        rec
        for rec in st.allocator_trace
        if rec.get("event_type") == "allocation" and rec.get("strategy") == "s" and int(rec.get("bar", -1)) == 1
    )
    pending = bar1_allocation["pending_orders"][0]
    assert pending["symbol"] == "SYM0"
    assert pending["pending_limit_price"] == 9.5
    assert pending["pending_entry_order_type"] == "limit"
    assert pending["pending_raw_entry_price"] == 9.5
    assert np.isclose(pending["pending_entry_pricein_basis"], 10.45)
    assert np.isclose(pending["pending_entry_slippage_delta"], 0.95)
    assert np.isclose(pending["pending_entry_slippage_bps"], 1000.0)
    assert pending["pending_creation_priority"] == 0
    assert pending["pending_created_bar_index"] == 0
    assert pending["pending_creation_sequence"] == 0


def test_creation_time_fill_trace_records_scheduled_materialized_attempt_index():
    d, n = 2, 2
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 2
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(
        p,
        selector_mode="realtest",
        options={
            "working_orders_mode": "creation_time",
            "entry_order_days": 999999,
            "trace_strategies": ["s"],
            "use_prev_bar_for_entries": False,
        },
    )

    fill_events = [
        rec
        for rec in st.allocator_trace
        if rec.get("event_type") == "fill" and rec.get("outcome") == "pending_order_created"
    ]
    assert [event["materialized_attempt_index_strategy"] for event in fill_events] == [1, 2]
    assert [event["materialized_attempt_index_bar"] for event in fill_events] == [1, 2]
    assert [event["scheduled_creation_priority"] for event in fill_events] == [0, 1]
    assert [event["scheduled_order_type"] for event in fill_events] == ["limit", "limit"]
    assert [event["scheduled_raw_order_price"] for event in fill_events] == [9.5, 9.5]
    assert [event["source_setup_bar_index"] for event in fill_events] == [0, 0]
    assert [event["setup_bar_index"] for event in fill_events] == [0, 0]
    assert [event["fill_evaluation_bar_index"] for event in fill_events] == [0, 0]
    assert all("source_setup_date_key" in event for event in fill_events)
    assert all("setup_date_key" in event for event in fill_events)
    assert all("fill_evaluation_date_key" in event for event in fill_events)


def test_shifted_source_order_can_materialize_when_fill_bar_universe_false():
    d, n = 2, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.array([[10.0], [9.0]], dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.array([[True], [False]], dtype=bool)
    universe = np.array([[True], [False]], dtype=bool)
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": universe, "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": True}, initial_capital=100.0)
    st = run_simulation(
        p,
        selector_mode="realtest",
        options={
            "working_orders_mode": "creation_time",
            "trace_strategies": ["s"],
        },
    )

    bar1 = next(
        rec
        for rec in st.allocator_trace
        if rec.get("event_type") == "allocation" and rec.get("strategy") == "s" and int(rec.get("bar", -1)) == 1
    )
    candidate = bar1["candidates"][0]
    assert candidate["source_setup_bar_index"] == 0
    assert candidate["scheduled"] is True
    assert candidate["reason"] == "scheduled"
    fill = next(
        rec
        for rec in st.allocator_trace
        if rec.get("event_type") == "fill" and rec.get("strategy") == "s" and rec.get("symbol") == "SYM0"
    )
    assert fill["outcome"] == "filled"
    assert fill["source_setup_bar_index"] == 0


def test_creation_time_allocator_trace_records_expired_pending_order_identity():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(
        p,
        selector_mode="realtest",
        options={
            "working_orders_mode": "creation_time",
            "entry_order_days": 2,
            "trace_strategies": ["s"],
            "slippage_bps": 1000.0,
        },
    )

    expiration = next(rec for rec in st.allocator_trace if rec.get("event_type") == "pending_expiration")
    expired = expiration["expired_pending_orders"][0]
    assert expiration["bar"] == 1
    assert expiration["phase"] == "end_of_bar"
    assert expired["symbol"] == "SYM0"
    assert expired["pending_limit_price"] == 9.5
    assert expired["pending_entry_order_type"] == "limit"
    assert expired["pending_raw_entry_price"] == 9.5
    assert np.isclose(expired["pending_entry_pricein_basis"], 10.45)
    assert np.isclose(expired["pending_entry_slippage_delta"], 0.95)
    assert np.isclose(expired["pending_entry_slippage_bps"], 1000.0)
    assert expired["pending_age"] == 2
    assert expired["pending_creation_priority"] == 0
    assert expired["pending_created_bar_index"] == 0
    assert expired["pending_creation_sequence"] == 0
    assert bool(st.pend_entry[0, 0]) is False


def test_creation_time_realtest_price_round_field_rounds_limit_and_trade_fill():
    d, n = 2, 1
    o = np.array([[40.00], [40.02]], dtype=np.float64)
    h = np.array([[40.00], [40.40]], dtype=np.float64)
    l = np.array([[39.90], [39.25]], dtype=np.float64)
    c = np.array([[40.00], [40.04]], dtype=np.float64)
    entry = np.array([[True], [False]], dtype=bool)
    tick = np.full((d, n), 0.01, dtype=np.float64)
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "binance_tick_size": tick,
    }

    class _S:
        name = "ShortLimit"
        side = "short"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "40.4007"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": True}, initial_capital=100.0)
    common_options = {
        "working_orders_mode": "creation_time",
        "trace_strategies": ["ShortLimit"],
        "slippage_bps": 25.0,
    }

    unrounded = run_simulation(p, selector_mode="realtest", options=common_options)
    assert len(unrounded.trades[0]) == 0
    assert int(np.count_nonzero(unrounded.active)) == 0

    rounded = run_simulation(
        p,
        selector_mode="realtest",
        options={**common_options, "rt_price_round_field": "binance_tick_size"},
    )
    assert int(np.count_nonzero(rounded.active)) == 1
    assert np.isclose(float(rounded.fill_price_exec[0, 0]), 40.30)
    fill = next(
        rec
        for rec in rounded.allocator_trace
        if rec.get("event_type") == "fill" and rec.get("strategy") == "ShortLimit"
    )
    assert fill["outcome"] == "filled"
    assert fill["scheduled_raw_order_price"] == 40.4007
    assert fill["scheduled_limit_price"] == 40.40
    assert fill["exec_price"] == 4030 * 0.01
    assert fill["rt_price_round_field"] == "binance_tick_size"
    assert fill["rt_price_round_step"] == 0.01


def test_creation_time_missing_price_round_metadata_does_not_infer_source_decimals():
    d, n = 2, 1
    o = np.array([[40.00], [40.02]], dtype=np.float64)
    h = np.array([[40.00], [40.40]], dtype=np.float64)
    l = np.array([[39.90], [39.25]], dtype=np.float64)
    c = np.array([[40.00], [40.04]], dtype=np.float64)
    entry = np.array([[True], [False]], dtype=bool)
    tick = np.full((d, n), np.nan, dtype=np.float64)
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
        "binance_tick_size": tick,
    }

    class _S:
        name = "ShortLimit"
        side = "short"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "40.4007"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": True}, initial_capital=100.0)
    common_options = {
        "working_orders_mode": "creation_time",
        "trace_strategies": ["ShortLimit"],
        "slippage_bps": 25.0,
        "rt_price_round_field": "binance_tick_size",
    }

    missing_field = run_simulation(p, selector_mode="realtest", options=common_options)
    assert len(missing_field.trades[0]) == 0

    with pytest.raises(ValueError, match="rt_price_round_missing_field_fallback.*removed"):
        run_simulation(
            p,
            selector_mode="realtest",
            options={**common_options, "rt_price_round_missing_field_fallback": "price_decimals"},
        )



def test_entry_order_calendar_days_expires_pending_by_calendar_bars():
    assert daily_bars(1, timeframe="1h", market="equity") == 7
    d, n = 8, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options={"timeframe": "1h", "entry_order_calendar_days": 1})
    assert len(st.trades[0]) == 0
    assert bool(st.active[0, 0]) is False
    assert bool(st.pend_entry[0, 0]) is False
    assert int(st.pend_entry_age[0, 0]) == 0








def test_creation_time_trace_event_order_and_pending_expiration_contract():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    state = run_simulation(
        p,
        selector_mode="realtest",
        options={
            "working_orders_mode": "creation_time",
            "entry_order_days": 2,
            "trace_strategies": ["s"],
        },
    )
    records = [rec for rec in state.allocator_trace if rec.get("strategy") == "s"]
    allocation_idx = next(
        idx
        for idx, rec in enumerate(records)
        if rec.get("event_type") == "allocation" and int(rec.get("bar", -1)) == 0
    )
    fill_idx = next(
        idx
        for idx, rec in enumerate(records)
        if rec.get("event_type") == "fill"
        and int(rec.get("bar", -1)) == 0
        and rec.get("outcome") == "pending_order_created"
    )
    expiration_idx = next(
        idx
        for idx, rec in enumerate(records)
        if rec.get("event_type") == "pending_expiration" and int(rec.get("bar", -1)) == 1
    )
    assert allocation_idx < fill_idx < expiration_idx
    expiration = records[expiration_idx]
    assert expiration["phase"] == "end_of_bar"
    assert "expired_pending_orders" in expiration
    expired = expiration["expired_pending_orders"][0]
    for key in ("pending_creation_priority", "pending_created_bar_index", "pending_entry_order_type"):
        assert key in expired


def test_trace_date_keys_fallback_to_none_when_bar_dates_missing():
    d, n = 2, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    p.symbols = ["A"]
    p.bar_dates = []
    state = run_simulation(
        p,
        selector_mode="realtest",
        options={
            "working_orders_mode": "creation_time",
            "trace_strategies": ["s"],
        },
    )
    allocation = next(rec for rec in state.allocator_trace if rec.get("event_type") == "allocation")
    assert allocation["bar_date_key"] is None
    assert allocation["source_setup_date_key"] is None
    fill = next(rec for rec in state.allocator_trace if rec.get("event_type") == "fill")
    assert fill["bar_date_key"] is None


def test_pending_expiration_trace_handles_non_sized_bar_dates():
    d, n = 3, 1
    o = np.full((d, n), 10.0, dtype=np.float64)
    h = np.full((d, n), 10.0, dtype=np.float64)
    l = np.full((d, n), 10.0, dtype=np.float64)
    c = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": l, "C": c, "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = "9.5"
        entry_stop = None
        exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0)
    p.symbols = ["A"]
    p.bar_dates = iter(["2024-01-01", "2024-01-02", "2024-01-03"])
    state = run_simulation(
        p,
        selector_mode="realtest",
        options={
            "working_orders_mode": "creation_time",
            "entry_order_days": 2,
            "trace_strategies": ["s"],
        },
    )
    pending_expiration = next(rec for rec in state.allocator_trace if rec.get("event_type") == "pending_expiration")
    expired = pending_expiration["expired_pending_orders"][0]
    assert expired["pending_created_date_key"] is None
