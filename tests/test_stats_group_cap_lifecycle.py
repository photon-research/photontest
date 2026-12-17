'''Joint lifecycle tests for the caller-owned aggregate StatsGroup accumulators.'''
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from typing import Any

from photontest.engine.allocator import (
    allocate_entries_realtest,
    adjust_stats_group_cap,
    release_stats_group_cap,
    reserve_stats_group_cap,
)
from photontest.engine import driver as driver_module
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.run import run_backtest
from photontest.engine.types import RT_GROUP_CAP_FIELDS, RT_GROUP_CAP_INDEX


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode('utf-8')


def _arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    members = np.asarray(
        [[True, True, False], [True, False, True]],
        dtype=np.bool_,
    )
    return (
        members,
        np.zeros(2, dtype=np.float64),
        np.zeros(2, dtype=np.float64),
        np.zeros(2, dtype=np.float64),
        np.zeros(2, dtype=np.float64),
    )


def _basic_strategy(name: str, entry_setup: str, symbols: list[str], *, reduce: bool = False) -> Any:
    return SimpleNamespace(
        name=name,
        side='long',
        entry_setup=entry_setup,
        exit_rule='BarNum == 100',
        entry_time='this_close',
        exit_time=None,
        exit_limit=None,
        exit_stop=None,
        exit_limit_time=None,
        exit_stop_time=None,
        quantity=1.0,
        qty_type='shares',
        quantity_expr=None,
        max_positions=1,
        max_per_turn=1,
        setup_score='1',
        setup_skip=None,
        symbols=symbols,
        parameters={},
        indicators=[],
        reduce=reduce,
        commission=None,
        commission_fixed=None,
        commission_rate=None,
        entry_commission_rate=None,
        exit_commission_rate=None,
        slippage=None,
        allocation=0.0,
        strategy_score=0.0,
        is_tracker=False,
        allow_pyramid=False,
        max_pyramid=0,
        qty_final=None,
        exit_qty=None,
    )


def _two_symbol_frame() -> pd.DataFrame:
    dates = pd.date_range('2024-01-02', periods=3, freq='B')
    rows = []
    for index, date in enumerate(dates):
        rows.extend(
            [
                (date, 'AAA', 100.0, 100.0, 100.0, 100.0, 1_000_000.0, float(index == 0), 0.0),
                (date, 'BBB', 100.0, 100.0, 100.0, 100.0, 1_000_000.0, 0.0, float(index == 1)),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=['date', 'symbol', 'O', 'H', 'L', 'C', 'V', 'entry_a', 'entry_b'],
    ).set_index(['date', 'symbol'])


def test_main_failed_materialization_retry_and_overlapping_groups() -> None:
    members, position_counts, new_counts, long_values, short_values = _arrays()
    reserve_stats_group_cap(
        stats_group_cap_members=members,
        stats_group_cap_position_counts=position_counts,
        stats_group_cap_new_counts=new_counts,
        stats_group_cap_long_values=long_values,
        stats_group_cap_short_values=short_values,
        strategy_index=0,
        side=1,
        position_count=1,
        new_count=1,
        notional=100,
    )
    np.testing.assert_allclose(position_counts, [1, 1])
    np.testing.assert_allclose(new_counts, [1, 1])
    np.testing.assert_allclose(long_values, [100, 100])

    # A zero materialization releases the occupant and notional, but keeps the
    # same-turn MaxNewPos reservation until the allocator retry is evaluated.
    adjust_stats_group_cap(
        stats_group_cap_members=members,
        stats_group_cap_position_counts=position_counts,
        stats_group_cap_new_counts=new_counts,
        stats_group_cap_long_values=long_values,
        stats_group_cap_short_values=short_values,
        strategy_index=0,
        side=1,
        old_position_count=1,
        new_position_count=0,
        old_new_count=1,
        new_new_count=1,
        old_notional=100,
        new_notional=0,
    )
    np.testing.assert_allclose(position_counts, [0, 0])
    np.testing.assert_allclose(new_counts, [1, 1])
    np.testing.assert_allclose(long_values, [0, 0])

    # The retry is admitted into the first overlapping group only.
    reserve_stats_group_cap(
        stats_group_cap_members=members,
        stats_group_cap_position_counts=position_counts,
        stats_group_cap_new_counts=new_counts,
        stats_group_cap_long_values=long_values,
        stats_group_cap_short_values=short_values,
        strategy_index=1,
        side=1,
        position_count=1,
        new_count=1,
        notional=100,
    )
    np.testing.assert_allclose(position_counts, [1, 0])
    np.testing.assert_allclose(new_counts, [2, 1])
    np.testing.assert_allclose(long_values, [100, 0])


def test_dynamic_add_pyramid_add_and_exit_use_the_same_helpers() -> None:
    members, position_counts, new_counts, long_values, short_values = _arrays()
    reserve_stats_group_cap(
        stats_group_cap_members=members,
        stats_group_cap_position_counts=position_counts,
        stats_group_cap_new_counts=new_counts,
        stats_group_cap_long_values=long_values,
        stats_group_cap_short_values=short_values,
        strategy_index=0,
        side=1,
        position_count=1,
        new_count=1,
        notional=100,
    )

    # DynamicSizing changes notional without creating another occupant or new
    # entry reservation.
    reserve_stats_group_cap(
        stats_group_cap_members=members,
        stats_group_cap_position_counts=position_counts,
        stats_group_cap_new_counts=new_counts,
        stats_group_cap_long_values=long_values,
        stats_group_cap_short_values=short_values,
        strategy_index=0,
        side=1,
        position_count=0,
        new_count=0,
        notional=100,
    )
    np.testing.assert_allclose(position_counts, [1, 1])
    np.testing.assert_allclose(new_counts, [1, 1])
    np.testing.assert_allclose(long_values, [200, 200])

    # A same-symbol pyramid add uses the count dimensions as well as notional.
    reserve_stats_group_cap(
        stats_group_cap_members=members,
        stats_group_cap_position_counts=position_counts,
        stats_group_cap_new_counts=new_counts,
        stats_group_cap_long_values=long_values,
        stats_group_cap_short_values=short_values,
        strategy_index=0,
        side=1,
        position_count=1,
        new_count=1,
        notional=100,
    )
    np.testing.assert_allclose(position_counts, [2, 2])
    np.testing.assert_allclose(new_counts, [2, 2])
    np.testing.assert_allclose(long_values, [300, 300])

    release_stats_group_cap(
        stats_group_cap_members=members,
        stats_group_cap_position_counts=position_counts,
        stats_group_cap_new_counts=new_counts,
        stats_group_cap_long_values=long_values,
        stats_group_cap_short_values=short_values,
        strategy_index=0,
        side=1,
        position_count=1,
        new_count=1,
        notional=100,
    )
    np.testing.assert_allclose(position_counts, [1, 1])
    np.testing.assert_allclose(new_counts, [1, 1])
    np.testing.assert_allclose(long_values, [200, 200])

    release_stats_group_cap(
        stats_group_cap_members=members,
        stats_group_cap_position_counts=position_counts,
        stats_group_cap_new_counts=new_counts,
        stats_group_cap_long_values=long_values,
        stats_group_cap_short_values=short_values,
        strategy_index=0,
        side=1,
        position_count=1,
        new_count=1,
        notional=200,
    )
    np.testing.assert_allclose(position_counts, [0, 0])
    np.testing.assert_allclose(new_counts, [0, 0])
    np.testing.assert_allclose(long_values, [0, 0])


def test_target_increase_uses_persistent_aggregate_cap_state() -> None:
    close = np.full((3, 1), 100.0, dtype=np.float64)
    matrices = {
        "O": close.copy(),
        "H": close.copy(),
        "L": close.copy(),
        "C": close.copy(),
        "V": np.full_like(close, 1_000_000.0),
        "is_in_universe": np.ones_like(close, dtype=bool),
        "target": np.full_like(close, 2.0),
    }
    strategy = AdvancedStrategy(
        name="target_state",
        side="long",
        position_mode="target",
        entry_setup="",
        exit_rule="",
        quantity_expr="target",
        qty_type="shares",
        entry_time="this_close",
        exit_time="this_close",
    )
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options={
            "stats_groups": [
                {
                    "name": "target_state_group",
                    "strategies": ["target_state"],
                    "max_invested": 150.0,
                }
            ]
        },
        initial_capital=100_000.0,
    )

    state = run_simulation(portfolio, options={"liquidate_on_end": False})

    assert state.active[0, 0]
    assert state.shares[0, 0] == 1.0
    assert state.target_state is not None
    assert {
        context.get("execution_reason")
        for context in state.target_state.adjustment_context.values()
    } == {"max_invested"}
    assert state.target_state.working_orders == {}


def test_finite_compiled_cap_enables_without_rt_group_caps_flag() -> None:
    dates = pd.date_range('2024-01-02', periods=3, freq='B')
    frame = pd.DataFrame(
        [
            (date, 'AAA', 100.0, 102.0, 98.0, 100.0, 1_000_000.0)
            for date in dates
        ],
        columns=['date', 'symbol', 'O', 'H', 'L', 'C', 'V'],
    ).set_index(['date', 'symbol'])
    strategy = SimpleNamespace(
        name='compiled_cap',
        side='long',
        entry_setup='C > 0',
        exit_rule='BarNum == 100',
        entry_time='this_close',
        exit_time=None,
        exit_limit=None,
        exit_stop=None,
        exit_limit_time=None,
        exit_stop_time=None,
        quantity=1.0,
        qty_type='shares',
        quantity_expr=None,
        max_positions=2,
        max_per_turn=2,
        setup_score='1',
        setup_skip=None,
        symbols=['AAA'],
        parameters={},
        indicators=[],
        reduce=False,
        commission=None,
        commission_fixed=None,
        commission_rate=None,
        entry_commission_rate=None,
        exit_commission_rate=None,
        slippage=None,
        allocation=0.0,
        strategy_score=0.0,
        is_tracker=False,
        allow_pyramid=False,
        max_pyramid=0,
        qty_final=None,
        exit_qty=None,
    )
    result = run_backtest(
        [strategy],
        frame,
        100_000.0,
        {
            'allocator_mode': 'realtest',
            'selector_mode': 'realtest',
            'rt_selection_mode': 'turns',
            'include_allocator_debug': True,
            'trace_strategies': ['compiled_cap'],
            'allow_multi_strategy_same_symbol': True,
            'allow_opposite_same_sym': True,
            'use_prev_bar_for_entries': False,
            'working_orders_mode': 'creation_time',
            'stats_groups': [
                {
                    'name': 'compiled_cap_group',
                    'strategies': ['compiled_cap'],
                    'max_invested': 50.0,
                }
            ],
        },
    )
    results = result if isinstance(result, list) else [result]
    assert not [trade for item in results for trade in item.get('trades', [])]
    decisions = [
        decision
        for item in results
        for record in item.get('allocator_trace', [])
        for decision in record.get('decision_trace', [])
    ]
    assert any(decision.get('reason') == 'max invested' for decision in decisions)


def test_cap_free_multistrategy_run_never_enters_aggregate_cap_book(monkeypatch) -> None:
    calls: list[str] = []
    for helper_name in ('reserve_stats_group_cap', 'adjust_stats_group_cap', 'release_stats_group_cap'):
        monkeypatch.setattr(
            driver_module,
            helper_name,
            lambda *args, _helper_name=helper_name, **kwargs: calls.append(_helper_name),
        )
    strategies = [
        _basic_strategy('legacy_a', 'entry_a > 0', ['AAA']),
        _basic_strategy('legacy_b', 'entry_b > 0', ['BBB']),
    ]
    base_options = {
        'allocator_mode': 'realtest',
        'selector_mode': 'realtest',
        'rt_selection_mode': 'turns',
        'working_orders_mode': 'creation_time',
        'use_prev_bar_for_entries': False,
        'liquidate_on_end': True,
        'allow_multi_strategy_same_symbol': True,
        'allow_opposite_same_sym': True,
    }
    pre_change_result = run_backtest(
        strategies,
        _two_symbol_frame(),
        100_000.0,
        base_options,
    )
    result = run_backtest(
        strategies,
        _two_symbol_frame(),
        100_000.0,
        {
            **base_options,
            'stats_groups': [
                {'name': 'legacy_group', 'members': ['legacy_a', 'legacy_b'], 'max_same_symbol': 1}
            ],
        },
    )
    results = result if isinstance(result, list) else [result]
    assert calls == []
    assert _canonical_bytes(pre_change_result) == _canonical_bytes(result)
    assert {str(item.get('name')) for item in results} >= {'legacy_a', 'legacy_b'}


def test_futures_exposure_group_cap_uses_contract_notional() -> None:
    strategies = [
        _basic_strategy('futures_holder', 'entry_a > 0', ['AAA']),
        _basic_strategy('futures_candidate', 'entry_b > 0', ['BBB']),
    ]
    result = run_backtest(
        strategies,
        _two_symbol_frame(),
        100_000.0,
        {
            'allocator_mode': 'realtest',
            'selector_mode': 'realtest',
            'rt_selection_mode': 'turns',
            'working_orders_mode': 'creation_time',
            'use_prev_bar_for_entries': False,
            'liquidate_on_end': True,
            'allow_multi_strategy_same_symbol': True,
            'allow_opposite_same_sym': True,
            'point_value': 50.0,
            'exposure_groups': [
                {'strategies': [0, 1], 'max_long': 6_000.0},
            ],
        },
    )
    results = result if isinstance(result, list) else [result]
    traded_strategies = {
        str(item['name'])
        for item in results
        if item.get('name') != 'PORTFOLIO' and item.get('trades')
    }
    assert traded_strategies == {'futures_holder'}


@pytest.mark.parametrize('absent_minimum', [np.inf, -np.inf, np.nan])
def test_reduce_accepts_aggregate_exposure_cap_at_exact_boundary(absent_minimum) -> None:
    cap_values = np.full((1, len(RT_GROUP_CAP_FIELDS)), np.inf, dtype=np.float64)
    cap_values[0, RT_GROUP_CAP_INDEX['max_long_exposure']] = 0.5
    cap_values[0, RT_GROUP_CAP_INDEX['min_net_exposure']] = absent_minimum
    sched_mask, sched_shares, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=np.ones((1, 1, 1), dtype=np.bool_),
        setup_scores=np.ones((1, 1, 1), dtype=np.float64),
        setup_skip_packed=np.zeros((1, 1, 1), dtype=np.bool_),
        is_in_universe=np.ones((1, 1), dtype=np.bool_),
        state_active=np.zeros((1, 1), dtype=np.bool_),
        state_pend_entry=np.zeros((1, 1), dtype=np.bool_),
        state_exited_this_bar=np.zeros((1, 1), dtype=np.bool_),
        state_was_active_prev_close=np.zeros((1, 1), dtype=np.bool_),
        sides=np.asarray([1], dtype=np.int32),
        max_positions=np.asarray([1], dtype=np.int32),
        max_setups=np.asarray([1], dtype=np.int32),
        strat_order=np.asarray([0], dtype=np.int32),
        rt_selection_mode='turns',
        max_per_turn=np.asarray([1], dtype=np.int32),
        long_val=0.0,
        short_val=0.0,
        eq_mtm=100.0,
        max_long_exposure=np.inf,
        max_short_exposure=np.inf,
        max_net_exposure=np.inf,
        max_gross_exposure=np.inf,
        group_long=None,
        group_short=None,
        group_caps=None,
        group_members=None,
        cat_counts=None,
        cat_ids=None,
        max_same_cat=0,
        max_invested=np.inf,
        max_long_invested=np.inf,
        max_short_invested=np.inf,
        max_new_entries=100,
        sizing_fn=lambda _si, _j, _px: 1.0,
        prices=np.asarray([100.0]),
        qty_round_step=0.0,
        reduce_flags=np.asarray([True], dtype=np.bool_),
        qty_min=0.0,
        stats_group_members=np.zeros((0, 1), dtype=np.bool_),
        stats_group_cap_members=np.ones((1, 1), dtype=np.bool_),
        stats_group_cap_values=cap_values,
        stats_group_cap_position_counts=np.zeros(1, dtype=np.float64),
        stats_group_cap_new_counts=np.zeros(1, dtype=np.float64),
        stats_group_cap_long_values=np.zeros(1, dtype=np.float64),
        stats_group_cap_short_values=np.zeros(1, dtype=np.float64),
        stats_group_max_same_symbol=np.zeros(0, dtype=np.int32),
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True,
        allow_opposite_same_sym=True,
    )
    assert bool(sched_mask[0, 0])
    assert np.isclose(float(sched_shares[0, 0]), 0.5)
    assert int(sched_reason[0, 0]) == 0


def test_creation_time_min_free_cash_emits_one_runtime_limitation_warning() -> None:
    strategy = _basic_strategy('cash_warning', 'C > 0', ['AAA'])
    result = run_backtest(
        strategy,
        _two_symbol_frame().loc[pd.IndexSlice[:, 'AAA'], :],
        100_000.0,
        {
            'allocator_mode': 'realtest',
            'selector_mode': 'realtest',
            'working_orders_mode': 'creation_time',
            'min_free_cash': 1.0,
        },
    )
    details = result.get('engine_warning_details', [])
    matches = [detail for detail in details if detail.get('handler') == 'min_free_cash_eval']
    assert len(matches) == 1
    assert 'not enforced' in str(matches[0]['message'])


def _cash8_frame() -> pd.DataFrame:
    labels = pd.bdate_range("2025-01-06", "2025-01-10")
    frame = pd.DataFrame(
        100.0,
        index=pd.MultiIndex.from_product([labels, ["XA", "XB", "XC"]], names=["date", "symbol"]),
        columns=list("OHLC"),
    )
    frame["V"] = 1_000_000.0
    return frame


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize(("case", "shared", "allocations", "groups", "b_value", "expected"), [
    # sleeves 30/30/10: B $12,000 is 40% of its sleeve, C's $2,000 makes 14,000 over C's 10,000
    ("cap2", False, (0.3, 0.3, 0.1), {"Combined": (["ALL"], 0.5)}, 12_000.0, {"B": 120.0}),
    ("comb3", False, (0.3, 0.3, 0.1), {"Combined": (["ALL"], 0.4)}, 3_000.0, {"B": 30.0}),
    ("grp1", False, (0.3, 0.3, 0.1), {"G": (["C"], 0.15)}, 12_000.0, {"B": 120.0}),
    ("grp3", False, (0.3, 0.3, 0.1), {"G": (["B", "C"], 0.13)}, 12_000.0, {}),
    # one shared account: the account is every strategy's allocation, as before
    ("sh2", True, None, {"Combined": (["ALL"], 0.13)}, 12_000.0, {"B": 120.0}),
    ("grp8", True, None, {"G": (["B", "C"], 0.11)}, 12_000.0, {"C": 20.0}),
    # shared account, C's own 10% allocation (RealTest alloc1's Allocation formula)
    ("alloc1", True, (0.45, 0.45, 0.1), {"Combined": (["ALL"], 0.5)}, 12_000.0, {"B": 120.0}),
])
def test_percent_group_caps_divide_by_the_entering_strategys_allocation(
    bar_core, case, shared, allocations, groups, b_value, expected, monkeypatch
) -> None:
    """CASH-8 (RealTest jobs a63a2bde, 2700c96d and the controls in the settlement): a
    percent StatsGroup or Combined cap divides the group's dollars, including the new order,
    by the entering strategy's allocation (S.Alloc), not by the account equity."""
    import photontest.engine.run as run_module

    def strategy(name, symbol, day, qty_type, quantity, allocation):
        return AdvancedStrategy(
            name=name, side="long", symbols=[symbol], entry_setup=f"BarDate == {day}",
            entry_time="next_open", exit_rule="False", max_positions=1, qty_type=qty_type,
            quantity=quantity, allocation=allocation)

    alloc = allocations or (0.0, 0.0, 0.0)
    strategies = [
        strategy("A", "XA", 20250199, "shares", 10.0, alloc[0]),
        strategy("B", "XB", 20250106, "money", b_value, alloc[1]),
        strategy("C", "XC", 20250107, "money", 2_000.0, alloc[2]),
    ]
    options = {
        "allocator_mode": "realtest", "selector_mode": "realtest", "rt_group_caps": True,
        "liquidate_on_end": True, "qty_round_step": 1.0,
        "stats_groups": {name: {"strategies": members, "max_gross_exposure": cap}
                         for name, (members, cap) in groups.items()},
    }
    if not shared:
        options.update(shared_cash=False, use_combined_equity=False)
    elif allocations is not None:
        options.update(use_combined_equity=False)
    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    results = run_backtest(strategies, _cash8_frame(), 100_000.0, options)
    assert paths == (["core"] if bar_core == "auto" else [None])
    entered = {item["strategy_name"]: trade["shares"]
               for item in results if item.get("strategy_name") in {"A", "B", "C"}
               for trade in item["trades"]}
    assert entered == expected, case
