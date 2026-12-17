"""Per-symbol source clocks retain their own RealTest terminal boundary."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _clock_plan(*, bar_size, owners, end_rows, decisions, complete, starts):
    period_count = max(owners) + 1
    # D17 (ae1dfc188): a complete period is available from its decision row on, as strategy_clock builds it
    available, current = [], -1
    for row, owner in enumerate(owners):
        if decisions[row] and complete[owner]:
            current = owner
        available.append(current)
    return SimpleNamespace(
        bar_size=bar_size,
        is_daily=bar_size in {"daily", "1d"},
        scheduled_period_ends=pd.DatetimeIndex(
            [starts[min(len(starts) - 1, index)] for index in range(period_count)]
        ),
        decision_mask=np.asarray(decisions, dtype=np.bool_),
        higher_timeframe_row_index=np.asarray(owners, dtype=np.int32),
        available_period_index=np.asarray(available, dtype=np.int32),
        next_execution_row=np.full(len(owners), -1, dtype=np.int32),
        period_end_base_row=np.asarray(end_rows, dtype=np.int32),
        period_start_base_row=np.asarray([owners.index(owner) for owner in owners], dtype=np.int32),
        period_complete=np.asarray(complete, dtype=np.bool_),
        bars_per_year=365.0,
        bars_per_quarter=91.25,
        bars_per_month=365.0 / 12.0,
        bars_per_week=365.0 / 52.0,
    )


def test_compiler_reduces_each_symbol_clock_to_its_own_terminal_row():
    starts = pd.date_range("2025-01-06", periods=6, freq="h", tz="UTC")
    hourly = _clock_plan(
        bar_size="1h",
        owners=[0, 1, 2, 3, 4, 5],
        end_rows=[0, 1, 2, 3, 4, 5],
        decisions=[True] * 6,
        complete=[True] * 6,
        starts=starts,
    )
    daily = _clock_plan(
        bar_size="daily",
        owners=[0, 0, 0, 1, 1, 1],
        end_rows=[2, 2, 2, 5, 5, 5],
        decisions=[False, False, True, False, False, True],
        complete=[True, True],
        starts=starts,
    )
    values = np.array(
        [
            [100.0, 100.0],
            [101.0, 0.0],
            [102.0, np.nan],
            [103.0, np.nan],
            [104.0, np.nan],
            [105.0, np.nan],
        ]
    )
    matrices = {field: values.copy() for field in "OHLCV"}
    strategy = AdvancedStrategy(
        name="mixed",
        side="long",
        qty_type="shares",
        quantity=1,
        entry_setup="False",
        exit_rule="False",
        decision_timeframe="1d",
    )

    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options={"timeframe": "1h", "rt_source_lifecycle": True},
        initial_capital=10_000,
        strategy_clock_plans=(daily,),
        strategy_symbol_clock_plans=((hourly, daily),),
        execution_bar_starts=starts,
    )

    np.testing.assert_array_equal(
        portfolio.rt_source_settlement_rows,
        np.array([[-1, 2]], dtype=np.int32),
    )


def test_heterogeneous_daily_symbol_holds_an_unknown_ending_until_the_test_ends():
    starts = pd.date_range("2025-01-06", periods=6, freq="h", tz="UTC")
    hourly = _clock_plan(
        bar_size="1h",
        owners=[0, 1, 2, 3, 4, 5],
        end_rows=[0, 1, 2, 3, 4, 5],
        decisions=[True] * 6,
        complete=[True] * 6,
        starts=starts,
    )
    daily = _clock_plan(
        bar_size="daily",
        owners=[0, 0, 0, 1, 1, 1],
        end_rows=[2, 2, 2, 5, 5, 5],
        decisions=[True, False, False, False, False, True],
        complete=[True, True],
        starts=starts,
    )
    values = np.array(
        [
            [200.0, 100.0],
            [200.0, 101.0],
            [200.0, np.nan],
            [200.0, np.nan],
            [200.0, np.nan],
            [200.0, np.nan],
        ]
    )
    matrices = {field: values.copy() for field in "OHLCV"}
    strategy = AdvancedStrategy(
        name="mixed",
        side="long",
        symbols=["END"],
        qty_type="shares",
        quantity=1,
        entry_setup="C > 0",
        entry_time="this_close",
        exit_rule="False",
        decision_timeframe="1d",
    )
    options = {
        "timeframe": "1h",
        "rt_source_lifecycle": True,
        "liquidate_on_end": True,
        "qty_round_step": 0,
        "accounting_audit": True,
    }
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options=options,
        initial_capital=10_000,
        symbols=["CTRL", "END"],
        strategy_clock_plans=(daily,),
        strategy_symbol_clock_plans=((hourly, daily),),
        execution_bar_starts=starts,
    )

    state = run_simulation(portfolio, options=options)

    assert portfolio.rt_source_settlement_rows.tolist() == [[-1, 2]]
    # Q5: was settled at its last bar (exit_date 1, end_of_data); the unknown ending
    # drops both the symbol-end and the Daily settlement row, so it closes at the test's end
    assert state.trades[0][0]["exit_date"] == 5
    assert state.trades[0][0]["exit_kind"] == "eod"
    assert state.trades[0][0]["exit_price"] == 101.0
    np.testing.assert_array_equal(
        state.equity_curves[:, 0], [10_000, 10_001, 10_001, 10_001, 10_001, 10_001]
    )


@pytest.mark.parametrize("liquidate_on_end", [False, True])
def test_daily_source_reaching_global_end_uses_existing_end_policy(
    liquidate_on_end,
):
    starts = pd.date_range("2025-01-06", periods=6, freq="h", tz="UTC")
    daily = _clock_plan(
        bar_size="daily",
        owners=[0, 0, 0, 1, 1, 1],
        end_rows=[2, 2, 2, 5, 5, 5],
        decisions=[True, False, False, False, False, True],
        complete=[True, True],
        starts=starts,
    )
    values = np.full((6, 1), 100.0)
    matrices = {field: values.copy() for field in "OHLCV"}
    strategy = AdvancedStrategy(
        name="daily",
        side="long",
        qty_type="shares",
        quantity=1,
        entry_setup="C == 100",
        entry_time="this_close",
        exit_rule="False",
        decision_timeframe="1d",
    )
    options = {
        "timeframe": "1h",
        "rt_source_lifecycle": True,
        "liquidate_on_end": liquidate_on_end,
        "qty_round_step": 0,
    }
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options=options,
        initial_capital=10_000,
        strategy_clock_plans=(daily,),
        strategy_symbol_clock_plans=((daily,),),
        execution_bar_starts=starts,
    )

    state = run_simulation(portfolio, options=options)

    assert portfolio.rt_source_settlement_rows.tolist() == [[-1]]
    if liquidate_on_end:
        assert state.trades[0][0]["exit_date"] == 5
        assert state.trades[0][0]["exit_kind"] == "eod"
        assert not state.active[0, 0]
    else:
        assert state.trades[0] == []
        assert state.active[0, 0]


def test_target_fill_waits_for_returning_raw_quote():
    values = np.asarray([100.0, 101.0, np.nan, 110.0])[:, None]
    matrices = {field: values.copy() for field in "OHLC"}
    matrices["V"] = np.where(np.isfinite(values), 1_000.0, np.nan)
    matrices["target"] = np.asarray([1.0, 0.0, 0.0, 0.0])[:, None]
    strategy = AdvancedStrategy(
        name="allocator",
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr="target",
        qty_type="shares",
        entry_time="next_open",
        exit_time="next_open",
    )
    options = {
        "use_prev_bar_for_entries": True,
        "rt_source_lifecycle": True,
        "liquidate_on_end": True,
        "accounting_audit": True,
    }
    portfolio = compile_portfolio(
        [strategy], matrices, options=options, initial_capital=1_000
    )

    state = run_simulation(portfolio, selector_mode="realtest", options=options)

    assert state.target_state is not None
    external_fills = [
        fill
        for fill in state.target_state.fills
        if fill.get("record_type") == "target_external_fill"
    ]
    assert [fill["bar_index"] for fill in external_fills] == [1, 3]
    assert [fill["signed_quantity"] for fill in external_fills] == [1.0, -1.0]
    assert state.target_state.working_orders == {}
    np.testing.assert_array_equal(
        state.equity_curves[:, 0], [1_000, 1_000, 1_000, 1_009]
    )
    assert state.cash[0] == 1_009.0


def test_missing_target_quote_does_not_reserve_or_bypass_stats_group_cap():
    values = np.asarray(
        [[100.0, 100.0], [np.nan, 101.0], [102.0, 102.0]]
    )
    matrices = {field: values.copy() for field in "OHLC"}
    matrices["V"] = np.where(np.isfinite(values), 1_000.0, np.nan)
    matrices["target"] = np.ones_like(values)
    strategy = AdvancedStrategy(
        name="allocator",
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr="target",
        qty_type="shares",
        entry_time="next_open",
        exit_time="next_open",
    )
    options = {
        "use_prev_bar_for_entries": True,
        "rt_source_lifecycle": True,
        "liquidate_on_end": False,
        "accounting_audit": True,
        "stats_groups": [
            {
                "name": "one_position",
                "strategies": "ALL",
                "max_positions": 1,
            }
        ],
    }
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options=options,
        initial_capital=1_000,
        symbols=["A", "B"],
    )

    state = run_simulation(portfolio, selector_mode="realtest", options=options)

    assert state.target_state is not None
    external_fills = [
        fill
        for fill in state.target_state.fills
        if fill.get("record_type") == "target_external_fill"
    ]
    assert [(fill["bar_index"], fill["symbol_index"]) for fill in external_fills] == [
        (1, 1)
    ]
    assert state.active[0].tolist() == [False, True]
    assert state.shares[0].tolist() == [0.0, 1.0]
    assert state.target_state.working_orders == {}
    assert any(
        adjustment.reason == "stats_group_cap:max_positions"
        for adjustment in state.target_state.adjustments
    )


def test_split_adjusts_carried_lifecycle_marks_on_missing_row():
    # The missing quote is an interior gap; the symbol returns after the split.
    values = np.asarray([100.0, 101.0, np.nan, 50.5])[:, None]
    matrices = {field: values.copy() for field in "OHLC"}
    matrices["V"] = np.where(np.isfinite(values), 1_000.0, np.nan)
    strategy = AdvancedStrategy(
        name="held",
        side="long",
        qty_type="shares",
        quantity=1,
        entry_setup="C == 100",
        entry_time="this_close",
        exit_rule="False",
        allow_no_volume=True,
    )
    split = np.ones((4, 1), dtype=np.float64)
    split[2, 0] = 2.0
    options = {
        "rt_source_lifecycle": True,
        "liquidate_on_end": True,
        "accounting_audit": True,
        "qty_round_step": 0,
        "split_matrix": split,
    }
    portfolio = compile_portfolio(
        [strategy], matrices, options=options, initial_capital=10_000
    )

    state = run_simulation(portfolio, options=options)

    trade = state.trades[0][0]
    np.testing.assert_array_equal(
        state.equity_curves[:, 0], [10_000, 10_001, 10_001, 10_001]
    )
    assert trade["entry_price"] == 50.0
    assert trade["exit_price"] == 50.5
    assert trade["shares"] == 2.0
    assert trade["pnl"] == 1.0
