from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import compiler
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.types import PackedSignalRows, PriceRows, ScheduledRows


def _matrices() -> dict[str, np.ndarray]:
    close = np.array(
        [
            [100.0, 200.0],
            [101.0, 201.0],
            [102.0, 202.0],
            [103.0, 203.0],
        ],
        dtype=np.float64,
    )
    return {
        "O": close.copy(),
        "H": close + 1.0,
        "L": close - 1.0,
        "C": close,
        "V": np.full_like(close, 1_000_000.0),
        "signal": np.array(
            [[True, False], [False, True], [False, False], [False, False]],
            dtype=np.bool_,
        ),
        "score": close / 10.0,
        "skip": np.array(
            [[False, True], [False, False], [True, False], [False, False]],
            dtype=np.bool_,
        ),
        "limit_px": close - 0.5,
        "stop_px": close + 0.5,
        "extra_px": np.full_like(close, 0.25),
        "target": np.array(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            dtype=np.float64,
        ),
    }


def _orders_strategy(name: str, **overrides) -> AdvancedStrategy:
    values = {
        "name": name,
        "side": "long",
        "entry_setup": "signal",
        "setup_score": "score",
        "exit_rule": "false",
        "entry_time": "this_close",
        "exit_time": "this_close",
        "max_positions": 2,
        "qty_type": "shares",
        "quantity": 1.0,
    }
    values.update(overrides)
    return AdvancedStrategy(**values)


def _daily_plan():
    return SimpleNamespace(
        bar_size="daily",
        decision_mask=np.array([False, True, False, True]),
        next_execution_row=np.array([1, 2, 3, -1], dtype=np.int32),
        higher_timeframe_row_index=np.array([0, 0, 1, 1], dtype=np.int32),
        # D17: a period is available from its decision row (rows 1 and 3) on, as strategy_clock builds it
        available_period_index=np.array([-1, 0, 0, 1], dtype=np.int32),
        period_start_base_row=np.array([0, 0, 2, 2], dtype=np.int32),
        period_end_base_row=np.array([1, 1, 3, 3], dtype=np.int32),
        scheduled_period_ends=np.array([1, 3]),
        bars_per_year=252.0,
        bars_per_quarter=63.0,
        bars_per_month=21.0,
        bars_per_week=5.0,
    )


def test_scheduled_source_rows_share_only_matching_clock_and_entry_time() -> None:
    plan = _daily_plan()
    portfolio = compile_portfolio(
        [
            _orders_strategy("NextA", entry_time="next_open"),
            _orders_strategy("NextB", entry_time="next_open"),
            _orders_strategy("Close", entry_time="this_close"),
        ],
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
        strategy_clock_plans=(plan, plan, plan),
    )
    first, second, third = (strategy.execution_source_rows for strategy in portfolio.strategies)
    assert first is second
    assert first is not third
    assert not first.flags.writeable
    assert not third.flags.writeable
    np.testing.assert_array_equal(first, np.array([-1, -1, 1, -1], dtype=first.dtype))
    np.testing.assert_array_equal(third, np.array([-1, 1, -1, 3], dtype=third.dtype))


def test_identical_scheduled_entry_scores_share_final_gather_only() -> None:
    plan = _daily_plan()
    portfolio = compile_portfolio(
        [
            _orders_strategy("NextA", entry_time="next_open", entry_score="score + 1"),
            _orders_strategy("NextB", entry_time="next_open", entry_score="score + 1"),
            _orders_strategy("Close", entry_time="this_close", entry_score="score + 1"),
            _orders_strategy("Other", entry_time="next_open", entry_score="score + 2"),
        ],
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
        strategy_clock_plans=(plan, plan, plan, plan),
    )
    first, second, close, other = (strategy.entry_score_matrix for strategy in portfolio.strategies)
    assert first is second
    assert first is not close
    assert first is not other
    assert not first.flags.writeable
    np.testing.assert_array_equal(first[2], np.array([11.1, 21.1]))
    np.testing.assert_array_equal(close[1], np.array([11.1, 21.1]))


def test_all_absent_limit_extra_uses_readonly_broadcast_nan_storage() -> None:
    portfolio = compile_portfolio(
        [_orders_strategy("A"), _orders_strategy("B")],
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
    )

    packed = portfolio.limit_extra_packed
    assert packed.shape == (2, 4, 2)
    assert packed.dtype == np.float64
    assert np.isnan(packed).all()
    assert not packed.flags.writeable
    assert packed.strides == (0, 0, 0)
    assert np.shares_memory(packed[0], packed[1])
    assert portfolio.strategies[0].limit_extra is None
    assert portfolio.strategies[1].limit_extra is None


def test_fill_only_optional_fields_pack_like_absent_fields() -> None:
    matrices = _matrices()
    matrices["nan_px"] = np.full_like(matrices["C"], np.nan)
    matrices["never"] = np.zeros_like(matrices["skip"])
    fill_only = dict(setup_skip="never", entry_limit="limit_px", limit_extra="nan_px")

    portfolio = compile_portfolio(
        [_orders_strategy("A", **fill_only), _orders_strategy("B", **fill_only)],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
    )

    for packed_name, field_name in (
        ("limit_extra_packed", "limit_extra"),
        ("setup_skip_packed", "setup_skip_matrix"),
    ):
        packed = getattr(portfolio, packed_name)
        assert packed.shape == (2, 4, 2)
        assert packed.strides == (0, 0, 0)
        assert not packed.flags.writeable
        for strategy in portfolio.strategies:
            assert getattr(strategy, field_name) is None
    assert np.isnan(portfolio.limit_extra_packed).all()
    assert not portfolio.setup_skip_packed.any()

    mixed = compile_portfolio(
        [
            _orders_strategy("Used", setup_skip="skip", entry_limit="limit_px", limit_extra="extra_px"),
            _orders_strategy("FillOnly", **fill_only),
        ],
        _matrices() | {"nan_px": matrices["nan_px"], "never": matrices["never"]},
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
    )
    used, unused = mixed.strategies
    assert np.shares_memory(used.limit_extra, mixed.limit_extra_packed[0])
    assert np.isnan(mixed.limit_extra_packed[1]).all()
    assert not mixed.setup_skip_packed[1].any()
    assert unused.limit_extra is None
    assert unused.setup_skip_matrix is None


def test_optional_entry_prices_are_retained_only_for_strategies_that_use_them() -> None:
    matrices = _matrices()
    strategies = [
        _orders_strategy("WithPrices", entry_limit="limit_px", entry_stop="stop_px"),
        _orders_strategy("WithoutPrices"),
    ]
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
    )

    with_prices, without_prices = portfolio.strategies
    assert with_prices.entry_limit is not None
    assert with_prices.entry_stop is not None
    assert with_prices.entry_limit.shape == (4, 2)
    assert with_prices.entry_stop.shape == (4, 2)
    assert with_prices.entry_limit.dtype == np.float64
    assert with_prices.entry_stop.dtype == np.float64
    assert not np.shares_memory(with_prices.entry_limit, matrices["limit_px"])
    assert not np.shares_memory(with_prices.entry_stop, matrices["stop_px"])
    np.testing.assert_array_equal(with_prices.entry_limit, matrices["limit_px"])
    np.testing.assert_array_equal(with_prices.entry_stop, matrices["stop_px"])
    assert without_prices.entry_limit is None
    assert without_prices.entry_stop is None

    with_prices.entry_limit[0, 0] = -123.0
    with_prices.entry_stop[0, 1] = 456.0
    np.testing.assert_array_equal(matrices["limit_px"], _matrices()["limit_px"])
    np.testing.assert_array_equal(matrices["stop_px"], _matrices()["stop_px"])

    matrices["limit_px"][1, 0] = -789.0
    matrices["stop_px"][1, 1] = 987.0
    assert with_prices.entry_limit[1, 0] == 100.5
    assert with_prices.entry_stop[1, 1] == 201.5


def test_all_absent_entry_prices_remain_unallocated() -> None:
    portfolio = compile_portfolio(
        [_orders_strategy("A"), _orders_strategy("B")],
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
    )

    assert not hasattr(portfolio, "entry_limit_packed")
    assert not hasattr(portfolio, "entry_stop_packed")
    assert all(strategy.entry_limit is None for strategy in portfolio.strategies)
    assert all(strategy.entry_stop is None for strategy in portfolio.strategies)


def test_absent_order_fields_do_not_allocate_per_strategy_nan_placeholders(
    monkeypatch,
) -> None:
    original_full = compiler.np.full
    per_strategy_nan_shapes: list[tuple[int, ...]] = []

    def tracked_full(shape, fill_value, *args, **kwargs):
        normalized_shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if normalized_shape == (4, 2) and np.isscalar(fill_value) and np.isnan(fill_value):
            per_strategy_nan_shapes.append(normalized_shape)
        return original_full(shape, fill_value, *args, **kwargs)

    monkeypatch.setattr(compiler.np, "full", tracked_full)
    portfolio = compile_portfolio(
        [_orders_strategy("A"), _orders_strategy("B"), _orders_strategy("C")],
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
    )

    assert per_strategy_nan_shapes == []
    assert not portfolio.setup_skip_packed.flags.writeable
    assert portfolio.setup_skip_packed.strides == (0, 0, 0)
    assert not portfolio.setup_skip_packed.any()
    assert not hasattr(portfolio, "entry_limit_packed")
    assert not hasattr(portfolio, "entry_stop_packed")
    for strategy in portfolio.strategies:
        assert strategy.setup_skip_matrix is None
        assert strategy.entry_limit is None
        assert strategy.entry_stop is None


def test_compiled_strategy_fields_rebind_to_packed_slices_and_keep_optional_none() -> None:
    matrices = _matrices()
    source_before = {name: value.copy() for name, value in matrices.items()}
    with_orders = _orders_strategy(
        "WithOrders",
        setup_skip="skip",
        entry_limit="limit_px",
        entry_stop="stop_px",
        limit_extra="extra_px",
    )
    without_orders = _orders_strategy("WithoutOrders")

    portfolio = compile_portfolio(
        [with_orders, without_orders],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
    )

    first, second = portfolio.strategies
    for field_name, packed_name in (
        ("setup_skip_matrix", "setup_skip_packed"),
        ("limit_extra", "limit_extra_packed"),
    ):
        assert np.shares_memory(
            getattr(first, field_name), getattr(portfolio, packed_name)[0]
        )
    assert first.entry_signals.owner is portfolio.entry_signals_packed
    assert second.entry_signals.owner is portfolio.entry_signals_packed
    assert portfolio.entry_signals_packed.nbytes < source_before["signal"].nbytes * 2
    assert np.shares_memory(first.setup_scores, portfolio.setup_scores_packed.rows[0])
    assert np.shares_memory(second.setup_scores, portfolio.setup_scores_packed.rows[1])
    assert not np.shares_memory(first.entry_limit, matrices["limit_px"])
    assert not np.shares_memory(first.entry_stop, matrices["stop_px"])

    np.testing.assert_array_equal(first.entry_signals, source_before["signal"])
    np.testing.assert_allclose(first.setup_scores, source_before["score"])
    np.testing.assert_array_equal(first.setup_skip_matrix, source_before["skip"])
    np.testing.assert_allclose(first.entry_limit, source_before["limit_px"])
    np.testing.assert_allclose(first.entry_stop, source_before["stop_px"])
    np.testing.assert_allclose(first.limit_extra, source_before["extra_px"])
    assert second.setup_skip_matrix is None
    assert second.entry_limit is None
    assert second.entry_stop is None
    assert second.limit_extra is None

    assert portfolio.limit_extra_packed.flags.writeable
    assert np.isnan(portfolio.limit_extra_packed[1]).all()
    first.entry_limit[0, 0] = -123.0
    first.entry_stop[0, 0] = 456.0
    assert matrices["limit_px"][0, 0] == source_before["limit_px"][0, 0]
    assert matrices["stop_px"][0, 0] == source_before["stop_px"][0, 0]
    for name, expected in source_before.items():
        np.testing.assert_array_equal(matrices[name], expected)


def test_runtime_fallback_and_target_execution_do_not_mutate_compiled_or_source_arrays() -> None:
    matrices = _matrices()
    source_before = {name: value.copy() for name, value in matrices.items()}
    fallback = _orders_strategy(
        "Fallback",
        entry_setup="Extern(@combined, PositionSum(1)) == 0",
    )
    target = AdvancedStrategy(
        name="Target",
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr="target",
        qty_type="shares",
        entry_time="this_close",
        exit_time="this_close",
    )
    portfolio = compile_portfolio(
        [fallback, target],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
    )
    signals_before = portfolio.entry_signals_packed.copy()
    scores_before = portfolio.setup_scores_packed.dense()

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "fee_bps": 0.0,
            "slippage_bps": 0.0,
            "allow_multi_strategy_same_symbol": True,
        },
    )

    assert bool(state.active[0, 0])
    assert portfolio.strategies[0].entry_signals.owner is portfolio.entry_signals_packed
    assert portfolio.strategies[1].entry_signals.owner is portfolio.entry_signals_packed
    np.testing.assert_array_equal(portfolio.entry_signals_packed, signals_before)
    np.testing.assert_array_equal(portfolio.setup_scores_packed.dense(), scores_before)
    for name, expected in source_before.items():
        np.testing.assert_array_equal(matrices[name], expected)


def test_packed_signal_rows_preserve_tail_bits_and_copy_isolation() -> None:
    signals = PackedSignalRows.empty(2, 3, 11)
    row = np.array([True, False, True, False, True, False, True, False,
                    True, False, True], dtype=np.bool_)
    signals.set_row(0, 0, row)
    signals.set_row(1, 0, True)
    signals.set_at(0, 0, 9, True)
    signals.set_at(0, 0, 10, False)
    expected = row.copy()
    expected[9] = True
    expected[10] = False
    np.testing.assert_array_equal(signals.row(0, 0), expected)
    np.testing.assert_array_equal(signals.bar(0)[1], np.ones(11, dtype=np.bool_))
    assert signals.at(0, 0, 9)
    assert not signals.at(0, 0, 10)
    assert signals.nbytes == 2 * 3 * 2
    assert int(signals.bits[1, 0, -1] & 0b00011111) == 0
    with pytest.raises(IndexError):
        signals.set_at(0, 0, 11, True)

    copied = signals.copy()
    copied.set_at(0, 0, 9, False)
    copied.set_row(1, 0, False)
    assert signals.at(0, 0, 9)
    np.testing.assert_array_equal(signals.row(1, 0), np.ones(11, dtype=np.bool_))
    np.testing.assert_array_equal(copied.row(1, 0), np.zeros(11, dtype=np.bool_))


def test_scheduled_daily_scores_compact_with_exact_absent_rows_and_copy() -> None:
    matrices = _matrices()
    matrices["score"] = np.array(
        [[1.0, 2.0], [3.0000000000000004, 4.0], [5.0, 6.0], [7.0, 8.0]],
        dtype=np.float64,
    )
    portfolio = compile_portfolio(
        [_orders_strategy("Daily")], matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
        strategy_clock_plans=(_daily_plan(),),
    )
    scores = portfolio.setup_scores_packed
    assert scores.shape == (1, 4, 2)
    assert scores.rows[0].shape == (2, 2)
    assert scores.rows[0].dtype == np.float64
    assert scores.nbytes == scores.bar_to_row.nbytes + scores.rows[0].nbytes
    np.testing.assert_array_equal(scores.bar_to_row[0], [-1, 0, -1, 1])
    np.testing.assert_array_equal(
        scores.dense()[0],
        [[-np.inf, -np.inf], [matrices["score"][1, 0], 4.0], [-np.inf, -np.inf], [7.0, 8.0]],
    )
    assert scores.at(0, 0, 0) == -np.inf
    assert scores.at(0, 1, 0) == matrices["score"][1, 0]
    assert scores.at(0, 1, 0) > 3.0
    scratch = np.empty((1, 1, 2), dtype=np.float64)
    assert scores.bar(1, out=scratch) is scratch
    np.testing.assert_array_equal(scratch[0, 0], matrices["score"][1])
    np.testing.assert_array_equal(scores.bar(0)[0, 0], [-np.inf, -np.inf])
    assert portfolio.strategies[0].setup_scores is scores.rows[0]
    assert np.shares_memory(
        portfolio.strategies[0].setup_score_bar_to_row, scores.bar_to_row[0]
    )

    copied = scores.copy()
    copied.set_at(0, 1, 0, 9.0)
    copied.set_row(0, 3, [10.0, 11.0])
    assert copied.at(0, 1, 0) == 9.0
    assert scores.at(0, 1, 0) == matrices["score"][1, 0]
    np.testing.assert_array_equal(scores.bar(3)[0, 0], [7.0, 8.0])
    copied.set_row(0, 0, -np.inf)
    with pytest.raises(ValueError, match="absent row"):
        copied.set_at(0, 0, 0, 1.0)


def test_scheduled_entry_prices_keep_only_execution_rows() -> None:
    matrices = _matrices()
    portfolio = compile_portfolio(
        [_orders_strategy(
            "Daily", entry_time="intraday",
            entry_limit="limit_px", entry_stop="stop_px",
        )],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
        strategy_clock_plans=(_daily_plan(),),
    )
    limit = portfolio.strategies[0].entry_limit
    stop = portfolio.strategies[0].entry_stop
    assert isinstance(limit, PriceRows)
    assert isinstance(stop, PriceRows)
    assert limit.shape == stop.shape == (4, 2)
    assert limit.rows.shape == stop.rows.shape == (1, 2)
    assert limit.nbytes == limit.rows.nbytes + limit.bar_to_row.nbytes + limit.missing_row.nbytes
    np.testing.assert_array_equal(limit.bar(2), matrices["limit_px"][1])
    np.testing.assert_array_equal(stop.bar(2), matrices["stop_px"][1])
    np.testing.assert_array_equal(np.asarray(limit[2]), matrices["limit_px"][1])
    assert limit[2, 0] == matrices["limit_px"][1, 0]
    assert np.isnan(limit.at(0, 0))
    assert np.isnan(limit[0, 0])
    assert np.isnan(stop.at(3, 1))
    expected_limit = np.full((4, 2), np.nan)
    expected_stop = np.full((4, 2), np.nan)
    expected_limit[2] = matrices["limit_px"][1]
    expected_stop[2] = matrices["stop_px"][1]
    np.testing.assert_array_equal(limit.dense(), expected_limit)
    np.testing.assert_array_equal(stop.dense(), expected_stop)


def test_scheduled_entry_prices_keep_per_symbol_missing_rows() -> None:
    starts = pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC")
    first = _daily_plan()
    second = _daily_plan()
    first.scheduled_period_ends = second.scheduled_period_ends = starts[[1, 3]]
    second.decision_mask = np.array([True, False, True, False])
    second.available_period_index = np.array([0, 0, 1, 1], dtype=np.int32)
    portfolio = compile_portfolio(
        [_orders_strategy("Mixed", entry_time="intraday", entry_limit="limit_px")],
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
        strategy_clock_plans=(first,),
        strategy_symbol_clock_plans=((first, second),),
        execution_bar_starts=starts,
    )
    limit = portfolio.strategies[0].entry_limit
    assert isinstance(limit, PriceRows)
    assert limit.rows.shape == (3, 2)
    expected = np.full((4, 2), np.nan)
    source = _matrices()["limit_px"]
    expected[2, 0] = source[1, 0]
    expected[1, 1] = source[0, 1]
    expected[3, 1] = source[2, 1]
    np.testing.assert_array_equal(limit.dense(), expected)


def test_scheduled_setup_quantity_keeps_only_mapped_execution_rows() -> None:
    starts = pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC")
    first = _daily_plan()
    second = _daily_plan()
    first.scheduled_period_ends = second.scheduled_period_ends = starts[[1, 3]]
    second.decision_mask = np.array([True, False, True, False])
    second.available_period_index = np.array([0, 0, 1, 1], dtype=np.int32)
    matrices = _matrices()
    portfolio = compile_portfolio(
        [_orders_strategy(
            "Mixed", entry_time="intraday", entry_limit="limit_px",
            quantity_expr="C", qty_round="C",
        )],
        matrices,
        options={"use_prev_bar_for_entries": False, "entry_quantity_expr_timing": "setup_bar"},
        initial_capital=10_000.0,
        strategy_clock_plans=(first,),
        strategy_symbol_clock_plans=((first, second),),
        execution_bar_starts=starts,
    )
    quantity = portfolio.strategies[0].quantity_matrix
    assert isinstance(quantity, ScheduledRows)
    assert quantity.rows.shape == (3, 2)
    expected = np.full((4, 2), np.nan)
    expected[2, 0] = matrices["C"][1, 0]
    expected[1, 1] = matrices["C"][0, 1]
    expected[3, 1] = matrices["C"][2, 1]
    np.testing.assert_array_equal(quantity.dense(), expected)
    quantity_step = portfolio.strategies[0].qty_round_matrix
    assert isinstance(quantity_step, ScheduledRows)
    np.testing.assert_array_equal(quantity_step.dense(), expected)


def test_scheduled_fill_bar_and_target_quantities_keep_dense_rows() -> None:
    matrices = _matrices()
    strategies = [
        _orders_strategy(
            # Wave D5: a fill-bar quantity may read only the fill bar's open.
            "Fill", entry_time="intraday", entry_limit="limit_px", quantity_expr="O"
        ),
        AdvancedStrategy(
            name="Target", position_mode="target", side="long",
            entry_setup="", exit_rule="", quantity_expr="target", qty_type="shares",
            entry_time="this_close", exit_time="this_close", qty_round="C",
        ),
    ]
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False, "entry_quantity_expr_timing": "fill_bar"},
        initial_capital=10_000.0,
        strategy_clock_plans=(_daily_plan(), _daily_plan()),
    )
    assert isinstance(portfolio.strategies[0].quantity_matrix, np.ndarray)
    assert isinstance(portfolio.strategies[1].quantity_matrix, np.ndarray)
    assert isinstance(portfolio.strategies[1].qty_round_matrix, np.ndarray)
    np.testing.assert_array_equal(portfolio.strategies[0].quantity_matrix, matrices["O"])
    np.testing.assert_array_equal(portfolio.strategies[1].quantity_matrix, matrices["target"])


def test_scheduled_next_open_sizes_with_decision_row_quantity_step() -> None:
    matrices = _matrices()
    matrices["signal"] = np.zeros((4, 2), dtype=bool)
    matrices["signal"][1, 0] = True
    matrices["step"] = np.asarray(
        [[1.0, 1.0], [3.0, 1.0], [5.0, 1.0], [5.0, 1.0]]
    )
    starts = pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC")
    options = {"use_prev_bar_for_entries": False, "liquidate_on_end": False}
    portfolio = compile_portfolio(
        [_orders_strategy(
            "Daily", entry_time="next_open", quantity=20.0, qty_round="step"
        )],
        matrices,
        options=options,
        initial_capital=10_000.0,
        strategy_clock_plans=(_daily_plan(),),
        execution_bar_starts=starts,
    )
    portfolio.execution_bar_starts = starts
    assert isinstance(portfolio.strategies[0].qty_round_matrix, ScheduledRows)
    state = run_simulation(portfolio, selector_mode="sequential", options=options)
    assert state.shares[0, 0] == pytest.approx(18.0)


def test_scheduled_working_order_keeps_creation_row_quantity_step() -> None:
    matrices = _matrices()
    matrices["signal"] = np.zeros((4, 2), dtype=bool)
    matrices["signal"][1, 0] = True
    matrices["step"] = np.asarray(
        [[1.0, 1.0], [3.0, 1.0], [5.0, 1.0], [5.0, 1.0]]
    )
    matrices["limit_px"] = np.full((4, 2), 100.0)
    matrices["L"][1, 0] = 100.5
    matrices["L"][3, 0] = 99.0
    starts = pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC")
    options = {
        "use_prev_bar_for_entries": False,
        "entry_order_days": 3,
        "liquidate_on_end": False,
    }
    clock_plan = _daily_plan()
    clock_plan.scheduled_period_ends = pd.DatetimeIndex(
        [starts[2], starts[3] + pd.Timedelta(hours=1)]
    )
    portfolio = compile_portfolio(
        [_orders_strategy(
            "Daily", entry_time="intraday", entry_limit="limit_px",
            quantity=20.0, qty_round="step",
        )],
        matrices,
        options=options,
        initial_capital=10_000.0,
        strategy_clock_plans=(clock_plan,),
        execution_bar_starts=starts,
    )
    portfolio.execution_bar_starts = starts
    assert isinstance(portfolio.strategies[0].qty_round_matrix, ScheduledRows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = run_simulation(portfolio, selector_mode="sequential", options=options)
    assert state.shares[0, 0] == pytest.approx(18.0)
    # the fill on bar 3 was rounded with its creation row's step: no missing-step warning
    assert not [w for w in caught if "not finite" in str(w.message)]



def test_scheduled_fill_priced_working_order_reports_its_fill_row_step() -> None:
    # QtyPrice: FillPrice reads the step at its fill row, which a daily clock leaves empty on bar 3: still reported
    matrices = _matrices()
    matrices["signal"] = np.zeros((4, 2), dtype=bool)
    matrices["signal"][1, 0] = True
    matrices["step"] = np.asarray([[1.0, 1.0], [3.0, 1.0], [5.0, 1.0], [5.0, 1.0]])
    matrices["limit_px"] = np.full((4, 2), 100.0)
    matrices["L"][1, 0] = 100.5
    matrices["L"][3, 0] = 99.0
    starts = pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC")
    options = {"use_prev_bar_for_entries": False, "entry_order_days": 3, "liquidate_on_end": False}
    clock_plan = _daily_plan()
    clock_plan.scheduled_period_ends = pd.DatetimeIndex([starts[2], starts[3] + pd.Timedelta(hours=1)])
    portfolio = compile_portfolio(
        [_orders_strategy(
            "Daily", entry_time="intraday", entry_limit="limit_px",
            quantity=20.0, qty_round="step", qty_price="fill_price",
        )],
        matrices,
        options=options,
        initial_capital=10_000.0,
        strategy_clock_plans=(clock_plan,),
        execution_bar_starts=starts,
    )
    portfolio.execution_bar_starts = starts
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = run_simulation(portfolio, selector_mode="sequential", options=options)
    assert state.shares[0, 0] > 0.0
    assert [w for w in caught if "QtyRound step for SYM0 is not finite" in str(w.message) and "bar 3" in str(w.message)]

def test_scheduled_entry_price_keeps_opt_in_full_lookback_mask() -> None:
    matrices = _matrices()
    matrices["highest_H_3"] = matrices["H"].copy()
    portfolio = compile_portfolio(
        [_orders_strategy(
            "Daily", entry_time="intraday", entry_stop="Highest(H,3)"
        )],
        matrices,
        options={"use_prev_bar_for_entries": False, "allocator_mode": "realtest",
                 "entry_order_price_requires_full_lookback": True},
        initial_capital=10_000.0,
        strategy_clock_plans=(_daily_plan(),),
    )
    stop = portfolio.strategies[0].entry_stop
    assert isinstance(stop, PriceRows)
    assert np.isnan(stop.at(2, 0))
    assert np.isnan(stop.bar(0)).all()


def test_scheduled_entry_price_trace_reads_compact_row() -> None:
    starts = pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC")
    plan = _daily_plan()
    plan.scheduled_period_ends = starts[[1, 3]]
    options = {
        "use_prev_bar_for_entries": False,
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "trace_strategies": ["Daily"],
        "allocator_trace_fields": ["EntryLimit"],
    }
    portfolio = compile_portfolio(
        [_orders_strategy(
            "Daily", entry_time="intraday", entry_limit="limit_px"
        )],
        _matrices(),
        options=options,
        initial_capital=10_000.0,
        strategy_clock_plans=(plan,),
        execution_bar_starts=starts,
    )
    portfolio.execution_bar_starts = starts
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    candidates = [
        candidate
        for record in state.allocator_trace
        if record.get("event_type") == "allocation"
        for candidate in record.get("candidates", [])
        if candidate.get("trace_fields")
    ]
    assert candidates
    assert any(
        candidate["trace_fields"]["EntryLimit"]["allocation"]["value"] == 200.5
        for candidate in candidates
    )


def test_scheduled_missing_price_does_not_reserve_same_symbol_cap() -> None:
    starts = pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC")
    plan = _daily_plan()
    plan.scheduled_period_ends = starts[[1, 3]]
    matrices = _matrices()
    matrices["missing_px"] = np.full((4, 2), np.nan)
    options = {
        "use_prev_bar_for_entries": False,
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "working_orders_mode": "creation_time",
        "allow_multi_strategy_same_symbol": True,
        "trace_strategies": ["Missing", "Market"],
        "stats_groups": {
            "Pair": {"members": ["Missing", "Market"], "max_same_symbol": 1},
        },
    }
    portfolio = compile_portfolio(
        [
            _orders_strategy(
                "Missing", entry_time="intraday", entry_limit="missing_px",
                setup_score="2",
            ),
            _orders_strategy(
                "Market", entry_time="next_open", setup_score="1",
            ),
        ],
        matrices,
        options=options,
        initial_capital=10_000.0,
        strategy_clock_plans=(plan, plan),
        execution_bar_starts=starts,
    )
    portfolio.execution_bar_starts = starts
    assert isinstance(portfolio.strategies[0].entry_limit, PriceRows)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    market_candidates = [
        candidate
        for record in state.allocator_trace
        if record.get("event_type") == "allocation"
        and record.get("strategy") == "Market"
        for candidate in record.get("candidates", [])
    ]
    assert any(candidate["reason"] == "scheduled" for candidate in market_candidates)


def test_runtime_score_fallback_and_scheduled_target_keep_all_rows() -> None:
    fallback = _orders_strategy(
        "Fallback", setup_score="Extern(@combined, PositionSum(1))"
    )
    target = AdvancedStrategy(
        name="Target", position_mode="target", side="long",
        entry_setup="", exit_rule="", quantity_expr="target", qty_type="shares",
        entry_time="this_close", exit_time="this_close",
    )
    portfolio = compile_portfolio(
        [fallback, target], _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
        strategy_clock_plans=(_daily_plan(), _daily_plan()),
    )
    scores = portfolio.setup_scores_packed
    assert portfolio.strategies[0].setup_score_fallback_ast is not None
    assert scores.rows[0].shape == (4, 2)
    assert scores.rows[1].shape == (4, 2)
    np.testing.assert_array_equal(scores.bar_to_row, np.tile(np.arange(4), (2, 1)))
    assert scores.rows[0].dtype == scores.rows[1].dtype == np.float64


def test_bit_identical_retained_rows_share_one_readonly_array() -> None:
    plan = _daily_plan()
    common = {"entry_time": "intraday", "entry_limit": "limit_px"}
    portfolio = compile_portfolio(
        [
            _orders_strategy("A", quantity_expr="C", **common),
            _orders_strategy("B", quantity_expr="C", **common),
            _orders_strategy("Other", quantity_expr="C + 1", setup_score="score + 1", **common),
        ],
        _matrices(),
        options={"use_prev_bar_for_entries": False, "entry_quantity_expr_timing": "setup_bar"},
        initial_capital=10_000.0,
        strategy_clock_plans=(plan, plan, plan),
    )
    a, b, other = portfolio.strategies
    assert isinstance(a.quantity_matrix, ScheduledRows)
    assert a.quantity_matrix.rows is b.quantity_matrix.rows
    assert a.entry_limit.rows is b.entry_limit.rows is other.entry_limit.rows
    assert a.setup_scores is b.setup_scores
    assert a.quantity_matrix.rows is not other.quantity_matrix.rows
    assert a.setup_scores is not other.setup_scores
    for array in (a.quantity_matrix.rows, a.entry_limit.rows, a.setup_scores):
        assert not array.flags.writeable
    np.testing.assert_array_equal(
        other.quantity_matrix.rows, a.quantity_matrix.rows + 1.0
    )
    runtime_scores = portfolio.setup_scores_packed.copy()
    runtime_scores.set_row(0, 2, -np.inf)
    assert runtime_scores.rows[0] is not runtime_scores.rows[1]
    assert np.isfinite(runtime_scores.at(1, 2, 0))
    assert np.isfinite(portfolio.setup_scores_packed.at(0, 2, 0))


@pytest.mark.parametrize("setup_skip", [None, "skip", "SetupSum(1) > 1"])
@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_core_retains_static_skip_plane_only_when_used(monkeypatch, setup_skip, selector):
    from photontest.engine.core import program
    from photontest.engine.state_digest import state_digest

    captured = []
    readonly = program._readonly_program

    def capture(prog):
        captured.append((prog.SS_MAT.shape, prog.SS_SETUPSUM))
        return readonly(prog)

    monkeypatch.setattr(program, "_readonly_program", capture)
    options = {"use_prev_bar_for_entries": False, "selector_mode": selector,
               "allocator_mode": "realtest", "bar_core": "auto"}

    def simulate(core):
        portfolio = compile_portfolio(
            [_orders_strategy("A", setup_skip=setup_skip)], _matrices(),
            options=dict(options, bar_core=core), initial_capital=10_000.0,
        )
        portfolio.bar_dates = list(pd.bdate_range("2024-01-01", periods=4))
        portfolio.symbols = ["A", "B"]
        return run_simulation(portfolio, selector_mode=selector, options=dict(options, bar_core=core))

    loop, core = simulate("off"), simulate("auto")
    assert core.core_path == "core", core.core_path
    assert state_digest(loop.trades) == state_digest(core.trades)
    np.testing.assert_array_equal(loop.equity_curves, core.equity_curves)
    assert captured
    assert captured[-1][0] == ((1, 4, 2) if setup_skip == "skip" else (1, 1, 1))
    if setup_skip and "SetupSum" in setup_skip and selector == "realtest":
        assert captured[-1][1]
