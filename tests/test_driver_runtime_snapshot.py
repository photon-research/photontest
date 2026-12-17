from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.driver_runtime import (
    StrategyRuntimeSnapshotMemo,
    aggregate_runtime_trade_stat,
    build_runtime_symbol_bar_context,
    build_runtime_expression_base_data,
    build_runtime_symbol_context_data,
    build_runtime_trade_context_data,
    build_runtime_symbol_views,
    build_runtime_trade_bar_context,
    coerce_runtime_trade_count,
    coerce_runtime_float_option,
    coerce_runtime_int_option,
    compute_runtime_formula_fill_price,
    compute_runtime_unrealized_from_matrix,
    compute_runtime_unrealized_values,
    compute_strategy_runtime_snapshot,
    format_runtime_warning,
    resolve_runtime_strategy_cash,
    resolve_runtime_trade_excursion_values,
    resolve_runtime_allocation_percentages,
    resolve_runtime_exposure_cap_value,
    resolve_runtime_formula_bar_for_mode,
    runtime_expression_text,
    select_runtime_trade_records,
)


def test_strategy_runtime_snapshot_shared_cash_long_aggregates_pnl_extremes_and_drawdown():
    snapshot = compute_strategy_runtime_snapshot(
        active=np.array([True, True, False]),
        shares=np.array([2.0, 1.0, 99.0]),
        fill_price_exec=np.array([10.0, 20.0, 30.0]),
        close_px=np.array([15.0, 15.0, 999.0]),
        high_px=np.array([18.0, 21.0, 999.0]),
        low_px=np.array([9.0, 14.0, 999.0]),
        side=1,
        shared_cash=True,
        strategy_cash=None,
        per_strategy_initial_capital=1_000.0,
        realized_pnl=50.0,
        strategy_equity_peak=1_100.0,
        strategy_drawdown_bars=3,
    )

    assert snapshot.strategy_m2m == 5.0
    assert snapshot.strategy_mae == -8.0
    assert snapshot.strategy_mfe == 17.0
    assert snapshot.strategy_equity == 1_055.0
    assert snapshot.strategy_drawdown_dollars == 45.0
    assert snapshot.strategy_drawdown_pct == 45.0 / 1_100.0
    assert snapshot.strategy_drawdown_bars == 4
    assert snapshot.as_tuple() == (
        snapshot.strategy_m2m,
        snapshot.strategy_mae,
        snapshot.strategy_mfe,
        snapshot.strategy_equity,
        snapshot.strategy_drawdown_pct,
        snapshot.strategy_drawdown_dollars,
        snapshot.strategy_drawdown_bars,
    )


def test_strategy_runtime_snapshot_scales_price_sums_by_point_value():
    # SSS-4: realized PnL and cash are in money (point-value scaled), so M2M, MAE, MFE and the
    # separate-account position value must be too, or StrategyEquity mixes units on futures.
    common = dict(
        active=np.array([True, True]),
        shares=np.array([2.0, 1.0]),
        fill_price_exec=np.array([10.0, 20.0]),
        close_px=np.array([15.0, 15.0]),
        high_px=np.array([18.0, 21.0]),
        low_px=np.array([9.0, 14.0]),
        side=1,
        per_strategy_initial_capital=1_000.0,
        realized_pnl=50.0,
        strategy_equity_peak=0.0,
        strategy_drawdown_bars=0,
        point_value=50.0,
    )
    shared = compute_strategy_runtime_snapshot(shared_cash=True, strategy_cash=None, **common)
    assert (shared.strategy_m2m, shared.strategy_mae, shared.strategy_mfe) == (250.0, -400.0, 850.0)
    assert shared.strategy_equity == 1_000.0 + 50.0 + 250.0

    separate = compute_strategy_runtime_snapshot(shared_cash=False, strategy_cash=100.0, **common)
    assert separate.strategy_equity == 100.0 + 45.0 * 50.0


def test_strategy_runtime_snapshot_nonshared_cash_short_uses_position_value_equity():
    snapshot = compute_strategy_runtime_snapshot(
        active=np.array([True, True]),
        shares=np.array([3.0, 2.0]),
        fill_price_exec=np.array([100.0, 50.0]),
        close_px=np.array([90.0, 55.0]),
        high_px=np.array([105.0, 60.0]),
        low_px=np.array([80.0, 40.0]),
        side=-1,
        shared_cash=False,
        strategy_cash=1_000.0,
        per_strategy_initial_capital=0.0,
        realized_pnl=0.0,
        strategy_equity_peak=650.0,
        strategy_drawdown_bars=1,
    )

    assert snapshot.strategy_m2m == 20.0
    assert snapshot.strategy_mae == -35.0
    assert snapshot.strategy_mfe == 80.0
    assert snapshot.strategy_equity == 620.0
    assert snapshot.strategy_drawdown_dollars == 30.0
    assert snapshot.strategy_drawdown_pct == 30.0 / 650.0
    assert snapshot.strategy_drawdown_bars == 2


def test_strategy_runtime_snapshot_skips_zero_nonfinite_and_resets_drawdown_at_new_peak():
    snapshot = compute_strategy_runtime_snapshot(
        active=np.array([True, True, True, False]),
        shares=np.array([0.0, 2.0, 3.0, 4.0]),
        fill_price_exec=np.array([10.0, np.nan, 5.0, 1.0]),
        close_px=np.array([20.0, 30.0, np.nan, 999.0]),
        high_px=np.array([25.0, 35.0, 7.0, 999.0]),
        low_px=np.array([15.0, 20.0, 4.0, 999.0]),
        side=1,
        shared_cash=True,
        strategy_cash=None,
        per_strategy_initial_capital=500.0,
        realized_pnl=25.0,
        strategy_equity_peak=400.0,
        strategy_drawdown_bars=9,
    )

    assert snapshot.strategy_m2m == 0.0
    assert snapshot.strategy_mae == -3.0
    assert snapshot.strategy_mfe == 6.0
    assert snapshot.strategy_equity == 525.0
    assert snapshot.strategy_drawdown_dollars == 0.0
    assert snapshot.strategy_drawdown_pct == 0.0
    assert snapshot.strategy_drawdown_bars == 0


def test_strategy_runtime_snapshot_memo_caches_resolves_current_bar_and_falls_back():
    memo = StrategyRuntimeSnapshotMemo()
    compute_calls: list[tuple[int, int]] = []
    fallback_calls: list[int] = []

    def compute(strategy_index: int, bar_index: int):
        compute_calls.append((strategy_index, bar_index))
        return (
            float(strategy_index),
            0.0,
            0.0,
            float(bar_index),
            0.0,
            0.0,
            0,
        )

    def fallback(strategy_index: int):
        fallback_calls.append(strategy_index)
        return (
            0.0,
            0.0,
            0.0,
            100.0 + strategy_index,
            0.25,
            12.0,
            3,
        )

    first = memo.get_or_compute(
        2,
        -1,
        current_bar=7,
        n_bars=10,
        compute=compute,
        fallback=fallback,
    )
    second = memo.get_or_compute(
        2,
        -1,
        current_bar=8,
        n_bars=10,
        compute=compute,
        fallback=fallback,
    )
    assert first == (2.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0)
    assert second == first
    assert compute_calls == [(2, 7)]
    assert fallback_calls == []

    invalid = memo.get_or_compute(
        2,
        99,
        current_bar=7,
        n_bars=10,
        compute=compute,
        fallback=fallback,
    )
    invalid_cached = memo.get_or_compute(
        2,
        99,
        current_bar=7,
        n_bars=10,
        compute=compute,
        fallback=fallback,
    )
    assert invalid == (0.0, 0.0, 0.0, 102.0, 0.25, 12.0, 3)
    assert invalid_cached == invalid
    assert compute_calls == [(2, 7)]
    assert fallback_calls == [2]

    memo.clear()
    refreshed = memo.get_or_compute(
        2,
        -1,
        current_bar=8,
        n_bars=10,
        compute=compute,
        fallback=fallback,
    )
    assert refreshed == (2.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0)
    assert compute_calls == [(2, 7), (2, 8)]


def test_runtime_strategy_cash_selects_shared_or_per_strategy_cash():
    assert (
        resolve_runtime_strategy_cash(
            shared_cash=True,
            cash=np.array([1_000.0], dtype=np.float64),
            cash_strat=np.array([10.0, 20.0], dtype=np.float64),
            strategy_index=1,
        )
        == 1_000.0
    )
    assert (
        resolve_runtime_strategy_cash(
            shared_cash=False,
            cash=np.array([1_000.0], dtype=np.float64),
            cash_strat=np.array([10.0, 20.0], dtype=np.float64),
            strategy_index=1,
        )
        == 20.0
    )
    with pytest.raises(AssertionError):
        resolve_runtime_strategy_cash(
            shared_cash=False,
            cash=np.array([1_000.0], dtype=np.float64),
            cash_strat=None,
            strategy_index=0,
        )


def test_runtime_trade_excursion_values_respect_tracking_flag_and_state_arrays():
    trade_mae = np.array([[0.0, -2.5], [-1.0, -4.0]], dtype=np.float64)
    trade_mfe = np.array([[0.0, 7.5], [2.0, 9.0]], dtype=np.float64)

    assert resolve_runtime_trade_excursion_values(
        track_excursions=False,
        trade_mae=trade_mae,
        trade_mfe=trade_mfe,
        strategy_index=1,
        symbol_index=1,
    ) == (0.0, 0.0)
    assert resolve_runtime_trade_excursion_values(
        track_excursions=True,
        trade_mae=trade_mae,
        trade_mfe=trade_mfe,
        strategy_index=1,
        symbol_index=1,
    ) == (-4.0, 9.0)
    with pytest.raises(AssertionError):
        resolve_runtime_trade_excursion_values(
            track_excursions=True,
            trade_mae=None,
            trade_mfe=trade_mfe,
            strategy_index=0,
            symbol_index=0,
        )


def test_runtime_unrealized_values_preserve_driver_edge_cases():
    long_pnl, long_pct = compute_runtime_unrealized_values(
        position_shares=2.0,
        fill_price=10.0,
        mark_price=13.0,
        side=1,
    )
    assert long_pnl == 6.0
    assert np.isclose(long_pct, 0.3)

    short_pnl, short_pct = compute_runtime_unrealized_values(
        position_shares=3.0,
        fill_price=10.0,
        mark_price=7.0,
        side=-1,
    )
    assert short_pnl == 9.0
    assert np.isclose(short_pct, 0.3)

    assert compute_runtime_unrealized_values(
        position_shares=0.0,
        fill_price=10.0,
        mark_price=12.0,
        side=1,
    ) == (0.0, 0.0)
    assert compute_runtime_unrealized_values(
        position_shares=2.0,
        fill_price=np.nan,
        mark_price=12.0,
        side=1,
    ) == (0.0, 0.0)
    assert compute_runtime_unrealized_values(
        position_shares=2.0,
        fill_price=10.0,
        mark_price=np.inf,
        side=1,
    ) == (0.0, 0.0)
    assert compute_runtime_unrealized_values(
        position_shares=4.0,
        fill_price=0.0,
        mark_price=5.0,
        side=1,
    ) == (20.0, 0.0)


def test_runtime_unrealized_from_matrix_resolves_formula_bar_and_invalid_marks():
    close_matrix = np.array(
        [
            [10.0, 20.0],
            [11.0, 22.0],
            [12.0, 24.0],
        ],
        dtype=np.float64,
    )

    current_pnl, current_pct = compute_runtime_unrealized_from_matrix(
        close_matrix=close_matrix,
        symbol_index=1,
        current_bar=1,
        formula_bar=-1,
        position_shares=2.0,
        fill_price=20.0,
        side=1,
    )
    assert current_pnl == 4.0
    assert np.isclose(current_pct, 0.1)

    formula_pnl, formula_pct = compute_runtime_unrealized_from_matrix(
        close_matrix=close_matrix,
        symbol_index=1,
        current_bar=1,
        formula_bar=2,
        position_shares=3.0,
        fill_price=20.0,
        side=-1,
    )
    assert formula_pnl == -12.0
    assert np.isclose(formula_pct, -0.2)

    assert compute_runtime_unrealized_from_matrix(
        close_matrix=close_matrix,
        symbol_index=1,
        current_bar=1,
        formula_bar=99,
        position_shares=2.0,
        fill_price=20.0,
        side=1,
    ) == (0.0, 0.0)
    assert compute_runtime_unrealized_from_matrix(
        close_matrix=close_matrix,
        symbol_index=9,
        current_bar=1,
        formula_bar=-1,
        position_shares=2.0,
        fill_price=20.0,
        side=1,
    ) == (0.0, 0.0)
    assert compute_runtime_unrealized_from_matrix(
        close_matrix=close_matrix,
        symbol_index=1,
        current_bar=1,
        formula_bar=-1,
        position_shares=0.0,
        fill_price=20.0,
        side=1,
    ) == (0.0, 0.0)


def test_runtime_formula_fill_price_prefers_exec_only_when_configured_and_finite():
    assert (
        compute_runtime_formula_fill_price(
            fill_price=101.0,
            fill_price_exec=100.5,
            prefer_exec=True,
        )
        == 100.5
    )
    assert (
        compute_runtime_formula_fill_price(
            fill_price=101.0,
            fill_price_exec=np.nan,
            prefer_exec=True,
        )
        == 101.0
    )
    assert (
        compute_runtime_formula_fill_price(
            fill_price=101.0,
            fill_price_exec=np.inf,
            prefer_exec=True,
        )
        == 101.0
    )
    assert (
        compute_runtime_formula_fill_price(
            fill_price=101.0,
            fill_price_exec=100.5,
            prefer_exec=False,
        )
        == 101.0
    )


def test_runtime_formula_bar_for_mode_preserves_driver_timing_semantics():
    assert resolve_runtime_formula_bar_for_mode(None, current_bar=5) is None
    assert resolve_runtime_formula_bar_for_mode("this_close", current_bar=5) == 5
    assert resolve_runtime_formula_bar_for_mode("intraday", current_bar=5) == 5
    assert resolve_runtime_formula_bar_for_mode("next_open", current_bar=5) == 4
    assert resolve_runtime_formula_bar_for_mode("next_close", current_bar=5) == 4
    assert resolve_runtime_formula_bar_for_mode("next_open", current_bar=0) is None
    assert resolve_runtime_formula_bar_for_mode("next_close", current_bar=0) is None
    assert resolve_runtime_formula_bar_for_mode("unsupported", current_bar=5) is None


def test_runtime_expression_base_data_preserves_runtime_aliases():
    data = build_runtime_expression_base_data(
        bars_held=3,
        fill_price=12.5,
        is_exit=1.0,
        unrealized_pnl=4.0,
        unrealized_pct=0.08,
        net_exp=101.0,
        long_exp=80.0,
        short_exp=-21.0,
        gross_exp=101.0,
        pos_count=5,
        pending_count=2,
        equity=1_250.0,
        cash=300.0,
        core_pnl=17.0,
        strategy_equity=450.0,
        strategy_drawdown=0.1,
        strategy_m2m=9.0,
        strategy_mae=-6.0,
        strategy_mfe=14.0,
        strategy_drawdown_dlr=45.0,
        strategy_drawdown_bars=7,
        strategy_bars_per_year=252.0,
        strategy_bars_per_quarter=63.0,
        strategy_bars_per_month=21.0,
        strategy_bars_per_week=5.0,
        strategy_entries=11.0,
        strategy_exits=8.0,
        strategy_wins=6.0,
        strategy_losses=2.0,
        strategy_win_pct=0.75,
        strategy_loss_pct=0.25,
        strategy_win_pct_alloc=0.7,
        strategy_loss_pct_alloc=0.3,
        t_profit=99.0,
        t_bars_held=12,
        exit_num=2,
        fill_qty=40.0,
        mae=-2.5,
        mfe=7.5,
        high_since_entry=15.0,
        low_since_entry=10.0,
        close_high_since_entry=14.0,
        close_low_since_entry=11.0,
        position_shares=40.0,
    )

    assert data["bars_held"] == data["barsheld"] == 3.0
    assert data["fill_price"] == data["fillprice"] == data["FillPrice"] == 12.5
    assert data["unrealized_pnl"] == data["unrealizedpnl"] == 4.0
    assert data["unrealized_pct"] == data["unrealizedpct"] == 0.08
    assert data["NetExp"] == 101.0
    assert data["LongExp"] == 80.0
    assert data["ShortExp"] == -21.0
    assert data["GrossExp"] == 101.0
    assert data["PosCount"] == 5.0
    assert data["PendingCount"] == 2.0
    assert data["Equity"] == 1_250.0
    assert data["Cash"] == 300.0
    assert data["CorePnL"] == 17.0
    assert (
        data["StrategyEquity"]
        == data["strategy_equity"]
        == data["strat_equity"]
        == 450.0
    )
    assert (
        data["StrategyDrawdown"]
        == data["strategy_drawdown"]
        == data["strat_drawdown"]
        == 0.1
    )
    assert data["StrategyM2M"] == data["strategy_m2m"] == data["strat_m2m"] == 9.0
    assert data["StrategyMAE"] == data["strategy_mae"] == data["strat_mae"] == -6.0
    assert data["StrategyMFE"] == data["strategy_mfe"] == data["strat_mfe"] == 14.0
    assert (
        data["StrategyDrawdownDlr"]
        == data["strategy_drawdown_dlr"]
        == data["strat_drawdown_dlr"]
        == 45.0
    )
    assert (
        data["StrategyDrawdownBars"]
        == data["strategy_drawdown_bars"]
        == data["strat_drawdown_bars"]
        == 7.0
    )
    assert (
        data["StrategyBarsPerYear"]
        == data["strategy_bars_per_year"]
        == data["strat_bars_per_year"]
        == 252.0
    )
    assert (
        data["StrategyBarsPerQuarter"]
        == data["strategy_bars_per_quarter"]
        == data["strat_bars_per_quarter"]
        == 63.0
    )
    assert (
        data["StrategyBarsPerMonth"]
        == data["strategy_bars_per_month"]
        == data["strat_bars_per_month"]
        == 21.0
    )
    assert (
        data["StrategyBarsPerWeek"]
        == data["strategy_bars_per_week"]
        == data["strat_bars_per_week"]
        == 5.0
    )
    assert (
        data["StrategyWinPctAlloc"]
        == data["strategy_win_pct_alloc"]
        == data["strat_win_pct_alloc"]
        == 0.7
    )
    assert (
        data["StrategyLossPctAlloc"]
        == data["strategy_loss_pct_alloc"]
        == data["strat_loss_pct_alloc"]
        == 0.3
    )
    assert data["t_profit"] == data["tprofit"] == data["last_trade_profit"] == 99.0
    assert (
        data["t_bars_held"] == data["tbarsheld"] == data["last_trade_bars_held"] == 12.0
    )
    assert data["exit_num"] == data["exitnum"] == 2.0
    assert data["fill_qty"] == data["fillqty"] == 40.0
    assert data["mae"] == -2.5
    assert data["mfe"] == 7.5
    assert (
        data["high_since_entry"]
        == data["highsinceentry"]
        == data["highest_since_entry"]
        == 15.0
    )
    assert (
        data["low_since_entry"]
        == data["lowsinceentry"]
        == data["lowest_since_entry"]
        == 10.0
    )
    assert data["close_high_since_entry"] == data["closehighsinceentry"] == 14.0
    assert data["close_low_since_entry"] == data["closelowsinceentry"] == 11.0
    assert (
        data["position_shares"]
        == data["positionshares"]
        == data["Shares"]
        == data["shares"]
        == 40.0
    )


def test_runtime_symbol_context_data_overlays_scalars_and_overrides_position_aliases():
    base_data = {
        "seed": 1.0,
        "bars_held": 1.0,
        "fill_price": 2.0,
        "side": 99.0,
        "symbol": -1.0,
        "is_exit": 0.0,
    }
    symbol_scalars = {"Close": 42.0, "Tradable": True}

    data = build_runtime_symbol_context_data(
        base_data=base_data,
        symbol_scalars=symbol_scalars,
        bars_held=5,
        fill_price=20.0,
        position_shares=7.0,
        side=-1.0,
        symbol_index=3,
        is_exit=1.0,
    )

    assert base_data == {
        "seed": 1.0,
        "bars_held": 1.0,
        "fill_price": 2.0,
        "side": 99.0,
        "symbol": -1.0,
        "is_exit": 0.0,
    }
    assert data["seed"] == 1.0
    assert data["Close"] == 42.0
    assert data["Tradable"] is True
    assert data["bars_held"] == data["barsheld"] == 5.0
    assert data["fill_price"] == data["fillprice"] == data["FillPrice"] == 20.0
    assert (
        data["position_shares"]
        == data["positionshares"]
        == data["Shares"]
        == data["shares"]
        == 7.0
    )
    assert data["side"] == data["Side"] == -1.0
    assert data["symbol"] == data["Symbol"] == 3.0
    assert data["is_exit"] == data["isexit"] == 1.0


def test_runtime_trade_count_and_record_selection_preserve_driver_semantics():
    assert coerce_runtime_trade_count(np.nan) is None
    assert coerce_runtime_trade_count(0.0) is None
    assert coerce_runtime_trade_count(-2.0) is None
    assert coerce_runtime_trade_count(2.9) == 2
    assert coerce_runtime_trade_count(True) == 1

    rec_a = {"symbol_idx": 1, "pnl": 10.0}
    rec_b = {"symbol_idx": 2, "pnl": 20.0}
    rec_c = {"symbol_idx": 1, "pnl": 30.0}
    records = [rec_a, "skip-me", rec_b, rec_c]

    assert select_runtime_trade_records(records) == [rec_a, rec_b, rec_c]
    assert select_runtime_trade_records(records, count_limit=2) == [rec_b, rec_c]
    assert select_runtime_trade_records(records, symbol_filter=1) == [rec_a, rec_c]
    assert select_runtime_trade_records(
        records,
        symbol_filter=1,
        count_limit=1,
    ) == [rec_c]
    assert select_runtime_trade_records(records, symbol_filter=99) == []


def test_runtime_float_option_coercion_returns_warning_payload_for_invalid_values():
    value, warning = coerce_runtime_float_option(
        {"max_net_exposure": "bad"},
        key="max_net_exposure",
        default=float("inf"),
        handler="exposure_option",
        fallback_action="fallback_to_default_exposure_cap",
    )

    assert value == float("inf")
    assert warning is not None
    assert warning.handler == "exposure_option"
    assert warning.fallback_action == "fallback_to_default_exposure_cap"
    assert warning.exception_type == "ValueError"
    assert warning.expression == "max_net_exposure"
    assert "could not convert string to float" in warning.message
    assert warning.as_emit_kwargs() == {
        "handler": "exposure_option",
        "fallback_action": "fallback_to_default_exposure_cap",
        "message": warning.message,
        "exception_type": "ValueError",
        "expression": "max_net_exposure",
    }

    low_value, low_warning = coerce_runtime_float_option(
        {"qty_round_step": -0.01},
        key="qty_round_step",
        default=0.0,
        handler="qty_round_step_option",
        fallback_action="fallback_to_zero_qty_round_step",
        minimum=0.0,
    )
    assert low_value == 0.0
    assert low_warning is not None
    assert low_warning.exception_type == "InvalidOptionValue"
    assert low_warning.message == "qty_round_step resolved below minimum 0.0 (-0.01)"

    valid_value, valid_warning = coerce_runtime_float_option(
        {"max_net_exposure": float("inf")},
        key="max_net_exposure",
        default=1.0,
        handler="exposure_option",
        fallback_action="fallback_to_default_exposure_cap",
        allow_pos_inf=True,
    )
    assert valid_value == float("inf")
    assert valid_warning is None


def test_runtime_int_option_coercion_preserves_raw_value_override_and_warnings():
    value, warning = coerce_runtime_int_option(
        {"start_idx": 3},
        key="start_idx",
        default=0,
        handler="start_idx_option",
        fallback_action="fallback_to_zero_start_idx",
        minimum=0,
        raw_value=7.9,
    )
    assert value == 7
    assert warning is None

    value, warning = coerce_runtime_int_option(
        {"entry_order_days": -1},
        key="entry_order_days",
        default=1,
        handler="entry_order_days_option",
        fallback_action="fallback_to_default_entry_order_days",
        minimum=0,
    )
    assert value == 1
    assert warning is not None
    assert warning.handler == "entry_order_days_option"
    assert warning.exception_type == "InvalidOptionValue"
    assert warning.expression == "entry_order_days"
    assert warning.message == "entry_order_days resolved below minimum 0 (-1)"


def test_runtime_exposure_cap_value_resolves_vectors_and_warning_payloads():
    fallback_value, fallback_warning = resolve_runtime_exposure_cap_value(
        cap_name="basemaxexposure",
        bar_index=2,
        scalar_value=1.5,
        vector_value=np.array([0.75, np.inf, -0.25], dtype=np.float64),
        warning_symbol_index=0,
    )
    assert fallback_value == 1.5
    assert fallback_warning is not None
    assert fallback_warning.as_emit_kwargs() == {
        "handler": "exposure_cap_value",
        "fallback_action": "fallback_to_scalar_exposure_cap",
        "message": "basemaxexposure[2] resolved to invalid exposure cap (-0.25)",
        "exception_type": "InvalidExposureCap",
        "expression": "basemaxexposure",
        "symbol_index": 0,
        "bar_index": 2,
    }

    valid_value, valid_warning = resolve_runtime_exposure_cap_value(
        cap_name="basemaxexposure",
        bar_index=1,
        scalar_value=1.5,
        vector_value=np.array([0.75, np.inf, -0.25], dtype=np.float64),
    )
    assert valid_value == float("inf")
    assert valid_warning is None

    scalar_value, scalar_warning = resolve_runtime_exposure_cap_value(
        cap_name="basemaxexposure",
        bar_index=9,
        scalar_value=1.5,
        vector_value=np.array([0.75], dtype=np.float64),
    )
    assert scalar_value == 1.5
    assert scalar_warning is None


def test_runtime_expression_text_normalizes_optional_strategy_attributes():
    class StrategyLike:
        entry_skip = "  C > O  "
        setup_skip = "   "
        quantity_expr = 3.0

    strategy = StrategyLike()

    assert runtime_expression_text(strategy, "entry_skip") == "C > O"
    assert runtime_expression_text(strategy, "setup_skip") is None
    assert runtime_expression_text(strategy, "quantity_expr") is None
    assert runtime_expression_text(strategy, "missing") is None


def test_format_runtime_warning_preserves_driver_message_shape():
    message = format_runtime_warning(
        {
            "stage": "runtime",
            "handler": "exit_rule_eval",
            "exception_type": "ValueError",
            "strategy": "mean_reversion",
            "symbol": "AAA",
            "bar": 12,
            "expression": "C > O",
            "fallback_action": "fallback_to_no_exit",
            "message": "bad expression",
        }
    )

    assert message == (
        "runtime/exit_rule_eval: ValueError | strategy=mean_reversion | "
        "symbol=AAA | bar=12 | expression='C > O' | "
        "fallback=fallback_to_no_exit | message=bad expression"
    )


def test_format_runtime_warning_defaults_and_omits_blank_optional_fields():
    message = format_runtime_warning(
        {
            "strategy": "",
            "symbol": None,
            "bar": None,
            "expression": "",
            "message": "   ",
        }
    )

    assert message == "runtime/unknown: Exception | fallback=continued"


def test_runtime_trade_stat_aggregation_ignores_nonfinite_values_and_validates_name():
    values = [1.0, np.nan, 3.0, np.inf]

    assert aggregate_runtime_trade_stat("TradeStatSum", values) == 4.0
    assert aggregate_runtime_trade_stat("TradeStatAvg", values) == 2.0
    assert aggregate_runtime_trade_stat("TradeStatMin", values) == 1.0
    assert aggregate_runtime_trade_stat("TradeStatMax", values) == 3.0
    assert aggregate_runtime_trade_stat("TradeStatStdDev", values) == pytest.approx(
        np.std([1.0, 3.0], ddof=0)
    )
    assert aggregate_runtime_trade_stat("TradeStatSum", [np.nan, np.inf]) == 0.0
    assert aggregate_runtime_trade_stat("TradeStatAvg", []) == 0.0
    with pytest.raises(ValueError, match="Unsupported trade statistic function"):
        aggregate_runtime_trade_stat("TradeStatMedian", values)


def test_runtime_trade_context_data_preserves_trade_aliases_and_defaults():
    base_data = {"seed": 1.0, "T.Profit": -999.0}
    trade_record = {
        "pnl": 12.0,
        "net_pct": 0.12,
        "bars": 4,
        "entry_price": 100.0,
        "exit_price": 112.0,
        "shares": 3.0,
        "qty_out": 2.0,
        "side": -1,
        "entry_commission": 0.5,
        "commission": 0.75,
        "entry_date": 20260102.0,
        "exit_date": 20260106.0,
        "fraction": 0.25,
        "mae": -2.0,
        "mfe": 5.0,
    }

    data = build_runtime_trade_context_data(
        base_data=base_data,
        trade_record=trade_record,
    )

    assert base_data == {"seed": 1.0, "T.Profit": -999.0}
    assert data["seed"] == 1.0
    assert data["T.Profit"] == data["t_profit"] == 12.0
    assert data["T.NetPct"] == data["t_net_pct"] == 0.12
    assert data["T.Bars"] == data["t_bars"] == 4.0
    assert data["T.BarsHeld"] == data["t_bars_held"] == 4.0
    assert data["T.PriceIn"] == data["entry_price"] == 100.0
    assert data["T.PriceOut"] == data["exit_price"] == 112.0
    assert data["T.QtyIn"] == data["qty_in"] == 3.0
    assert data["T.QtyOut"] == data["qty_out"] == 2.0
    assert data["T.Side"] == -1.0
    assert data["T.CommIn"] == data["entry_commission"] == 0.5
    assert data["T.CommOut"] == data["exit_commission"] == 0.75
    assert data["T.DateIn"] == 20260102.0
    assert data["T.DateOut"] == 20260106.0
    assert data["T.Fraction"] == data["trade_fraction"] == 0.25
    assert data["T.MAE"] == data["trade_mae"] == -2.0
    assert data["T.MFE"] == data["trade_mfe"] == 5.0

    default_data = build_runtime_trade_context_data(
        base_data={},
        trade_record={},
    )
    assert default_data["T.Profit"] == default_data["t_profit"] == 0.0
    assert default_data["T.NetPct"] == default_data["t_net_pct"] == 0.0
    assert default_data["T.Bars"] == default_data["t_bars"] == 0.0
    assert np.isnan(default_data["T.PriceIn"])
    assert np.isnan(default_data["T.PriceOut"])
    assert default_data["T.QtyIn"] == default_data["qty_in"] == 0.0
    assert default_data["T.QtyOut"] == default_data["qty_out"] == 0.0
    assert default_data["T.Side"] == 0.0
    assert default_data["T.CommIn"] == default_data["entry_commission"] == 0.0
    assert default_data["T.CommOut"] == default_data["exit_commission"] == 0.0
    assert np.isnan(default_data["T.DateIn"])
    assert np.isnan(default_data["T.DateOut"])
    assert default_data["T.Fraction"] == default_data["trade_fraction"] == 0.0
    assert np.isnan(default_data["T.MAE"])
    assert np.isnan(default_data["T.MFE"])


def test_runtime_trade_context_can_preserve_photon_legacy_alias_units() -> None:
    data = build_runtime_trade_context_data(
        base_data={"t_profit": 0.10, "entry_price": 200.0},
        trade_record={"pnl": 12.0, "entry_price": 100.0, "bars": 4},
        include_legacy_aliases=False,
    )

    assert data["T.Profit"] == 12.0
    assert data["T.PriceIn"] == 100.0
    assert data["t_profit"] == 0.10
    assert data["entry_price"] == 200.0


def test_runtime_symbol_views_slices_arrays_and_coerces_bar_scalars():
    price_matrix = np.array(
        [
            [10.0, 20.0],
            [11.0, 21.0],
            [12.0, 22.0],
        ],
        dtype=np.float64,
    )
    bool_matrix = np.array(
        [
            [True, False],
            [False, True],
            [True, True],
        ],
        dtype=np.bool_,
    )
    one_dim_float = np.array([1.5, 2.5, 3.5], dtype=np.float64)
    one_dim_bool = np.array([True, False, True], dtype=np.bool_)
    matrices = {
        "C": price_matrix,
        "can_trade": bool_matrix,
        "cash_flow": one_dim_float,
        "rebalance": one_dim_bool,
        "wrong_len": np.array([1.0, 2.0]),
        "three_dim": np.zeros((3, 2, 1), dtype=np.float64),
        "not_array": [1.0, 2.0, 3.0],
    }

    arrays, scalars = build_runtime_symbol_views(
        matrices=matrices,
        symbol_index=1,
        n_bars=3,
        bar_index=1,
    )

    assert set(arrays) == {"C", "can_trade", "cash_flow", "rebalance"}
    np.testing.assert_array_equal(arrays["C"], np.array([20.0, 21.0, 22.0]))
    np.testing.assert_array_equal(
        arrays["can_trade"],
        np.array([False, True, True], dtype=np.bool_),
    )
    np.testing.assert_array_equal(arrays["cash_flow"], one_dim_float)
    np.testing.assert_array_equal(arrays["rebalance"], one_dim_bool)
    assert scalars == {
        "C": 21.0,
        "can_trade": True,
        "cash_flow": 2.5,
        "rebalance": False,
    }

    invalid_arrays, invalid_scalars = build_runtime_symbol_views(
        matrices=matrices,
        symbol_index=9,
        n_bars=3,
        bar_index=1,
    )
    assert set(invalid_arrays) == {"cash_flow", "rebalance"}
    assert invalid_scalars == {"cash_flow": 2.5, "rebalance": False}


def test_runtime_symbol_bar_context_constructs_context_without_mutating_base_data():
    matrices = {
        "C": np.array(
            [
                [10.0, 20.0],
                [11.0, 21.0],
                [12.0, 22.0],
            ],
            dtype=np.float64,
        ),
        "can_trade": np.array(
            [
                [True, False],
                [True, True],
                [False, True],
            ],
            dtype=np.bool_,
        ),
    }
    base_data = {"seed": 1.0, "bars_held": 99.0, "C": -1.0}
    metadata = {"this_ctx": object(), "positionsum_callback": object()}

    ctx = build_runtime_symbol_bar_context(
        matrices=matrices,
        base_data=base_data,
        symbol_index=1,
        n_bars=3,
        bar_index=1,
        bars_held=5,
        fill_price=22.5,
        position_shares=7.0,
        side=-1.0,
        is_exit=1.0,
        metadata=metadata,
    )

    assert base_data == {"seed": 1.0, "bars_held": 99.0, "C": -1.0}
    assert ctx.bar == 1
    assert ctx.data["seed"] == 1.0
    assert ctx.data["C"] == 21.0
    assert ctx.data["can_trade"] is True
    assert ctx.data["bars_held"] == ctx.data["barsheld"] == 5.0
    assert (
        ctx.data["fill_price"] == ctx.data["fillprice"] == ctx.data["FillPrice"] == 22.5
    )
    assert ctx.data["Shares"] == ctx.data["shares"] == 7.0
    assert ctx.data["side"] == ctx.data["Side"] == -1.0
    assert ctx.data["symbol"] == ctx.data["Symbol"] == 1.0
    assert ctx.data["is_exit"] == ctx.data["isexit"] == 1.0
    np.testing.assert_array_equal(ctx.data_arrays["C"], np.array([20.0, 21.0, 22.0]))
    np.testing.assert_array_equal(
        ctx.data_arrays["can_trade"],
        np.array([False, True, True], dtype=np.bool_),
    )
    assert ctx.metadata == metadata
    assert ctx.metadata is not metadata


def test_runtime_symbol_bar_context_reuses_static_views_but_rebuilds_dynamic_data():
    matrices = {
        "C": np.array([[10.0], [11.0]], dtype=np.float64),
        "can_trade": np.array([[False], [True]], dtype=np.bool_),
    }
    symbol_views = build_runtime_symbol_views(
        matrices=matrices,
        symbol_index=0,
        n_bars=2,
        bar_index=1,
    )

    first = build_runtime_symbol_bar_context(
        matrices={},
        base_data={"live_value": 1.0},
        symbol_index=0,
        n_bars=2,
        bar_index=1,
        bars_held=2,
        fill_price=10.0,
        position_shares=3.0,
        side=1.0,
        is_exit=0.0,
        metadata={"scope_members": (0,)},
        prebuilt_views=symbol_views,
    )
    second = build_runtime_symbol_bar_context(
        matrices={},
        base_data={"live_value": 2.0},
        symbol_index=0,
        n_bars=2,
        bar_index=1,
        bars_held=4,
        fill_price=12.0,
        position_shares=5.0,
        side=-1.0,
        is_exit=1.0,
        metadata={"scope_members": (1,)},
        prebuilt_views=symbol_views,
    )

    assert first.data_arrays is symbol_views[0]
    assert second.data_arrays is symbol_views[0]
    assert first.data is not second.data
    assert first.metadata is not second.metadata
    assert first.data["C"] == second.data["C"] == 11.0
    assert first.data["can_trade"] is second.data["can_trade"] is True
    assert first.data["live_value"] == 1.0
    assert second.data["live_value"] == 2.0
    assert first.data["Shares"] == 3.0
    assert second.data["Shares"] == 5.0
    first.data["C"] = -1.0
    first.metadata["scope_members"] = ()
    assert second.data["C"] == 11.0
    assert second.metadata["scope_members"] == (1,)


def test_runtime_trade_bar_context_overlays_trade_data_and_preserves_context_links():
    base_ctx = build_runtime_symbol_bar_context(
        matrices={"C": np.array([[10.0], [11.0]], dtype=np.float64)},
        base_data={"seed": 1.0},
        symbol_index=0,
        n_bars=2,
        bar_index=1,
        bars_held=3,
        fill_price=10.0,
        position_shares=4.0,
        side=1.0,
        is_exit=0.0,
        metadata={"tradestat_callback": object()},
    )

    trade_ctx = build_runtime_trade_bar_context(
        base_context=base_ctx,
        trade_record={"pnl": 12.0, "bars": 5, "entry_price": 9.0, "shares": 4.0},
    )

    assert trade_ctx.bar == base_ctx.bar
    assert trade_ctx.data_arrays is base_ctx.data_arrays
    assert trade_ctx.metadata is base_ctx.metadata
    assert trade_ctx.data["seed"] == 1.0
    assert trade_ctx.data["C"] == 11.0
    assert trade_ctx.data["T.Profit"] == trade_ctx.data["t_profit"] == 12.0
    assert trade_ctx.data["T.Bars"] == trade_ctx.data["t_bars"] == 5.0
    assert trade_ctx.data["T.PriceIn"] == trade_ctx.data["entry_price"] == 9.0
    assert trade_ctx.data["T.QtyOut"] == trade_ctx.data["qty_out"] == 4.0


def test_runtime_allocation_percentages_resolve_entry_exit_defaults_and_overrides():
    prev_win = np.array([0.10, 0.20], dtype=np.float64)
    prev_loss = np.array([0.30, 0.40], dtype=np.float64)
    current_win = np.array([0.50, 0.60], dtype=np.float64)
    current_loss = np.array([0.70, 0.80], dtype=np.float64)

    assert resolve_runtime_allocation_percentages(
        strategy_index=1,
        is_exit=0.0,
        prev_period_win_pct_alloc=prev_win,
        prev_period_loss_pct_alloc=prev_loss,
        current_period_win_pct_alloc=current_win,
        current_period_loss_pct_alloc=current_loss,
    ) == (0.20, 0.40)

    assert resolve_runtime_allocation_percentages(
        strategy_index=1,
        is_exit=1.0,
        prev_period_win_pct_alloc=prev_win,
        prev_period_loss_pct_alloc=prev_loss,
        current_period_win_pct_alloc=current_win,
        current_period_loss_pct_alloc=current_loss,
    ) == (0.60, 0.80)

    assert resolve_runtime_allocation_percentages(
        strategy_index=99,
        is_exit=0.0,
        prev_period_win_pct_alloc=prev_win,
        prev_period_loss_pct_alloc=prev_loss,
        current_period_win_pct_alloc=current_win,
        current_period_loss_pct_alloc=current_loss,
    ) == (0.0, 0.0)

    assert resolve_runtime_allocation_percentages(
        strategy_index=1,
        is_exit=1.0,
        prev_period_win_pct_alloc=prev_win,
        prev_period_loss_pct_alloc=prev_loss,
        current_period_win_pct_alloc=current_win,
        current_period_loss_pct_alloc=current_loss,
        win_pct_alloc=0.91,
        loss_pct_alloc=0.92,
    ) == (0.91, 0.92)


def test_runtime_symbol_views_skip_non_numeric_matrices():
    # ROLL-2: a string matrix (e.g. futures_roll_event_id) went through float(val.item())
    # and crashed every runtime AST evaluation; runtime formulas only read numbers.
    from photontest.engine.driver_runtime import build_runtime_symbol_views

    matrices = {
        "C": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "futures_roll_event_id": np.array([["", "ESH4"], ["ESM4", ""]], dtype=object),
        "label": np.array([["a", "b"], ["c", "d"]]),
    }
    arrays, scalars = build_runtime_symbol_views(matrices=matrices, symbol_index=1, n_bars=2, bar_index=1)
    assert scalars == {"C": 4.0}
    assert set(arrays) == {"C"}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_strategy_drawdown_bars_read_at_the_previous_close_is_not_counted_twice(bar_core):
    # SSS-7: a NextOpen exit rule reads the previous bar's close, which the drawdown-bar
    # counter already includes, and added one more bar: the exit decided a bar early.
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    d = 8
    c = np.array([[100.0 - i] for i in range(d)])
    o = c + 0.5
    o[0, 0] = 100.0
    entry = np.zeros((d, 1), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": o + 0.1, "L": c - 0.1, "C": c, "V": np.full((d, 1), 1e6),
            "is_in_universe": np.ones((d, 1), dtype=bool), "entry": entry}

    class S:
        name = "s"; side = "long"; max_positions = 1; qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None
        exit_rule = "StrategyDrawdownBars >= 3"

    exits = {}
    for exit_time in ("this_close", "next_open"):
        p = compile_portfolio([S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
        st = run_simulation(p, selector_mode="sequential", options={"bar_core": bar_core, "exit_time": exit_time})
        exits[exit_time] = [int(t["exit_date"]) for t in st.trades[0]]
    # the same decision bar (3): at its close, or at the next open
    assert exits == {"this_close": [3], "next_open": [4]}
