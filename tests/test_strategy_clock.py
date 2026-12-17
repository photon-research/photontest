from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy, run_backtest_advanced_fast
from photontest.app_services.adapters.photontest_adapter import build_strategy_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.config_schema import validate_portfolio_dict
from photontest.engine.expression_preparation import prepare_expressions
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.strategy_clock import (
    broadcast_completed_period_values,
    build_strategy_clock_plan,
    normalize_strategy_bar_size,
)
from photontest.shared_cache import SharedDataCache


def _df(dates: pd.DatetimeIndex, symbols=("AAA",), *, missing_end=None) -> pd.DataFrame:
    rows = []
    for date_index, date in enumerate(dates):
        for symbol_index, symbol in enumerate(symbols):
            close = 100.0 + 10.0 * symbol_index + date_index
            if missing_end == (pd.Timestamp(date), symbol):
                close = np.nan
            rows.append((date, symbol, close, close + 1, close - 1, close, 1000.0))
    return pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, None), ("", None), ("1d", "daily"), ("D", "daily"),
     ("Weekly", "weekly"), ("1w", "weekly"), ("month", "monthly"), ("1mo", "monthly")],
)
def test_normalize_strategy_bar_size(raw, expected):
    assert normalize_strategy_bar_size(raw) == expected


@pytest.mark.parametrize("raw", ["quarterly", "yearly", "1h", "m1", "business_week"])
def test_normalize_strategy_bar_size_rejects_unsupported_values(raw):
    with pytest.raises(ValueError, match="daily, weekly, or monthly"):
        normalize_strategy_bar_size(raw)


def test_weekly_plan_proves_interior_periods_and_never_guesses_trailing_period():
    dates = pd.bdate_range("2024-01-01", "2024-01-22")
    plan = build_strategy_clock_plan(dates, "weekly")

    decision_dates = list(dates[np.asarray(plan.decision_mask)])
    assert decision_dates == [
        pd.Timestamp("2024-01-05"),
        pd.Timestamp("2024-01-12"),
        pd.Timestamp("2024-01-19"),
    ]
    assert plan.next_execution_row[dates.get_loc("2024-01-19")] == dates.get_loc("2024-01-22")
    assert plan.trailing_incomplete is True
    assert plan.bars_per_year == 52.0
    assert plan.bars_per_week == 1.0


def test_completed_period_broadcast_writes_selected_columns_in_place():
    plan = build_strategy_clock_plan(pd.bdate_range("2024-01-01", periods=12), "weekly")
    periods = len(plan.period_identity)
    values = np.arange(periods * 2, dtype=np.float64).reshape(periods, 2)
    valid = np.ones((periods, 2), dtype=bool)
    valid[-1, 1] = False
    expected = broadcast_completed_period_values(values, plan, valid)
    output = np.full(expected.shape, 777.0)
    broadcast_completed_period_values(
        values, plan, valid, output=output, columns=np.array([1]),
    )
    np.testing.assert_allclose(output[:, 1], expected[:, 1], equal_nan=True)
    assert np.all(output[:, 0] == 777.0)
    broadcast_completed_period_values(
        values, plan, valid, output=output, columns=np.arange(2),
    )
    np.testing.assert_allclose(output, expected, equal_nan=True)


def test_monthly_plan_uses_month_ends_and_leaves_last_month_incomplete():
    dates = pd.bdate_range("2024-01-01", "2024-03-05")
    plan = build_strategy_clock_plan(dates, "monthly")

    assert list(dates[np.asarray(plan.decision_mask)]) == [
        pd.Timestamp("2024-01-31"),
        pd.Timestamp("2024-02-29"),
    ]
    assert plan.trailing_incomplete is True
    assert plan.bars_per_year == 12.0
    assert plan.bars_per_month == 1.0


def test_leading_partial_period_can_warm_but_cannot_decide():
    dates = pd.bdate_range("2024-01-03", "2024-01-15")
    plan = build_strategy_clock_plan(dates, "weekly")

    assert pd.Timestamp("2024-01-05") not in list(dates[np.asarray(plan.decision_mask)])
    assert pd.Timestamp("2024-01-12") in list(dates[np.asarray(plan.decision_mask)])
    assert plan.leading_incomplete is True


def test_daily_preparation_retains_identity_fast_path():
    dates = pd.bdate_range("2024-01-01", periods=10)
    cache = SharedDataCache.from_df(_df(dates))
    strategy = AdvancedStrategy(
        name="daily", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 2"
    )

    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})

    assert prepared.strategy_clock_plan is None
    assert prepared.strategies == (strategy,)


def test_strategy_config_round_trips_and_adapter_preserves_bar_size():
    config = StrategyConfig(
        name="weekly", entry_setup="C > 0", exit_rule="0", bar_size="weekly"
    )
    payload = PortfolioConfig(name="clock", strategies=[config]).to_dict()

    _normalized, notes = validate_portfolio_dict(payload)
    assert not [note for note in notes if note.level == "error"]
    restored = PortfolioConfig.from_dict(payload)
    built = build_strategy_from_config(restored.strategies[0])
    assert restored.strategies[0].bar_size == "weekly"
    assert built.bar_size == "weekly"


def test_strategy_config_validation_rejects_unsupported_non_daily_forms():
    payload = PortfolioConfig(
        name="clock",
        strategies=[StrategyConfig(
            name="weekly",
            entry_setup="C > 0",
            exit_rule="0",
            bar_size="weekly",
            entry_stop="C + 1",
        )],
    ).to_dict()

    _normalized, notes = validate_portfolio_dict(payload)
    assert any(
        note.level == "error"
        and note.path == "weekly.bar_size"
        and "market orders only" in note.message
        for note in notes
    )


def test_weekly_market_expression_is_available_only_from_decision_row():
    dates = pd.bdate_range("2024-01-01", "2024-01-22")
    cache = SharedDataCache.from_df(_df(dates))
    strategy = AdvancedStrategy(
        name="weekly",
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 2 & C > 0",
        entry_time="this_close",
        exit_time="this_close",
        bar_size="weekly",
    )

    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    plan = prepared.strategy_clock_plan[0]
    rewritten = prepared.strategies[0]

    assert rewritten.entry_setup != strategy.entry_setup
    decision_rows = np.flatnonzero(plan.decision_mask)
    assert decision_rows.tolist() == [4, 9, 14]
    for matrix in prepared.generated_matrices.values():
        if matrix.dtype == bool:
            continue
        assert not np.isfinite(matrix[: decision_rows[0]]).any()
    assert "bars_held" in rewritten.exit_rule.lower()


def test_weekly_offsets_indicators_and_library_alias_use_strategy_bars():
    dates = pd.bdate_range("2024-01-01", "2024-01-22")
    cache = SharedDataCache.from_df(_df(dates))
    strategy = AdvancedStrategy(
        name="weekly",
        side="long",
        entry_setup="weekly_move",
        setup_score="MA(C, 2)",
        exit_rule="0",
        bar_size="weekly",
    )

    prepared = prepare_expressions(
        [strategy], {"weekly_move": "C - C[1]"}, cache, options={"timeframe": "1d"}
    )
    market = {
        name: matrix
        for name, matrix in prepared.generated_matrices.items()
        if name.startswith("__strategy_clock_weekly_")
    }
    decision_rows = np.flatnonzero(prepared.strategy_clock_plan[0].decision_mask)
    assert len(market) == 2
    move = next(matrix for matrix in market.values() if matrix[decision_rows[1], 0] == 5.0)
    average = next(
        matrix for matrix in market.values()
        if matrix[decision_rows[1], 0] == pytest.approx(106.5)
    )
    assert not np.isfinite(move[: decision_rows[0]]).any()
    assert average[decision_rows[1], 0] == pytest.approx(106.5)
    daily_two_bar_average = (108.0 + 109.0) / 2.0
    assert average[decision_rows[1], 0] != daily_two_bar_average


def test_monthly_offset_counts_monthly_strategy_bars():
    dates = pd.bdate_range("2024-01-01", "2024-03-05")
    cache = SharedDataCache.from_df(_df(dates))
    strategy = AdvancedStrategy(
        name="monthly",
        side="long",
        entry_setup="C - C[1]",
        exit_rule="0",
        bar_size="monthly",
    )

    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    matrix = next(
        value
        for name, value in prepared.generated_matrices.items()
        if name.startswith("__strategy_clock_monthly_")
    )
    february_end = dates.get_loc("2024-02-29")
    assert matrix[february_end, 0] == 21.0


def test_equal_clock_expressions_are_prepared_once_across_strategies():
    dates = pd.bdate_range("2024-01-01", "2024-01-22")
    cache = SharedDataCache.from_df(_df(dates))
    strategies = [
        AdvancedStrategy(
            name=f"weekly_{index}",
            side="long",
            entry_setup="C > MA(C, 2)",
            exit_rule="0",
            bar_size="weekly",
        )
        for index in range(4)
    ]

    prepared = prepare_expressions(strategies, {}, cache, options={"timeframe": "1d"})
    market_names = [
        name
        for name in prepared.generated_matrices
        if name.startswith("__strategy_clock_weekly_")
    ]
    assert len(market_names) == 1
    assert prepared.resource_statistics.prepared_request_count == 1


def test_non_daily_extern_inherits_strategy_clock():
    dates = pd.bdate_range("2024-01-01", "2024-01-22")
    cache = SharedDataCache.from_df(_df(dates, symbols=("AAA", "BBB")))
    strategy = AdvancedStrategy(
        name="weekly",
        side="long",
        entry_setup="Extern(BBB, C - C[1]) > 0",
        exit_rule="0",
        bar_size="weekly",
    )

    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    plan = prepared.strategy_clock_plan[0]
    values = next(
        matrix
        for name, matrix in prepared.generated_matrices.items()
        if name.startswith("__strategy_clock_weekly_")
    )
    first, second = np.flatnonzero(plan.decision_mask)[:2]
    assert not np.isfinite(values[:first]).any()
    assert values[second, 0] == 1.0
    assert values[second, 1] == 1.0


def test_missing_symbol_period_end_keeps_the_week_from_the_days_it_has():
    """RealTest 2.0.99.22 (job 2ca04cb7): a symbol lacking the week's last day still has a
    Weekly bar, built from the days it has, so it can signal at the week's end."""
    dates = pd.bdate_range("2024-01-01", "2024-01-15")
    missing = (pd.Timestamp("2024-01-05"), "BBB")
    cache = SharedDataCache.from_df(_df(dates, symbols=("AAA", "BBB"), missing_end=missing))
    strategy = AdvancedStrategy(
        name="weekly", side="long", entry_setup="C > 0", exit_rule="0",
        entry_time="this_close", bar_size="weekly",
    )

    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    market_matrices = [
        matrix for name, matrix in prepared.generated_matrices.items()
        if not name.startswith("__strategy_clock_decision")
    ]
    first_decision = int(np.flatnonzero(prepared.strategy_clock_plan[0].decision_mask)[0])
    assert market_matrices
    assert np.isfinite(market_matrices[0][first_decision, 0])
    assert np.isfinite(market_matrices[0][first_decision, 1])


@pytest.mark.parametrize(
    ("timing", "expected_entry", "expected_exit"),
    [("this_close", "2024-01-05", "2024-01-12"),
     ("next_open", "2024-01-08", "2024-01-15")],
)
def test_weekly_market_orders_execute_on_strategy_clock(timing, expected_entry, expected_exit):
    dates = pd.bdate_range("2024-01-01", "2024-01-29")
    results = run_backtest_advanced_fast(
        [AdvancedStrategy(
            name="weekly",
            side="long",
            entry_setup="C < 105",
            exit_rule="bars_held >= 1",
            setup_skip="S.BPY != 52",
            qty_type="shares",
            quantity=1,
            max_positions=1,
            entry_time=timing,
            exit_time=timing,
            bar_size="weekly",
        )],
        _df(dates),
        initial_capital=100_000,
        options={"liquidate_on_end": True},
    )

    result = results
    trade = result["trades"][0]
    assert pd.Timestamp(result["bar_dates"][trade["entry_date"]]) == pd.Timestamp(expected_entry)
    assert pd.Timestamp(result["bar_dates"][trade["exit_date"]]) == pd.Timestamp(expected_exit)
    assert trade["bars_held"] == 1
    clock = result["strategy_clocks"]["weekly"]
    assert clock["bar_size"] == "weekly"
    assert clock["bars_per_year"] == 52.0
    assert clock["bars_per_month"] == 4.333333333333333
    assert clock["bars_per_week"] == 1.0
    assert clock["trailing_incomplete"] is True


def test_daily_weekly_monthly_strategies_share_one_daily_event_grid():
    dates = pd.bdate_range("2024-01-01", "2024-03-08")
    strategies = [
        AdvancedStrategy(name="daily", side="long", entry_setup="0", exit_rule="0", bar_size="daily"),
        AdvancedStrategy(name="weekly", side="long", entry_setup="0", exit_rule="0", bar_size="weekly"),
        AdvancedStrategy(name="monthly", side="long", entry_setup="0", exit_rule="0", bar_size="monthly"),
    ]

    results = run_backtest_advanced_fast(strategies, _df(dates))
    strategy_results = [row for row in results if row["strategy_name"] != "PORTFOLIO"]
    assert len(strategy_results) == 3
    assert all(len(row["bar_dates"]) == len(dates) for row in strategy_results)
    assert set(strategy_results[0]["strategy_clocks"]) == {"daily", "weekly", "monthly"}
    assert strategy_results[0]["strategy_clocks"]["daily"]["decision_rows"] == len(dates)
    assert strategy_results[0]["strategy_clocks"]["monthly"]["decision_rows"] == 2


def test_daily_and_weekly_cap_competition_is_deterministic():
    dates = pd.bdate_range("2024-01-01", "2024-01-15")
    strategies = [
        AdvancedStrategy(
            name=name,
            side="long",
            entry_setup="C == 104",
            exit_rule="0",
            qty_type="shares",
            quantity=1,
            max_positions=1,
            entry_time="this_close",
            bar_size=bar_size,
        )
        for name, bar_size in (("daily", "daily"), ("weekly", "weekly"))
    ]
    options = {
        "allow_multi_strategy_same_symbol": False,
        "liquidate_on_end": True,
    }

    first = run_backtest_advanced_fast(strategies, _df(dates), options=options)
    second = run_backtest_advanced_fast(strategies, _df(dates), options=options)
    first_trades = [row["trades"] for row in first if row["strategy_name"] != "PORTFOLIO"]
    second_trades = [row["trades"] for row in second if row["strategy_name"] != "PORTFOLIO"]
    assert first_trades == second_trades
    assert sum(len(trades) for trades in first_trades) == 1
    assert first_trades[0][0]["entry_date"] == dates.get_loc("2024-01-05")


@pytest.mark.parametrize(
    "field,value",
    [
        ("entry_limit", "C - 1"),
        ("entry_stop", "C + 1"),
        ("exit_limit", "fill_price * 1.1"),
        ("exit_stop", "fill_price * 0.9"),
    ],
)
def test_non_daily_unpinned_order_and_refresh_forms_fail_closed(field, value):
    dates = pd.bdate_range("2024-01-01", "2024-01-15")
    cache = SharedDataCache.from_df(_df(dates))
    kwargs = {field: value}
    strategy = AdvancedStrategy(
        name="weekly", side="long", entry_setup="C > 0", exit_rule="0",
        bar_size="weekly", **kwargs,
    )

    with pytest.raises(ValueError, match="non-daily strategy"):
        prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})


def test_weekly_target_mode_changes_positions_only_on_decision_rows():
    dates = pd.bdate_range("2024-01-01", "2024-01-22")
    cache = SharedDataCache.from_df(_df(dates))
    strategy = AdvancedStrategy(
        name="weekly_target",
        side="long",
        position_mode="target",
        entry_setup="",
        exit_rule="",
        quantity_expr="equity / 10000",
        qty_type="shares",
        entry_time="this_close",
        exit_time="this_close",
        bar_size="weekly",
    )
    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    matrices = {name: getattr(cache, name) for name in "OHLCV"}
    matrices.update(prepared.generated_matrices)
    portfolio = compile_portfolio(
        list(prepared.strategies),
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
        dates=dates,
        symbols=list(cache.symbols),
        strategy_clock_plans=prepared.strategy_clock_plan,
    )
    portfolio.bar_dates = list(dates)
    state = run_simulation(
        portfolio,
        options={
            "use_prev_bar_for_entries": False,
            "account_ledger_audit": True,
            "liquidate_on_end": False,
            "slippage_bps": 0.0,
            "fee_bps": 0.0,
        },
    )

    decision_dates = set(dates[np.asarray(prepared.strategy_clock_plan[0].decision_mask)])
    position_change_dates = {
        pd.Timestamp(event.observed_at).tz_localize(None)
        for event in state.account_ledger_events or ()
        if event.component == "trade_principal"
    }
    assert position_change_dates
    assert position_change_dates <= decision_dates


def test_non_daily_nested_timeframe_and_unsupported_market_timing_fail_closed():
    dates = pd.bdate_range("2024-01-01", "2024-01-15")
    cache = SharedDataCache.from_df(_df(dates))
    nested = AdvancedStrategy(
        name="nested",
        side="long",
        entry_setup="Daily(C) > 0",
        exit_rule="0",
        bar_size="weekly",
    )
    with pytest.raises(ValueError, match="explicit timeframe form"):
        prepare_expressions([nested], {}, cache, options={"timeframe": "1d"})

    unsupported_timing = AdvancedStrategy(
        name="timing",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        entry_time="next_close",
        bar_size="weekly",
    )
    with pytest.raises(ValueError, match="use this_close or next_open"):
        prepare_expressions([unsupported_timing], {}, cache, options={"timeframe": "1d"})


def test_non_daily_compiler_requires_supported_clock_path():
    dates = pd.bdate_range("2024-01-01", "2024-01-15")
    cache = SharedDataCache.from_df(_df(dates))
    strategy = AdvancedStrategy(
        name="weekly",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        bar_size="weekly",
    )
    matrices = {
        name: np.asarray(getattr(cache, name)) for name in ("O", "H", "L", "C", "V")
    }
    matrices["is_in_universe"] = np.ones_like(matrices["C"], dtype=bool)
    with pytest.raises(ValueError, match="requires expression preparation and a clock plan"):
        compile_portfolio([strategy], matrices, options={}, initial_capital=100_000)



@pytest.mark.parametrize("legacy,explicit", [("weekly", "1w"), ("monthly", "1mo")])
def test_explicit_calendar_clock_reuses_existing_daily_source_path(legacy, explicit):
    from dataclasses import replace
    dates = pd.bdate_range("2024-01-01", "2024-05-03")
    old = AdvancedStrategy(name="calendar", side="long", bar_size=legacy,
                           entry_setup="C > C[1]", exit_rule="bars_held >= 1",
                           entry_time="next_open", exit_time="next_open",
                           qty_type="shares", quantity=1, max_positions=1)
    new = replace(old, bar_size=None, decision_timeframe=explicit)  # L4.3: unset (daily is itself a clock)
    expected = run_backtest_advanced_fast([old], _df(dates))
    actual = run_backtest_advanced_fast([new], _df(dates))
    assert actual["trades"] == expected["trades"]
    np.testing.assert_array_equal(actual["equity_curve"], expected["equity_curve"])
    assert new.decision_timeframe == explicit


def test_explicit_daily_weekly_monthly_portfolio_matches_existing_calendar_path():
    from dataclasses import replace
    definitions = [("daily", "1d", "AAA"), ("weekly", "1w", "BBB"), ("monthly", "1mo", "CCC")]
    old = [AdvancedStrategy(
        name=size, side="long", symbols=[symbol], bar_size=size,
        entry_setup="C > C[1]", exit_rule="bars_held >= 1",
        entry_time="next_open", exit_time="next_open",
        qty_type="shares", quantity=1, allocation=1 / 3, max_positions=1,
    ) for size, _code, symbol in definitions]
    new = [replace(strategy, bar_size=None, decision_timeframe=code)
           for strategy, (_size, code, _symbol) in zip(old, definitions)]
    frame = _df(pd.bdate_range("2024-01-01", "2024-05-03"), symbols=("AAA", "BBB", "CCC"))
    frame.attrs["timeframe"] = "1d"
    expected = run_backtest_advanced_fast(old, frame)
    actual = run_backtest_advanced_fast(new, frame)
    assert len(actual) == len(expected) == 4
    for actual_sleeve, expected_sleeve in zip(actual, expected):
        assert actual_sleeve["trades"] == expected_sleeve["trades"]
        np.testing.assert_array_equal(actual_sleeve["equity_curve"], expected_sleeve["equity_curve"])
    assert all(result["trades"] for result in actual[:3])


def test_narrow_clock_storage_preserves_nan_and_float64_arithmetic_on_append():
    from photontest.engine.compiler import compile_static
    from photontest.engine.strategy_clock import ClockRows
    from photontest.expr_parser import parse_expression

    dates = pd.bdate_range("2024-01-01", periods=16)
    frame = _df(dates)
    # The old numeric rows are integers; a new fractional row must stay exact.
    frame.loc[(dates[-1], "AAA"), ["O", "H", "L", "C"]] = 115.00000001
    frame.loc[(dates[14], "AAA"), ["O", "H", "L", "C"]] = 114.00000001
    strategy = AdvancedStrategy(
        name="narrow", side="long", entry_setup="C > 0", exit_rule="False", bar_size="weekly",
        setup_score="C", quantity_expr="If(C > 0, 1, 0)",
    )
    for end in (dates[11], dates[-1]):
        cache = SharedDataCache.from_df(frame.loc[:end], dtype="float64")
        prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
        rewritten = prepared.strategies[0]
        narrow = prepared.generated_matrices[rewritten.quantity_expr]
        numeric = prepared.generated_matrices[rewritten.setup_score]
        assert isinstance(narrow, ClockRows)
        assert narrow.values.dtype == np.float32
        assert narrow.dtype == numeric.dtype == np.float64
        dense = narrow.dense()
        assert dense.dtype == np.float64
        assert np.isnan(dense).any()
        assert np.array_equal(narrow.row(0), dense[0], equal_nan=True)
        assert narrow.column(0).dtype == np.float64
        np.testing.assert_array_equal(narrow.column(0)[:], dense[:, 0])
        np.testing.assert_array_equal(np.concatenate(list(narrow.iter_dense_chunks(3))), dense)
        # Storage must not make C+signal use float32 NumPy arithmetic.
        close = np.full(narrow.shape, np.float32(100.00001), dtype=np.float32)
        expression = parse_expression("(C + signal) * 1.0000000001")
        actual = compile_static(expression, {"C": close, "signal": narrow})
        expected = compile_static(expression, {"C": close, "signal": dense})
        np.testing.assert_array_equal(actual, expected)
        if end == dates[-1]:
            assert numeric[-1, 0] == 114.00000001
