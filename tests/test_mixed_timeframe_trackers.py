"""Public mixed-clock tracker execution and account-isolation controls."""

from dataclasses import replace

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_scheduled_market_execution import _end_labeled_hourly_frame


def _run(strategies, *, allocator="python"):
    result = run_backtest(
        strategies, _end_labeled_hourly_frame(), initial_capital=100000.,
        # Two declared bars per day: a day completes at its own last bar (D17 Q6; undeclared,
        # it publishes on the next day's first bar).
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True,
                 "allocator_mode": "realtest", "selector_mode": "realtest",
                  "working_orders_mode": "creation_time",
                 "time_index_guard": "off", "fee_bps": 0., "slippage_bps": 0.},
    )
    rows = result if isinstance(result, list) else [result]
    return {row["strategy_name"]: row for row in rows}


def _assert_same_trades(actual, expected):
    assert len(actual) == len(expected)
    for observed, reference in zip(actual, expected):
        # Single-strategy results omit the portfolio strategy tag; unscheduled results
        # lack explicit timestamps. Bar indices and all shared economic fields must match.
        keys = observed.keys() & reference.keys() - {"tracker", "strategy"}
        assert {key: observed[key] for key in keys} == {key: reference[key] for key in keys}


@pytest.mark.parametrize("tracker_count", [1, 2])
@pytest.mark.parametrize("real_clock,tracker_clock", [("1h", "1d"), ("1d", "1h")])
@pytest.mark.parametrize("tracker_first", [False, True])
@pytest.mark.parametrize("allocator", ["python", "sparse_fast"])
def test_mixed_clock_tracker_uses_shared_lifecycle_without_changing_real_account(
    real_clock, tracker_clock, tracker_first, allocator, tracker_count,
):
    real = AdvancedStrategy(name="Real", side="long", decision_timeframe=real_clock,
                            entry_setup="C > 0", entry_time="next_open",
                            exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1.)
    shadow = AdvancedStrategy(name="Shadow", side="long", decision_timeframe=tracker_clock,
                              entry_setup="C > 0", entry_time="next_open",
                              exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1.,
                              is_tracker=True)
    baseline = _run([real], allocator=allocator)
    shadows = [shadow] + ([replace(shadow, name="ShadowExtra")] if tracker_count == 2 else [])
    together = _run(shadows + [real] if tracker_first else [real] + shadows, allocator=allocator)
    ordinary_shadow = _run([replace(shadow, is_tracker=False)], allocator=allocator)
    _assert_same_trades(together["Real"]["trades"], baseline["Real"]["trades"])
    np.testing.assert_array_equal(together["PORTFOLIO"]["equity_curve"],
                                  baseline["Real"]["portfolio_equity_curve"])
    _assert_same_trades(together["PORTFOLIO"]["trades"], baseline["Real"]["trades"])
    assert together["Shadow"]["trades"]
    _assert_same_trades(together["Shadow"]["trades"], ordinary_shadow["Shadow"]["trades"])


@pytest.mark.parametrize("allocator", ["python", "sparse_fast"])
@pytest.mark.parametrize("include_real", [False, True])
def test_daily_tracker_next_close_uses_frozen_decision_size(allocator, include_real):
    import pandas as pd
    tracker = AdvancedStrategy(name="Shadow", side="long", decision_timeframe="1d",
                               entry_setup="C == 100", entry_time="next_close",
                               exit_rule="False", qty_type="percent", quantity=0.1,
                               max_positions=1, is_tracker=True)
    real = AdvancedStrategy(name="Real", side="long", decision_timeframe="1h",
                            entry_setup="C == 100", entry_time="this_close", exit_rule="False",
                            qty_type="shares", quantity=1000.)
    rows = _run([real, tracker] if include_real else [tracker], allocator=allocator)
    result = rows["Shadow"]
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 10:00")
    assert trade["entry_price"] == 103.
    assert trade["shares"] == 100.
    if include_real:
        assert rows["PORTFOLIO"]["equity_curve"][2] > 100000.
        baseline = _run([real], allocator=allocator)["Real"]
        np.testing.assert_array_equal(rows["PORTFOLIO"]["equity_curve"], baseline["portfolio_equity_curve"])
    else:
        np.testing.assert_array_equal(result["portfolio_equity_curve"], [100000.] * 6)


def test_daily_setup_does_not_disable_held_tracker_exit():
    tracker = AdvancedStrategy(name="Shadow", side="long", decision_timeframe="1d",
                               entry_setup="C > 0", daily_setup="C == 100",
                               entry_time="next_open", exit_rule="BarsHeld >= 1",
                               qty_type="shares", quantity=1., is_tracker=True)
    result = _run([tracker])["Shadow"]
    assert len(result["trades"]) == 1
    assert result["trades"][0]["exit_kind"] == "market"
    assert result["trades"][0]["exit_date"] == 4


@pytest.mark.parametrize("tif,expected_trades", [("bar", 0), ("day", 1)])
def test_hourly_tracker_day_order_keeps_frozen_limit(tif, expected_trades):
    import pandas as pd
    from tests.test_scheduled_market_execution import _hourly_day_tif_entry_frame
    tracker = AdvancedStrategy(name="Shadow", side="long", decision_timeframe="1h",
                               entry_setup="C == 100", entry_time="intraday",
                               entry_limit="C - 10", entry_order_tif=tif,
                               exit_rule="False", qty_type="shares", quantity=1.,
                               max_positions=1, is_tracker=True)
    result = run_backtest(tracker, _hourly_day_tif_entry_frame(), initial_capital=100000.,
                          options={"timeframe": "30m", "working_orders_mode": "creation_time",
                                   "liquidate_on_end": True, "time_index_guard": "off"})
    assert len(result["trades"]) == expected_trades
    if expected_trades:
        trade = result["trades"][0]
        assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 10:00")
        assert trade["entry_price"] == 90.
        assert trade["shares"] == 1.
    assert set(result["portfolio_equity_curve"]) == {100000.}


@pytest.mark.parametrize("fine_exit", [False, True])
def test_minute_tracker_exit_is_visible_to_later_hourly_flat_reference(fine_exit):
    import pandas as pd
    from tests.test_mtf_acceptance_boundaries import _frame
    dates = pd.DatetimeIndex([stamp for day in (6, 7, 8)
        for stamp in pd.date_range(f"2025-01-{day} 08:01Z", f"2025-01-{day} 10:00Z", freq="min")])
    frame = _frame(dates, np.full(len(dates), 100.), "1m")
    if fine_exit:
        frame.loc[(pd.Timestamp("2025-01-07 09:15Z"), "A"), "H"] = 110.
    tracker = AdvancedStrategy(name="Shadow", side="long", decision_timeframe="1d", session="full",
        entry_setup="BarDate == 20250106", entry_time="this_close", exit_rule="False",
        exit_limit="110", exit_limit_time="intraday", qty_type="shares", quantity=1., is_tracker=True)
    real = AdvancedStrategy(name="Real", side="long", decision_timeframe="1h", session="full",
        entry_setup="BarDate == 20250107 and BarTime == 1000 and Extern(@Shadow, Shares == 0)",
        entry_time="this_close", exit_rule="False", qty_type="shares", quantity=1.)
    options = {"timeframe": "1h", "sessions": {"full": "08:00 - 10:00"},
               "liquidate_on_end": True, "time_index_guard": "off"}
    result = {row["strategy_name"]: row for row in run_backtest([real, tracker], frame,
              options=options, initial_capital=100000.)}
    assert len(result["Real"]["trades"]) == int(fine_exit)
    if fine_exit:
        assert result["Shadow"]["trades"][0]["exit_timestamp"] == pd.Timestamp("2025-01-07 09:15Z")
        assert result["Real"]["trades"][0]["entry_timestamp"] == pd.Timestamp("2025-01-07 10:00Z")
    assert set(result["PORTFOLIO"]["equity_curve"]) == {100000.}


@pytest.mark.parametrize("shared_cash", [False, True])
@pytest.mark.parametrize("target_tracker", [False, True])
def test_mixed_tracker_costs_and_dividend_preserve_real_account(shared_cash, target_tracker):
    frame = _end_labeled_hourly_frame()
    frame["dividend"] = 0.0
    frame.iloc[4, frame.columns.get_loc("dividend")] = 2.0
    real = AdvancedStrategy(name="Real", side="long", decision_timeframe="1h",
        entry_setup="C == 100", entry_time="this_close", exit_rule="False",
        qty_type="shares", quantity=1.)
    tracker = AdvancedStrategy(name="Shadow", side="long", decision_timeframe="1d",
        entry_setup="C == 100", entry_time="this_close", exit_rule="False",
        qty_type="shares", quantity=1., is_tracker=True)
    if target_tracker:
        tracker = replace(tracker, position_mode="target", entry_setup="", exit_rule="",
                          quantity_expr="1", exit_time="this_close")
    options = {"timeframe": "1h", "bars_per_session": 2, "shared_cash": shared_cash,
        "corporate_action_policy": "separate_actions", "fee_model": "commission",
        "commission_fixed": 1., "time_index_guard": "off", "liquidate_on_end": True,
        "accounting_audit": True, "account_ledger_audit": True}
    baseline = run_backtest(real, frame, initial_capital=100000., options=options)
    together = {row["strategy_name"]: row for row in run_backtest([real, tracker], frame,
        initial_capital=100000., options=options)}
    np.testing.assert_array_equal(together["PORTFOLIO"]["equity_curve"],
                                  baseline["portfolio_equity_curve"])
    _assert_same_trades(together["Real"]["trades"], baseline["trades"])
    if target_tracker:
        assert together["Shadow"]["target"]["trade_episodes"]
        assert together["Shadow"]["target"]["external_fills"] == []
    else:
        assert together["Shadow"]["trades"]
    # 100 -> 105, one $2 dividend, and $1 on each side: net +5.
    assert together["Shadow"]["final_equity"] - together["Shadow"]["initial_capital"] == 5.


@pytest.mark.parametrize("real_clock,tracker_clock", [("1h", "1d"), ("1d", "1h")])
def test_minute_source_mixed_clocks_preserve_real_book_at_account_cap(real_clock, tracker_clock):
    import pandas as pd
    from tests.test_mtf_acceptance_boundaries import _frame
    dates = pd.DatetimeIndex([stamp for day in (6, 7, 8)
        for stamp in pd.date_range(f"2025-01-{day} 08:01Z", f"2025-01-{day} 10:00Z", freq="min")])
    frame = _frame(dates, np.repeat([100., 110., 120.], 120), "1m")
    real = AdvancedStrategy(name="Real", side="long", decision_timeframe=real_clock,
        session="full", entry_setup="BarDate == 20250106", entry_time="this_close",
        exit_rule="False", qty_type="shares", quantity=1000., max_positions=1)
    tracker = replace(real, name="Shadow", decision_timeframe=tracker_clock, is_tracker=True)
    options = {"timeframe": "1h", "sessions": {"full": "08:00 - 10:00"},
        "time_index_guard": "off", "liquidate_on_end": True,
        "selector_mode": "realtest", "account_ledger_audit": True,
        "stats_groups": [{"name": "Combined", "members": ["ALL"], "max_positions": 1}]}
    baseline = run_backtest(real, frame, initial_capital=100000., options=options)
    combined = {row["strategy_name"]: row for row in run_backtest([tracker, real], frame,
        initial_capital=100000., options=options)}
    assert combined["Shadow"]["trades"]
    _assert_same_trades(combined["Real"]["trades"], baseline["trades"])
    np.testing.assert_array_equal(combined["PORTFOLIO"]["equity_curve"], baseline["portfolio_equity_curve"])


def test_pending_daily_tracker_does_not_reserve_real_account_capacity():
    import pandas as pd
    from tests.test_mtf_acceptance_boundaries import _frame
    dates = pd.DatetimeIndex([pd.Timestamp(f"2025-01-{day} {hour}:00Z")
                              for day in (6, 7, 8) for hour in (9, 10)])
    frame = _frame(dates, np.full(6, 100.), "1h")
    tracker = AdvancedStrategy(name="PendingTracker", side="long", decision_timeframe="1d",
        session="full", entry_setup="BarDate == 20250106", entry_limit="90",
        entry_order_tif="day", entry_time="intraday", exit_rule="False",
        qty_type="shares", quantity=1., max_positions=1, is_tracker=True)
    real = AdvancedStrategy(name="Real", side="long", decision_timeframe="1h", session="full",
        entry_setup="BarDate == 20250107 and BarTime == 900", entry_time="this_close",
        exit_rule="False", qty_type="shares", quantity=1., max_positions=1)
    options = {"timeframe": "1h", "sessions": {"full": "08:00 - 10:00"},
        "liquidate_on_end": True, "time_index_guard": "off", "selector_mode": "realtest",
        "working_orders_mode": "creation_time",
        "stats_groups": [{"name": "Combined", "members": ["ALL"], "max_positions": 1}]}
    baseline = run_backtest(real, frame, options=options)
    combined = {row["strategy_name"]: row for row in run_backtest([tracker, real], frame, options=options)}
    assert combined["PendingTracker"]["entry_signal_matches"] == 1
    assert combined["PendingTracker"]["trades"] == []
    assert len(combined["Real"]["trades"]) == 1
    assert combined["Real"]["trades"][0]["entry_timestamp"] == pd.Timestamp("2025-01-07 09:00Z")
    _assert_same_trades(combined["Real"]["trades"], baseline["trades"])
    np.testing.assert_array_equal(combined["PORTFOLIO"]["equity_curve"], baseline["portfolio_equity_curve"])


@pytest.mark.parametrize("constraint", ["category", "volume"])
def test_tracker_does_not_consume_real_category_or_volume_capacity( constraint):
    import pandas as pd
    from tests.test_mtf_acceptance_boundaries import _frame

    dates = pd.DatetimeIndex([pd.Timestamp(f"2025-01-{day} {hour}:00Z")
                              for day in (6, 7, 8) for hour in (9, 10)])
    frame = _frame(dates, np.full(6, 100.), "1h")
    frame["V"] = 1000.
    if constraint == "category":
        other = frame.rename(index={"A": "B"}, level="symbol")
        frame = pd.concat([frame, other]).sort_index()
        frame.attrs.update(timeframe="1h", bar_label="end")
    real = AdvancedStrategy(
        name="Real", side="long", symbols=["A"], decision_timeframe="1h", session="full",
        entry_setup="BarDate == 20250106 and BarTime == 1000", entry_time="this_close",
        exit_rule="False", qty_type="shares", quantity=200., category="1" if constraint == "category" else None,
    )
    tracker = replace(real, name="Tracker", decision_timeframe="1d",
                      symbols=["B" if constraint == "category" else "A"],
                      entry_setup="BarDate == 20250106", is_tracker=True)
    options = {
        "timeframe": "1h", "sessions": {"full": "08:00 - 10:00"},
        "liquidate_on_end": True, "time_index_guard": "off", "selector_mode": "realtest",
        "allocator_mode": "realtest",
        "working_orders_mode": "creation_time",
    }
    if constraint == "category":
        options["stats_groups"] = [{"name": "Combined", "members": ["ALL"],
                                    "max_same_category": 1}]
    else:
        options.update(max_volume_participation=0.1, volume_overflow="spill")
    baseline = run_backtest(real, frame, initial_capital=100000., options=options)
    combined = {row["strategy_name"]: row for row in run_backtest(
        [tracker, real], frame, initial_capital=100000., options=options)}
    assert baseline["trades"]
    assert combined["Tracker"]["trades"]
    _assert_same_trades(combined["Real"]["trades"], baseline["trades"])
    np.testing.assert_array_equal(combined["PORTFOLIO"]["equity_curve"],
                                  baseline["portfolio_equity_curve"])

    if constraint == "category":
        # Prove the cap is binding: a funded peer in the same category blocks Real.
        funded = {row["strategy_name"]: row for row in run_backtest(
            [replace(tracker, is_tracker=False), real], frame,
            initial_capital=100000., options=options)}
        assert funded["Tracker"]["trades"]
        assert funded["Real"]["trades"] == []


def test_mixed_fill_time_entry_skip_order_sum_sees_the_whole_pass():
    # MIX-2: under fill_time with mixed clocks the clocked and unclocked cells fill through
    # separate paths, and an EntrySkip OrderSum saw only its own path's scheduled cells, so
    # a daily tracker's Extern(@combined, OrderSum(1)) missed the hourly strategy's order.
    real = AdvancedStrategy(name="Real", side="long", decision_timeframe="1h", entry_setup="C > 0",
                            entry_time="next_open", exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1.)
    shadow = AdvancedStrategy(name="Shadow", side="long", decision_timeframe="1d", entry_setup="C > 0",
                              entry_time="next_open", exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1.,
                              is_tracker=True, entry_skip="Extern(@combined, OrderSum(1)) >= 2")
    result = run_backtest(
        [real, shadow], _end_labeled_hourly_frame(), initial_capital=100000.,
        options={"timeframe": "1h", "liquidate_on_end": True, "allocator_mode": "realtest",
                 "selector_mode": "realtest", "time_index_guard": "off",
                 "fee_bps": 0., "slippage_bps": 0.},
    )
    rows = {row["strategy_name"]: row for row in (result if isinstance(result, list) else [result])}
    assert rows["Real"]["trades"]
    assert rows["Shadow"]["trades"] == []  # every daily entry shares its pass with the hourly order


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_scheduled_next_close_qty_final_reads_the_decision_row_equity( bar_core):
    # NC-4: a scheduled NextClose freezes Quantity at its decision row; QtyFinal (its
    # Equity read and cash clamp) and the reduced-flag recompute now use the same frozen
    # base. The hourly position gains 200 before the fill, so the live equity would size
    # 50.1 shares; the decision row's 100,000 sizes 50.
    real = AdvancedStrategy(name="Real", side="long", decision_timeframe="1h",
                            entry_setup="C == 100", entry_time="this_close", exit_rule="False",
                            qty_type="shares", quantity=100., max_positions=1)
    daily = AdvancedStrategy(name="Daily", side="long", decision_timeframe="1d",
                             entry_setup="C == 100", entry_time="next_close",
                             exit_rule="False", qty_type="shares", quantity=1.,
                             qty_final="Equity / 2000", max_positions=1)
    result = run_backtest(
        [real, daily], _end_labeled_hourly_frame(), initial_capital=100000.,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True,
                 "allocator_mode": "realtest", "selector_mode": "realtest",
                  "working_orders_mode": "creation_time",
                 "time_index_guard": "off", "fee_bps": 0., "slippage_bps": 0.,
                 "bar_core": bar_core},
    )
    rows = {row["strategy_name"]: row for row in result}
    trades = rows["Daily"]["trades"]
    assert len(trades) == 1
    assert trades[0]["entry_price"] == 103.
    assert trades[0]["shares"] == 50.


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_scheduled_next_close_decided_before_the_start_places_no_order(bar_core):
    # NC-3: a daily NextClose decided on 2025-01-06 would fill at 2025-01-07 10:00, but the
    # run starts at 2025-01-07 09:00, so the decision row has no sizing history; the run
    # raised "scheduled NextClose quantity source account context is unavailable". Like
    # RealTest (no orders before its start date) the order is now not placed.
    daily = AdvancedStrategy(name="Daily", side="long", decision_timeframe="1d",
                             entry_setup="C == 100", entry_time="next_close",
                             exit_rule="False", qty_type="shares", quantity=1., max_positions=1)
    result = run_backtest(
        [daily], _end_labeled_hourly_frame(), initial_capital=100000.,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True,
                 "allocator_mode": "realtest", "selector_mode": "realtest",
                 "working_orders_mode": "creation_time", "time_index_guard": "off",
                 "fee_bps": 0., "slippage_bps": 0., "analysis_start": "2025-01-07 09:00",
                 "bar_core": bar_core},
    )
    rows = result if isinstance(result, list) else [result]
    assert [row["trades"] for row in rows if row["strategy_name"] == "Daily"] == [[]]
