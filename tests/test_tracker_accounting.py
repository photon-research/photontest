"""Tracker analytics use the normal position state without changing the account."""

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.driver_runtime import compute_strategy_runtime_snapshot
from photontest.engine.results import build_results
from photontest.metrics import calculate_stats, calculate_portfolio_metrics


def _run(*, shared_cash=True, tracker=True, real=False, side="long", quantity=1., exit_qty=None, commission=None):
    prices = np.repeat(np.array([100., 110., 120., 130., 140.])[:, None], 2, axis=1)
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones((5, 2), dtype=bool)
    for name, column in (("RealEntry", 0), ("TrackerEntry", 1)):
        matrices[name] = np.zeros((5, 2), dtype=bool)
        matrices[name][0, column] = True
    strategies = []
    if real:
        strategies.append(AdvancedStrategy(
            name="Real", side="short", entry_setup="RealEntry",
            qty_type="shares", quantity=1., exit_rule="BarsHeld >= 2",
        ))
    if tracker:
        strategies.append(AdvancedStrategy(
            name="Tracker", side=side, is_tracker=True, entry_setup="TrackerEntry",
            qty_type="shares", quantity=quantity, exit_rule="BarsHeld >= 2", exit_qty=exit_qty,
            commission=commission,
        ))
    options = {"use_prev_bar_for_entries": False, "shared_cash": shared_cash,
               "fee_bps": 0., "slippage_bps": 0., "accounting_audit": True}
    if commission is not None:
        options["fee_model"] = "commission"
    portfolio = compile_portfolio(strategies, matrices, options=options,
                                  initial_capital=100000.)
    state = run_simulation(portfolio, options=options)
    results = {row["strategy_name"]: row for row in build_results(state, portfolio)}
    return state, results


@pytest.mark.parametrize("shared_cash", [True, False])
@pytest.mark.parametrize("side,profit", [("long", 20.), ("short", -20.)])
def test_closed_tracker_profit_persists_without_account_effect(shared_cash, side, profit):
    _, results = _run(shared_cash=shared_cash, side=side)
    tracker = results["Tracker"]
    assert tracker["trades"][0]["pnl"] == pytest.approx(profit)
    assert tracker["equity_curve"][-1] == pytest.approx(100000. + profit)
    np.testing.assert_array_equal(results["PORTFOLIO"]["equity_curve"], [100000.] * 5)


def test_tracker_identity_survives_result_conversion():
    _, results = _run()
    assert results["Tracker"]["is_tracker"] is True
    assert results["Tracker"]["trades"][0]["tracker"] is True


@pytest.mark.parametrize("shared_cash", [True, False])
def test_partial_tracker_closes_reconcile_realized_and_remaining_mark(shared_cash):
    state, results = _run(shared_cash=shared_cash, quantity=2., exit_qty="0.5")
    assert results["Tracker"]["equity_curve"][-1] == pytest.approx(100055.)
    assert state.shares[0, 1] == pytest.approx(0.25)
    assert sum(t["pnl"] for t in results["Tracker"]["trades"]) == pytest.approx(45.)
    assert results["PORTFOLIO"]["final_equity"] == 100000.


@pytest.mark.parametrize("shared_cash", [True, False])
def test_tracker_does_not_change_account_trade_statistics(shared_cash):
    _, alone = _run(shared_cash=shared_cash, real=True, tracker=False)
    _, together = _run(shared_cash=shared_cash, real=True)
    np.testing.assert_array_equal(alone["PORTFOLIO"]["equity_curve"],
                                  together["PORTFOLIO"]["equity_curve"])
    assert alone["Real"]["trades"] == together["Real"]["trades"]
    keys = ["Exits", "PctWins", "ProfitFactor"]
    assert calculate_stats(alone["PORTFOLIO"], metric_keys=keys).to_dict() == (
        calculate_stats(together["PORTFOLIO"], metric_keys=keys).to_dict()
    )
    assert len(together["Tracker"]["trades"]) == 1


def test_portfolio_metrics_from_strategy_rows_exclude_tracker():
    _, results = _run(real=True)
    alone = calculate_portfolio_metrics([results["Real"]], portfolio_result=results["PORTFOLIO"])
    combined = calculate_portfolio_metrics([results["Real"], results["Tracker"]], portfolio_result=results["PORTFOLIO"])
    for key in ("Exits", "PctWins", "ProfitFactor", "NetProfit"):
        assert combined[key] == alone[key]


def test_nonshared_tracker_runtime_equity_uses_analytic_profit():
    snapshot = compute_strategy_runtime_snapshot(
        active=np.array([True]), shares=np.array([2.]), fill_price_exec=np.array([100.]),
        close_px=np.array([120.]), high_px=np.array([120.]), low_px=np.array([120.]),
        side=1, shared_cash=False, is_tracker=True, strategy_cash=100000.,
        per_strategy_initial_capital=100000., realized_pnl=20.,
        strategy_equity_peak=100000., strategy_drawdown_bars=0,
    )
    assert snapshot.strategy_equity == 100060.


@pytest.mark.parametrize("shared_cash", [True, False])
def test_tracker_commissions_reduce_trade_pnl_without_charging_account(shared_cash):
    _, results = _run(shared_cash=shared_cash, commission="1")
    trade = results["Tracker"]["trades"][0]
    assert trade["gross_pnl"] == 20.
    assert trade["direct_costs"] == 2.
    assert trade["pnl"] == 18.
    assert results["Tracker"]["equity_curve"][-1] == 100018.
    assert results["Tracker"]["initial_capital"] == 100000.
    assert results["Tracker"]["equity_curve_basis"] == "net"
    assert calculate_stats(results["Tracker"], metric_keys=["NetProfit"])["NetProfit"] == 18.
    assert results["PORTFOLIO"]["final_equity"] == 100000.


def test_account_signal_count_excludes_tracker_candidates():
    _, alone = _run(real=True, tracker=False)
    _, combined = _run(real=True)
    assert combined["Tracker"]["entry_signal_matches"] == 1
    assert combined["PORTFOLIO"]["entry_signal_matches"] == alone["PORTFOLIO"]["entry_signal_matches"]


def test_tracker_cannot_offset_real_symbol_exposure_cap():
    prices = np.full((5, 1), 100.)
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    matrices["ShadowEntry"] = np.array([[1], [0], [0], [0], [0]], dtype=bool)
    matrices["RealEntry"] = np.array([[0], [1], [0], [0], [0]], dtype=bool)
    real = AdvancedStrategy(name="Real", side="short", entry_setup="RealEntry",
                            qty_type="shares", quantity=1., exit_rule="BarsHeld >= 1")
    shadow = AdvancedStrategy(name="Shadow", side="long", is_tracker=True,
                              entry_setup="ShadowEntry", qty_type="shares",
                              quantity=1., exit_rule="0")
    options = {"use_prev_bar_for_entries": False, "max_symbol_exposure": 0.0005,
               "allow_multi_strategy_same_symbol": True}
    states = []
    for strategies in ([real], [real, shadow]):
        portfolio = compile_portfolio(strategies, matrices, options=options,
                                      initial_capital=100000.)
        states.append(run_simulation(portfolio, options=options))
    assert states[1].shares[1, 0] == 1.
    assert states[0].trades[0] == states[1].trades[0] == []


@pytest.mark.parametrize("tracker_first", [False, True])
@pytest.mark.parametrize("tracker_side", ["long", "short"])
@pytest.mark.parametrize("entry_budget", [1, 100])
def test_tracker_observes_same_symbol_without_taking_real_slot( tracker_first, tracker_side, entry_budget):
    prices = np.array([100., 110., 120., 130.])[:, None]
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    matrices["Entry"] = np.array([[1], [0], [0], [0]], dtype=bool)
    real = AdvancedStrategy(name="Real", side="long", entry_setup="Entry", exit_rule="BarsHeld >= 2",
                            qty_type="shares", quantity=1.)
    tracker = AdvancedStrategy(name="Shadow", side=tracker_side, is_tracker=True, entry_setup="Entry",
                               exit_rule="BarsHeld >= 2", qty_type="shares", quantity=1.)
    strategies = [tracker, real] if tracker_first else [real, tracker]
    options = {"use_prev_bar_for_entries": False,  "max_new_entries": entry_budget,
               "exposure_mode": "weight", "max_long_net_exposure": 0.001,
               "exposure_groups": [{"strategies": [0, 1], "max_long": 100.}]}
    portfolio = compile_portfolio(strategies, matrices, options=options, initial_capital=100000.)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    assert [len(trades) for trades in state.trades] == [1, 1]
    assert state.equity_curves[-1, 0] == 100020.


@pytest.mark.parametrize("local_limit", [0, 1, 2])
def test_tracker_retains_its_local_position_limit( local_limit):
    prices = np.full((3, 2), 100.)
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    matrices["Entry"] = np.array([[1, 1], [0, 0], [0, 0]], dtype=bool)
    tracker = AdvancedStrategy(name="Shadow", side="long", is_tracker=True,
                               entry_setup="Entry", exit_rule="0", qty_type="shares",
                               quantity=1., max_positions=local_limit)
    options = {"use_prev_bar_for_entries": False,
               "max_new_entries": 1}
    portfolio = compile_portfolio([tracker], matrices, options=options, initial_capital=100000.)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    assert np.count_nonzero(state.active[0]) == local_limit
    np.testing.assert_array_equal(state.equity_curves[:, 0], [100000.] * 3)


@pytest.mark.parametrize("tracker_first", [False, True])
def test_combined_position_cap_counts_only_real_strategies( tracker_first):
    prices = np.full((4, 2), 100.)
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    matrices["Entry"] = np.array([[1, 1], [0, 0], [0, 0], [0, 0]], dtype=bool)
    real = AdvancedStrategy(name="Real", side="long", entry_setup="Entry", exit_rule="0",
                            qty_type="shares", quantity=1., max_positions=2)
    tracker = AdvancedStrategy(name="Shadow", side="long", is_tracker=True,
                               entry_setup="Entry", exit_rule="0", qty_type="shares",
                               quantity=1., max_positions=2)
    strategies = [tracker, real] if tracker_first else [real, tracker]
    options = {"use_prev_bar_for_entries": False,
               "stats_groups": {"Combined": {"members": "ALL", "max_positions": 1}}}
    portfolio = compile_portfolio(strategies, matrices, options=options, initial_capital=100000.)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    counts = {strategy.name: np.count_nonzero(state.active[i]) for i, strategy in enumerate(strategies)}
    assert counts == {"Real": 1, "Shadow": 2}


def test_explicit_tracker_local_cap_counts_prior_positions():
    prices = np.full((4, 2), 100.)
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    matrices["Entry"] = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=bool)
    tracker = AdvancedStrategy(name="Shadow", side="long", is_tracker=True,
                               entry_setup="Entry", exit_rule="0", qty_type="shares",
                               quantity=1., max_positions=2)
    options = {"use_prev_bar_for_entries": False,
               "stats_groups": {"Local": {"strategies": ["Shadow"], "max_invested": 150.}}}
    portfolio = compile_portfolio([tracker], matrices, options=options, initial_capital=100000.)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    np.testing.assert_array_equal(state.active[0], [True, False])
    np.testing.assert_array_equal(state.equity_curves[:, 0], [100000.] * 4)


@pytest.mark.parametrize("shared_cash", [True, False])
def test_tracker_percent_compounds_own_profit_without_changing_real_sizing( shared_cash):
    prices = np.column_stack((np.full(7, 100.), [100., 150., 200., 100., 100., 100., 100.]))
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    for name, column in (("RealEntry", 0), ("ShadowEntry", 1)):
        matrices[name] = np.zeros_like(prices, dtype=bool)
        matrices[name][[0, 3], column] = True
    strategies = [AdvancedStrategy(name=name, side="long", is_tracker=tracker,
                                    entry_setup=f"{name}Entry", exit_rule="BarsHeld >= 2",
                                    qty_type="percent", quantity=0.1, max_positions=1)
                  for name, tracker in (("Real", False), ("Shadow", True))]
    options = {"use_prev_bar_for_entries": False, "shared_cash": shared_cash,
                "qty_round_step": 0.,
               "fee_bps": 0., "slippage_bps": 0.}
    portfolio = compile_portfolio(strategies, matrices, options=options, initial_capital=100000.)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    result = {row["strategy_name"]: row for row in build_results(state, portfolio)}
    assert [trade["shares"] for trade in result["Real"]["trades"]] == [100., 100.]
    assert [trade["shares"] for trade in result["Shadow"]["trades"]] == [100., 110.]
    assert result["PORTFOLIO"]["final_equity"] == 100000.


@pytest.mark.parametrize("real_allocation,tracker_allocation,expected", [(1., 1., [100000., 100000.]), (0., 0.5, [100000., 50000.]), (0.5, 0.5, [50000., 50000.])])
def test_tracker_allocation_does_not_consume_or_redefine_real_capital(real_allocation, tracker_allocation, expected):
    from photontest.engine.driver_runtime import compute_strategy_initial_capitals
    strategies = [AdvancedStrategy(name="Real", side="long", entry_setup="0", exit_rule="0", allocation=real_allocation),
                  AdvancedStrategy(name="Shadow", side="long", entry_setup="0", exit_rule="0", allocation=tracker_allocation, is_tracker=True)]
    matrices = {key: np.full((2, 1), 100.) for key in ("O", "H", "L", "C")}
    portfolio = compile_portfolio(strategies, matrices, options={}, initial_capital=100000.)
    state = run_simulation(portfolio)
    np.testing.assert_array_equal(state.strategy_initial_capital, expected)
    assert compute_strategy_initial_capitals(strategies, 100000.) == expected


def test_tracker_analytics_do_not_create_unallocated_account_cash():
    _, result = _run(real=True)
    assert "UNALLOCATED_CASH" not in result
