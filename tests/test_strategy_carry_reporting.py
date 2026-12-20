"""Position cashflows belong to their owner's net curve, outside runtime gross PnL."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results
from photontest.engine.state_digest import state_digest


def _inputs(carry, *, shared=True, core="off", runtime_time=None):
    prices = np.full((4, 1), 100.0)
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices["V"] = np.full_like(prices, 1_000_000.0)
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    entry = np.zeros_like(prices, dtype=bool)
    entry[0] = True
    matrices["Entry"] = entry
    options = dict(use_prev_bar_for_entries=False, shared_cash=shared,
                   allow_multi_strategy_same_symbol=True, allow_opposite_same_sym=True,
                   liquidate_on_end=True, fee_model="commission", fee_bps=0.0,
                   slippage_bps=0.0, account_ledger_audit=True, bar_core=core)
    if carry == "funding":
        matrices["funding_rate"] = np.full_like(prices, .001)
        options["accrue_funding"] = True
    elif carry == "dividend":
        matrices["dividend"] = np.zeros_like(prices)
        matrices["dividend"][2] = 1.5
        options["corporate_action_policy"] = "separate_actions"
    elif carry == "roll":
        matrices["futures_roll_cost"] = np.zeros_like(prices)
        matrices["futures_roll_cost"][2] = .4
        matrices["roll_cost_policy"] = "apply"
        matrices["roll_cost_source"] = "owner_carry_test"
    elif carry == "financing":
        options.update(accrue_financing_interest=True, long_financing_rate_annual=.252,
                       short_borrow_rate_annual=.252, financing_periods_per_year=252.)
    strategies = [AdvancedStrategy(name=name, side=side, entry_setup=setup,
                                  exit_rule="0", qty_type="shares", quantity=quantity,
                                  max_positions=1, commission="1")
                  for name, side, setup, quantity in
                  [("Long", "long", "Entry", 2.), ("Short", "short", "Entry", 3.),
                   ("Idle", "long", "0", 1.)]]
    if runtime_time is not None:
        strategies[:2] = [replace(strategy, entry_setup="1", qty_type="percent", quantity=.1,
                                  allocation_basis="own", entry_time=runtime_time,
                                  exit_rule="BarsHeld >= 1 or RTPrevNetPct < -0.22")
                           for strategy in strategies[:2]]
    portfolio = compile_portfolio(strategies, matrices, options=options, initial_capital=3000.)
    return portfolio, options


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(("carry", "expected"), [
    ("funding", (-.8, 1.2)), ("dividend", (3., -4.5)),
    ("roll", (-.8, 1.2)), ("financing", (-.8, -1.2)),
])
def test_owner_net_curves_include_signed_carry_once(carry, expected, shared):
    portfolio, options = _inputs(carry, shared=shared)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    baseline_p, baseline_o = _inputs(None, shared=shared)
    baseline = run_simulation(baseline_p, selector_mode="realtest", options=baseline_o)
    rows = {row["strategy_name"]: row for row in build_results(state, portfolio)}
    for si, (name, delta) in enumerate(zip(("Long", "Short"), expected)):
        assert state.strategy_net_equity_curves[-1, si] == pytest.approx(998. + delta)
        assert rows[name]["equity_curve_alloc_net"][-1] == pytest.approx(998. + delta)
        if carry == "dividend":
            # Native dividends belong to the completed trade as well as owner cash.
            assert len(state.trades[si]) == len(baseline.trades[si]) == 1
            trade, original = state.trades[si][0], baseline.trades[si][0]
            assert trade["dividends"] == delta
            assert trade["pnl"] == original["pnl"] + delta
            basis = abs(original["entry_price"] * original["shares"]) * original["point_value"]
            assert trade["net_pct"] == pytest.approx(original["net_pct"] + delta / basis)
            assert {key: value for key, value in trade.items() if key not in {"dividends", "pnl", "net_pct"}} == {
                key: value for key, value in original.items() if key not in {"pnl", "net_pct"}
            }
        else:
            assert state.trades[si] == baseline.trades[si]
        if shared:
            np.testing.assert_array_equal(state.equity_curves[:, si + 1],
                                          baseline.equity_curves[:, si + 1])
    np.testing.assert_array_equal(state.strategy_net_equity_curves[:, 2], 1000.)
    np.testing.assert_allclose(state.strategy_net_equity_curves.sum(axis=1),
                               state.equity_curves[:, 0], atol=1e-9, rtol=0.)


@pytest.mark.parametrize("carry", ["funding", "dividend", "roll", "financing"])
def test_owner_carry_core_and_resume_match_loop(carry):
    portfolio, options = _inputs(carry)
    loop = run_simulation(portfolio, selector_mode="realtest", options=options)
    snapshots = []
    core = run_simulation(portfolio, selector_mode="realtest", options=dict(options, bar_core="auto"),
                          snapshot_row=2, snapshot_sink=snapshots.append)
    assert core.core_path == "core"
    assert "tracker_analytic_carry" in snapshots[0].payload["carry"]
    resumed = run_simulation(portfolio, selector_mode="realtest", options=options, resume=snapshots[0])
    for state in (core, resumed):
        np.testing.assert_array_equal(state.strategy_net_equity_curves, loop.strategy_net_equity_curves)
        np.testing.assert_array_equal(state.equity_curves, loop.equity_curves)
        assert state_digest(state.trades) == state_digest(loop.trades)


@pytest.mark.parametrize("core", ["off", "auto"])
@pytest.mark.parametrize("entry_time", ["next_open", "next_close"])
def test_reporting_carry_reaches_runtime_allocation_and_statistics(core, entry_time):
    """543 X1 + D1: the funding a shared strategy pays is part of its net equity, so its statistics (X1) and its
    own-basis S.Alloc (D1) read it, as RealTest's per-strategy S.Equity. Each 10 % entry is 0.1 * (the net curve at
    the decision close + the 2000 offset to the shared AccountSize) / 100 shares, with or without funding."""
    outputs = []
    snapshots = []
    for carry in (None, "funding"):
        portfolio, options = _inputs(carry, core=core, runtime_time=entry_time)
        captured = []
        outputs.append(run_simulation(portfolio, selector_mode="realtest", options=options,
                                      snapshot_row=3, snapshot_sink=captured.append))
        snapshots.append(captured[0])
    # D1: the funding paid moves the next entry's size (before D1 the trades were equal).
    for output in outputs:
        for si in range(2):
            assert output.trades[si]
            for trade in output.trades[si]:
                net = output.strategy_net_equity_curves[int(trade["entry_date"]) - 1, si]
                assert trade["shares"] == pytest.approx(0.1 * (net + 2000.0) / 100.0, rel=1e-12, abs=0.0)
    assert outputs[0].trades[0] != outputs[1].trades[0]
    # X1: the strategy statistics advance on the net curve, carry included: the statistic profit moves by exactly
    # the change of each owner's net curve through the last closed row; Idle is unchanged.
    from photontest.engine.driver_runtime import RT_PROFIT
    without, with_carry = (snapshot.payload["carry"]["rt_statistics"] for snapshot in snapshots)
    carry_paid = (outputs[1].strategy_net_equity_curves[2, :2] - outputs[0].strategy_net_equity_curves[2, :2])
    assert carry_paid[0] < 0 < carry_paid[1]
    np.testing.assert_allclose(with_carry[RT_PROFIT, :2] - without[RT_PROFIT, :2], carry_paid, atol=1e-9, rtol=0.)
    np.testing.assert_array_equal(with_carry[:, 2], without[:, 2])
