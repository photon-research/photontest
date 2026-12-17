"""Tracker carry is analytic and cannot mutate the real account."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results


@dataclass(frozen=True)
class _Run:
    state: object
    results: dict[str, dict]


def _run(
    carry: str | None,
    *,
    tracker_side: str = "long",
    tracker_first: bool = False,
    include_tracker: bool = True,
    shared_cash: bool = True,
    split: bool = False,
    tracker_exit_rule: str = "0",
    tracker_commission: str | None = None,
) -> _Run:
    days = 4
    prices = np.full((days, 2), 100.0, dtype=np.float64)
    if split:
        prices[2:, :] = 50.0
    matrices: dict[str, np.ndarray | str] = {
        key: prices.copy() for key in ("O", "H", "L", "C")
    }
    matrices["V"] = np.full_like(prices, 1_000_000.0)
    matrices["is_in_universe"] = np.ones_like(prices, dtype=bool)
    for setup, column in (("RealEntry", 0), ("TrackerEntry", 1)):
        signal = np.zeros_like(prices, dtype=bool)
        signal[0, column] = True
        matrices[setup] = signal

    if carry == "dividend":
        dividends = np.zeros_like(prices)
        dividends[2, :] = 1.5
        matrices["dividend"] = dividends
    elif carry == "funding":
        matrices["funding_rate"] = np.full_like(prices, 0.001)
    elif carry == "roll":
        roll = np.zeros_like(prices)
        roll[2, :] = 0.4
        matrices["futures_roll_cost"] = roll
        matrices["roll_cost_policy"] = "apply"
        matrices["roll_cost_source"] = "tracker_carry_test"

    if split:
        split_ratio = np.ones_like(prices)
        split_ratio[2, :] = 2.0
        matrices["split_ratio"] = split_ratio

    real = AdvancedStrategy(
        name="Real",
        side="long",
        entry_setup="RealEntry",
        exit_rule="0",
        qty_type="shares",
        quantity=2.0,
        max_positions=1,
    )
    tracker = AdvancedStrategy(
        name="Tracker",
        side=tracker_side,
        is_tracker=True,
        entry_setup="TrackerEntry",
        exit_rule=tracker_exit_rule,
        qty_type="shares",
        quantity=2.0,
        max_positions=1,
        commission=tracker_commission,
    )
    strategies = (
        ([tracker, real] if tracker_first else [real, tracker])
        if include_tracker
        else [real]
    )
    options: dict[str, object] = {
        "use_prev_bar_for_entries": False,
        "shared_cash": shared_cash,
        "liquidate_on_end": True,
        "fee_bps": 0.0,
        "slippage_bps": 0.0,
        "account_ledger_audit": True,
    }
    if carry == "dividend" or split:
        options["corporate_action_policy"] = "separate_actions"
    if carry == "funding":
        options["accrue_funding"] = True
        options["attribute_funding_per_trade"] = True
    if carry == "roll":
        options["attribute_roll_per_trade"] = True
    if carry == "financing":
        options.update(
            {
                "accrue_financing_interest": True,
                "long_financing_rate_annual": 0.252,
                "short_borrow_rate_annual": 0.252,
                "financing_periods_per_year": 252.0,
            }
        )
    if tracker_commission is not None:
        options["fee_model"] = "commission"

    portfolio = compile_portfolio(
        strategies,
        matrices,
        options=options,
        initial_capital=100_000.0,
    )
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    results = {row["strategy_name"]: row for row in build_results(state, portfolio)}
    return _Run(state=state, results=results)


def _account_events(state: object) -> list[tuple[object, str, float, float, float]]:
    events = getattr(state, "account_ledger_events")
    assert events is not None
    return [
        (
            event.observed_at,
            str(event.component),
            float(event.cash_delta),
            float(event.pnl_delta),
            float(event.position_mark_delta),
        )
        for event in events
    ]


@pytest.mark.parametrize("shared_cash", [True, False])
@pytest.mark.parametrize("tracker_first", [True, False])
@pytest.mark.parametrize("carry", ["dividend", "funding", "roll", "financing"])
def test_tracker_carry_preserves_real_account(
    carry: str, shared_cash: bool, tracker_first: bool
) -> None:
    combined = _run(
        carry,
        shared_cash=shared_cash,
        tracker_first=tracker_first,
    )

    # Keep the same economic input and remove only the tracker strategy.
    baseline = _run(carry, shared_cash=shared_cash, include_tracker=False)

    np.testing.assert_array_equal(
        combined.results["PORTFOLIO"]["equity_curve"],
        baseline.results["PORTFOLIO"]["equity_curve"],
    )
    assert combined.results["Real"]["trades"] == baseline.results["Real"]["trades"]
    assert float(combined.state.cash[0]) == float(baseline.state.cash[0])
    assert _account_events(combined.state) == _account_events(baseline.state)


@pytest.mark.parametrize(
    ("carry", "side", "expected_carry"),
    [
        ("dividend", "long", 3.0),
        ("dividend", "short", -3.0),
        ("funding", "long", -0.8),
        ("funding", "short", 0.8),
        ("roll", "long", -0.8),
        ("roll", "short", 0.8),
        ("financing", "long", -0.8),
        ("financing", "short", -0.8),
    ],
)
def test_tracker_curve_includes_exact_carry(
    carry: str, side: str, expected_carry: float
) -> None:
    carried = _run(carry, tracker_side=side)
    plain = _run(None, tracker_side=side)

    carried_curve = np.asarray(carried.results["Tracker"]["equity_curve"], dtype=float)
    plain_curve = np.asarray(plain.results["Tracker"]["equity_curve"], dtype=float)
    assert carried_curve[-1] - plain_curve[-1] == pytest.approx(expected_carry)
    assert carried.results["Tracker"]["equity_curve_basis"] == "net"


@pytest.mark.parametrize(("side", "expected"), [("long", 100_001.0), ("short", 99_995.0)])
def test_tracker_curve_reconciles_carry_and_commissions(side: str, expected: float) -> None:
    run = _run("dividend", tracker_side=side, tracker_commission="1")

    trade = run.results["Tracker"]["trades"][0]
    assert trade["gross_pnl"] == pytest.approx(0.0)
    assert trade["direct_costs"] == pytest.approx(2.0)
    assert run.results["Tracker"]["equity_curve"][-1] == pytest.approx(expected)


def test_split_adjusts_tracker_shares_before_once_only_dividend() -> None:
    carried = _run("dividend", split=True)
    plain = _run(None, split=True)

    assert (
        carried.results["Tracker"]["equity_curve"][-1]
        - plain.results["Tracker"]["equity_curve"][-1]
    ) == pytest.approx(6.0)
    assert carried.results["Tracker"]["trades"][0]["shares"] == pytest.approx(4.0)


def test_tracker_runtime_strategy_equity_includes_accrued_carry() -> None:
    run = _run(
        "funding",
        tracker_exit_rule="StrategyEquity < 99999.5",
    )

    trade = run.results["Tracker"]["trades"][0]
    assert trade["exit_kind"] == "market"
    assert trade["exit_date"] == 3
