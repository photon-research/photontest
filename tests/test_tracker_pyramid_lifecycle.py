"""Tracker pyramid adds and trailing exits share mechanics without account effects."""

from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results


def _strategy(name: str, *, tracker: bool, quantity: float = 1.0) -> AdvancedStrategy:
    return AdvancedStrategy(
        name=name,
        side="long",
        is_tracker=tracker,
        entry_setup="Entry",
        exit_rule="0",
        qty_type="shares",
        quantity=quantity,
        max_positions=1,
        allow_pyramid=True,
        max_pyramid=1,
        commission="1",
    )


def _matrices(
    *,
    volumes: list[float] | None = None,
    unavailable_opens_after_entry: bool = False,
) -> dict[str, np.ndarray]:
    close = np.asarray([100.0, 100.0, 120.0, 120.0, 100.0, 100.0])[:, None]
    entry = np.zeros_like(close, dtype=bool)
    entry[[0, 2, 3], 0] = True
    volume = np.asarray(volumes or [1e7] * len(close), dtype=float)[:, None]
    open_prices = close.copy()
    if unavailable_opens_after_entry:
        open_prices[1:, 0] = np.nan
    return {
        "O": open_prices,
        "H": close + 0.01,
        "L": close - 0.01,
        "C": close.copy(),
        "V": volume,
        "is_in_universe": np.ones_like(close, dtype=bool),
        "Entry": entry,
    }


def _run(
    strategies: list[AdvancedStrategy],
    *,
    shared_cash: bool = True,
    volumes: list[float] | None = None,
    unavailable_opens_after_entry: bool = False,
    extra_options: dict[str, object] | None = None,
):
    options: dict[str, object] = {
        "use_prev_bar_for_entries": False,
        "allow_multi_strategy_same_symbol": True,
        "shared_cash": shared_cash,
        "liquidate_on_end": True,
        "pyramid_trailing_stop_pct": 5.0,
        "fee_model": "commission",
        "account_ledger_audit": True,
    }
    options.update(extra_options or {})
    portfolio = compile_portfolio(
        strategies,
        _matrices(
            volumes=volumes,
            unavailable_opens_after_entry=unavailable_opens_after_entry,
        ),
        options=options,
        initial_capital=10_000.0,
    )
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    results = {row["strategy_name"]: row for row in build_results(state, portfolio)}
    return state, results


def _account_events(state) -> list[tuple[str, float, float, float]]:
    assert state.account_ledger_events is not None
    return [
        (event.component, event.cash_delta, event.pnl_delta, event.position_mark_delta)
        for event in state.account_ledger_events
    ]


@pytest.mark.parametrize("shared_cash", [True, False])
@pytest.mark.parametrize("tracker_first", [True, False])
def test_tracker_pyramid_and_trailing_preserve_real_account(
    shared_cash: bool, tracker_first: bool
) -> None:
    baseline_state, baseline_results = _run(
        [_strategy("Real", tracker=False)], shared_cash=shared_cash
    )
    real = _strategy("Real", tracker=False)
    tracker = _strategy("Tracker", tracker=True)
    combined_order = [tracker, real] if tracker_first else [real, tracker]
    combined_state, combined_results = _run(
        combined_order, shared_cash=shared_cash
    )

    np.testing.assert_array_equal(
        combined_results["PORTFOLIO"]["equity_curve"],
        baseline_results["PORTFOLIO"]["equity_curve"],
    )
    assert combined_results["Real"]["trades"] == baseline_results["Real"]["trades"]
    assert combined_state.cash[0] == baseline_state.cash[0]
    assert _account_events(combined_state) == _account_events(baseline_state)

    trade = combined_results["Tracker"]["trades"][0]
    assert trade["shares"] == 2.0
    assert trade["entry_date"] == 0
    assert trade["entry_price"] == pytest.approx(110.0)
    assert trade["exit_kind"] == "pyramid_trailing_stop"
    assert trade["gross_pnl"] == pytest.approx(-20.0)
    assert trade["direct_costs"] == pytest.approx(3.0)
    assert trade["pnl"] == pytest.approx(-23.0)


def test_tracker_pyramid_obeys_local_cap_but_skips_account_and_volume_caps() -> None:
    state, results = _run(
        [_strategy("Tracker", tracker=True)],
        volumes=[1e7, 1e7, 1.0, 1e7, 1e7, 1e7],
        extra_options={
            "max_invested": 50.0,
            "max_volume_participation": 0.01,
        },
    )

    trade = results["Tracker"]["trades"][0]
    assert trade["shares"] == 2.0
    assert trade["exit_kind"] == "pyramid_trailing_stop"
    assert not np.any(state.active)


def test_tracker_pyramid_is_not_clipped_to_account_cash() -> None:
    _, results = _run([_strategy("Tracker", tracker=True, quantity=100.0)])

    trade = results["Tracker"]["trades"][0]
    assert trade["shares"] == 200.0
    assert trade["entry_price"] == pytest.approx(110.0)


@pytest.mark.parametrize(
    ("members", "expected_shares", "expected_exit_kind"),
    [
        (["Tracker"], 1.0, "eod"),
        ("ALL", 2.0, "pyramid_trailing_stop"),
    ],
)
def test_tracker_pyramid_honors_compiled_stats_group_membership(
    members, expected_shares: float, expected_exit_kind: str
) -> None:
    _, results = _run(
        [_strategy("Tracker", tracker=True)],
        extra_options={
            "stats_groups": [
                {
                    "name": "declared_group",
                    "strategies": members,
                    "max_invested": 150.0,
                }
            ]
        },
    )

    trade = results["Tracker"]["trades"][0]
    assert trade["shares"] == expected_shares
    assert trade["exit_kind"] == expected_exit_kind


def test_tracker_pyramid_continues_while_account_maintenance_is_breached() -> None:
    state, results = _run(
        [
            _strategy("Real", tracker=False, quantity=2.0),
            _strategy("Tracker", tracker=True),
        ],
        unavailable_opens_after_entry=True,
        extra_options={
            "liquidate_on_end": False,
            "futures_margin": 20_000.0,
            "maintenance_margin_frac": 0.5,
            "maintenance_action_mode": "schedule_conservative",
        },
    )

    assert state.maintenance_exit_pending is not None
    assert any(d.status == "actions_proposed" for d in state.maintenance_decisions)
    # G3: no later open comes, but the engine cannot know that at the bar, so the queued cell
    # waits to the end (was: MM-4 dropped it, judged from the whole file)
    assert state.maintenance_exit_pending[0, 0]
    assert state.maintenance_terminal_status == "end_of_data_pending"
    trade = results["Tracker"]["trades"][0]
    assert trade["shares"] == 2.0
    assert trade["exit_kind"] == "pyramid_trailing_stop"


def test_spill_adds_accumulate_each_commission() -> None:
    close = np.full((7, 1), 100.0)
    entry = np.zeros_like(close, dtype=bool)
    entry[0, 0] = True
    matrices = {
        "O": close.copy(),
        "H": close + 0.01,
        "L": close - 0.01,
        "C": close.copy(),
        "V": np.full_like(close, 2_000.0),
        "is_in_universe": np.ones_like(close, dtype=bool),
        "Entry": entry,
    }
    strategy = AdvancedStrategy(
        name="Real",
        side="long",
        entry_setup="Entry",
        exit_rule="0",
        qty_type="shares",
        quantity=1_000.0,
        commission="1",
    )
    options = {
        "use_prev_bar_for_entries": False,
        "liquidate_on_end": True,
        "fee_model": "commission",
        "max_volume_participation": 0.1,
        "volume_overflow": "spill",
        "entry_order_days": 50,
    }
    portfolio = compile_portfolio(
        [strategy], matrices, options=options, initial_capital=1_000_000.0
    )
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    result = {row["strategy_name"]: row for row in build_results(state, portfolio)}

    trade = result["Real"]["trades"][0]
    assert trade["shares"] == 1_000.0
    assert trade["direct_costs"] == pytest.approx(6.0)
