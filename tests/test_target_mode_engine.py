from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(targets: list[float], prices: list[float] | None = None):
    close = np.asarray(prices or [100.0] * len(targets), dtype=np.float64)[:, None]
    return {
        "O": close.copy(),
        "H": close.copy(),
        "L": close.copy(),
        "C": close.copy(),
        "V": np.full_like(close, 1_000_000.0),
        "is_in_universe": np.ones_like(close, dtype=np.bool_),
        "target": np.asarray(targets, dtype=np.float64)[:, None],
    }


def _strategy(
    *,
    timing: str = "next_open",
    qty_type: str = "shares",
    name: str = "allocator",
    quantity_expr: str = "target",
    is_tracker: bool = False,
):
    return AdvancedStrategy(
        name=name,
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr=quantity_expr,
        qty_type=qty_type,
        entry_time=timing,
        exit_time=timing,
        is_tracker=is_tracker,
    )


def _run(
    targets: list[float],
    prices: list[float] | None = None,
    *,
    timing: str = "next_open",
    liquidate_on_end: bool = False,
):
    compiled = compile_portfolio(
        [_strategy(timing=timing)],
        _matrices(targets, prices),
        options={"use_prev_bar_for_entries": True},
        initial_capital=1_000.0,
    )
    assert not np.any(compiled.entry_signals_packed)
    assert compiled.strategies[0].position_mode == "target"
    return run_simulation(
        compiled,
        selector_mode="realtest",
        options={"liquidate_on_end": liquidate_on_end},
    )


def _run_target_book(
    order: list[tuple[str, str, bool]],
    *,
    targets: list[float] | None = None,
    prices: list[float] | None = None,
    volumes: list[float] | None = None,
    options: dict | None = None,
):
    matrices = _matrices(
        targets or [2.0, 2.0, 0.0],
        prices or [100.0, 110.0, 120.0],
    )
    if volumes is not None:
        matrices["V"] = np.asarray(volumes, dtype=np.float64)[:, None]
    strategies = [
        _strategy(name=name, quantity_expr=quantity_expr, is_tracker=is_tracker)
        for name, quantity_expr, is_tracker in order
    ]
    run_options = {"liquidate_on_end": False, **dict(options or {})}
    compiled = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": True, **run_options},
        initial_capital=1_000.0,
    )
    return run_simulation(
        compiled,
        selector_mode="realtest",
        options=run_options,
    )


def _external_target_quantities(state) -> list[float]:
    assert state.target_state is not None
    return [
        float(fill["external_signed_quantity"])
        for fill in state.target_state.fills
        if fill.get("record_type") == "target_external_fill"
    ]


def test_next_open_target_opens_then_reverses_using_prior_close_decision() -> None:
    state = _run([2.0, -1.0, -1.0], [100.0, 110.0, 120.0])

    assert state.target_state is not None
    assert state.active[0, 0]
    assert state.target_state.sides[0, 0] == -1
    assert state.shares[0, 0] == 1.0
    assert state.cash[0] == 1_140.0
    assert state.equity_curves[-1, 0] == 1_020.0
    assert len(state.target_state.episodes) == 1
    assert state.target_state.episodes[0].gross_pnl == 20.0


def test_next_open_weight_uses_prior_decision_target_and_reference_price() -> None:
    strategy = _strategy(qty_type="weight")
    compiled = compile_portfolio(
        [strategy],
        _matrices([0.10, 0.20, 0.30], [100.0, 200.0, 300.0]),
        options={"use_prev_bar_for_entries": True},
        initial_capital=1_000.0,
    )

    state = run_simulation(
        compiled, selector_mode="realtest", options={"liquidate_on_end": False}
    )

    # Bar 1 executes the bar-0 10% target using bar-0 close (100), not the
    # unknown execution open (200): one share. Bar 2 executes bar-1's 20%
    # decision using its 200 reference: still one share, so no adjustment.
    assert state.shares[0, 0] == 1.0
    assert [item.target_quantity for item in state.target_state.adjustments] == [1.0]
    assert state.target_state.adjustment_context[
        state.target_state.adjustments[0].adjustment_id
    ]["reference_price"] == 100.0


def test_this_close_target_add_trim_flatten_and_reverse() -> None:
    state = _run([2.0, 4.0, 1.0, -1.0, 0.0], [100, 105, 110, 115, 120], timing="this_close")

    assert not state.active[0, 0]
    assert state.shares[0, 0] == 0.0
    assert state.cash[0] == pytest.approx(1_030.0)
    assert state.equity_curves[-1, 0] == pytest.approx(1_030.0)
    assert state.target_state is not None
    assert len(state.target_state.adjustments) == 5


def test_target_liquidate_on_end_uses_target_side_and_lots() -> None:
    state = _run([0.0, -2.0], [100.0, 110.0], timing="this_close", liquidate_on_end=True)

    assert not state.active[0, 0]
    assert state.target_state is not None
    assert state.target_state.sides[0, 0] == 0
    assert state.cash[0] == 1_000.0
    assert len(state.target_state.episodes) == 1


def test_target_timing_must_match_at_compile_boundary() -> None:
    strategy = _strategy()
    strategy.exit_time = "this_close"
    with pytest.raises(ValueError, match="entry_time and exit_time must match"):
        compile_portfolio(
            [strategy], _matrices([1.0, 1.0]), options={}, initial_capital=1_000.0
        )


def test_target_formula_reads_combined_shares_side_and_weighted_basis() -> None:
    strategy = _strategy(timing="this_close")
    strategy.quantity_expr = "If(Shares == 0, -2, If(Side == -1 and FillPrice > 0, 0, 0))"
    compiled = compile_portfolio(
        [strategy], _matrices([0.0, 0.0]), options={}, initial_capital=1_000.0
    )

    state = run_simulation(
        compiled,
        selector_mode="realtest",
        options={"liquidate_on_end": False},
    )

    assert not state.active[0, 0]
    assert state.target_state is not None
    assert [adjustment.target_quantity for adjustment in state.target_state.adjustments] == [
        -2.0,
        0.0,
    ]


def test_target_split_adjusts_canonical_position_and_lots_before_reduction() -> None:
    compiled = compile_portfolio(
        [_strategy(timing="this_close")],
        _matrices([2.0, 4.0, 0.0], [100.0, 50.0, 60.0]),
        options={},
        initial_capital=1_000.0,
    )
    split = np.ones((3, 1), dtype=np.float64)
    split[1, 0] = 2.0

    state = run_simulation(
        compiled,
        selector_mode="realtest",
        options={"split_matrix": split, "liquidate_on_end": False},
    )

    assert not state.active[0, 0]
    assert state.cash[0] == 1_040.0
    assert state.target_state is not None
    assert sum(episode.gross_pnl for episode in state.target_state.episodes) == 40.0


def test_opposing_tracker_target_does_not_net_real_broker_fill() -> None:
    baseline = _run_target_book([("real", "target", False)])
    combined = _run_target_book(
        [("real", "target", False), ("tracker", "-target", True)]
    )

    assert combined.cash[0] == baseline.cash[0]
    assert combined.equity_curves[:, 0].tolist() == baseline.equity_curves[:, 0].tolist()
    assert combined.target_state is not None
    assert combined.target_state.sides[:, 0].tolist() == [1, -1]
    assert combined.shares[:, 0].tolist() == [2.0, 2.0]
    assert _external_target_quantities(combined) == [2.0]
    tracker_adjustment = next(
        adjustment
        for adjustment in combined.target_state.adjustments
        if adjustment.strategy_name == "tracker"
    )
    tracker_context = combined.target_state.adjustment_context[
        tracker_adjustment.adjustment_id
    ]
    assert tracker_context["broker_net_quantity_before"] == 2.0
    assert tracker_context["broker_net_quantity_after"] == 2.0


def test_target_tracker_only_book_has_no_account_or_external_fill() -> None:
    state = _run_target_book([("tracker", "-target", True)])

    assert state.cash[0] == 1_000.0
    assert state.equity_curves[:, 0].tolist() == [1_000.0, 1_000.0, 1_000.0]
    assert state.target_state is not None
    assert state.target_state.sides[0, 0] == -1
    assert state.shares[0, 0] == 2.0
    assert _external_target_quantities(state) == []


@pytest.mark.parametrize(
    "order",
    [
        [("tracker_a", "-target", True), ("real", "target", False)],
        [
            ("tracker_b", "target * 3", True),
            ("real", "target", False),
            ("tracker_a", "-target", True),
        ],
    ],
)
def test_target_tracker_reorder_and_multiplicity_preserve_account(order) -> None:
    options = {"account_ledger_audit": True}
    baseline = _run_target_book(
        [("real", "target", False)], options=options
    )
    combined = _run_target_book(order, options=options)

    real_index = next(index for index, item in enumerate(order) if item[0] == "real")
    assert combined.cash[0] == baseline.cash[0]
    assert combined.equity_curves[:, 0].tolist() == baseline.equity_curves[:, 0].tolist()
    assert combined.shares[real_index, 0] == baseline.shares[0, 0]
    assert _external_target_quantities(combined) == _external_target_quantities(baseline)
    assert combined.account_ledger_events is not None
    assert baseline.account_ledger_events is not None
    account_projection = lambda events: [
        (event.component, event.cash_delta, event.pnl_delta, event.position_mark_delta)
        for event in events
    ]
    assert account_projection(combined.account_ledger_events) == account_projection(
        baseline.account_ledger_events
    )


def test_target_tracker_does_not_consume_real_volume_budget() -> None:
    options = {"max_volume_participation": 0.5}
    baseline = _run_target_book(
        [("real", "target", False)], volumes=[1.0, 1.0, 1.0], options=options
    )
    combined = _run_target_book(
        [("real", "target", False), ("tracker", "-target", True)],
        volumes=[1.0, 1.0, 1.0],
        options=options,
    )

    assert combined.cash[0] == baseline.cash[0]
    assert combined.shares[0, 0] == baseline.shares[0, 0]
    assert _external_target_quantities(combined) == _external_target_quantities(baseline)
    assert combined.target_state is not None
    assert combined.target_state.sides[1, 0] == -1
    assert combined.shares[1, 0] == 2.0


def test_target_tracker_does_not_offset_real_account_constraint() -> None:
    options = {"max_symbol_exposure": 0.2}
    baseline = _run_target_book(
        [("real", "target", False)],
        targets=[4.0, 4.0, 0.0],
        options=options,
    )
    combined = _run_target_book(
        [("real", "target", False), ("tracker", "-target", True)],
        targets=[4.0, 4.0, 0.0],
        options=options,
    )

    assert combined.cash[0] == baseline.cash[0]
    assert combined.shares[0, 0] == baseline.shares[0, 0]
    assert _external_target_quantities(combined) == _external_target_quantities(baseline)
    assert combined.target_state is not None
    assert combined.target_state.sides[1, 0] == -1
    assert combined.shares[1, 0] == 4.0


def test_target_tracker_is_excluded_from_stats_group_account_totals() -> None:
    strategies = [
        _strategy(name="real", timing="this_close"),
        _strategy(
            name="tracker",
            timing="this_close",
            quantity_expr="-target",
            is_tracker=True,
        ),
    ]
    compiled = compile_portfolio(
        strategies,
        _matrices([1.0, 2.0], [100.0, 100.0]),
        options={
            "stats_groups": [
                {
                    "name": "account",
                    "strategies": "ALL",
                    "max_invested": 250.0,
                }
            ]
        },
        initial_capital=1_000.0,
    )

    state = run_simulation(
        compiled,
        selector_mode="realtest",
        options={"liquidate_on_end": False},
    )

    assert state.target_state is not None
    assert state.target_state.sides[:, 0].tolist() == [1, -1]
    assert state.shares[:, 0].tolist() == [2.0, 2.0]
    assert _external_target_quantities(state) == [1.0, 1.0]


def test_target_tracker_honors_explicit_stats_group_cap() -> None:
    tracker = _strategy(
        name="tracker",
        timing="this_close",
        quantity_expr="target",
        is_tracker=True,
    )
    compiled = compile_portfolio(
        [tracker],
        _matrices([2.0, 2.0], [100.0, 100.0]),
        options={
            "stats_groups": [
                {
                    "name": "tracker_local",
                    "strategies": ["tracker"],
                    "max_invested": 150.0,
                }
            ]
        },
        initial_capital=1_000.0,
    )

    state = run_simulation(
        compiled,
        selector_mode="realtest",
        options={"liquidate_on_end": False},
    )

    assert not state.active[0, 0]
    assert state.target_state is not None
    assert {
        adjustment.reason for adjustment in state.target_state.adjustments
    } == {"stats_group_cap:max_invested"}
    assert state.cash[0] == 1_000.0
    assert state.equity_curves[:, 0].tolist() == [1_000.0, 1_000.0]


def test_target_tracker_reserves_explicit_group_capacity_within_decision() -> None:
    close = np.full((2, 2), 100.0, dtype=np.float64)
    matrices = {
        "O": close.copy(),
        "H": close.copy(),
        "L": close.copy(),
        "C": close.copy(),
        "V": np.full_like(close, 1_000_000.0),
        "is_in_universe": np.ones_like(close, dtype=bool),
        "target": np.ones_like(close),
    }
    tracker = _strategy(
        name="tracker",
        timing="this_close",
        quantity_expr="target",
        is_tracker=True,
    )
    compiled = compile_portfolio(
        [tracker],
        matrices,
        options={
            "stats_groups": [
                {
                    "name": "tracker_local",
                    "strategies": ["tracker"],
                    "max_invested": 150.0,
                }
            ]
        },
        initial_capital=1_000.0,
    )

    state = run_simulation(
        compiled,
        selector_mode="realtest",
        options={"liquidate_on_end": False},
    )

    assert np.count_nonzero(state.active[0]) == 1
    assert state.shares[0].sum() == 1.0
    assert state.target_state is not None
    assert any(
        adjustment.reason == "stats_group_cap:max_invested"
        for adjustment in state.target_state.adjustments
    )


def test_target_tracker_liquidation_is_analytic_only() -> None:
    options = {"liquidate_on_end": True, "account_ledger_audit": True}
    baseline = _run_target_book(
        [("real", "target", False)], options=options
    )
    combined = _run_target_book(
        [("real", "target", False), ("tracker", "-target", True)],
        options=options,
    )

    assert combined.cash[0] == baseline.cash[0]
    assert combined.equity_curves[:, 0].tolist() == baseline.equity_curves[:, 0].tolist()
    assert not np.any(combined.active)
    assert _external_target_quantities(combined) == _external_target_quantities(baseline)
    assert combined.account_ledger_events is not None
    assert baseline.account_ledger_events is not None
    assert [
        (event.component, event.cash_delta, event.pnl_delta)
        for event in combined.account_ledger_events
    ] == [
        (event.component, event.cash_delta, event.pnl_delta)
        for event in baseline.account_ledger_events
    ]


def test_target_tracker_keeps_local_commission_without_account_debit() -> None:
    options = {"fee_model": "commission", "commission_fixed": 2.0}
    baseline = _run_target_book(
        [("real", "target", False)], options=options
    )
    combined = _run_target_book(
        [("real", "target", False), ("tracker", "-target", True)],
        options=options,
    )

    assert combined.cash[0] == baseline.cash[0]
    assert combined.equity_curves[:, 0].tolist() == baseline.equity_curves[:, 0].tolist()
    assert combined.target_state is not None
    tracker_fills = [
        fill
        for fill in combined.target_state.fills
        if fill.get("record_type") == "target_attribution_fill"
        and fill.get("strategy_name") == "tracker"
    ]
    assert [fill["commission"] for fill in tracker_fills] == [2.0]


def test_target_account_results_exclude_tracker_activity_and_positions():
    from photontest.engine.results import build_results
    def result(include_tracker):
        real = _strategy()
        strategies = [real]
        if include_tracker:
            tracker = _strategy()
            tracker.name = "shadow"
            tracker.is_tracker = True
            tracker.quantity_expr = "-target"
            strategies.append(tracker)
        portfolio = compile_portfolio(strategies, _matrices([2., 2., 0.], [100., 110., 120.]),
                                      options={}, initial_capital=1000.)
        state = run_simulation(portfolio, selector_mode="realtest", options={})
        return {r["strategy_name"]: r for r in build_results(state, portfolio)}
    baseline, combined = result(False), result(True)
    assert combined["shadow"]["target"]["fills"]
    assert combined["PORTFOLIO"]["target"] == baseline["PORTFOLIO"]["target"]


def test_target_tracker_percent_uses_own_marked_equity() -> None:
    compiled = compile_portfolio(
        [_strategy(name="tracker", timing="this_close", qty_type="percent", is_tracker=True)],
        _matrices([0.5, 0.5], [100., 200.]),
        options={"qty_round_step": 0., "qty_lot_size": 0.01}, initial_capital=1000.,
    )
    state = run_simulation(compiled, selector_mode="realtest",
                           options={"liquidate_on_end": False, "qty_round_step": 0., "qty_lot_size": 0.01})
    assert state.shares[0, 0] == pytest.approx(3.75)
    np.testing.assert_array_equal(state.equity_curves[:, 0], [1000., 1000.])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_target_nonpositive_equity_records_an_error_decision_and_continues(bar_core) -> None:
    # TGT-6: non-positive planning equity raised ValueError and ended the run. The decision
    # now records an error (as planner errors do), nothing trades, and the run continues.
    compiled = compile_portfolio(
        [_strategy(timing="this_close")],
        _matrices([-5.0, -5.0, -1.0, -1.0], [100.0, 100.0, 400.0, 400.0]),
        options={"use_prev_bar_for_entries": True},
        initial_capital=1_000.0,
    )
    state = run_simulation(compiled, selector_mode="realtest",
                           options={"liquidate_on_end": False, "bar_core": bar_core})
    if bar_core == "auto":
        assert state.core_path == "core", state.core_path
    decisions = state.target_state.decisions
    assert [d["status"] for d in decisions] == ["planned", "planned", "error", "error"]
    assert decisions[2]["error_type"] == "ValueError"
    assert decisions[2]["error"] == "target planning requires positive finite account equity"
    assert decisions[2]["order_count"] == 0
    assert state.shares[0, 0] == pytest.approx(5.0)  # the short is kept
    assert state.equity_curves[-1, 0] == pytest.approx(-500.0)
