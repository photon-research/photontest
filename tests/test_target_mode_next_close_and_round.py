"""Target mode: plain-clock NextClose timing and fallback-compiled quantity formulas.

NextClose target decides on the prior row and fills at the current close; the
first bar has no prior decision.  Quantity formulas the flat evaluator cannot
compile (for example Round() of a runtime value) must still be evaluated.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices(targets: list[float], prices: list[float]):
    close = np.asarray(prices, dtype=np.float64)[:, None]
    return {
        "O": close.copy(),
        "H": close.copy(),
        "L": close.copy(),
        "C": close.copy(),
        "V": np.full_like(close, 1_000_000.0),
        "is_in_universe": np.ones_like(close, dtype=np.bool_),
        "target": np.asarray(targets, dtype=np.float64)[:, None],
    }


def _target(name, quantity_expr, *, timing, is_tracker=False, qty_type="shares"):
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


def _orders_tracker():
    return AdvancedStrategy(
        name="orders_tracker",
        side="long",
        entry_setup="True",
        setup_score="1",
        exit_rule="False",
        max_positions=1,
        qty_type="shares",
        quantity=3,
        is_tracker=True,
    )


def _run(strategies, matrices, *, bar_core="off", capital=100_000.0):
    compiled = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False, "liquidate_on_end": False},
        initial_capital=capital,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_simulation(
            compiled,
            selector_mode="realtest",
            options={"liquidate_on_end": False, "bar_core": bar_core},
        )


def _fills(state, name):
    assert state.target_state is not None
    return [
        (int(fill["bar_index"]), float(fill["signed_quantity"]))
        for fill in state.target_state.fills
        if fill.get("strategy_name") == name
        and fill.get("record_type") != "target_external_fill"
    ]


def _decision_errors(state):
    assert state.target_state is not None
    return [
        decision
        for decision in state.target_state.decisions
        if decision.get("status") == "error"
    ]


TARGETS = [2.0, 4.0, 0.0, -1.0, -1.0]
PRICES = [100.0, 110.0, 120.0, 130.0, 140.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_next_close_target_uses_prior_decision_and_fills_at_close(bar_core) -> None:
    state = _run(
        [_target("real", "target", timing="next_close")],
        _matrices(TARGETS, PRICES),
        bar_core=bar_core,
    )

    assert _decision_errors(state) == []
    # Row t-1 decides, row t close fills: +2@110, +2@120, -4@130, -1@140.
    assert _fills(state, "real") == [(1, 2.0), (2, 2.0), (3, -4.0), (4, -1.0)]
    assert state.target_state.sides[0, 0] == -1
    assert state.shares[0, 0] == 1.0
    # Long 2@110 + 2@120 closed at 130: +40+20; short 1@140 marked at 140: 0.
    assert state.equity_curves[-1, 0] == pytest.approx(100_060.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_target_formula_reads_the_decision_row_close_equity(bar_core) -> None:
    """TGT-15 (RealTest job edd5a3be): a DynamicSizing formula reads the account at its
    decision row's close for every EntryTime. HOLD (100 sh from bar 1 @100) closes bar 2 at
    200 (110,000) and opens bar 3 at 300 (120,000); each target decides Equity / 1000 on
    bar 2: RealTest 110 for NextClose, NextOpen and ThisClose (Photon gave 120, 120, 110)."""
    hold = [100.0, 100.0, 200.0, 400.0, 400.0]
    hold_open = [100.0, 100.0, 100.0, 300.0, 400.0]
    close = np.column_stack([hold] + [[100.0] * 5] * 3)
    opens = np.column_stack([hold_open] + [[100.0] * 5] * 3)
    matrices = {
        "O": opens, "H": np.maximum(opens, close), "L": np.minimum(opens, close), "C": close,
        "V": np.full_like(close, 1_000_000.0), "is_in_universe": np.ones_like(close, dtype=np.bool_),
        "seed_sig": np.zeros_like(close, dtype=np.bool_),
    }
    matrices["seed_sig"][1, 0] = True
    seed = AdvancedStrategy(name="seed", side="long", entry_setup="seed_sig", setup_score="1",
                            exit_rule="False", max_positions=1, qty_type="shares", quantity=100)
    targets = []
    for col, timing in enumerate(("next_close", "next_open", "this_close"), start=1):
        decide = np.zeros_like(close)
        decide[2, col] = 1.0
        matrices[f"dec_{timing}"] = decide
        targets.append(_target(timing, f"If(dec_{timing} > 0, Equity / 1000, Shares)", timing=timing))
    state = _run([seed] + targets, matrices, bar_core=bar_core)
    assert _decision_errors(state) == []
    assert state.core_path == ("core" if bar_core == "auto" else None)
    assert {name: _fills(state, name) for name in ("next_close", "next_open", "this_close")} == {
        "next_close": [(3, 110.0)], "next_open": [(3, 110.0)], "this_close": [(2, 110.0)]}


@pytest.mark.parametrize("tracker_kind", ["target", "orders"])
@pytest.mark.parametrize("tracker_first", [True, False])
def test_next_close_target_with_tracker_keeps_real_results(
    tracker_kind, tracker_first
) -> None:
    matrices = _matrices(TARGETS, PRICES)
    real = _target("real", "target", timing="next_close")
    tracker = (
        _target("tracker", "-target * 3", timing="next_close", is_tracker=True)
        if tracker_kind == "target"
        else _orders_tracker()
    )
    baseline = _run([real], matrices)
    combined = _run([tracker, real] if tracker_first else [real, tracker], matrices)
    real_index = 1 if tracker_first else 0

    assert _decision_errors(combined) == []
    assert _fills(combined, "real") == _fills(baseline, "real")
    assert combined.shares[real_index, 0] == baseline.shares[0, 0]
    assert combined.cash[0] == baseline.cash[0]
    assert combined.equity_curves[:, 0].tolist() == baseline.equity_curves[:, 0].tolist()
    if tracker_kind == "target":
        assert _fills(combined, "tracker") == [
            (1, -6.0), (2, -6.0), (3, 12.0), (4, 3.0)
        ]


@pytest.mark.parametrize("timing", ["this_close", "next_open", "next_close"])
@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_round_quantity_formula_matches_unrounded_equivalent(timing, bar_core) -> None:
    matrices = _matrices([0.0] * 4, [100.0, 100.0, 100.0, 100.0])
    rounded = _run(
        [_target("real", "Round(Equity * 0.1 / C)", timing=timing)],
        matrices,
        bar_core=bar_core,
    )
    plain = _run(
        [_target("real", "Equity * 0.1 / C", timing=timing)],
        matrices,
        bar_core=bar_core,
    )

    assert _decision_errors(rounded) == []
    assert _fills(plain, "real")
    assert _fills(rounded, "real") == _fills(plain, "real")
    assert rounded.shares[0, 0] == 100.0


def test_round_quantity_rounds_fractional_runtime_value() -> None:
    # Equity * 0.1 / C = 10_000 / 300 = 33.33 -> 33 shares.
    state = _run(
        [_target("real", "Round(Equity * 0.1 / C)", timing="this_close")],
        _matrices([0.0, 0.0], [300.0, 300.0]),
    )

    assert _decision_errors(state) == []
    assert _fills(state, "real") == [(0, 33.0)]


def test_fallback_quantity_reads_target_position_shares_and_side() -> None:
    # Round() forces the fallback evaluator; it must see the target position's
    # own side (-1 after the first short), not the strategy's declared long side.
    state = _run(
        [
            _target(
                "real",
                "Round(If(Shares == 0, -2, If(Side == -1, 0, 7)))",
                timing="this_close",
            )
        ],
        _matrices([0.0, 0.0], [100.0, 100.0]),
    )

    assert _decision_errors(state) == []
    assert [a.target_quantity for a in state.target_state.adjustments] == [-2.0, 0.0]


@pytest.mark.parametrize(
    "quantity_expr",
    [
        "Round(1 + LongExp * 100)",
        "Round(1 + LongExp * 100, 0)",
        "Sqrt(Equity) / 10",
        "Sqr(LongExp) + NoNaN(Equity / C, 0) * 0.01",
    ],
)
def test_other_fallback_quantity_forms_trade(quantity_expr) -> None:
    compiled = compile_portfolio(
        [_target("real", quantity_expr, timing="this_close")],
        _matrices([0.0, 0.0], [100.0, 100.0]),
        options={},
        initial_capital=100_000.0,
    )
    assert compiled.strategies[0].quantity_fallback_ast is not None

    state = _run(
        [_target("real", quantity_expr, timing="this_close")],
        _matrices([0.0, 0.0], [100.0, 100.0]),
    )

    assert _decision_errors(state) == []
    assert _fills(state, "real")
    assert state.shares[0, 0] > 0.0


def test_next_close_target_with_prev_bar_entries_skips_bar_zero() -> None:
    """With use_prev_bar_for_entries the bar-0 NextClose boundary has no decision row; the
    loop once raised a bare StopIteration there."""
    compiled = compile_portfolio(
        [_target("real", "target", timing="next_close")],
        _matrices([2.0, 2.0, 0.0], [100.0, 100.0, 100.0]),
        options={"use_prev_bar_for_entries": True, "liquidate_on_end": False},
        initial_capital=1_000.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = run_simulation(compiled, selector_mode="realtest", options={"liquidate_on_end": False})
    assert _decision_errors(state) == []
    assert all(int(decision["bar_index"]) > 0 for decision in state.target_state.decisions)
