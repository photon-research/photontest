"""A target owner whose plan fails is named by a runtime/target_plan warning (A-B1).

Recoverable (live robustness invariant): the failed owners place no orders at that boundary,
the error decision is kept, and the run continues; owners in another batch still trade.
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from tests.test_target_mode_engine import _matrices, _strategy


def _run(bad_expr: str, *, bad_targets, good_timing="this_close", bar_core="off", options=None):
    matrices = _matrices([0.0] * len(bad_targets))
    matrices["ta"] = np.asarray(bad_targets, dtype=np.float64)[:, None]
    matrices["tb"] = np.full_like(matrices["ta"], 3.0)
    strategies = [
        _strategy(name="bad", quantity_expr=bad_expr),
        _strategy(name="good", quantity_expr="tb", timing=good_timing),
    ]
    run_options = {"liquidate_on_end": False, "bar_core": bar_core, **dict(options or {})}
    compiled = compile_portfolio(strategies, matrices, options={"use_prev_bar_for_entries": True},
                                 initial_capital=10_000.0)
    with pytest.warns(UserWarning) if not run_options.get("strict_exceptions") else nullcontext():
        return run_simulation(compiled, selector_mode="realtest", options=run_options)


def _plan_warnings(state):
    return [w for w in state.runtime_warnings if w.get("handler") == "target_plan"]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_planner_error_is_a_named_warning_and_the_other_batch_trades(bar_core):
    # bad's target on row 2 is not finite: plan_targets refuses its batch at bar 3
    state = _run("ta", bad_targets=[2.0, 2.0, np.inf, 2.0, 2.0], bar_core=bar_core)
    if bar_core == "auto":
        assert state.core_path == "core", state.core_path
    errors = [d for d in state.target_state.decisions if d["status"] == "error"]
    assert [(d["bar_index"], d["strategy_names"], d["error_type"]) for d in errors] == [
        (3, ["bad"], "TargetPlanningError")]
    [warning] = _plan_warnings(state)
    assert warning["strategy"] == "bad" and warning["bar"] == 3
    assert warning["exception_type"] == "TargetPlanningError"
    assert warning["fallback_action"] == "skip_target_boundary"
    assert warning["message"].startswith("next_open boundary: bad/")
    assert "target must be finite" in warning["message"]
    # bad holds its 2 shares through the failed boundary; good (this_close batch) trades
    assert state.shares[0, 0] == pytest.approx(2.0)
    assert state.shares[1, 0] == pytest.approx(3.0)
    orders = state.target_state.orders
    assert any(order["strategy_name"] == "good" for order in orders)
    assert not [order for order in orders if order["strategy_name"] == "bad" and order["bar_index"] == 3]


def test_numba_core_reports_the_same_warnings_as_the_loop():
    loop = _run("ta", bad_targets=[2.0, 2.0, np.inf, 2.0, 2.0], bar_core="off")
    core = _run("ta", bad_targets=[2.0, 2.0, np.inf, 2.0, 2.0], bar_core="auto")
    assert core.core_path == "core", core.core_path
    assert core.runtime_warnings == loop.runtime_warnings
    assert core.target_state.decisions == loop.target_state.decisions


def test_raising_target_formula_is_a_named_warning_and_the_other_batch_trades():
    # Round's digits are infinite on row 2: the formula raises OverflowError at bar 3
    state = _run("Shares + Round(2, ta)", bad_targets=[0.0, 0.0, np.inf, 0.0, 0.0])
    errors = [d for d in state.target_state.decisions if d["status"] == "error"]
    assert [(d["bar_index"], d["strategy_names"], d["error_type"]) for d in errors] == [
        (3, ["bad"], "OverflowError")]
    [warning] = _plan_warnings(state)
    assert (warning["strategy"], warning["bar"], warning["exception_type"]) == ("bad", 3, "OverflowError")
    assert warning["message"] == "next_open boundary: cannot convert float infinity to integer"
    assert state.shares[1, 0] == pytest.approx(3.0)


def test_every_owner_of_the_failed_batch_is_named():
    # good shares bad's boundary, so the joint plan fails for both
    state = _run("ta", bad_targets=[2.0, 2.0, np.inf, 2.0, 2.0], good_timing="next_open")
    assert [(w["strategy"], w["bar"]) for w in _plan_warnings(state)] == [("bad", 3), ("good", 3)]


def test_strict_exceptions_raises_on_the_failed_plan():
    with pytest.raises(RuntimeError, match="runtime/target_plan"):
        _run("ta", bad_targets=[2.0, 2.0, np.inf, 2.0, 2.0], options={"strict_exceptions": True})
