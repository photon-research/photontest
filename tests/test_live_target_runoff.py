"""Removed target owners use owner eligibility, retaining their target rules."""
from __future__ import annotations

import dataclasses

import pytest

from tests.test_step_inputs import _simulate
from tests.test_target_step_inputs import _orders, _small_target


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("timing", ["next_open", "next_close", "this_close"])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("requested, remaining", [(15., 10.), (4., 4.), (-7., 0.)],
                         ids=["increase", "reduce", "reverse"])
def test_seeded_target_runoff_is_owner_specific(bar_core, timing, sign, requested, remaining):
    strategies, frame, options = _small_target(timing=timing, expr=str(sign * requested))
    removed = strategies[0]
    removed._live_run_off = True
    active = dataclasses.replace(removed, name="active", quantity_expr=str(sign * 3.))
    strategies.append(active)
    dates = frame.index.get_level_values(0).unique()
    seed = {"bar": dates[4], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": sign * 10., "entry_ts": dates[1], "entry_price": 100.}]}

    _, state, portfolio = _simulate(strategies, frame, dict(options, bar_core=bar_core, seed=seed))

    # Formula rewriting clones resolved objects; their internal archived-owner
    # marker must survive before the compiler retains them in strategy_objs.
    assert portfolio.strategy_objs[0]._live_run_off is True
    assert not getattr(portfolio.strategy_objs[1], "_live_run_off", False)
    signed = state.target_state.sides * state.shares
    assert signed.tolist() == [[sign * remaining, 0.], [sign * 3., sign * 3.]]
    adjustments = [item for item in state.target_state.adjustments if item.strategy_name == "target"]
    # Raw rules survive: eligibility controls the approved adjustment instead of
    # changing target Quantity to zero or blocking the other owner's batch.
    assert adjustments
    assert all(item.target_quantity == sign * requested for item in adjustments)
    assert all(item.open_quantity == 0. for item in adjustments)


@pytest.mark.parametrize("sign", [1, -1])
def test_target_runoff_cannot_reenter_after_flat(sign):
    strategies, frame, options = _small_target(expr=f"If(BarsHeld > 0, 0, {sign * 10})")
    strategies[0]._live_run_off = True
    dates = frame.index.get_level_values(0).unique()
    seed = {"bar": dates[4], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": sign * 10., "entry_ts": dates[1], "entry_price": 100.}]}
    _, state, _ = _simulate(strategies, frame, dict(options, seed=seed))
    assert state.shares.tolist() == [[0., 0.]]
    assert sum(item.quantity for item in state.target_state.episodes) == 10.
    assert all(item.open_quantity == 0. for item in state.target_state.adjustments)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("decision_timeframe", [None, "1d"])
def test_flat_target_runoff_never_enters(bar_core, decision_timeframe):
    strategies, frame, options = _small_target(expr="10")
    strategies[0].decision_timeframe = decision_timeframe
    strategies[0]._live_run_off = True
    _, state, _ = _simulate(strategies, frame, dict(options, bar_core=bar_core))
    assert state.shares.tolist() == [[0., 0.]]
    assert all(item.open_quantity == 0. for item in state.target_state.adjustments)
    if bar_core == "auto":
        assert state.core_path == "unsupported: live target run-off owner eligibility"


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("requested", [15., 4., -7.], ids=["increase", "reduce", "reverse"])
def test_ordinary_target_eligibility_is_unchanged(sign, requested):
    strategies, frame, options = _small_target(expr=str(sign * requested))
    dates = frame.index.get_level_values(0).unique()
    seed = {"bar": dates[4], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": sign * 10., "entry_ts": dates[1], "entry_price": 100.}]}
    _, state, _ = _simulate(strategies, frame, dict(options, seed=seed))
    assert (state.target_state.sides * state.shares).tolist() == [[sign * requested, sign * requested]]


@pytest.mark.parametrize("timing", ["next_open", "next_close"])
@pytest.mark.parametrize("sign", [1, -1])
def test_runoff_orders_close_to_flat_while_active_owner_enters(timing, sign):
    strategies, frame, options = _small_target(timing=timing, expr="removed_goal")
    removed = strategies[0]
    removed._live_run_off = True
    strategies.append(dataclasses.replace(removed, name="active", quantity_expr="active_goal"))
    dates = frame.index.get_level_values(0).unique()
    frame["removed_goal"] = float("nan")
    frame["active_goal"] = float("nan")
    frame.loc[(dates[-1], slice(None)), "removed_goal"] = sign * -7.
    frame.loc[(dates[-1], slice(None)), "active_goal"] = sign * 3.
    seed = {"bar": dates[-1], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": sign * 10., "entry_ts": dates[1], "entry_price": 100.}]}

    result, _ = _orders(strategies, frame, dict(options, bar_core="auto", seed=seed))

    removed_orders = result.orders[result.orders.strategy == "target"]
    assert len(removed_orders) == 1
    assert removed_orders.iloc[0].symbol == "AAA"
    assert removed_orders.iloc[0].action == "exit"
    assert removed_orders.iloc[0].quantity == 10.
    active_orders = result.orders[result.orders.strategy == "active"]
    assert set(active_orders.symbol) == {"AAA", "BBB"}
    assert set(active_orders.action) == {"entry"}
    assert active_orders.quantity.tolist() == [3., 3.]
    assert result.orders.determined.all()
