"""L4-T: target owners on the existing live input and Orders path."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.state_digest import state_digest
from photontest.engine.target_state import TargetLot
from tests.test_step_inputs import _simulate, _digest, _dual
from photontest.engine.core.corpus import (
    _TARGET_FAMILIES, target_case, target_score_case,
)
from tests.core_corpus_inputs import corporate_action_inputs, roll_cost_inputs
from tests.depth import seeds


def _small_target(*, timing="next_open", expr="10", side="long", **options):
    dates = pd.bdate_range("2024-01-02", periods=12)
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"])
    frame = pd.DataFrame(100.0, index=index, columns=list("OHLC"))
    frame["V"] = 10000.0
    strategy = AdvancedStrategy(name="target", position_mode="target", side=side, entry_setup="", exit_rule="",
                               quantity_expr=expr, qty_type="shares", entry_time=timing, exit_time=timing)
    return [strategy], frame, {"bar_core": "off", "liquidate_on_end": False, **options}


def _seed(state, portfolio, row):
    target = state["target_state"]
    positions = []
    for si, j in zip(*np.nonzero(state["active"])):
        if portfolio.strategies[si].is_tracker:
            continue
        side = target.side(si, j) if target is not None and target.is_target_strategy(si) else portfolio.sides[si]
        position = {"owner_key": portfolio.strategies[si].name, "symbol": portfolio.symbols[j],
                    "quantity": float(side) * float(state["shares"][si, j]),
                    "entry_ts": portfolio.bar_dates[int(state["entry_bar_idx"][si, j])],
                    "entry_price": float(state["fill_price_exec"][si, j])}
        if target is not None and target.is_target_strategy(si):
            position["lots"] = [
                {"quantity": lot.quantity, "entry_ts": portfolio.bar_dates[lot.opened_bar],
                 "entry_price": lot.execution_price, "formula_price": lot.formula_price,
                 "entry_commission": lot.entry_commission, "dividends": lot.dividends}
                for lot in target.lots[(si, j)]
            ]
        positions.append(position)
    seed = {"bar": portfolio.bar_dates[row], "positions": positions}
    if target is not None:
        for name in ("prior_targets", "working_orders"):
            seed[name] = [{"owner_key": portfolio.strategies[si].name, "symbol": portfolio.symbols[j],
                           "quantity": quantity}
                          for (si, j), quantity in getattr(target, name).items()
                          if not portfolio.strategies[si].is_tracker]
    return seed


_TARGET_BUILDERS = [
    (f"target_{family}", lambda seed, family=family: target_case(seed, family))
    for family in _TARGET_FAMILIES
] + [
    (f"target_runtime_{family}", lambda seed, family=family: target_case(seed, family, runtime=True))
    for family in ("subset_a", "tracker")
] + [
    (f"target_score_{family}", lambda seed, family=family: target_score_case(seed, family))
    for family in ("subset_a", "mode", "selector", "tracker", "capital", "cash", "ledger")
]


@pytest.fixture(autouse=True)
def _corpus_events():
    with corporate_action_inputs(), roll_cost_inputs():
        yield


@pytest.mark.parametrize("seed", seeds(11, "TARGET_STEP_SEEDS"))
@pytest.mark.parametrize("builder", _TARGET_BUILDERS, ids=lambda item: item[0])
def test_target_own_seed_digest_equals_uninterrupted(builder, seed):
    strategies, frame, options, capital = builder[1](seed)
    _, baseline, portfolio = _simulate(strategies, frame, dict(options, bar_core="off"), capital)
    row = int(portfolio.start_idx) + (len(portfolio.bar_dates) - int(portfolio.start_idx)) // 2
    snaps = []
    _simulate(strategies, frame, dict(options, bar_core="off"), capital,
              snapshot_row=row + 1, snapshot_sink=snaps.append)
    inputs = _seed(snaps[0].payload["state"], portfolio, row)
    for mode in ("off", "auto"):
        _, seeded, _ = _simulate(strategies, frame, dict(options, bar_core=mode, seed=inputs), capital)
        assert _digest(seeded) == _digest(baseline)


@pytest.mark.parametrize("quantity", [7.0, -7.0])
def test_target_seed_restores_explicit_lots_and_planner_maps(quantity):
    strategies, frame, options = _small_target(expr="nan")
    dates = frame.index.get_level_values(0).unique()
    side = 1 if quantity > 0 else -1
    lots = [{"quantity": 2.0, "entry_ts": dates[1], "entry_price": 90.0,
             "formula_price": 89.0, "entry_commission": 0.5},
            {"quantity": 5.0, "entry_ts": dates[2], "entry_price": 104.0,
             "formula_price": 103.0, "entry_commission": 1.25, "dividends": side * 2.5}]
    inputs = {"bar": dates[4], "positions": [{"owner_key": "target", "symbol": "AAA",
              "quantity": quantity, "entry_ts": dates[1], "entry_price": 100.0, "lots": lots}],
              "prior_targets": [{"owner_key": "target", "symbol": "AAA", "quantity": quantity * 2}],
              "working_orders": [{"owner_key": "target", "symbol": "BBB", "quantity": -3.0}]}
    snaps = []
    _simulate(strategies, frame, dict(options, seed=inputs), snapshot_row=5, snapshot_sink=snaps.append)
    state = snaps[0].payload["state"]
    target = state["target_state"]
    assert target.side(0, 0) == side
    assert target.lots[(0, 0)] == [TargetLot(side, 2., 89., 90., 1, .5), TargetLot(side, 5., 103., 104., 2, 1.25, side * 2.5)]
    assert target.prior_targets == {(0, 0): quantity * 2}
    assert target.working_orders == {(0, 1): -3.0}
    assert state["shares"][0, 0] == 7.0
    assert state["fill_price"][0, 0] == 99.0
    assert state["fill_price_exec"][0, 0] == 100.0
    assert state["entry_bar_idx"][0, 0] == 1
    assert state["bars_held"][0, 0] == 4
    assert state["cash"][0] + quantity * 100.0 == 100000.0


@pytest.mark.parametrize("entry, message", [("2023-12-31", "before the data"), ("2024-01-15", "after the seed")])
def test_target_seed_uses_existing_entry_timestamp_rules(entry, message):
    strategies, frame, options = _small_target()
    seed = {"bar": "2024-01-08", "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": -2.0, "entry_ts": entry, "entry_price": 100.0}]}
    with pytest.raises(ValueError, match=message):
        _simulate(strategies, frame, dict(options, seed=seed))


def test_ordinary_seed_accepts_empty_target_planner_maps():
    from tests.test_step_inputs import _small_book
    strategies, frame, options = _small_book()
    seed = {"bar": "2024-02-01", "positions": [], "prior_targets": [], "working_orders": []}
    _, with_maps, _ = _simulate(strategies, frame, dict(options, bar_core="off", seed=seed))
    seed = {"bar": seed["bar"], "positions": []}
    _, without_maps, _ = _simulate(strategies, frame, dict(options, bar_core="off", seed=seed))
    assert _digest(with_maps) == _digest(without_maps)


@pytest.mark.parametrize("timing", ["next_open", "next_close", "this_close"])
def test_target_seed_without_lots_rebuilds_one_signed_lot(timing):
    strategies, frame, options = _small_target(timing=timing, expr="nan")
    dates = frame.index.get_level_values(0).unique()
    seed = {"bar": dates[4], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": -7., "entry_ts": dates[1] + pd.Timedelta(hours=1), "entry_price": 90.}]}
    snapshots = []
    _simulate(strategies, frame, dict(options, seed=seed), snapshot_row=5, snapshot_sink=snapshots.append)
    state = snapshots[0].payload["state"]
    assert state["target_state"].lots[(0, 0)] == [TargetLot(-1, 7., 90., 90., 1)]
    assert state["bars_held"][0, 0] == (3 if timing == "this_close" else 4)


def test_target_identical_seed_without_lots_preserves_fifo_state():
    strategies, frame, options = _small_target(expr="10 + BarsHeld")
    snapshots = []
    _, baseline, portfolio = _simulate(strategies, frame, options, snapshot_row=5, snapshot_sink=snapshots.append)
    seed = _seed(snapshots[0].payload["state"], portfolio, 4)
    for position in seed["positions"]:
        position.pop("lots", None)
    _, seeded, _ = _simulate(strategies, frame, dict(options, seed=seed))
    assert _digest(seeded) == _digest(baseline)


def _fill(owner, symbol, bar, action, side, quantity):
    from photontest.engine.step_inputs import order_key
    return {"order_key": order_key(owner, symbol, bar, action, side, "market"),
            "filled_quantity": quantity, "average_fill_price": 100.0}


def _at_row(strategies, frame, options, row):
    snapshots = []
    _simulate(strategies, frame, options, snapshot_row=row + 1, snapshot_sink=snapshots.append)
    return snapshots[0].payload["state"]


@pytest.mark.parametrize("quantity", [0.0, 4.0, 50.0])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("timing", ["next_open", "next_close", "this_close"])
def test_target_reported_entry_caps_owner_and_unsent_symbol(quantity, sign, timing):
    strategies, frame, options = _small_target(expr=str(sign * 10), timing=timing)
    row = 0 if timing == "this_close" else 1
    bar = frame.index.get_level_values(0).unique()[row]
    correction = _fill("target", "AAA", bar, "entry", "buy" if sign > 0 else "sell", quantity)
    state = _at_row(strategies, frame, dict(options, fill_corrections=[correction]), row)
    filled = min(quantity, 10.0)
    assert state["shares"][0].tolist() == [filled, 0.0]
    target = state["target_state"]
    expected = {(0, 1): sign * 10.0}
    if filled < 10:
        expected[(0, 0)] = sign * (10. - filled)
    assert target.working_orders == expected
    assert state["cash"][0] == 100000.0 - sign * filled * 100.0


@pytest.mark.parametrize("target", [4, 0, -10])
@pytest.mark.parametrize("closed, opened", [(0., 0.), (4., 10.), (10., 4.)])
@pytest.mark.parametrize("timing", ["next_open", "next_close"])
def test_target_partial_reduction_and_reversal(target, closed, opened, timing):
    strategies, frame, options = _small_target(expr=f"if(BarsHeld >= 1, {target}, 10)", timing=timing)
    dates = frame.index.get_level_values(0).unique()
    corrections = [_fill("target", symbol, dates[2], "exit", "sell", closed)
                   for symbol in ("AAA", "BBB")]
    if target < 0:
        corrections.extend(_fill("target", symbol, dates[2], "entry", "sell", opened)
                           for symbol in ("AAA", "BBB"))
    state = _at_row(strategies, frame, dict(options, fill_corrections=corrections), 2)
    actual_close = min(10., closed)  # excess broker exits are adopted, as for ordinary owners
    actual_open = min(abs(target), opened) if target < 0 and actual_close == 10 else 0.
    expected = 10. - actual_close - actual_open
    target_state = state["target_state"]
    signed = target_state.sides[0] * state["shares"][0]
    assert signed.tolist() == [expected, expected]
    episodes = target_state.episodes
    assert sum(episode.quantity for episode in episodes if episode.closed_bar == 2) == 2 * actual_close


def test_target_opposite_owners_cannot_fill_unsent_owner_by_internal_netting():
    import dataclasses
    strategies, frame, options = _small_target(expr="10")
    strategies.append(dataclasses.replace(strategies[0], name="other", quantity_expr="-10"))
    bar = frame.index.get_level_values(0).unique()[1]
    correction = _fill("target", "AAA", bar, "entry", "buy", 3.0)
    state = _at_row(strategies, frame, dict(options, fill_corrections=[correction]), 1)
    assert state["shares"].tolist() == [[3.0, 0.0], [0.0, 0.0]]
    assert state["cash"][0] == 99700.0


def test_target_account_value_scales_sleeves_and_next_weight_targets():
    import dataclasses
    strategies, frame, options = _small_target(expr="0.1")
    strategies = [dataclasses.replace(strategies[0], qty_type="weight", allocation=0.3),
                  dataclasses.replace(strategies[0], name="other", qty_type="weight", allocation=0.7)]
    _, base, portfolio = _simulate(strategies, frame, options)
    row = 4
    value = float(base.equity_curves[row, 0]) * 1.25
    own = {portfolio.bar_dates[row]: float(base.equity_curves[row, 0])}
    _, same, _ = _simulate(strategies, frame, dict(options, account_value=own))
    assert _digest(same) == _digest(base)
    adjusted = dict(options, account_value={portfolio.bar_dates[row]: value})
    _, scaled, _ = _simulate(strategies, frame, adjusted)
    np.testing.assert_array_equal(scaled.equity_curves[:row], base.equity_curves[:row])
    np.testing.assert_allclose(scaled.equity_curves[row, 1:], base.equity_curves[row, 1:] * 1.25)
    assert scaled.shares[:, 0].tolist() == [37., 87.]


@pytest.mark.parametrize("sign", [1, -1])
def test_target_unexpected_exit_uses_fifo_and_reported_quantity(sign):
    strategies, frame, options = _small_target(expr=str(sign * 10))
    bar = frame.index.get_level_values(0).unique()[4]
    correction = _fill("target", "AAA", bar, "exit", "sell" if sign > 0 else "buy", 3.)
    state = _at_row(strategies, frame, dict(options, fill_corrections=[correction]), 4)
    assert state["shares"][0].tolist() == [7., 10.]
    target = state["target_state"]
    assert target.side(0, 0) == sign
    assert target.lots[(0, 0)][0].quantity == 7.
    assert len(target.episodes) == 1
    assert target.episodes[0].quantity == 3.
    assert not state["trades"][0]  # target closes stay in the existing target episode path


def test_target_fill_direction_change_rewinds_its_bar():
    from photontest.engine.step_inputs import first_changed_input_row, resolve_step_inputs
    strategies, frame, options = _small_target()
    _, _, portfolio = _simulate(strategies, frame, options)
    bar = portfolio.bar_dates[1]
    before = resolve_step_inputs({"fill_corrections": [_fill("target", "AAA", bar, "entry", "buy", 4.)]}, portfolio)
    after = resolve_step_inputs({"fill_corrections": [_fill("target", "AAA", bar, "entry", "sell", 4.)]}, portfolio)
    assert first_changed_input_row(before.rows, after.rows) == 1


def _orders(strategies, frame, options):
    from photontest.engine.orders_mode import next_bar_orders
    with next_bar_orders(next_timestamp=frame.index.get_level_values(0).unique()[-1] + pd.offsets.BDay(1)) as capture:
        result, state, _ = _simulate(strategies, frame, options)
    return capture.orders(result), state


@pytest.mark.parametrize("quantity", [10., -10.])
@pytest.mark.parametrize("core", ["off", "auto"])
def test_target_orders_seed_retains_accrued_lot_dividends(quantity, core):
    from photontest.engine.orders_mode import next_bar_orders

    strategies, frame, options = _small_target(expr="goal")
    dates = frame.index.get_level_values(0).unique()
    frame["goal"] = quantity
    frame["dividend"] = 0.
    frame.loc[(dates[2], "AAA"), "dividend"] = 1.25
    options.update(bar_core=core, corporate_action_policy="separate_actions", account_ledger_audit=True)
    with next_bar_orders(next_timestamp=dates[-1] + pd.offsets.BDay(1)) as capture:
        result, _, _ = _simulate(strategies, frame, options)
    capture.orders(result)
    position = next(row for row in capture.seed["positions"] if row["symbol"] == "AAA")
    assert position["quantity"] == quantity
    assert len(position["lots"]) == 1
    assert position["lots"][0]["dividends"] == quantity * 1.25

    future_dates = pd.bdate_range(dates[-1] + pd.offsets.BDay(1), periods=3)
    future_index = pd.MultiIndex.from_product([future_dates, ["AAA", "BBB"]], names=frame.index.names)
    future = pd.DataFrame(100., index=future_index, columns=frame.columns)
    future["V"] = 10000.
    future[["goal", "dividend"]] = 0.
    continued = pd.concat([frame, future])
    _, baseline_state, _ = _simulate(strategies, continued, options)
    _, restored_state, _ = _simulate(strategies, continued, dict(options, seed=capture.seed))
    assert restored_state.target_state.episodes == baseline_state.target_state.episodes
    assert [episode.dividends for episode in restored_state.target_state.episodes] == [quantity * 1.25, 0.]
    assert restored_state.cash[0] == baseline_state.cash[0] == 100000. + quantity * 1.25
    assert sum(event.cash_delta for event in restored_state.account_ledger_events
               if event.component == "dividend") == quantity * 1.25


@pytest.mark.parametrize("timing, boundary", [("next_open", "open"), ("next_close", "close"), ("this_close", "close")])
@pytest.mark.parametrize("mode", ["off", "auto"])
def test_target_orders_owners_reversal_keys_and_core_parity(timing, boundary, mode):
    import dataclasses
    from photontest.engine.step_inputs import order_key
    strategies, frame, options = _small_target(timing=timing, expr="goal")
    strategies.append(dataclasses.replace(strategies[0], name="other", quantity_expr="-goal"))
    dates = frame.index.get_level_values(0).unique()
    frame["goal"] = 10.
    frame.loc[(dates[-1], slice(None)), "goal"] = -5.
    looped, loop_state = _orders(strategies, frame, options)
    cored, core_state = _orders(strategies, frame, dict(options, bar_core=mode)) if mode == "auto" else (looped, loop_state)
    if mode == "auto":
        assert core_state.core_path == "core"
    assert _digest(core_state) == _digest(loop_state)
    for field in ("orders", "positions", "targets"):
        pd.testing.assert_frame_equal(getattr(cored, field), getattr(looped, field))
    orders = cored.orders
    if timing == "this_close":
        assert orders.empty  # the real last close already executed this target
        return
    assert len(orders) == 8
    assert set(orders.boundary) == {boundary}
    assert orders.order_key.is_unique
    for row in orders.itertuples(index=False):
        buying = (row.side == "long") == (row.action == "entry")
        assert row.order_key == order_key(row.strategy, row.symbol, cored.timestamp, row.action,
                                          "buy" if buying else "sell", "market")
        assert row.quantity == (10. if row.action == "exit" else 5.)
    targets = cored.targets.set_index(["symbol", "owner"])
    for symbol in ("AAA", "BBB"):
        assert targets.loc[(symbol, "target"), "held"] == 10.
        assert targets.loc[(symbol, "other"), "held"] == -10.
        assert targets.loc[(symbol, "target"), "target"] == (-5. if boundary == "open" else 10.)
        assert targets.loc[(symbol, "other"), "target"] == (5. if boundary == "open" else -10.)
        assert targets.loc[(symbol, "target"), "net_target"] == 0.


def test_target_orders_this_close_is_inspection_only():
    strategies, frame, options = _small_target(timing="this_close", expr="10 + BarsHeld")
    orders, _ = _orders(strategies, frame, options)
    assert not orders.orders.empty
    assert set(orders.orders.boundary) == {"close"}
    assert not orders.orders.determined.any()
    assert orders.targets.held.tolist() == orders.targets.target.tolist()


def test_target_session_continuation_has_precise_census_and_equal_full_state():
    from photontest.engine.session import StepSession
    strategies, frame, options = _small_target(expr="10 + BarsHeld")
    dates = frame.index.get_level_values(0).unique()
    captured = []
    def run(end):
        data = frame[frame.index.get_level_values(0) <= end].copy()
        orders, state = _orders(strategies, data, dict(options, bar_core="auto"))
        captured.append(state)
        return orders
    session = StepSession(run)
    session.advance(dates[6])
    report = session.advance(dates[8])
    resumed_state = captured[-1]
    assert report.resumed_from is not None
    assert resumed_state.core_path == "unsupported: target continuation: core init does not restore FIFO lots, planner maps or audit records"
    fresh = run(dates[8])
    assert _digest(resumed_state) == _digest(captured[-1])
    for field in ("orders", "positions", "targets"):
        pd.testing.assert_frame_equal(getattr(session.result, field), getattr(fresh, field))


def test_target_next_open_runtime_orders_are_determined_from_real_decision():
    strategies, frame, options = _small_target(expr="10 + BarsHeld")
    orders, _ = _orders(strategies, frame, options)
    assert not orders.undetermined
    assert not orders.orders.empty
    assert orders.orders.determined.all()


def test_nonempty_target_core_init_reports_its_missing_restore_planes():
    from photontest.engine.core.program import Unsupported, build_program
    strategies, frame, options = _small_target()
    locals_ = []
    _simulate(strategies, frame, dict(options, _setup_locals_sink=locals_.append))
    with pytest.raises(Unsupported, match="target continuation: core init does not restore FIFO lots, planner maps or audit records"):
        build_program(locals_[0])


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("quantity", [0., 4.])
def test_target_fill_loop_equals_core_before_reported_bar(sign, quantity):
    strategies, frame, options = _small_target(expr=str(sign * 10))
    # Correct an increase on a later bar so the core runs a nontrivial prefix.
    dates = frame.index.get_level_values(0).unique()
    strategies[0].quantity_expr = f"if(BarsHeld >= 3, {sign * 20}, {sign * 10})"
    fill = _fill("target", "AAA", dates[4], "entry", "buy" if sign > 0 else "sell", quantity)
    _, state, _ = _dual(strategies, frame, dict(options, fill_corrections=[fill]))
    assert state.core_path == "core"


@pytest.mark.parametrize("sign", [1, -1])
def test_target_orders_include_scheduled_maintenance_exit(sign):
    from photontest.engine.step_inputs import order_key
    strategies, frame, options = _small_target(
        expr="nan", futures_margin=30000., maintenance_margin_frac=.5,
        maintenance_action_mode="schedule_conservative",
    )
    dates = frame.index.get_level_values(0).unique()
    seed = {"bar": dates[-1], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": sign * 10., "entry_ts": dates[1], "entry_price": 100.}]}
    orders, _ = _orders(strategies, frame, dict(options, seed=seed))
    assert len(orders.orders) == 1
    row = orders.orders.iloc[0]
    assert (row.action, row.side, row.quantity, row.boundary) == (
        "exit", "long" if sign > 0 else "short", 10., "open",
    )
    assert row.order_key == order_key("target", "AAA", orders.timestamp, "exit",
                                      "sell" if sign > 0 else "buy", "market")
    target = orders.targets.set_index(["symbol", "owner"]).loc[("AAA", "target")]
    assert target.held == sign * 10.
    assert target.target == 0.


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("quantity", [0., 4.])
def test_target_maintenance_and_planner_share_reported_exit_limit(sign, quantity):
    strategies, frame, options = _small_target(
        expr="goal", futures_margin=30000., maintenance_margin_frac=.5,
        maintenance_action_mode="schedule_conservative",
    )
    dates = frame.index.get_level_values(0).unique()
    frame["goal"] = np.nan
    frame.loc[(dates[4:], slice(None)), "goal"] = 0.
    seed = {"bar": dates[4], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": sign * 10., "entry_ts": dates[1], "entry_price": 100.}]}
    fill = _fill("target", "AAA", dates[5], "exit", "sell" if sign > 0 else "buy", quantity)
    state = _at_row(strategies, frame, dict(options, seed=seed, fill_corrections=[fill]), 5)
    assert state["shares"][0, 0] == 10. - quantity
    target = state["target_state"]
    assert target.side(0, 0) == sign
    assert sum(episode.quantity for episode in target.episodes if episode.closed_bar == 5) == quantity
    assert target.working_orders[(0, 0)] == -sign * (10. - quantity)


@pytest.mark.parametrize("sign", [1, -1])
def test_target_feedback_closes_seeded_fifo_lots_with_fees(sign):
    strategies, frame, options = _small_target(expr="nan", fee_model="commission", commission_fixed=2.)
    dates = frame.index.get_level_values(0).unique()
    lots = [{"quantity": 2., "entry_ts": dates[1], "entry_price": 90., "entry_commission": .5},
            {"quantity": 5., "entry_ts": dates[2], "entry_price": 104., "entry_commission": 1.25}]
    seed = {"bar": dates[4], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": sign * 7., "entry_ts": dates[1], "entry_price": 100., "lots": lots}]}
    fill = _fill("target", "AAA", dates[5], "exit", "sell" if sign > 0 else "buy", 4.)
    state = _at_row(strategies, frame, dict(options, seed=seed, fill_corrections=[fill]), 5)
    target = state["target_state"]
    assert target.lots[(0, 0)] == [TargetLot(sign, 3., 104., 104., 2, .75)]
    assert [episode.quantity for episode in target.episodes] == [2., 2.]
    assert sum(episode.entry_commission for episode in target.episodes) == 1.
    assert sum(episode.exit_commission for episode in target.episodes) == 2.
    assert sum(episode.gross_pnl for episode in target.episodes) == sign * 12.
    assert sum(episode.net_pnl for episode in target.episodes) == sign * 12. - 3.
    assert state["cash"][0] == 100000. - sign * 300. - 2.


@pytest.mark.parametrize("quantity", [7., -7.])
@pytest.mark.parametrize("expr", ["nan", "10", "-10"])
@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_deferred_target_entry_adopts_signed_quantity_once(quantity, expr, timing):
    from photontest.engine.step_inputs import order_key
    strategies, frame, options = _small_target(expr="desired", timing=timing)
    dates = frame.index.get_level_values(0).unique()
    original, good = dates[2], dates[4]
    frame["desired"] = np.nan
    frame.loc[(good, slice(None)), "desired"] = float(expr)
    fill = {"order_key": order_key("target", "AAA", good, "entry",
                                  "buy" if quantity > 0 else "sell", "market"),
            "filled_quantity": abs(quantity), "average_fill_price": 999.,
            "deferred_entry_ts": original}
    snapshots = []
    _simulate(strategies, frame, dict(options, fill_corrections=[fill]),
              snapshot_row=5, snapshot_sink=snapshots.append)
    state = snapshots[0].payload["state"]
    target = state["target_state"]
    assert state["shares"][0, 0] == abs(quantity)
    assert target.side(0, 0) == (1 if quantity > 0 else -1)
    assert target.lots[(0, 0)] == [TargetLot(1 if quantity > 0 else -1,
                                          abs(quantity), 100., 100., 2)]
    assert state["cash"][0] + quantity * 100. == 100000.  # no fresh AAA or BBB fill on this bar
    assert not any(item["bar_index"] == 4 for item in target.fills)


@pytest.mark.parametrize("quantity", [3., -3.])
def test_deferred_target_entry_preserves_held_fifo_and_effective_side(quantity):
    from photontest.engine.step_inputs import order_key
    strategies, frame, options = _small_target(expr="nan")
    dates = frame.index.get_level_values(0).unique()
    side = 1 if quantity > 0 else -1
    lots = [{"quantity": 2., "entry_ts": dates[1], "entry_price": 90.,
             "formula_price": 89., "entry_commission": .5},
            {"quantity": 5., "entry_ts": dates[2], "entry_price": 104.,
             "formula_price": 103., "entry_commission": 1.25}]
    seed = {"bar": dates[3], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": side * 7., "entry_ts": dates[1], "entry_price": 100., "lots": lots}]}
    fill = {"order_key": order_key("target", "AAA", dates[5], "entry",
                                  "buy" if quantity > 0 else "sell", "market"),
            "filled_quantity": abs(quantity), "deferred_entry_ts": dates[4]}
    frame.loc[(dates[5], "AAA"), ["O", "H", "L", "C"]] = [120., 125., 115., 125.]
    snapshots = []
    _simulate(strategies, frame, dict(options, seed=seed, fill_corrections=[fill]),
              snapshot_row=6, snapshot_sink=snapshots.append)
    state = snapshots[0].payload["state"]
    assert state["shares"][0, 0] == 10.
    assert state["target_state"].side(0, 0) == side
    assert state["target_state"].lots[(0, 0)] == [
        TargetLot(side, 2., 89., 90., 1, .5), TargetLot(side, 5., 103., 104., 2, 1.25),
        TargetLot(side, 3., 120., 120., 4)]
    assert state["fill_price"][0, 0] == 105.3
    assert state["fill_price_exec"][0, 0] == 106.
    assert state["cash"][0] + side * (700. + 375.) == 100000.


def test_deferred_target_entry_refuses_opposing_held_side_without_a_close():
    from photontest.engine.step_inputs import order_key
    strategies, frame, options = _small_target(expr="nan")
    dates = frame.index.get_level_values(0).unique()
    seed = {"bar": dates[3], "positions": [{"owner_key": "target", "symbol": "AAA",
            "quantity": -7., "entry_ts": dates[1], "entry_price": 100.}]}
    fill = {"order_key": order_key("target", "AAA", dates[5], "entry", "buy", "market"),
            "filled_quantity": 3., "deferred_entry_ts": dates[4]}
    with pytest.raises(ValueError, match="deferred target entry.*opposes.*close"):
        _simulate(strategies, frame, dict(options, seed=seed, fill_corrections=[fill]))


@pytest.mark.parametrize("quantity", [7., -7., 10., -10.])
@pytest.mark.parametrize("goal", [10., -10.])
@pytest.mark.parametrize("timing", ["next_open", "next_close", "this_close"])
def test_deferred_target_reconciles_remainder_through_following_boundary(quantity, goal, timing):
    from photontest.engine.step_inputs import order_key
    strategies, frame, options = _small_target(expr="desired", timing=timing)
    dates = frame.index.get_level_values(0).unique()
    frame["desired"] = np.nan
    decision = dates[4] if timing == "this_close" else dates[3]
    frame.loc[(decision, "AAA"), "desired"] = goal
    fill = {"order_key": order_key("target", "AAA", dates[4], "entry",
                                  "buy" if quantity > 0 else "sell", "market"),
            "filled_quantity": abs(quantity), "deferred_entry_ts": dates[2]}
    options = dict(options, fill_corrections=[fill])
    snapshots = []
    _, state, _ = _simulate(strategies, frame, options, snapshot_row=5, snapshot_sink=snapshots.append)
    adopted = snapshots[0].payload["state"]["target_state"]
    assert adopted.working_orders.get((0, 0), 0.) == goal - quantity
    assert (0, 1) not in adopted.working_orders
    assert state.shares[0, 0] == abs(goal)
    assert state.target_state.side(0, 0) == (1 if goal > 0 else -1)
    assert (0, 0) not in state.target_state.working_orders
    # Orders' synthetic boundary must preserve the same real ownership.
    data = frame[frame.index.get_level_values(0) <= dates[5]].copy()
    orders, _ = _orders(strategies, data, options)
    assert orders.positions["quantity"].tolist() == [goal]
    assert orders.orders.empty


@pytest.mark.parametrize('side', [1, -1])
@pytest.mark.parametrize('closed', [5., 10.])
def test_deferred_target_reversal_consumes_proved_old_side_close_first(side, closed):
    from photontest.engine.step_inputs import order_key
    strategies, frame, options = _small_target(expr='nan')
    dates = frame.index.get_level_values(0).unique()
    seed = {'bar': dates[3], 'positions': [{'owner_key': 'target', 'symbol': 'AAA',
        'quantity': side * 10., 'entry_ts': dates[1], 'entry_price': 100.}]}
    correction = _fill('target', 'AAA', dates[5], 'exit', 'sell' if side > 0 else 'buy', closed)
    deferred = {'order_key': order_key('target', 'AAA', dates[5], 'entry',
        'sell' if side > 0 else 'buy', 'market'), 'filled_quantity': 3., 'deferred_entry_ts': dates[4]}
    inputs = dict(options, seed=seed, fill_corrections=[correction, deferred])
    if closed < 10.:
        with pytest.raises(ValueError, match='deferred target entry.*opposes.*close'):
            _at_row(strategies, frame, inputs, 5)
    else:
        state = _at_row(strategies, frame, inputs, 5)
        assert state['target_state'].side(0, 0) == -side
        assert state['shares'][0, 0] == 3.
        assert state['target_state'].lots[(0, 0)][0].opened_bar == 4
        assert sum(episode.quantity for episode in state['target_state'].episodes) == 10.
