"""A target boundary clips increasing legs together at quoted execution caps."""
import numpy as np
import pytest

from photontest import AdvancedStrategy
from tests.test_target_cash_at_fill import _dual
from tests.test_step_inputs import _digest


def _fills(state, bar=1):
    return [f for f in state.target_state.fills
            if f.get("record_type") == "target_attribution_fill" and f["bar_index"] == bar]


def _reasons(state):
    return {c.get("execution_reason") for c in state.target_state.adjustment_context.values()}


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("price", [101., 99.])
@pytest.mark.parametrize("costs", [False, True])
def test_equal_targets_share_finite_caps_and_drop_shortfall(n, price, costs):
    opts = {"exposure_mode": "weight", "max_gross_exposure": 1., "max_net_exposure": 1.,
            "max_symbol_exposure": 1. / n}
    if costs:
        opts.update(fee_model="commission", entry_fee_rate=4.5, slippage_bps=1.)
    targets = [[1. / n] * n] + [[np.nan] * n] * 3
    state = _dual(targets, [[100.] * n, [price] * n, [80.] * n, [80.] * n], options=opts)
    fills = _fills(state)
    assert len(fills) == n
    quantities = state.shares[0]
    assert np.all(quantities == quantities[0]) and quantities[0] > 0.
    assert quantities[0] <= 1000. / n  # surplus cash never enlarges causal requests
    equity = state.cash[0] + quantities.sum() * price
    notional = sum(f["opened_quantity"] * f["execution_price"] for f in fills)
    assert notional <= equity + 1e-8
    assert all(f["opened_quantity"] * f["execution_price"] <= equity / n + 1e-8 for f in fills)
    assert {f["bar_index"] for f in state.target_state.fills} == {1}
    assert state.target_state.working_orders == {}
    if price > 100.:
        assert _reasons(state) & {"cash_at_fill", "max_gross_exposure", "max_net_exposure", "max_symbol_exposure"}
    else:
        assert quantities[0] == 1000. / n


def test_symbol_cap_at_unequal_open_prices_uses_one_factor():
    state = _dual([[.5, .5], [np.nan, np.nan], [np.nan, np.nan]],
                  [[100., 100.], [102., 98.], [80., 80.]],
                  options={"exposure_mode": "weight", "max_gross_exposure": 1., "max_symbol_exposure": .5})
    assert state.shares[0].tolist() == [490., 490.]
    assert state.cash[0] == 2000.
    assert "max_symbol_exposure" in _reasons(state)
    assert state.target_state.working_orders == {}
    assert {f["bar_index"] for f in state.target_state.fills} == {1}


@pytest.mark.parametrize("n", [2, 5])
def test_fractional_cap_quotes_keep_precision_with_float32_source_prices(n):
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    opens = np.array([[100.] * n, [102., 98.] if n == 2 else [101.] * n], dtype=np.float32)
    closes = np.full_like(opens, 100.)
    matrices = {"O": opens, "H": np.maximum(opens, closes), "L": np.minimum(opens, closes),
                "C": closes, "V": np.full_like(opens, 1e6),
                "goal": np.array([[1. / n] * n, [np.nan] * n]),
                "is_in_universe": np.ones_like(opens, dtype=bool)}
    strategy = AdvancedStrategy(name="target", position_mode="target", side="long",
        entry_setup="", exit_rule="", quantity_expr="goal", qty_type="weight",
        entry_time="next_open", exit_time="next_open")
    states = []
    for mode in ("off", "auto"):
        options = {"bar_core": mode, "liquidate_on_end": False, "qty_lot_size": 1e-8,
                   "fee_model": "commission", "entry_fee_rate": 4.5, "slippage_bps": 1.,
                   "exposure_mode": "weight", "max_gross_exposure": 1., "max_symbol_exposure": 1. / n}
        portfolio = compile_portfolio([strategy], matrices,
            options={"use_prev_bar_for_entries": True, **options}, initial_capital=100_000.)
        states.append(run_simulation(portfolio, selector_mode="realtest", options=options))
    assert states[1].core_path == "core"
    assert _digest(states[0]) == _digest(states[1])


@pytest.mark.parametrize("side", [1., -1.])
@pytest.mark.parametrize("final_target", [0., -17.25])
def test_scaled_fractional_increase_then_full_close_consumes_every_fifo_lot(side, final_target):
    state = _dual(
        [[side * 279792.74509219], [side * 400000.], [side * final_target], [np.nan]],
        [[100.]] * 4, unit="shares", capital=40_000_000.,
        options={"qty_lot_size": 1e-8, "max_invested": 296751.00133228 * 100.},
    )
    assert _fills(state, 1)[0]["opened_quantity"] == 279792.74509219
    assert _fills(state, 2)[0]["opened_quantity"] == 16958.25624009
    assert "max_invested" in _reasons(state)
    closing = _fills(state, 3)[0]
    assert closing["closed_quantity"] == 296751.00133228
    assert closing["opened_quantity"] == abs(final_target)
    assert len(state.target_state.episodes) == 2
    assert sum(e.quantity for e in state.target_state.episodes) == closing["closed_quantity"]
    assert state.target_state.working_orders == {}
    if final_target == 0.:
        assert state.shares[0, 0] == 0.
        assert not state.active[0, 0]
        assert state.target_state.side(0, 0) == 0
        assert state.target_state.lots == {}
    else:
        assert state.shares[0, 0] == abs(final_target)
        assert state.target_state.side(0, 0) == -side
        assert [lot.quantity for lot in state.target_state.lots[(0, 0)]] == [abs(final_target)]


def test_decrease_releases_caps_before_two_buys_even_when_last_symbol():
    state = _dual([[0., 0., 1.], [.5, .5, 0.], [np.nan] * 3, [np.nan] * 3],
                  [[100.] * 3, [100.] * 3, [102., 102., 101.], [80.] * 3],
                  options={"exposure_mode": "weight", "max_gross_exposure": 1.})
    assert state.shares[0].tolist() == [495., 495., 0.]
    assert state.cash[0] == 20.
    assert state.target_state.working_orders == {}
    assert len(_fills(state, 2)) == 3


@pytest.mark.parametrize("cap,sign", [("max_invested", 1.), ("max_long_invested", 1.),
                                      ("max_short_invested", -1.)])
def test_invested_caps_clip_all_increases_and_expire(cap, sign):
    state = _dual([[500. * sign] * 2] + [[np.nan] * 2] * 2,
                  [[100.] * 2, [101.] * 2, [80.] * 2], unit="shares", options={cap: 80_000.})
    assert state.shares[0].tolist() == [396., 396.]
    assert state.target_state.side(0, 0) == int(sign)
    assert cap in _reasons(state)
    assert state.target_state.working_orders == {}
    assert {f["bar_index"] for f in state.target_state.fills} == {1}


@pytest.mark.parametrize("cap,sign", [("max_long_net_exposure", 1.), ("max_short_net_exposure", -1.),
                                      ("max_gross_exposure", -1.)])
def test_exposure_caps_share_fill_time_factor(cap, sign):
    state = _dual([[.4 * sign] * 2] + [[np.nan] * 2] * 2,
                  [[100.] * 2, [101.] * 2, [80.] * 2],
                  options={"exposure_mode": "weight", cap: .8})
    assert state.shares[0].tolist() == [396., 396.]
    assert cap in _reasons(state)
    assert state.target_state.working_orders == {}


@pytest.mark.parametrize("cap,value", [("max_gross_exposure", .8), ("max_long_invested", 80_000.)])
def test_strategy_value_caps_participate_in_boundary_factor(cap, value):
    strategy = AdvancedStrategy(name="capped", position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr="goal", qty_type="shares", entry_time="next_open", exit_time="next_open")
    state = _dual([[500., 500.], [np.nan, np.nan], [np.nan, np.nan]],
                  [[100., 100.], [101., 101.], [80., 80.]], strategies=[strategy], unit="shares",
                  options={"stats_groups": [{"name": "capped_group", "strategies": ["capped"], cap: value}]})
    assert state.shares[0].tolist() == [396., 396.]
    assert cap in _reasons(state)
    assert state.target_state.working_orders == {}


def test_increasing_legs_clip_while_carried_over_cap_position_can_reduce():
    # A gap doubles the carried notional; reductions must not be blocked by the
    # inherited cap breach or force an unrelated new symbol to wait a later bar.
    state = _dual([[500., 0.], [200., 100.], [np.nan, np.nan]],
                  [[100., 100.], [100., 100.], [200., 100.]], unit="shares",
                  options={"max_invested": 50_000.})
    assert state.shares[0].tolist() == [200., 100.]
    assert state.target_state.working_orders == {}


def test_common_factor_satisfies_net_floor_and_gross_ceiling_together():
    state = _dual([[.4, .4], [np.nan, np.nan], [np.nan, np.nan]],
                  [[100., 100.], [101., 101.], [80., 80.]],
                  options={"exposure_mode": "weight", "min_net_exposure": .7, "max_gross_exposure": .8})
    assert state.shares[0].tolist() == [396., 396.]
    assert .7 <= state.shares[0].sum() * 101. / 100_000. <= .8
    assert state.target_state.working_orders == {}


def test_carried_cap_breach_cannot_spend_capacity_released_by_reduction():
    state = _dual([[500., 0.], [200., 1000.], [np.nan, np.nan]],
                  [[100., 100.], [100., 100.], [200., 100.]], unit="shares",
                  options={"max_invested": 50_000.})
    assert state.shares[0].tolist() == [200., 100.]
    assert "max_invested" in _reasons(state)
    assert state.target_state.working_orders == {}


def test_short_increase_clips_to_fill_time_net_floor():
    state = _dual([[1000., 0.], [np.nan, -500.], [np.nan, np.nan]],
                  [[100., 100.], [100., 100.], [100., 101.]], unit="shares",
                  options={"exposure_mode": "weight", "min_net_exposure": .5, "max_gross_exposure": 2.})
    assert state.shares[0].tolist() == [1000., 495.]
    assert state.target_state.side(0, 1) == -1
    assert "min_net_exposure" in _reasons(state)
    assert state.target_state.working_orders == {}


def test_idle_strategy_does_not_supply_group_cap_allocation_base():
    strategies = [AdvancedStrategy(name=name, position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr=expr, qty_type="shares", entry_time="next_open", exit_time="next_open", allocation=alloc)
        for name, expr, alloc in (("idle", "goal * 0 / 0", .2), ("buyer", "goal", .8))]
    state = _dual([[400.], [np.nan]], [[100.], [100.]], unit="shares", strategies=strategies,
                  options={"use_combined_equity": False,
                           "stats_groups": [{"name": "both", "strategies": ["idle", "buyer"], "max_gross_exposure": .8}]})
    assert state.shares[:, 0].tolist() == [0., 400.]
    assert state.target_state.working_orders == {}


def test_group_value_caps_retain_ordinary_working_order_reservations():
    strategies = [
        AdvancedStrategy(name="working", side="long", entry_setup="True", exit_rule="False",
                         quantity=400., qty_type="shares", entry_limit="99", max_positions=1),
        AdvancedStrategy(name="buyer", position_mode="target", side="long", entry_setup="", exit_rule="",
                         quantity_expr="goal", qty_type="shares", entry_time="next_open", exit_time="next_open"),
    ]
    state = _dual([[np.nan], [500.], [np.nan]], [[100.], [100.], [100.]], unit="shares", strategies=strategies,
                  options={"entry_order_days": 10,
                           "stats_groups": [{"name": "both", "strategies": ["working", "buyer"], "max_invested": 80_000.}]})
    assert state.pend_entry[0, 0]
    assert state.pend_entry_shares[0, 0] == 400.
    assert state.shares[:, 0].tolist() == [0., 400.]
    assert "max_invested" in _reasons(state)
    assert state.target_state.working_orders == {}
