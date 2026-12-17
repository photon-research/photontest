"""Target decisions share fill-time cash rather than rejecting whole legs."""
import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from tests.test_step_inputs import _digest


def _run(targets, opens, *, options=None, capital=100_000., mode="off", unit="weight", strategies=None):
    targets = np.asarray(targets, dtype=float)
    opens = np.asarray(opens, dtype=float)
    closes = np.full_like(opens, 100.)
    matrices = {"O": opens, "H": np.maximum(opens, closes), "L": np.minimum(opens, closes),
                "C": closes, "V": np.full_like(opens, 1e6), "goal": targets,
                "is_in_universe": np.ones_like(opens, dtype=bool)}
    strategies = strategies or [AdvancedStrategy(name="target", position_mode="target", side="long",
        entry_setup="", exit_rule="", quantity_expr="goal", qty_type=unit,
        entry_time="next_open", exit_time="next_open")]
    opts = {"liquidate_on_end": False, "bar_core": mode, **(options or {})}
    portfolio = compile_portfolio(strategies, matrices, options={"use_prev_bar_for_entries": True, **opts},
                                  initial_capital=capital)
    portfolio.symbols = [f"S{i}" for i in range(opens.shape[1])]
    return run_simulation(portfolio, selector_mode="realtest", options=opts)


def _dual(*args, **kwargs):
    loop = _run(*args, **kwargs)
    core = _run(*args, **kwargs, mode="auto")
    assert core.core_path == "core"
    assert _digest(core) == _digest(loop)
    return core


@pytest.mark.parametrize("n", [2, 5])
@pytest.mark.parametrize("price", [101., 99.])
def test_equal_targets_share_gap_cash_and_expire_shortfall(n, price):
    targets = [[1. / n] * n] + [[np.nan] * n] * 3
    state = _dual(targets, [[100.] * n, [price] * n, [80.] * n, [80.] * n])
    expected = np.floor(min(100_000. / n / price, 1000. / n))
    assert state.shares[0].tolist() == [expected] * n
    assert state.cash[0] == pytest.approx(100_000. - expected * n * price)
    assert state.target_state.working_orders == {}
    assert {fill["bar_index"] for fill in state.target_state.fills} == {1}
    reasons = [ctx.get("execution_reason") for ctx in state.target_state.adjustment_context.values()]
    assert ("cash_at_fill" in reasons) == (price > 100.)


def test_decrease_funds_two_increases_even_when_sell_symbol_sorts_last():
    targets = [[0., 0., 1.], [.5, .5, 0.], [np.nan] * 3, [np.nan] * 3]
    state = _dual(targets, [[100.] * 3, [100.] * 3, [102., 102., 101.], [80.] * 3])
    assert state.shares[0].tolist() == [495., 495., 0.]
    assert state.cash[0] == 20.
    assert state.target_state.working_orders == {}


@pytest.mark.parametrize("options,expected", [
    ({"qty_lot_size": 5.}, 495.),
    ({"qty_lot_size": .5}, 495.),
    ({"min_free_cash": 1000.}, 490.),
    ({"fee_model": "commission", "entry_fee_rate": 100., "commission_fixed": 10.}, 490.),
    ({"slippage_bps": 100.}, 490.),
])
def test_clip_uses_lots_fill_costs_and_cash_floor(options, expected):
    state = _dual([[.5, .5], [np.nan, np.nan]], [[100., 100.], [101., 101.]], options=options)
    assert state.shares[0].tolist() == [expected, expected]
    assert state.cash[0] >= options.get("min_free_cash", 0.)
    assert state.target_state.working_orders == {}


def test_whole_contracts_use_point_value_once():
    state = _dual([[.5, .5], [np.nan, np.nan]], [[100., 100.], [101., 101.]],
                  options={"point_value": 50.})
    assert state.shares[0].tolist() == [9., 9.]
    assert state.cash[0] == 9100.


@pytest.mark.parametrize("lot, expected", [(10., 490.), (.5, 493.5)])
def test_cash_clip_rounds_down_to_the_configured_lot(lot, expected):
    state = _dual([[.5, .5], [np.nan, np.nan]], [[100., 100.], [101.25, 101.25]],
                  options={"qty_lot_size": lot})
    assert state.shares[0].tolist() == [expected, expected]
    assert state.cash[0] == 100_000. - 2. * expected * 101.25


def test_leveraged_buying_power_is_shared_at_fill():
    state = _dual([[1., 1.], [np.nan, np.nan]], [[100., 100.], [101., 101.]],
                  options={"enable_leverage": True, "max_leverage": 2.})
    assert state.shares[0].tolist() == [990., 990.]
    assert state.cash[0] == -99_980.
    assert state.target_state.working_orders == {}


def test_two_owners_share_the_common_clip():
    strategies = [AdvancedStrategy(name=name, position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr="goal", qty_type="weight", entry_time="next_open", exit_time="next_open")
        for name in ("first", "second")]
    state = _dual([[.5], [np.nan]], [[100.], [101.]], strategies=strategies)
    assert state.shares[:, 0].tolist() == [495., 495.]
    assert state.cash[0] == 10.
    assert state.target_state.working_orders == {}


def test_reversal_closes_fully_before_clipping_new_leg():
    state = _dual([[-1.], [1.], [np.nan], [np.nan]], [[100.], [100.], [101.], [80.]])
    assert state.shares[0, 0] == 980.
    assert state.target_state.side(0, 0) == 1
    assert state.cash[0] == 20.
    fills = [f for f in state.target_state.fills if f.get("record_type") == "target_attribution_fill"]
    assert fills[-1]["closed_quantity"] == 1000.
    assert fills[-1]["opened_quantity"] == 980.
    assert fills[-1]["requested_quantity"] == 2000.
    assert fills[-1]["remaining_quantity"] == 0.
    assert state.target_state.working_orders == {}


@pytest.mark.parametrize("timing", ["this_close", "next_close"])
def test_close_boundaries_share_oversubscribed_targets(timing):
    strategies = [AdvancedStrategy(name="target", position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr="goal", qty_type="shares", entry_time=timing, exit_time=timing)]
    state = _dual([[600., 600.], [np.nan, np.nan]], [[100., 100.]] * 2, strategies=strategies)
    assert state.shares[0].tolist() == [500., 500.]
    assert state.target_state.working_orders == {}


def test_cash_clip_rechecks_volume_after_owner_netting():
    from tests.test_step_inputs import _dual as frame_dual
    from tests.test_target_step_inputs import _small_target
    import dataclasses
    strategies, frame, options = _small_target()
    # Use explicit symbol columns so the formula need not know the symbol index.
    frame["seller"] = np.nan
    frame["buyer"] = np.nan
    dates = frame.index.get_level_values(0).unique()
    frame = frame.loc[(dates[:3], slice(None)), :].copy()
    frame.loc[(dates[0], "AAA"), "seller"] = 1000.
    frame.loc[(dates[1], "AAA"), "seller"] = 0.
    frame.loc[(dates[1], slice(None)), "buyer"] = 1000.
    frame.loc[(dates[1], "AAA"), "V"] = 100.  # D8: bar 2's volume budget is bar 1's volume
    strategies[0].quantity_expr = "seller"
    strategies.append(dataclasses.replace(strategies[0], name="buyer", quantity_expr="buyer"))
    _, state, _ = frame_dual(strategies, frame, dict(options, max_volume_participation=1.))
    assert state.core_path == "core"
    external = [f for f in state.target_state.fills if f.get("record_type") == "target_external_fill" and f["bar_index"] == 2]
    assert all(abs(f["signed_quantity"]) <= 100. for f in external)
    assert state.cash[0] >= 0.
    assert state.shares[0, 0] == 800.
    assert state.shares[1].tolist() == [100., 100.]
    assert state.target_state.working_orders == {(0, 0): -800.}


def test_carried_short_valuation_limits_leveraged_buying_power():
    from tests.test_step_inputs import _dual as frame_dual
    from tests.test_target_step_inputs import _small_target
    strategies, frame, options = _small_target(expr="goal")
    dates = frame.index.get_level_values(0).unique()
    frame = frame.loc[(dates[:4], slice(None)), :].copy()
    frame["goal"] = np.nan
    frame.loc[(dates[0], "AAA"), "goal"] = -1000.
    frame.loc[(dates[1], "BBB"), "goal"] = 3000.
    frame.loc[(dates[2], "AAA"), list("OHLC")] = np.nan
    _, state, _ = frame_dual(strategies, frame, dict(options, enable_leverage=True, max_leverage=2.,
                                                  rt_source_lifecycle=True))
    assert state.core_path == "core"
    assert state.shares[0, 1] == 2000.


def test_cash_clip_rechecks_account_caps_after_owner_netting():
    import dataclasses
    from tests.test_step_inputs import _dual as frame_dual
    from tests.test_target_step_inputs import _small_target
    strategies, frame, options = _small_target()
    dates = frame.index.get_level_values(0).unique()
    frame = frame.loc[(dates[:3], slice(None)), :].copy()
    frame["seller"] = np.nan
    frame["buyer"] = np.nan
    frame["short"] = np.nan
    frame.loc[(dates[0], "AAA"), "seller"] = 1000.
    frame.loc[(dates[0], "AAA"), "short"] = -1000.
    frame.loc[(dates[1], "AAA"), "seller"] = 0.
    frame.loc[(dates[1], "AAA"), "buyer"] = 1000.
    frame.loc[(dates[1], "BBB"), "buyer"] = 1500.
    strategies[0].quantity_expr = "seller"
    strategies.extend([dataclasses.replace(strategies[0], name="buyer", quantity_expr="buyer"),
                       dataclasses.replace(strategies[0], name="short", quantity_expr="short")])
    _, state, _ = frame_dual(strategies, frame, dict(options, max_short_invested=0.))
    assert state.core_path == "core"
    target = state.target_state
    net = sum(target.side(si, 0) * state.shares[si, 0] for si in range(3))
    assert net == 0.
    assert state.shares[1, 1] == 1000.
