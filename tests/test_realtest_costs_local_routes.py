"""Actual-boundary slots for existing Photon extensions; no native dialect claim."""
import pytest
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(strategy, matrices, mode, **options):
    strategy.slippage = '2'
    strategy.open_slip = '1'
    strategy.close_slip = '3'
    strategy.stop_slip = '5'
    portfolio = compile_portfolio([strategy], matrices,
                                  options={'use_prev_bar_for_entries': False}, initial_capital=10000.)
    state = run_simulation(portfolio, selector_mode='realtest',
                           options=dict(options, bar_core=mode))
    if mode == 'auto':
        assert state.core_path == 'core'
    return state


@pytest.mark.parametrize('mode', ['off', 'auto'])
def test_local_latent_close_entry_fills_at_open_slot(mode):
    from tests.test_fill_latency import _strat, _mats
    strategy = _strat()
    strategy.entry_time = 'this_close'
    state = _run(strategy, _mats(), mode, fill_latency_bars=1, liquidate_on_end=True)
    assert len(state.trades[0]) == 1
    trade = state.trades[0][0]
    assert trade['entry_date'] == 1
    assert trade['entry_price'] == 102.  # bar1 raw open101 + OpenSlip1


@pytest.mark.parametrize('mode', ['off', 'auto'])
def test_local_rebalance_trim_uses_close_slot(mode):
    from tests.test_p5_rebalance import _strat, _mats
    state = _run(_strat(qty=100.), _mats([[100.]] * 5), mode,
                 rebalance_mode='threshold', rebalance_threshold_pct=1.,
                 rebalance_target_weights={'p': .5})
    trims = [trade for trade in state.trades[0] if trade['exit_kind'] == 'rebalance_trim']
    assert trims and all(trade['exit_price'] == 97. for trade in trims)


@pytest.mark.parametrize('mode', ['off', 'auto'])
def test_local_exit_drain_uses_close_slot(mode):
    from tests.test_engine_exit_volume_cap import _strat, _mats
    strategy = _strat(exit_rule='bars_held == 2')
    strategy.qty_type = 'shares'
    strategy.quantity = 80.
    state = _run(strategy, _mats(), mode, exit_volume_participation=.25)
    drains = [trade for trade in state.trades[0] if trade['exit_kind'] == 'exit_drain']
    assert drains and all(trade['exit_price'] == 97. for trade in drains)
    assert sum(trade['shares'] for trade in state.trades[0]) == 80.


@pytest.mark.parametrize('mode', ['off', 'auto'])
def test_local_pyramid_trailing_close_uses_close_slot(mode):
    from tests.test_p5_pyramiding import _strat, _mats
    state = _run(_strat(max_pyramid=1, qty=10.),
                 _mats([100.,100.,120.,120.,120.,100.,100.], [0,2]), mode,
                 pyramid_trailing_stop_pct=5.)
    trades = [trade for trade in state.trades[0] if trade['exit_kind'] == 'pyramid_trailing_stop']
    assert len(trades) == 1 and trades[0]['exit_price'] == 97.


def _route_slip_frame(delayed_open=10.):
    import numpy as np
    import pandas as pd
    dates = pd.bdate_range("2024-01-02", periods=8)
    close = np.full(8, 10.)
    open_ = close.copy()
    open_[3] = delayed_open  # the bar a one-bar latency fills on
    return pd.DataFrame({"O": open_, "H": np.maximum(open_, close) + .2, "L": np.minimum(open_, close) - .2,
                         "C": close, "V": np.full(8, 1e6)},
                        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))


def _route_slip_run(frame, bar_core, **options):
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 2", entry_time="next_open",
                                exit_rule="BarsHeld >= 2", qty_type="shares", quantity=100., max_positions=1,
                                open_slip="Shares * .002")  # 100 shares: 0.20 a share
    result = run_backtest([strategy], frame, 1000., dict(
        timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
        fee_model="commission", allow_negative_free_cash=False, qty_round_step=1., bar_core=bar_core, **options))
    return [(t["entry_date"], t["shares"], t["entry_price"]) for t in result["trades"]]


@pytest.mark.parametrize('mode', ['off', 'auto'])
def test_a_frozen_order_repriced_by_its_route_formula_is_clipped_to_the_cash(mode):
    """The frozen 100 shares fit at 10; the OpenSlip formula that reads the fill size prices them at 10.20, so the
    order is cut to the cash there, floored to whole shares (98), as for a size-priced cost."""
    assert _route_slip_run(_route_slip_frame(), mode) == [(2, 98., 10.2)]


@pytest.mark.parametrize('mode', ['off', 'auto'])
@pytest.mark.parametrize('delayed_open, expected', [(5., (3, 100., 5.2)), (12., (3, 81., 12.2))])
def test_a_latent_market_order_is_clipped_at_its_delayed_execution(mode, delayed_open, expected):
    """fill_latency_bars=1: the order queued at 10 (10.20 with its size) fills a bar later at that bar's open. The
    budget clip runs there, at that price and cash, floored to whole shares: nothing is cut at the scheduled price
    (open 5: all 100), and the cash limits it at the delayed price (open 12: 1,000 / 12.20 -> 81)."""
    assert _route_slip_run(_route_slip_frame(delayed_open), mode, fill_latency_bars=1) == [expected]


@pytest.mark.parametrize('mode', ['off', 'auto'])
@pytest.mark.parametrize('leverage, reason', [(False, 'cash_exhausted'), (True, 'leverage_buying_power_exhausted')])
def test_a_latent_order_cut_to_zero_names_its_binding_limit(mode, leverage, reason):
    """The delayed open (3,000) leaves no whole share: with a cash account the cash is the limit, under 2x leverage
    the buying power (2,000)."""
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 2", entry_time="next_open",
                                exit_rule="BarsHeld >= 2", qty_type="shares", quantity=100., max_positions=1)
    options = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
                   fee_model="commission", allow_negative_free_cash=False, qty_round_step=1., bar_core=mode,
                   fill_latency_bars=1, include_refused_entries=True)
    if leverage:
        options.update(enable_leverage=True, max_leverage=2.)
    result = run_backtest([strategy], _route_slip_frame(3000.), 1000., options)
    assert result["trades"] == []
    assert [(row["cap_name"], row["cap_owner_type"]) for row in result["refused_entries"]] == [(reason, "account")]
