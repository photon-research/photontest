"""Imported heterogeneous multipliers price one account and survive core handoff."""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.options import resolve_backtest_point_value
from photontest.engine.state_digest import state_digest
from photontest.engine.target_execution import target_fill_equity, target_fill_fits
from tests.loop_runs import _parts, _run


PV = {'ES': 50.0, 'MES': 5.0, 'SPY': 1.0}


def _case(*, kind='fixed', homogeneous=False):
    dates = pd.bdate_range('2025-01-06', periods=8)
    closes = ((100., 100., 99., 97., 102., 101., 103., 104.) if kind == 'pending'
              else (100., 100., 101., 102., 102., 101., 103., 104.))
    rows = [(date, symbol, close, close + 1, close - 1, close, 1e9)
            for date, close in zip(dates, closes)
            for symbol in PV]
    frame = pd.DataFrame(rows, columns=['date', 'symbol', 'O', 'H', 'L', 'C', 'V']).set_index(['date', 'symbol'])
    strategy = AdvancedStrategy(name='mixed', side='short' if kind == 'short' else 'long',
                               entry_setup='bar_num == 1', exit_rule='bars_held >= 4',
                               max_positions=3, qty_type='money' if kind in ('money', 'reduce') else 'percent' if kind == 'percent' else 'shares',
                               quantity=10000 if kind in ('money', 'reduce') else .1 if kind == 'percent' else 2)
    if kind == 'pending':
        strategy.entry_limit = 'O - 2'
    options = {'bar_core': 'off', 'realtest_data_bindings': {'economics': True},
               'instrument_metadata_by_symbol': {symbol: {'point_value': 50 if homogeneous else pv,
                                                          'price_currency': 'USD'} for symbol, pv in PV.items()},
               'fee_bps': 0, 'slippage_bps': 0, 'use_prev_bar_for_entries': False,
               'liquidate_on_end': True, 'selector_mode': 'realtest', 'accounting_audit': True}
    if kind == 'short':
        options.update(account_model='usd_futures_margin', asset_class='futures')
    if kind == 'pending':
        options['entry_order_days'] = 5
    if kind == 'reduce':
        # Weight mode: 15% of equity, so the second entry is really shrunk.
        options.update(exposure_mode='weight', max_gross_exposure=.15, reduce=True)
    return [strategy], frame, options, 100000.0


@pytest.mark.parametrize('kind', ['fixed', 'money', 'percent', 'reduce', 'short', 'pending'])
def test_mixed_book_loop_core_money_and_handoff(kind):
    build = lambda: _case(kind=kind)
    loop, _ = _run(build, 'off')
    core, info = _run(build, 'auto')
    assert info['path'] is None
    assert state_digest(core) == state_digest(loop)
    full = state_digest(loop)
    loop_snapshots, core_snapshots = [], []
    snapshot_row = 2 if kind == "pending" else 3
    _run(build, 'off', snapshot_row=snapshot_row, snapshot_sink=loop_snapshots.append)
    handoff, info = _run(build, 'auto', snapshot_row=snapshot_row, snapshot_sink=core_snapshots.append)
    assert info['path'] is None
    assert state_digest(handoff) == full
    assert _parts(core_snapshots[0]) == _parts(loop_snapshots[0])
    resumed, _ = _run(build, 'off', resume=core_snapshots[0])
    assert state_digest(resumed) == full
    result = loop[0] if isinstance(loop, list) else loop
    assert result['trades']
    if kind in ('money', 'percent'):
        assert {trade['symbol']: trade['shares'] for trade in result['trades']} == pytest.approx({'ES': 2, 'MES': 20, 'SPY': 100})
    if kind == 'pending':
        assert np.any(core_snapshots[0].payload['state']['pend_entry'])
    for trade in result['trades']:
        assert trade['point_value'] == PV[trade['symbol']]
        sign = -1 if kind == 'short' else 1
        assert trade['pnl'] == pytest.approx(sign * trade['shares'] *
                                           (trade['exit_price'] - trade['entry_price']) * PV[trade['symbol']])


def test_runtime_alignment_ignores_unused_metadata_and_keeps_conflicts():
    metadata = {symbol: {'point_value': pv} for symbol, pv in PV.items()}
    options = {'realtest_data_bindings': {'economics': True}}
    assert resolve_backtest_point_value(options, metadata, ['ES']) == 50
    np.testing.assert_array_equal(resolve_backtest_point_value(options, metadata, ['SPY', 'ES', 'MES']), [1, 50, 5])
    assert resolve_backtest_point_value(dict(options, point_value=50, PointValue=99), metadata, ['ES']) == 50
    with pytest.raises(ValueError, match='conflicts'):
        resolve_backtest_point_value(dict(options, point_value=50), metadata, ['ES', 'MES'])


def test_shared_target_account_helpers_accept_aligned_multipliers():
    pv = np.array([50., 5., 1.])
    held, net = np.array([2., 2., 2.]), np.array([1., -1., 0.])
    valuation, execution, commission = np.full(3, 102.), np.full(3, 101.), np.zeros(3)
    expected = 100000 - np.sum(net * execution * pv) + np.sum((held + net) * valuation * pv)
    assert target_fill_equity(100000., held, net, valuation, execution, commission, pv) == expected
    assert target_fill_fits(100000., held, net, valuation, execution, commission, pv, 0., 1.)


def test_vector_accounting_and_runtime_snapshot_scale_each_symbol_before_sum():
    from photontest.engine.driver_accounting import PositionValueSums
    from photontest.engine.driver_runtime import compute_strategy_runtime_snapshot
    pv = np.array([50., 5., 1.])
    sides = np.array([[1.]])
    shares = np.full((1, 3), 2.)
    prices = np.array([102., 102., 102.])
    sums = PositionValueSums(shares.shape)
    assert sums.fill(sides, shares, prices, pv) == 11424
    assert sums.long_short() == (11424., 0.)
    snapshot = compute_strategy_runtime_snapshot(
        active=np.ones(3, dtype=bool), shares=shares[0], fill_price_exec=np.full(3, 100.),
        close_px=prices, high_px=prices + 1, low_px=prices - 1, side=1, shared_cash=True,
        strategy_cash=None, per_strategy_initial_capital=100000., realized_pnl=0.,
        strategy_equity_peak=100000., strategy_drawdown_bars=0, point_value=pv)
    assert snapshot.strategy_m2m == 224
    assert snapshot.strategy_mae == 112
    assert snapshot.strategy_mfe == 336
    assert snapshot.strategy_equity == 100224


def test_mixed_target_value_sizing_uses_each_instrument_multiplier():
    from tests.test_target_cash_at_fill import _run as run_target
    state = run_target([[10000.] * 3, [np.nan] * 3], [[100.] * 3] * 2, unit='value',
                  options={'realtest_data_bindings': {'economics': True},
                           'instrument_metadata_by_symbol': {
                               f'S{j}': {'point_value': pv} for j, pv in enumerate(PV.values())}})
    assert state.shares[0].tolist() == [2., 20., 100.]
    assert state.cash[0] == 70000.
    assert {fill['symbol']: fill['point_value'] for fill in state.target_state.fills
            if fill.get('strategy_index') is not None} == {'S0': 50., 'S1': 5., 'S2': 1.}


def test_mixed_pyramid_caps_use_existing_contract_notionals():
    from tests.engine_cases import pyramid_case
    def build():
        strategies, frame, options, capital = pyramid_case(0)
        symbols = sorted(set(frame.index.get_level_values('symbol')))
        options['realtest_data_bindings'] = {'economics': True}
        options['instrument_metadata_by_symbol'] = {
            symbol: {**options.get('instrument_metadata_by_symbol', {}).get(symbol, {}),
                     'point_value': (50., 5., 1.)[j % 3]} for j, symbol in enumerate(symbols)}
        return strategies, frame, options, capital
    loop, _ = _run(build, 'off')
    core, info = _run(build, 'auto')
    assert info['path'] is None
    assert state_digest(core) == state_digest(loop)


def test_mixed_target_results_value_ordinary_holdings_without_target_fills():
    def build():
        _, frame, options, capital = _case()
        frame.loc[:, ['O', 'H', 'L', 'C']] = 100.
        options['liquidate_on_end'] = False
        target = AdvancedStrategy(name='target', position_mode='target', side='long',
                                  symbols=['ES'], entry_setup='', exit_rule='',
                                  quantity_expr='2', qty_type='shares',
                                  entry_time='this_close', exit_time='this_close')
        ordinary = AdvancedStrategy(name='ordinary', side='long', symbols=['SPY'],
                                    entry_setup='bar_num == 1', exit_rule='0',
                                    quantity=10, qty_type='shares')
        return [target, ordinary], frame, options, capital
    loop, _ = _run(build, 'off')
    core, info = _run(build, 'auto')
    assert info['path'] is None
    assert state_digest(core) == state_digest(loop)
    combined = next(result for result in loop if result['strategy_name'] == 'PORTFOLIO')
    assert {fill['symbol'] for fill in combined['target']['fills']} == {'ES'}
    assert combined['target']['metrics']['external_gross_notional'] == 11000.


@pytest.mark.parametrize('point_value, rule, sold_at', [(50.0, 'unrealized_pnl > 100', 104.0), (1.0, 'unrealized_pnl > 3.5', 105.0)])
@pytest.mark.parametrize('core', [{'core': 'rust_only'}, {'core': 'python'}, {'core': 'python', 'bar_core': 'off'}], ids=['rust', 'python', 'loop'])
def test_unrealized_profit_in_a_rule_counts_the_point_value(core, point_value, rule, sold_at):
    """Bought at 100, a point up a day: a contract of 50 dollars a point is up 150 at 103, a share 4 at 104; both are sold at the next open."""
    from photontest import run_backtest

    if core['core'] == 'rust_only':
        pytest.importorskip('photon_rust_core')
    close = np.r_[100., 100., 100., np.arange(101., 110.)]
    index = pd.MultiIndex.from_product([pd.bdate_range('2024-01-01', periods=12), ['ESX']], names=['date', 'symbol'])
    frame = pd.DataFrame({'open': close, 'high': close + .1, 'low': close - .1, 'close': close, 'volume': 1e6}, index=index)
    strategy = AdvancedStrategy(name='s', side='long', entry_setup='BarNum = 2', exit_rule=rule, entry_time='next_open', exit_time='next_open',
                                quantity=1, qty_type='shares')
    result = run_backtest([strategy], frame, initial_capital=1e6, options={'point_value': point_value, **core})
    trades = (result[0] if isinstance(result, list) else result)['trades']
    assert [trade['exit_price'] for trade in trades] == [sold_at]
