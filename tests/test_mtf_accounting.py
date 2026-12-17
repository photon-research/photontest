"""Mixed clocks reuse the existing single ledger and corporate-action stream."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def test_supplied_daily_signal_does_not_duplicate_fine_source_corporate_actions():
    dates = pd.to_datetime([f'2025-01-{day:02d} {hour}:00' for day in (6, 7, 8) for hour in (9, 10)])
    fine = pd.DataFrame({
        'O': [100.,100.,100.,100.,50.,55.],
        'H': [100.,100.,100.,100.,55.,55.],
        'L': [100.,100.,100.,100.,50.,55.],
        'C': [100.,100.,100.,100.,55.,55.], 'V': 1000.,
        'dividend': [0.,0.,0.,0.,1.,0.],
        'split_ratio': [1.,1.,1.,1.,2.,1.],
    }, index=pd.MultiIndex.from_product([dates,['A']], names=['date','symbol']))
    fine.attrs.update(timeframe='1h', bar_label='end', adjustment_policy='unadjusted')
    daily = pd.DataFrame({
        'O': [100.,100.,50.], 'H': [101.,102.,56.], 'L': [100.,100.,50.],
        'C': [101.,102.,56.], 'V': 2000., 'dividend':[0.,0.,1.], 'split_ratio':[1.,1.,2.],
    }, index=pd.MultiIndex.from_product([pd.date_range('2025-01-06', periods=3),['A']], names=['date','symbol']))
    daily.attrs.update(timeframe='1d', bar_label='end', adjustment_policy='unadjusted')
    strategy = AdvancedStrategy(name='daily', side='long', decision_timeframe='1d',
        entry_setup='C == 101', entry_time='next_open', qty_type='shares', quantity=10,
        exit_rule='BarDate == 20250108', exit_time='this_close')
    result = run_backtest(strategy, fine, initial_capital=100000., options={
        'timeframe':'1h', 'bars_per_session':2, 'time_index_guard':'off',
        'tf_data':{'1d':daily}, 'corporate_action_policy':'separate_actions',
        'adjustment_policy':'unadjusted', 'liquidate_on_end':True, 'accounting_audit':True, 'account_ledger_audit':True,
    })
    assert len(result['trades']) == 1
    trade = result['trades'][0]
    assert trade['entry_timestamp'] == pd.Timestamp('2025-01-07 08:00')
    assert trade['shares'] == 20.
    assert trade['entry_price'] == 50.
    assert trade['exit_price'] == 55.
    assert np.asarray(result['equity_curve'])[-1] == pytest.approx(100120.)


def test_mixed_clock_overnight_portfolio_daily_reporting_reconciles():
    from photontest.metrics.intraday_aggregation import aggregate_results_to_daily

    dates = pd.date_range('2025-01-06 18:00', periods=48, freq='h', tz='UTC')
    prices = 100. + np.arange(48)
    frame = pd.DataFrame({'O':prices, 'H':prices+1, 'L':prices,
                          'C':prices+1, 'V':1000.},
        index=pd.MultiIndex.from_product([dates,['A']], names=['date','symbol']))
    frame.attrs.update(timeframe='1h', bar_label='start')
    strategies = [AdvancedStrategy(name=name, side='long', decision_timeframe=tf,
        entry_setup='BarNum == 1', entry_time='next_open', exit_rule='False',
        qty_type='shares', quantity=quantity, max_positions=1)
        for name,tf,quantity in [('hourly','1h',1),('four_hour','4h',2)]]
    results = run_backtest(strategies, frame, initial_capital=100000., options={
        'timeframe':'1h', 'bars_per_session':24, 'session_boundary_time':'18:00',
        'liquidate_on_end':True, 'accounting_audit':True, 'account_ledger_audit':True,
    })
    portfolio = next(result for result in results if result['name'] == 'PORTFOLIO')
    daily = aggregate_results_to_daily(portfolio)
    assert portfolio['session_labels'] == [20250106]*24 + [20250107]*24
    assert daily['daily_dates'] == [20250106,20250107]
    assert daily['equity_curve'] == [portfolio['equity_curve'][23],portfolio['equity_curve'][47]]
    assert daily['equity_curve_bars'] == portfolio['equity_curve']
    trades = [trade for result in results if result['name'] != 'PORTFOLIO'
              for trade in result['trades']]
    assert len(trades) == 2
    assert portfolio['final_equity'] == pytest.approx(100000. + sum(t['pnl'] for t in trades))
    assert portfolio['account_summary']['closure_residual'] == 0.
    assert daily['equity_curve'][-1] == portfolio['final_equity']
