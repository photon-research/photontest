from __future__ import annotations

import numpy as np
import pytest

from photontest.engine import driver_runtime as rt
from photontest.normalize import normalize_expression


def test_native_partial_exit_statistics_include_every_closed_piece():
    # d_stat_winamt/winpct/exits: FLAT, LOS, PART, WIN, WINT on 2024-09-03.
    records = [dict(exit_date=6, pnl=p, entry_price=100., shares=q,
                    allocation_basis=10000., point_value=1., exit_kind='market')
               for p, q in ((0, 10), (-200, 10), (66, 3.3), (200, 10), (100, 10))]
    values = rt.realtest_trade_period_values(records, 6)
    assert values['RTExits'] == 5
    assert values['RTWins'] == 3
    assert values['RTLosses'] == 1
    assert values['RTWinAmt'] == 366
    assert values['RTLossAmt'] == 200
    assert values['RTWinPct'] == .5
    assert values['RTLossPct'] == .2
    assert values['RTWinPctAlloc'] == .0366
    assert rt.realtest_trade_period_values(records, 5)['RTWinAmt'] == 0


@pytest.mark.parametrize('stat', ['Number', 'StartEquity', 'WinAmt', 'LossAmt', 'Exposure',
                                 'WinPct', 'LossPct', 'Exits', 'Wins', 'Losses', 'NetPct', 'TWEQ',
                                 'DDPct', 'DDDlr', 'DDBars', 'MaxDDPct', 'MaxDDDlr', 'MaxDDBars'])
def test_imported_stat_names_have_source_specific_runtime_meanings(stat):
    assert normalize_expression('S.'+stat, source='realtest') == 'RT'+stat
    assert normalize_expression('S.'+stat, source='photon') == 'S.'+stat


def test_native_completed_statistics_use_allocation_and_time_weighted_equity():
    # d_stat_netpct/tweq, main sleeve, 9/3 and 9/4. CashFlow is another strategy.
    values = rt.initial_realtest_statistics(7000., 10000.)
    rt.advance_realtest_statistics(values, 300., 10000., True)
    assert values[rt.RT_TWEQ] == pytest.approx(.721)
    assert values[rt.RT_NETPCT] == .03
    rt.advance_realtest_statistics(values, -501., 10000., True)
    assert values[rt.RT_TWEQ] == pytest.approx(.6848779)
    assert values[rt.RT_DDPCT] == pytest.approx(.0501)
    assert values[rt.RT_DDDLR] == 501.
    assert values[rt.RT_DDBARS] == 1


@pytest.mark.parametrize('offset', [0, 1, 2])
def test_number_offsets_select_prior_daily_stat_periods(offset):
    from photontest.expr_parser import parse_expression
    from photontest.expr_eval import BarContext, eval_scalar
    expr = parse_expression(normalize_expression(f'S.Number[{offset}]', source='realtest'))
    for period in range(1, 5):
        value = eval_scalar(expr, BarContext(data={'RTNumber': float(period)}))
        if period <= offset:
            assert np.isnan(value)
        else:
            assert value == period-offset


# S.TWEQ[2] is an equity statistic periods back since 2026-11-17 (strategy_numbers.LAGGED_STATISTICS)
@pytest.mark.parametrize('expr', ['S.WinPct[2]', 'S.Exits[2]', 'S.Number[-1]', 'S.Number[BarsHeld]'])
def test_unsettled_trading_history_is_refused(expr):
    with pytest.raises(ValueError, match='statistic history|look-ahead'):
        normalize_expression(expr, source='realtest')


@pytest.mark.parametrize('expr', ['Combined(S.WinAmt)[1]', 'Extern(@Main,S.WinAmt)[1]',
                                 '(S.WinAmt+1)[1]', '(S.Number+1)[1]'])
def test_wrapped_statistic_history_is_refused(expr):
    with pytest.raises(ValueError, match='statistic history'):
        normalize_expression(expr, source='realtest')


def _scope_portfolio(expression, *, start_reader=False):
    from photontest import AdvancedStrategy
    import pandas as pd
    dates = pd.bdate_range('2024-08-26', periods=5)
    frame = pd.DataFrame({name: [100., 101., 102., 103., 104.] for name in 'OHLCV'},
                         index=pd.MultiIndex.from_product([dates, ['AAA']], names=['date', 'symbol']))
    strategies = [
        AdvancedStrategy(name='Main', side='long', entry_setup='true', exit_rule='BarsHeld>=1',
                         qty_type='shares', quantity_expr=normalize_expression(expression, source='realtest'),
                         allocation_basis='start' if start_reader else 'combined'),
        AdvancedStrategy(name='Fixed', side='long', entry_setup='false', exit_rule='false',
                         qty_type='shares', quantity=1, allocation_basis='start'),
    ]
    return strategies, frame


@pytest.mark.parametrize('core', ['off', 'auto'])
def test_multi_member_stats_group_is_refused_before_runtime_fallback(core):
    from photontest.engine.run import run_backtest
    # The equity statistics of a multi-strategy group are its own since gap batch D
    # (tests/test_group_equity_statistics.py); the other trade-count statistics stay refused.
    strategies, frame = _scope_portfolio('1+Extern(@Pair,S.Wins)')
    with pytest.raises(ValueError, match='multi-strategy StatsGroup support only the equity statistics'):
        run_backtest(strategies, frame, 10000., {'bar_core': core,
                     'stats_groups': [{'name': 'Pair', 'strategies': ['Main', 'Fixed']}]})


@pytest.mark.parametrize('expr', ['1+S.TWEQ', '1+Extern(@Main,S.DDPct)'])
def test_unrelated_start_allocation_does_not_block_settled_scope(expr):
    from photontest.engine.core.harness import run_parity
    def build():
        strategies, frame = _scope_portfolio(expr)
        return strategies, frame, {'bar_core': 'off'}, 10000.
    report = run_parity(build)
    assert report.ok, report.mismatch


@pytest.mark.parametrize('expr', ['1+S.DDPct', '1+Extern(@Fixed,S.DDPct)', '1+Combined(S.DDPct)'])
def test_referenced_start_allocation_remains_refused(expr):
    from photontest.engine.run import run_backtest
    strategies, frame = _scope_portfolio(expr, start_reader=True)
    with pytest.raises(ValueError, match='start allocation basis is not mapped'):
        run_backtest(strategies, frame, 10000., {'bar_core': 'off'})


@pytest.mark.parametrize('core', ['off', 'auto'])
def test_declared_hourly_statistics_refused_even_with_one_bar_per_day(core):
    import pandas as pd
    from photontest.engine.run import run_backtest
    strategies, frame = _scope_portfolio('1+S.Exits')
    dates = frame.index.get_level_values('date')+pd.Timedelta(hours=10)
    frame.index = pd.MultiIndex.from_arrays([dates, frame.index.get_level_values('symbol')],
                                          names=['date', 'symbol'])
    frame.attrs.update(timeframe='1h', bar_label='end')
    with pytest.raises(ValueError, match='period statistics in intraday trading fields are unsettled'):
        run_backtest(strategies, frame, 10000., {'bar_core': core, 'time_index_guard': 'off'})


def test_source_number_counts_completion_dates_on_midnight_start_bars(monkeypatch):
    import pandas as pd
    import sys
    import photontest.engine.run as run_module
    from photontest import AdvancedStrategy
    dates = pd.DatetimeIndex(['2024-09-06 22:00', '2024-09-06 23:00', '2024-09-07 00:00'])
    frame = pd.DataFrame({name: [100.,100.,100.] for name in 'OHLCV'},
                         index=pd.MultiIndex.from_product([dates,['AAA']],names=['date','symbol']))
    frame.attrs.update(timeframe='1h',bar_label='start')
    read=[]
    real=run_module.run_simulation
    def wrapper(portfolio, **kwargs):
        options=dict(kwargs.pop('options') or {})
        def sink(bar,state):
            if bar>=0:
                read.append(int(sys._getframe(1).f_locals['rt_period_numbers'][bar]))
        options['_bar_digest_sink']=sink
        return real(portfolio,options=options,**kwargs)
    monkeypatch.setattr(run_module,'run_simulation',wrapper)
    strategy=AdvancedStrategy(name='A',side='long',entry_setup='false',exit_rule='false',
                              quantity_expr=normalize_expression('S.Number',source='realtest'),qty_type='shares')
    run_module.run_backtest([strategy],frame,10000.,{'bar_core':'off','time_index_guard':'off','bar_label':'start'})
    assert read==[1,2,2]
