"""Regressions for the merged runtime review; existing native meanings stay unchanged."""
import sys

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.run import run_backtest


def _matrices():
    close = np.full((4, 1), 100.)
    return {**{name: close.copy() for name in 'OHLCV'},
            'entry': np.array([[False], [False], [True], [False]])}


@pytest.mark.parametrize('name', ['RTNumber', 'RTWinAmt', 'EntryDate', 'RTBarDate'])
def test_group_rule_bytecode_refuses_strategy_rt_and_calendar_names(name):
    from photontest.engine.core.exprs import ExprTable, MODE_GROUP_RULE, Unsupported, compile_expression
    from photontest.expr_parser import parse_expression
    table = ExprTable({}, 4, 1, {'A': 0}, {}, np.zeros((0, 1), dtype=bool), 1)
    with pytest.raises(Unsupported, match='RealTest|calendar'):
        compile_expression(parse_expression(name), table, MODE_GROUP_RULE)


@pytest.mark.parametrize('core', ['off', 'auto'])
def test_calendar_runtime_reads_refuse_integer_bar_dates(core):
    strategy = AdvancedStrategy(name='A', side='long', entry_setup='false', exit_rule='EntryDate > 0')
    opts = {'bar_core': core}
    portfolio = compile_portfolio([strategy], _matrices(), opts, initial_capital=10000.)
    portfolio.bar_dates = list(range(4))
    with pytest.raises(ValueError, match='calendar.*dates'):
        run_simulation(portfolio, options=opts)


@pytest.mark.parametrize('core', ['off', 'auto'])
def test_intraday_statistic_refusal_applies_to_integer_bar_dates(core):
    strategy = AdvancedStrategy(name='A', side='long', entry_setup='entry', exit_rule='false', quantity_expr='1+RTExits', qty_type='shares')
    opts = {'bar_core': core, 'timeframe': '1h', 'time_index_guard': 'off'}
    portfolio = compile_portfolio([strategy], _matrices(), opts, initial_capital=10000.)
    portfolio.bar_dates = list(range(4))
    with pytest.raises(ValueError, match='period statistics in intraday'):
        run_simulation(portfolio, options=opts)


def test_empty_runtime_scope_seeds_all_trade_period_values():
    read = []
    def sink(bar, state):
        if bar >= 0:
            scope = sys._getframe(1).f_locals['_realtest_runtime_values']
            read.append(scope((), False, bar, False))
    strategy = AdvancedStrategy(name='A', side='long', entry_setup='false', exit_rule='false', quantity_expr='1+RTExits', qty_type='shares')
    opts = {'bar_core': 'off', '_bar_digest_sink': sink}
    portfolio = compile_portfolio([strategy], _matrices(), opts, initial_capital=10000.)
    portfolio.bar_dates = list(range(4))
    run_simulation(portfolio, options=opts)
    for values in read:
        assert values['RTWinAmt'] == values['RTExits'] == values['RTLossPctAlloc'] == 0.
    assert read


@pytest.mark.parametrize('core', ['off', 'auto'])
@pytest.mark.parametrize('flow', [2000., -2000.])
def test_isolated_rt_returns_exclude_external_deposits_and_withdrawals(core, flow):
    strategies = [AdvancedStrategy(name=name, side='long', entry_setup='entry', entry_time='this_close',
        exit_rule='false', qty_type='shares', quantity_expr='1+RTPrevNetPct*100', qty_round=0)
        for name in ('A', 'B')]
    opts = {'bar_core': core, 'shared_cash': False, 'use_combined_equity': False,
            'use_prev_bar_for_entries': False,
            'allow_multi_strategy_same_symbol': True, 'liquidate_on_end': False}
    matrices = _matrices()
    matrices['cash_in_out'] = np.array([0., flow, 0., 0.])
    portfolio = compile_portfolio(strategies, matrices, opts, initial_capital=10000.)
    portfolio.bar_dates = list(range(4))
    state = run_simulation(portfolio, options=opts)
    assert state.shares[:, 0] == pytest.approx([1., 1.])


@pytest.mark.parametrize('core', ['off', 'auto'])
@pytest.mark.parametrize('scope', ['RTExposure', 'Extern(@combined,RTExposure)'])
def test_exposure_uses_account_equity_mark_when_a_held_close_is_missing(core, scope):
    dates = pd.bdate_range('2024-09-02', periods=4)
    frame = pd.DataFrame({name: 10. for name in 'OHLCV'},
        index=pd.MultiIndex.from_product([dates, ['AAA', 'BBB']], names=['date', 'symbol']))
    frame['entry'] = False
    frame.loc[(dates[0], 'AAA'), 'entry'] = True
    frame.loc[(dates[2], 'BBB'), 'entry'] = True
    frame = frame.drop((dates[2], 'AAA'))
    strategy = AdvancedStrategy(name='A', side='long', entry_setup='entry', entry_time='this_close',
        exit_rule='false', qty_type='shares', quantity_expr='1+'+scope, qty_round=0, max_positions=2)
    result = run_backtest([strategy], frame, 10000., {'bar_core': core,
        'use_prev_bar_for_entries': False, 'liquidate_on_end': True, 'rt_source_lifecycle': True})
    assert [trade['shares'] for trade in result['trades']] == pytest.approx([1., 1.001])


@pytest.mark.parametrize('core', ['off', 'auto'])
def test_external_flow_correction_keeps_fees_and_excludes_tracker_accounts(core):
    strategies = [AdvancedStrategy(name=name, side='long', entry_setup='entry', entry_time='this_close',
        exit_rule='false', qty_type='shares', quantity_expr='1+RTPrevNetPct*100', qty_round=0,
        is_tracker=(name == 'Tracker')) for name in ('A', 'Tracker', 'B')]
    matrices = _matrices()
    matrices['cash_in_out'] = np.array([0., 2000., 0., 0.])
    matrices['fees_in_out'] = np.array([0., 10., 0., 0.])
    opts = {'bar_core': core, 'shared_cash': False, 'use_combined_equity': False,
            'use_prev_bar_for_entries': False, 'allow_multi_strategy_same_symbol': True,
            'liquidate_on_end': False}
    portfolio = compile_portfolio(strategies, matrices, opts, initial_capital=10000.)
    portfolio.bar_dates = list(range(4))
    state = run_simulation(portfolio, options=opts)
    assert state.shares[:, 0] == pytest.approx([.9, 1., .9])


@pytest.mark.parametrize('sparse', [False, True])
def test_weekly_reverse_cap_uses_the_effective_missing_close_adjustment(sparse):
    from photontest.engine.core.corpus import _missing_target_build
    from photontest.engine.core.harness import run_parity
    def build():
        strategies, frame, options, capital = _missing_target_build('reverse', sparse)
        options['stats_groups'] = [{'name': 'Limited', 'strategies': ['Target'],
                                   'max_short_invested': 1.}]
        return strategies, frame, options, capital
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    dates = frame.index.get_level_values('date').unique()
    closes = [fill for fill in result['target']['fills']
              if dates[fill['bar_index']] == pd.Timestamp('2024-09-13')]
    assert len(closes) == 1
    assert closes[0]['closed_quantity'] == 10.
    assert closes[0]['opened_quantity'] == 0.
    report = run_parity(build, check_bars=True, rewind_splits=2)
    assert report.ok and report.loop_error is None, report
