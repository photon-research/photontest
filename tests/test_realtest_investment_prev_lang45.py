import pytest
import numpy as np
import pandas as pd

from photontest.normalize import normalize_expression


def test_native_rejected_trade_dividends_is_a_named_refusal():
    with pytest.raises(ValueError, match='T.Dividends.*native engine rejects'):
        normalize_expression('TradeStatSum(T.Dividends, 100)', source='realtest')


def _previous_case(family):
    from photontest import AdvancedStrategy
    dates = pd.to_datetime(['2025-01-06','2025-01-07','2025-01-08','2025-01-09','2025-01-10','2025-01-13'])
    close = np.array([101,110,108,109,107,85 if family == 'stop' else 170], dtype=float)
    frame = pd.DataFrame(dict(O=close,H=close+1,L=close-1,C=close,V=10000),
                         index=pd.MultiIndex.from_product([dates,['PROBE']],names=['date','symbol']))
    field = 'PrevExitStop' if family == 'stop' else 'PrevExitLimit'
    expression = 'Max(PrevExitStop,90)+2' if family == 'stop' else 'Min(PrevExitLimit,200)-20'
    strategy = AdvancedStrategy(name='Probe',side='long',qty_type='shares',quantity=10,qty_round=0,
        entry_setup='BarDate=20250106',entry_time='next_open',exit_rule='false',
        exit_trade_value=field, **{'exit_'+family:expression,'exit_'+family+'_time':'intraday'})
    return strategy, frame


@pytest.mark.parametrize('family',['stop','limit'])
@pytest.mark.parametrize('core',['off','auto'])
def test_native_prior_exit_recurrence_advances_once_per_formula_row(family,core):
    from photontest.engine.run import run_backtest
    from photontest.engine.core.harness import run_parity
    strategy, frame = _previous_case(family)
    result = run_backtest(strategy,frame,100000,{'bar_core':core,'liquidate_on_end':False})
    trade = result['trades'][0]
    assert trade['value_out'] == 100
    assert trade['exit_kind'] == family
    if core == 'auto':
        report = run_parity(lambda: ([strategy],frame,{'liquidate_on_end':False},100000),rewind_splits=3)
        assert report.ok, report.mismatch


def test_previous_exit_scope_is_a_named_unsettled_refusal():
    from photontest.engine.run import run_backtest
    strategy, frame = _previous_case('stop')
    strategy.exit_stop = 'Extern(@Probe,PrevExitStop)+1'
    with pytest.raises(ValueError,match='scoped evaluation order'):
        run_backtest(strategy,frame,options={'bar_core':'off'})


@pytest.mark.parametrize('core',['off','auto'])
def test_native_previous_exit_levels_survive_partial_close(core):
    from photontest.engine.run import run_backtest
    strategy, frame = _previous_case('stop')
    strategy.exit_rule = 'bars_held >= 2'
    strategy.exit_qty = 'min(1,5/position_shares)'
    strategy.exit_time = 'next_open'
    result = run_backtest(strategy,frame,100000,{'bar_core':core,'liquidate_on_end':False})
    assert [t['value_out'] for t in result['trades']] == [94,96]
    assert [t['shares'] for t in result['trades']] == [5,5]
