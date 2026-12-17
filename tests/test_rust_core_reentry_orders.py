"""Untouched daily orders admitted after intrabar exits retain their working lifecycle."""
from __future__ import annotations

import pandas as pd
import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_reference import daily_last_row_bars_held

core = pytest.importorskip('photon_rust_core')
if not hasattr(core, 'run_backtest'):
    pytest.skip('the installed Rust core has no engine', allow_module_level=True)


@pytest.mark.parametrize('entry_time,missing', [('next_open', False), ('this_close', False),
                                              ('next_close', False), ('next_open', True)])
@pytest.mark.parametrize('threshold', [100.5, 102.])
def test_entry_skip_prices_read_the_python_decision_bar(entry_time, missing, threshold):
    dates = pd.bdate_range('2024-09-03', periods=6)
    prices = np.array([100., 101., 105., 105., 100., 100.])
    frame = pd.DataFrame(dict(O=prices, H=prices + 1., L=prices - 1., C=prices, V=1000.),
                         index=pd.MultiIndex.from_product([dates, ['S']], names=['date', 'symbol']))
    if missing:
        frame.loc[(dates[2], 'S'), :] = np.nan

    def build():
        return [AdvancedStrategy(name='T', side='long', entry_setup='BarNum == 2', exit_rule='False',
                                 entry_time=entry_time, entry_skip=f'O > {threshold}', allow_missing_bar=missing,
                                 qty_type='shares', quantity=10.)]

    options = dict(timeframe='1d', allocator_mode='realtest', selector_mode='realtest',
                   liquidate_on_end=True, bar_core='off', time_index_guard='off')
    reference = run_backtest(build(), frame, 10_000., options)
    candidate = run_backtest(build(), frame, 10_000., {**options, 'core': 'rust'})
    assert candidate['core_path'] == 'rust', candidate.get('core_fallback')
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    comparison = compare_results(reference, candidate, kind='case', expected=case1)
    assert comparison.passed, comparison.text()


@pytest.mark.parametrize('guard_allows', [True, False])
def test_daily_reentry_order_rests_only_when_guard_allows(guard_allows: bool) -> None:
    dates = pd.date_range('2024-01-01', periods=48, freq='h')
    symbols = ['S'] if guard_allows else ['S', 'T']
    target = 'S' if guard_allows else 'T'
    frame = pd.DataFrame(
        {'O': 100., 'H': 100.5, 'L': 99., 'C': 100., 'V': 1000.},
        index=pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol']),
    )
    frame.loc[(dates[24], 'S'), 'H'] = 102.
    frame.loc[(dates[25], target), 'H'] = 201.
    frame.attrs.update(timeframe='1h', bar_label='start')

    def build():
        fields = dict(
            side='long', qty_type='shares', quantity=1., max_positions=1, max_per_turn=99,
            qty_round=0., price_round=0., exit_rule='0', entry_setup='BarNum == 1',
        )
        return [
            AdvancedStrategy(name='A', symbols=['S'], exit_limit='101', **fields),
            AdvancedStrategy(name='B', symbols=['S'], **fields),
            AdvancedStrategy(name='C', symbols=[target], decision_timeframe='1d', entry_stop='200', **fields),
        ]

    group = {'members': ['ALL'], 'max_same_symbol': 2} if guard_allows else {
        'members': ['ALL'], 'max_positions': 2,
    }
    options = {
        'timeframe': '1h', 'selector_mode': 'realtest', 'allocator_mode': 'realtest',
        'rt_selection_mode': 'turns', 'shared_cash': True, 'use_combined_equity': True,
        'realtest_cost_semantics': True, 'fee_model': 'commission', 'liquidate_on_end': True,
        'allow_negative_free_cash': True, 'qty_round_step': 0., 'rt_source_lifecycle': True,
        'allow_multi_strategy_same_symbol': True, 'rt_group_caps': True,
        'stats_groups': {'Combined': group}, 'bars_per_session': 24,
    }
    reference = run_backtest(build(), frame, 100_000., dict(options, core='python'))
    candidate = run_backtest(build(), frame, 100_000., dict(options, core='rust'))
    assert candidate[0]['core_path'] == 'rust', candidate[0].get('core_fallback')

    # A's intrabar exit releases the slot on row 24. C's stop is untouched then,
    # so an eligible re-entry order must rest and fill only on the following row.
    # An exit in S must not create a resting order in the guard-ineligible T.
    for result in (reference, candidate):
        trades = next(row['trades'] for row in result if row['strategy_name'] == 'C')
        assert len(trades) == int(guard_allows)
        if guard_allows:
            assert trades[0]['entry_date'] == 25
            assert trades[0]['entry_price'] == 200.
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, expected=case1)
    assert report.passed, report.text()
