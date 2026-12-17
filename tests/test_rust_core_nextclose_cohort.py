"""NextClose entries take their allocation turn with the ordinary strategies, as in [PY] (only ThisClose forms
the close cohort) and native RealTest (f1b tc_nextclose_before_close); the core's ThisClose release pass
allocates ThisClose cells only, as [PY]'s."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip('photon_rust_core')
if not hasattr(core, 'run_backtest'):
    pytest.skip('the installed Rust core has no engine', allow_module_level=True)

DATES = pd.bdate_range('2024-01-02', periods=8)
FRAME = pd.DataFrame(dict(O=100., H=101., L=99., C=100., V=1e5),
                     index=pd.MultiIndex.from_product([DATES, ['AAA', 'BBB']], names=['date', 'symbol']))
OPTIONS = dict(timeframe='1d', liquidate_on_end=True, time_index_guard='off', allocator_mode='realtest',
               selector_mode='realtest', shared_cash=True, allow_negative_free_cash=True,
               realtest_cost_semantics=True, rt_source_lifecycle=True, qty_round_step=0., fee_model='commission')


def _strategy(name, bar, symbol, entry_time):
    return AdvancedStrategy(name=name, side='long', entry_setup=f'BarNum == {bar}', symbols=[symbol],
                            exit_rule='False', entry_time=entry_time, qty_type='shares', quantity=10., qty_round=0.)


# (other strategy's entry time, its setup bar, other strategy first, StatsGroup cap, turns)
CASES = {
    'thisclose_first_maxpos': ('this_close', 4, True, {'max_positions': 1}, False),
    'thisclose_first_maxpos_turns': ('this_close', 4, True, {'max_positions': 1}, True),
    'thisclose_first_gross': ('this_close', 4, True, {'max_gross_exposure': 0.011}, True),
    'nextopen_second_maxpos': ('next_open', 3, False, {'max_positions': 1}, False),
    'nextopen_second_maxpos_turns': ('next_open', 3, False, {'max_positions': 1}, True),
}


def test_turns_interleave_nextclose_with_the_ordinary_strategies():
    # two candidates each: [PY]'s round robin gives O and L one slot each, the core's gave O both
    def build():
        return [AdvancedStrategy(name=name, side='long', entry_setup='BarNum == 3', setup_score='C', symbols=['AAA', 'BBB'],
                                 exit_rule='False', entry_time=entry_time, qty_type='shares', quantity=10., qty_round=0.,
                                 max_per_turn=1)
                for name, entry_time in (('O', 'next_open'), ('L', 'next_close'))]

    options = dict(OPTIONS, rt_selection_mode='turns', stats_groups={'Combined': {'members': ['ALL'], 'max_positions': 2}})
    reference = run_backtest(build(), FRAME, 1e5, dict(options, core='python'))
    candidate = run_backtest(build(), FRAME, 1e5, dict(options, core='rust'))
    assert [len(row['trades']) for row in reference[:-1]] == [1, 1]
    assert all(row['core_path'] == 'rust' for row in candidate), candidate[0].get('core_fallback')
    comparison = compare_results(reference, candidate, kind='case', exact=True)
    assert comparison.passed, comparison.text()


@pytest.mark.parametrize('turns', [False, True])
def test_release_pass_allocates_thisclose_cells_only(turns):
    # P's limit order wins the slot and dies unfilled at the bar's end; [PY]'s release pass then allocates ThisClose
    # cells only, so the refused NextClose order of L does not fill (the core admitted it)
    def build():
        return [AdvancedStrategy(name='P', side='long', entry_setup='BarNum == 3', symbols=['BBB'], exit_rule='False',
                                 entry_limit='C * 0.5', qty_type='shares', quantity=10.),
                _strategy('L', 3, 'AAA', 'next_close')]

    options = dict(OPTIONS, stats_groups={'Combined': {'members': ['ALL'], 'max_positions': 1}},
                   **({'rt_selection_mode': 'turns'} if turns else {}))
    reference = run_backtest(build(), FRAME, 1e5, dict(options, core='python'))
    candidate = run_backtest(build(), FRAME, 1e5, dict(options, core='rust'))
    assert not any(row.get('trades') for row in reference[:-1])
    assert all(row['core_path'] == 'rust' for row in candidate), candidate[0].get('core_fallback')
    comparison = compare_results(reference, candidate, kind='case', exact=True)
    assert comparison.passed, comparison.text()


@pytest.mark.parametrize('case', sorted(CASES))
def test_nextclose_takes_the_ordinary_turn(case):
    other_time, other_bar, other_first, cap, turns = CASES[case]

    def build():
        # L decides on BarNum 3 and fills at the next close, the bar the other strategy's order fills
        other, nextclose = _strategy('C', other_bar, 'BBB', other_time), _strategy('L', 3, 'AAA', 'next_close')
        return [other, nextclose] if other_first else [nextclose, other]

    options = dict(OPTIONS, stats_groups={'Combined': {'members': ['ALL'], **cap}},
                   **({'rt_selection_mode': 'turns'} if turns else {}))
    reference = run_backtest(build(), FRAME, 1e5, dict(options, core='python'))
    candidate = run_backtest(build(), FRAME, 1e5, dict(options, core='rust'))
    names = ['C', 'L'] if other_first else ['L', 'C']
    traded = sorted(name for name, row in zip(names, reference[:-1]) for _ in row.get('trades', []))
    assert traded == ['L']  # [PY] and native: the NextClose order decided a bar earlier wins the slot
    assert all(row['core_path'] == 'rust' for row in candidate), candidate[0].get('core_fallback')
    comparison = compare_results(reference, candidate, kind='case', exact=True)
    assert comparison.passed, comparison.text()


def test_nextclose_only_book_stays_on_the_core():
    """A NextClose-only book runs on the core."""
    build = lambda: [_strategy('L', 3, 'AAA', 'next_close'), _strategy('M', 3, 'BBB', 'next_close')]
    options = dict(OPTIONS, stats_groups={'Combined': {'members': ['ALL'], 'max_positions': 1}})
    candidate = run_backtest(build(), FRAME, 1e5, dict(options, core='rust'))
    assert candidate[0]['core_path'] == 'rust', candidate[0].get('core_fallback')
    assert np.isfinite(candidate[-1]['final_equity'])
