"""Actual-fill group limits; native controls use the same tiny hourly panel."""
from pathlib import Path

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.rts_import import import_rts

FIXTURES = Path(__file__).parent / 'fixtures' / 'rts_compatibility'


def _run(limit, *, allocator='python', peers=False, groups=None, setup=None, exit_rule='BarsHeld >= 1', nofill=False, mode='creation_time', max_pyramid=None):
    raw = pd.read_csv(FIXTURES / 'entry_caps.csv')
    dates = pd.to_datetime(raw.pop('Date') + ' ' + raw.pop('Time'))
    symbols = raw.pop('Symbol')
    data = raw.rename(columns=dict(Open='O', High='H', Low='L', Close='C', Volume='V'))
    data.index = pd.MultiIndex.from_arrays([dates, symbols], names=['date', 'symbol'])
    data.attrs.update(timeframe='1h', bar_label='end')
    strategies = [AdvancedStrategy(
        name=name, side=side, decision_timeframe='1h', qty_type='shares', quantity=1,
        entry_setup=setup or ('(BarTime == 900 or BarTime == 1200)' + ((' & (C < 120)' if name == 'A' else ' & (C >= 120)') if peers else '')), max_positions=10,
        entry_limit='C - 1000' if nofill and name == 'A' else None,
        exit_rule=exit_rule, exit_time='next_open',
        **({} if max_pyramid is None else {'allow_pyramid': True, 'max_pyramid': max_pyramid}),
    ) for name, side in ([('A', 'long'), ('B', 'short')] if peers else [('A', 'long')])]
    return run_backtest(strategies, data, 100000, {
        'timeframe': '1h', 'bar_label': 'end', 'time_index_guard': 'off',
        'allocator_mode': 'realtest',
        'selector_mode': 'realtest', 'working_orders_mode': mode,
        'use_prev_bar_for_entries': False, 'qty_round_step': 0, 'liquidate_on_end': True,
        'stats_groups': groups or {'Book': {'strategies': [s.name for s in strategies], 'max_entries': limit}},
    })


@pytest.mark.parametrize('allocator', ['python', 'sparse_fast'])
@pytest.mark.parametrize('limit,count', [(2, 8), ('Max(0, 2-S.Positions)', 8), (0, 0)])
def test_native_hourly_limit_and_zero(limit, count, allocator):
    result = _run(limit, allocator=allocator)
    assert len(result['trades']) == count


def test_group_limit_is_shared_by_peers_and_overlaps():
    result = _run(2, peers=True, groups={
        'Inner': {'strategies': ['A'], 'max_entries': 1},
        'Book': {'strategies': ['A', 'B'], 'max_entries': 'Max(0, 2-S.Positions)'},
    })
    result = [row for row in result if row['strategy_name'] != 'PORTFOLIO']
    trades = [trade for row in result for trade in row['trades']]
    assert len(trades) == 8
    assert {row['strategy_name']: len(row['trades']) for row in result} == {'A': 4, 'B': 4}


def test_import_preserves_actual_entry_formula(tmp_path):
    # This test isolates group lowering; timestamp execution bounds have their
    # own loader contract. Keep the fixture's data path absolute in the copy.
    source = (FIXTURES / 'entry_caps_dynamic.rts').read_text()
    source = '\n'.join(line for line in source.splitlines()
                       if not line.strip().startswith(('StartDate:', 'EndDate:')))
    source = source.replace('CSVFile: entry_caps.csv', f'CSVFile: {FIXTURES / "entry_caps.csv"}')
    path = tmp_path / 'groups.rts'
    path.write_text(source)
    config, notes = import_rts(path)
    # The dynamic formula is kept; its RTS Max lowers to the missing-propagating rt_max.
    formula = 'rt_max(0, (2 - poscount))'
    assert config['engine_options']['stats_groups']['Book']['max_entries'] == formula
    assert not [n for n in notes if n.level == 'error']
    from photontest.realtest_execution import _engine_options
    options = _engine_options(config, {})
    assert options['stats_groups']['Book']['max_entries'] == formula
    assert 'working_orders_mode' not in options  # working orders count from creation (the only mode)


def test_nonfills_do_not_consume_group_allowance():
    result = _run(1, peers=True, nofill=True)
    assert {row['strategy_name']: len(row['trades']) for row in result if row['strategy_name'] != 'PORTFOLIO'} == {'A': 0, 'B': 4}


@pytest.mark.parametrize('mode', ['creation_time'])
def test_carried_positions_reduce_allowance_and_same_open_exits_release_it(mode):
    setup = '(BarTime == 900 & C < 105) | (BarTime == 1200)'
    carried = _run('Max(0,2-S.Positions)', setup=setup, exit_rule='False', mode=mode)
    assert len(carried['trades']) == 2
    replacements = _run('Max(0,2-S.Positions)', setup=setup, exit_rule='BarTime == 1200', mode=mode)
    assert sum(trade['entry_date'] == 4 for trade in replacements['trades']) == 2


def test_list_form_groups_keep_existing_caps_and_accept_entry_limit():
    baseline = _run(2, groups=[{'name': 'Book', 'strategies': ['A'], 'max_same_symbol': 1}])
    assert len(baseline['trades']) == 12
    limited = _run(2, groups=[{'name': 'Book', 'strategies': ['A'], 'max_entries': 1}])
    assert len(limited['trades']) == 4


def test_invalid_group_raises_with_or_without_max_entries():
    # Review P1-1 (CMP-02): an invalid group no longer falls back to running with no caps.
    invalid = {'Book': {'strategies': ['A'], 'min_net_exposure': 2, 'max_net_exposure': 1}}
    with pytest.raises(ValueError, match='min_net_exposure cannot exceed'):
        _run(2, groups=invalid)
    invalid['Book']['max_entries'] = 1
    with pytest.raises(ValueError, match='min_net_exposure cannot exceed'):
        _run(2, groups=invalid)


def test_pyramiding_without_adds_runs_under_a_group_limit():
    # PYR-9: allow_pyramid with max_pyramid 0 adds nothing, so MaxEntries accepts it.
    assert len(_run(2, max_pyramid=0)['trades']) == len(_run(2)['trades']) == 8
    with pytest.raises(ValueError, match='pyramiding'):
        _run(2, max_pyramid=1)
