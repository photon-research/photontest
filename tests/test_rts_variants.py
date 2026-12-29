"""Script-number edits use authored positions and the ordinary RTS engine."""
import json
from pathlib import Path

import pytest

from photontest.rts_variants import alone, list_numbers, make_variant, prepare_sweep, sweep_script
from photontest.realtest_execution import run_rts

BARS = """Date,Symbol,Open,High,Low,Close,Volume
2025-01-06,AAA,100,102,99,101,10000
2025-01-07,AAA,102,104,101,103,10000
2025-01-08,AAA,104,106,103,105,10000
2025-01-09,AAA,106,108,105,107,10000
2025-01-10,AAA,108,110,107,109,10000
"""
STRATEGY = """Strategy: Hold
    Side: Long
    Quantity: 10
    QtyType: Shares
    EntrySetup: BarNum = 1
    ExitRule: 0
"""


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv('PHOTONTEST_TRIAL_REGISTRY_PATH', str(tmp_path / 'trials.db'))
    (tmp_path / 'bars.csv').write_text(BARS)
    path = tmp_path / 'case.rts'
    path.write_text('Settings:\n    StartDate: 2025-01-06\n    EndDate: Latest\n' + STRATEGY)
    return path, str(tmp_path / 'bars.csv')


def quantity(path):
    return next(n['name'] for n in list_numbers(path) if '.quantity@' in n['name'])


def test_exact_edits_and_manual_run_identity(case):
    path, data = case
    original = path.read_text()
    edited = make_variant(path, {quantity(path): 17})
    assert edited['source_text'].encode() == original.replace('Quantity: 10', 'Quantity: 17').encode()
    variant = run_rts(path, source_text=edited['execution_text'], data=data)
    manual = run_rts(path, source_text=original.replace('Quantity: 10', 'Quantity: 17'), data=data)
    assert json.dumps(variant.results, default=str, sort_keys=True) == json.dumps(manual.results, default=str, sort_keys=True)
    assert path.read_text() == original


def test_positions_comments_strings_negative_repeated_and_include(case):
    path, _ = case
    include = path.with_name('library.rts')
    include.write_text('Namespace: ns\nLibrary:\n    x: -2 + 2 +\n       2 /* 999 */\n    label: "123"\n')
    path.write_text('Include: library.rts\n' + path.read_text() + '// 888\n')
    rows = list_numbers(path)
    included = [r for r in rows if r['file'] == str(include)]
    assert [r['value'] for r in included] == [-2, 2, 2]
    assert len(set(r['name'] for r in rows)) == len(rows)
    assert all(str(include) in r['name'] for r in included)
    edited = make_variant(path, {included[0]['name']: -7})
    assert edited['files'][str(include)] == include.read_text().replace('-2', '-7')
    assert 'ns.x: -7 + 2 +' in edited['execution_text']
    assert include.read_text().startswith('Namespace: ns\nLibrary:\n    x: -2')


def test_random_50_and_honest_registry(case, tmp_path):
    path, data = case
    name = quantity(path)
    result = sweep_script(path, [name], mode='random', n=50, pct=50, seed=42, data=data, workers=2)
    assert len(result['variants']) == 50
    assert {r['status'] for r in result['variants']} == {'completed'}
    assert result['n_trials'] == 50
    assert set(result['equity_fan']['percentiles']) == {'5', '25', '50', '75', '95'}
    assert result['equity_fan']['dates']
    for r in result['variants']:
        assert r['metrics']['NetProfit'] == pytest.approx(r['equity']['values'][-1] - 100000)
    again = sweep_script(path, [name], mode='random', n=50, pct=50, seed=42, data=data)
    assert again['n_trials'] == 50
    assert [r['numbers'] for r in again['variants']] == [r['numbers'] for r in result['variants']]


def test_even_steps_keep_a_whole_number_whole(case):
    path, _ = case
    path.write_text(path.read_text() + 'Parameters:\n    Len: 200\n    Stop: 0.5\n    Tiny: 3\n')
    names = {row['name'].split('@')[0]: row['name'] for row in list_numbers(path)}

    def steps(key, **options):
        plan = prepare_sweep(path, [names[key]], mode='pct', **options)
        return [job['numbers'][names[key]] for job in plan['jobs']]

    assert steps('len', pct=20, n=10) == [160, 169, 178, 187, 196, 204, 213, 222, 231, 240]
    assert steps('tiny', pct=20, n=5) == [2, 3, 4]
    assert steps('stop', pct=20, n=3) == pytest.approx([0.4, 0.5, 0.6])


def test_list_grid_and_failed_trials(case):
    path, data = case
    names = [r['name'] for r in list_numbers(path) if r['value'] in (10, 1)]
    result = sweep_script(path, names, mode='list', values={names[0]: [10, 15], names[1]: [1, 2]}, data=data)
    assert len(result['grid']) == 4
    assert len(result['number_curves'][names[0]]) == 2
    failed = sweep_script(path, [quantity(path)], mode='list', values=[10], data='missing.csv')
    assert failed['variants'][0]['status'] == 'failed'
    assert failed['n_trials'] >= 1
    with pytest.raises(ValueError, match='workers'):
        prepare_sweep(path, workers=5)


def test_alone_three_strategy_shared_cap_and_reason(case):
    path, data = case
    path.write_text(path.read_text() + STRATEGY.replace('Hold', 'Second') + STRATEGY.replace('Hold', 'Third') +
                    'Combined:\n    MaxSameSym: 1\nStatsGroup: Pair\n    Using: Second, Third\n    MaxSameSym: 1\n')
    result = alone(path, data=data)
    assert all(r['status'] == 'completed' for r in result['units']), result
    assert {r['unit']['name'] for r in result['units']} == {'Portfolio', 'Hold', 'Second', 'Third', 'Combined', 'Pair'}
    # The units leave without their trades, so each one carries its part of the book, whose caps left Hold alone in it.
    book = {r['unit']['name']: (r['in_book']['trades'], r['in_book']['net_profit'] != 0) for r in result['units'] if 'in_book' in r}
    assert book == {'Hold': (1, True), 'Second': (0, False), 'Third': (0, False), 'Pair': (0, False), 'Combined': (1, True)}
    missed = result['missed_trades']
    assert missed and {t['strategy'] for t in missed} >= {'Second', 'Third'}
    # The job's own portfolio run records refusals, so the shared caps name themselves.
    assert all(t['reason'] != 'earlier trades differed' and t['cap_owner'] for t in missed), missed
    assert {t['cap_owner'] for t in missed} <= {'Combined', 'Pair', 'Second', 'Third', 'Hold'}
    trade = missed[0]
    annotated = alone(path, data=data, refused_entries=[{'date': trade['entry_date'], 'symbol': trade['symbol'],
                      'strategy': trade['strategy'], 'reason_code': 'max_same_symbol', 'cap_owner': 'Combined'}])
    assert any(t['reason'] == 'max_same_symbol' and t['cap_owner'] == 'Combined' for t in annotated['missed_trades'])


def test_include_execution_equals_hand_edit_and_exports_are_isolated(case):
    from photontest.rts_variants import run_variant
    path, data = case
    include = path.with_name('lib.rts')
    include.write_text('Library:\n    size: 10\n')
    export = path.with_name('owner-trades.csv')
    export.write_text('preserve me')
    text = path.read_text().replace('    EndDate: Latest', f'    EndDate: Latest\n    AccountSize: 100000\n    SaveTradesAs: {export}')
    path.write_text('Include: lib.rts\n' + text.replace('Quantity: 10', 'Quantity: size'))
    name = next(r['name'] for r in list_numbers(path) if r['file'] == str(include))
    variant = make_variant(path, {name: 17})
    result = run_rts(path, source_text=variant['execution_text'], data=data,
                     file_bindings={str(export): str(path.with_name('variant.csv'))})
    include.write_text('Library:\n    size: 17\n')
    manual = run_rts(path, data=data, file_bindings={str(export): str(path.with_name('manual.csv'))})
    assert json.dumps(result.results, default=str, sort_keys=True) == json.dumps(manual.results, default=str, sort_keys=True)
    assert run_variant({'variant_id': '1', 'path': str(path), 'execution_text': variant['execution_text'], 'data': data})['status'] == 'completed'
    assert export.read_text() == 'preserve me'


def test_native_literals_and_parameter_ranges(case):
    path, _ = case
    path.write_text('Parameters:\n    length: -2 to 2 step 1\nLibrary:\n    mixed: If(Symbol = \'123\', 7, -(3))\n' + path.read_text())
    rows = list_numbers(path)
    assert [r['value'] for r in rows if r['name'].startswith('length@')] == [-2, 2, 1]
    assert [r['value'] for r in rows if r['name'].startswith('library.mixed@')] == [7, 3]
    assert any('.entrysetup@' in r['name'] and r['value'] == 1 for r in rows)


def test_registry_extends_across_changed_defaults_and_counts_submitted_only(case):
    from photontest.rts_variants import execute_plan
    path, data = case
    result = sweep_script(path, [quantity(path)], mode='list', values=[10], data=data)
    assert result['n_trials'] == 1
    path.write_text(path.read_text().replace('Quantity: 10', 'Quantity: 20'))
    result = sweep_script(path, [quantity(path)], mode='list', values=[11], data=data)
    assert result['n_trials'] == 2
    plan = prepare_sweep(path, [quantity(path)], mode='list', values=[12, 13], data=data)
    stop = []
    partial = execute_plan(plan, on_result=lambda r: stop.append(True), cancelled=lambda: bool(stop))
    assert len(partial['variants']) == 1
    assert partial['n_trials'] == 3


def test_source_edits_preserve_windows_encoding_newlines_and_bom(case):
    path, _ = case
    text = '// café 999\r\n' + path.read_text().replace('\n', '\r\n')
    path.write_bytes(text.encode('cp1252'))
    variant = make_variant(path, {quantity(path): 23})
    assert variant['source_text'].encode('cp1252') == text.replace('Quantity: 10', 'Quantity: 23').encode('cp1252')
    # Do not silently strip the BOM and turn a normally refused script into a run.
    text = '\ufeff' + text
    path.write_bytes(text.encode('utf-8'))
    assert make_variant(path, {quantity(path): 23})['source_text'].startswith('\ufeff')


@pytest.mark.parametrize('date_input,date', [
    ('MDY', '20250106'), ('MDY', '2025-01-06 09:30:00'),
    ('MDY', '2025-01-06T09:30'), ('MDY', '1/6/25'),
    ('DMY', '6.1.2025'), ('DMY', '6-1-25'), ('MDY', '06-Jan-2025'),
])
def test_calendar_settings_are_not_sweep_literals(case, date_input, date):
    path, _ = case
    path.write_text(path.read_text().replace('StartDate: 2025-01-06',
                    f'DateInput: {date_input}\n    StartDate: {date}\n    EndDate: {date}'))
    rows = list_numbers(path)
    assert not any('.startdate@' in r['name'] or '.enddate@' in r['name'] for r in rows)
    assert any('.quantity@' in r['name'] for r in rows)


def test_alone_replaces_complete_multiline_using_item(case):
    from photontest.rts_variants import prepare_alone
    from photontest.rts_import import parse_rts_text
    path, data = case
    path.write_text(path.read_text() + STRATEGY.replace('Hold', 'Second') +
                    'StatsGroup: Pair\n    Using: Hold,\n        Second\n    MaxSameSym: 1\n')
    plan = prepare_alone(path, data=data)
    for job in plan['jobs']:
        if job['unit']['kind'] == 'strategy':
            parsed = parse_rts_text(job['execution_text'], source_path=path)
            assert parsed.stats_groups[0].members == [job['unit']['name']]
            assert '\n        Second' not in job['execution_text']


def test_alone_counts_the_books_profit_after_funding(case):
    from photontest.rts_variants import prepare_alone, summarize_alone
    path, data = case
    plan = prepare_alone(path, data=data)
    trade = dict(entry_date='2025-01-06', symbol='AAA', strategy='Hold', pnl=100)
    for more, net in (({}, 100), ({'pnl_incl_funding': None}, 100), ({'pnl_incl_funding': -20}, -20)):
        rows = [dict(status='completed', variant_id='portfolio', unit={'kind': 'portfolio', 'name': 'Portfolio'}, trades=[trade | more])]
        rows += [dict(status='completed', variant_id=job['variant_id'], unit=job['unit'], trades=[]) for job in plan['jobs'][1:]]
        assert summarize_alone(plan, rows)['units'][1]['in_book'] == {'trades': 1, 'net_profit': net}


def test_alone_leaves_out_a_group_without_using_that_is_not_combined(case):
    from photontest.rts_variants import prepare_alone
    path, data = case
    path.write_text(path.read_text() + '\nCombined:\n    MaxPositions: 9\n')
    names = lambda: [job['unit']['name'] for job in prepare_alone(path, data=data)['jobs']]
    before = names()
    assert 'Combined' in before  # it takes every strategy
    path.write_text(path.read_text() + '\nStatsGroup: Empty\n    MaxPositions: 9\n')
    assert names() == before


def test_alone_counts_the_copies_of_an_ensemble_in_the_book(case):
    from photontest.rts_variants import prepare_alone, summarize_alone
    path, data = case
    path.write_text(path.read_text().replace('BarNum = 1', 'BarNum = Ensemble(1, 2)'))
    plan = prepare_alone(path, data=data)
    (unit,) = [job for job in plan['jobs'] if job['unit'] == {'kind': 'strategy', 'name': 'Hold'}]
    assert len(unit['strategies']) == 2 and 'Hold' not in unit['strategies']
    trades = [dict(entry_date='2025-01-06', symbol='AAA', strategy=name, pnl=5) for name in unit['strategies']]
    rows = [dict(status='completed', variant_id='portfolio', unit={'kind': 'portfolio', 'name': 'Portfolio'}, trades=trades),
            dict(status='completed', variant_id=unit['variant_id'], unit=unit['unit'], trades=trades)]
    assert summarize_alone(plan, rows)['units'][1]['in_book'] == {'trades': 2, 'net_profit': 10}


def test_alone_matches_entry_episodes_and_keeps_reentries():
    from photontest.rts_variants import summarize_alone
    trade = dict(entry_date='2025-01-06', exit_date='2025-01-07', strategy='Hold',
                 symbol='AAA', side='long', shares=10, pnl=20, partial=False)
    plan = {'portfolio': {'status': 'completed', 'trades': [trade]}, 'refused_entries': []}
    row = {'status': 'completed', 'unit': {'kind': 'strategy', 'name': 'Hold'},
           'trades': [{**trade, 'shares': 4, 'pnl': 8, 'partial': True},
                      {**trade, 'shares': 6, 'pnl': 12, 'exit_date': '2025-01-08'}]}
    assert summarize_alone(plan, [row])['missed_trades'] == []
    # A real later entry, even with the same bar key, remains an entry.
    row['trades'].extend([{**trade, 'shares': 4, 'pnl': 8, 'partial': True},
                          {**trade, 'shares': 6, 'pnl': 12, 'exit_date': '2025-01-09'}])
    missed = summarize_alone(plan, [row])['missed_trades']
    assert len(missed) == 1
    assert missed[0]['shares'] == 10 and missed[0]['pnl'] == 20
    # Partial exits in the portfolio do not count as extra entries either.
    plan['portfolio']['trades'] = row['trades'][:2]
    row['trades'] = [trade, {**trade, 'entry_date': '2025-01-08'}]
    assert [t['entry_date'] for t in summarize_alone(plan, [row])['missed_trades']] == ['2025-01-08']


@pytest.mark.parametrize('intraday', [False, True])
def test_variant_keeps_canonical_child_result(case, intraday, monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    from photontest.rts_variants import run_variant
    path, data = case
    dates = pd.date_range('2025-01-06', periods=5, freq='h' if intraday else 'D')
    # Engine session labels are the session's trading date (YYYYMMDD), which annualization reads.
    engine = dict(strategy_name='Hold', bar_dates=dates.tolist(), equity_curve=[100000, 100001, 100002, 100003, 100004],
                  initial_capital=100000, final_equity=100004, is_intraday=intraday,
                  bars_per_session=5 if intraday else 1, session_labels=[int(d.strftime('%Y%m%d')) for d in dates],
                  trading_days_per_year=252, timeframe='1h' if intraday else '1d',
                  trades=[dict(entry_date=1, exit_date=3, symbol='AAA', side='long',
                               entry_price=100, exit_price=104, shares=1, pnl=4, bars_held=2)])
    engine['temporal_contract'] = {key: engine[key] for key in ('timeframe', 'is_intraday', 'bars_per_session', 'trading_days_per_year')}
    monkeypatch.setattr('photontest.realtest_execution.run_rts',
                        lambda *a, **kw: SimpleNamespace(results=[engine], data_used={}, refused_entries=[]))
    row = run_variant({'variant_id': '1', 'path': str(path), 'execution_text': path.read_text(), 'data': data})
    assert row['status'] == 'completed', row
    model = row['result_model']
    assert len(model['equity_dates']) == 5
    assert model['trades'] and row['trades']
    assert 'ProfitFactor' in model['portfolio_metrics']
    for trade in model['trades']:
        assert isinstance(trade['entry_date_idx'], int)
        assert isinstance(trade['exit_date_idx'], int)
    if intraday:
        assert len(set(model['equity_dates'])) == 5
        assert model['temporal_contract']['is_intraday']
        assert len(model['session_labels']) == 5


def test_alone_summary_retains_only_matched_refusal_evidence():
    from photontest.rts_variants import summarize_alone
    refusal = dict(date='2025-01-06', strategy='Hold', symbol='AAA', reason_code=7, cap_owner='Pair')
    rows = [dict(status='completed', unit={'kind': 'portfolio', 'name': 'Portfolio'}, trades=[],
                 refused_entries=[refusal, {**refusal, 'symbol': 'BBB'}, {'truncated': 50}]),
            dict(status='completed', unit={'kind': 'strategy', 'name': 'Hold'},
                 trades=[dict(entry_date=refusal['date'], symbol='AAA', strategy='Hold')])]
    result = summarize_alone({'refused_entries': []}, rows)
    assert len(result['missed_trades']) == 1
    assert result['missed_trades'][0]['cap_owner'] == 'Pair'
    assert all('refused_entries' not in unit and 'trades' not in unit for unit in result['units'])


def test_truncated_refusals_do_not_invent_divergence_explanations():
    from photontest.rts_variants import summarize_alone
    trade = dict(entry_date='2025-01-06', strategy='Hold', symbol='AAA')
    rows = [dict(status='completed', unit={'kind': 'portfolio'}, trades=[],
                 refused_entries=[dict(date=trade['entry_date'], strategy='Hold', symbol='AAA',
                                       cap_name='max_positions', cap_owner='Pair', reason_code=7),
                                  {'truncated': 100}]),
            dict(status='completed', unit={'kind': 'strategy', 'name': 'Hold'},
                 trades=[trade, {**trade, 'symbol': 'BBB'}])]
    result = summarize_alone({'refused_entries': []}, rows)
    assert result['missed_trades'][0]['reason'] == 'max_positions'
    assert result['missed_trades'][1]['reason'] == 'refusal evidence truncated'
    assert result['missed_trades'][1]['reason_code'] is None
    assert all('refused_entries' not in unit for unit in result['units'])


def test_random_finite_grid_draws_distinct_combinations(case):
    path, _ = case
    names = [r['name'] for r in list_numbers(path) if r['value'] in (10, 1)]
    values = {names[0]: [10, 15, 20], names[1]: [1, 2, 2]}
    plan = prepare_sweep(path, names, mode='random', values=values, n=4, seed=3)
    combos = [tuple(job['numbers'][name] for name in names) for job in plan['jobs']]
    assert len(combos) == 4 and len(set(combos)) == 4
    assert all(a in (10, 15, 20) and b in (1, 2) for a, b in combos)
    # Asking for more than the grid holds returns each combination once.
    whole = prepare_sweep(path, names, mode='random', values=values, n=50, seed=3)
    assert sorted(tuple(job['numbers'][name] for name in names) for job in whole['jobs']) == [
        (a, b) for a in (10, 15, 20) for b in (1, 2)]
    again = prepare_sweep(path, names, mode='random', values=values, n=4, seed=3)
    assert [job['numbers'] for job in again['jobs']] == [job['numbers'] for job in plan['jobs']]
