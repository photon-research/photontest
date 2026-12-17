"""Agent answers over MCP: run handles, paging, honest datasets, refusals and the rts profile.

Every answer in the script loop must stay under 50 KB once serialized (the acceptance rule).
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.services.data_catalog import DataCatalog
from photontest_mcp.desk_bridge import DeskBridge
from photontest_mcp.server import PhotonTestMCPServer, RTS_PROFILE_TOOLS, TOOL_DEFINITIONS

LIMIT = 50_000
SCRIPT = """Settings:
    AccountSize: 100000
    DataFile: bars.csv
    StartDate: 2020-01-01
    EndDate: Latest
    BarSize: Daily

Parameters:
    Fast: 10

Data:
    FastAvg: MA(C, Fast)
    SlowAvg: MA(C, 40)

Strategy: Trend
    Side: Long
    EntrySetup: C > FastAvg and FastAvg > SlowAvg
    ExitRule: C < FastAvg
    QtyType: Percent
    Quantity: 20
    MaxPositions: 5
"""


@pytest.fixture
def root(tmp_path):
    rng = np.random.default_rng(7)
    dates = pd.bdate_range('2020-01-01', periods=400)
    frames = []
    for symbol in ('AAA', 'BBB', 'CCC', 'DDD'):
        close = 50 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, len(dates))))
        frames.append(pd.DataFrame({'date': dates.strftime('%Y-%m-%d'), 'symbol': symbol, 'open': close,
                                    'high': close * 1.01, 'low': close * 0.99, 'close': close,
                                    'volume': 1_000_000}))
    pd.concat(frames).to_csv(tmp_path / 'bars.csv', index=False)
    (tmp_path / 'trend.rts').write_text(SCRIPT)
    return tmp_path


@pytest.fixture
def server(root, monkeypatch):
    monkeypatch.setattr(DeskBridge, 'discover', lambda: None)
    instance = PhotonTestMCPServer()
    instance.session._data_catalog = DataCatalog([str(root)])
    return instance


def call(server, name, **args):
    response = server.handle_tool_call(name, args)
    assert len(json.dumps(response, separators=(',', ':'), default=str)) < LIMIT, name
    assert response['success'], response
    return response['result']


def test_in_process_run_returns_metrics_and_a_pageable_run_handle(server, root):
    script = str(root / 'trend.rts')
    run = call(server, 'run_rts_script', path=script)
    assert run['run_id'] and run['desk_running'] is False
    assert run['n_trades'] > 0 and run['testlist']['Trades'] > 0
    assert set(run['metrics']) == {'NetProfit', 'CAGR', 'MaxDD', 'Sharpe', 'MAR', 'Trades'}
    # One annual return in both vocabularies; the units say how to read each.
    assert run['metrics']['CAGR'] == pytest.approx(run['testlist']['ROR'], abs=1e-6)
    assert run['metric_units']['MaxDD'] == 'percent' and run['metric_units']['CAGR'] == 'fraction'
    assert 'Periods' in run['testlist_note']
    assert run['data_used']['source'].endswith('bars.csv')
    assert run['core_path'] in {'rust', 'python'}

    trades = call(server, 'get_rts_run', run_id=run['run_id'], part='trades', limit=5)
    assert trades['trades']['total'] == run['n_trades'] and len(trades['trades']['rows']) == 5
    assert str(trades['trades']['rows'][0]['entry_date']).startswith('2020-')
    equity = call(server, 'get_rts_run', run_id=run['run_id'], part='equity', max_points=40)
    assert all(2 < len(values) <= 40 for values in equity['equity']['curves'].values())
    assert call(server, 'get_rts_run', run_id=run['run_id'], part='metrics')['metrics']
    assert call(server, 'get_run_trades', run_id=run['run_id'])['total'] == run['n_trades']

    # Change the script, run again and compare the two handles.
    (root / 'trend.rts').write_text(SCRIPT.replace('Quantity: 20', 'Quantity: 10'))
    second = call(server, 'run_rts_script', path=script)
    compared = call(server, 'compare_runs', run_id_a=run['run_id'], run_id_b=second['run_id'])
    assert [row['metric'] for row in compared['metrics']][:2] == ['CAGR', 'Sharpe']


def test_sweep_rows_are_compact_paged_and_each_variant_is_a_stored_run(server, root):
    numbers = call(server, 'list_numbers', path=str(root / 'trend.rts'))
    assert numbers['file'] == str(root / 'trend.rts') and all('file' not in row for row in numbers['numbers'])
    name = next(row['name'] for row in numbers['numbers'] if row['name'].startswith('fast@'))
    sweep = call(server, 'sweep_script', path=str(root / 'trend.rts'), numbers=[name], mode='list',
                 values={name: [5, 10, 20]}, limit=2)
    page = sweep['variants']
    assert page['total'] == 3 and len(page['rows']) == 2 and page['next_offset'] == 2
    row = page['rows'][0]
    assert set(row['metrics']) == {'NetProfit', 'CAGR', 'MaxDD', 'Sharpe', 'MAR', 'Trades'}
    assert 'trades' not in row and 'equity' not in row
    assert call(server, 'get_run_trades', run_id=row['run_id'], limit=1)['total'] > 0
    best = sweep['best']
    rows = sweep['variants']['rows'] + call(server, 'sweep_script', path=str(root / 'trend.rts'), numbers=[name],
                                            mode='list', values={name: [5, 10, 20]}, offset=2)['variants']['rows']
    assert best['metric'] == 'Sharpe' and 'tie' in best['rule']
    assert best['value'] == max(r['metrics']['Sharpe'] for r in rows)
    assert best['run_id'] and best['numbers'][name] in {5, 10, 20}
    assert all('metrics' not in point for point in sweep['number_curves'][name])


def test_best_variant_rule_direction_and_ties():
    from photontest_mcp.variant_tools import best_variant
    rows = [{'variant_id': '1', 'status': 'completed', 'metrics': {'Sharpe': 1.0, 'MaxDD': 20.0}},
            {'variant_id': '2', 'status': 'completed', 'metrics': {'Sharpe': 1.0, 'MaxDD': 10.0}},
            {'variant_id': '3', 'status': 'failed', 'metrics': {'Sharpe': 9.0}}]
    assert best_variant(rows, 'Sharpe')['variant_id'] == '1'  # a tie keeps the earliest
    assert best_variant(rows, 'MaxDD')['variant_id'] == '2'  # smaller drawdown is better
    assert best_variant(rows, 'Nope')['variant_id'] is None


def test_alone_runs_with_one_strategy_succeeds_with_a_note(server, root):
    answer = call(server, 'alone_runs', path=str(root / 'trend.rts'))
    assert 'error' not in answer
    assert 'one strategy' in answer['note']


def test_list_datasets_pages(server, root):
    for index in range(4):
        (root / f'extra_{index}.csv').write_text('date,symbol,close\n2020-01-01,A,1\n')
    page = call(server, 'list_datasets', limit=2)
    assert page['total'] == 5 and len(page['datasets']) == 2 and page['truncated'] and page['next_offset'] == 2
    last = call(server, 'list_datasets', limit=2, offset=4)
    assert len(last['datasets']) == 1 and not last['truncated']


def test_describe_dataset_scans_every_row_or_says_sampled(server, root, monkeypatch):
    path = root / 'late.csv'
    rows = [f'2021-01-{1 + i % 28:02d},EARLY,1' for i in range(1500)] + ['2019-06-30,LATE,1']
    path.write_text('date,symbol,close\n' + '\n'.join(rows) + '\n')
    described = call(server, 'describe_dataset', path=str(path))
    assert described['symbol_count'] == 2 and 'LATE' in described['symbols']
    assert described['date_range']['start'] == '2019-06-30' and described['sampled'] is False

    monkeypatch.setattr(DataCatalog, 'FULL_SCAN_MAX_BYTES', 0)
    server.session._data_catalog = DataCatalog([str(root)])
    sampled = call(server, 'describe_dataset', path=str(path))
    assert sampled['sampled'] is True and sampled['symbols'] == ['EARLY']


def test_check_script_hides_info_rows_and_names_the_file_once(server, root):
    script = str(root / 'trend.rts')
    checked = call(server, 'check_script', path=script)
    assert checked['ok'] and checked['file'] == script and checked['counts']['info'] > 0
    assert checked['diagnostics'] == []
    verbose = call(server, 'check_script', path=script, include_info=True)
    assert len(verbose['diagnostics']) == verbose['counts']['info']
    assert all('file' not in row for row in verbose['diagnostics'])


def test_refused_run_returns_located_diagnostics_and_readable_paths(server, root):
    bad = root / 'bad.rts'
    bad.write_text(SCRIPT.replace('MA(C, 40)', 'MA(C, 40'))
    response = server.handle_tool_call('run_rts_script', {'path': str(bad)})
    assert not response['success'] and response['error_category'] == 'Refused'
    [row] = response['diagnostics']
    assert row['line'] == 13 and row['severity'] == 'error' and row['file'] == str(bad)
    assert 'check_script' in response['diagnostic']['remedy']

    missing = server.handle_tool_call('run_rts_script', {'path': str(root / 'nope.rts')})
    assert str(root / 'nope.rts') in missing['error']  # inside the roots: shown, not "[local-path]"
    outside = server.handle_tool_call('describe_dataset', {'path': '/elsewhere/private/data.csv'})
    assert '/elsewhere/private' not in json.dumps(outside)


def test_get_rts_run_unknown_without_desk_is_a_plain_input_error(server):
    response = server.handle_tool_call('get_rts_run', {'run_id': 'nope'})
    assert response['error_category'] == 'ValidationError'
    assert response['diagnostic']['retryable'] is False and 'Desk' in response['error']


def test_write_script_new_file_gets_the_usual_mode(server, root):
    old = os.umask(0o022)
    try:
        call(server, 'write_script', path=str(root / 'fresh.rts'), source_text=SCRIPT)
    finally:
        os.umask(old)
    assert (root / 'fresh.rts').stat().st_mode & 0o777 == 0o644


def test_rts_profile_shows_and_allows_only_script_tools(root, monkeypatch):
    monkeypatch.setattr(DeskBridge, 'discover', lambda: None)
    rts = PhotonTestMCPServer(profile='rts')
    assert {tool['name'] for tool in rts.get_tool_definitions()} == RTS_PROFILE_TOOLS
    refused = rts.handle_tool_call('list_portfolios', {})
    assert not refused['success'] and 'profile=rts' in refused['error']
    with pytest.raises(ValueError):
        PhotonTestMCPServer(profile='everything')


def test_every_tool_parameter_is_described_and_descriptions_carry_no_plan_codes():
    import re
    for tool in TOOL_DEFINITIONS:
        assert not re.search(r'\bP\d+(?:\.\d+)?(?:-D\d+)?\b', tool['description']), tool['name']
        for name, schema in (tool.get('parameters') or {}).get('properties', {}).items():
            assert schema.get('description'), f"{tool['name']}.{name}"


def test_compact_expression_reference_is_small(server):
    reference = call(server, 'get_expression_reference', mode='compact')
    assert len(json.dumps(reference, separators=(',', ':'))) < 10_000
    assert 'MA(period) or MA(series, period)' in reference['functions']
    assert 'language_guide' in reference['applies_to']
