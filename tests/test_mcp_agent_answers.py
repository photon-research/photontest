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
    monkeypatch.setattr('photontest_mcp.server._LIVE_CLIENT_INSTALLED', False)
    rts = PhotonTestMCPServer(profile='rts', sharing_enabled=True)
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


def test_the_docs_state_the_tool_counts_and_list_every_script_tool():
    import re
    from pathlib import Path
    docs = Path(__file__).resolve().parents[1] / 'docs'
    script, every = len(RTS_PROFILE_TOOLS), sum(not tool['name'].startswith('live_') for tool in TOOL_DEFINITIONS)
    guide, workflow = (docs / 'agent/AGENTS.md').read_text(), (docs / 'guides/MCP_RTS_WORKFLOW.md').read_text()
    assert f'only the {script} tools' in guide and f'without the flag: {every} tools' in guide
    assert f'shows the {script} tools below' in workflow and f'shows all {every}\ntools' in workflow
    assert set(re.findall(r'^\| `(\w+)` \|', workflow.split('With `--python-dir')[0], re.M)) == RTS_PROFILE_TOOLS


@pytest.mark.parametrize('desk', [False, True])
@pytest.mark.parametrize('name,args', [('run_rts_script', {}), ('check_script', {}), ('sweep_script', {}),
                                       ('alone_runs', {})])
def test_a_data_override_outside_the_roots_goes_nowhere(server, root, tmp_path_factory, monkeypatch, desk, name, args):
    outside = tmp_path_factory.mktemp('private') / 'bars.csv'
    outside.write_text((root / 'bars.csv').read_text())
    sent = []

    class Bridge:
        def request(self, *call):
            sent.append(call)
            raise AssertionError(f'sent to Desk: {call}')
    monkeypatch.setattr(DeskBridge, 'discover', lambda: Bridge() if desk else None)
    given = {'kind': 'csv', 'path': str(outside)}
    for data in (str(outside), given, json.dumps(given)):
        response = server.handle_tool_call(name, {'path': str(root / 'trend.rts'), 'data': data, **args})
        assert not response['success'] and 'outside configured roots' in response['error'], (data, response)
    assert sent == []


def test_alone_runs_takes_no_undocumented_path(server, root):
    response = server.handle_tool_call('alone_runs', {'path': str(root / 'trend.rts'),
                                                      'file_bindings': {'bars.csv': '/elsewhere/private/bars.csv'}})
    assert not response['success'] and 'no argument file_bindings' in response['error']


@pytest.mark.parametrize('name, args, told', [
    ('run_rts_script', {'params': {'Fast': 12}, 'start_date': '2021-01-01'}, 'run_rts_script has no argument params, start_date'),
    ('run_rts_script', {'engine_option': {'core': 'python'}}, 'no argument engine_option (did you mean engine_options?)'),
    ('check_script', {'sorce_text': 'Strategy: x'}, 'no argument sorce_text (did you mean source_text?)'),
    ('list_scripts', {'folder': 'x'}, 'It takes none'),
])
def test_an_argument_a_tool_does_not_know_is_named_and_nothing_runs(server, root, monkeypatch, name, args, told):
    monkeypatch.setattr(server, '_dispatch', lambda *call: pytest.fail(f'it ran: {call}'))
    given = {} if name == 'list_scripts' else {'path': str(root / 'trend.rts')}
    response = server.handle_tool_call(name, {**given, **args})
    assert not response['success'] and told in response['error'] and response['error_category'] == 'ValidationError'
    assert response['diagnostic']['state_changed'] is False


@pytest.mark.parametrize('name, args', [
    ('validate_portfolio', {'portfolio_json': '{}'}), ('probe_signals', {'portfolio_json': '{}'}),
    ('audit_realtest_script', {'path': 'trend.rts'}), ('list_datasets', {'limit': 2, 'offset': 4}), ('list_scripts', None),
])
def test_the_older_argument_names_still_work(server, monkeypatch, name, args):
    monkeypatch.setattr(server, '_dispatch', lambda tool, given: {'given': given})
    assert server.handle_tool_call(name, args)['result']['given'] == args


def test_a_data_source_file_outside_the_roots_is_refused_and_providers_pass(server, tmp_path_factory, monkeypatch):
    outside = tmp_path_factory.mktemp('private') / 'bars.csv'
    outside.write_text('date,symbol,close\n')
    seen = []
    monkeypatch.setattr(server.session, 'start_run', lambda **given: seen.append(given['data_source']) or 'r')
    request = {'portfolio_name': 'p', 'start_date': '2020-01-01', 'end_date': '2021-01-01'}
    refused = server.handle_tool_call('start_run', {**request, 'data_source': str(outside)})
    assert not refused['success'] and 'outside configured roots' in refused['error'] and seen == []
    call(server, 'start_run', **request, data_source='yahoo:SPY,BRK-B')
    assert seen == ['yahoo:SPY,BRK-B']


@pytest.mark.parametrize('options', [
    {'tf_data': {'1h': '{file}'}}, {'tf_data': {'1h': '{folder}'}}, {'learn_export_path': '{folder}/new.txt'},
    {'data_definitions': {'X': {'value_file': '../elsewhere/x.txt'}}}])
def test_files_named_in_engine_options_or_a_portfolio_must_be_inside_the_roots(server, root, tmp_path_factory,
                                                                               monkeypatch, options):
    folder = tmp_path_factory.mktemp('private')
    outside, inside = ({**json.loads(json.dumps(options).replace('{file}', f'{place}/hourly.csv')
                                     .replace('{folder}', str(place)))} for place in (folder, root))
    ran = []
    monkeypatch.setattr(server.session, 'start_run', lambda **given: ran.append(given) or 'r')
    request = {'portfolio_name': 'p', 'data_source': 'yahoo:SPY', 'start_date': '2020-01-01', 'end_date': '2021-01-01'}
    config = {'name': 'p', 'strategies': [{'name': 'A', 'entry_setup': 'C > O / 2'}]}

    def refused(**extra):
        answer = server.handle_tool_call('start_run', {**request, **extra})
        return not answer['success'] and 'outside configured roots' in answer['error']

    assert refused(engine_options=outside)
    assert refused(portfolio_config_json=json.dumps({**config, 'engine_options': outside}))
    assert refused(data_source=None, portfolio_config_json=json.dumps({**config, 'data_source': f'{folder}/bars.csv'}))
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    monkeypatch.setattr(server.session, 'get_portfolio',
                        lambda name: PortfolioConfig.from_dict({**config, 'engine_options': outside}))
    assert refused() and ran == []
    monkeypatch.setattr(server.session, 'get_portfolio', lambda name: None)
    if 'data_definitions' not in options:
        call(server, 'start_run', **request, engine_options={**inside, 'timeframe': '1d', 'tf_data2': 'flexdata'})
        assert len(ran) == 1


def test_a_data_override_inside_the_roots_or_from_a_provider_is_passed_on(root):
    from photontest_mcp.script_tools import data_override
    inside, roots = str(root / 'bars.csv'), [str(root)]
    assert data_override(inside, roots) == inside
    assert data_override(json.dumps({'kind': 'csv', 'path': inside}), roots) == {'kind': 'csv', 'path': inside}
    for provider in ('yahoo:SPY', {'kind': 'flexdata', 'universe': 'sp500'}, None):
        assert data_override(provider, roots) == provider


def test_what_python_cleans_up_during_a_run_is_no_warning_of_the_script(server, root, monkeypatch):
    """Python reports a database that something else left open whenever its collector runs, also in the middle of a run."""
    import warnings

    from photontest import realtest_execution

    run = realtest_execution.run_rts

    def cleaned_up(*args, **kwargs):
        warnings.warn('unclosed database in <sqlite3.Connection object>', ResourceWarning, stacklevel=1)
        warnings.warn('a warning about the data', UserWarning, stacklevel=1)
        return run(*args, **kwargs)

    monkeypatch.setattr(realtest_execution, 'run_rts', cleaned_up)
    script = root / 'clean.rts'
    script.write_text('Settings:\n    DataFile: bars.csv\n    BarSize: Daily\nScan:\n    Last: C\n')
    warned = call(server, 'run_rts_script', path=str(script), mode='scan')['warnings']
    assert 'a warning about the data' in warned and not [text for text in warned if 'unclosed' in text]


@pytest.mark.parametrize('mode', ['scan', 'optimize', 'test'])
def test_the_answer_is_the_same_with_and_without_desk(server, root, tmp_path, monkeypatch, mode):
    """Notes, warnings, prices, engine, ranked tests and the first matches of a scan: one place builds them."""
    from photontest.app_services.worker.worker_main import run_rts_workload

    script = root / 'both.rts'
    script.write_text("""Settings:
    DataFile: bars.csv
    BarSize: Daily
Parameters:
    Len: 3, 5
Strategy: A
    Side: Long
    EntrySetup: C > MA(C, Len) and EndOfMonth
    ExitRule: BarsHeld > 3
Scan:
    Last: C
    MonthEnd: EndOfMonth
""")
    monkeypatch.setattr(DeskBridge, 'discover', lambda: None)
    here = call(server, 'run_rts_script', path=str(script), mode=mode)

    request = {'kind': f'rts_{mode}', 'origin_path': str(script), 'source_text': script.read_text()}
    (tmp_path / 'spec.json').write_text(json.dumps(request))
    run_rts_workload(str(tmp_path / 'spec.json'), str(tmp_path))
    stored = {'id': 'r1', 'session_id': 's1', 'status': 'completed', 'metrics': {},
              'rts': json.loads((tmp_path / 'rts.json').read_text())}
    bridge = DeskBridge.__new__(DeskBridge)
    monkeypatch.setattr(bridge, 'request', lambda method, path, body=None: stored, raising=False)
    monkeypatch.setattr(bridge, 'run_link', lambda run: 'link', raising=False)
    monkeypatch.setattr(DeskBridge, 'discover', lambda: bridge)
    desk = call(server, 'run_rts_script', path=str(script), mode=mode, wait=True)
    here['notes'] = [note for note in here['notes'] if 'counts the tests' not in note]  # said once per computer
    for key in ('core_path', 'core_fallback', 'data_used', 'warnings', 'warnings_total', 'notes'):
        assert desk[key] == here[key], key
    assert any('Calendar' in note for note in desk['notes'])  # month ends without a Calendar
    assert desk.get('optimize') == here.get('optimize') and (mode != 'optimize' or desk['optimize']['top'])
    assert call(server, 'get_rts_run', run_id='r1', part='status')['notes'] == here['notes']
    if mode == 'scan':
        assert desk['scan'] == here['scan'] and len(here['scan']['rows']) == 50 < here['scan']['total']
        assert set(here['scan']['rows'][0]) == {'Date', 'Symbol', 'Last', 'MonthEnd'} and 'SaveScanAs' in here['scan']['note']


@pytest.mark.parametrize('symbol, currency', [('AAA', None), ('ES=F', None), ('AAA', 'EUR')])
def test_a_portfolio_runs_on_the_users_own_stock_file(server, root, symbol, currency):
    """Plain stocks need no facts written by hand; a future and an account in another currency still ask for them."""
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

    path = root / 'own.csv'
    path.write_text((root / 'bars.csv').read_text().replace('AAA', symbol))
    book = PortfolioConfig(name='Own file', data_source=str(path), start_date='2020-01-01', end_date='2021-06-30',
                           engine_options={'currency': currency} if currency else {},
                           strategies=[StrategyConfig(name='S', entry_setup='C > ma_20', exit_rule='C < ma_20', quantity=.2)])
    run = server.handle_tool_call('run_backtest', {'portfolio_name': 'Own file', 'portfolio_config_json': book.to_json(),
                                                   'data_source': str(path), 'start_date': '2020-01-01', 'end_date': '2021-06-30'})['result']
    if symbol == 'AAA' and not currency:
        assert run['status'] == 'completed' and run['metrics']['Trades'] > 0
    else:
        assert run['status'] == 'failed' and 'instrument_metadata_by_symbol' in run['error'] and 'Only plain stocks run without' in run['error']
