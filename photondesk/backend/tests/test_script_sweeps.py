"""Real RTS jobs over Desk's existing persistence, events and MCP bridge."""
import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main
from photondesk.db import init_db, get_connection
from photondesk.models import SessionCreate
from photondesk.security import LocalCapabilityMiddleware
from photondesk.services.run_manager import RunManager
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photondesk.services.sweep_service import SweepService, subscribe_sweep, unsubscribe_sweep
from photondesk.services.sweep_store import SweepStore
from photondesk.services.task_supervisor import TaskSupervisor
from photontest.app_services.services.data_catalog import DataCatalog
from photontest_mcp.server import PhotonTestMCPServer

SCRIPT = '''Settings:
    StartDate: 2025-01-06
    EndDate: Latest
Strategy: Hold
    Side: Long
    Quantity: 10
    QtyType: Shares
    EntrySetup: BarNum = 1
    ExitRule: 0
'''
BARS = '''Date,Symbol,Open,High,Low,Close,Volume
2025-01-06,AAA,100,102,99,101,10000
2025-01-07,AAA,102,104,101,103,10000
2025-01-08,AAA,104,106,103,105,10000
2025-01-09,AAA,106,108,105,107,10000
2025-01-10,AAA,108,110,107,109,10000
'''


@pytest.fixture
async def desk(tmp_path, monkeypatch):
    path = tmp_path / 'case.rts'
    path.write_text(SCRIPT)
    (tmp_path / 'bars.csv').write_text(BARS)
    monkeypatch.setenv('PHOTONTEST_TRIAL_REGISTRY_PATH', str(tmp_path / 'trials.db'))
    init_db(tmp_path / 'desk.db')
    conn = get_connection(tmp_path / 'desk.db')
    for name, value in {'_session_store': SessionStore(conn), '_run_store': RunStore(conn),
                         '_sweep_store': SweepStore(conn), '_task_supervisor': TaskSupervisor()}.items():
        monkeypatch.setattr(main, name, value)
    monkeypatch.setattr(main, '_run_manager', RunManager(main._run_store))
    monkeypatch.setattr(main, '_sweep_service', SweepService(main._sweep_store, main._run_store, main._run_manager))
    session = main._session_store.create(SessionCreate(source_format='rts', source_text=SCRIPT, origin_path=str(path)))
    protected = LocalCapabilityMiddleware(main.app, capability='test-cap',
        allowed_hosts={'testserver'}, allowed_origins={'http://testserver'})
    async with AsyncClient(transport=ASGITransport(app=protected), base_url='http://testserver',
            headers={'x-photondesk-capability': 'test-cap', 'Origin': 'http://testserver'}) as client:
        yield client, session.id, path
        await main._task_supervisor.shutdown()
    conn.close()


async def finished(client, session_id, sweep_id):
    for _ in range(6000):
        response = await client.get(f'/api/sessions/{session_id}/script-sweeps/{sweep_id}')
        assert response.status_code == 200, response.text
        result = response.json()
        if result['sweep']['status'] not in {'pending', 'running'}:
            return result
        await asyncio.sleep(.01)
    pytest.fail('script sweep did not finish')


async def test_api_fifty_random_variants_persist_and_stream(desk):
    client, sid, path = desk
    base = f'/api/sessions/{sid}'
    numbers = (await client.get(base + '/script-numbers')).json()['numbers']
    name = next(n['name'] for n in numbers if '.quantity@' in n['name'])
    response = await client.post(base + '/script-sweeps', json={'numbers': [name], 'mode': 'random',
        'n': 50, 'seed': 3, 'workers': 2, 'data': str(path.with_name('bars.csv'))})
    assert response.status_code == 201, response.text
    sweep_id = response.json()['id']
    queue = subscribe_sweep(sweep_id)
    try:
        result = await finished(client, sid, sweep_id)
        assert result['sweep']['status'] == 'completed', result
        assert result['sweep']['completed_runs'] == 50
        assert len(result['runs']) == 50
        assert result['analysis']['n_trials'] == 50
        assert len(result['analysis']['equity_fan']['percentiles']) == 5
        assert all(main._run_store.get_source(r['id'])['source_format'] == 'rts' for r in result['runs'])
        stored_ids = {row[0] for row in main._run_store._conn.execute('SELECT id FROM runs WHERE sweep_id = ?', (sweep_id,))}
        assert stored_ids == {r['id'] for r in result['runs']}
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        assert sum(e['type'] == 'run_completed' for e in events) == 50
        assert events[-1]['type'] == 'sweep_completed'
        assert result['sweep']['sweep_spec']['written'] == {name: 10.0}
        # Existing sweep detail and list also remain readable for these rows; the list names the kind.
        listed = (await client.get(base + '/sweeps')).json()
        assert [row['kind'] for row in listed if row['id'] == sweep_id] == ['script']
        assert (await client.get(base + '/sweeps/' + sweep_id)).status_code == 200
    finally:
        unsubscribe_sweep(sweep_id, queue)


async def test_alone_jobs_and_input_validation(desk):
    client, sid, path = desk
    base = f'/api/sessions/{sid}'
    assert (await client.post(base + '/script-sweeps', json={'workers': 5})).status_code == 422
    assert (await client.post(base + '/alone-runs', json={}, headers={'x-photondesk-capability': ''})).status_code == 403
    assert (await client.get('/api/sessions/missing/script-numbers')).status_code == 404
    response = await client.post(base + '/alone-runs', json={'data': str(path.with_name('bars.csv'))})
    assert response.status_code == 201, response.text
    result = await finished(client, sid, response.json()['id'])
    assert result['sweep']['status'] == 'completed', result
    assert len(result['analysis']['units']) == 2
    assert 'written' not in result['sweep']['sweep_spec']
    assert result['analysis']['missed_trades'] == []


async def test_mcp_fifty_via_desk(desk, monkeypatch):
    from photontest_mcp.desk_bridge import DeskBridge
    client, sid, path = desk
    loop = asyncio.get_running_loop()
    bridge = DeskBridge({'url': 'http://127.0.0.1:3200', 'capability': 'test-cap', 'origin': 'http://testserver'})
    def request(self, method, route, payload=None):
        response = asyncio.run_coroutine_threadsafe(client.request(method, route, json=payload, headers=self.headers), loop).result(timeout=30)
        response.raise_for_status()
        return response.json()
    monkeypatch.setattr(DeskBridge, 'discover', lambda: bridge)
    monkeypatch.setattr(DeskBridge, 'request', request)
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(path.parent)])
    async def call(name, **args):
        response = await asyncio.to_thread(server.handle_tool_call, name, args)
        assert response['success'], response
        return response['result']
    numbers = (await call('list_numbers', session_id=sid))['numbers']
    name = next(n['name'] for n in numbers if '.quantity@' in n['name'])
    result = await call('sweep_script', session_id=sid, numbers=[name], mode='random', n=50,
                        seed=19, workers=1, data=str(path.with_name('bars.csv')))
    assert result['desk_running'] and result['status'] == 'completed', result
    # MCP pages variant rows (default 50 per page); every row carries its Desk child run.
    page = result['analysis']['variants']
    assert page['total'] == 50 and len(page['rows']) == 50 and page['next_offset'] is None
    assert all(row['run_id'] for row in page['rows'])
    alone = await call('alone_runs', session_id=sid, data=str(path.with_name('bars.csv')))
    assert alone['status'] == 'completed'


async def test_mcp_in_process_and_permissions(desk, monkeypatch):
    from photontest_mcp.desk_bridge import DeskBridge
    _, _, path = desk
    monkeypatch.setattr(DeskBridge, 'discover', lambda: None)
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(path.parent)])
    numbers = server.handle_tool_call('list_numbers', {'path': str(path)})
    assert numbers['success'], numbers
    name = next(n['name'] for n in numbers['result']['numbers'] if '.quantity@' in n['name'])
    result = await asyncio.to_thread(server.handle_tool_call, 'sweep_script', {'path': str(path), 'numbers': [name],
        'mode': 'list', 'values': [10, 11], 'data': str(path.with_name('bars.csv'))})
    assert result['success'], result
    assert not result['result']['desk_running']
    read_only = PhotonTestMCPServer(permissions='read_only')
    assert not read_only.handle_tool_call('sweep_script', {'path': str(path)})['success']


async def test_saved_full_book_matches_dates_and_w4a_refusal_rows(desk):
    from photontest.rts_variants import run_variant
    client, _, path = desk
    block = SCRIPT[SCRIPT.index('Strategy:'):]
    text = SCRIPT + block.replace('Hold', 'Second') + block.replace('Hold', 'Third') + 'Combined:\n    MaxSameSym: 1\n'
    session = main._session_store.create(SessionCreate(source_format='rts', source_text=text, origin_path=str(path)))
    full = await asyncio.to_thread(run_variant, {'variant_id': 'full', 'path': str(path), 'execution_text': text,
                                                 'data': str(path.with_name('bars.csv'))})
    assert full['status'] == 'completed', full
    stored = main._run_store.create_run(session.id, None, None,
        source={'source_text': text, 'source_format': 'rts', 'source_kind': 'session'}, kind='rts_test')
    trades = [{**t, 'entry_date': t['entry_date_idx'], 'exit_date': t['exit_date_idx']} for t in full['trades']]
    main._run_store.complete_run(stored.id, full['metrics'],
        {'dates': full['equity']['dates'], 'curves': {'Combined': full['equity']['values']}}, trades, 1,
        rts={'data_used': full['data_used']},
        strategy_data={'refused_entries': [{'date': full['trades'][0]['entry_date'], 'strategy': 'Second', 'symbol': 'AAA',
            'reason_code': 7, 'cap_name': 'max_same_symbol', 'cap_owner': 'Combined'}]})
    base = f'/api/sessions/{session.id}'
    response = await client.post(base + '/alone-runs', json={'portfolio_run_id': stored.id,
                                'data': str(path.with_name('bars.csv'))})
    assert response.status_code == 201, response.text
    result = await finished(client, session.id, response.json()['id'])
    assert result['sweep']['status'] == 'completed', result
    missed = result['analysis']['missed_trades']
    assert all(t['strategy'] != 'Hold' for t in missed)
    assert any(t['strategy'] == 'Second' and t['reason'] == 'max_same_symbol' and t['reason_code'] == 7 and
               t['cap_owner'] == 'Combined' for t in missed)
    assert any(t['strategy'] == 'Third' and t['reason'] == 'earlier trades differed' for t in missed)


@pytest.mark.parametrize('budget', ['_max_result_bytes', '_max_database_bytes'])
async def test_script_jobs_enforce_shared_run_manager_budgets(desk, monkeypatch, budget):
    client, sid, path = desk
    manager = main._sweep_service._run_manager
    monkeypatch.setattr(main, '_run_manager', manager)
    monkeypatch.setattr(manager, budget, 1)
    # Exercise real persistence limits without compiling an engine for this check.
    from photontest.app_services.domain.models import ResultModel
    def row(job, *, _loaded_data=None):
        model = ResultModel(run_id='trial', portfolio_metrics={'Sharpe': 1}, strategy_metrics=[],
                            equity_curves={'Combined': [100000, 100001]},
                            equity_dates=['2025-01-06', '2025-01-07'], drawdowns={}, trades=[])
        return dict(variant_id=job['variant_id'], unit=job['unit'], status='completed',
                    metrics=model.portfolio_metrics, equity={'dates': model.equity_dates, 'values': [100000, 100001]},
                    trades=[], duration_ms=1, result_model=model.to_dict(), data_used={}, resolved_source_sha256='source')
    monkeypatch.setattr('photontest.rts_variants.run_variant', row)
    response = await client.post(f'/api/sessions/{sid}/alone-runs', json={'data': str(path.with_name('bars.csv'))})
    assert response.status_code == 201, response.text
    result = await finished(client, sid, response.json()['id'])
    assert result['sweep']['status'] == 'failed'
    assert result['runs'] and all(r['status'] == 'failed' for r in result['runs'])
    assert all('[PHOTONDESK_RUN_LIMIT]' in r['error_message'] for r in result['runs'])


async def test_alone_refusals_persist_once_and_reuse_requires_matching_inputs(desk):
    import json
    from photondesk.models import SessionUpdate
    client, sid, path = desk
    include = path.with_name('rules.rts')
    include.write_text('Library:\n    size: 10\n')
    text = 'Include: rules.rts\n' + (SCRIPT + SCRIPT[SCRIPT.index('Strategy:'):].replace('Hold', 'Second')).replace('Quantity: 10', 'Quantity: size') + 'Combined:\n    MaxSameSym: 1\n'
    main._session_store.update(sid, SessionUpdate(source_text=text))
    base = f'/api/sessions/{sid}'
    async def run(**kwargs):
        response = await client.post(base + '/alone-runs', json={'data': str(path.with_name('bars.csv')), **kwargs})
        assert response.status_code == 201, response.text
        return await finished(client, sid, response.json()['id'])
    result = await run()
    assert result['sweep']['status'] == 'completed', result
    portfolio = next(r for r in result['runs'] if main._run_store.get(r['id']).portfolio_config['unit']['kind'] == 'portfolio')
    payload = json.loads(main._run_store._conn.execute('SELECT result_data FROM runs WHERE id = ?', (portfolio['id'],)).fetchone()[0])
    assert payload['refused_entries']
    assert 'refused_entries' not in payload['rts']
    # Refusal rows stay in the child run; no analysis field carries them (a Rust fallback note may name the option).
    def keys(value):
        if isinstance(value, dict):
            return set(value) | {k for v in value.values() for k in keys(v)}
        return {k for v in value for k in keys(v)} if isinstance(value, list) else set()
    assert 'refused_entries' not in keys(result['analysis'])
    again = await run(portfolio_run_id=portfolio['id'])
    assert len(again['runs']) == len(result['runs']) - 1
    include.write_text('Library:\n    size: 11\n')
    changed = await run(portfolio_run_id=portfolio['id'])
    assert len(changed['runs']) == len(result['runs'])
    include.write_text('Library:\n    size: 10\n')
    other = path.with_name('other.csv')
    other.write_text(BARS.replace('109', '110'))
    changed_data = await run(portfolio_run_id=portfolio['id'], data=str(other))
    assert len(changed_data['runs']) == len(result['runs'])

    # Data changes at the same path also invalidate the old run's data_used.
    path.with_name('bars.csv').write_text(BARS.replace('109', '111'))
    changed_in_place = await run(portfolio_run_id=portfolio['id'])
    assert len(changed_in_place['runs']) == len(result['runs'])
    # A historical Include run without a saved resolved-source identity must rerun.
    path.with_name('bars.csv').write_text(BARS)
    from photontest.rts_variants import reusable_data_used
    payload['rts']['data_used'] = reusable_data_used(path, source_text=text, data=str(path.with_name('bars.csv')))
    payload['rts'].pop('resolved_source_sha256')
    main._run_store._conn.execute('UPDATE runs SET result_data = ? WHERE id = ?',
                                 (json.dumps(payload), portfolio['id']))
    main._run_store._conn.commit()
    legacy = await run(portfolio_run_id=portfolio['id'])
    assert len(legacy['runs']) == len(result['runs'])


@pytest.mark.parametrize('intraday', [False, True])
async def test_child_period_filters_use_persisted_canonical_axis(desk, intraday):
    import pandas as pd
    from photondesk.models import SessionUpdate
    from photondesk.services.run_stats import compute_window_metrics
    client, sid, path = desk
    dates = (list(pd.date_range('2024-12-23 10:00' if intraday else '2024-12-23', periods=7 if intraday else 5,
                                freq='h' if intraday else 'D')) +
             list(pd.date_range('2025-01-06 10:00' if intraday else '2025-01-06', periods=7 if intraday else 5,
                                freq='h' if intraday else 'D')))
    bars = ('Date,Time,Symbol,Open,High,Low,Close,Volume\n' if intraday else
            'Date,Symbol,Open,High,Low,Close,Volume\n') + ''.join(
        f"{date.strftime('%Y-%m-%d,%H:%M') if intraday else date.date().isoformat()},AAA,{100+i},{102+i},{99+i},{101+i},10000\n"
        for i, date in enumerate(dates))
    path.with_name('bars.csv').write_text(bars)
    text = SCRIPT.replace('2025-01-06', '2024-12-23').replace('BarNum = 1', '1').replace('ExitRule: 0', 'ExitRule: BarsHeld >= 1')
    if intraday:
        text = text.replace('Settings:', 'Settings:\n    BarSize: Hourly')
    main._session_store.update(sid, SessionUpdate(source_text=text))
    base = f'/api/sessions/{sid}'
    numbers = (await client.get(base + '/script-numbers')).json()['numbers']
    name = next(n['name'] for n in numbers if '.quantity@' in n['name'])
    data = {'kind': 'csv', 'path': str(path.with_name('bars.csv')), 'timeframe': '1h' if intraday else '1d'}
    response = await client.post(base + '/script-sweeps', json={'numbers': [name], 'values': [10], 'data': data})
    assert response.status_code == 201, response.text
    result = await finished(client, sid, response.json()['id'])
    assert result['sweep']['status'] == 'completed', result
    run = main._run_store.get(result['runs'][0]['id'])
    expected_axis = [date.isoformat() if intraday else date.date().isoformat() for date in dates]
    assert run.equity_series['dates'] == expected_axis
    assert len(run.equity_series['curves']['Combined']) == len(dates)
    if intraday:
        assert run.equity_series['is_intraday']
        assert len(run.equity_series['session_labels']) == len(dates)
    assert 'ProfitFactor' in run.metrics
    for start, end in [('2025-01-01', None), ('2024-12-23', '2024-12-25')]:
        expected = [t for t in run.trades if (not start or expected_axis[t['exit_date_idx']][:10] >= start)
                    and (not end or expected_axis[t['exit_date_idx']][:10] <= end)]
        assert len(expected) < len(run.trades)
        actual = compute_window_metrics(run, start=start, end=end)
        assert actual['metrics']['Trades'] == len(expected)


@pytest.mark.parametrize('primary_file', [False, True])
async def test_directory_inputs_without_file_identity_rerun_portfolio(desk, primary_file):
    import json
    from photondesk.models import SessionUpdate
    from photontest.rts_variants import reusable_data_used
    client, sid, path = desk
    folder = path.with_name('prices')
    folder.mkdir()
    csv = folder / 'AAA.csv'
    bars = BARS
    csv.write_text(bars)
    path.with_name('base.csv').write_text(bars)
    text = ('Import:\n    DataSource: CSV\n' + ('    CSVFile: base.csv\n' if primary_file else '') + '    DataPath: prices\n'
            '    CSVFields: Date,Symbol,Open,High,Low,Close,Volume\n    BarSize: Daily\n' +
            SCRIPT + SCRIPT[SCRIPT.index('Strategy:'):].replace('Hold', 'Second') +
            'Combined:\n    MaxSameSym: 1\n')
    main._session_store.update(sid, SessionUpdate(source_text=text))
    base = f'/api/sessions/{sid}'
    async def run(**kwargs):
        response = await client.post(base + '/alone-runs', json=kwargs)
        assert response.status_code == 201, response.text
        return await finished(client, sid, response.json()['id'])
    first = await run()
    assert first['sweep']['status'] == 'completed', [r['error_message'] for r in first['runs']]
    portfolio = next(r for r in first['runs'] if main._run_store.get(r['id']).portfolio_config['unit']['kind'] == 'portfolio')
    payload = json.loads(main._run_store._conn.execute('SELECT result_data FROM runs WHERE id = ?', (portfolio['id'],)).fetchone()[0])
    csv.write_text(bars.replace('109', '110'))
    # These public data_used fields cannot detect an edit within a directory.
    assert reusable_data_used(path, source_text=text) is None
    assert ('mtime' in payload['rts']['data_used']) == primary_file
    second = await run(portfolio_run_id=portfolio['id'])
    assert second['sweep']['status'] == 'completed', second
    assert len(second['runs']) == len(first['runs'])
    rerun = next(r for r in second['runs'] if main._run_store.get(r['id']).portfolio_config['unit']['kind'] == 'portfolio')
    assert main._run_store.get(rerun['id']).rts['data_used'] == payload['rts']['data_used']
