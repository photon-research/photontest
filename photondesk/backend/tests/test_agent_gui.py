"""Agents see and steer Desk: gui_state, open, view_run (plan 5.2), over HTTP and MCP."""
import asyncio
import base64
import json
import os
from pathlib import Path

import pytest
from httpx import AsyncClient, ASGITransport

import photondesk.main as main_module
from photondesk.db import init_db, get_connection
from photondesk.routes import agent_gui
from photondesk.security import LocalCapabilityMiddleware
from photondesk.services.run_manager import RUN_ANNOUNCE_CHANNEL, subscribe_run, unsubscribe_run
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photondesk.models import SessionCreate
from photontest.app_services.services.data_catalog import DataCatalog
from photontest_mcp.server import PhotonTestMCPServer

PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32


@pytest.fixture
async def desk(tmp_path, monkeypatch):
    db = tmp_path / 'desk.db'
    init_db(db)
    conn = get_connection(db)
    monkeypatch.setattr(main_module, '_session_store', SessionStore(conn))
    monkeypatch.setattr(main_module, '_run_store', RunStore(conn))
    monkeypatch.setattr(agent_gui, '_gui_state', None)
    monkeypatch.setattr('photondesk.config.DATA_DIR', tmp_path / 'data')
    protected = LocalCapabilityMiddleware(main_module.app, capability='test-capability',
        allowed_hosts={'testserver'}, allowed_origins={'http://testserver'})
    async with AsyncClient(transport=ASGITransport(app=protected), base_url='http://testserver') as client:
        client.headers.update({'x-photondesk-capability': 'test-capability', 'origin': 'http://testserver'})
        yield client
    conn.close()


@pytest.fixture
async def window():
    """One open Desk window listening on /ws/events."""
    queue = subscribe_run(RUN_ANNOUNCE_CHANNEL)
    yield queue
    unsubscribe_run(RUN_ANNOUNCE_CHANNEL, queue)


def completed_run():
    session = main_module._session_store.create(SessionCreate(name='S', source_format='rts', source_text='x'))
    run = main_module._run_store.create_run(session.id, None, None)
    main_module._run_store.complete_run(run.id, {}, {'dates': [], 'curves': {}}, [], 1)
    return run


async def next_event(queue, kind):
    while True:
        event = await asyncio.wait_for(queue.get(), timeout=5)
        if event.get('type') == kind:
            return event


async def test_every_route_needs_the_launch_capability(desk):
    no_cap = {'x-photondesk-capability': ''}
    assert (await desk.get('/api/agent/gui_state', headers=no_cap)).status_code == 403
    assert (await desk.post('/api/agent/gui_state', json={}, headers=no_cap)).status_code == 403
    assert (await desk.post('/api/agent/open', json={'run_id': 'x'}, headers=no_cap)).status_code == 403
    assert (await desk.post('/api/agent/view_run', json={'run_id': 'x'}, headers=no_cap)).status_code == 403
    assert (await desk.post('/api/agent/snapshots/x', json={'png_base64': ''}, headers=no_cap)).status_code == 403
    assert (await desk.get('/api/agent/connect', headers=no_cap)).status_code == 403


async def test_gui_state_keeps_the_latest_and_caps_the_selection(desk):
    assert (await desk.get('/api/agent/gui_state')).json() == {'state': None, 'windows': 0}
    state = {'session_id': 's1', 'path': '/x/a.rts', 'line': 3, 'col': 5, 'selection': 'é' * 1024,
             'run_id': 'r1', 'tab': 'trades', 'period': '1y'}
    assert (await desk.post('/api/agent/gui_state', json=state)).status_code == 200
    latest = (await desk.get('/api/agent/gui_state')).json()['state']
    assert {k: latest[k] for k in state} == state and latest['updated_at']
    # 1025 two-byte characters are over 2 KB; unknown fields (say, the whole file) are refused.
    assert (await desk.post('/api/agent/gui_state', json={'selection': 'é' * 1025})).status_code == 422
    assert (await desk.post('/api/agent/gui_state', json={'source_text': 'x'})).status_code == 422
    assert (await desk.get('/api/agent/gui_state')).json()['state']['selection'] == 'é' * 1024


async def test_open_a_script_line_reuses_its_portfolio(desk, window, tmp_path):
    script = tmp_path / 'trend.rts'
    script.write_text('Strategy: A\n    Side: Long\n')
    answer = (await desk.post('/api/agent/open', json={'path': str(script), 'line': 2})).json()
    event = await next_event(window, 'agent_open')
    assert answer['windows'] == 1 and event['session_id'] == answer['session_id']
    assert event['line'] == 2 and event['name'] == 'trend' and event['run_id'] is None
    again = (await desk.post('/api/agent/open', json={'path': str(script), 'line': 1})).json()
    assert again['session_id'] == answer['session_id']
    for body in [{}, {'path': str(tmp_path / 'a.txt')}, {'run_id': 'r', 'tab': 'Bad Tab'}, {'run_id': 'r', 'col': 2}]:
        assert (await desk.post('/api/agent/open', json=body)).status_code == 422
    assert (await desk.post('/api/agent/open', json={'run_id': 'missing'})).status_code == 404


async def test_open_a_run_tab(desk, window):
    run = completed_run()
    answer = (await desk.post('/api/agent/open', json={'run_id': run.id, 'tab': 'trades'})).json()
    event = await next_event(window, 'agent_open')
    assert event['run_id'] == run.id and event['tab'] == 'trades' and event['session_id'] == run.session_id
    assert answer['windows'] == 1


async def test_view_run_without_a_window_says_so(desk):
    run = completed_run()
    response = await desk.post('/api/agent/view_run', json={'run_id': run.id})
    assert response.status_code == 409 and 'No Desk window is open' in response.json()['detail']


async def test_view_run_saves_the_png_a_window_uploads(desk, window, tmp_path):
    run = completed_run()

    async def browser():
        event = await next_event(window, 'agent_snapshot_request')
        assert event['run_id'] == run.id and event['session_id'] == run.session_id
        bad = await desk.post(f"/api/agent/snapshots/{event['request_id']}", json={'png_base64': base64.b64encode(b'GIF89a').decode()})
        assert bad.status_code == 400
        ok = await desk.post(f"/api/agent/snapshots/{event['request_id']}", json={'png_base64': base64.b64encode(PNG).decode()})
        assert ok.status_code == 200
        return event['request_id']

    uploader = asyncio.create_task(browser())
    answer = (await desk.post('/api/agent/view_run', json={'run_id': run.id, 'timeout_s': 5})).json()
    request_id = await uploader
    assert Path(answer['png_path']) == tmp_path / 'data' / 'agent_snapshots' / f'{run.id}.png'
    assert Path(answer['png_path']).read_bytes() == PNG
    # Answered once: a second window's late upload is refused.
    late = await desk.post(f'/api/agent/snapshots/{request_id}', json={'png_base64': base64.b64encode(PNG).decode()})
    assert late.status_code == 404


async def test_view_run_times_out_when_no_window_answers(desk, window):
    run = completed_run()
    response = await desk.post('/api/agent/view_run', json={'run_id': run.id, 'timeout_s': 0.2})
    assert response.status_code == 504


async def test_connect_names_this_install(desk, monkeypatch):
    from types import SimpleNamespace
    from photondesk.routes import library
    roots = [{'path': '/mine', 'builtin': False, 'accessible': True},
             {'path': '/examples', 'builtin': True, 'accessible': True},
             {'path': '/gone', 'builtin': False, 'accessible': False}]
    monkeypatch.setattr(library, '_service', SimpleNamespace(list_roots=lambda: roots))
    info = (await desk.get('/api/agent/connect')).json()
    assert info['command'][1:] == ['-m', 'photontest_mcp'] and os.path.exists(info['command'][0])
    assert info['data_roots'] == ['/mine']


async def test_an_agent_reads_gui_state_opens_a_line_and_gets_a_png(desk, window, tmp_path, monkeypatch):
    """The MCP tools through the real bridge discovery, headers and Desk API."""
    from photontest_mcp import desk_bridge
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    script = scripts / 'trend.rts'
    script.write_text('Strategy: A\n    Side: Long\n')
    runtime = tmp_path / 'runtime.json'
    runtime.write_text(json.dumps({'url': 'http://127.0.0.1:3200', 'port': 3200,
        'capability': 'test-capability', 'pid': os.getpid(), 'origin': 'http://testserver'}))
    monkeypatch.setattr(desk_bridge, 'runtime_path', lambda: runtime)
    loop = asyncio.get_running_loop()

    def request(self, method, path, payload=None, timeout=10):
        response = asyncio.run_coroutine_threadsafe(
            desk.request(method, path, json=payload, headers=self.headers), loop).result(timeout=timeout + 5)
        response.raise_for_status()
        return response.json()
    monkeypatch.setattr(desk_bridge.DeskBridge, 'request', request)
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(tmp_path)])

    async def call(name, **args):
        response = await asyncio.to_thread(server.handle_tool_call, name, args)
        assert response['success'], response
        return response['result']

    await desk.post('/api/agent/gui_state', json={'path': str(script), 'line': 2, 'col': 4, 'selection': 'Long'})
    seen = await call('gui_state')
    assert seen['state']['path'] == str(script) and seen['state']['selection'] == 'Long'

    opened = await call('open_in_desk', path=str(script), line=2)
    assert (await next_event(window, 'agent_open'))['line'] == 2 and opened['windows'] == 1

    run = completed_run()

    async def browser():
        event = await next_event(window, 'agent_snapshot_request')
        await desk.post(f"/api/agent/snapshots/{event['request_id']}", json={'png_base64': base64.b64encode(PNG).decode()})
    uploader = asyncio.create_task(browser())
    picture = await call('view_run', run_id=run.id, timeout_s=5)
    await uploader
    assert Path(picture['png_path']).read_bytes() == PNG

    # Scripts outside the data roots are refused before Desk is asked.
    outside = await asyncio.to_thread(server.handle_tool_call, 'open_in_desk', {'path': '/etc/x.rts'})
    assert not outside['success']
    # read_only agents may look but not open.
    reader = PhotonTestMCPServer(permissions='read_only')
    names = {tool['name'] for tool in reader.get_tool_definitions()}
    assert {'gui_state', 'view_run'} <= names and 'open_in_desk' not in names
