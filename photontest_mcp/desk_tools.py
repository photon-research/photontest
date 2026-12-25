"""MCP tools that see and steer the open Desk windows (plan 5.2), through the Desk bridge."""
from urllib.error import HTTPError

from photontest_mcp.desk_bridge import DeskBridge, refusal
from photontest_mcp.script_tools import script_path

DEFINITIONS = [
    {'name': 'gui_state',
     'description': 'What the owner sees in Desk now: open script path, cursor line/col, selected text '
                    '(at most 2 KB), open run id, results tab and period.',
     'parameters': {'type': 'object', 'properties': {}}},
    {'name': 'open_in_desk',
     'description': 'Show the owner a script (optionally at a line), a run, or a results tab of a run in '
                    'the open Desk windows. Windows with "Follow the agent" off show a prompt instead.',
     'parameters': {'type': 'object', 'properties': {
         'path': {'type': 'string', 'description': 'An .rts script inside the configured data roots'},
         'line': {'type': 'integer', 'minimum': 1}, 'col': {'type': 'integer', 'minimum': 1},
         'run_id': {'type': 'string'},
         'tab': {'type': 'string', 'description': 'Results tab or view: overview, trades, refused, strategies, symbols, breakdown, '
                                                  'correlation, rebalance (weights), alone, periods (years, months, falls), exposure, '
                                                  'robustness, signal, sweep, analysis (Monte Carlo) and walkforward (portfolios), runs, journal'}}}},
    {'name': 'view_run',
     'description': "A PNG of a completed run's charts (equity and drawdown), drawn by an open Desk window. "
                    'Returns the PNG path. Needs Desk open in a browser.',
     'parameters': {'type': 'object', 'properties': {
         'run_id': {'type': 'string'},
         'timeout_s': {'type': 'number', 'minimum': 1, 'maximum': 120, 'default': 30}},
         'required': ['run_id']}},
]


def desk_tool(name, args, roots):
    bridge = DeskBridge.discover()
    if bridge is None:
        raise ConnectionError('Desk is not running; start it (python -m scripts.photondesk_dev) and open it in a browser')
    try:
        if name == 'gui_state':
            return bridge.request('GET', '/api/agent/gui_state')
        if name == 'open_in_desk':
            body = {key: args[key] for key in ('line', 'col', 'run_id', 'tab') if args.get(key) is not None}
            if args.get('path'):
                body['path'] = str(script_path(args['path'], roots))
            answer = bridge.request('POST', '/api/agent/open', body)
            if answer['windows'] == 0:
                answer['message'] = 'No Desk window is open; the owner sees it the next time Desk opens a link'
            if answer.get('run_id'):
                answer['desk_url'] = bridge.run_link({'session_id': answer['session_id'], 'id': answer['run_id']})
            return answer
        if name == 'view_run':
            timeout_s = float(args.get('timeout_s', 30))
            if not 1 <= timeout_s <= 120:
                raise ValueError('timeout_s must be between 1 and 120')
            return bridge.request('POST', '/api/agent/view_run',
                                  {'run_id': str(args['run_id']), 'timeout_s': timeout_s}, timeout=timeout_s + 10)
    except HTTPError as exc:
        raise refusal(name, exc) from exc
    raise ValueError(f'Unknown tool: {name}')
