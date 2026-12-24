"""Discover the local Desk and use its existing capability-protected run store."""
import json
import os
from pathlib import Path
import time
from urllib.error import URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, build_opener, ProxyHandler

from photontest_mcp.script_tools import run_facts


def runtime_path():
    # MCP can also be installed without the optional Desk backend package.
    try:
        from photondesk.config import DATA_DIR
    except ImportError:
        DATA_DIR = Path(os.environ.get('PHOTONDESK_DATA_DIR', Path.home() / '.local/share/photondesk')).expanduser()
    return DATA_DIR / 'runtime.json'


def refusal(name, exc):
    """An HTTPError as Desk's own explanation ("No Desk window is open", "Run not found")."""
    try:
        detail = json.load(exc).get('detail')
    except (ValueError, AttributeError):
        detail = None
    return RuntimeError(f'Desk refused {name}: {detail or exc}')


class DeskBridge:
    def __init__(self, runtime):
        self.url = runtime['url'].rstrip('/')
        parsed = urlsplit(self.url)
        if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}:
            raise ValueError('Desk runtime URL must be loopback HTTP')
        if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
            raise ValueError('Invalid Desk runtime URL')
        # The browser origin: with the dev launcher the page is served by the
        # frontend server, not the backend port in `url`.
        self.origin = (runtime.get('origin') or self.url).rstrip('/')
        self.headers = {'x-photondesk-capability': runtime['capability'], 'Origin': self.origin}

    def run_link(self, run):
        """A Desk link that opens this run's portfolio on the run (the frontend reads session and run)."""
        return self.origin + '/?' + urlencode({'session': run['session_id'], 'run': run['id'], 'tab': 'overview'})

    def request(self, method, path, payload=None, timeout=10):
        headers = dict(self.headers)
        data = None
        if payload is not None:
            data = json.dumps(payload).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        request = Request(self.url + path, data=data, headers=headers, method=method)
        # Local capabilities never go to a configured HTTP proxy.
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            return json.load(response)

    @classmethod
    def discover(cls):
        try:
            runtime = json.loads(runtime_path().read_text(encoding='utf-8'))
            pid = runtime['pid']
            if not isinstance(pid, int) or pid <= 0:
                return None
            if os.name != 'nt':
                # Signal 0 only asks whether the process exists. On Windows os.kill(pid, 0) sends CTRL_C_EVENT
                # instead, so there the health request below is the whole check.
                os.kill(pid, 0)
            bridge = cls(runtime)
            if bridge.request('GET', '/api/health').get('status') == 'ok':
                return bridge
        except (OSError, ValueError, KeyError, TypeError, URLError):
            return None
        return None

    def get_run(self, run_id, part='status', wait_s=0):
        if part not in {'status', 'metrics', 'strategies', 'trades', 'equity'}:
            raise ValueError('part must be status, metrics, strategies, trades or equity')
        wait_s = float(wait_s)
        if not 0 <= wait_s <= 600:
            raise ValueError('wait_s must be between 0 and 600')
        deadline = time.monotonic() + wait_s
        while True:
            run = self.request('GET', '/api/rts/runs/' + quote(str(run_id), safe=''))
            if run['status'] not in {'pending', 'queued', 'running'} or time.monotonic() >= deadline:
                break
            time.sleep(min(.2, max(0, deadline - time.monotonic())))
        result = {'run_id': run['id'], 'session_id': run['session_id'], 'status': run['status'],
                  'error_message': run.get('error_message')}
        if part == 'strategies':
            answer = (self.request('GET', '/api/runs/' + quote(str(run_id), safe='') + '/strategy-metrics')
                      if run['status'] == 'completed' else {'strategies': None})
            result.update({key: answer[key] for key in ('strategies', 'percentages') if key in answer})
        elif part != 'status':
            key = 'equity_series' if part == 'equity' else part
            result[part] = run.get(key)
        if part in {'status', 'metrics'} and run.get('rts'):
            result.update(run_facts(run['rts']))
        return result
