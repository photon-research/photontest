from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.realtest_vbox import BridgeError, Guest, relative_file, run_bundle, validate_bundle


@pytest.fixture
def args(tmp_path):
    bundle = tmp_path / 'input'
    bundle.mkdir()
    (bundle / 'probe.rts').write_text('Strategy: test\n')
    return Namespace(bundle=bundle, script='probe.rts', expect=['results/trades.csv'],
                     output=tmp_path / 'output', executable=r'C:\RealTest\RealTest.exe',
                     expected_version='2.0.99.22', timeout=10)


class FakeGuest:
    def __init__(self, version='2.0.99.22', running=None, missing_export=False, native_status='commands_completed'):
        self.version = version
        self.running = running or []
        self.missing_export = missing_export
        self.native_status = native_status
        self.calls = []

    def powershell(self, source, timeout=30):
        self.calls.append(source)
        if 'guest_access=' in source:
            return {'exists': True, 'version': self.version, 'running': self.running}
        if 'New-Item -ItemType Directory' in source:
            return {'directory': r'C:\Temp\fresh-job'}
        return {'status': self.native_status, 'steps': [{'mode': 'test', 'batchlog': 'native output'}]}

    def command(self, operation, *values):
        self.calls.append((operation, values))
        if operation == 'copyfrom':
            if self.missing_export:
                raise BridgeError('Export absent')
            Path(values[-1]).write_text('Symbol,Price\nAAA,10\n')
        return ''


@pytest.mark.parametrize('bad', ['../private.rts', '/tmp/a', r'C:\data\x.csv', 'C:x.csv', 'a/../b', '*.csv'])
def test_export_paths_cannot_escape_or_expand(bad):
    with pytest.raises(BridgeError):
        relative_file(bad)


def test_stale_exports_are_rejected_before_guest_access(args):
    (args.bundle / 'results').mkdir()
    (args.bundle / 'results' / 'TRADES.CSV').write_text('stale')
    guest = FakeGuest()
    with pytest.raises(BridgeError, match='already exist'):
        run_bundle(guest, args)
    assert guest.calls == []


def test_windows_filename_collision_is_not_silently_overwritten(args):
    (args.bundle / 'INPUT.csv').touch()
    (args.bundle / 'input.csv').touch()
    with pytest.raises(BridgeError, match='collide'):
        validate_bundle(args.bundle, args.script, args.expect)


@pytest.mark.parametrize('guest,match', [(FakeGuest(version='2.0.32'), 'version mismatch'),
                                       (FakeGuest(running=[{'Id': 123}]), 'already running')])
def test_wrong_version_or_existing_session_does_not_stage_or_run(args, guest, match):
    with pytest.raises(BridgeError, match=match):
        run_bundle(guest, args)
    assert len(guest.calls) == 1
    assert not args.output.exists()


def test_collects_exact_fresh_exports_and_logs_without_claiming_parity(args):
    result = run_bundle(FakeGuest(), args)
    assert result['status'] == 'outputs_collected'
    assert (args.output / 'results/trades.csv').read_text().endswith('AAA,10\n')
    record = json.loads((args.output / 'native-run.json').read_text())
    assert record['steps'][0]['batchlog'] == 'native output'
    assert 'semantic success' in record['verification']


@pytest.mark.parametrize('guest,status', [(FakeGuest(missing_export=True), 'bridge_error'),
                                         (FakeGuest(native_status='native_error'), 'native_error'),
                                         (FakeGuest(native_status='timeout'), 'timeout')])
def test_failed_run_or_missing_export_never_reports_success(args, guest, status):
    result = run_bundle(guest, args)
    assert result['status'] == status
    assert (args.output / 'native-run.json').exists()
    if status != 'bridge_error':
        assert not any(isinstance(c, tuple) and c[0] == 'copyfrom' for c in guest.calls)


def test_login_failure_uses_password_file_without_retry_or_disclosure(tmp_path, monkeypatch):
    password = tmp_path / 'passwd'
    password.write_text('not-for-logs')
    calls = []
    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1, stdout='', stderr='The specified user was not able to logon on guest')
    monkeypatch.setattr('tools.realtest_vbox.subprocess.run', fake_run)
    with pytest.raises(BridgeError, match='saved guest login') as error:
        Guest('vm', 'user', password).powershell('@{ok=1}|ConvertTo-Json')
    assert len(calls) == 1
    assert '--passwordfile' in calls[0] and '--password' not in calls[0]
    assert 'not-for-logs' not in str(calls) + str(error.value)
