"""Startup engine warm-up: runs `photontest warmup` once in the background."""

import sys
import time

import pytest

from photondesk.services import engine_warmup as module
from photondesk.services.engine_warmup import EngineWarmup


@pytest.fixture(autouse=True)
def _no_rust_core(monkeypatch):
    """The warm-up runs at the start only without the Rust core."""
    monkeypatch.setattr(module.importlib.util, "find_spec", lambda name: None)


def _wait(warmup: EngineWarmup, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while warmup.running and time.monotonic() < deadline:
        time.sleep(0.05)


def _fake_command(monkeypatch, code: str, check_code: str | None = None) -> list:
    """Replace the warm-up module run by `python -m` with tiny scripts.

    ``check_code`` runs for ``warmup --check`` (default: exit 1, "compiled 3"),
    ``code`` for the full warm-up."""
    calls = []
    real_popen = module.subprocess.Popen
    if check_code is None:
        check_code = "import sys; print('compiled 3 numba functions'); sys.exit(1)"

    def popen(command, **kwargs):
        calls.append(command)
        script = check_code if command[-1] == "--check" else code
        return real_popen([sys.executable, "-c", script], **kwargs)

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    return calls


def test_warmup_runs_photontest_warmup_with_the_backend_interpreter(monkeypatch):
    monkeypatch.setenv("PHOTONDESK_PREWARM", "1")
    calls = _fake_command(monkeypatch, "print('compiling'); print('checked: a new process loads everything')")
    warmup = EngineWarmup()
    warmup.start()
    assert warmup.snapshot()["state"] in ("running", "done")
    _wait(warmup)
    warmup_module = [sys.executable, "-m", "photontest.engine.core.warmup"]
    assert calls == [[*warmup_module, "--check"], warmup_module]  # the check compiled: full warm-up
    snap = warmup.snapshot()
    assert snap["state"] == "done"
    assert snap["detail"] == "checked: a new process loads everything"
    assert snap["seconds"] is not None


def test_a_warm_cache_needs_only_the_check(monkeypatch):
    monkeypatch.setenv("PHOTONDESK_PREWARM", "1")
    calls = _fake_command(monkeypatch, "raise SystemExit(9)",
                          check_code="print('compiled 0 numba functions, loaded 49 from the cache')")
    warmup = EngineWarmup()
    warmup.start()
    _wait(warmup)
    assert [c[-1] for c in calls] == ["--check"]
    assert warmup.snapshot()["state"] == "done"
    assert warmup.snapshot()["detail"] == "compiled 0 numba functions, loaded 49 from the cache"


def test_failed_warmup_is_reported_not_raised(monkeypatch):
    monkeypatch.setenv("PHOTONDESK_PREWARM", "1")
    _fake_command(monkeypatch, "import sys; print('cache failure: not writable'); sys.exit(1)")
    warmup = EngineWarmup()
    warmup.start()
    _wait(warmup)
    assert warmup.snapshot()["state"] == "failed"
    assert warmup.snapshot()["detail"] == "cache failure: not writable"


def test_warmup_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("PHOTONDESK_PREWARM", "0")
    calls = _fake_command(monkeypatch, "pass")
    warmup = EngineWarmup()
    warmup.start()
    assert warmup.snapshot()["state"] == "off"
    assert calls == []


def test_stop_kills_a_running_warmup(monkeypatch):
    monkeypatch.setenv("PHOTONDESK_PREWARM", "1")
    calls = _fake_command(monkeypatch, "pass", check_code="import time; time.sleep(60)")
    warmup = EngineWarmup()
    warmup.start()
    deadline = time.monotonic() + 5
    while warmup._proc is None and time.monotonic() < deadline:
        time.sleep(0.01)
    warmup.stop()
    _wait(warmup, timeout=10)
    assert warmup.snapshot()["state"] == "failed"
    assert len(calls) == 1  # no full warm-up after a stop


def test_with_the_rust_core_nothing_compiles_at_the_start(monkeypatch):
    monkeypatch.setenv("PHOTONDESK_PREWARM", "1")
    monkeypatch.setattr(module.importlib.util, "find_spec", lambda name: object())
    calls = _fake_command(monkeypatch, "pass")
    warmup = EngineWarmup()
    warmup.start()
    assert warmup.snapshot()["state"] == "off" and calls == []
    # Only a run that asks for the Python engine says it may compile.
    assert warmup.run_note(None) is None and warmup.run_note({"core": "rust"}) is None
    assert "compiles on its first run" in warmup.run_note({"core": "python"})


def test_without_the_rust_core_every_run_during_the_warmup_says_so():
    warmup = EngineWarmup()
    assert warmup.run_note(None) is None
    warmup.state = "running"
    assert "warm-up still running" in warmup.run_note(None) and warmup.run_note({"core": "rust"})
