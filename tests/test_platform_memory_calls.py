"""Memory calls that only some systems have must not stop a run elsewhere (platforms.yml runs this on Windows)."""
import ctypes
import sys

from photontest.engine import phase_timing, session


def test_freeing_memory_after_a_run_works_on_this_system():
    session.release_live_temporaries()


def test_freeing_memory_skips_the_linux_only_call_on_windows(monkeypatch):
    # On Windows ctypes.CDLL(None) raises TypeError: the PhotonDesk run worker died after every run.
    def windows_cdll(name, *args, **kwargs):
        raise TypeError("argument of type 'NoneType' is not iterable")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "CDLL", windows_cdll)
    session.release_live_temporaries()


def test_phase_timing_memory_needs_no_unix_only_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "resource", None)  # `import resource` fails, as on Windows
    assert isinstance(phase_timing._memory_mb(), dict)
