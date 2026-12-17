"""Compile the engine core once when the backend starts, with ``photontest warmup``.

Each run is a fresh worker process that loads the engine's compiled numba core
from numba's on-disk cache. On a new install, a new checkout or after an engine
update that cache is empty, and the first run compiles the core itself, which
takes minutes. Running ``photontest warmup`` at startup moves that compile out
of the first run. It uses the same interpreter and environment as the run
workers, so it fills the same cache.

A restart usually finds the cache warm, so ``photontest warmup --check`` runs
first (one process, about 20 s of CPU); the full warm-up, which also checks a
new process on every kind of CPU core, runs only when the check had to compile.

When the Rust core is installed, research runs use it by default and do not wait
for the numba compile. The warm-up then runs in the background at the lowest CPU
priority (for runs that fall back to the Python engine) and runs on Rust do not
say a compile may follow.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
import time

PREWARM_TIMEOUT_SECONDS = 3600


class EngineWarmup:
    def __init__(self) -> None:
        self.state = "idle"  # idle | running | done | failed | off
        self.seconds: float | None = None
        self.detail: str | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stopped = False
        # True when the Rust core is installed: the warm-up is not on the default run path.
        self.background = importlib.util.find_spec("photon_rust_core") is not None

    def snapshot(self) -> dict:
        return {"state": self.state, "seconds": self.seconds, "detail": self.detail,
                "background": self.background}

    def needed_for(self, engine_options: dict | None) -> bool:
        """True when a run with these options uses the Python engine (and so its compile)."""
        core = str((engine_options or {}).get("core") or "").strip().lower()
        return not self.background or core == "python"

    @property
    def running(self) -> bool:
        return self.state == "running"

    def start(self) -> None:
        """Start the warm-up in the background unless PHOTONDESK_PREWARM=0."""
        if os.environ.get("PHOTONDESK_PREWARM", "1").strip() == "0":
            self.state = "off"
            return
        if self._thread is not None:
            return
        self.state = "running"
        self._thread = threading.Thread(target=self._run, name="engine-warmup", daemon=True)
        self._thread.start()

    def _warmup(self, *args: str) -> int:
        """Run ``photontest warmup`` with ``args``; keep its last line as the detail."""
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "photontest.engine.core.warmup", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            start_new_session=os.name != "nt",
            # Off the default run path: only idle CPU, so runs never compete with it.
            preexec_fn=(lambda: os.nice(19)) if self.background and os.name != "nt" else None,
        )
        output, _ = self._proc.communicate(timeout=PREWARM_TIMEOUT_SECONDS)
        lines = [line for line in (output or "").splitlines() if line.strip()]
        self.detail = lines[-1].strip() if lines else None
        return self._proc.returncode

    def _run(self) -> None:
        started = time.monotonic()
        try:
            if self._warmup("--check") != 0 and not self._stopped:
                self.state = "done" if self._warmup() == 0 else "failed"
            else:
                self.state = "failed" if self._stopped else "done"
        except subprocess.TimeoutExpired:
            self.stop()
            self.state = "failed"
            self.detail = f"warm-up did not finish in {PREWARM_TIMEOUT_SECONDS} s"
        except Exception as exc:  # the warm-up is an optimisation; runs still work
            self.state = "failed"
            self.detail = str(exc)
        finally:
            self.seconds = round(time.monotonic() - started, 1)

    def stop(self) -> None:
        """Stop a running warm-up (backend shutdown)."""
        self._stopped = True
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(proc.pid, 9)
        except OSError:
            pass
