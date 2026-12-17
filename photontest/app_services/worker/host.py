"""One long-lived run worker (``worker_main --serve``) that serves runs one at a time.

``WorkerHost.start`` returns a Popen-like handle for one run, or None when the
worker is busy or disabled (``PHOTONTEST_PERSISTENT_WORKER=0``); the caller then
starts the usual fresh ``worker_main`` subprocess. The handle's stdout yields the
run's lines exactly as a fresh worker prints them and ends after the run, and its
``pid`` is the worker's own process group, so the existing cancel and timeout code
kills the worker; the next run then starts a fresh one. A worker that died, or
whose environment or working directory no longer matches the parent's, is
replaced before the next run.
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading


def enabled() -> bool:
    return os.environ.get("PHOTONTEST_PERSISTENT_WORKER", "1").strip() != "0"


class _RunHandle:
    """One run on the shared worker, shaped like the ``subprocess.Popen`` the callers use."""

    def __init__(self, host: "WorkerHost", proc: subprocess.Popen[str]) -> None:
        self._host = host
        self._proc = proc
        self.pid = proc.pid
        self.returncode: int | None = None
        self.stdout = self._lines()

    def _lines(self):
        marker = self._host._token + " "
        for line in self._proc.stdout or ():
            if line.startswith(marker):
                code, *rest = line[len(marker):].split()
                self.returncode = int(code)
                self._host._finish(self._proc, worker_exits=bool(rest))
                return
            yield line
        self._worker_ended(self._proc.wait())

    def _worker_ended(self, code: int) -> int:
        if self.returncode is None:
            self.returncode = code if code else 1
        self._host._finish(self._proc, worker_exits=True)
        return self.returncode

    def poll(self) -> int | None:
        if self.returncode is None and self._proc.poll() is not None:
            self._worker_ended(self._proc.returncode)
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self._worker_ended(self._proc.wait(timeout))
        return self.returncode

    def terminate(self) -> None:
        self._proc.terminate()

    def kill(self) -> None:
        self._proc.kill()


class WorkerHost:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._busy = False
        self._spawned_for: tuple[dict, str] | None = None
        self._token = secrets.token_hex(16)

    def start(self, spec_path: str, artifact_path: str, mode: str) -> _RunHandle | None:
        if not enabled():
            return None
        with self._lock:
            if self._busy:
                return None
            context = (dict(os.environ), os.getcwd())
            if self._proc is not None and (self._proc.poll() is not None or self._spawned_for != context):
                self._stop(self._proc)
            if self._proc is None:
                self._proc = subprocess.Popen(
                    [sys.executable, "-m", "photontest.app_services.worker.worker_main", "--serve", self._token],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1,
                    **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                       else {"start_new_session": True}),
                )
                self._spawned_for = context
            request = json.dumps({"spec_path": spec_path, "artifact_path": artifact_path, "mode": mode})
            try:
                self._proc.stdin.write(request + "\n")
                self._proc.stdin.flush()
            except OSError:
                self._stop(self._proc)  # died while idle: the caller runs a fresh worker
                return None
            self._busy = True
            return _RunHandle(self, self._proc)

    def _finish(self, proc: subprocess.Popen[str], *, worker_exits: bool) -> None:
        with self._lock:
            if proc is not self._proc:
                return
            if worker_exits:
                self._stop(proc)
            self._busy = False

    def _stop(self, proc: subprocess.Popen[str]) -> None:
        """Close stdin (an idle worker exits) and kill the worker's group if it lingers."""
        self._proc = None
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, 9)
            except OSError:
                pass
            proc.wait()
        # stdout stays open: the run's reader may still be draining it in another thread.

    def close(self) -> None:
        """Stop the worker (shutdown); a run in progress is killed with it."""
        with self._lock:
            if self._proc is not None:
                self._stop(self._proc)
            self._busy = False
