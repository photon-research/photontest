"""RunManager - orchestrates run execution in subprocess with progress/cancel."""

from __future__ import annotations

import subprocess
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from ..domain.models import ProvenanceType, RunProvenance, RunRecord, RunSpec, RunStatus
from ..worker.host import WorkerHost
from ..worker.protocol import (
    ErrorEvent,
    LogEvent,
    ProgressEvent,
    ResultEvent,
    WorkerEvent,
    decode_event,
)
from .result_store import ResultStore
from .engine_options_schema import drop_removed_engine_options


def _rerunnable_engine_options(spec: RunSpec) -> dict[str, Any]:
    # Saved runs may carry options that are no longer read: parallel_backend (0.8.x; it never
    # changed results), the Desk defaults dtype="float32", use_arrays_* and
    # max_same_symbol_side_aware, and the options removed in 0.10.0. A value equal to today's
    # behaviour is dropped; any other value of a removed option is a migration error.
    options = dict(spec.engine_options or {})
    options, errors = drop_removed_engine_options(options)
    if errors:
        raise ValueError("; ".join(errors))
    return options


class RunManager:
    """Manages backtest runs with process isolation, progress streaming, and cancellation."""

    def __init__(self, store: ResultStore):
        self.store = store
        self._active_runs: dict[str, subprocess.Popen] = {}
        self._reader_threads: dict[str, threading.Thread] = {}
        self._callbacks: dict[str, list[Callable[[WorkerEvent], None]]] = {}
        self._cancelled_runs: set[str] = set()
        self._lock = threading.Lock()
        # One long-lived worker keeps loaded data between runs; a run that finds
        # it busy uses a fresh worker subprocess.
        self._worker_host = WorkerHost()

    def start_run(
        self,
        spec: RunSpec,
        on_event: Optional[Callable[[WorkerEvent], None]] = None,
        mode: str = "backtest",
        provenance: Optional[RunProvenance] = None,
    ) -> RunRecord:
        """Start a new run in a subprocess. Returns immediately with RunRecord.

        Args:
            spec: Run specification
            on_event: Optional callback for worker events
            mode: Run mode ("dummy", "backtest", etc.)
            provenance: Optional provenance tracking how this run was created
        """
        record = self.store.create_run(spec, provenance=provenance)
        return self._launch_record(record, on_event=on_event, mode=mode)

    def start_run_idempotent(
        self,
        spec: RunSpec,
        *,
        scope: str,
        idempotency_key: str,
        payload_sha256: str,
        on_event: Optional[Callable[[WorkerEvent], None]] = None,
        mode: str = "backtest",
        provenance: Optional[RunProvenance] = None,
    ) -> tuple[RunRecord, bool]:
        """Start once for a durable caller key, or return the bound run."""
        record, created = self.store.create_run_idempotent(
            spec,
            scope=scope,
            idempotency_key=idempotency_key,
            payload_sha256=payload_sha256,
            provenance=provenance,
        )
        # A previous process may have committed the durable idempotency claim
        # and died before dispatch. Retrying a still-pending record is safe;
        # the launch claim below ensures only one caller can dispatch it.
        return self._launch_record(record, on_event=on_event, mode=mode), created

    def _launch_record(
        self,
        record: RunRecord,
        *,
        on_event: Optional[Callable[[WorkerEvent], None]],
        mode: str,
    ) -> RunRecord:
        record, claimed = self.store.claim_pending_run_for_launch(record.run_id)
        if not claimed:
            return record
        if on_event:
            with self._lock:
                self._callbacks[record.run_id] = [on_event]
        # Launch worker process
        worker_module = "photontest.app_services.worker.worker_main"
        spec_path = Path(record.artifact_path) / "run_spec.json"
        cmd = [
            sys.executable,
            "-m",
            worker_module,
            str(spec_path),
            record.artifact_path,
            mode,
        ]
        process_group_options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        try:
            proc = self._worker_host.start(str(spec_path), record.artifact_path, mode) or subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                **process_group_options,
            )
        except Exception as exc:
            record.status = RunStatus.FAILED
            record.finished_at = datetime.now(timezone.utc)
            record.error_message = f"Worker launch failed: {type(exc).__name__}"
            self.store.update_run(record)
            raise
        # Write pid file immediately (helps external run detection + reduces race)
        try:
            if record.artifact_path:
                pid_path = Path(record.artifact_path) / "worker.pid"
                pid_path.write_text(str(proc.pid))
        except Exception:
            pass
        # Start reader thread
        thread = threading.Thread(
            target=self._read_output, args=(record.run_id, proc), daemon=True
        )
        with self._lock:
            self._active_runs[record.run_id] = proc
            self._reader_threads[record.run_id] = thread
        thread.start()
        return record

    def _read_output(self, run_id: str, proc: subprocess.Popen):
        """Read worker stdout and dispatch events."""
        record = self.store.get_run(run_id)
        try:
            try:
                for line in proc.stdout or []:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = decode_event(line)
                        self._dispatch(run_id, event)
                        # Update record based on event
                        # Cancellation must win over worker-exit semantics
                        with self._lock:
                            is_cancelled = run_id in self._cancelled_runs
                        if isinstance(event, ProgressEvent):
                            if not is_cancelled and record:
                                record.progress_pct = event.percent
                                record.progress_phase = event.phase
                                self.store.update_run(record)
                        elif isinstance(event, ResultEvent):
                            if not is_cancelled and record:
                                record.status = (
                                    RunStatus.COMPLETED
                                    if event.success
                                    else RunStatus.FAILED
                                )
                                record.finished_at = datetime.now(timezone.utc)
                                if record.started_at:
                                    record.duration_secs = (
                                        record.finished_at - record.started_at
                                    ).total_seconds()
                                record.progress_pct = 100.0
                                self.store.update_run(record)
                        elif isinstance(event, ErrorEvent):
                            if not is_cancelled and record:
                                record.status = RunStatus.FAILED
                                # Include worker traceback in error_message for better diagnostics
                                if event.traceback:
                                    record.error_message = f"{event.message}\n\nWorker traceback:\n{event.traceback}"
                                else:
                                    record.error_message = event.message
                                record.finished_at = datetime.now(timezone.utc)
                                if record.started_at:
                                    record.duration_secs = (
                                        record.finished_at - record.started_at
                                    ).total_seconds()
                                self.store.update_run(record)
                    except Exception as e:
                        # If worker prints non-protocol lines, treat them as info logs.
                        # This avoids spamming "Parse error" for normal stdout output.
                        if line and not line.startswith("{"):
                            self._dispatch(run_id, LogEvent(level="info", message=line))
                        else:
                            self._dispatch(
                                run_id,
                                LogEvent(level="warning", message=f"Parse error: {e}"),
                            )
                # Process finished
                proc.wait()
                with self._lock:
                    is_cancelled = run_id in self._cancelled_runs
                if (not is_cancelled) and record and record.status == RunStatus.RUNNING:
                    record.finished_at = datetime.now(timezone.utc)
                    if record.started_at:
                        record.duration_secs = (
                            record.finished_at - record.started_at
                        ).total_seconds()
                    # If worker didn't emit ResultEvent but wrote result.json, recover as completed.
                    try:
                        if (
                            record.artifact_path
                            and (Path(record.artifact_path) / "result.json").exists()
                        ):
                            record.status = RunStatus.COMPLETED
                            record.progress_pct = 100.0
                            record.progress_phase = "persist"
                        else:
                            record.status = RunStatus.FAILED
                            if proc.returncode == 0:
                                record.error_message = (
                                    "Worker exited without emitting result"
                                )
                            else:
                                record.error_message = (
                                    f"Worker exited with code {proc.returncode}"
                                )
                    except Exception:
                        record.status = RunStatus.FAILED
                        record.error_message = (
                            f"Worker exited with code {proc.returncode}"
                        )
                    self.store.update_run(record)
            except (BrokenPipeError, OSError, IOError) as e:
                # If stdout stream breaks, avoid leaving the run stuck in RUNNING forever.
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
                with self._lock:
                    is_cancelled = run_id in self._cancelled_runs
                if (not is_cancelled) and record and record.status == RunStatus.RUNNING:
                    record.status = RunStatus.FAILED
                    record.error_message = f"Worker pipe error: {e}"
                    record.finished_at = datetime.now(timezone.utc)
                    if record.started_at:
                        record.duration_secs = (
                            record.finished_at - record.started_at
                        ).total_seconds()
                    self.store.update_run(record)
        finally:
            with self._lock:
                self._active_runs.pop(run_id, None)
                self._callbacks.pop(run_id, None)
                self._cancelled_runs.discard(run_id)
                self._reader_threads.pop(run_id, None)

    def _dispatch(self, run_id: str, event: WorkerEvent):
        """Dispatch event to registered callbacks."""
        with self._lock:
            callbacks = list(self._callbacks.get(run_id, []))
        for cb in callbacks:
            try:
                cb(event)
            except Exception:
                pass  # Don't let callback errors crash the reader

    def cancel_run(self, run_id: str) -> bool:
        """Cancel a running backtest (hard kill)."""
        with self._lock:
            proc = self._active_runs.get(run_id)
        if not proc:
            return False
        with self._lock:
            self._cancelled_runs.add(run_id)
        self._terminate_owned_process_tree(proc)
        record = self.store.get_run(run_id)
        if record:
            record.status = RunStatus.CANCELLED
            record.finished_at = datetime.now(timezone.utc)
            if record.started_at:
                record.duration_secs = (
                    record.finished_at - record.started_at
                ).total_seconds()
            self.store.update_run(record)
        with self._lock:
            self._active_runs.pop(run_id, None)
        return True

    @staticmethod
    def _terminate_owned_process_tree(proc: subprocess.Popen) -> None:
        """Terminate only the run's process group, including strategy workers."""
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt" and getattr(proc, "pid", None):
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
            elif getattr(proc, "pid", None):
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except (OSError, subprocess.SubprocessError):
            proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                if os.name != "nt" and getattr(proc, "pid", None):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                proc.kill()
            proc.wait(timeout=2)

    def shutdown(self, timeout: float = 10.0) -> None:
        """Stop every owned worker and wait for reader/store activity to finish."""

        with self._lock:
            run_ids = list(self._active_runs)
            threads = list(self._reader_threads.values())
        for run_id in run_ids:
            self.cancel_run(run_id)
        self._worker_host.close()

        deadline = time.monotonic() + timeout
        current = threading.current_thread()
        for thread in threads:
            if thread is current:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)
        alive = [
            thread.name
            for thread in threads
            if thread is not current and thread.is_alive()
        ]
        if alive:
            raise RuntimeError(f"RunManager reader threads did not stop: {alive}")

    def reader_threads_alive(self) -> bool:
        """Return whether an owned reader thread is still active."""

        with self._lock:
            return any(thread.is_alive() for thread in self._reader_threads.values())

    def is_running(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._active_runs

    def get_active_runs(self) -> list[str]:
        with self._lock:
            return list(self._active_runs.keys())

    def clone_run_spec(self, run_id: str) -> Optional[RunSpec]:
        """Clone a run's spec for editing. Returns a new RunSpec that can be modified."""
        record = self.store.get_run(run_id)
        if not record:
            return None
        # Create a copy with updated notes
        return record.spec.clone(
            engine_options=_rerunnable_engine_options(record.spec),
            tags=record.spec.tags.copy() if record.spec.tags else [],
            notes=f"Cloned from {run_id[:8]}",
        )

    def rerun_spec(
        self,
        run_id: str,
        on_event: Optional[Callable[[WorkerEvent], None]] = None,
        mode: str = "backtest",
    ) -> Optional[RunRecord]:
        """Re-run with the same spec. Returns new RunRecord with provenance tracking."""
        record = self.store.get_run(run_id)
        if not record:
            return None
        # Create a new run with the same spec
        new_spec = record.spec.clone(
            engine_options=_rerunnable_engine_options(record.spec),
            tags=record.spec.tags.copy() if record.spec.tags else [],
            notes=f"Re-run of {run_id[:8]}",
        )
        # Track provenance
        provenance = RunProvenance(
            type=ProvenanceType.RERUN,
            source_run_id=run_id,
            notes=f"Re-run of {run_id[:8]}",
        )
        return self.start_run(
            new_spec, on_event=on_event, mode=mode, provenance=provenance
        )
