"""Run manager -- bridges PhotonDesk to the photontest engine.

Converts PhotonDesk's dict-based portfolio config into `photontest.app_services`
domain objects, delegates data loading and backtest execution to the existing adapter,
and persists results.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections import deque
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from photondesk.models import RunOut
from photondesk.config import (
    DB_PATH,
    MAX_CONCURRENT_RUNS,
    MAX_DATABASE_BYTES,
    MAX_RETAINED_RUNS,
    MAX_RESULT_BYTES,
    MAX_RUN_SECONDS,
)
from photondesk.services.run_stats import run_periods_per_year
from photondesk.services.run_store import RunStore
from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE
from photontest.app_services.worker.host import WorkerHost
from photontest.app_services.worker.protocol import decode_event
from photontest.diagnostics import build_diagnostic
from photontest.metrics.trade_metrics import trade_facts

# Bounded pub/sub (L5). Each WS subscriber gets a bounded queue so a slow/stalled
# client can't grow it without limit (memory leak under a fast-producing run).
# On overflow we DROP THE OLDEST event so the newest progress always survives.
_RUN_QUEUE_MAXSIZE = 1000

# Per-run replay buffer (L5): a bounded ring of recent events kept even with no
# subscribers, so a WS that connects slightly after the run started (the common
# race) still gets the started/early-progress events instead of missing them.
_REPLAY_MAXLEN = 1000

# Cap the NUMBER of runs whose replay buffers are retained so a long-lived server
# can't grow `_run_replay` without bound across many finished runs (the other
# half of "unbounded pub-sub"). Oldest-inserted run-id is evicted first (LRU on
# insertion order, which dict preserves) once we exceed the cap.
_REPLAY_MAX_RUNS = 256

# §2.4.f: the pub/sub registries are mutated from the event loop (subscribe/
# unsubscribe via WS routes) AND iterated from WORKER THREADS (the engine `emit`
# callback runs under asyncio.to_thread and drives _publish_run_event). Without a
# lock, _publish_run_event iterating the subscriber list while another thread
# adds/removes a subscriber raises "RuntimeError: dictionary changed size during
# iteration" (or a list-mutation error). A plain threading.Lock guards every
# mutation and snapshots the subscriber set before iterating outside the lock.
_pubsub_lock = threading.Lock()
_run_subscribers: dict[str, list[tuple[asyncio.Queue, asyncio.AbstractEventLoop]]] = {}
_run_replay: dict[str, deque] = {}

# Run announcements (/ws/events): every open Desk window hears that a run was
# created or finished, with its portfolio and origin, so lists refresh without a
# reload (agent runs from POST /api/rts/run). Subscribers sit in _run_subscribers
# under this key; the per-run events stay on their own channels.
RUN_ANNOUNCE_CHANNEL = "*"
_ANNOUNCED_TYPES = frozenset({"queued", "completed", "failed", "cancelled", "orphaned"})
_run_announce_info: dict[str, dict] = {}


_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|authorization)\b\s*[:=]\s*[^\s,;]+"
)


def _public_run_error(exc: Exception, run_id: str) -> tuple[str, str]:
    """Return stable code and redacted user-facing error carrying run correlation."""
    raw = str(exc) or type(exc).__name__
    if "[PHOTONDESK_RUN_LIMIT]" in raw:
        code = "PHOTONDESK_RUN_LIMIT"
    elif isinstance(exc, (ValueError, TypeError)):
        code = "PHOTONDESK_INPUT_INVALID"
    elif isinstance(exc, OSError):
        code = "PHOTONDESK_IO_ERROR"
    elif "No module named" in raw:
        code = "PHOTONDESK_DEPENDENCY_MISSING"
    else:
        code = "PHOTONDESK_RUN_FAILED"
    redacted = _SECRET_RE.sub(lambda match: f"{match.group(1)}=[redacted]", raw)
    if len(redacted) > 2_000:
        redacted = redacted[:2_000] + "…"
    if raw.startswith(f"[{code}]"):
        return code, f"{redacted} (run_id={run_id})"
    return code, f"[{code}] {redacted} (run_id={run_id})"


def get_replay_events(run_id: str) -> list[dict]:
    """Snapshot of buffered events for a run (oldest-first), for WS replay."""
    with _pubsub_lock:
        return list(_run_replay.get(run_id, ()))


def clear_replay(run_id: str) -> None:
    """Drop a run's replay buffer (called once a finished run is no longer live)."""
    with _pubsub_lock:
        _run_replay.pop(run_id, None)

# Cancel registry: run_ids the user has asked to cancel. Background GUI runs
# are process-isolated and hard-killed; synchronous internal callers use the
# same flag as a cooperative event-boundary stop.
#
# ``_run_core`` clears the flag on every terminal path (completed/failed/
# cancelled) so the set doesn't accumulate one entry per cancelled run for the
# life of the server. ``_CANCELLED_MAX_RUNS`` is a backstop cap (mirroring the
# bounded ``_run_replay``): if a flag is ever orphaned, the set still can't grow
# without bound — the oldest-inserted id is evicted once the cap is exceeded.
_CANCELLED_MAX_RUNS = 256
_cancelled_runs: set[str] = set()


def request_cancel(run_id: str) -> None:
    """Flag a run for cancellation (checked at engine-event boundaries)."""
    _cancelled_runs.add(run_id)
    # Backstop against a slow leak if a terminal path ever fails to clear a flag:
    # cap the set, dropping arbitrary stale entries once we exceed the cap. The
    # just-added id is retained (it is the live cancellation request).
    while len(_cancelled_runs) > _CANCELLED_MAX_RUNS:
        stale = next(iter(_cancelled_runs - {run_id}), None)
        if stale is None:
            break
        _cancelled_runs.discard(stale)


def is_run_cancelled(run_id: str) -> bool:
    return run_id in _cancelled_runs


def clear_cancel(run_id: str) -> None:
    _cancelled_runs.discard(run_id)


class RunCancelledError(Exception):
    """Raised inside ``_run_core`` when a run has been cancelled."""


def _json_bytes(value) -> int:
    return len(json.dumps(value, default=str, allow_nan=False, separators=(",", ":")).encode("utf-8"))


class RunLimitError(RuntimeError):
    """A documented local workload bound was exceeded."""


def _add_subscriber(
    run_id: str, q: asyncio.Queue, loop: asyncio.AbstractEventLoop,
) -> None:
    """Register a subscriber queue + its delivery loop under the pub/sub lock.

    Shared by ``subscribe_run`` (which binds the calling event loop). Kept loop-
    agnostic so the registration is testable without a running loop (§2.4.f).
    """
    with _pubsub_lock:
        _run_subscribers.setdefault(run_id, []).append((q, loop))


def subscribe_run(run_id: str) -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=_RUN_QUEUE_MAXSIZE)
    loop = asyncio.get_running_loop()
    _add_subscriber(run_id, q, loop)
    return q


def unsubscribe_run(run_id: str, q: asyncio.Queue) -> None:
    with _pubsub_lock:
        subs = _run_subscribers.get(run_id, [])
        remaining = [(qq, lp) for qq, lp in subs if qq is not q]
        if remaining:
            _run_subscribers[run_id] = remaining
        else:
            _run_subscribers.pop(run_id, None)


def _enqueue_drop_oldest(q: asyncio.Queue, event: dict) -> None:
    """Put ``event`` on ``q``, evicting the oldest event if the queue is full.

    Runs on the queue's own event loop (via ``call_soon_threadsafe``), so the
    get/put are not racing other coroutines. Bounding the queue prevents a slow
    WS client from leaking memory; dropping the OLDEST keeps the latest progress.
    """
    while True:
        try:
            q.put_nowait(event)
            return
        except asyncio.QueueFull:
            try:
                q.get_nowait()  # evict oldest, then retry
            except asyncio.QueueEmpty:
                return


def _publish_run_event(run_id: str, event: dict) -> None:
    # §2.4.f: take the lock to record into the replay buffer AND to SNAPSHOT the
    # subscriber set, then schedule deliveries OUTSIDE the lock. Snapshotting (a
    # shallow copy of the list) means a concurrent subscribe/unsubscribe can never
    # mutate the sequence we're iterating, so no "changed size during iteration".
    with _pubsub_lock:
        # Record into the replay buffer first so late subscribers can catch up even
        # if no one is currently connected. Terminal events stay in the buffer until
        # the run is no longer live (cleared by clear_replay).
        buf = _run_replay.get(run_id)
        if buf is None:
            buf = deque(maxlen=_REPLAY_MAXLEN)
            _run_replay[run_id] = buf
            # Evict the oldest-tracked run(s) once we exceed the retained-runs cap.
            while len(_run_replay) > _REPLAY_MAX_RUNS:
                oldest = next(iter(_run_replay))
                _run_replay.pop(oldest, None)
        buf.append(event)
        deliveries = [(q, loop, event) for q, loop in _run_subscribers.get(run_id, ())]
        kind = event.get("type")
        info = _run_announce_info.get(run_id)
        if info is not None and kind in _ANNOUNCED_TYPES:
            if kind != "queued":
                _run_announce_info.pop(run_id, None)
            announcement = {
                "type": "run_created" if kind == "queued" else "run_finished",
                "run_id": run_id, "status": kind, **info,
            }
            deliveries += [(q, loop, announcement) for q, loop in _run_subscribers.get(RUN_ANNOUNCE_CHANNEL, ())]

    for q, loop, payload in deliveries:
        try:
            loop.call_soon_threadsafe(_enqueue_drop_oldest, q, payload)
        except RuntimeError:
            pass


def _announce_run(run_id: str, session_id: str, source_kind: str | None) -> None:
    """Make the run's created/finished events reach /ws/events (bounded like the replay)."""
    with _pubsub_lock:
        _run_announce_info[run_id] = {"session_id": session_id, "source_kind": source_kind}
        while len(_run_announce_info) > _REPLAY_MAX_RUNS:
            _run_announce_info.pop(next(iter(_run_announce_info)), None)


def _coerce_float(value: object) -> float | None:
    """Best-effort float coercion; None for missing/non-numeric/NaN/inf."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _derive_pnl_pct(t: dict) -> float:
    """Per-trade return as a DECIMAL FRACTION (the UI multiplies by 100).

    The real engine emits ``shares`` + ``entry_price`` + ``pnl`` but no
    ``pnl_pct``. Prefer the realized
    cost-basis return ``pnl / (|shares| * entry_price * point_value)``; ``shares``
    may be negative for shorts, so use its magnitude. For futures the engine's
    ``pnl`` already scales by ``point_value`` (the contract multiplier), so the
    notional basis MUST scale by the same multiplier or ``pnl_pct`` is inflated
    ``point_value×`` (P1.13); ``point_value`` defaults to ``1.0`` for
    equities/crypto (and a degenerate ``0`` is treated as ``1.0`` to avoid zeroing
    the basis). When no shares basis exists, fall back to a side-aware price return
    ``(exit/entry - 1)`` (negated for shorts) — that fallback is a pure price ratio
    and is multiplier-independent by construction. Any zero/missing/NaN input or
    non-finite result yields ``0.0``.
    """
    pnl = _coerce_float(t.get("pnl"))
    entry = _coerce_float(t.get("entry_price"))
    shares = _coerce_float(t.get("shares"))

    if pnl is not None and entry and shares:
        point_value = _coerce_float(t.get("point_value")) or 1.0
        basis = abs(shares) * entry * point_value
        if basis:
            pct = pnl / basis
            return pct if math.isfinite(pct) else 0.0

    exit_price = _coerce_float(t.get("exit_price"))
    if entry and exit_price is not None:
        pct = (exit_price / entry) - 1.0
        side = str(t.get("side", "")).lower()
        if side in ("short", "sell"):
            pct = -pct
        return pct if math.isfinite(pct) else 0.0

    return 0.0


def _derive_r_multiple(t: dict) -> float | None:
    """Profit over the trade's worst point, both in money: +2 made twice its deepest open loss, -1 closed at it. No stop
    distance is involved. ``None`` when the run recorded no worst point below zero."""
    pnl = _coerce_float(t.get("pnl"))
    mae = _coerce_float(t.get("worst_point"))
    if pnl is None or mae is None or mae >= 0.0:
        return None
    r = pnl / -mae
    return r if math.isfinite(r) else None


def _list_of_dicts(value) -> list[dict] | None:
    if not isinstance(value, list):
        return None
    return [item for item in value if isinstance(item, dict)] or None


def _dict_or_none(value) -> dict | None:
    return value if isinstance(value, dict) and value else None


def _normalize_trades(trades: list[dict] | None) -> list[dict]:
    """Normalize engine trade dicts so the PhotonDesk contract holds.

    The photontest adapter tags each trade's owning strategy in a ``strategy``
    key, but the PhotonDesk frontend (TradeRecord.strategy_name, StrategiesTab,
    TradesTab, strategyStats) reads ``strategy_name``. Without this bridge every
    real multi-strategy trade collapses to "Portfolio" and the P0-4 breakdown
    never renders. Populate ``strategy_name`` from ``strategy`` while keeping the
    original ``strategy`` key intact.

    Also populate ``pnl_pct`` (a DECIMAL FRACTION) when the engine omits it or
    emits a non-finite value, so TradesTab renders a real % instead of "NaN%"
    (bug #2). A finite engine-supplied ``pnl_pct`` is preserved as-is.

    Per-trade depth (L3): surface ``quantity`` (= ``|shares|``, the contract name
    the frontend reads), add ``trade_facts`` (costs, worst and best point in money,
    which ``mae_pnl``/``mfe_pnl`` hold here too), and derive ``r_multiple`` from ``pnl`` and the money
    MAE when the engine omits it. Finite engine-supplied ``quantity``/``r_multiple``
    values are preserved as-is.
    """
    if not trades:
        return trades or []
    normalized: list[dict] = []
    for t in trades:
        if isinstance(t, dict):
            t = dict(t)
            name = t.get("strategy_name") or t.get("strategy")
            if name is not None:
                t["strategy_name"] = name
            existing = _coerce_float(t.get("pnl_pct"))
            if existing is None:
                t["pnl_pct"] = _derive_pnl_pct(t)
            if _coerce_float(t.get("quantity")) is None:
                shares = _coerce_float(t.get("shares"))
                if shares is not None:
                    t["quantity"] = abs(shares)
            facts = trade_facts(t)
            t.update(facts, **{key: facts.get(name) for key, name in (("mae_pnl", "worst_point"), ("mfe_pnl", "best_point"))
                               if key in t})
            if _coerce_float(t.get("r_multiple")) is None:
                t["r_multiple"] = _derive_r_multiple(t)
        normalized.append(t)
    return normalized


def _equity_series_from_result_model(result_model) -> dict:
    """Build the persisted equity-series shape shared by runs and sweeps."""
    equity_series = {
        "dates": result_model.equity_dates,
        "curves": result_model.equity_curves,
        "exposure": getattr(result_model, "exposure", None),
    }
    temporal_contract = getattr(result_model, "temporal_contract", None)
    if isinstance(temporal_contract, dict):
        for key in (
            "timeframe", "is_intraday", "bars_per_session", "trading_days_per_year",
            "session_policy",
        ):
            if temporal_contract.get(key) is not None:
                equity_series[key] = temporal_contract[key]
    session_labels = getattr(result_model, "session_labels", None)
    if isinstance(session_labels, list):
        equity_series["session_labels"] = session_labels
    if year := run_periods_per_year(equity_series, equity_series["dates"] or []):  # the rolling Sharpe of the page reads it
        equity_series["trading_days_per_year"] = year
    realtest_accounting = getattr(result_model, "realtest_accounting", None)
    if isinstance(realtest_accounting, dict):
        equity_series["realtest_accounting"] = realtest_accounting
    strategy_percent = getattr(result_model, "strategy_percent", None)
    if isinstance(strategy_percent, dict):
        equity_series["strategy_percent"] = strategy_percent
    return equity_series


def _rts_files(output_dir: Path) -> list[dict]:
    """Files an RTS run wrote into its run directory, kept with the run."""
    import base64

    if not output_dir.is_dir():
        return []
    return [
        {
            "name": path.relative_to(output_dir).as_posix(),
            "size": path.stat().st_size,
            "content_b64": base64.b64encode(path.read_bytes()).decode("ascii"),
        }
        for path in sorted(output_dir.rglob("*"))
        if path.is_file()
    ]


def _import_adapter():
    """Import photontest adapter components. Raises ImportError if not installed."""
    from photontest.app_services.adapters.photontest_adapter import (
        load_data,
        load_timeframe_sources,
        run_backtest,
        calculate_metrics_safe,
        convert_to_result_model,
        run_full_backtest,
    )
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.domain.models import RunSpec

    return SimpleNamespace(
        load_data=load_data,
        load_timeframe_sources=load_timeframe_sources,
        run_backtest=run_backtest,
        calculate_metrics_safe=calculate_metrics_safe,
        convert_to_result_model=convert_to_result_model,
        run_full_backtest=run_full_backtest,
        PortfolioConfig=PortfolioConfig,
        RunSpec=RunSpec,
    )


class RunManager:
    def __init__(
        self,
        run_store: RunStore,
        *,
        max_concurrent_runs: int = MAX_CONCURRENT_RUNS,
        max_run_seconds: int = MAX_RUN_SECONDS,
        max_result_bytes: int = MAX_RESULT_BYTES,
        max_database_bytes: int = MAX_DATABASE_BYTES,
        max_retained_runs: int = MAX_RETAINED_RUNS,
        database_path=DB_PATH,
        task_supervisor=None,
        warmup=None,
    ) -> None:
        self._store = run_store
        self._slots = threading.BoundedSemaphore(max(1, int(max_concurrent_runs)))
        self._max_run_seconds = max(1, int(max_run_seconds))
        self._max_result_bytes = max(1, int(max_result_bytes))
        self._max_database_bytes = max(1, int(max_database_bytes))
        self._max_retained_runs = max(1, int(max_retained_runs))
        self._database_path = database_path
        self._task_supervisor = task_supervisor
        self._warmup = warmup
        self._process_lock = threading.Lock()
        self._active_processes: dict[str, subprocess.Popen[str]] = {}
        # One long-lived worker keeps loaded data between runs; a run that finds
        # it busy uses a fresh worker subprocess.
        self._worker_host = WorkerHost()

    def close(self) -> None:
        """Stop the long-lived run worker (application shutdown)."""
        self._worker_host.close()

    def execute_run(
        self, session_id: str, portfolio_config: dict, source: dict | None = None
    ) -> RunOut:
        """Execute a backtest synchronously. Returns the completed/failed RunOut."""
        data_source = portfolio_config.get("data_source", "demo_etf")
        run = self._store.create_run(session_id, portfolio_config, data_source, source=source)
        self._run_core(run.id, portfolio_config)
        return self._store.get(run.id)

    async def submit_run(
        self, session_id: str, portfolio_config: dict | None, source: dict | None = None,
        rts: dict | None = None,
    ) -> RunOut:
        """Submit a backtest for async execution. Returns immediately with queued run.

        ``rts`` ({kind, origin_path, source_text}) runs authored RTS through
        ``run_rts`` in the same worker instead of the portfolio config.
        """
        if self._task_supervisor is not None:
            self._task_supervisor.ensure_accepting()
        data_source = portfolio_config.get("data_source", "demo_etf") if rts is None else None
        run = self._store.create_run(
            session_id, portfolio_config, data_source, source=source,
            kind=rts["kind"] if rts is not None else None,
        )
        clear_cancel(run.id)
        clear_replay(run.id)  # fresh run: drop any stale buffered events
        _announce_run(run.id, session_id, (source or {}).get("source_kind"))
        _publish_run_event(run.id, {"type": "queued", "run_id": run.id})
        coroutine = asyncio.to_thread(self._run_worker_core, run.id, portfolio_config, rts)
        if self._task_supervisor is None:
            asyncio.get_running_loop().create_task(coroutine)
        else:
            self._task_supervisor.create_task(
                coroutine,
                name=f"run:{run.id}",
                request_cancel=lambda: self.cancel_run(run.id),
            )
        return run

    def cancel_run(self, run_id: str) -> RunOut | None:
        """Cancel queued work or terminate the owned worker process tree."""
        request_cancel(run_id)
        if not self._store.cancel_run(run_id):
            # Unknown / already-terminal run: don't leak a stale cancel flag.
            clear_cancel(run_id)
            return None
        self._terminate_run_process(run_id)
        _publish_run_event(run_id, {"type": "cancelled", "run_id": run_id})
        return self._store.get(run_id)

    def _terminate_run_process(self, run_id: str) -> None:
        with self._process_lock:
            proc = self._active_processes.get(run_id)
        if proc is not None:
            self._terminate_owned_process_tree(proc)

    @staticmethod
    def _terminate_owned_process_tree(proc: subprocess.Popen[str]) -> None:
        """Terminate only the process group created for one managed run."""
        if proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
            else:
                os.killpg(proc.pid, signal.SIGTERM)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.terminate()
            except OSError:
                return
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait(timeout=2)

    def _run_worker_core(
        self, run_id: str, portfolio_config: dict | None, rts: dict | None = None,
    ) -> None:
        """Run a submitted PhotonDesk job in the existing isolated worker."""
        log_entries: list[dict] = []
        # Runs above the concurrency limit wait for a slot instead of failing.
        waited = False
        while not self._slots.acquire(timeout=0.25):
            if is_run_cancelled(run_id):
                clear_cancel(run_id)
                return
            if not waited:
                waited = True
                _publish_run_event(run_id, {
                    "type": "progress", "run_id": run_id, "phase": "queued", "percent": 0,
                    "message": "Waiting for another run to finish",
                })

        timer: threading.Timer | None = None
        proc: subprocess.Popen[str] | None = None
        t0 = time.monotonic()

        def emit_payload(payload: dict) -> None:
            if is_run_cancelled(run_id):
                raise RunCancelledError(run_id)
            event = {"run_id": run_id, **payload}
            _publish_run_event(run_id, event)
            if len(log_entries) < 500:
                log_entries.append({"ts": int(time.time() * 1000), **payload})

        try:
            if is_run_cancelled(run_id) or not self._store.mark_running(run_id):
                return
            _publish_run_event(run_id, {"type": "started", "run_id": run_id})
            # A run that may first compile the Python engine says why it can take minutes.
            run_options = (rts or {}).get("engine_options") if rts is not None else (portfolio_config or {}).get("engine_options")
            warmup_note = self._warmup.run_note(run_options) if self._warmup is not None else None
            if warmup_note:
                emit_payload({"type": "progress", "phase": "engine", "percent": 0,
                              "message": warmup_note.capitalize()})

            if rts is None:
                adapter = _import_adapter()
                pc = adapter.PortfolioConfig.from_dict(portfolio_config)
                from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance
                data_provenance, provenance_warnings = check_portfolio_data_provenance(pc)
                for message in provenance_warnings:
                    emit_payload({"type": "log", "level": "warning", "message": message})
                engine_options = dict(portfolio_config.get("engine_options", {}))
                engine_options["use_portfolio_config"] = True
                engine_options["portfolio_config_json"] = pc.to_json()
                engine_options.setdefault("engine", DEFAULT_ENGINE)
                engine_options.setdefault("include_pnl_attribution", False)
                engine_options.setdefault("include_refused_entries", False)
                benchmark = portfolio_config.get("benchmark_source")
                if benchmark:
                    engine_options["benchmark_source"] = benchmark
                spec = adapter.RunSpec(
                    portfolio_name=pc.name,
                    data_source=pc.data_source,
                    start_date=pc.start_date,
                    end_date=pc.end_date,
                    initial_capital=pc.initial_capital,
                    engine_options=engine_options,
                    data_provenance=data_provenance,
                )
                spec_text, worker_mode = spec.to_json(), "backtest"
            else:
                spec, provenance_warnings = None, []
                spec_text, worker_mode = json.dumps(rts), "rts"

            with tempfile.TemporaryDirectory(prefix=f"photondesk-{run_id}-") as artifact_dir:
                artifact = Path(artifact_dir)
                spec_path = artifact / "run_spec.json"
                spec_path.write_text(spec_text, encoding="utf-8")
                command = [
                    sys.executable,
                    "-m",
                    "photontest.app_services.worker.worker_main",
                    str(spec_path),
                    str(artifact),
                    worker_mode,
                ]
                process_options = (
                    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                    if os.name == "nt"
                    else {"start_new_session": True}
                )
                proc = self._worker_host.start(str(spec_path), str(artifact), worker_mode) or subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    **process_options,
                )
                with self._process_lock:
                    self._active_processes[run_id] = proc

                def timeout_run() -> None:
                    request_cancel(run_id)
                    message = (
                        f"[PHOTONDESK_RUN_LIMIT] Runtime exceeded "
                        f"{self._max_run_seconds} seconds"
                    )
                    failed = self._store.fail_run(run_id, message)
                    if failed:
                        _publish_run_event(
                            run_id,
                            {"type": "failed", "run_id": run_id, "error": message},
                        )
                    self._terminate_run_process(run_id)

                timer = threading.Timer(self._max_run_seconds, timeout_run)
                timer.daemon = True
                timer.start()

                worker_error: str | None = None
                for raw_line in proc.stdout or ():
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        event = decode_event(line)
                        payload = asdict(event)
                    except Exception:
                        payload = {"type": "log", "level": "info", "message": line}
                    event_type = payload.get("type")
                    if event_type == "error":
                        worker_error = str(payload.get("message") or "Worker failed")
                        continue
                    if event_type == "result":
                        continue
                    if warmup_note and event_type == "progress" and payload.get("message"):
                        payload = {**payload, "message": f"{payload['message']} · {warmup_note}"}
                    emit_payload(payload)
                return_code = proc.wait()

                if is_run_cancelled(run_id):
                    return
                if return_code != 0 or worker_error:
                    raise RuntimeError(worker_error or f"Worker exited with code {return_code}")
                envelope = None
                if rts is not None:
                    envelope = json.loads((artifact / "rts.json").read_text(encoding="utf-8"))
                    envelope["files"] = _rts_files(artifact / "output")
                    if rts.get("resolved_source_sha256"):
                        envelope["resolved_source_sha256"] = rts["resolved_source_sha256"]
                    if rts["kind"] != "rts_test":
                        self._persist_rts_tables(run_id, envelope, log_entries, t0)
                        return
                result_path = artifact / "result.json"
                if not result_path.exists():
                    raise RuntimeError("Worker exited without a result artifact")
                from photontest.app_services.domain.models import ResultModel
                result_model = ResultModel.from_json(result_path.read_text(encoding="utf-8"))
                self._persist_result_model(
                    run_id, portfolio_config, spec, result_model, log_entries, t0,
                    provenance_warnings, rts=envelope,
                )
        except RunCancelledError:
            return
        except Exception as exc:
            if is_run_cancelled(run_id):
                return
            duration_ms = int((time.monotonic() - t0) * 1000)
            # An RTS refusal is the user's own script talking: show run_rts's text as is.
            error_msg = (str(exc) or type(exc).__name__)[:2000] if rts is not None else _public_run_error(exc, run_id)[1]
            self._store.fail_run(run_id, error_msg, duration_ms=duration_ms, logs=log_entries)
            _publish_run_event(run_id, {"type": "failed", "run_id": run_id, "error": error_msg})
        finally:
            if timer is not None:
                timer.cancel()
            if proc is not None and proc.poll() is None:
                self._terminate_owned_process_tree(proc)
            with self._process_lock:
                self._active_processes.pop(run_id, None)
            clear_cancel(run_id)
            self._slots.release()

    def _within_limit(self, run: dict) -> dict:
        """A finished run is kept: an hourly one above half the limit with daily values, one above the limit without some
        parts, the trades last. ``equity_series.note`` says so. Its key numbers are of the whole result."""
        size, limit, data = _json_bytes(run), self._max_result_bytes - 1_000, run["strategy_data"]  # room for the note
        if size > limit / 2 and run["equity_series"].get("is_intraday"):
            from photondesk.services.run_stats import daily_values

            series, trades, ends = daily_values(run["equity_series"], run["trades"])
            series["note"] = "The curves and the exposure show daily values, because this run is large. The key numbers come from every bar."
            data = {**data, "positions_count": None,
                    **({"leftover_cash": [data["leftover_cash"][bar] for bar in ends]} if data.get("leftover_cash") else {})}
            run = {**run, "equity_series": series, "trades": trades, "strategy_data": data}
            size = _json_bytes(run)

        def account(values):
            return {key: value for key, value in (values or {}).items() if not key.startswith("Strategy: ")}

        series, rts, whole, left_out = run["equity_series"], run["rts"], size, []
        for name, change in (
                ("the strategies' curves", {"equity_series": {**series, "strategy_percent": None, "curves": account(series["curves"]),
                                                              "exposure": account(series.get("exposure"))}}),
                ("the stats history", {"rts": {**rts, "tables": {k: v for k, v in rts["tables"].items() if k != "stats"}} if (rts or {}).get("tables") else rts}),
                ("the refused entries", {"strategy_data": {**data, "refused_entries": None}}),
                ("the target's orders and fills", {"target": None}), ("the trades", {"trades": []})):
            if size > limit and (less := _json_bytes({**run, **change})) < size:
                run, size = {**run, **change}, less
                left_out.append(name)
        if left_out:
            run["equity_series"]["note"] = (
                f"This run is too large to keep whole ({whole / 1e6:.0f} MB, the limit is {self._max_result_bytes / 1e6:.0f} MB). Left out: {', '.join(left_out)}. "
                "The key numbers come from the whole run. A larger PHOTONDESK_MAX_RESULT_BYTES keeps more. " + series.get("note", "")).strip()
        return run

    def _check_result_budget(self, payload: dict) -> None:
        payload_bytes = _json_bytes(payload)
        if payload_bytes > self._max_result_bytes:
            raise RunLimitError(
                f"[PHOTONDESK_RUN_LIMIT] Result is {payload_bytes} bytes; "
                f"limit is {self._max_result_bytes}. Increase PHOTONDESK_MAX_RESULT_BYTES explicitly."
            )
        database_bytes = self._store.estimated_database_bytes()
        if database_bytes + payload_bytes > self._max_database_bytes:
            raise RunLimitError(
                f"[PHOTONDESK_RUN_LIMIT] Database budget would exceed "
                f"{self._max_database_bytes} bytes; reclaim old runs or increase "
                "PHOTONDESK_MAX_DATABASE_BYTES explicitly."
            )

    def _persist_rts_tables(
        self, run_id: str, rts: dict, log_entries: list[dict], started_monotonic: float,
    ) -> None:
        """Store an RTS Optimize/Scan/Orders: its tables and files, no equity or trades."""
        from photondesk.services.run_receipt import _package_version

        duration_ms = int((time.monotonic() - started_monotonic) * 1000)
        rts = {**rts, "photontest_version": _package_version()}
        self._check_result_budget({"rts": rts})
        published = self._store.complete_run(
            run_id=run_id, metrics={}, equity_series=None, trades=[],
            duration_ms=duration_ms, logs=log_entries, rts=rts,
        )
        if published:
            _publish_run_event(run_id, {"type": "completed", "run_id": run_id})
            self._store.reclaim_terminal_runs(keep_latest=self._max_retained_runs)

    def _persist_result_model(
        self, run_id: str, portfolio_config: dict | None, spec, result_model,
        log_entries: list[dict], started_monotonic: float,
        warnings_list: list[str], rts: dict | None = None,
    ) -> None:
        """Apply the one PhotonDesk persistence/budget contract to any executor.

        An RTS Test has no portfolio config or spec, so it gets no receipt.
        """
        duration_ms = int((time.monotonic() - started_monotonic) * 1000)
        equity_series = _equity_series_from_result_model(result_model)
        trades = _normalize_trades(result_model.trades)
        raw_entry_signal_matches = getattr(result_model, "entry_signal_matches", None)
        entry_signal_matches = (
            int(raw_entry_signal_matches)
            if isinstance(raw_entry_signal_matches, int)
            else None
        )
        raw_target = getattr(result_model, "target", None)
        target = raw_target if isinstance(raw_target, dict) else None
        raw_benchmark_metrics = getattr(result_model, "benchmark_metrics", None)
        benchmark_metrics = (
            raw_benchmark_metrics
            if isinstance(raw_benchmark_metrics, dict)
            else None
        )
        from photondesk.services.run_receipt import _package_version, build_run_receipt
        # Keep the complete worker result, including its executed manifest and
        # run identity. Only replace trades with the normalized representation
        # that is persisted alongside the receipt.
        receipt_result = copy.copy(result_model)
        receipt_result.trades = trades
        receipt = build_run_receipt(
            run_id, portfolio_config, spec, receipt_result,
            warnings=warnings_list,
        ) if spec is not None else None
        if rts is not None:
            # An RTS Test has no receipt: keep the engine's metric states (PF = +inf
            # with no losing trade) and the version next to its data_used and funding total.
            rts = {**rts, "metric_states": getattr(result_model, "metric_states", None) or {},
                   "photontest_version": _package_version()}
        # Per-strategy engine output: the strategy drill-down reads these
        # instead of re-deriving statistics.
        raw_attribution = getattr(result_model, "pnl_attribution", None)
        raw_refusals = getattr(result_model, "refused_entries", None)
        strategy_data = {
            "strategy_metrics": _list_of_dicts(getattr(result_model, "strategy_metrics", None)),
            "strategy_metric_states": _list_of_dicts(getattr(result_model, "strategy_metric_states", None)),
            "positions_count": _dict_or_none(getattr(result_model, "positions_count", None)),
            "pnl_attribution": raw_attribution if isinstance(raw_attribution, dict) else None,
            "refused_entries": raw_refusals if isinstance(raw_refusals, list) else None,
        }
        leftover_cash = getattr(result_model, "leftover_cash", None)
        if isinstance(leftover_cash, list):
            strategy_data["leftover_cash"] = leftover_cash
        kept = self._within_limit({
            "metrics": result_model.portfolio_metrics,
            "benchmark_metrics": benchmark_metrics,
            "equity_series": equity_series,
            "trades": trades,
            "entry_signal_matches": entry_signal_matches,
            "target": target,
            "receipt": receipt,
            "rts": rts,
            "strategy_data": strategy_data,
        })
        self._check_result_budget(kept)
        published = self._store.complete_run(run_id=run_id, duration_ms=duration_ms, logs=log_entries, **kept)
        if published:
            _publish_run_event(run_id, {"type": "completed", "run_id": run_id})
            self._store.reclaim_terminal_runs(keep_latest=self._max_retained_runs)

    def _run_core(self, run_id: str, portfolio_config: dict) -> None:
        log_entries: list[dict] = []
        acquired = self._slots.acquire(blocking=False)
        if not acquired:
            self._store.fail_run(
                run_id,
                "[PHOTONDESK_RUN_LIMIT] Concurrent run limit reached; wait for an active run to finish",
            )
            return

        timer: threading.Timer | None = None

        def _timeout() -> None:
            request_cancel(run_id)
            self._store.fail_run(
                run_id,
                f"[PHOTONDESK_RUN_LIMIT] Runtime exceeded {self._max_run_seconds} seconds",
            )

        timer = threading.Timer(self._max_run_seconds, _timeout)
        timer.daemon = True
        timer.start()

        def emit(event):
            # Best-effort cancel boundary: if the user cancelled, stop pushing
            # work at the next engine event. The current native call still runs
            # to completion (can't be force-killed), but we abort here.
            if is_run_cancelled(run_id):
                raise RunCancelledError(run_id)
            ts = int(time.time() * 1000)
            d = asdict(event) if hasattr(event, '__dataclass_fields__') else event
            payload = {"run_id": run_id, **d}
            _publish_run_event(run_id, payload)
            if len(log_entries) < 500:
                log_entries.append({"ts": ts, **d})

        # Clear the cancel flag on EVERY terminal path (early-return, completed,
        # cancelled, failed) so the registry doesn't accumulate one entry per
        # cancelled run for the life of the server (mirrors the bounded
        # _run_replay). The outer try/finally is the single drop point.
        try:
            if is_run_cancelled(run_id):
                # Cancelled before the engine even started — the cancel route
                # already marked it + emitted the WS event; just drop the work.
                return

            if not self._store.mark_running(run_id):
                # Cancellation or restart recovery won before this worker began.
                return

            _publish_run_event(run_id, {"type": "started", "run_id": run_id})

            t0 = time.monotonic()
            try:
                adapter = _import_adapter()
                pc = adapter.PortfolioConfig.from_dict(portfolio_config)
                from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance
                data_provenance, provenance_warnings = check_portfolio_data_provenance(pc)
                for message in provenance_warnings:
                    emit({"type": "log", "level": "warning", "message": message})
                engine_options = dict(portfolio_config.get("engine_options", {}))
                engine_options["use_portfolio_config"] = True
                engine_options["portfolio_config_json"] = pc.to_json()
                engine_options.setdefault("engine", DEFAULT_ENGINE)
                engine_options.setdefault("include_pnl_attribution", False)
                engine_options.setdefault("include_refused_entries", False)
                benchmark = portfolio_config.get("benchmark_source")
                if benchmark:
                    engine_options["benchmark_source"] = benchmark

                spec = adapter.RunSpec(
                    portfolio_name=pc.name,
                    data_source=pc.data_source,
                    start_date=pc.start_date,
                    end_date=pc.end_date,
                    initial_capital=pc.initial_capital,
                    engine_options=engine_options,
                    data_provenance=data_provenance,
                )

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    warnings.simplefilter("ignore", ResourceWarning)  # Python's own clean-up, of whatever ran before
                    result_model = adapter.run_full_backtest(run_id, spec, emit)

                for w in caught:
                    emit({"type": "log", "level": "warning", "message": str(w.message)})

                self._persist_result_model(
                    run_id,
                    portfolio_config,
                    spec,
                    result_model,
                    log_entries,
                    t0,
                    [str(w.message) for w in caught] + provenance_warnings,
                )

            except RunCancelledError:
                # The cancel route already marked the run 'cancelled' + emitted
                # the WS event. Don't overwrite that with completed/failed — just
                # stop.
                return
            except Exception as e:
                if is_run_cancelled(run_id):
                    # A cancel raced with an engine error; treat as cancelled.
                    return
                duration_ms = int((time.monotonic() - t0) * 1000)
                error_code, error_msg = _public_run_error(e, run_id)
                diagnostic = build_diagnostic(
                    code=error_code,
                    explanation=error_msg,
                    surface="photondesk_run",
                    state_changed=True,
                    retryable=error_code in {
                        "PHOTONDESK_IO_ERROR",
                        "PHOTONDESK_RUN_FAILED",
                    },
                    remedy=(
                        "Correct the input and start a new run."
                        if error_code == "PHOTONDESK_INPUT_INVALID"
                        else "Review the run logs and local dependencies before retrying."
                    ),
                    correlation_id=run_id,
                    run_id=run_id,
                )
                emit({
                    "type": "error", "level": "error", "code": error_code,
                    "run_id": run_id, "message": error_msg,
                    "diagnostic": diagnostic,
                })
                self._store.fail_run(run_id, error_msg, duration_ms=duration_ms, logs=log_entries)
                _publish_run_event(run_id, {"type": "failed", "run_id": run_id, "error": error_msg})
        finally:
            if timer is not None:
                timer.cancel()
            clear_cancel(run_id)
            self._slots.release()
