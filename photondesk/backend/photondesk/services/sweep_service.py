"""Sweep orchestration: validation, config generation, parallel/serial execution."""

from __future__ import annotations

import hashlib
import json

import asyncio
import copy
import itertools
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from photondesk.models import (
    SweepOut, SweepSpec, SweepParam, SweepParamRange, SweepRunResult, SweepDetail,
)
from photondesk.services.sweep_store import SweepStore
from photondesk.services.run_store import RunStore
from photondesk.services.run_manager import RunManager
from photondesk.services.sweep_worker import run_combo

def _run_jobs_via_canonical_optimizer(jobs, workers: int) -> list:
    """Dispatch independent sweep jobs through the canonical worker runner.

    The research optimizer owns process-pool setup, while SweepService owns the
    sweep-specific config expansion, child-run persistence, and event contract.
    The serial fallback keeps the optional-core parity tests dependency-light.
    """
    try:
        from photontest.research.optimizer import run_independent_batch
    except ImportError:
        # PhotonDesk's optional-core parity tests install a minimal research stub.
        # Keep that dependency-light path serial and never resurrect a local pool.
        if workers != 1:
            raise
        return [job() for job in jobs]
    return run_independent_batch(jobs, workers=workers)

# Default cap on sweep worker processes. Each combo is an independent backtest, so
# they parallelize cleanly across cores; we cap to leave headroom for the API
# process and avoid oversubscription. Override via PHOTONDESK_SWEEP_WORKERS.
_DEFAULT_MAX_SWEEP_WORKERS = 4
# Keep the synchronous canonical dispatcher off the event loop for a bounded amount of work at a
# time. A batch is deliberately larger than one job to avoid creating a process pool per combo,
# but small enough that cancellation gets another chance promptly.
_CANONICAL_SWEEP_BATCH_SIZE = 8


def _resolve_worker_count(n_combos: int, override: int | None = None) -> int:
    """Resolve the worker process count for a sweep.

    Returns 1 (serial) for a single combo or when explicitly disabled; otherwise
    min(combos, cpu_count, cap). The cap comes from `override`, else the
    PHOTONDESK_SWEEP_WORKERS env var, else _DEFAULT_MAX_SWEEP_WORKERS.
    """
    if override is None:
        env = os.environ.get("PHOTONDESK_SWEEP_WORKERS")
        if env is not None:
            try:
                override = int(env)
            except ValueError:
                override = None
    cap = override if override is not None else _DEFAULT_MAX_SWEEP_WORKERS
    if cap <= 1 or n_combos <= 1:
        return 1
    cpu = max(1, os.cpu_count() or 1)
    return max(1, min(n_combos, cpu, cap))


async def _run_canonical_batch_in_thread(jobs: list, workers: int) -> list:
    """Run one canonical worker batch without blocking the FastAPI event loop.

    The dedicated thread owns creation of the canonical process pool. This keeps the Windows
    spawn concern local to the worker thread while allowing websocket delivery and cancellation
    polling to continue between bounded batches.
    """
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="photondesk-sweep") as executor:
        return await loop.run_in_executor(
            executor, _run_jobs_via_canonical_optimizer, jobs, workers,
        )


# --- Pure functions (used by service and exposed for testing) ---


def apply_overrides(config: dict, overrides: dict[str, Any]) -> dict:
    """Apply dot-path parameter overrides to a deep-copied config dict."""
    result = copy.deepcopy(config)
    for path, value in overrides.items():
        parts = path.split(".")
        target = result
        for part in parts[:-1]:
            if part.isdigit():
                target = target[int(part)]
            else:
                target = target[part]
        final = parts[-1]
        if final.isdigit():
            target[int(final)] = value
        else:
            target[final] = value
    return result


def expand_range(r: SweepParamRange) -> list[float]:
    """Expand a numeric range to a discrete list of values."""
    if r.step <= 0:
        raise ValueError("Range step must be positive.")
    value_count = math.floor((r.max - r.min) / r.step + 1e-9) + 1
    if value_count > 50:
        raise ValueError("Range must produce at most 50 values.")
    values: list[float] = []
    v = r.min
    while v <= r.max + r.step * 1e-9:  # tolerance for float rounding
        values.append(round(v, 10))
        v += r.step
    return values


def resolve_path(config: dict, path: str) -> bool:
    """Check if a dot-separated path resolves against config. Returns True if valid."""
    parts = path.split(".")
    target: Any = config
    for part in parts:
        try:
            if isinstance(target, list) and part.isdigit():
                target = target[int(part)]
            elif isinstance(target, dict):
                target = target[part]
            else:
                return False
        except (KeyError, IndexError, TypeError):
            return False
    return True


# Hard cap on resolved runs for any sweep (also the grid reject threshold).
_MAX_RUNS = 200
# Default seed so a `random` sweep without an explicit seed is still
# reproducible across re-derivations (get_sweep_detail, execute, validate).
_DEFAULT_SEED = 1337


def _param_values(p: SweepParam) -> list[Any]:
    """The discrete value list for one parameter (range expanded)."""
    if p.range is not None:
        return list(expand_range(p.range))
    return list(p.values or [])


def _full_grid(params: list[SweepParam]) -> list[dict[str, Any]]:
    """Full Cartesian product of all parameter values (the `grid` search)."""
    expanded: list[list[tuple[str, Any]]] = [
        [(p.path, v) for v in _param_values(p)] for p in params
    ]
    return [dict(combo) for combo in itertools.product(*expanded)]


def _grid_size(params: list[SweepParam]) -> int:
    """Count combinations without allocating the Cartesian product."""
    return math.prod(len(_param_values(param)) for param in params)


def _grid_item_at(params: list[SweepParam], index: int) -> dict[str, Any]:
    """Resolve one row of the Cartesian product from its flat index."""
    values = [_param_values(param) for param in params]
    indexes = [0] * len(values)
    for axis in range(len(values) - 1, -1, -1):
        indexes[axis] = index % len(values[axis])
        index //= len(values[axis])
    return {
        param.path: axis_values[value_index]
        for param, axis_values, value_index in zip(params, values, indexes)
    }


def _stride_keep_ends(values: list[Any], keep: int) -> list[Any]:
    """Subsample `values` down to ~`keep` entries, preserving both endpoints.

    Used by the `coarse` search so a dense axis is sampled evenly while still
    exercising its extremes.
    """
    n = len(values)
    if keep >= n or keep <= 1:
        return list(values) if keep >= n else [values[0], values[-1]]
    idxs = sorted({round(i * (n - 1) / (keep - 1)) for i in range(keep)})
    return [values[i] for i in idxs]


def _coarse_grid(params: list[SweepParam], max_runs: int) -> list[dict[str, Any]]:
    """Cartesian product over per-axis subsampled values, capped at max_runs.

    Each axis is strided (keeping its endpoints) so the product stays within
    `max_runs`; we shrink axes proportionally from the densest first until the
    product fits.
    """
    axes = [(p.path, _param_values(p)) for p in params]
    # Per-axis keep counts, initialized to the full length.
    keep = [len(v) for _, v in axes]

    def product_size(ks: list[int]) -> int:
        size = 1
        for k in ks:
            size *= max(1, k)
        return size

    # Greedily reduce the largest axis until the product fits the cap.
    while product_size(keep) > max_runs and any(k > 2 for k in keep):
        i = max(range(len(keep)), key=lambda j: keep[j])
        keep[i] = max(2, keep[i] - 1)

    expanded: list[list[tuple[str, Any]]] = []
    for (path, values), k in zip(axes, keep):
        sub = _stride_keep_ends(values, k)
        expanded.append([(path, v) for v in sub])
    return [dict(combo) for combo in itertools.product(*expanded)]


def _random_sample(
    params: list[SweepParam], max_runs: int, seed: int | None,
) -> list[dict[str, Any]]:
    """Sample `max_runs` distinct combos from the full grid (seeded).

    Returns the whole grid when it is no larger than `max_runs`.
    """
    grid_size = _grid_size(params)
    if grid_size <= max_runs:
        return _full_grid(params)
    rng = random.Random(_DEFAULT_SEED if seed is None else seed)
    return [_grid_item_at(params, index) for index in rng.sample(range(grid_size), max_runs)]


def generate_combinations(spec_or_params) -> list[dict[str, Any]]:
    """Generate the combos for a sweep, honoring its search strategy.

    Accepts a `SweepSpec` (search-aware) or a bare `list[SweepParam]`
    (treated as a full grid, for backward compatibility). For `random`/`coarse`
    the resolved combo count is capped at `max_runs` (default `_MAX_RUNS`).
    """
    if isinstance(spec_or_params, list):
        return _full_grid(spec_or_params)

    spec: SweepSpec = spec_or_params
    params = spec.params
    if spec.search == "grid":
        return _full_grid(params)

    cap = spec.max_runs if spec.max_runs is not None else _MAX_RUNS
    if spec.search == "random":
        return _random_sample(params, cap, spec.seed)
    if spec.search == "coarse":
        return _coarse_grid(params, cap)
    return _full_grid(params)


def extract_params_from_config(config: dict, paths: list[str]) -> dict[str, Any]:
    """Read each swept path's value out of a run's OWN stored config.

    This is the id-based (not positional) param mapping (L8): a sweep's results
    are joined to their params via the value the run actually used, so random
    sampling, coarse search, and out-of-order parallel completion all map
    correctly. Paths that don't resolve are omitted rather than raising.
    """
    out: dict[str, Any] = {}
    for path in paths:
        parts = path.split(".")
        target: Any = config
        ok = True
        for part in parts:
            try:
                if isinstance(target, list) and part.isdigit():
                    target = target[int(part)]
                elif isinstance(target, dict):
                    target = target[part]
                else:
                    ok = False
                    break
            except (KeyError, IndexError, TypeError):
                ok = False
                break
        if ok:
            out[path] = target
    return out


def _metric_value(r: SweepRunResult, sort_by: str) -> float | None:
    """The finite objective value for a run, or None when it has no usable metric.

    A run whose metrics are missing, lack the sort key, or carry a non-finite
    (NaN/inf) value has NO valid objective — it must never rank as best.
    """
    if r.metrics is None or sort_by not in r.metrics:
        return None
    v = r.metrics[sort_by]
    if not isinstance(v, (int, float)):
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def rank_run_results(
    run_results: list[SweepRunResult], sort_by: str, ascending: bool,
) -> list[SweepRunResult]:
    """Rank sweep runs best-first, pushing failed/missing-metric runs to the BOTTOM.

    §2.4.b: the legacy ``sort_key`` mapped a missing metric to ``+inf`` and then
    sorted with ``reverse=True`` when maximizing, which floated failed/NaN runs to
    the TOP — so an errored run could be reported as the best. Here a run with no
    finite objective is always ordered LAST regardless of direction; runs WITH a
    finite objective are ordered by it (descending when maximizing, ascending when
    minimizing). Stable sort preserves input order within ties.
    """
    valued = [(r, _metric_value(r, sort_by)) for r in run_results]
    # Primary key: valid runs (0) before invalid (1) — invalid always sinks.
    # Secondary key: the objective, negated when maximizing so a plain ascending
    # sort puts the best first. Invalid runs use 0.0 (never compared across the
    # validity boundary, so their value is irrelevant).
    def key(item):
        r, v = item
        if v is None:
            return (1, 0.0)
        return (0, v if ascending else -v)

    return [r for r, _ in sorted(valued, key=key)]


def validate_sweep_spec(spec: SweepSpec, base_config: dict) -> list[str]:
    """Validate a SweepSpec against a base config. Returns list of error messages."""
    errors: list[str] = []

    if not spec.params:
        errors.append("At least 1 parameter is required.")
        return errors

    # Check duplicate paths
    paths = [p.path for p in spec.params]
    if len(paths) != len(set(paths)):
        errors.append("Duplicate parameter paths are not allowed.")

    for p in spec.params:
        # Exactly one of values or range
        has_values = p.values is not None
        has_range = p.range is not None
        if has_values and has_range:
            errors.append(f"Parameter '{p.path}': specify one of 'values' or 'range', not both.")
        elif not has_values and not has_range:
            errors.append(f"Parameter '{p.path}': must specify 'values' or 'range'.")

        # Path resolution
        if not resolve_path(base_config, p.path):
            errors.append(f"Parameter path '{p.path}' does not resolve against the config.")

        # Range validation
        if has_range:
            r = p.range
            if r.min >= r.max:
                errors.append(f"Parameter '{p.path}': range min must be less than max.")
            else:
                try:
                    expanded = expand_range(r)
                except ValueError as exc:
                    errors.append(f"Parameter '{p.path}': {exc}")
                else:
                    if len(expanded) < 2:
                        errors.append(f"Parameter '{p.path}': range must produce at least 2 values.")

        # Values validation
        if has_values:
            if len(p.values) < 2:
                errors.append(f"Parameter '{p.path}': must have at least 2 values.")

    # Total combinations check (search-aware, L8).
    if not errors:
        grid_size = _grid_size(spec.params)
        if spec.search == "grid":
            if grid_size < 2:
                errors.append(f"Sweep must produce at least 2 runs, got {grid_size}.")
            if grid_size > _MAX_RUNS:
                errors.append(
                    f"Grid search produces {grid_size} runs, exceeding the limit of "
                    f"{_MAX_RUNS}. Reduce the value lists, or switch to 'random' or "
                    f"'coarse' search to sample a subset."
                )
        else:
            # random / coarse: the cap (max_runs) bounds the actual runs.
            cap = spec.max_runs if spec.max_runs is not None else _MAX_RUNS
            if cap < 2:
                errors.append(
                    f"{spec.search.capitalize()} search must allow at least 2 runs "
                    f"(max_runs={cap})."
                )
            if cap > _MAX_RUNS:
                errors.append(
                    f"{spec.search.capitalize()} search max_runs={cap} exceeds the "
                    f"limit of {_MAX_RUNS}."
                )
            if grid_size < 2:
                errors.append(f"Sweep must produce at least 2 runs, got {grid_size}.")

    return errors


# --- Sweep event pub/sub ---

# Bounded subscriber queues (L5): cap each WS subscriber's queue so a slow client
# can't leak memory under a fast-producing sweep; drop the OLDEST event on
# overflow so the latest progress (and the terminal event) always survives.
_SWEEP_QUEUE_MAXSIZE = 1000

_sweep_subscribers: dict[str, list[asyncio.Queue]] = {}


def subscribe_sweep(sweep_id: str) -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=_SWEEP_QUEUE_MAXSIZE)
    _sweep_subscribers.setdefault(sweep_id, []).append(q)
    return q


def unsubscribe_sweep(sweep_id: str, q: asyncio.Queue) -> None:
    subs = _sweep_subscribers.get(sweep_id, [])
    if q in subs:
        subs.remove(q)
    if not subs:
        _sweep_subscribers.pop(sweep_id, None)


def _publish_sweep_event(sweep_id: str, event: dict) -> None:
    for q in _sweep_subscribers.get(sweep_id, []):
        while True:
            try:
                q.put_nowait(event)
                break
            except asyncio.QueueFull:
                try:
                    q.get_nowait()  # evict oldest, then retry
                except asyncio.QueueEmpty:
                    break


# --- Service ---


# SweepService remains a public compatibility workflow alongside OptimizationService. They share
# the canonical independent-job dispatcher, but their user-facing contracts are intentionally
# different: sweeps accept raw positional config paths (including ``strategies.0.<var>``), persist
# every child RunStore row with its concrete variant, and stream sweep/run events. OptimizationService
# uses the research optimizer's target namespace and trial/provenance lifecycle. Routing sweeps
# through OptimizationService would therefore change supported paths, persistence timing, cancellation,
# and the websocket payloads. Keep the parity test for shared grid semantics while those contracts
# remain separate.
class SweepService:
    def __init__(
        self,
        sweep_store: SweepStore,
        run_store: RunStore,
        run_manager: RunManager,
        max_workers: int | None = None,
        experiment_store=None,
    ) -> None:
        self._sweep_store = sweep_store
        self._run_store = run_store
        self._run_manager = run_manager
        # None -> resolve from env/default at execution time. An explicit int (incl.
        # 1 to force serial) overrides. Tests can pin this for determinism.
        self._max_workers = max_workers
        self._experiment_store = experiment_store

    def create_sweep(
        self, session_id: str, base_config: dict, sweep_spec: SweepSpec,
    ) -> SweepOut:
        """Validate and create a sweep. Does NOT start execution."""
        errors = validate_sweep_spec(sweep_spec, base_config)
        if errors:
            raise ValueError("; ".join(errors))

        # Search-aware (L8): grid -> full Cartesian; random/coarse -> a capped,
        # deterministic subset. Seeded sampling means create/execute/detail all
        # re-derive the SAME combos for the same spec.
        combos = generate_combinations(sweep_spec)
        sweep = self._sweep_store.create(
            session_id=session_id,
            sweep_spec=sweep_spec.model_dump(),
            total_runs=len(combos),
        )
        return sweep

    async def execute_sweep(self, sweep_id: str, session_id: str, base_config: dict, sweep_spec: SweepSpec) -> None:
        """Execute a sweep and persist a terminal failure if any stage raises."""
        try:
            await self._execute_sweep(sweep_id, session_id, base_config, sweep_spec)
        except Exception as exc:
            sweep = self._sweep_store.get(sweep_id)
            if sweep is not None and sweep.status in {"cancelled", "interrupted"}:
                return
            self._run_store.cancel_pending_runs_for_sweep(sweep_id)
            self._sweep_store.update_status(sweep_id, "failed")
            _publish_sweep_event(sweep_id, {
                "type": "sweep_completed", "sweep_id": sweep_id,
                "status": "failed", "error": str(exc), "best_run_id": None,
            })

    async def _execute_sweep(self, sweep_id: str, session_id: str, base_config: dict, sweep_spec: SweepSpec) -> None:
        """Execute the sweep through the canonical independent-job dispatcher.

        Sweep-specific config expansion, RunStore persistence, progress events,
        and cancellation remain in the parent. Only the pure, picklable
        ``run_combo`` computation crosses the canonical worker boundary.
        """
        # ENTRY transition is compare-and-set: a cancel delivered in the 'pending'
        # window (DELETE route flips 'cancelled' before this background task runs)
        # must NOT be clobbered back to 'running'. If the cancel already won,
        # short-circuit to the cancelled-terminal path without computing any combo (R1.4).
        if self._sweep_store.start_running_cas(sweep_id) == "cancelled":
            _publish_sweep_event(sweep_id, {"type": "sweep_cancelled", "sweep_id": sweep_id})
            return
        combos = generate_combinations(sweep_spec)

        _publish_sweep_event(sweep_id, {
            "type": "sweep_started", "sweep_id": sweep_id, "total_runs": len(combos),
        })

        # §2.4.a: best-run tracking is LOCAL to THIS execution, never an instance
        # singleton. SweepService is a process-wide singleton (main.py), so two
        # concurrent sweeps sharing ``self._best`` would corrupt each other's best.
        # The dict is threaded through the execution paths and _record_payload.
        #
        best = {"run_id": None, "val": None}

        workers = _resolve_worker_count(len(combos), self._max_workers)
        # All compute goes through the canonical research worker dispatcher;
        # this service retains the surrounding sweep lifecycle.
        cancelled = await self._execute_via_canonical_optimizer(
            sweep_id, session_id, base_config, sweep_spec, combos, workers, best
        )
        if cancelled:
            _publish_sweep_event(sweep_id, {"type": "sweep_cancelled", "sweep_id": sweep_id})
            return

        # Set best run
        if best["run_id"]:
            self._sweep_store.set_best_run(sweep_id, best["run_id"])

        # Determine final status
        final_sweep = self._sweep_store.get(sweep_id)
        if final_sweep.status == "cancelled":
            return

        if final_sweep.failed_runs > 0 and final_sweep.completed_runs > 0:
            final_status = "partial"
        elif final_sweep.completed_runs == 0:
            final_status = "failed" if final_sweep.failed_runs > 0 else "partial"
        else:
            final_status = "completed"

        self._sweep_store.update_status(sweep_id, final_status)
        if self._experiment_store is not None and final_status == "completed":
            runs = self._run_store.list_runs_for_sweep(sweep_id)
            trials = [
                self._experiment_store.trial_reference(run, trial_id=f"{sweep_id}:{run.run_number}")
                for run in runs
                if run.status == "completed"
            ]
            if trials:
                strategy_hash = hashlib.sha256(
                    json.dumps(base_config.get("strategies", []), sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                self._experiment_store.record_workflow(
                    experiment_type="sweep",
                    workflow_id=sweep_id,
                    config=sweep_spec.model_dump(),
                    trial_runs=trials,
                    strategy_hash=strategy_hash,
                    data_fingerprint=hashlib.sha256(
                        json.dumps(sorted({item["data_sha256"] for item in trials})).encode()
                    ).hexdigest(),
                    code_identity=hashlib.sha256(
                        json.dumps(sorted({item["code_sha256"] for item in trials})).encode()
                    ).hexdigest(),
                    full_metrics=(
                        next((run.metrics for run in runs if run.id == best["run_id"]), None)
                        or {}
                    ),
                )
        _publish_sweep_event(sweep_id, {
            "type": "sweep_completed", "sweep_id": sweep_id,
            "status": final_status, "best_run_id": best["run_id"],
        })

    def _is_cancelled(self, sweep_id: str) -> bool:
        sweep = self._sweep_store.get(sweep_id)
        return bool(sweep and sweep.status == "cancelled")

    def _record_payload(
        self,
        sweep_id: str,
        run_id: str,
        run_index: int,
        payload: dict,
        sort_by: str,
        sort_ascending: bool,
        best: dict,
    ) -> None:
        """Persist one combo's result + publish its event + update best-run.

        Runs in the PARENT process (DB writes serialized through run_store). The
        payload is the picklable dict returned by `run_combo` (or built from a
        serial RunOut). ``best`` is the per-execution best tracker (§2.4.a),
        passed in so two concurrent sweeps never share best state.
        """
        if payload.get("status") == "completed":
            metrics = payload.get("metrics") or {}
            self._run_store.complete_run(
                run_id=run_id,
                metrics=metrics,
                equity_series=payload.get("equity_series") or {},
                trades=payload.get("trades") or [],
                duration_ms=payload.get("duration_ms") or 0,
                logs=[
                    {"level": "warning", "message": message}
                    for message in payload.get("warnings") or []
                ],
                receipt=payload.get("receipt"),
            )
            self._sweep_store.increment_completed(sweep_id)
            _publish_sweep_event(sweep_id, {
                "type": "run_completed", "sweep_id": sweep_id,
                "run_id": run_id, "run_index": run_index, "metrics": metrics,
            })
            val = metrics.get(sort_by)
            # §2.4.b (live path): only a finite objective can be the best — a
            # missing or NaN/inf metric must never win the best slot.
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                best_val = best["val"]
                if best_val is None or (
                    (not sort_ascending and val > best_val) or
                    (sort_ascending and val < best_val)
                ):
                    best["val"] = val
                    best["run_id"] = run_id
        else:
            self._run_store.fail_run(
                run_id,
                payload.get("error") or "Unknown error",
                duration_ms=payload.get("duration_ms") or 0,
                logs=[],
            )
            self._sweep_store.increment_failed(sweep_id)
            _publish_sweep_event(sweep_id, {
                "type": "run_failed", "sweep_id": sweep_id,
                "run_id": run_id, "run_index": run_index,
                "error": payload.get("error") or "Unknown error",
            })

    async def _execute_via_canonical_optimizer(
        self, sweep_id: str, session_id: str, base_config: dict,
        sweep_spec: SweepSpec, combos: list[dict], workers: int, best: dict,
    ) -> bool:
        """Run the sweep contract through the canonical worker dispatcher."""
        from functools import partial

        sort_by = sweep_spec.sort_by
        sort_ascending = sweep_spec.sort_ascending
        run_meta: list[tuple[str, int, dict]] = []
        for i, combo in enumerate(combos):
            if self._is_cancelled(sweep_id):
                return True
            variant_config = apply_overrides(base_config, combo)
            data_source = variant_config.get("data_source", "demo_etf")
            run = self._run_store.create_run(session_id, variant_config, data_source, sweep_id=sweep_id)
            run_meta.append((run.id, i, variant_config))
            _publish_sweep_event(sweep_id, {
                "type": "run_started", "sweep_id": sweep_id,
                "run_id": run.id, "run_index": i, "total_runs": len(combos),
                "params": combo,
            })

        jobs = [partial(run_combo, run_id, cfg) for run_id, _idx, cfg in run_meta]
        if workers <= 1:
            # One canonical dispatch per item keeps cancellation responsive and
            # preserves the old streaming event contract.
            for (run_id, run_index, _cfg), job in zip(run_meta, jobs):
                if self._is_cancelled(sweep_id):
                    return True
                payload = (await asyncio.to_thread(
                    _run_jobs_via_canonical_optimizer, [job], 1,
                ))[0]
                if self._is_cancelled(sweep_id):
                    return True
                self._record_payload(
                    sweep_id, run_id, run_index, payload,
                    sort_by, sort_ascending, best,
                )
            return False

        # The canonical dispatcher is synchronous. Run bounded batches in a dedicated thread so
        # the FastAPI event loop remains available for websocket events and cancel_sweep(). The
        # cancellation check between batches intentionally abandons every not-yet-submitted batch.
        batch_size = max(1, min(_CANONICAL_SWEEP_BATCH_SIZE, len(jobs)))
        for start in range(0, len(jobs), batch_size):
            if self._is_cancelled(sweep_id):
                return True
            batch_meta = run_meta[start:start + batch_size]
            batch_jobs = jobs[start:start + batch_size]
            payloads = await _run_canonical_batch_in_thread(batch_jobs, workers)
            if self._is_cancelled(sweep_id):
                return True
            for (run_id, run_index, _cfg), payload in zip(batch_meta, payloads):
                self._record_payload(
                    sweep_id, run_id, run_index, payload,
                    sort_by, sort_ascending, best,
                )
        return self._is_cancelled(sweep_id)
    def cancel_sweep(self, sweep_id: str) -> SweepOut:
        """Cancel a running sweep and cascade cancellation to its children."""
        sweep = self._sweep_store.get(sweep_id)
        if sweep is None:
            raise ValueError("Sweep not found")
        if sweep.status in ("completed", "partial", "failed", "cancelled", "interrupted"):
            raise ValueError(f"Cannot cancel sweep with status '{sweep.status}'")
        self._sweep_store.update_status(sweep_id, "cancelled")
        # Cascade: flip every non-terminal child to 'cancelled' so the parallel
        # path's up-front-created combos never linger as orphaned 'pending'.
        self._run_store.cancel_pending_runs_for_sweep(sweep_id)
        return self._sweep_store.get(sweep_id)

    def get_sweep_detail(self, sweep_id: str, session_id: str) -> SweepDetail | None:
        """Get sweep with all run results."""
        sweep = self._sweep_store.get(sweep_id)
        if sweep is None or sweep.session_id != session_id or sweep.sweep_spec.get("kind") in {"robust", "signal"}:
            return None

        runs = self._run_store.list_runs_for_sweep(sweep_id)
        if sweep.sweep_spec.get("kind") in {"script", "alone"}:
            return SweepDetail(sweep=sweep, runs=[SweepRunResult(
                run_id=run.id, run_number=run.run_number, status=run.status,
                params=(run.portfolio_config or {}).get("script_numbers", {}),
                metrics=run.metrics, duration_ms=run.duration_ms,
            ) for run in runs])
        spec = SweepSpec(**sweep.sweep_spec)
        # id-based (not positional) param mapping (L8): read each run's swept
        # params back out of its OWN stored config. Robust to random/coarse
        # sampling and out-of-order parallel completion, where the run order no
        # longer matches the combo-generation order. Falls back to {} when a
        # run has no stored config (legacy rows).
        swept_paths = [p.path for p in spec.params]

        run_results: list[SweepRunResult] = []
        for run in runs:
            params = (
                extract_params_from_config(run.portfolio_config, swept_paths)
                if run.portfolio_config else {}
            )
            run_results.append(SweepRunResult(
                run_id=run.id,
                run_number=run.run_number,
                status=run.status,
                params=params,
                metrics=run.metrics,
                duration_ms=run.duration_ms,
            ))

        # Sort by the sweep's sort_by metric. §2.4.b: failed/missing/NaN-metric
        # runs are pushed to the BOTTOM (never floated to the top as best).
        run_results = rank_run_results(run_results, spec.sort_by, spec.sort_ascending)

        return SweepDetail(sweep=sweep, runs=run_results)
