"""Optimization orchestration: core-driven, parallel, persisted (§4.a/§4.b).

The service is the PhotonDesk heart of §4.a/§4.b: it builds the ``ParamSpace`` + objective, drives
the headless research-core optimizer (defaulting to the fast in-process path, §5.2, passing
``n_workers`` to the core which owns the process pool), persists per-trial summaries + the best run
into ``runs`` (tagged ``optimization_id``), and publishes WS progress mirroring ``SweepService``'s
pub/sub. It also runs the overfitting gate when requested (§4.e) via the PURE half of the dual gate
API — feeding ``overfitting_gate_result(...)`` from ``capture_returns`` trials held in memory (NO
caller-side matrix building) — with an honest cross-session N from the core ``TrialRegistry``.

The durable ``run_overfitting_gate(optimization_id)`` MCP form is NOT used here: this service holds
the in-memory ``OptimizeResult`` and calls the pure fn directly; the id form is for reloading a
persisted result.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from photondesk.config import DATA_DIR
from photondesk.models import OptimizeSpec, OptimizeParam, SweepParamRange
from photondesk.services.optimization_store import OptimizationStore, OptimizationOut
from photondesk.services.run_store import RunStore
from photondesk.services.run_manager import RunManager, _import_adapter
from photondesk.services.research_core import import_research
from photondesk.services.sweep_service import expand_range


logger = logging.getLogger(__name__)


# The PURE overfitting gate + its serializer are bound as module-level symbols (lazy import of the
# real core) so tests can monkeypatch ``overfitting_gate_result`` to SPY the n_trials_override —
# never to fake the verdict. Default behaviour is always the REAL core pure gate.
def _bind_overfitting_gate():
    """Resolve (overfitting_gate_result, serialize_overfit_gate) from the research core."""
    from photontest.research.overfitting_gate import (
        overfitting_gate_result as _gate, serialize_overfit_gate as _ser,
    )
    return _gate, _ser


def overfitting_gate_result(result, **kwargs):
    """Module-level proxy to the REAL pure core gate (lazy-bound). Tests monkeypatch THIS symbol to
    spy ``n_trials_override``; production threads straight through to the core."""
    gate, _ = _bind_overfitting_gate()
    return gate(result, **kwargs)


def serialize_overfit_gate(g) -> dict:
    _, ser = _bind_overfitting_gate()
    return ser(g)


def _trial_registry(path: Path | None = None):
    """Open the durable cross-session ``TrialRegistry`` (honest-N store). Lazy import keeps the
    photontest core out of module scope so the backend boots without it installed."""
    from photontest.research.trial_registry import TrialRegistry
    if path is None:
        path = Path(
            os.environ.get("PHOTONDESK_TRIAL_REGISTRY_PATH")
            or os.environ.get("PHOTONTEST_TRIAL_REGISTRY_PATH")
            or str(DATA_DIR / "trial_registry.db")
        )
    return TrialRegistry(path)


# --------------------------------------------------------------------------- param space


def _param_values(p: OptimizeParam) -> list:
    """Discrete value list for one optimize param (range expanded, else literal values)."""
    if p.range is not None:
        return list(expand_range(p.range))
    return list(p.values or [])


def build_param_space(spec: OptimizeSpec) -> "tuple[dict, dict]":
    """Expand an ``OptimizeSpec`` into the core ``(param_space, param_targets)`` pair.

    ``param_space[path] = [values...]`` (range expanded via the shared sweep helper). ``param_targets``
    classifies each path as ``"engine_option"`` (prefix ``engine.`` or a bare key) or ``"strategy_var"``
    (prefix ``strategy.``) per §4.a, reusing the core ``parse_param_target`` so routing matches the
    build fn. Raises ``ValueError`` on an empty space or a param that declares neither values nor a
    range."""
    from photontest.research.types import parse_param_target

    if not spec.params:
        raise ValueError("OptimizeSpec.params must be non-empty")
    param_space: dict[str, list] = {}
    param_targets: dict[str, str] = {}
    for p in spec.params:
        vals = _param_values(p)
        if not vals:
            raise ValueError(f"param {p.path!r} must specify a non-empty 'values' or a 'range'")
        param_space[p.path] = vals
        param_targets[p.path] = parse_param_target(p.path).kind
    return param_space, param_targets


def _total_trials(spec: OptimizeSpec, param_space: dict) -> int:
    """Trial count for the spec: grid -> product of axis lengths (capped at max_trials); otherwise
    ``min(n_iter, max_trials)``."""
    if spec.method == "grid":
        size = 1
        for vals in param_space.values():
            size *= max(1, len(vals))
        return min(size, spec.max_trials)
    return min(spec.n_iter, spec.max_trials)


def _strategy_identity(base_config: dict) -> dict:
    """Stable strategy identity for the honest-N registry key: the portfolio's strategies (the part
    of the config the param-space sweeps over), independent of the swept data window."""
    return {
        "strategies": (base_config or {}).get("strategies", []),
        "engine_options": (base_config or {}).get("engine_options", {}),
    }


def _data_identity(base_config: dict) -> dict:
    """Stable data identity for the honest-N registry key: the data source + date window the trials
    were scored on, so a re-run on the SAME data accumulates N (and a different window does not)."""
    cfg = base_config or {}
    return {
        "data_source": cfg.get("data_source"),
        "start_date": cfg.get("start_date"),
        "end_date": cfg.get("end_date"),
    }


# --------------------------------------------------------------------------- IS/OOS summaries


def _split_metric_samples(metrics: dict) -> "tuple[dict, dict, dict]":
    """Split a flat metric dict into honest full, IS, and OOS samples.

    Keys suffixed ``_is`` / ``_oos`` (case-insensitive) are routed to the respective side under their
    bare name (e.g. ``Sharpe_is`` -> ``is["Sharpe"]``). This is the §5.1 pairing source: the grouped
    output is ``{metric: {"is": .., "oos": ..}}`` so every persisted trial exposes paired IS/OOS
    values. Unsuffixed metrics are full-sample values and must never be relabeled OOS."""
    is_metrics: dict = {}
    oos_metrics: dict = {}
    full_metrics: dict = {}
    for key, val in (metrics or {}).items():
        low = str(key).lower()
        if low.endswith("_oos"):
            oos_metrics[key[:-4]] = val
        elif low.endswith("_is"):
            is_metrics[key[:-3]] = val
        else:
            full_metrics[key] = val
    return full_metrics, is_metrics, oos_metrics


# --------------------------------------------------------------------------- pub/sub

# Bounded subscriber queues (mirrors SweepService): cap each WS subscriber's queue so a slow client
# can't leak memory under a fast-producing optimization; drop the OLDEST event on overflow so the
# latest progress (and the terminal event) always survive.
_OPT_QUEUE_MAXSIZE = 1000

_opt_subscribers: dict[str, list[asyncio.Queue]] = {}


def subscribe_optimization(opt_id: str) -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=_OPT_QUEUE_MAXSIZE)
    _opt_subscribers.setdefault(opt_id, []).append(q)
    return q


def unsubscribe_optimization(opt_id: str, q: asyncio.Queue) -> None:
    subs = _opt_subscribers.get(opt_id, [])
    if q in subs:
        subs.remove(q)
    if not subs:
        _opt_subscribers.pop(opt_id, None)


def _publish_optimization_event(opt_id: str, event: dict) -> None:
    for q in _opt_subscribers.get(opt_id, []):
        while True:
            try:
                q.put_nowait(event)
                break
            except asyncio.QueueFull:
                try:
                    q.get_nowait()  # evict oldest, then retry
                except asyncio.QueueEmpty:
                    break


# --------------------------------------------------------------------------- service


class OptimizationService:
    def __init__(
        self,
        opt_store: OptimizationStore,
        run_store: RunStore,
        run_manager: RunManager,
        max_workers: int | None = None,
        trial_registry: Any = None,
        experiment_store: Any = None,
    ) -> None:
        self._opt_store = opt_store
        self._run_store = run_store
        self._run_manager = run_manager
        # None -> resolve from env/default at execution time. An explicit int (incl. 1 to force
        # serial) overrides. Threaded straight to the core optimizer, which owns the pool.
        self._max_workers = max_workers
        # The honest-N cross-session trial registry (core TrialRegistry). None -> open the durable
        # store lazily at the default path on first use.
        self._trial_registry = trial_registry
        # The cross-run EXPERIMENT leaderboard store (§4.f). None -> skip auto-record (so existing
        # tests / headless callers stay unaffected); main.py injects the SQLite-backed store.
        self._experiment_store = experiment_store

    # --- create ---

    def create(
        self, session_id: str, base_config: dict, spec: OptimizeSpec,
    ) -> OptimizationOut:
        """Build the param space, count total trials, persist a pending optimization. No execution."""
        from photondesk.models import validate_objective_label

        validate_objective_label(spec.objective)
        param_space, _targets = build_param_space(spec)
        total = _total_trials(spec, param_space)
        from photontest.research.provenance import build_research_provenance
        provenance = build_research_provenance(
            kind="optimization",
            source={"portfolio_config": base_config},
            controls={
                "method": spec.method, "seed": spec.seed,
                "objective": spec.objective, "direction": spec.direction,
                "search_space": param_space,
                "constraints": {
                    "max_trials": spec.max_trials, "n_iter": spec.n_iter,
                    "n_workers": spec.n_workers,
                },
                "windows": {
                    "start": base_config.get("start_date"), "end": base_config.get("end_date"),
                },
                "cost_model_identity": base_config.get("engine_options", {}),
            },
        )
        return self._opt_store.create(
            session_id, spec.model_dump(), total, research_provenance=provenance
        )

    # --- summaries ---

    def _trial_summary_for(self, trial) -> dict:
        """Compact JSON-safe per-trial summary carrying ``trial_id``, ``config``, ``objective``,
        ``status`` and a ``metrics`` block with §5.1 PAIRED IS/OOS values grouped by metric
        (``{"Sharpe": {"is": .., "oos": ..}}``) — never OOS-only."""
        from photontest.research.reporting import _jsonable, sample_metrics

        full_metrics, is_metrics, oos_metrics = _split_metric_samples(
            getattr(trial, "metrics", None) or {}
        )
        summary = {
            "trial_id": int(trial.trial_id),
            "config": {k: _jsonable(v) for k, v in (trial.config or {}).items()},
            "objective": _jsonable(trial.objective),
            "status": trial.status,
            "metrics": sample_metrics(full_metrics, is_metrics, oos_metrics),
        }
        if getattr(trial, "error", None):
            summary["error"] = str(trial.error)
        return summary

    # --- execute ---

    async def execute(
        self,
        opt_id: str,
        session_id: str,
        base_config: dict,
        spec: OptimizeSpec,
        *,
        resume: bool = False,
    ) -> None:
        """Run the optimization: drive the research core, persist trials + best run, run the gate.

        Cancellation is COOPERATIVE: the DELETE route flips the row to ``cancelled``; a
        ``should_cancel`` hook threaded into the core polls that flag and stops the running sweep
        within a trial or two (the backend flag alone cannot stop the core). The terminal status is
        compare-and-set so a late ``completed`` never clobbers a ``cancelled``, and the whole
        post-core block is wrapped in try/finally so an exception there lands ``failed`` instead of
        leaving the row stuck on ``running`` (P1.11/P1.12).

        The ENTRY transition to ``running`` is itself compare-and-set: a cancel delivered in the
        ``pending`` window (DELETE route flips ``cancelled`` before this background task runs) must NOT
        be clobbered back to ``running``. If the cancel already won, short-circuit to the
        cancelled-terminal path without ever driving the core (R1.4)."""
        entry_status = self._opt_store.start_running_cas(opt_id)
        if entry_status in {"cancelled", "interrupted"}:
            if entry_status == "cancelled":
                self._publish_terminal(opt_id, "cancelled", best_run_id=None)
            return
        param_space, param_targets = build_param_space(spec)
        _publish_optimization_event(opt_id, {
            "type": "optimization_started", "optimization_id": opt_id,
            "total_trials": _total_trials(spec, param_space),
        })

        def _should_cancel() -> bool:
            row = self._opt_store.get(opt_id)
            return row is not None and row.status in {"cancelled", "interrupted"}

        loop = asyncio.get_running_loop()
        streamed_trial_ids: set[int] = set()
        evaluated_ok = 0
        evaluated_failed = 0

        def _on_trial_complete(trial) -> None:
            """Bridge genuine core progress back to the owning event loop."""
            nonlocal evaluated_ok, evaluated_failed
            trial_id = int(trial.trial_id)
            streamed_trial_ids.add(trial_id)
            if trial.status == "ok":
                evaluated_ok += 1
                event = {
                    "type": "trial_completed",
                    "optimization_id": opt_id,
                    "trial_id": trial_id,
                    "objective": trial.objective,
                    "completed_trials": evaluated_ok,
                }
            else:
                evaluated_failed += 1
                event = {
                    "type": "trial_failed",
                    "optimization_id": opt_id,
                    "trial_id": trial_id,
                    "status": trial.status,
                    "failed_trials": evaluated_failed,
                }
            loop.call_soon_threadsafe(_publish_optimization_event, opt_id, event)

        try:
            result = await asyncio.to_thread(
                self._run_core,
                base_config,
                param_space,
                param_targets,
                spec,
                _should_cancel,
                _on_trial_complete,
                opt_id,
                resume,
            )
        except Exception as exc:  # construction/data/build failure before any trial ran
            logger.exception("optimization %s failed", opt_id)
            interrupted = self._opt_store.get(opt_id)
            if interrupted is not None and interrupted.status == "interrupted":
                self._set_journal_status_if_present(opt_id, "interrupted")
                return
            self._set_journal_status_if_present(opt_id, "failed")
            effective = self._opt_store.set_terminal_status_cas(opt_id, "failed", str(exc))
            if effective == "interrupted":
                self._set_journal_status_if_present(opt_id, "interrupted")
                return
            self._publish_terminal(opt_id, effective, best_run_id=None, error=str(exc))
            return

        # Shutdown interruption keeps the resumable state and must survive this late worker return.
        current = self._opt_store.get(opt_id)
        if current is not None and current.status == "interrupted":
            self._set_journal_status_if_present(opt_id, "interrupted")
            return
        # The core stopped early on a user cancel: don't persist/gate a half-sweep as completed.
        if getattr(result, "cancelled", False) or _should_cancel():
            self._set_journal_status_if_present(opt_id, "cancelled")
            self._opt_store.set_terminal_status_cas(opt_id, "cancelled")
            self._publish_terminal(opt_id, "cancelled", best_run_id=None)
            return

        terminal = "completed"
        best_run_id: str | None = None
        error: str | None = None
        try:
            best_run_id = self._persist_trials(
                opt_id,
                session_id,
                base_config,
                result,
                spec,
                streamed_trial_ids=streamed_trial_ids,
            )

            n_trials = None
            if spec.overfit_gate:
                n_trials = self._run_gate(opt_id, result, base_config, param_space, spec)

            self._record_experiment(opt_id, result, base_config, param_space, spec, n_trials)
            from photontest.research.provenance import (
                build_research_provenance, finalize_research_provenance,
            )
            pending = build_research_provenance(
                kind="optimization", source={"portfolio_config": base_config},
                controls={
                    "method": spec.method, "seed": spec.seed,
                    "objective": spec.objective, "direction": spec.direction,
                    "search_space": param_space,
                    "constraints": {
                        "max_trials": spec.max_trials, "n_iter": spec.n_iter,
                        "n_workers": spec.n_workers,
                    },
                    "windows": {"start": base_config.get("start_date"), "end": base_config.get("end_date")},
                    "cost_model_identity": base_config.get("engine_options", {}),
                },
            )
            summaries = [self._trial_summary_for(t) for t in result.trials]
            self._opt_store.set_research_provenance(
                opt_id,
                finalize_research_provenance(
                    pending, summaries,
                    candidates=[dict(t.config or {}) for t in result.trials],
                    selected=dict(result.best.config or {}) if result.best else None,
                ),
            )
        except Exception as exc:  # persistence/gate/record failure → fail closed, never stuck-running
            logger.exception("optimization %s failed after its trials", opt_id)
            terminal = "failed"
            error = str(exc)
        finally:
            try:
                if terminal == "completed":
                    journal = self._journal_if_present(opt_id)
                    if journal is not None:
                        journal.finalize(opt_id, version=1)
                        journal.set_status(opt_id, "completed")
                else:
                    self._set_journal_status_if_present(opt_id, terminal)
            except Exception as exc:
                logger.exception("optimization %s journal finalization failed", opt_id)
                terminal = "failed"
                error = f"optimization journal finalization failed: {exc}"
                self._set_journal_status_if_present(opt_id, "failed")
            effective = self._opt_store.set_terminal_status_cas(opt_id, terminal, error)
            self._publish_terminal(opt_id, effective, best_run_id=best_run_id, error=error)

    def _publish_terminal(
        self, opt_id: str, status: str, *, best_run_id: str | None, error: str | None = None,
    ) -> None:
        """Publish the single terminal WS event matching the EFFECTIVE terminal status."""
        if status == "cancelled":
            _publish_optimization_event(opt_id, {
                "type": "optimization_cancelled", "optimization_id": opt_id,
            })
        elif status == "failed":
            _publish_optimization_event(opt_id, {
                "type": "optimization_failed", "optimization_id": opt_id, "error": error,
            })
        else:
            _publish_optimization_event(opt_id, {
                "type": "optimization_completed", "optimization_id": opt_id,
                "best_run_id": best_run_id,
            })

    def _run_core(
        self, base_config: dict, param_space: dict, param_targets: dict, spec: OptimizeSpec,
        should_cancel=None, on_trial_complete=None, opt_id: str | None = None,
        resume: bool = False,
    ):
        """Build the PortfolioConfig + shared cache once, then drive the core optimizer.

        Runs off the event loop (called via ``asyncio.to_thread``). The shared cache is built ONCE
        and passed to ``optimize``, which reuses it across every trial (the whole point of D1).
        ``n_workers`` is threaded to the core, which owns the process pool (§5.2). ``should_cancel``
        is the cooperative cancel hook polled by the core between trials."""
        research = import_research()
        adapter = _import_adapter()
        pc = adapter.PortfolioConfig.from_dict(base_config)
        from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance
        data_provenance, provenance_warnings = check_portfolio_data_provenance(pc)
        base_config["data_provenance"] = data_provenance
        for message in provenance_warnings:
            warnings.warn(message, RuntimeWarning, stacklevel=2)

        engine_options = dict(base_config.get("engine_options", {}) or {})
        spec_obj = adapter.RunSpec(
            portfolio_name=pc.name,
            data_source=pc.data_source,
            start_date=pc.start_date,
            end_date=pc.end_date,
            initial_capital=pc.initial_capital,
            engine_options=engine_options,
            data_provenance=data_provenance,
        )
        from photontest.engine.run import _drop_off_calendar_rows
        df = _drop_off_calendar_rows(adapter.load_data(spec_obj), engine_options.get("calendar"), engine_options)
        from photontest.shared_cache import SharedDataCache
        cache = SharedDataCache.from_df(df)

        build = research.make_build_fn(pc, param_targets=param_targets)
        workers = self._resolve_workers(spec)
        objective = self._resolve_objective(spec.objective)
        journal_contract = self._build_journal_contract(
            opt_id=opt_id,
            base_config=base_config,
            data=df,
            data_provenance=data_provenance,
            cache=cache,
            param_space=param_space,
            spec=spec,
            engine_options=engine_options,
            objective=objective,
            resume=resume,
        )
        if journal_contract is None:
            return research.optimize(
                build, cache, param_space,
                objective=objective,
                method=spec.method,
                direction=spec.direction,
                initial_capital=float(pc.initial_capital),
                n_iter=spec.n_iter,
                seed=spec.seed,
                max_trials=spec.max_trials,
                capture_returns=spec.overfit_gate,
                n_workers=workers,
                should_cancel=should_cancel,
                on_trial_complete=on_trial_complete,
            )

        journal, plan, run_identity = journal_contract
        journal.create_or_open(opt_id, run_identity, plan)
        journal.start(opt_id, resume=resume)
        prior_trials = journal.load_trials(opt_id)

        def record_and_publish(trial) -> None:
            journal.record_trial(opt_id, trial)
            if on_trial_complete is not None:
                on_trial_complete(trial)

        from photontest.research.optimizer import optimize_work_items
        result = optimize_work_items(
            build,
            cache,
            plan.work_items,
            objective=objective,
            method=spec.method,
            direction=spec.direction,
            initial_capital=float(pc.initial_capital),
            capture_returns=spec.overfit_gate,
            n_workers=workers,
            seed=spec.seed,
            prior_trials=prior_trials,
            should_cancel=should_cancel,
            on_trial_complete=record_and_publish,
        )
        # The optimizer callback is observational and deliberately catches sink errors. This final
        # pass makes journal durability fail-closed before any completion claim.
        for trial in result.trials:
            journal.record_trial(opt_id, trial)
        return result

    def _build_journal_contract(
        self,
        *,
        opt_id: str | None,
        base_config: dict,
        data,
        data_provenance: dict,
        cache,
        param_space: dict,
        spec: OptimizeSpec,
        engine_options: dict,
        objective,
        resume: bool,
    ):
        """Build the exact Desk run identity, or leave dirty ordinary runs non-resumable."""
        if opt_id is None or spec.method not in {"grid", "random"}:
            if resume:
                raise ValueError("Resume supports only deterministic grid or seeded random")
            return None
        from photontest.research.optimization_identity import (
            build_optimization_run_identity,
            resolve_implementation_identity,
        )
        from photontest.research.optimizer import freeze_optimization_plan
        from photontest.research.portfolio_adapter import build_full_history_sample_descriptor
        from photontest.research.provenance import identity

        implementation_identity, implementation_dirty = resolve_implementation_identity()
        if not implementation_identity or implementation_dirty:
            if resume:
                raise ValueError(
                    "Resume requires a stable, clean PhotonTest implementation identity"
                )
            return None
        import pandas as pd

        ordered = data.sort_index()
        data_hash = pd.util.hash_pandas_object(ordered, index=True, categorize=True)
        data_identity = hashlib.sha256(data_hash.to_numpy().tobytes()).hexdigest()
        sample_descriptor = build_full_history_sample_descriptor(cache)
        plan = freeze_optimization_plan(
            param_space,
            method=spec.method,
            n_iter=spec.n_iter,
            seed=spec.seed,
            max_trials=spec.max_trials,
        )
        run_identity = build_optimization_run_identity(
            implementation_identity=implementation_identity,
            implementation_dirty=False,
            base_strategy_identity=identity(base_config),
            data_identity=identity(
                {"content": data_identity, "provenance": data_provenance}
            ),
            sample_descriptor=sample_descriptor,
            method=spec.method,
            parameter_space=param_space,
            seed=spec.seed,
            n_iter=spec.n_iter,
            max_trials=spec.max_trials,
            objective=objective,
            objective_identity=spec.objective,
            direction=spec.direction,
            initial_capital=float(base_config.get("initial_capital", 100_000.0)),
            engine_options=engine_options,
            capture_returns=spec.overfit_gate,
            cost_model=engine_options,
        )
        return self._opt_store.optimization_journal(), plan, run_identity

    def _journal_if_present(self, opt_id: str):
        try:
            from photontest.research.optimization_journal import (
                OptimizationJournalStateError,
            )
        except ImportError:
            # Degraded/stubbed research core (research_core.py contract): no
            # journal implementation exists, so status updates are a no-op
            # instead of masking the original run failure.
            return None

        journal = self._opt_store.optimization_journal()
        try:
            journal.get_run(opt_id)
        except OptimizationJournalStateError:
            return None
        return journal

    def _set_journal_status_if_present(self, opt_id: str, status: str) -> None:
        journal = self._journal_if_present(opt_id)
        if journal is not None:
            try:
                journal.set_status(opt_id, status)
            except Exception:
                logger.exception(
                    "failed to set optimization journal %s status to %s", opt_id, status
                )

    def _resolve_workers(self, spec: OptimizeSpec) -> int:
        """Worker count threaded into the core: explicit service override > spec.n_workers > 1."""
        if self._max_workers is not None:
            return max(1, int(self._max_workers))
        if spec.n_workers is not None:
            return max(1, int(spec.n_workers))
        return 1

    @staticmethod
    def _resolve_objective(objective: str):
        """Preset-aware ordinary objective: named full-sample preset or raw metric key."""
        from photontest.research.optimizer import resolve_objective
        return resolve_objective(objective)

    def _persist_trials(
        self,
        opt_id: str,
        session_id: str,
        base_config: dict,
        result,
        spec: OptimizeSpec,
        *,
        streamed_trial_ids: set[int] | None = None,
    ) -> str | None:
        """Persist each ok trial as a run tagged ``optimization_id`` + its summary; set the best run.

        Returns the best run id (the run for ``result.best``), or None when no trial succeeded."""
        summaries: list[dict] = []
        best_run_id: str | None = None
        streamed_trial_ids = streamed_trial_ids or set()
        existing_runs = {
            run.optimization_trial_id: run
            for run in self._run_store.list_runs_for_optimization(opt_id)
            if run.optimization_trial_id is not None
        }
        persisted = self._opt_store.get(opt_id)
        persisted_summary_ids = {
            int(summary["trial_id"])
            for summary in ((persisted.trial_summaries if persisted else None) or [])
            if isinstance(summary, dict) and "trial_id" in summary
        }
        completed_count = 0
        failed_count = 0
        for trial in result.trials:
            trial_id = int(trial.trial_id)
            summary = self._trial_summary_for(trial)
            if trial.status == "ok":
                completed_count += 1
                variant_config = self._variant_config(base_config, trial)
                variant_config["optimization_result_kind"] = "config_only"
                variant_config["optimization_id"] = opt_id
                variant_config["optimization_trial_id"] = int(trial.trial_id)
                run = existing_runs.get(trial_id)
                if run is None:
                    run = self._run_store.create_run(
                        session_id, variant_config,
                        variant_config.get("data_source", "demo_etf"),
                        optimization_id=opt_id,
                        optimization_trial_id=trial_id,
                    )
                from photondesk.services.run_receipt import build_run_receipt
                engine_options = dict(variant_config.get("engine_options") or {})
                receipt = build_run_receipt(
                    run.id,
                    variant_config,
                    SimpleNamespace(
                        start_date=variant_config.get("start_date"),
                        end_date=variant_config.get("end_date"),
                        initial_capital=variant_config.get("initial_capital"),
                        engine_options=engine_options,
                        data_provenance=variant_config.get("data_provenance"),
                    ),
                    SimpleNamespace(
                        portfolio_metrics=dict(getattr(trial, "metrics", None) or {}),
                        equity_dates=[],
                        equity_curves={},
                        trades=[],
                    ),
                )
                if run.status != "completed":
                    self._run_store.complete_run(
                        run_id=run.id,
                        metrics=dict(getattr(trial, "metrics", None) or {}),
                        equity_series={},
                        trades=[],
                        duration_ms=0,
                        logs=[],
                        receipt=receipt,
                    )
                summary["run_id"] = run.id
                if trial is result.best:
                    best_run_id = run.id
                if (
                    trial_id not in streamed_trial_ids
                    and trial_id not in persisted_summary_ids
                ):
                    _publish_optimization_event(opt_id, {
                        "type": "trial_completed", "optimization_id": opt_id,
                        "run_id": run.id, "trial_id": int(trial.trial_id),
                        "objective": summary["objective"],
                        "completed_trials": completed_count,
                    })
            else:
                failed_count += 1
                if (
                    trial_id not in streamed_trial_ids
                    and trial_id not in persisted_summary_ids
                ):
                    _publish_optimization_event(opt_id, {
                        "type": "trial_failed", "optimization_id": opt_id,
                        "trial_id": int(trial.trial_id), "status": trial.status,
                    })
            summaries.append(summary)

        self._opt_store.set_trial_counts(
            opt_id, completed=completed_count, failed=failed_count
        )
        self._opt_store.set_trial_summaries(opt_id, summaries)
        if best_run_id is not None:
            self._opt_store.set_best_run(opt_id, best_run_id)
        return best_run_id

    def _variant_config(self, base_config: dict, trial) -> dict:
        """A RUNNABLE, reproducible run config for one trial (P2.10).

        Mirrors ``SweepService.apply_overrides``: the trial's chosen params are APPLIED onto a deep
        copy of the base portfolio so the persisted run row is a real, re-runnable spec — the actual
        strategies/capital/window + the REAL ``data_source`` + the trial's swept values — not a
        ``demo_etf`` stub that only recorded ``{"params": ...}`` (which could never be re-run).

        Routing matches the core build fn (``parse_param_target``): an ``engine_option`` key is
        applied onto ``engine_options`` (its ``engine.`` prefix stripped, bare keys unchanged); a
        ``strategy_var`` key is applied onto the named strategy's ``vars`` (``"*"`` = every strategy),
        stringified exactly as ``make_build_fn`` does. The raw ``params`` map is also retained so the
        sweep/optimizer parity contract (which reads ``config["params"]``) is preserved."""
        from photontest.research.types import parse_param_target

        config = copy.deepcopy(base_config or {})
        params = dict(trial.config or {})
        engine_options = dict(config.get("engine_options") or {})
        strategies = config.get("strategies") or []

        for key, value in params.items():
            tgt = parse_param_target(key)
            if tgt.kind == "strategy_var":
                if tgt.strategy == "*":
                    matched = strategies
                else:
                    matched = [s for s in strategies if s.get("name") == tgt.strategy]
                for s in matched:
                    s["vars"] = {**(s.get("vars") or {}), tgt.name: str(value)}
            else:
                engine_options[tgt.name] = value

        config["engine_options"] = engine_options
        config["strategies"] = strategies
        config["params"] = params
        return config

    def _run_gate(
        self, opt_id: str, result, base_config: dict, param_space: dict, spec: OptimizeSpec,
    ) -> int | None:
        """Run the pure gate with honest cross-session N when the durable registry is usable."""
        registry = None
        n_override = None
        n_source = "session_only"
        try:
            registry = self._trial_registry or _trial_registry()
        except Exception as exc:
            logger.warning(
                "honest-N registry unavailable; using session-only N for optimization %s: %s",
                opt_id, exc,
            )

        if registry is not None:
            try:
                from photontest.research.trial_registry import (
                    registry_key, strategy_hash, param_space_hash, data_fingerprint,
                )
                key = registry_key(
                    strategy_hash=strategy_hash(_strategy_identity(base_config)),
                    param_space_hash=param_space_hash(param_space),
                    objective=str(spec.objective),
                    data_fingerprint=data_fingerprint(_data_identity(base_config)),
                )
                config_hashes = [strategy_hash(dict(t.config or {})) for t in result.trials]
                registry.record_trials(key, config_hashes)
                n_override = registry.trial_count(key)
                n_source = "cross_session"
            except Exception as exc:
                logger.warning(
                    "honest-N registry failed; using session-only N for optimization %s: %s",
                    opt_id, exc,
                )
                n_override = None

        gate = overfitting_gate_result(result, n_trials_override=n_override)
        overfit = serialize_overfit_gate(gate)
        overfit["n_source"] = n_source
        self._opt_store.set_overfit(opt_id, overfit)
        return n_override

    def _record_experiment(
        self, opt_id: str, result, base_config: dict, param_space: dict, spec: OptimizeSpec,
        n_trials: int | None,
    ) -> None:
        """Auto-record the completed optimization into the cross-run experiment leaderboard (§4.f).

        Content-addressed on (strategy identity, best config, data) so re-running the same experiment
        upserts a single row. Records the BEST trial's paired IS/OOS metrics, plus the DSR/PBO read
        back from the persisted gate verdict (None when the gate was not run). No-op when no
        experiment store is injected or no trial succeeded."""
        store = self._experiment_store
        if store is None or result.best is None:
            return
        from photontest.research.trial_registry import (
            strategy_hash, param_space_hash, data_fingerprint,
        )

        best = result.best
        full_metrics, is_metrics, oos_metrics = _split_metric_samples(
            getattr(best, "metrics", None) or {}
        )
        overfit = self._opt_store.get(opt_id)
        gate = (overfit.overfit if overfit else None) or {}
        runs = self._run_store.list_runs_for_optimization(opt_id)
        trial_runs = [
            store.trial_reference(run, trial_id=f"{opt_id}:{run.run_number}")
            for run in runs
            if run.status == "completed"
        ]
        if not trial_runs:
            return
        store.record_workflow(
            experiment_type="wfo" if getattr(result, "wfo", None) else "optimize",
            workflow_id=opt_id,
            strategy_hash=strategy_hash(_strategy_identity(base_config)),
            config={"best_config": dict(best.config or {}), "param_space": param_space},
            trial_runs=trial_runs,
            full_metrics=full_metrics,
            is_metrics=is_metrics,
            oos_metrics=oos_metrics,
            data_fingerprint=data_fingerprint(_data_identity(base_config)),
            code_identity=hashlib.sha256(
                json.dumps(sorted({item["code_sha256"] for item in trial_runs})).encode()
            ).hexdigest(),
            param_space_hash=param_space_hash(param_space),
            objective=str(spec.objective),
            dsr=gate.get("dsr"),
            pbo=gate.get("pbo"),
            n_trials=n_trials,
        )
