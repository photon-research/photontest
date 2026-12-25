"""Canonical headless parameter optimizer (grid | random | genetic | bayesian).

Reuses ONE SharedDataCache across all evaluations (the caller builds it once and passes it in) and
calls Photon V3 directly - NOT the subprocess RunManager - so
1000s of evals are fast (~100-750 ms/run). Consequence (deliberate, per the plan): individual evals
are NOT persisted to result_store; the OptimizeResult carries every trial (config, metrics, status
incl. failures) so the run — including failed trials — is reproducible and feeds D3/D5.

Recon-neutral: the engine is called as a black box; the cache is treated read-only across trials.
Determinism: random search uses a local random.Random(seed) (never the global RNG), so a given
(param_space, n_iter, seed) reproduces the same configs.

This module is the canonical research optimizer. PhotonDesk and the CLI are adapters over this implementation; they must not grow independent sweep engines.
"""
from __future__ import annotations

import itertools
import logging
import math
import multiprocessing as mp
import os
import pickle
import random as _random
import shutil
import tempfile
import threading
import time
import warnings
from types import MappingProxyType
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, TypeVar, Union
from photontest_bootstrap import (
    initialize_optimizer_worker, initialize_research_worker, pin_numeric_environment,
)

def _run_v3(
    strategies: Any,
    df_or_cache: Any,
    initial_capital: float = 100_000.0,
    options: Optional[dict] = None,
) -> Any:
    """Call Photon V3 with a lazy import.

    Spawned workers run their initializer before this function imports the engine. The parent
    serial lane therefore imports V3 on first evaluation, while worker lanes do not import it as a
    side effect of importing this optimizer module.
    """
    from photontest.engine.run import run_backtest

    return run_backtest(strategies, df_or_cache, initial_capital, options=options or {})


class _EngineBinding:
    """Small monkeypatchable compatibility binding without an import-time engine dependency."""

    run_backtest_advanced_fast = staticmethod(_run_v3)


# Existing callers/tests patch this seam. Its production implementation is the V3-only lazy
# function above; the legacy name is retained solely as a compatibility seam for callers.
_eng = _EngineBinding()

from .result_slicing import slice_economic_result
# Module-level binding so tests can monkeypatch OPT.make_searcher (adaptive genetic/bayesian path).
from .search import make_searcher

logger = logging.getLogger(__name__)

DEFAULT_MAX_TRIALS = 5000

# objective: a metrics key (str) OR a callable(metrics_dict, result_dict) -> Optional[float].
ObjectiveFn = Callable[[dict, dict], Optional[float]]
Objective = Union[str, ObjectiveFn]
# build: config dict -> (strategies, engine_options)
BuildFn = Callable[[dict], "tuple[Any, Optional[dict]]"]
# should_cancel: () -> bool. Polled cooperatively BETWEEN trials/windows; True stops dispatch.
CancelFn = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class OptimizationWorkItem:
    ordinal: int
    config: dict

    def __post_init__(self) -> None:
        if int(self.ordinal) < 0:
            raise ValueError("Optimization work-item ordinal must be >= 0")
        object.__setattr__(self, "ordinal", int(self.ordinal))
        object.__setattr__(self, "config", MappingProxyType(dict(self.config)))

    @property
    def config_digest(self) -> str:
        from .provenance import identity

        return identity(dict(self.config))

    @property
    def cell_digest(self) -> str:
        from .provenance import identity

        return identity({"ordinal": self.ordinal, "config": dict(self.config)})

    @property
    def document(self) -> dict[str, Any]:
        return {
            "trial_id": self.ordinal,
            "config_digest": self.config_digest,
            "config": dict(self.config),
        }


@dataclass(frozen=True, slots=True)
class OptimizationPlan:
    method: str
    seed: int
    work_items: tuple[OptimizationWorkItem, ...]
    truncated: bool = False
    candidate_count: int = 0

    @property
    def document(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "seed": self.seed,
            "truncated": self.truncated,
            "candidate_count": self.candidate_count,
            "work_items": [item.document for item in self.work_items],
        }

    @property
    def digest(self) -> str:
        from .provenance import identity

        return identity(self.document)


def _coerce_work_items(values: Sequence[Any]) -> list[OptimizationWorkItem]:
    items: list[OptimizationWorkItem] = []
    seen: set[int] = set()
    for fallback_ordinal, value in enumerate(values):
        item = (
            value
            if isinstance(value, OptimizationWorkItem)
            else OptimizationWorkItem(fallback_ordinal, dict(value))
        )
        if item.ordinal in seen:
            raise ValueError(f"Duplicate optimization work-item ordinal {item.ordinal}")
        seen.add(item.ordinal)
        items.append(item)
    return items


def _never_cancel() -> bool:
    return False


@dataclass(frozen=True)
class CandidateBuild:
    """Exact executable payload returned by a canonical portfolio adapter.

    Plain ``(strategies, options)`` builders remain supported. Canonical adapters use
    this richer form so the optimizer can retain proof of the resolved run without
    persisting thousands of full RunSpecs.
    """

    strategies: Any
    options: Optional[dict]
    executed_run_identity: Optional[str] = None
    sample_descriptor: Optional[dict] = None

    def __iter__(self):
        # Preserve direct callers that unpack ``strategies, options = build(config)``.
        yield self.strategies
        yield self.options


def _unpack_build(value: Any) -> CandidateBuild:
    if isinstance(value, CandidateBuild):
        return value
    try:
        strategies, options = value
    except (TypeError, ValueError) as exc:
        raise TypeError("optimizer build must return (strategies, options) or CandidateBuild") from exc
    return CandidateBuild(strategies=strategies, options=options)


def _candidate_id(config: dict, executed_run_identity: Optional[str]) -> str:
    from .provenance import identity

    return identity({
        "parameters": dict(config),
        "executed_run_identity": executed_run_identity,
    })


def _default_sample_descriptor() -> dict:
    return {
        "role": "in_sample",
        "start": None,
        "end": None,
        "warmup_bars": 0,
        "lineage": "provided_cache",
    }


@dataclass
class Trial:
    trial_id: int
    config: dict
    objective: Optional[float]
    metrics: dict
    status: str               # "ok" | "empty" (no equity) | "error"
    error: Optional[str] = None
    returns: Optional[list] = None   # per-period IN-SAMPLE/full-history returns (capture_returns=True)
    # Kept on the trial so a real serial-vs-worker parity check can compare complete per-cell
    # evidence, not only the selected objective. Optional for old direct Trial constructors.
    final_equity: Optional[float] = None
    trades: Optional[list] = None
    candidate_id: Optional[str] = None
    executed_run_identity: Optional[str] = None
    sample_descriptor: Optional[dict] = None
    runtime_seconds: Optional[float] = None


TrialCompleteFn = Callable[[Trial], None]


def _notify_trial_complete(callback: Optional[TrialCompleteFn], trial: Trial) -> None:
    """Notify an observational progress sink without letting it affect research results."""
    if callback is None:
        return
    try:
        callback(trial)
    except Exception:
        logger.warning(
            "optimizer trial progress callback failed for trial %d",
            trial.trial_id,
            exc_info=True,
        )


def _attach_candidate_receipt(
    trial: Trial,
    *,
    config: dict,
    built: CandidateBuild | None,
    sample_descriptor: Optional[dict],
    runtime_seconds: float,
) -> Trial:
    executed_identity = built.executed_run_identity if built is not None else None
    trial.candidate_id = _candidate_id(config, executed_identity)
    trial.executed_run_identity = executed_identity
    descriptor = (
        built.sample_descriptor
        if built is not None and built.sample_descriptor is not None
        else sample_descriptor
    )
    trial.sample_descriptor = dict(descriptor or _default_sample_descriptor())
    trial.runtime_seconds = max(0.0, float(runtime_seconds))
    return trial

@dataclass
class OptimizeResult:
    best: Optional[Trial]
    trials: list               # list[Trial], in evaluation order
    n_trials: int
    direction: str             # "max" | "min"
    method: str                # "grid" | "random" | "genetic" | "bayesian" | "searcher"
    seed: int
    truncated: bool = False     # grid was capped at max_trials
    cancelled: bool = False     # cooperative should_cancel() fired; sweep stopped early

    @property
    def ok_trials(self) -> list:
        return [t for t in self.trials if t.status == "ok" and t.objective is not None]


def _combine_strategy_curves(strats: "list[dict]") -> dict:
    """Build a synthetic combined-portfolio result by aligning + element-wise summing per-strategy
    equity curves (no PORTFOLIO entry present). Curves are aligned to the longest; a shorter leg
    forward-holds its terminal equity (a finished strategy keeps its final equity in the book).

    This is the honest fallback: scoring must reflect the COMBINED book, never a single longest leg.
    The dict mirrors the engine's PORTFOLIO entry shape (`results.py`) so downstream metrics/objective
    code sees the same keys."""
    curves = [list(s.get("equity_curve") or []) for s in strats]
    curves = [c for c in curves if c]
    if not curves:
        return {}
    n = max(len(c) for c in curves)
    combined = [0.0] * n
    for c in curves:
        for i in range(n):
            combined[i] += c[i] if i < len(c) else c[-1]  # forward-hold terminal equity past curve end
    base = dict(strats[0])  # retain is_intraday / trading_days_per_year / bar_dates context
    base.update({
        "name": "PORTFOLIO",
        "strategy_name": "PORTFOLIO",
        "equity_curve": combined,
        "initial_capital": float(combined[0]),
        "final_equity": float(combined[-1]),
        "trades": [],
        "order_history": [],
        "position_history": [],
    })
    return base


def _select_portfolio_result(results: Any) -> dict:
    """Portfolio-level result dict from run_backtest_advanced_fast (single dict, or a list with a
    PORTFOLIO/combined entry). With NO PORTFOLIO entry, the fallback COMBINES the per-strategy curves
    (sum/align) so optimize() scores the whole book — never just the longest single-strategy leg."""
    if isinstance(results, dict):
        return results
    if isinstance(results, (list, tuple)) and results:
        for r in results:
            if isinstance(r, dict) and str(r.get("name") or r.get("strategy") or "").upper() == "PORTFOLIO":
                return r
        strats = [r for r in results if isinstance(r, dict)]
        if not strats:
            return {}
        if len(strats) == 1:
            return strats[0]
        return _combine_strategy_curves(strats)
    return {}


def _curve_to_returns(
    curve: Sequence[float],
    *,
    initial_capital: Optional[float] = None,
) -> list[float]:
    """Per-period simple returns from an equity curve: e[i]/e[i-1]-1 (skip zero denominators).

    These are IN-SAMPLE / full-history returns (a single optimize() scores+selects over the WHOLE
    supplied cache), NOT out-of-sample. The honest OOS path is the CSCV split / per-window WFO."""
    values = list(curve)
    if initial_capital is not None:
        values.insert(0, initial_capital)
    return [values[i] / values[i - 1] - 1.0 for i in range(1, len(values)) if values[i - 1]]


def _grid_configs(param_space: dict) -> list[dict]:
    keys = list(param_space.keys())
    value_lists = []
    for k in keys:
        v = param_space[k]
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"grid param_space['{k}'] must be a list/tuple of values, got {type(v)}")
        value_lists.append(list(v))
    return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]


def _random_configs(param_space: dict, n_iter: int, seed: int) -> list[dict]:
    # RES-04: one reading of a spec with the adaptive searchers: an int (lo, hi) tuple samples ints
    from .search import _is_numeric_bounds, _sample_value

    rng = _random.Random(seed)
    keys = list(param_space.keys())
    out: list[dict] = []
    for _ in range(max(0, int(n_iter))):
        cfg = {}
        for k in keys:
            v = param_space[k]
            if _is_numeric_bounds(v) or (isinstance(v, (list, tuple)) and len(v) > 0):
                cfg[k] = _sample_value(v, rng)
            else:
                raise ValueError(f"random param_space['{k}'] must be a (lo,hi) tuple or a non-empty list")
        out.append(cfg)
    return out


def freeze_optimization_plan(
    param_space: dict,
    *,
    method: str,
    n_iter: int = 50,
    seed: int = 0,
    max_trials: int = DEFAULT_MAX_TRIALS,
) -> OptimizationPlan:
    """Materialize an exact ordered grid/random plan before any evaluation."""

    normalized_method = str(method).strip().lower()
    truncated = False
    if normalized_method == "grid":
        configs = _grid_configs(param_space)
        candidate_count = len(configs)
        if len(configs) > int(max_trials):
            configs = configs[: int(max_trials)]
            truncated = True
    elif normalized_method == "random":
        configs = _random_configs(
            param_space, min(int(n_iter), int(max_trials)), int(seed)
        )
        candidate_count = len(configs)
    else:
        raise ValueError("Optimization plans support only 'grid' or 'random'")
    return OptimizationPlan(
        method=normalized_method,
        seed=int(seed),
        work_items=tuple(
            OptimizationWorkItem(ordinal, config)
            for ordinal, config in enumerate(configs)
        ),
        truncated=truncated,
        candidate_count=candidate_count,
    )


def validate_objective_label(objective: Objective) -> None:
    """Reject labels that falsely claim the metric itself owns an OOS sample."""
    if isinstance(objective, str) and objective.strip().lower().endswith("_oos"):
        raise ValueError(
            "optimization objectives cannot end in *_oos; use the unsuffixed metric. "
            "Ordinary optimization scores its full sample, while walk-forward applies the "
            "same metric to explicit in-sample and out-of-sample windows"
        )


# Named objective presets -> verified MetricsCalculator keys (calculate_all).
# CAGR is annualized return; car_mdd remains the MAR ratio objective.
OBJECTIVE_PRESETS: dict[str, str] = {
    "sharpe": "Sharpe",
    "cagr": "ROR",
    "max_drawdown": "MaxDD",
    "car_mdd": "MAR",
    "sortino": "Sortino",
    "calmar": "Calmar",
    "profit_factor": "ProfitFactor",
    "total_return": "NetProfit",
}


def resolve_objective(objective: Objective) -> ObjectiveFn:
    """Preset-aware front door: callables pass through; a known preset name maps to its
    verified MetricsCalculator key; any other string is used as a raw metric key (today's
    behaviour). Returns an ObjectiveFn(metrics, result) -> Optional[float]."""
    if callable(objective):
        return objective
    key = str(objective)
    key = OBJECTIVE_PRESETS.get(key, key)
    return lambda metrics, result: metrics.get(key)


def resolve_direction(objective: Objective, direction: Optional[str] = None) -> str:
    """The one place a missing direction gets its default: an explicit direction wins; the
    ``max_drawdown`` preset (MaxDD, a positive magnitude) defaults to ``min``; everything else
    (including callables) defaults to ``max``."""
    if direction is not None:
        return str(direction).strip().lower()
    if isinstance(objective, str) and objective.strip() == "max_drawdown":
        return "min"
    return "max"


def _select_best(trials: list, direction: str) -> Optional[Trial]:
    cand = [t for t in trials if t.status == "ok" and t.objective is not None
            and isinstance(t.objective, float) and math.isfinite(t.objective)]
    if not cand:
        return None
    return (max if str(direction).lower() != "min" else min)(cand, key=lambda t: t.objective)


def _score_port(
    i: int,
    cfg: dict,
    port: dict,
    obj_fn: ObjectiveFn,
    capture_returns: bool,
    capture_trades: bool = True,
    score_bars: Optional[int] = None,
) -> Trial:
    """Turn an engine portfolio-result dict into a scored Trial (objective + optional returns).

    Runs in the PARENT in both lanes, so the (possibly non-picklable, e.g. lambda) objective and
    the capture_returns logic never cross a process boundary — keeping the parallel lane
    identical to serial while not requiring the objective to be picklable."""
    if not port.get("equity_curve"):
        return Trial(i, dict(cfg), None, {}, "empty")
    if score_bars is not None:
        n = len(port["equity_curve"])
        port = slice_economic_result(port, start=max(0, n - score_bars), stop=n)
    from photontest.metrics.calculator import MetricsCalculator
    metrics = MetricsCalculator(port).calculate_all()
    obj_val: Optional[float]
    try:
        raw = obj_fn(metrics, port)
        obj_val = float(raw) if raw is not None else None
        if obj_val is not None and not math.isfinite(obj_val):
            obj_val = None
    except Exception:
        obj_val = None
    rets = _curve_to_returns(port.get("equity_curve") or []) if capture_returns else None
    final_equity = port.get("final_equity")
    try:
        final_equity = float(final_equity) if final_equity is not None else None
    except (TypeError, ValueError):
        final_equity = None
    return Trial(
        i,
        dict(cfg),
        obj_val,
        metrics,
        "ok",
        returns=rets,
        final_equity=final_equity,
        trades=list(port.get("trades") or []) if capture_trades else None,
    )


def _run_engine_one(
    index: int,
    strategies: Any,
    options: Optional[dict],
    engine_fn: Callable,
    initial_capital: float,
) -> tuple:
    """Picklable worker unit: run ONE config's engine pass and return (index, port_dict).

    ``build`` already ran in the parent (cheap, deterministic strategy/dict construction), so only
    picklable plain dicts (``strategies``, ``options``) plus the picklable module-level ``engine_fn``
    cross the boundary. The returned ``port`` is the selected portfolio result dict (also picklable).
    Scoring (objective + capture_returns) happens back in the parent via ``_score_port`` so the
    scored result is identical to the serial loop regardless of worker scheduling order."""
    started = time.perf_counter()
    try:
        results = engine_fn(strategies, _CACHE, initial_capital, options=options or {})
        return index, _select_portfolio_result(results), time.perf_counter() - started, None
    except Exception as exc:
        return index, {}, time.perf_counter() - started, str(exc)


# Per-worker cache, populated once by the pool initializer so the (large) SharedDataCache is
# pickled to each worker exactly once (not per task). Read-only across trials (recon-neutral).
_CACHE: Any = None

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


_PARENT_SPAWN_ENV_LOCK = threading.Lock()
_SPAWN_ENV_VARS = _THREAD_ENV_VARS + ("PYTHONHASHSEED",)


@contextmanager
def _parent_spawn_environment():
    """Pin the parent only while spawn workers inherit their startup environment."""
    with _PARENT_SPAWN_ENV_LOCK:
        previous = {name: os.environ.get(name) for name in _SPAWN_ENV_VARS}
        try:
            pin_numeric_environment()
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


T = TypeVar("T")


def _invoke_independent_job(job: Callable[[], T]) -> T:
    return job()


def run_independent_batch(
    jobs: Sequence[Callable[[], T]],
    *,
    workers: int | None = None,
    chunksize: int = 1,
) -> list[T]:
    """Run independent, picklable jobs through the canonical worker setup."""
    jobs = list(jobs)
    if not jobs:
        return []
    n = len(jobs)
    if workers is None:
        from photontest.doctor import recommended_workers
        from photontest.engine.setup_scheduler import available_memory, physical_cores
        workers = recommended_workers(physical_cores(), available_memory())
    workers = max(1, min(int(workers), n))
    if workers == 1:
        # The serial lane is intentionally plain in-process execution. Numeric pinning belongs
        # only to spawned children; mutating the caller's environment here permanently throttles
        # the API/Desk process after the first one-worker run.
        return [job() for job in jobs]
    ctx = mp.get_context("spawn")
    executor = None
    try:
        # Create the pool and submit its first work while the parent pin is held. On spawn,
        # preparation can import CLI modules before the child initializer runs.
        with _parent_spawn_environment():
            executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=initialize_research_worker,
                initargs=(workers,),
            )
            mapped = executor.map(
                _invoke_independent_job,
                jobs,
                chunksize=chunksize,
            )
        return list(mapped)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)


def _say_slow_sweep(results: Any, seconds: float, left: Optional[int], workers: int = 1) -> None:
    from photontest.engine.rust.dispatch import CoreFallbackWarning, slow_sweep_line

    if line := slow_sweep_line(results, seconds, left, workers):
        warnings.warn(line, CoreFallbackWarning, stacklevel=5)


def _evaluate_serial(
    configs: list,
    build: BuildFn,
    cache: Any,
    initial_capital: float,
    obj_fn: ObjectiveFn,
    capture_returns: bool,
    should_cancel: CancelFn = _never_cancel,
    sample_descriptor: Optional[dict] = None,
    on_trial_complete: Optional[TrialCompleteFn] = None,
    result_consumer: Optional[Callable[[dict, Any, dict], dict]] = None,
    capture_trades: bool = True,
    score_bars: Optional[int] = None,
) -> "tuple[list[Trial], bool]":
    """In-process serial lane (the fast path). ``should_cancel`` is polled BEFORE each trial; once
    it fires the loop stops dispatching new trials. Returns ``(trials, cancelled)``."""
    trials: list[Trial] = []
    cancelled = False
    timed = result_consumer is not None  # a script says its time itself: it knows all its tests
    items = _coerce_work_items(configs)
    for item in items:
        i = item.ordinal
        cfg = dict(item.config)
        if should_cancel():
            cancelled = True
            break
        started = time.perf_counter()
        built: CandidateBuild | None = None
        try:
            built = _unpack_build(build(cfg))
            results = _eng.run_backtest_advanced_fast(
                built.strategies, cache, initial_capital, options=built.options or {},
            )
            if not timed:
                timed = True
                _say_slow_sweep(results, time.perf_counter() - started, len(items) - len(trials) - 1)
            port = _select_portfolio_result(results)
            if result_consumer is None:
                trial = _score_port(i, cfg, port, obj_fn, capture_returns, capture_trades, score_bars)
        except Exception as exc:
            logger.warning("optimizer trial %d failed for %s: %s", i, cfg, exc)
            trial = Trial(i, dict(cfg), None, {}, "error", str(exc))
        else:
            if result_consumer is not None:
                view = result_consumer(cfg, results, port)
                trial = _score_port(i, cfg, view, obj_fn, capture_returns, capture_trades, score_bars)
        trial = _attach_candidate_receipt(
            trial,
            config=cfg,
            built=built,
            sample_descriptor=sample_descriptor,
            runtime_seconds=time.perf_counter() - started,
        )
        trials.append(trial)
        _notify_trial_complete(on_trial_complete, trial)
    return trials, cancelled


def _evaluate_searcher(
    searcher: Any,
    build: BuildFn,
    cache: Any,
    initial_capital: float,
    obj_fn: ObjectiveFn,
    capture_returns: bool,
    should_cancel: CancelFn = _never_cancel,
    sample_descriptor: Optional[dict] = None,
    on_trial_complete: Optional[TrialCompleteFn] = None,
    result_consumer: Optional[Callable[[dict, Any, dict], dict]] = None,
    capture_trades: bool = True,
    score_bars: Optional[int] = None,
) -> "tuple[list[Trial], bool]":
    """Adaptive lane: drive the eval loop via ``searcher.ask()``/``searcher.tell()``.

    Inherently sequential (each proposal can depend on prior results), so no process pool. A trial
    that raises is recorded status='error' (never aborts the sweep, mirroring the serial lane); the
    searcher is told the realized objective (None on failure) so it can adapt. The Trial list keeps
    evaluation order and exactly the grid/random shape, so OptimizeResult is unchanged.
    ``should_cancel`` is polled before each ``ask()``; once it fires the loop stops. Returns
    ``(trials, cancelled)``."""
    trials: list[Trial] = []
    cancelled = False
    timed = result_consumer is not None
    i = 0
    while True:
        if should_cancel():
            cancelled = True
            break
        cfg = searcher.ask()
        if cfg is None:
            break
        started = time.perf_counter()
        built: CandidateBuild | None = None
        try:
            built = _unpack_build(build(cfg))
            results = _eng.run_backtest_advanced_fast(
                built.strategies, cache, initial_capital, options=built.options or {},
            )
            if not timed:
                timed = True
                _say_slow_sweep(results, time.perf_counter() - started, None)
            port = _select_portfolio_result(results)
            if result_consumer is None:
                trial = _score_port(i, cfg, port, obj_fn, capture_returns, capture_trades, score_bars)
        except Exception as exc:
            logger.warning("optimizer trial %d failed for %s: %s", i, cfg, exc)
            trial = Trial(i, dict(cfg), None, {}, "error", str(exc))
        else:
            if result_consumer is not None:
                view = result_consumer(cfg, results, port)
                trial = _score_port(i, cfg, view, obj_fn, capture_returns, capture_trades, score_bars)
        trial = _attach_candidate_receipt(
            trial,
            config=cfg,
            built=built,
            sample_descriptor=sample_descriptor,
            runtime_seconds=time.perf_counter() - started,
        )
        trials.append(trial)
        _notify_trial_complete(on_trial_complete, trial)
        # Feed the raw objective back (None on failure/empty = no info); the searcher owns its own
        # direction logic, so we never pre-transform the value here.
        searcher.tell(dict(cfg), trial.objective)
        i += 1
    return trials, cancelled


def _evaluate_parallel(
    configs: list,
    build: BuildFn,
    cache: Any,
    initial_capital: float,
    obj_fn: ObjectiveFn,
    capture_returns: bool,
    n_workers: int,
    should_cancel: CancelFn = _never_cancel,
    sample_descriptor: Optional[dict] = None,
    on_trial_complete: Optional[TrialCompleteFn] = None,
    capture_trades: bool = True,
    score_bars: Optional[int] = None,
) -> "tuple[list[Trial], bool]":
    """Process-pool lane with the same economic evidence as the serial path.

    ``build`` runs here in the parent (cheap/deterministic) so it need not be picklable and so a
    build error is recorded identically to serial. Only the engine pass is offloaded; the engine
    callable is captured from the (possibly monkeypatched) module binding so parity holds even when
    tests swap the engine. Results are reassembled strictly in original config-index order, so the
    ``trials`` list, ``best`` selection, and any seeds are independent of worker scheduling.

    At most one config per worker is in flight. ``should_cancel`` is polled before each build and
    while waiting for completions; once it fires, no further configs are built or submitted and
    pending futures are cancelled. Already-running worker calls remain non-preemptive and their
    completed receipts are retained. Measured runtimes are intentionally lane-specific. Returns
    ``(trials, cancelled)``.
    """
    work_items = _coerce_work_items(configs)
    n = len(work_items)
    workers = max(1, min(int(n_workers), n)) if n else 1

    # Capture the CURRENT engine binding (honours test monkeypatching of _eng.*) — picklable
    # because it's a module-level function in both prod and tests.
    engine_fn = _eng.run_backtest_advanced_fast
    cfg_by_index: dict[int, dict] = {}
    candidate_by_index: dict[int, CandidateBuild | None] = {}
    build_seconds_by_index: dict[int, float] = {}
    trials_by_index: dict[int, Trial] = {}
    timed = False

    def publish_trial(i: int, port: dict | None, engine_elapsed: float, error: str | None) -> None:
        nonlocal timed
        cfg = cfg_by_index.pop(i)
        built = candidate_by_index.pop(i, None)
        build_seconds = build_seconds_by_index.pop(i, 0.0)
        if port is not None and not timed:
            timed = True
            _say_slow_sweep(port, build_seconds + engine_elapsed, n - len(trials_by_index) - 1, workers)
        if error is not None:
            trial = Trial(i, dict(cfg), None, {}, "error", error)
        else:
            try:
                trial = _score_port(i, cfg, port, obj_fn, capture_returns, capture_trades, score_bars)
            except Exception as exc:
                logger.warning("optimizer trial %d failed for %s: %s", i, cfg, exc)
                trial = Trial(i, dict(cfg), None, {}, "error", str(exc))
        trial = _attach_candidate_receipt(
            trial,
            config=cfg,
            built=built,
            sample_descriptor=sample_descriptor,
            runtime_seconds=build_seconds + engine_elapsed,
        )
        trials_by_index[i] = trial
        _notify_trial_complete(on_trial_complete, trial)

    ctx = mp.get_context("spawn")     # fresh interpreters → thread pins land before BLAS import
    # A SharedDataCache reaches the workers as read-only file mappings of one copy of its
    # matrices; other caches are pickled whole into every worker.
    from photontest.shared_cache import SharedDataCache, file_backed_cache_pickle

    shared_dir = None
    if isinstance(cache, SharedDataCache):
        shared_dir = tempfile.mkdtemp(prefix="photontest-optimize-")
        cache_bytes = file_backed_cache_pickle(cache, shared_dir)
    else:
        cache_bytes = pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL)
    ex = None
    cancelled = False
    try:
        with _parent_spawn_environment():
            ex = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=initialize_optimizer_worker,
                initargs=(cache_bytes, workers),
            )
            futures: dict[Any, int] = {}
            config_iter = iter(work_items)
            source_exhausted = False

            def fill_worker_slots() -> None:
                nonlocal cancelled, source_exhausted
                while len(futures) < workers and not source_exhausted and not cancelled:
                    if should_cancel():
                        cancelled = True
                        return
                    try:
                        item = next(config_iter)
                    except StopIteration:
                        source_exhausted = True
                        return
                    i = item.ordinal
                    cfg = dict(item.config)
                    cfg_by_index[i] = cfg
                    started = time.perf_counter()
                    try:
                        candidate = _unpack_build(build(cfg))
                    except Exception as exc:
                        candidate_by_index[i] = None
                        build_seconds_by_index[i] = time.perf_counter() - started
                        logger.warning("optimizer trial %d failed for %s: %s", i, cfg, exc)
                        publish_trial(i, None, 0.0, str(exc))
                        continue
                    candidate_by_index[i] = candidate
                    build_seconds_by_index[i] = time.perf_counter() - started
                    future = ex.submit(
                        _run_engine_one,
                        i,
                        candidate.strategies,
                        candidate.options,
                        engine_fn,
                        initial_capital,
                    )
                    futures[future] = i

            fill_worker_slots()

        from concurrent.futures import FIRST_COMPLETED, wait
        while futures:
            if should_cancel() and not cancelled:
                cancelled = True
                for future in tuple(futures):
                    if future.cancel():
                        futures.pop(future, None)
            if not futures:
                break
            done, _pending = wait(
                tuple(futures), timeout=0.05, return_when=FIRST_COMPLETED
            )
            if not done:
                continue
            for fut in done:
                i = futures.pop(fut)
                if fut.cancelled():
                    continue
                try:
                    idx, port, elapsed, error = fut.result()
                    publish_trial(idx, port, elapsed, error)
                except Exception as exc:  # engine failure -> same error trial as serial
                    logger.warning("optimizer trial %d engine failed: %s", i, exc)
                    publish_trial(i, None, 0.0, str(exc))
            fill_worker_slots()
    finally:
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=cancelled)
        if shared_dir is not None:
            shutil.rmtree(shared_dir, ignore_errors=True)

    # Preserve deterministic result order even though callbacks are published as workers finish.
    trials = [trials_by_index[i] for i in sorted(trials_by_index)]
    return trials, cancelled


def optimize_configs(
    build: BuildFn,
    cache: Any,
    configs: Sequence[Any],
    *,
    objective: Objective,
    method: str = "grid",
    direction: Optional[str] = None,
    initial_capital: float = 100_000.0,
    capture_returns: bool = False,
    capture_trades: bool = True,
    n_workers: int = 1,
    seed: int = 0,
    should_cancel: Optional[CancelFn] = None,
    sample_descriptor: Optional[dict] = None,
    on_trial_complete: Optional[TrialCompleteFn] = None,
    result_consumer: Optional[Callable[[dict, Any, dict], dict]] = None,
) -> OptimizeResult:
    """Evaluate ordered cells through the canonical lanes.

    The optional serial result_consumer receives (config, raw_results, portfolio)
    and returns a temporary scoring view. Its output failures propagate.
    """
    validate_objective_label(objective)
    if result_consumer is not None and int(n_workers) > 1:
        raise ValueError("result_consumer requires the serial optimizer lane")
    configs = _coerce_work_items(configs)
    direction = resolve_direction(objective, direction)
    obj_fn = resolve_objective(objective)
    cancel_fn = should_cancel if should_cancel is not None else _never_cancel
    if int(n_workers) <= 1:
        trials, cancelled = _evaluate_serial(
            configs, build, cache, initial_capital, obj_fn, capture_returns, cancel_fn,
            sample_descriptor, on_trial_complete, result_consumer, capture_trades,
        )
    else:
        trials, cancelled = _evaluate_parallel(
            configs, build, cache, initial_capital, obj_fn, capture_returns, int(n_workers),
            cancel_fn, sample_descriptor, on_trial_complete, capture_trades,
        )
    return OptimizeResult(
        best=_select_best(trials, direction),
        trials=trials,
        n_trials=len(trials),
        direction=str(direction).lower(),
        method=str(method).lower(),
        seed=int(seed),
        truncated=False,
        cancelled=cancelled,
    )


def optimize_work_items(
    build: BuildFn,
    cache: Any,
    work_items: Sequence[OptimizationWorkItem],
    *,
    objective: Objective,
    direction: Optional[str] = None,
    method: str = "grid",
    initial_capital: float = 100_000.0,
    capture_returns: bool = False,
    capture_trades: bool = True,
    n_workers: int = 1,
    seed: int = 0,
    prior_trials: Sequence[Trial] = (),
    should_cancel: Optional[CancelFn] = None,
    sample_descriptor: Optional[dict] = None,
    on_trial_complete: Optional[TrialCompleteFn] = None,
) -> OptimizeResult:
    """Evaluate missing original-ordinal work items and merge terminal prior trials."""

    validate_objective_label(objective)
    direction = resolve_direction(objective, direction)

    plan_items = _coerce_work_items(work_items)
    by_ordinal = {item.ordinal: item for item in plan_items}
    prior_by_ordinal: dict[int, Trial] = {}
    for trial in prior_trials:
        ordinal = int(trial.trial_id)
        item = by_ordinal.get(ordinal)
        if item is None:
            raise ValueError(f"Prior trial ordinal {ordinal} is absent from the frozen plan")
        if dict(trial.config) != dict(item.config):
            raise ValueError(f"Prior trial config conflicts with frozen ordinal {ordinal}")
        if trial.status not in {"ok", "empty", "error"}:
            raise ValueError(f"Prior trial {ordinal} is not terminal: {trial.status!r}")
        if ordinal in prior_by_ordinal:
            raise ValueError(f"Duplicate prior trial ordinal {ordinal}")
        prior_by_ordinal[ordinal] = trial
    missing = [item for item in plan_items if item.ordinal not in prior_by_ordinal]
    fresh = optimize_configs(
        build,
        cache,
        missing,
        objective=objective,
        method=method,
        direction=direction,
        initial_capital=initial_capital,
        capture_returns=capture_returns,
        capture_trades=capture_trades,
        n_workers=n_workers,
        seed=seed,
        should_cancel=should_cancel,
        sample_descriptor=sample_descriptor,
        on_trial_complete=on_trial_complete,
    )
    merged = dict(prior_by_ordinal)
    merged.update({int(trial.trial_id): trial for trial in fresh.trials})
    ordered = [merged[item.ordinal] for item in plan_items if item.ordinal in merged]
    return OptimizeResult(
        best=_select_best(ordered, direction),
        trials=ordered,
        n_trials=len(ordered),
        direction=str(direction).lower(),
        method=str(method).lower(),
        seed=int(seed),
        truncated=False,
        cancelled=fresh.cancelled,
    )


def optimize(
    build: BuildFn,
    cache: Any,
    param_space: dict,
    *,
    objective: Objective,
    method: str = "grid",
    direction: Optional[str] = None,
    initial_capital: float = 100_000.0,
    n_iter: int = 50,
    seed: int = 0,
    max_trials: int = DEFAULT_MAX_TRIALS,
    capture_returns: bool = False,
    capture_trades: bool = True,
    n_workers: int = 1,
    searcher: Any = None,
    should_cancel: Optional[CancelFn] = None,
    sample_descriptor: Optional[dict] = None,
    on_trial_complete: Optional[TrialCompleteFn] = None,
    result_consumer: Optional[Callable[[dict, Any, dict], dict]] = None,
    score_bars: Optional[int] = None,
) -> OptimizeResult:
    """Search param_space, evaluating each config via the engine on the SHARED cache.

    build(config) -> (strategies, engine_options). objective: a metrics key, or a callable
    (metrics, result)->float. A trial that raises is recorded status='error' (never aborts the
    sweep). 'empty' = the engine produced no equity curve. Returns every trial + the best.

    ``n_workers`` controls evaluation parallelism. ``n_workers <= 1`` runs the in-process serial
    loop (the fast lane; never spawns a pool). ``n_workers > 1`` evaluates the SAME ordered configs
    across a ``ProcessPoolExecutor`` and has the same scored evidence as serial: configs (incl. random-search
    seeding) are generated once in the parent, ``build`` + objective + capture_returns run in the
    parent, only the engine pass is offloaded, and results are reassembled in original config-index
    order. ``build`` runs in the parent so it need not be picklable; the engine result dicts that
    cross the boundary are picklable plain dicts.

    Adaptive search (``method="genetic"|"bayesian"`` or an explicit ``searcher=``) drives the eval
    loop via a ``Searcher``'s ``ask()``/``tell()`` (each proposal can depend on prior results), so
    it is inherently sequential and ignores ``n_workers``. The ``OptimizeResult`` shape, Trial
    recording, and best-selection are identical to the grid/random path; ``method`` is set to the
    adaptive method used.

    ``should_cancel`` is an optional ``() -> bool`` cooperative cancel hook. It is polled BETWEEN
    trials (and between WFO/searcher proposals); once it returns True the sweep stops dispatching new
    trials and the returned ``OptimizeResult.cancelled`` is True. Trials already completed are kept;
    ``best`` is selected over whatever completed before the cancel.

    ``result_consumer`` is a requested-only serial raw-result consumer, returning
    a temporary scoring view; its failures propagate instead of becoming failed trials.

    ``score_bars`` scores each trial on the last bars of its run only, the first of them included
    (a walk-forward training window).
    """
    validate_objective_label(objective)
    if result_consumer is not None and int(n_workers) > 1:
        raise ValueError("result_consumer requires the serial optimizer lane")
    method = str(method).lower().strip()
    direction = resolve_direction(objective, direction)
    obj_fn = resolve_objective(objective)
    truncated = False
    cancel_fn = should_cancel if should_cancel is not None else _never_cancel

    # Adaptive lane: an explicit searcher (any method label) or method in {genetic, bayesian}.
    if searcher is not None or method in ("genetic", "bayesian"):
        if searcher is None:
            searcher = make_searcher(
                method, param_space, direction=str(direction).lower(),
                n_iter=min(int(n_iter), int(max_trials)), seed=int(seed),
            )
        trials, cancelled = _evaluate_searcher(
            searcher, build, cache, initial_capital, obj_fn, capture_returns, cancel_fn,
            sample_descriptor, on_trial_complete, result_consumer, capture_trades, score_bars,
        )
        return OptimizeResult(
            best=_select_best(trials, direction),
            trials=trials,
            n_trials=len(trials),
            direction=str(direction).lower(),
            method=method if method in ("genetic", "bayesian") else "searcher",
            seed=int(seed),
            truncated=False,
            cancelled=cancelled,
        )

    if method == "grid":
        plan = freeze_optimization_plan(
            param_space,
            method=method,
            n_iter=n_iter,
            seed=seed,
            max_trials=max_trials,
        )
        if plan.truncated:
            warnings.warn(
                f"grid has {plan.candidate_count} combos > max_trials={max_trials}; "
                f"truncating to {max_trials}. "
                "Raise max_trials or use method='random' for large spaces.",
                UserWarning, stacklevel=2,
            )
        configs = list(plan.work_items)
        truncated = plan.truncated
    elif method == "random":
        plan = freeze_optimization_plan(
            param_space,
            method=method,
            n_iter=n_iter,
            seed=seed,
            max_trials=max_trials,
        )
        configs = list(plan.work_items)
    else:
        raise ValueError(f"unknown method {method!r}; expected 'grid', 'random', 'genetic', or 'bayesian'")

    if int(n_workers) <= 1:
        trials, cancelled = _evaluate_serial(
            configs, build, cache, initial_capital, obj_fn, capture_returns, cancel_fn,
            sample_descriptor, on_trial_complete, result_consumer, capture_trades, score_bars,
        )
    else:
        trials, cancelled = _evaluate_parallel(
            configs, build, cache, initial_capital, obj_fn, capture_returns, int(n_workers),
            cancel_fn, sample_descriptor, on_trial_complete, capture_trades, score_bars,
        )

    return OptimizeResult(
        best=_select_best(trials, direction),
        trials=trials,
        n_trials=len(trials),
        direction=str(direction).lower(),
        method=method,
        seed=int(seed),
        truncated=truncated,
        cancelled=cancelled,
    )
