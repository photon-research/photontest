"""Command line product surface for the canonical PhotonTest research optimizers.

The config file is JSON with this shape::

    {
      "mode": "sweep",
      "portfolio": {"name": "demo", "schema_version": 1, "strategies": [...]},
      "data_source": "path/to/data.csv",
      "param_space": {"engine.liquidate_on_end": [true, false]},
      "objective": "sharpe",
      "direction": "max",
      "method": "grid",
      "seed": 7,
      "n_workers": 1
    }

Use ``mode: "cost-ladder"`` (or ``--mode cost-ladder``) to rerun the portfolio once per cost
multiplier (``--multipliers 0,1,2`` by default) and write ``cost_ladder.csv``. It scales the
engine cost options and the per-strategy costs; ``.rts`` runs keep their costs in the script
and are not laddered.

``holdout_start`` (``--holdout-start YYYY-MM-DD``) seals the research sample: every mode then
sees data up to the day before it. ``--open-holdout "reason"`` runs on the full range and logs
the opening in the trial registry under ``holdout_key`` (default: the portfolio name); a second
opening of the same key and start is refused unless ``--reopen`` is given, which is logged too.

Use ``mode: "wfo"`` with ``wfo`` fields ``n_windows``, ``anchored``,
``warmup_bars``, ``in_sample_bars``, ``oos_bars`` and ``step_bars`` when explicit
bar-count windows are wanted. Sweep outputs are ``results.parquet`` and
``manifest.json``. One SQLite optimization journal stores the exact identity-bound
plan and immutable terminal cell receipts; ``--resume`` evaluates only missing
original ordinals.

CLI artifacts intentionally stay separate from PhotonDesk SQLite runs. PhotonDesk
runs carry session, worker, event, and artifact-store state that a standalone
parquet file does not provide; an importer would be a second persistence contract.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from photontest.app_services.adapters.photontest_adapter import load_data
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.research.optimizer import (
    freeze_optimization_plan,
    optimize_work_items,
    resolve_direction,
    resolve_objective,
    validate_objective_label,
)
from photontest.research.optimization_identity import build_optimization_run_identity
from photontest.research.optimization_journal import OptimizationJournal
from photontest.research.portfolio_adapter import (
    _as_cache,
    build_full_history_sample_descriptor,
    make_build_fn,
    serialize_wfo_result,
    validate_param_space,
)
from photontest.research.provenance import (
    build_research_provenance,
    finalize_research_provenance,
    identity,
)
from photontest.research.reporting import _jsonable
from photontest.research.walk_forward import (
    build_wfo_run_identity,
    walk_forward_optimize,
    wfo_window_from_receipt,
    wfo_window_plan,
    wfo_window_receipt,
)
from photontest.research.trial_registry import TrialRegistry
from photontest.research.scan import ScanResult


def export_scan_result(result: ScanResult, path: str | Path) -> Path:
    """Write a Scan result using a suffix-selected deterministic tabular adapter."""

    if not isinstance(result, ScanResult):
        raise TypeError("export_scan_result requires a ScanResult")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = result.to_pandas()
    suffix = target.suffix.lower()
    if suffix == ".csv":
        frame.to_csv(target, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    elif suffix in {".parquet", ".pq"}:
        frame.to_parquet(target, index=False)
    else:
        raise ValueError("Scan export path must end in .csv, .parquet, or .pq")
    return target


# The optimizer's private helper is intentionally not part of its public contract. Keep the CLI's
# JSON conversion local so a future reporting refactor cannot silently change registry bytes.
def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    scalar = _jsonable(value)
    if isinstance(scalar, (str, int, float, bool)) or scalar is None:
        return scalar
    return str(value)


def _json_text(value: Any) -> str:
    return json.dumps(
        _json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


_NUMERIC_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _module_version(module_name: str, distribution_name: str | None = None) -> str | None:
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, "__version__", None)
        if version is not None:
            return str(version)
    except Exception:
        pass
    try:
        from importlib.metadata import version
        return str(version(distribution_name or module_name))
    except Exception:
        return None


def _blas_identity() -> dict[str, str]:
    import numpy as np
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        try:
            np.show_config()
        except Exception as exc:
            output.write(f"{type(exc).__name__}: {exc}")
    config = output.getvalue().strip()
    return {
        "show_config_sha256": hashlib.sha256(config.encode("utf-8")).hexdigest(),
        "show_config": config,
    }


def _threadpool_identity() -> list[dict[str, Any]]:
    try:
        from threadpoolctl import threadpool_info
        infos = threadpool_info()
    except Exception:
        return []
    fields = ("user_api", "internal_api", "prefix", "filepath", "version", "num_threads")
    rows = []
    for info in infos:
        row = {key: info.get(key) for key in fields if info.get(key) is not None}
        if "num_threads" in row:
            row["num_threads"] = int(row["num_threads"])
        rows.append(row)
    return sorted(rows, key=lambda item: _json_text(item))


def _environment_fingerprint() -> dict[str, Any]:
    """Capture every environment input that can change a research result."""
    try:
        import numba
        numba_threads = int(numba.get_num_threads())
    except Exception:
        numba_threads = None
    return {
        "schema": "photontest.research-environment.v2",
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "version_info": list(sys.version_info[:3]),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "architecture": platform.architecture()[0],
        },
        "packages": {
            "numpy": _module_version("numpy"),
            "pandas": _module_version("pandas"),
            "numba": _module_version("numba"),
            "llvmlite": _module_version("llvmlite"),
        },
        "blas": _blas_identity(),
        "numeric_thread_policy": {
            "mode": "serial_parent_or_pinned_spawn_child",
            "environment": {
                name: os.environ.get(name) for name in _NUMERIC_THREAD_ENV_VARS
            },
            "threadpools": _threadpool_identity(),
            "numba_threads": numba_threads,
        },
    }


def _default_registry_path() -> Path:
    explicit = (
        os.environ.get("PHOTONDESK_TRIAL_REGISTRY_PATH")
        or os.environ.get("PHOTONTEST_TRIAL_REGISTRY_PATH")
    )
    if explicit:
        return Path(explicit).expanduser().resolve()
    data_dir = Path(os.environ.get(
        "PHOTONDESK_DATA_DIR",
        str(Path.home() / ".local" / "share" / "photondesk"),
    )).expanduser()
    return (data_dir / "trial_registry.db").resolve()


def _output_dir(args: argparse.Namespace, config: dict[str, Any]) -> Path:
    return Path(args.output or config.get("output", "photontest-opt-output")).expanduser()


def _registry_path(args: argparse.Namespace, config: dict[str, Any], output: Path) -> Path:
    registry_arg = args.registry if args.registry is not None else config.get("registry")
    if registry_arg is None:
        return _default_registry_path()
    registry_path = Path(registry_arg).expanduser()
    if not registry_path.is_absolute():
        registry_path = (
            (output / registry_path).resolve()
            if args.registry is not None
            else (Path.cwd() / registry_path).resolve()
        )
    return registry_path.resolve()


def _cli_registry_key(
    raw_portfolio: dict,
    engine_options: dict,
    param_space: dict,
    objective: str,
    data_digest: str,
) -> str:
    from photontest.research.trial_registry import (
        data_fingerprint, param_space_hash, registry_key, strategy_hash,
    )
    strategy_identity = {
        "strategies": raw_portfolio.get("strategies", []),
        "engine_options": engine_options,
    }
    data_identity = {
        "scheme": "cli_content_digest_v1",
        "content_digest": data_digest,
    }
    return registry_key(
        strategy_hash=strategy_hash(strategy_identity),
        param_space_hash=param_space_hash(param_space),
        objective=str(objective),
        data_fingerprint=data_fingerprint(data_identity),
    )


def _read_config(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON config {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("CLI config must be a JSON object")
    return value


def _source_digest(root: Path) -> str | None:
    """Hash relevant source roots, including uncommitted edits."""
    suffixes = {".py", ".pyi", ".toml", ".cfg", ".ini", ".yaml", ".yml"}
    source_roots = (
        root / "photontest",
        root / "photontest_agent",
        root / "photontest_mcp",
        root / "photontest_bootstrap",
        root / "photondesk" / "backend" / "photondesk",
    )
    source_files = [root / name for name in ("pyproject.toml", "setup.py")]
    try:
        for source_root in source_roots:
            if source_root.is_dir():
                source_files.extend(
                    path for path in source_root.rglob("*")
                    if path.is_file() and path.suffix.lower() in suffixes
                )
        digest = hashlib.sha256()
        for path in sorted(set(source_files), key=lambda item: item.relative_to(root).as_posix()):
            relative = path.relative_to(root).as_posix().encode("utf-8")
            digest.update(relative)
            digest.update(b"\0")
            digest.update(path.read_bytes())
        return digest.hexdigest()
    except Exception:
        return None

def _git_revision(explicit_digest: str | None = None) -> str:
    """Return an immutable installed-build or clean Git commit/tree identity."""
    root = Path(__file__).resolve().parents[2]
    from photontest.research.optimization_identity import resolve_implementation_identity

    resolved, dirty = resolve_implementation_identity(source_root=root)
    if resolved is not None:
        if dirty:
            return "unknown"
        if explicit_digest is not None and str(explicit_digest).strip():
            return f"explicit:{str(explicit_digest).strip()}"
        return resolved
    if explicit_digest is not None and str(explicit_digest).strip():
        return f"explicit:{str(explicit_digest).strip()}"
    source_digest = _source_digest(root)
    if source_digest:
        return f"installed-source:{source_digest}"
    return "unknown"

def _data_digest(df: pd.DataFrame) -> str:
    """Digest the loaded data contract, including index and values, in stable column order."""
    frame = df.sort_index()
    columns = sorted(frame.columns, key=str)
    frame = frame.loc[:, columns]
    hashed = pd.util.hash_pandas_object(frame, index=True, categorize=True)
    return hashlib.sha256(hashed.to_numpy().tobytes()).hexdigest()


def _resolved_execution_inputs(
    config_path: Path, config: dict[str, Any], portfolio: PortfolioConfig,
    engine_options: dict,
) -> dict[str, Any]:
    source = str(config.get("data_source", portfolio.data_source))
    source_path = Path(source).expanduser()
    if not source_path.is_absolute() and (config_path.parent / source_path).is_file():
        source = str((config_path.parent / source_path).resolve())
    return {
        "portfolio_name": portfolio.name,
        "data_source": source,
        "start_date": str(config.get("start_date", portfolio.start_date)),
        "end_date": str(config.get("end_date", portfolio.end_date)),
        "initial_capital": float(config.get("initial_capital", portfolio.initial_capital)),
        "engine_options": _json_safe(engine_options),
        "capture_returns": True,
    }


def _apply_holdout(
    data: pd.DataFrame, portfolio: PortfolioConfig, raw_portfolio: dict, engine_options: dict,
    config: dict[str, Any], args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Seal the sample before ``holdout_start``, or log a deliberate opening before any run."""
    from photontest.research.holdout import apply_holdout
    from photontest.research.trial_registry import strategy_hash

    start = getattr(args, "holdout_start", None) or config.get("holdout_start")
    reason = getattr(args, "open_holdout", None) or config.get("open_holdout")
    reopen = bool(getattr(args, "reopen", False) or config.get("reopen", False))
    if start is None and (reason or reopen):
        raise ValueError("--open-holdout and --reopen need --holdout-start")
    if reopen and not reason:
        raise ValueError('--reopen needs --open-holdout "reason"')
    key = str(getattr(args, "holdout_key", None) or config.get("holdout_key") or portfolio.name)
    data, holdout = apply_holdout(
        data, start, open_holdout=reason, reopen=reopen, holdout_key=key,
        registry_path=_registry_path(args, config, _output_dir(args, config)) if reason else None,
        config_hash=strategy_hash({
            "portfolio": raw_portfolio,
            "engine_options": engine_options,
            "param_space": config.get("param_space"),
        }) if reason else "",
    )
    if start is None:
        print("no holdout set", file=sys.stderr)
    elif not reason:
        print(f"holdout sealed from {holdout['holdout_start']}", file=sys.stderr)
    else:
        opening = holdout.pop("holdout_opening")
        print(
            f"holdout {key!r} from {holdout['holdout_start']} OPENED (opening {opening}): {reason}",
            file=sys.stderr,
        )
    return data, holdout


def _load_inputs(
    config_path: Path, config: dict[str, Any], args: argparse.Namespace,
) -> tuple[PortfolioConfig, dict, pd.DataFrame, str, dict, dict[str, Any]]:
    raw_portfolio = config.get("portfolio")
    if not isinstance(raw_portfolio, dict):
        raise ValueError("config.portfolio must be a PortfolioConfig JSON object")
    portfolio = PortfolioConfig.from_dict(raw_portfolio)
    engine_options = dict(getattr(portfolio, "engine_options", {}) or {})
    engine_options.update(dict(config.get("engine_options", {}) or {}))
    execution_inputs = _resolved_execution_inputs(
        config_path, config, portfolio, engine_options,
    )
    spec = RunSpec(
        portfolio_name=execution_inputs["portfolio_name"],
        data_source=execution_inputs["data_source"],
        start_date=execution_inputs["start_date"],
        end_date=execution_inputs["end_date"],
        initial_capital=execution_inputs["initial_capital"],
        engine_options=engine_options,
    )
    data = load_data(spec)
    if not isinstance(data.index, pd.MultiIndex) or data.index.nlevels != 2:
        raise ValueError("loaded data must use the (date, symbol) MultiIndex contract")
    data, holdout = _apply_holdout(data, portfolio, raw_portfolio, engine_options, config, args)
    execution_inputs.update(holdout)
    digest = _data_digest(data)
    return portfolio, engine_options, data, digest, _json_safe(raw_portfolio), execution_inputs

def _direction(args: argparse.Namespace, config: dict, objective_name: str) -> str:
    return resolve_direction(objective_name, args.direction or config.get("direction"))


def _objective(value: str):
    name = str(value).strip()
    if name == "final_equity":
        return lambda _metrics, result: result.get("final_equity")
    return resolve_objective(name)


def _trial_record(trial, cell_digest: str) -> dict[str, Any]:
    return _json_safe({
        "trial_id": int(trial.trial_id),
        "cell_digest": cell_digest,
        "config": dict(trial.config),
        "objective": trial.objective,
        "metrics": trial.metrics,
        "status": trial.status,
        "error": trial.error,
        "returns": trial.returns,
        "final_equity": trial.final_equity,
        "trades": trial.trades,
        "candidate_id": trial.candidate_id,
        "executed_run_identity": trial.executed_run_identity,
        "sample_descriptor": trial.sample_descriptor,
        "runtime_seconds": trial.runtime_seconds,
    })


def _trial_row(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "trial_id": int(record["trial_id"]),
        "cell_digest": str(record["cell_digest"]),
        "config_json": _json_text(record.get("config", {})),
        "objective": record.get("objective"),
        "status": str(record.get("status", "error")),
        "error": record.get("error"),
        "final_equity": record.get("final_equity"),
        "metrics_json": _json_text(record.get("metrics", {})),
        "trades_json": _json_text(record.get("trades", [])),
        "returns_json": _json_text(record.get("returns", [])),
        "candidate_id": record.get("candidate_id"),
        "executed_run_identity": record.get("executed_run_identity"),
        "sample_descriptor_json": _json_text(record.get("sample_descriptor", {})),
    }


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "trial_id", "cell_digest", "config_json", "objective", "status", "error",
        "final_equity", "metrics_json", "trades_json", "returns_json",
        "candidate_id", "executed_run_identity", "sample_descriptor_json",
    ]
    pd.DataFrame(rows, columns=columns).sort_values("trial_id").to_parquet(
        path, index=False, engine="pyarrow", compression="snappy",
    )


def _base_manifest(
    *, config: dict, raw_portfolio: dict, data_digest: str, engine_options: dict,
    method: str, seed: int, objective: str, direction: str,
    code_revision: str, execution_inputs: dict[str, Any],
    workers: int = 1, environment_fingerprint: dict[str, Any] | None = None,
    resume_identity: dict[str, Any] | None = None, registry_path: Path | None = None,
) -> tuple[dict, dict]:
    environment_fingerprint = environment_fingerprint or {}
    params = {
        "portfolio": raw_portfolio,
        "param_space": config.get("param_space", {}),
        "method": method,
        "objective": objective,
        "direction": direction,
        "initial_capital": execution_inputs["initial_capital"],
        "execution_inputs": execution_inputs,
    }
    controls = {
        "method": method,
        "seed": int(seed),
        "objective": objective,
        "direction": direction,
        "param_space": config.get("param_space", {}),
        "engine_options": engine_options,
        "data_digest": data_digest,
        "code_revision": code_revision,
        "execution_inputs": execution_inputs,
        "workers": int(workers),
        "environment_fingerprint": environment_fingerprint,
    }
    source = {"portfolio": raw_portfolio, "data_digest": data_digest}
    provenance = build_research_provenance(
        kind="optimization", source=source, controls=controls,
        candidates=None, selected=None, result=None,
    )
    registry_text = str(registry_path) if registry_path is not None else None
    manifest = {
        "artifact_schema": "photontest.research-cli.v2",
        "artifact_type": "sweep",
        "status": "partial",
        "params": params,
        "seed": int(seed),
        "workers": int(workers),
        "data_digest": data_digest,
        "engine_options": _json_safe(engine_options),
        "code_revision": code_revision,
        "execution_inputs": execution_inputs,
        "environment_fingerprint": environment_fingerprint,
        "resume_identity": resume_identity or {},
        "registry": registry_text,
        "interop": {
            "mode": "shared_sqlite_journal_schema",
            "optimization_journal": {
                "schema": "photontest.optimization-journal.v1",
                "native_location": "optimization_journal.sqlite3",
                "photondesk_location": "managed PhotonDesk connection",
            },
            "trial_registry": {
                "path": registry_text,
                "key_scheme": "strategy_hash|param_space_hash|objective|data_fingerprint",
                "cli_data_identity": "loaded OHLCV content digest",
                "photondesk_data_identity": "data_source plus start_date plus end_date",
            },
            "reason": "Native and PhotonDesk resume use one journal implementation; the separate TrialRegistry remains only the cross-run honest-N store.",
        },
        "provenance": provenance,
    }
    return manifest, provenance

def _run_sweep(config_path: Path, config: dict, args: argparse.Namespace) -> dict[str, Any]:
    objective_name = str(args.objective or config.get("objective", "sharpe"))
    validate_objective_label(objective_name)
    portfolio, engine_options, data, data_digest, raw_portfolio, execution_inputs = (
        _load_inputs(config_path, config, args)
    )
    param_space = config.get("param_space")
    if not isinstance(param_space, dict) or not param_space:
        raise ValueError("config.param_space must be a non-empty object")
    method = str(args.method or config.get("method", "grid")).lower()
    direction = _direction(args, config, objective_name)
    seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    n_iter = int(config.get("n_iter", 50))  # RES-13: the same default as WFO and the API
    max_trials = int(config.get("max_trials", 5000))
    workers = max(
        1,
        int(args.workers if args.workers is not None else config.get("n_workers", 1)),
    )
    validate_param_space(param_space, method=method, portfolio_config=portfolio)
    plan = freeze_optimization_plan(
        param_space,
        method=method,
        n_iter=n_iter,
        seed=seed,
        max_trials=max_trials,
    )
    code_revision = _git_revision(
        config.get("code_digest", getattr(args, "code_digest", None))
    )
    if code_revision == "unknown":
        raise ValueError(
            "optimization journaling requires a known code identity; supply "
            "config.code_digest or --code-digest"
        )
    if getattr(args, "keep_errors", False):
        raise ValueError(
            "--keep-errors is obsolete: terminal error/empty receipts are always immutable; "
            "clone into a new output directory to rerun them"
        )
    if getattr(args, "ignore_env_mismatch", False):
        raise ValueError(
            "--ignore-env-mismatch is unsupported by exact resume; clone into a new output"
        )

    environment_fingerprint = _environment_fingerprint()
    # Loaded threadpool libraries are runtime-observation evidence, but the set can grow after the
    # first trial in one Python process. Bind stable package/build/thread-policy inputs for resume.
    environment_fingerprint = json.loads(json.dumps(environment_fingerprint))
    environment_fingerprint["numeric_thread_policy"].pop("threadpools", None)
    output = _output_dir(args, config)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    registry_path = _registry_path(args, config, output)
    journal_path = (output / "optimization_journal.sqlite3").resolve()
    if not args.resume and journal_path.exists():
        raise ValueError(
            f"optimization journal already exists at {journal_path}; use --resume or a new output"
        )
    registry = TrialRegistry(registry_path)
    journal = OptimizationJournal.open_path(journal_path)
    if args.resume:
        journal.recover_interrupted()
    honest_registry_key = _cli_registry_key(
        raw_portfolio, engine_options, param_space, objective_name, data_digest,
    )
    try:
        cache = _as_cache(data)
        sample_descriptor = build_full_history_sample_descriptor(cache)
        run_identity = build_optimization_run_identity(
            implementation_identity=code_revision,
            implementation_dirty=False,
            base_strategy_identity=identity(
                {"portfolio": raw_portfolio, "execution_inputs": execution_inputs}
            ),
            data_identity=data_digest,
            sample_descriptor=sample_descriptor,
            method=method,
            parameter_space=param_space,
            seed=seed,
            n_iter=n_iter,
            max_trials=max_trials,
            objective=_objective(objective_name),
            objective_identity=objective_name,
            direction=direction,
            initial_capital=execution_inputs["initial_capital"],
            engine_options={
                "engine": engine_options,
                "execution": execution_inputs,
                "environment": environment_fingerprint,
            },
            capture_returns=True,
            cost_model=engine_options,
        )
        journal.create_or_open("cli-sweep", run_identity, plan)
        current_status = journal.status("cli-sweep")
        if args.resume:
            if current_status in {"interrupted", "failed"}:
                journal.start("cli-sweep", resume=True)
            elif current_status != "completed":
                raise ValueError(f"cannot resume optimization in {current_status!r} state")
        else:
            journal.start("cli-sweep")

        remaining = list(journal.missing_work_items("cli-sweep"))
        if args.stop_after is not None:
            remaining = remaining[: max(0, int(args.stop_after))]
        build = make_build_fn(
            portfolio,
            base_engine_options=engine_options,
            sample_descriptor=sample_descriptor,
        )
        for chunk_start in range(0, len(remaining), workers):
            chunk = remaining[chunk_start : chunk_start + workers]
            evaluated = optimize_work_items(
                build,
                cache,
                chunk,
                objective=_objective(objective_name),
                method=method,
                direction=direction,
                initial_capital=execution_inputs["initial_capital"],
                capture_returns=True,
                n_workers=workers,
                seed=seed,
                sample_descriptor=sample_descriptor,
            )
            if len(evaluated.trials) != len(chunk):
                raise RuntimeError(
                    f"optimizer returned {len(evaluated.trials)} trials for a "
                    f"{len(chunk)}-cell chunk"
                )
            for item, trial in zip(chunk, evaluated.trials):
                journal.record_trial("cli-sweep", trial)
                registry.record_trials(
                    honest_registry_key,
                    [_trial_registry_config_hash(dict(item.config))],
                )

        terminal_trials = journal.load_trials("cli-sweep")
        plan_by_ordinal = {item.ordinal: item for item in plan.work_items}
        completed = [
            _trial_record(trial, plan_by_ordinal[trial.trial_id].cell_digest)
            for trial in terminal_trials
        ]
        rows = [_trial_row(record) for record in completed]
        parquet_path = output / "results.parquet"
        _write_parquet(parquet_path, rows)
        n_ok = sum(1 for record in completed if record.get("status") == "ok")
        n_error = len(completed) - n_ok
        all_terminal = len(completed) == len(plan.work_items)
        complete = all_terminal and n_error == 0
        if all_terminal and journal.status("cli-sweep") != "completed":
            journal.set_status("cli-sweep", "completed" if complete else "failed")
            journal.finalize("cli-sweep", version=1)
        elif not all_terminal and journal.status("cli-sweep") == "running":
            journal.set_status("cli-sweep", "interrupted")

        resume_identity = {
            "schema": "photontest.optimization-journal.v1",
            "identity_sha256": run_identity.digest,
            "plan_sha256": plan.digest,
        }
        manifest, provenance = _base_manifest(
            config=config,
            raw_portfolio=raw_portfolio,
            data_digest=data_digest,
            engine_options=engine_options,
            method=method,
            seed=seed,
            objective=objective_name,
            direction=direction,
            code_revision=code_revision,
            execution_inputs=execution_inputs,
            workers=workers,
            environment_fingerprint=environment_fingerprint,
            resume_identity=resume_identity,
            registry_path=registry_path,
        )
        valid = [
            record
            for record in completed
            if record.get("status") == "ok" and record.get("objective") is not None
        ]
        best = None
        if valid:
            best = (max if direction != "min" else min)(
                valid, key=lambda record: float(record["objective"])
            )
        result_identity = {
            "rows": rows,
            "complete": complete,
            "n_ok": n_ok,
            "n_error": n_error,
        }
        manifest["status"] = (
            "complete" if complete else ("failed" if all_terminal else "partial")
        )
        manifest["n_cells"] = len(plan.work_items)
        manifest["n_completed"] = len(completed)
        manifest["n_ok"] = n_ok
        manifest["n_error"] = n_error
        manifest["honest_n"] = {
            "registry_key": honest_registry_key,
            "n": registry.trial_count(honest_registry_key),
            "data_identity_scheme": "cli_content_digest_v1",
        }
        selected_identity = dict(best) if best is not None else None
        if selected_identity is not None:
            selected_identity.pop("runtime_seconds", None)
        manifest["provenance"] = finalize_research_provenance(
            provenance,
            result_identity,
            selected=selected_identity,
            candidates=[record.get("config", {}) for record in completed],
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return {
            "status": manifest["status"],
            "n_completed": len(completed),
            "n_cells": len(plan.work_items),
            "results": str(parquet_path),
            "manifest": str(manifest_path),
            "registry": str(registry_path),
            "journal": str(journal_path),
        }
    finally:
        journal.close()
        registry.close()


def _trial_registry_config_hash(config: Any) -> str:
    from photontest.research.trial_registry import strategy_hash
    return strategy_hash(config)


def _run_wfo(config_path: Path, config: dict, args: argparse.Namespace) -> dict[str, Any]:
    if args.workers is not None:
        raise ValueError("--workers is not supported in WFO mode; WFO worker routing is not implemented")
    objective_name = str(args.objective or config.get("objective", "sharpe"))
    validate_objective_label(objective_name)
    environment_fingerprint = _environment_fingerprint()
    environment_fingerprint = json.loads(json.dumps(environment_fingerprint))
    environment_fingerprint["numeric_thread_policy"].pop("threadpools", None)
    portfolio, engine_options, data, data_digest, raw_portfolio, execution_inputs = _load_inputs(config_path, config, args)
    param_space = config.get("param_space")
    if not isinstance(param_space, dict) or not param_space:
        raise ValueError("config.param_space must be a non-empty object")
    method = str(args.method or config.get("method", "grid")).lower()
    direction = _direction(args, config, objective_name)
    seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    wfo = dict(config.get("wfo", {}) or {})
    error_policy = str(wfo.get("error_policy", "raise"))
    n_windows = int(wfo.get("n_windows", config.get("n_windows", 3)))
    anchored = bool(wfo.get("anchored", True))
    warmup_bars = int(wfo.get("warmup_bars", 60))
    n_iter = int(config.get("n_iter", 50))
    max_trials = int(config.get("max_trials", 5000))
    validate_param_space(param_space, method=method, portfolio_config=portfolio)
    build = make_build_fn(portfolio, base_engine_options=engine_options)
    output = _output_dir(args, config)
    output.mkdir(parents=True, exist_ok=True)
    journal_path = (output / "optimization_journal.sqlite3").resolve()
    if not args.resume and journal_path.exists():
        raise ValueError(
            f"optimization journal already exists at {journal_path}; use --resume or a new output"
        )
    code_revision = _git_revision(config.get("code_digest", getattr(args, "code_digest", None)))
    if code_revision == "unknown":
        raise ValueError("WFO resume requires a known code identity; supply --code-digest")
    plan = wfo_window_plan(
        data,
        n_windows=n_windows,
        anchored=anchored,
        warmup_bars=warmup_bars,
        in_sample_bars=wfo.get("in_sample_bars"),
        oos_bars=wfo.get("oos_bars"),
        step_bars=wfo.get("step_bars"),
    )
    objective_fn = _objective(objective_name)
    optimization_identity = build_optimization_run_identity(
        implementation_identity=code_revision,
        implementation_dirty=False,
        base_strategy_identity=identity(
            {"portfolio": raw_portfolio, "execution_inputs": execution_inputs}
        ),
        data_identity=data_digest,
        sample_descriptor={
            "role": "walk_forward", "start": plan[0]["is_date_range"][0],
            "end": plan[-1]["oos_date_range"][1], "window_count": len(plan),
        },
        method=method,
        parameter_space=param_space,
        seed=seed,
        n_iter=n_iter,
        max_trials=max_trials,
        objective=objective_fn,
        objective_identity=objective_name,
        direction=direction,
        initial_capital=execution_inputs["initial_capital"],
        engine_options={
            "engine": engine_options,
            "execution": execution_inputs,
            "environment": environment_fingerprint,
        },
        capture_returns=False,
        cost_model=engine_options,
    )
    wfo_identity = build_wfo_run_identity(
        optimization_identity.document,
        plan,
        anchored=anchored,
        warmup_bars=warmup_bars,
        error_policy=error_policy,
        capture_candidate_oos=False,
    )
    journal = OptimizationJournal.open_path(journal_path)
    run_id = "native-wfo"
    try:
        if args.resume:
            journal.recover_interrupted()
        journal.create_or_open_wfo(run_id, wfo_identity, plan)
        journal.start_wfo(run_id, resume=args.resume)
        completed = [
            wfo_window_from_receipt(receipt)
            for receipt in journal.load_wfo_windows(run_id)
        ]
        stop = {"requested": False, "new": 0}

        def on_window(window) -> None:
            journal.record_wfo_window(run_id, wfo_window_receipt(window))
            stop["new"] += 1
            if args.stop_after is not None and stop["new"] >= int(args.stop_after):
                stop["requested"] = True

        result = walk_forward_optimize(
            build, data, param_space, objective=objective_fn,
            method=method, direction=direction,
            n_windows=n_windows, anchored=anchored, warmup_bars=warmup_bars,
            in_sample_bars=wfo.get("in_sample_bars"), oos_bars=wfo.get("oos_bars"),
            step_bars=wfo.get("step_bars"), initial_capital=execution_inputs["initial_capital"],
            n_iter=n_iter, seed=seed, max_trials=max_trials, error_policy=error_policy,
            n_workers=max(1, int(args.workers if args.workers is not None
                                 else config.get("n_workers", 1))),
            should_cancel=lambda: stop["requested"], on_window_commit=on_window,
            resume=args.resume, completed_windows=completed,
        )
        if result.cancelled:
            journal.set_wfo_status(run_id, "interrupted")
            return {
                "status": "partial", "n_completed": len(result.windows),
                "n_windows": len(plan), "journal": str(journal_path),
            }
        journal.finalize_wfo(run_id)
        journal.set_wfo_status(run_id, "completed")
    except Exception:
        try:
            journal.set_wfo_status(run_id, "failed")
        except Exception:
            pass
        raise
    finally:
        journal.close()
    rows = []
    for window in result.windows:
        rows.append({
            "window": int(window.index),
            "status": window.status,
            "is_start": str(window.is_date_range[0]), "is_end": str(window.is_date_range[1]),
            "oos_start": str(window.oos_date_range[0]), "oos_end": str(window.oos_date_range[1]),
            "best_config_json": _json_text(window.best_config),
            "is_objective": _jsonable(window.is_objective),
            "oos_return": _jsonable(window.oos_return),
            "is_metrics_json": _json_text(window.is_metrics),
            "oos_metrics_json": _json_text(window.oos_metrics),
            "oos_equity_json": _json_text(window.oos_equity),
        })
    parquet_path = output / "results.parquet"
    pd.DataFrame(rows).to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")
    controls = {
        "method": method, "seed": seed, "objective": objective_name, "direction": direction,
        "param_space": param_space, "engine_options": engine_options,
        "data_digest": data_digest, "code_revision": code_revision,
        "execution_inputs": execution_inputs, "wfo": wfo,
        "environment_fingerprint": environment_fingerprint,
    }
    provenance = build_research_provenance(
        kind="walk_forward", source={"portfolio": raw_portfolio, "data_digest": data_digest},
        controls=controls, candidates=result.param_history, selected=result.param_history,
    )
    manifest = {
        "artifact_schema": "photontest.research-cli.v2", "artifact_type": "wfo", "status": "complete",
        "params": {"portfolio": raw_portfolio, "param_space": param_space, "wfo": wfo},
        "seed": seed, "data_digest": data_digest, "engine_options": _json_safe(engine_options),
        "code_revision": code_revision, "execution_inputs": execution_inputs,
        "environment_fingerprint": environment_fingerprint, "workers": None,
        "n_windows": len(result.windows),
        "windows_used": _json_safe(result.windows_used),
        "summary": serialize_wfo_result(result),
        "interop": {"mode": "separate_surfaces", "reason": "PhotonDesk SQLite runs and standalone WFO parquet have different persistence contracts."},
        "provenance": finalize_research_provenance(provenance, rows, selected=result.param_history, candidates=result.param_history),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return {
        "status": "complete", "n_windows": len(result.windows),
        "results": str(parquet_path), "manifest": str(output / "manifest.json"),
        "journal": str(journal_path),
    }


def _run_cost_ladder(config_path: Path, config: dict, args: argparse.Namespace) -> dict[str, Any]:
    from photontest.research.cost_ladder import run_cost_ladder
    from photontest.research.optimizer import _unpack_build

    portfolio, engine_options, data, data_digest, _raw, execution_inputs = _load_inputs(
        config_path, config, args,
    )
    raw = args.multipliers if args.multipliers is not None else config.get("multipliers", (0, 1, 2))
    if isinstance(raw, str):
        raw = [part for part in raw.split(",") if part.strip()]
    multipliers = [float(value) for value in raw]
    if not multipliers:
        raise ValueError("--multipliers needs at least one value, e.g. 0,1,2")
    built = _unpack_build(make_build_fn(portfolio, base_engine_options=engine_options)({}))
    table = run_cost_ladder(
        built.strategies, _as_cache(data), execution_inputs["initial_capital"],
        built.options, multipliers,
    )
    output = _output_dir(args, config)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "cost_ladder.csv"
    table.to_csv(path)
    return {
        "status": "complete",
        "results": str(path),
        "data_digest": data_digest,
        "rows": _json_safe(table.reset_index().to_dict(orient="records")),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="photontest-opt", description="Run canonical PhotonTest sweeps or walk-forward research")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--keep-errors", action="store_true",
        help="obsolete and rejected; terminal error/empty receipts are immutable",
    )
    parser.add_argument(
        "--ignore-env-mismatch", action="store_true",
        help="obsolete and rejected; identity mismatch requires a cloned optimization",
    )
    parser.add_argument("--stop-after", type=int, help="evaluate only this many missing cells, useful for interruption/resume tests")
    parser.add_argument("--mode", choices=("sweep", "wfo", "cost-ladder"))
    parser.add_argument(
        "--multipliers",
        help="cost-ladder mode: comma-separated cost multipliers (default 0,1,2); "
             "Python/protocol portfolios only, .rts runs keep their costs in the script",
    )
    parser.add_argument(
        "--holdout-start", metavar="YYYY-MM-DD",
        help="seal the research sample: use only data before this date (default: no holdout)",
    )
    parser.add_argument(
        "--open-holdout", metavar="REASON",
        help="run on the full range, including the holdout; the opening is logged",
    )
    parser.add_argument(
        "--reopen", action="store_true",
        help="allow a second --open-holdout of the same holdout; logged too",
    )
    parser.add_argument(
        "--holdout-key",
        help="name of the holdout family for --open-holdout (default: the portfolio name)",
    )
    parser.add_argument("--method", choices=("grid", "random"))
    parser.add_argument("--objective")
    parser.add_argument("--direction", choices=("min", "max"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--code-digest", help="explicit immutable source digest for resume when Git/source hashing is unavailable")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = args.config.expanduser().resolve()
    config = _read_config(config_path)
    mode = str(args.mode or config.get("mode", "sweep")).lower()
    try:
        if mode == "wfo":
            result = _run_wfo(config_path, config, args)
        elif mode == "cost-ladder":
            result = _run_cost_ladder(config_path, config, args)
        else:
            result = _run_sweep(config_path, config, args)
    except Exception as exc:
        print(f"photontest-opt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
