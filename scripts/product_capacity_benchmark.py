"""Reproducible product-facing capacity envelopes for PhotonTest.

Elapsed time and RSS are advisory workstation measurements. Deterministic
result identity, zero fallbacks, observed compiled DSL execution, and successful
memory measurement are the release gates.
"""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import runpy
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    calculate_metrics_safe,
    convert_to_result_model,
)
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.services.result_store import ResultStore
from photontest.engine import run as run_module
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache

SCHEMA_VERSION = "photontest.product-capacity.v2"
SCENARIO_IDS = (
    "daily_dsl.v1",
    "intraday_dsl_persistence.v1",
    "python_callback_scale.v1",
    "photondesk_clean_wheel_journey.v1",
)
DEFAULT_OUTPUT_ROOT = ROOT / "reconciliation_outputs/product_capacity"


@dataclass(frozen=True)
class PreparedProfile:
    profile_id: str
    frame: pd.DataFrame
    strategies: list[AdvancedStrategy]
    options: dict[str, Any]
    fixture: dict[str, Any]


class ProcessTreeRssSampler(AbstractContextManager["ProcessTreeRssSampler"]):
    def __init__(self, interval_seconds: float = 0.02) -> None:
        try:
            import psutil
        except (
            ImportError
        ) as exc:  # pragma: no cover - depends on benchmark environment
            raise RuntimeError(
                "psutil is required for process-tree RSS measurement"
            ) from exc
        self._psutil = psutil
        self._process = psutil.Process(os.getpid())
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_bytes = 0

    def _sample_once(self) -> None:
        total = 0
        processes = [self._process]
        try:
            processes.extend(self._process.children(recursive=True))
        except self._psutil.Error:
            pass
        for process in processes:
            try:
                total += int(process.memory_info().rss)
            except self._psutil.Error:
                continue
        self.peak_bytes = max(self.peak_bytes, total)

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self._interval)

    def __enter__(self) -> "ProcessTreeRssSampler":
        # Establish a deterministic baseline even when the measured operation
        # completes before the background sampler receives its first timeslice.
        self._sample_once()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._interval * 4))
        self._sample_once()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_identity(frame: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype=np.uint64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _json_identity(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def _daily_frame(*, smoke: bool) -> pd.DataFrame:
    seed = 20260717
    rng = np.random.default_rng(seed)
    bar_count = 80 if smoke else 756
    symbol_count = 4 if smoke else 64
    dates = pd.bdate_range("2021-01-04", periods=bar_count)
    symbols = [f"D{i:03d}" for i in range(symbol_count)]
    shocks = rng.normal(0.00025, 0.012, size=(bar_count, symbol_count))
    close = 40.0 * np.exp(np.cumsum(shocks, axis=0))
    overnight = rng.normal(0.0, 0.002, size=close.shape)
    open_ = close * np.exp(overnight)
    width = np.abs(rng.normal(0.006, 0.002, size=close.shape))
    high = np.maximum(open_, close) * (1.0 + width)
    low = np.minimum(open_, close) * (1.0 - width)
    volume = rng.integers(100_000, 5_000_000, size=close.shape).astype(float)
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    return pd.DataFrame(
        {
            "O": open_.reshape(-1),
            "H": high.reshape(-1),
            "L": low.reshape(-1),
            "C": close.reshape(-1),
            "V": volume.reshape(-1),
        },
        index=index,
    )


def _daily_profile(*, smoke: bool) -> PreparedProfile:
    frame = _daily_frame(smoke=smoke)
    strategies = [
        AdvancedStrategy(
            name="daily_momentum",
            side="long",
            entry_setup="C > MA(C,20) & ROC(C,20) > 0",
            exit_rule="C < MA(C,20)",
            setup_score="ROC(C,20)",
            max_positions=8,
            qty_type="percent",
            quantity=0.08,
        ),
        AdvancedStrategy(
            name="daily_mean_reversion",
            side="long",
            entry_setup="RSI(5) < 30 & C > MA(C,100)",
            exit_rule="RSI(5) > 55 | bars_held >= 8",
            setup_score="-RSI(5)",
            max_positions=8,
            qty_type="percent",
            quantity=0.06,
        ),
        AdvancedStrategy(
            name="daily_breakout",
            side="long",
            entry_setup="C > Highest(C,50)[1]",
            exit_rule="C < MA(C,20)",
            setup_score="ROC(C,50)",
            max_positions=8,
            qty_type="percent",
            quantity=0.06,
        ),
    ]
    if smoke:
        strategies = strategies[:2]
    return PreparedProfile(
        profile_id="daily_research",
        frame=frame,
        strategies=strategies,
        options={
            "engine": "photon",
            "timeframe": "1d",
            "shared_cash": True,
            "selector_mode": "realtest",
            "time_index_guard": "strict",
        },
        fixture={
            "class": "deterministic_synthetic_capacity_fixture",
            "generator": "daily_log_returns_v1",
            "seed": 20260717,
            "scaled_or_duplicated_symbols": False,
            "input_sha256": _frame_identity(frame),
        },
    )


def _load_example(relative_path: str) -> dict[str, Any]:
    return runpy.run_path(str(ROOT / relative_path))


def _intraday_profile(*, smoke: bool) -> PreparedProfile:
    data_path = ROOT / "tests/fixtures/data/etfs_5m.parquet"
    frame = pd.read_parquet(data_path)
    if smoke:
        keep_dates = frame.index.get_level_values("date").unique()[:78]
        frame = frame.loc[frame.index.get_level_values("date").isin(keep_dates)]
    strategies = [
        _load_example(
            "examples/dsl_strategies/advanced/intraday/intraday_opening_range.py"
        )["strategy"],
        _load_example("examples/dsl_strategies/advanced/intraday/intraday_rsi_mr.py")[
            "strategy"
        ],
        _load_example("examples/dsl_strategies/advanced/mtf/mtf_hourly_minute.py")[
            "strategy"
        ],
    ]
    if smoke:
        strategies = strategies[:2]
    return PreparedProfile(
        profile_id="intraday_research",
        frame=frame,
        strategies=strategies,
        options={
            "engine": "photon",
            "timeframe": "5m",
            "market": "equity",
            "bars_per_session": 78,
            "shared_cash": True,
            "allow_multi_strategy_same_symbol": True,
            "selector_mode": "realtest",
            "time_index_guard": "off" if not smoke else "strict",
        },
        fixture={
            "class": "public_real_intraday_fixture",
            "source_path": str(data_path.relative_to(ROOT)).replace("\\", "/"),
            "source_sha256": _sha256_file(data_path),
            "input_sha256": _frame_identity(frame),
            "scaled_or_duplicated_symbols": False,
            "higher_timeframe_input": "deterministically aggregated from the same 5m fixture",
        },
    )


def prepare_profile(profile_id: str, *, smoke: bool = False) -> PreparedProfile:
    if profile_id in {"daily_research", "daily_dsl.v1"}:
        return _daily_profile(smoke=smoke)
    if profile_id in {"intraday_research", "intraday_dsl_persistence.v1"}:
        return _intraday_profile(smoke=smoke)
    raise ValueError(f"Unknown profile: {profile_id}")


def _result_identity(result: dict[str, Any] | list[dict[str, Any]]) -> str:
    results = result if isinstance(result, list) else [result]
    digest = hashlib.sha256()
    for item in results:
        digest.update(
            str(item.get("name") or item.get("strategy_name")).encode("utf-8")
        )
        digest.update(
            np.asarray([float(item["final_equity"])], dtype=np.float64).tobytes()
        )
        digest.update(
            np.asarray(item.get("equity_curve", []), dtype=np.float64).tobytes()
        )
        for trade in item.get("trades", []):
            material = (
                trade.get("symbol"),
                trade.get("side"),
                trade.get("entry_date"),
                trade.get("exit_date"),
                trade.get("shares"),
                trade.get("entry_price"),
                trade.get("exit_price"),
                trade.get("pnl"),
            )
            digest.update(
                json.dumps(material, separators=(",", ":"), default=str).encode("utf-8")
            )
    return digest.hexdigest()


def _aggregate_counters(
    result: dict[str, Any] | list[dict[str, Any]], key: str
) -> dict[str, int]:
    results = result if isinstance(result, list) else [result]
    totals: dict[str, int] = {}
    for item in results:
        for name, value in (item.get(key) or {}).items():
            totals[str(name)] = totals.get(str(name), 0) + int(value)
    return totals


def _result_artifact_size(result: dict[str, Any] | list[dict[str, Any]]) -> int:
    """Measure the exact canonical equity-and-trades correctness artifact."""
    results = result if isinstance(result, list) else [result]
    total = 0
    for item in results:
        total += np.asarray(item.get("equity_curve", []), dtype=np.float64).nbytes
        total += len(
            json.dumps(item.get("trades", []), default=str, separators=(",", ":")).encode(
                "utf-8"
            )
        )
    return max(1, total)


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _run_once(
    profile: PreparedProfile,
) -> tuple[float, int, str, dict[str, int], dict[str, int], int, bool, list[str | None]]:
    execution_paths: list[str | None] = []
    simulation = run_module.run_simulation

    def observe_simulation(*args, **kwargs):
        state = simulation(*args, **kwargs)
        execution_paths.append(state.core_path)
        return state

    sampler = ProcessTreeRssSampler()
    started = perf_counter()
    run_module.run_simulation = observe_simulation
    try:
        with sampler:
            result = run_backtest_advanced_fast(
                profile.strategies,
                profile.frame,
                100_000.0,
                dict(profile.options),
            )
            artifact_size = _result_artifact_size(result)
            reopened_exactly = True
            if profile.profile_id == "intraday_research":
                with tempfile.TemporaryDirectory(prefix="photontest-capacity-persist-") as raw:
                    store = ResultStore(data_dir=Path(raw))
                    dates = profile.frame.index.get_level_values("date")
                    spec = RunSpec(
                        portfolio_name="capacity_intraday_dsl",
                        data_source="fixture:tests/fixtures/data/etfs_5m.parquet",
                        start_date=str(pd.Timestamp(dates.min()).date()),
                        end_date=str(pd.Timestamp(dates.max()).date()),
                        initial_capital=100_000.0,
                        engine_options=dict(profile.options),
                        notes="Versioned product capacity benchmark.",
                    )
                    record = store.create_run(spec)
                    persisted_result = result[-1] if isinstance(result, list) else result
                    model = convert_to_result_model(
                        record.run_id,
                        spec,
                        persisted_result,
                        calculate_metrics_safe(
                            persisted_result, initial_capital=100_000.0
                        ),
                    )
                    store.save_result(record.run_id, model)
                    reopened = store.load_result(record.run_id)
                    reopened_exactly = reopened is not None and reopened.to_dict() == model.to_dict()
                    artifact_size = _directory_size(Path(record.artifact_path))
    finally:
        run_module.run_simulation = simulation
    elapsed = perf_counter() - started
    return (
        elapsed,
        sampler.peak_bytes,
        _result_identity(result),
        _aggregate_counters(result, "fallback_counts"),
        _aggregate_counters(result, "runtime_path_counters"),
        artifact_size,
        reopened_exactly,
        execution_paths,
    )


class _CapacityCallbackStrategy(PythonStrategy):
    """Deterministic per-bar callback workload used only by the corpus."""

    strategy_id = "photontest.benchmark.python-callback.v1"
    name = "capacity_python_callback"
    side = "long"
    max_positions = 8
    qty_type = "percent"
    quantity = 0.05

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        entries = np.zeros_like(cache.C, dtype=bool)
        entries[10::17] = True
        return entries

    def evaluate_exit(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> bool:
        return bars_held >= 6 or arrays["C"][bar] < fill_price * 0.98


def _python_scale_frame(scale: str, *, smoke: bool) -> pd.DataFrame:
    full_shapes = {"small": (126, 8), "medium": (252, 24), "large": (504, 48)}
    smoke_shapes = {"small": (32, 2), "medium": (48, 3), "large": (64, 4)}
    bars, symbol_count = (smoke_shapes if smoke else full_shapes)[scale]
    rng = np.random.default_rng(20260722 + list(full_shapes).index(scale))
    dates = pd.bdate_range("2022-01-03", periods=bars)
    symbols = [f"P{i:03d}" for i in range(symbol_count)]
    close = 75.0 * np.exp(
        np.cumsum(rng.normal(0.0002, 0.01, size=(bars, symbol_count)), axis=0)
    )
    open_ = close * np.exp(rng.normal(0.0, 0.001, size=close.shape))
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    return pd.DataFrame(
        {
            "O": open_.reshape(-1),
            "H": (np.maximum(open_, close) * 1.004).reshape(-1),
            "L": (np.minimum(open_, close) * 0.996).reshape(-1),
            "C": close.reshape(-1),
            "V": np.full(close.size, 500_000.0),
        },
        index=index,
    )


def _run_python_scales_once(
    frames: dict[str, pd.DataFrame],
) -> tuple[float, int, str, int, dict[str, dict[str, Any]]]:
    sampler = ProcessTreeRssSampler()
    started = perf_counter()
    scale_results: dict[str, dict[str, Any]] = {}
    digest = hashlib.sha256()
    artifact_size = 0
    with sampler:
        for scale in ("small", "medium", "large"):
            symbols = tuple(
                str(symbol)
                for symbol in frames[scale].index.get_level_values("symbol").unique()
            )
            result = run_backtest_protocol(
                _CapacityCallbackStrategy(),
                frames[scale],
                initial_capital=100_000.0,
                options={
                    "market": "equity",
                    "account_model": "usd_cash_equities",
                    "instrument_metadata_by_symbol": {
                        symbol: {"price_currency": "USD", "point_value": 1.0}
                        for symbol in symbols
                    },
                },
            )
            result_digest = _result_identity(result)
            result_size = _result_artifact_size(result)
            digest.update(scale.encode("utf-8"))
            digest.update(result_digest.encode("ascii"))
            artifact_size += result_size
            scale_results[scale] = {
                "input_sha256": _frame_identity(frames[scale]),
                "row_count": len(frames[scale]),
                "correctness_digest_sha256": result_digest,
                "artifact_size_bytes": result_size,
            }
    return (
        perf_counter() - started,
        sampler.peak_bytes,
        digest.hexdigest(),
        artifact_size,
        scale_results,
    )


def _run_python_callback_scenario(
    *, cold_runs: int, warm_runs: int, smoke: bool
) -> dict[str, Any]:
    cold = [
        _run_python_scales_once(
            {scale: _python_scale_frame(scale, smoke=smoke) for scale in ("small", "medium", "large")}
        )
        for _ in range(max(1, int(cold_runs)))
    ]
    frames = {
        scale: _python_scale_frame(scale, smoke=smoke)
        for scale in ("small", "medium", "large")
    }
    warm = [
        _run_python_scales_once(frames) for _ in range(max(1, int(warm_runs)))
    ]
    rows = cold + warm
    digests = [row[2] for row in rows]
    gates = {
        "deterministic_correctness_digest": len(set(digests)) == 1,
        "all_scale_tiers_recorded": set(rows[0][4]) == {"small", "medium", "large"},
        "memory_measurement_completed": all(row[1] > 0 for row in rows),
        "artifact_measurement_completed": all(row[3] > 0 for row in rows),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if all(gates.values()) else "failed",
        "scenario_id": "python_callback_scale.v1",
        "scenario_version": 1,
        "smoke": bool(smoke),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "git": _git_environment(),
        "environment": _runtime_environment(),
        "fixture": {
            "class": "deterministic_python_callback_scale_fixture",
            "strategy_identity": _CapacityCallbackStrategy.strategy_id,
            "input_sha256_by_scale": {
                scale: _frame_identity(frame) for scale, frame in frames.items()
            },
        },
        "identities": {
            "strategy_id": _CapacityCallbackStrategy.strategy_id,
            "strategy_source_sha256": _sha256_file(Path(__file__)),
            "input_sha256_by_scale": {
                scale: _frame_identity(frame) for scale, frame in frames.items()
            },
        },
        "shape": {"scale_count": 3, "scales": rows[0][4]},
        "measurement": {
            "cold_state": "new generated inputs; interpreter and library caches retained",
            "warm_state": "same prepared input frames in the same interpreter",
            "cold_seconds": [row[0] for row in cold],
            "cold_median_seconds": statistics.median(row[0] for row in cold),
            "cold_p95_seconds": _percentile([row[0] for row in cold], 95),
            "warm_seconds": [row[0] for row in warm],
            "warm_median_seconds": statistics.median(row[0] for row in warm),
            "warm_p95_seconds": _percentile([row[0] for row in warm], 95),
            "peak_process_tree_rss_bytes": max(row[1] for row in rows),
            "artifact_size_bytes": max(row[3] for row in rows),
            "memory_method": "psutil process + recursive children, 20ms polling",
        },
        "correctness_digest_sha256": digests[0],
        "correctness_digests": digests,
        "hard_gates": gates,
        "advisory_timing_only": True,
    }


def _venv_executable(venv: Path, name: str) -> Path:
    directory = venv / ("Scripts" if os.name == "nt" else "bin")
    suffix = ".exe" if os.name == "nt" else ""
    return directory / f"{name}{suffix}"


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_installed_photondesk_smoke(executable: Path) -> tuple[float, int]:
    """Reuse the installed-launch journey while observing its shutdown boundary."""
    helper = runpy.run_path(str(ROOT / "scripts/smoke_photondesk_installed.py"))
    original_subprocess = helper["subprocess"]
    observed: dict[str, Any] = {
        "cancel_started": None,
        "latency": 0.0,
        "owned_pids": [],
    }

    class ObservedPopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._process = original_subprocess.Popen(*args, **kwargs)

        def _capture_owned_pids(self) -> None:
            pids = [self._process.pid]
            try:
                import psutil
            except ImportError:
                observed["owned_pids"] = pids
                return
            try:
                pids.extend(
                    child.pid
                    for child in psutil.Process(self._process.pid).children(
                        recursive=True
                    )
                )
            except psutil.Error:
                pass
            observed["owned_pids"] = pids

        def __getattr__(self, name: str) -> Any:
            return getattr(self._process, name)

        def send_signal(self, signal_number: int) -> None:
            self._capture_owned_pids()
            observed["cancel_started"] = perf_counter()
            self._process.send_signal(signal_number)

        def terminate(self) -> None:
            self._capture_owned_pids()
            if observed["cancel_started"] is None:
                observed["cancel_started"] = perf_counter()
            self._process.terminate()

        def wait(self, *args: Any, **kwargs: Any) -> int:
            result = self._process.wait(*args, **kwargs)
            if observed["cancel_started"] is not None:
                observed["latency"] = perf_counter() - observed["cancel_started"]
            return result

    class ObservedSubprocess:
        Popen = ObservedPopen
        PIPE = original_subprocess.PIPE
        TimeoutExpired = original_subprocess.TimeoutExpired
        CREATE_NEW_PROCESS_GROUP = getattr(
            original_subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )

    helper["main"].__globals__["subprocess"] = ObservedSubprocess
    status = helper["main"](
        [str(executable), "--port", str(_free_local_port())]
    )
    if status != 0:
        raise RuntimeError(f"installed PhotonDesk smoke failed with status {status}")
    orphan_count = 0
    try:
        import psutil

        orphan_count = sum(
            psutil.pid_exists(int(pid)) for pid in observed["owned_pids"]
        )
    except ImportError:  # pragma: no cover - ProcessTreeRssSampler already reports this
        orphan_count = -1
    return float(observed["latency"]), orphan_count


def _clean_wheel_once(
    clean_wheel_venv: Path,
) -> tuple[float, int, str, int, float, int, dict[str, Any]]:
    python = _venv_executable(clean_wheel_venv, "python")
    photondesk = _venv_executable(clean_wheel_venv, "photondesk")
    example = _venv_executable(clean_wheel_venv, "photontest-example")
    for executable in (python, photondesk, example):
        if not executable.is_file():
            raise FileNotFoundError(f"clean-wheel executable not found: {executable}")
    identity_code = (
        "import importlib.metadata as m,json,pathlib,photontest;"
        "print(json.dumps({'version':m.version('photontest'),"
        "'package_path':str(pathlib.Path(photontest.__file__).resolve())}))"
    )
    installed = json.loads(
        subprocess.check_output(
            [str(python), "-I", "-c", identity_code],
            cwd=clean_wheel_venv,
            text=True,
            encoding="utf-8",
        )
    )
    package_path = Path(installed["package_path"])
    if clean_wheel_venv.resolve() not in package_path.parents:
        raise RuntimeError("clean-wheel scenario imported PhotonTest outside its venv")
    sampler = ProcessTreeRssSampler()
    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="photontest-clean-wheel-capacity-") as raw:
        output = Path(raw) / "journey"
        with sampler:
            cancellation_latency, orphan_count = _run_installed_photondesk_smoke(
                photondesk
            )
            completed = subprocess.run(
                [str(example), "research-journey", "--output", str(output)],
                cwd=raw,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
        journey = json.loads(completed.stdout)
        correctness = {
            "claim": journey.get("claim"),
            "installed_extras": journey.get("installed_extras"),
            "daily": {
                key: journey["daily"].get(key)
                for key in ("trade_count", "metrics", "reopened_exactly")
            },
            "intraday": {
                key: journey["intraday"].get(key)
                for key in ("trade_count", "metrics", "reopened_exactly")
            },
        }
        digest = hashlib.sha256(
            json.dumps(correctness, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        artifact_size = _directory_size(output)
    return (
        perf_counter() - started,
        sampler.peak_bytes,
        digest,
        artifact_size,
        cancellation_latency,
        orphan_count,
        {
            "distribution_version": installed["version"],
            "installed_package_path": installed["package_path"],
            "launcher_sha256": _sha256_file(photondesk),
            "journey_executable_sha256": _sha256_file(example),
            "journey_helper_sha256": _sha256_file(
                ROOT / "photontest/examples/research_journey.py"
            ),
            "journey_reopened_exactly": bool(
                correctness["daily"]["reopened_exactly"]
                and correctness["intraday"]["reopened_exactly"]
            ),
            "journey_trade_counts_positive": bool(
                correctness["daily"]["trade_count"] > 0
                and correctness["intraday"]["trade_count"] > 0
            ),
        },
    )


def _run_clean_wheel_scenario(
    *, clean_wheel_venv: Path | None, cold_runs: int, warm_runs: int, smoke: bool
) -> dict[str, Any]:
    if clean_wheel_venv is None:
        raise ValueError(
            "photondesk_clean_wheel_journey.v1 requires --clean-wheel-venv"
        )
    clean_wheel_venv = clean_wheel_venv.resolve()
    cold = [
        _clean_wheel_once(clean_wheel_venv)
        for _ in range(max(1, int(cold_runs)))
    ]
    warm = [
        _clean_wheel_once(clean_wheel_venv)
        for _ in range(max(1, int(warm_runs)))
    ]
    rows = cold + warm
    digests = [row[2] for row in rows]
    gates = {
        "deterministic_correctness_digest": len(set(digests)) == 1,
        "installed_distribution_identity_recorded": all(
            bool(row[6].get("distribution_version"))
            and bool(row[6].get("installed_package_path"))
            for row in rows
        ),
        "journey_correctness": all(
            row[6].get("journey_reopened_exactly") is True
            and row[6].get("journey_trade_counts_positive") is True
            for row in rows
        ),
        "persistence_artifacts_recorded": all(row[3] > 0 for row in rows),
        "memory_measurement_completed": all(row[1] > 0 for row in rows),
        "zero_orphan_processes": all(row[5] == 0 for row in rows),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if all(gates.values()) else "failed",
        "scenario_id": "photondesk_clean_wheel_journey.v1",
        "scenario_version": 1,
        "smoke": bool(smoke),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "git": _git_environment(),
        "environment": _runtime_environment(),
        "fixture": {"class": "installed_clean_wheel_public_research_journey"},
        "identities": rows[0][6],
        "shape": {"journey_count": 1, "phases": ["open", "run", "persist", "reopen"]},
        "measurement": {
            "cold_state": "fresh PhotonDesk process and result directory; OS wheel caches may persist",
            "warm_state": "fresh process/result directory after one completed journey; OS wheel caches retained",
            "cold_seconds": [row[0] for row in cold],
            "cold_median_seconds": statistics.median(row[0] for row in cold),
            "cold_p95_seconds": _percentile([row[0] for row in cold], 95),
            "warm_seconds": [row[0] for row in warm],
            "warm_median_seconds": statistics.median(row[0] for row in warm),
            "warm_p95_seconds": _percentile([row[0] for row in warm], 95),
            "peak_process_tree_rss_bytes": max(row[1] for row in rows),
            "artifact_size_bytes": max(row[3] for row in rows),
            "cancellation_latency_seconds": [row[4] for row in rows],
            "orphan_process_count": max(row[5] for row in rows),
            "memory_method": "psutil process + recursive children, 20ms polling",
        },
        "correctness_digest_sha256": digests[0],
        "correctness_digests": digests,
        "hard_gates": gates,
        "advisory_timing_only": True,
    }
def _git_environment() -> dict[str, Any]:
    def command(*args: str) -> str:
        return subprocess.check_output(
            args, cwd=ROOT, text=True, encoding="utf-8"
        ).strip()

    status = command("git", "status", "--porcelain")
    return {
        "revision": command("git", "rev-parse", "HEAD"),
        "branch": command("git", "branch", "--show-current"),
        "dirty": bool(status),
        "dirty_path_count": len(status.splitlines()) if status else 0,
    }


def _runtime_environment() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in ("numpy", "pandas", "pyarrow", "numba", "psutil", "photontest"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
    }


def _percentile(samples: list[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(samples, dtype=np.float64), percentile))


def _run_dsl_scenario(
    scenario_id: str,
    *,
    cold_runs: int = 2,
    warm_runs: int = 3,
    smoke: bool = False,
) -> dict[str, Any]:
    prepared_started = perf_counter()
    profile = prepare_profile(scenario_id, smoke=smoke)
    prepare_seconds = perf_counter() - prepared_started
    cold_measurements = [
        _run_once(prepare_profile(scenario_id, smoke=smoke))
        for _ in range(max(1, int(cold_runs)))
    ]
    warm_measurements = [
        _run_once(profile) for _ in range(max(1, int(warm_runs)))
    ]
    measurements = cold_measurements + warm_measurements
    identities = [row[2] for row in measurements]
    fallback_runs = [row[3] for row in measurements]
    path_runs = [row[4] for row in measurements]
    execution_paths = [row[7] for row in measurements]
    fallback_total = sum(sum(row.values()) for row in fallback_runs)
    allocator_fallback_total = sum(
        row.get("allocator_fallback_count", 0) for row in path_runs
    )
    memory_ok = all(row[1] > 0 for row in measurements)
    gates = {
        "deterministic_identity": len(set(identities)) == 1,
        "zero_fallback_events": fallback_total == 0,
        "zero_allocator_fallbacks": allocator_fallback_total == 0,
        "zero_non_vectorized_paths": all(
            paths and all(path == "core" for path in paths)
            for paths in execution_paths
        ),
        "memory_measurement_completed": memory_ok,
        "persistence_reopened_exactly": all(row[6] for row in measurements),
    }
    dates = profile.frame.index.get_level_values("date")
    symbols = profile.frame.index.get_level_values("symbol")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if all(gates.values()) else "failed",
        "scenario_id": scenario_id,
        "scenario_version": 1,
        "smoke": bool(smoke),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "git": _git_environment(),
        "environment": _runtime_environment(),
        "fixture": profile.fixture,
        "identities": {
            "input_sha256": profile.fixture["input_sha256"],
            "scenario_source_sha256": _sha256_file(Path(__file__)),
            "workload_sha256": _json_identity(
                {
                    "scenario_id": scenario_id,
                    "strategies": [strategy.name for strategy in profile.strategies],
                    "options": profile.options,
                    "input_sha256": profile.fixture["input_sha256"],
                }
            ),
        },
        "shape": {
            "row_count": len(profile.frame),
            "timestamp_count": int(dates.nunique()),
            "symbol_count": int(symbols.nunique()),
            "strategy_count": len(profile.strategies),
            "start": pd.Timestamp(dates.min()).isoformat(),
            "end": pd.Timestamp(dates.max()).isoformat(),
        },
        "strategies": [strategy.name for strategy in profile.strategies],
        "options": profile.options,
        "measurement": {
            "input_prepare_seconds": prepare_seconds,
            "cold_state": "new prepared profile per sample; interpreter and library caches retained",
            "warm_state": "same prepared profile reused in the same interpreter",
            "cold_seconds": [row[0] for row in cold_measurements],
            "cold_median_seconds": statistics.median(
                row[0] for row in cold_measurements
            ),
            "cold_p95_seconds": _percentile(
                [row[0] for row in cold_measurements], 95
            ),
            "warm_seconds": [row[0] for row in warm_measurements],
            "warm_median_seconds": statistics.median(
                row[0] for row in warm_measurements
            ),
            "warm_p95_seconds": _percentile(
                [row[0] for row in warm_measurements], 95
            ),
            "peak_process_tree_rss_bytes": max(row[1] for row in measurements),
            "artifact_size_bytes": max(row[5] for row in measurements),
            "memory_method": "psutil process + recursive children, 20ms polling",
        },
        "correctness_digest_sha256": identities[0],
        "correctness_digests": identities,
        "fallback_counts_by_run": fallback_runs,
        "fallback_event_count": fallback_total,
        "runtime_path_counters_by_run": path_runs,
        "execution_paths_by_run": execution_paths,
        "hard_gates": gates,
        "advisory_timing_only": True,
    }


def run_capacity_scenario(
    scenario_id: str,
    *,
    cold_runs: int = 2,
    warm_runs: int = 3,
    smoke: bool = False,
    clean_wheel_venv: Path | None = None,
) -> dict[str, Any]:
    if scenario_id in {"daily_dsl.v1", "intraday_dsl_persistence.v1"}:
        return _run_dsl_scenario(
            scenario_id,
            cold_runs=cold_runs,
            warm_runs=warm_runs,
            smoke=smoke,
        )
    if scenario_id == "python_callback_scale.v1":
        return _run_python_callback_scenario(
            cold_runs=cold_runs, warm_runs=warm_runs, smoke=smoke
        )
    if scenario_id == "photondesk_clean_wheel_journey.v1":
        return _run_clean_wheel_scenario(
            clean_wheel_venv=clean_wheel_venv,
            cold_runs=cold_runs,
            warm_runs=warm_runs,
            smoke=smoke,
        )
    raise ValueError(f"Unknown scenario: {scenario_id}")


def write_reports(
    reports: list[dict[str, Any]],
    output_root: Path,
    *,
    directory_name: str | None = None,
) -> Path:
    revision = reports[0]["git"]["revision"][:8]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = output_root / (directory_name or f"{stamp}_{revision}")
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_output_hashes: dict[str, str] = {}
    for report in reports:
        path = output_dir / f"{report['scenario_id']}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        raw_output_hashes[report["scenario_id"]] = _sha256_file(path)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": (
            "passed"
            if all(report["status"] == "passed" for report in reports)
            else "failed"
        ),
        "scenarios": [
            {
                "scenario_id": report["scenario_id"],
                "status": report["status"],
                "git": report["git"],
                "environment": report.get("environment"),
                "shape": report["shape"],
                "fixture": report["fixture"],
                "identities": report.get("identities", {}),
                "measurement": report["measurement"],
                "correctness_digest_sha256": report["correctness_digest_sha256"],
                "raw_output_sha256": raw_output_hashes[report["scenario_id"]],
                "fallback_event_count": report.get("fallback_event_count", 0),
                "hard_gates": report["hard_gates"],
            }
            for report in reports
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios", nargs="+", choices=SCENARIO_IDS, default=list(SCENARIO_IDS)
    )
    parser.add_argument("--cold-runs", type=int, default=2)
    parser.add_argument("--warm-runs", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--clean-wheel-venv", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    reports = [
        run_capacity_scenario(
            scenario,
            cold_runs=args.cold_runs,
            warm_runs=args.warm_runs,
            smoke=args.smoke,
            clean_wheel_venv=args.clean_wheel_venv,
        )
        for scenario in args.scenarios
    ]
    output_dir = None if args.no_write else write_reports(reports, args.output_root)
    print(
        json.dumps(
            {
                "status": (
                    "passed"
                    if all(r["status"] == "passed" for r in reports)
                    else "failed"
                ),
                "output_dir": str(output_dir) if output_dir else None,
                "scenarios": reports,
            },
            indent=2,
            default=str,
        )
    )
    return 0 if all(report["status"] == "passed" for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
