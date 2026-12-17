"""Record three fresh-process PhotonTest cold-start phase measurements."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import time


class _PeakRssSampler:
    def __init__(self) -> None:
        import psutil

        self._process = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self.peak_bytes = self._process.memory_info().rss
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(0.01):
            self.peak_bytes = max(self.peak_bytes, self._process.memory_info().rss)

    def start(self) -> None:
        self._thread.start()

    def finish(self) -> tuple[float, float]:
        self._stop.set()
        self._thread.join()
        current = self._process.memory_info().rss
        self.peak_bytes = max(self.peak_bytes, current)
        scale = 1024 * 1024
        return self.peak_bytes / scale, current / scale


def _single_benchmark(output: Path | None = None) -> dict[str, object]:
    sampler = _PeakRssSampler()
    sampler.start()
    started = time.perf_counter()
    photontest = importlib.import_module("photontest")
    after_public_import = time.perf_counter()

    driver = importlib.import_module("photontest.engine.driver")
    np = importlib.import_module("numpy")
    after_driver_import = time.perf_counter()
    matrices = {name: np.ones((60, 2), dtype=np.float64) for name in "OHLCV"}
    driver._build_matrix_stack(matrices)
    after_engine_init = time.perf_counter()

    compiler = importlib.import_module("photontest.engine.compiler")
    compiler.compile_expression("C > O", runtime_vars=set(), matrices=matrices)
    after_compile = time.perf_counter()

    journey = importlib.import_module("photontest.examples.research_journey")
    if output is None:
        temp = tempfile.TemporaryDirectory(prefix="photontest-cold-start-")
        root = Path(temp.name)
    else:
        temp = None
        root = output
    try:
        journey.run_public_research_journey(root / "first")
        after_first_run = time.perf_counter()
        journey.run_public_research_journey(root / "warm")
        after_warm_run = time.perf_counter()
    finally:
        if temp is not None:
            temp.cleanup()
    peak_rss_mb, rss_mb_after = sampler.finish()

    return {
        "schema_version": "photontest.cold_start.v1",
        "process_id": os.getpid(),
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "photontest": str(getattr(photontest, "__version__", "unknown")),
            "numpy": str(np.__version__),
        },
        "timings_s": {
            "public_import": after_public_import - started,
            "driver_import": after_driver_import - after_public_import,
            "engine_initialization": after_engine_init - after_driver_import,
            "compile": after_compile - after_engine_init,
            "first_run": after_first_run - after_compile,
            "warm_run": after_warm_run - after_first_run,
            "total": after_warm_run - started,
        },
        "peak_rss_mb": peak_rss_mb,
        "rss_mb_after": rss_mb_after,
    }


def benchmark(output: Path | None = None, *, repetitions: int = 3) -> dict[str, object]:
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    script = Path(__file__).resolve()
    runs = []
    for index in range(repetitions):
        command = [sys.executable, str(script), "--single"]
        if output is not None:
            command.extend(["--output", str(output / f"run-{index + 1}")])
        completed = subprocess.run(command, capture_output=True, text=True, check=True)
        runs.append(json.loads(completed.stdout))
    return {
        "schema_version": "photontest.cold_start.receipt.v1",
        "repetitions": repetitions,
        "distinct_processes": len({run["process_id"] for run in runs}),
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    payload = (
        _single_benchmark(args.output)
        if args.single
        else benchmark(args.output, repetitions=args.repetitions)
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
