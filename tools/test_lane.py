#!/usr/bin/env python3
"""Run a PhotonTest test lane with a few xdist workers (TEST_WORKERS overrides), so several sessions can test at once.

quick: after an edit, a small sample for the files this branch changed (minutes). changed: once before landing, all
the tests `tools/select_test_gates.py` maps to the files this branch changed
(git diff against origin/main, or TEST_LANE_BASE for a branch stacked on another, plus uncommitted and untracked
files). full: the fast suite plus the PhotonDesk backend tests, once before a merge to
main. deep: the same with every seed of the engine grids and the whole protection fuzz (PHOTONTEST_DEEP_TESTS=1),
before a release. Every lane names its Rust core and stops when that does not import (its tests would skip) or is the
wrong build: not from the Rust sources this branch changed, or another checkout's. Each lane first compiles the engine core into the numba cache (`photontest warmup`), so
workers do not each compile it. The lane runs on the CPUs of the largest numba feature set (numba keys its cache on
the CPU's features, and this laptop's two low-power cores differ), so warmup compiles once instead of once per set.
Before warmup the lane seeds the numba cache from the shared store when the store holds this exact code, and a tree that
started empty publishes its warmup there, before any test (`tools/compile_cache.py`). A cache tool error never changes the tests or the exit
code.
Workers steal queued tests from each other at the end (`--dist worksteal`), so one worker's backlog does not set the
wall time. With TEST_LANE_JUNIT_DIR set, each pytest run writes its per-test times there as junit XML
(`<lane>-tests.xml`, `<lane>-photondesk-backend.xml`); `tools/refresh_test_durations.py` turns them into the shard
balance file.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from numba_cpu_target import apply as apply_numba_target  # noqa: E402
from select_test_gates import SEPARATE_SHARDS, UnknownCriticalPathError, select_test_gates  # noqa: E402

FAST_MARKERS = "not network and not perf and not slow and not external_broker and not external_host"
LANE_WORKERS = {"quick": 4, "changed": 4, "full": 6, "deep": 6}
BESIDE_WORKERS = "2"


def _git(*args: str) -> list[str]:
    return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=True).stdout.split()


def changed_paths() -> list[str]:
    base = _git("merge-base", os.environ.get("TEST_LANE_BASE", "origin/main"), "HEAD")[0]
    paths = set(_git("diff", "--name-only", "--diff-filter=ACMR", base)) | set(
        _git("ls-files", "--others", "--exclude-standard"))
    return sorted(path for path in paths if (ROOT / path).exists())


def numba_cpus(python: str, env: dict) -> set[int] | None:
    """The CPUs of the largest group that numba sees with the same CPU name and features, or None when there is one
    group, numba's CPU is fixed by configuration, or affinity is unavailable."""
    if env.get("NUMBA_CPU_NAME") or env.get("NUMBA_CPU_FEATURES") or not hasattr(os, "sched_setaffinity"):
        return None
    probe = ("import json, os; from llvmlite import binding as ll; "
             "from numba.core.codegen import get_host_cpu_features as features\n"
             "groups = {}\n"
             "for cpu in sorted(os.sched_getaffinity(0)):\n"
             "    os.sched_setaffinity(0, {cpu})\n"
             "    groups.setdefault((ll.get_host_cpu_name(), features()), []).append(cpu)\n"
             "print(json.dumps(sorted(groups.values(), key=len)))")
    groups = json.loads(subprocess.run([python, "-c", probe], cwd=ROOT, env=env, text=True, capture_output=True,
                                       check=True).stdout)
    return set(groups[-1]) if len(groups) > 1 else None


def rust_build_problem(python: str, env: dict, paths: list[str]) -> str | None:
    """Why the Rust tests cannot be trusted, or None. Names the core the lane runs with. A core not built from this
    checkout's sources stops a branch that changed them, and a checkout that borrows another one's environment (76 false
    failures). The checkout's own core may lag main between rebuilds: that is only said."""
    probe = ("from pathlib import Path; import photon_rust_core as core; "
             "from photontest.doctor import rust_source_digest; "
             "print(getattr(core, 'SOURCE_DIGEST', ''), rust_source_digest(Path('rust_core')), core.__file__, sep='|')")
    done = subprocess.run([python, "-c", probe], cwd=ROOT, env=env, text=True, capture_output=True)
    fix = "Run in this folder: python3.12 -m venv .venv, then its pip install -e . and pip install ./rust_core"
    if done.returncode:
        return f"photon_rust_core does not import in {python}, so the Rust tests would skip. {fix}"
    installed, source, path = ((done.stdout.strip().splitlines() or [""])[-1] + "||").split("|")[:3]
    print(f"Rust core: {installed or 'no build stamp'} ({path or python})", flush=True)
    if installed != source:
        changed = any(path.startswith("rust_core/src/") or path in (
            "rust_core/Cargo.toml", "rust_core/Cargo.lock", "rust_core/build.rs") for path in paths)
        if changed or not Path(python).is_relative_to(ROOT):
            return f"This Rust core was not built from {ROOT / 'rust_core'} (its sources are {source}), so the results " \
                   f"would not be this checkout's. {fix}"
        print(f"It lags this checkout's rust_core ({source}): a failing Rust test may only mean that. To rebuild: "
              f"{python} -m pip install ./rust_core", flush=True)
    return None


def compile_cache(python: str, env: dict, *args: str) -> list[str]:
    """Run tools/compile_cache.py with the lane's Python (the cache key holds its package versions) and return what it
    prints for the lane. A failure prints one line and the lane goes on cold."""
    try:
        done = subprocess.run([python, str(ROOT / "tools/compile_cache.py"), *args], cwd=ROOT, env=env, text=True,
                              stdout=subprocess.PIPE)
    except OSError as error:
        print(f"compile cache: {args[0]} failed, continuing cold: {error}", flush=True)
        return []
    return done.stdout.split() if done.returncode == 0 else []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=tuple(LANE_WORKERS))
    args = parser.parse_args()
    main_checkout = (ROOT / subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True,
                                           capture_output=True, check=True).stdout.strip()).resolve().parent
    python = next((str(path) for path in (ROOT / ".venv/bin/python", main_checkout / ".venv/bin/python")
                   if path.is_file()), sys.executable)
    env = dict(os.environ)
    # The venv's editable install points at the main checkout; a worktree must import its own code.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "NUMBA_NUM_THREADS"):
        env[name] = "1"
    env["PHOTONTEST_TEST_LANE"] = args.lane  # tests/conftest.py stops a whole-suite run without a lane
    if args.lane == "deep":
        env["PHOTONTEST_DEEP_TESTS"] = "1"
    workers = env.get("TEST_WORKERS") or str(LANE_WORKERS[args.lane])
    pytest = [python, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--tb=short", "-n", workers,
              "--dist", "worksteal", "--durations=15", "-m", FAST_MARKERS]
    runs: list[tuple[str, list[str], dict]] = []
    backend = {**env, "PYTHONPATH": os.pathsep.join((str(ROOT / "photondesk/backend"), env["PYTHONPATH"]))}
    paths = changed_paths()
    problem = rust_build_problem(python, env, paths)
    if problem:
        print(problem, flush=True)
        return 2
    if args.lane in ("quick", "changed"):
        try:
            selection = select_test_gates(paths, quick=args.lane == "quick")
        except UnknownCriticalPathError as error:
            print(f"{error}: run the `full` lane, or add a mapping in tools/select_test_gates.py", flush=True)
            return 2
        by_shard = selection["pytest_by_shard"]
        pooled = sorted({path for shard, tests in by_shard.items() if shard not in SEPARATE_SHARDS for path in tests})
        print(f"{len(paths)} changed file(s), shards {', '.join(selection['shards']) or 'none'}", flush=True)
        if pooled:
            runs.append(("tests", [*pytest, *pooled], env))
        for shard in SEPARATE_SHARDS:
            if by_shard.get(shard):
                runs.append((shard, [*pytest, *by_shard[shard]], backend))
        if not runs:
            print("No tests map to these changes.", flush=True)
            return 0
    else:
        runs.append(("tests", [*pytest, "tests"], env))
        runs.append(("photondesk-backend", [*pytest, "photondesk/backend/tests"], backend))
    junit_dir = env.get("TEST_LANE_JUNIT_DIR")
    if junit_dir:
        Path(junit_dir).mkdir(parents=True, exist_ok=True)
        runs = [(name, [*command, f"--junitxml={Path(junit_dir) / f'{args.lane}-{name}.xml'}"], run_env)
                for name, command, run_env in runs]
    target = apply_numba_target(env)  # one compile for all core types when they differ only harmlessly
    backend.update(target)
    cpus = numba_cpus(python, env)
    if cpus:  # inherited by warmup, pytest and its workers
        os.sched_setaffinity(0, cpus)
    started = time.monotonic()
    pinned = f", pinned to {len(cpus)} CPUs" if cpus else (", one numba target" if target else "")
    alongside = (f", PhotonDesk backend beside on {BESIDE_WORKERS} more"
                 if args.lane in ("full", "deep") and int(workers) > int(BESIDE_WORKERS) else "")
    print(f"Test lane: {args.lane} (-n {workers}{alongside}{pinned})", flush=True)
    try:
        seeded = compile_cache(python, env, "seed")  # the key and time the lane started from, when it may publish
        warmup = "import sys; from photontest.cli import main; sys.exit(main(['warmup']))"
        subprocess.run([python, "-c", warmup], cwd=ROOT, env=env, check=True)
        if len(seeded) == 2:  # before any test: a test can compile under a patched constant the key cannot see
            compile_cache(python, env, "publish", "--expect-key", seeded[0], "--since-ns", seeded[1])
        # full and deep: the whole tests/ run keeps the lane's workers and the PhotonDesk backend runs beside it on
        # BESIDE_WORKERS, printing after it, so its minutes no longer add to the wall time (2026-12-18). The short
        # quick and changed runs stay one after the other: there the backend would be the long run.
        together = runs[1:] if args.lane in ("full", "deep") and int(workers) > int(BESIDE_WORKERS) else []
        beside = []
        for name, command, run_env in together:
            log = tempfile.TemporaryFile(mode="w+")
            command = [*command[:command.index("-n") + 1], BESIDE_WORKERS, *command[command.index("-n") + 2:]]
            beside.append((name, subprocess.Popen(command, cwd=ROOT, env=run_env, stdout=log, stderr=subprocess.STDOUT,
                                                  text=True), log))
        code = 0
        try:
            for _, command, run_env in runs[:len(runs) - len(together)]:
                code = subprocess.run(command, cwd=ROOT, env=run_env).returncode or code
            for name, process, log in beside:
                code = process.wait() or code
                log.seek(0)
                print(f"\n--- {name} (ran beside tests/ on {BESIDE_WORKERS} workers) ---", flush=True)
                sys.stdout.write(log.read())
                sys.stdout.flush()
        finally:  # interrupted: never leave a run beside behind
            for _, process, log in beside:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
        return code
    finally:
        print(f"Lane {args.lane} duration: {time.monotonic() - started:.2f}s", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
