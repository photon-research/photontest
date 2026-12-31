"""`photontest doctor`: check this install before running research on it.

Each check reports OK, WARN, FAIL or INFO, with a one-line fix when it is not OK. The exit code is 1 when a
check FAILs, else 0. A missing Rust core is a FAIL: research must not run on the slower, memory-hungry Python
engine by accident. The check needs no network and finishes in seconds once the engine is warm.
"""

from __future__ import annotations

import argparse
import functools
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

GB = 1024 ** 3
WORKER_MEMORY = 4 * GB  # a floor per run; a big intraday panel takes far more (measure one run first)
LOW_DISK = 5 * GB
#: The Rust core this release was built with: its version and the digest of its sources (``rust_source_digest``).
CORE_VERSION, CORE_DIGEST = "0.1.10", "d9d33235677567ac"
REBUILD_FIX = ("reinstall the Rust core: pip install --force-reinstall photon-rust-core; "
               "from a source checkout, pip install ./rust_core (needs rustup). Python 3.10+")
INSTALL_FIX = ("install the Rust core: pip install photon-rust-core; from a source "
               "checkout, install Rust with rustup and run pip install ./rust_core. Python 3.10+")


def _check(name: str, status: str, detail: str, fix: str | None = None) -> dict:
    return {"name": name, "status": status, "detail": detail, "fix": fix}


def source_root() -> Path | None:
    """The source checkout photontest runs from, or None for an installed wheel."""
    root = Path(__file__).resolve().parents[1]
    return root if (root / "rust_core" / "Cargo.toml").is_file() else None


def source_identity(root: Path | None = None) -> dict:
    """Git commit and dirty flag of a source checkout (both None when unknown)."""
    root = source_root() if root is None else root
    if root is None or not (root / ".git").exists():
        return {"commit": None, "dirty": None}

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True,
                              timeout=10).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def rust_source_digest(rust_core: Path) -> str:
    """The digest of a rust_core folder, equal to `photon_rust_core.SOURCE_DIGEST` of a build from it.

    FNV-1a 64-bit, lower-case hex, computed the same way in rust_core/build.rs: for each of `src/**/*.rs`,
    `Cargo.toml`, `Cargo.lock` and `build.rs` in sorted order of the relative POSIX path, the path, a NUL byte, the
    content with CRLF as LF, a NUL byte. This module imports only the standard library at the top, so a tool can load
    this file by path without importing the photontest package.
    """
    names = [path.relative_to(rust_core).as_posix() for path in rust_core.glob("src/**/*.rs") if path.is_file()]
    names += [name for name in ("Cargo.toml", "Cargo.lock", "build.rs") if (rust_core / name).is_file()]
    digest = 0xcbf29ce484222325
    for name in sorted(names):
        content = (rust_core / name).read_bytes().replace(b"\r\n", b"\n")
        for byte in name.encode() + b"\0" + content + b"\0":
            digest = ((digest ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return f"{digest:016x}"


@functools.cache
def wrong_core() -> tuple[str, str] | None:
    """What is wrong with the installed Rust core and the command that puts it right; None when it was built from the
    sources this PhotonTest belongs to: those of its release, or of rust_core/ in a source checkout."""
    import photon_rust_core
    import photontest

    root = source_root()
    needed = CORE_DIGEST if root is None else rust_source_digest(root / "rust_core")
    installed = getattr(photon_rust_core, "SOURCE_DIGEST", None)
    if installed == needed:
        return None
    try:
        version = importlib.metadata.version("photon-rust-core")
    except importlib.metadata.PackageNotFoundError:
        version = "without a version"
    pip = f'"{sys.executable}" -m pip install' if importlib.util.find_spec("pip") else f'uv pip install --python "{sys.executable}"'
    source = f"photon-rust-core=={CORE_VERSION}" if root is None else f'"{root / "rust_core"}"'
    return (f"PhotonTest {photontest.__version__} needs the Rust core {CORE_VERSION} (build {needed}), and the installed one is "
            f"{version} (build {installed or 'unknown'}). Another core can give other results", f"{pip} --force-reinstall --no-deps {source}")


def _python_check() -> dict:
    detail = f"{platform.python_version()} ({sys.executable})"
    if sys.version_info < (3, 10):
        return _check("python", "FAIL", detail, "use Python 3.10 or newer in a virtual environment; uv brings one without root: "
                      "uv venv --python 3.12")
    return _check("python", "OK", detail)


def _photontest_check() -> dict:
    import photontest

    detail = f"{photontest.__version__} at {Path(photontest.__file__).resolve().parent}"
    root = source_root()
    if root is not None:
        identity = source_identity(root)
        if identity["commit"]:
            detail += f"; source checkout, commit {identity['commit'][:10]}"
            detail += ", uncommitted changes" if identity["dirty"] else ""
        else:
            detail += "; source checkout (git commit unknown)"
    return _check("photontest", "OK", detail)


def _rust_extension() -> Path | None:
    import photon_rust_core

    folder = Path(photon_rust_core.__file__).resolve().parent
    candidates = [path for pattern in ("*.so", "*.pyd") for path in folder.glob(pattern)]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _rust_checks() -> list[dict]:
    try:
        extension = _rust_extension()
    except ImportError as exc:
        return [_check("rust core", "FAIL", f"photon_rust_core is not importable ({exc}); backtests would run on "
                       "the slow Python fallback", INSTALL_FIX)]
    if wrong := wrong_core():
        return [_check("rust core", "FAIL", *wrong)]
    checks = [_check("rust core", "OK", f"photon_rust_core at {extension or 'unknown file'}, the build this PhotonTest needs")]
    started = time.perf_counter()
    try:
        from photontest.reference import builtin_run

        results = builtin_run("python_api_daily")
        core_paths = sorted({str(row.get("core_path")) for row in results})
        trades = sum(len(row.get("trades") or []) for row in results)
    except Exception as exc:  # any failure of the tiny run is the finding
        checks.append(_check("rust run", "FAIL", f"a tiny core='rust_only' run failed: {type(exc).__name__}: {exc}",
                             REBUILD_FIX))
    else:
        detail = (f"tiny demo backtest on core='rust_only': core_path {', '.join(core_paths)}, {trades} trades, "
                  f"{time.perf_counter() - started:.1f} s")
        checks.append(_check("rust run", "OK", detail) if core_paths == ["rust"] else
                      _check("rust run", "FAIL", detail, REBUILD_FIX))
    tools = [name for name in ("cargo", "rustc") if shutil.which(name)]
    checks.append(_check("rust toolchain", "INFO", f"{' and '.join(tools)} found (needed only to build the Rust "
                         "core)" if tools else "cargo/rustc not found (needed only to build the Rust core: rustup)"))
    return checks


def _pandas_check() -> dict:
    import pandas

    return _check("pandas", "OK", pandas.__version__)


def _numba_check() -> dict:
    try:
        import numba
    except ImportError as exc:
        return _check("numba", "FAIL", f"not importable ({exc})", 'reinstall: pip install -e ".[data,research]"')
    return _check("numba", "OK", f"{numba.__version__}; NUMBA_NUM_THREADS="
                  f"{os.environ.get('NUMBA_NUM_THREADS') or 'unset (numba uses every logical core)'}")


def _learner_check() -> dict:
    """Learn learners. The only place outside a trees fit that imports LightGBM: only an import shows a missing
    OpenMP runtime."""
    try:
        import lightgbm
    except ImportError:
        return _check("learners", "INFO", "ridge and logistic built in; trees (LightGBM, the default Learn model) not "
                      "installed", "pip install 'photontest[ml]'")
    except OSError as exc:
        return _check("learners", "WARN", f"ridge and logistic built in; trees: LightGBM is installed but cannot load "
                      f"({exc})", "install the OpenMP runtime (Debian/Ubuntu: apt install libgomp1; macOS: brew "
                      "install libomp)")
    try:
        from photontest.engine.setup_scheduler import setup_scheduler

        at_once = f"up to {setup_scheduler(None).workers} fits at once"
    except ImportError:
        at_once = "fits run side by side"
    return _check("learners", "OK", f"ridge and logistic built in; trees: LightGBM {lightgbm.__version__}. Each fit "
                  f"uses one thread, {at_once} (one inside an optimizer worker; the engine option max_workers sets "
                  "it)")


def total_memory() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except ImportError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def recommended_workers(physical: int, available: int | None) -> int:
    """Backtests to run at once: one core left free, about 4 GB of free memory each, at least 1 (1 when the free
    memory is unknown)."""
    return 1 if available is None else max(1, min(max(1, physical - 1), available // WORKER_MEMORY))


def _gb(value: int | None) -> str:
    return "unknown" if value is None else f"{value / GB:.1f} GB"


def _machine_checks() -> tuple[list[dict], int]:
    try:
        from photontest.engine.setup_scheduler import available_memory, physical_cores

        physical, available = physical_cores(), available_memory()
    except ImportError:  # a broken engine install (numba missing) still gets the rest of the report
        physical, available = os.cpu_count() or 1, None
    workers = recommended_workers(physical, available)
    low_memory = available is not None and available < WORKER_MEMORY
    if available is None:
        memory = _check("memory", "WARN", f"{_gb(total_memory())} total, available unknown",
                        "pip install psutil (then run photontest doctor again)")
    else:
        memory = _check("memory", "WARN" if low_memory else "OK", f"{_gb(total_memory())} total, {_gb(available)} "
                        "available", "close other programs before running backtests" if low_memory else None)
    checks = [
        _check("cpu", "INFO", f"{os.cpu_count() or 1} logical, {physical} physical cores; RAYON_NUM_THREADS="
               f"{os.environ.get('RAYON_NUM_THREADS') or 'unset (the Rust core uses every logical core)'}"),
        memory,
        _check("workers", "INFO", f"at most {workers} backtest(s) or optimizer worker(s) at once (physical cores - 1, "
               "4 GB free memory each). Memory per run depends on the data (a big intraday panel can take 10+ GB): "
               "measure one run's peak memory first, then divide the available memory by it"),
    ]
    return checks, workers


def _free(path: Path) -> int | None:
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


def _data_root_checks() -> list[dict]:
    import platformdirs

    import photontest
    from photontest import csv_cache

    try:
        from numba import config

        numba_cache = config.CACHE_DIR or None
    except ImportError:
        numba_cache = None
    package = Path(photontest.__file__).resolve().parent
    home_share = Path.home() / ".local" / "share"
    roots = [
        ("output (current folder)", Path.cwd()),
        ("photontest data", os.environ.get("PHOTONTEST_DATA_DIR")
         or platformdirs.user_data_dir(appname="photontest", appauthor=False)),
        ("run results", os.environ.get("PHOTONTEST_GUI_DATA_DIR") or home_share / "photontest_gui"),
        ("PhotonDesk store", os.environ.get("PHOTONDESK_DATA_DIR") or home_share / "photondesk"),
        ("quickstart and scripts", os.environ.get("PHOTONDESK_SCRIPTS_DIR") or Path.home() / "PhotonTest" / "scripts"),
        ("numba cache", numba_cache or package),
        ("CSV load cache", csv_cache.cache_dir()),
    ]
    checks = []
    for name, path in roots:
        path = Path(path).expanduser()
        if name == "numba cache" and not numba_cache:
            detail = f"__pycache__ folders under {path} (NUMBA_CACHE_DIR moves it)"
        elif name == "CSV load cache" and not csv_cache.enabled():
            detail = f"off (PHOTONTEST_CSV_CACHE); {path}"
        else:
            detail = f"{path}" + ("" if path.exists() else " (not created yet)")
        free = _free(path)
        detail += f"; {free / GB:.0f} GB free" if free is not None else "; free space unknown"
        low = free is not None and free < LOW_DISK
        checks.append(_check(name, "WARN" if low else "INFO", detail,
                             "free some disk space or point this folder elsewhere" if low else None))
    try:
        from photontest.app_services.domain.settings import settings_path

        settings = settings_path()
        checks.append(_check("settings file", "INFO", f"{settings}" + ("" if settings.exists() else
                                                                       " (not created yet)")))
        from photontest.rts_check import resolve_default_data

        default = resolve_default_data()
    except Exception as exc:  # a broken default_data setting is a finding, not a crash
        checks.append(_check("default data", "WARN", f"could not read it: {exc}",
                             "fix PHOTONTEST_DEFAULT_DATA or the default_data setting"))
    else:
        checks.append(_check("default data", "INFO", "none set (a script names its own data, or pass --data)"
                             if default is None else
                             f"{default.get('path') or default.get('kind')} (from {default['origin']})"))
    checks.append(_check("flexdata", "INFO", "installed" if importlib.util.find_spec("photondata")
                         else "not installed (optional, for PhotonData market data: pip install photondata; "
                         "after the one-command install, its uv tool install line with --with photondata)"))
    return checks


def _live_checks() -> list[dict]:
    if not importlib.util.find_spec("photontest_live"):
        return []
    from photontest.local_security import live_settings, live_settings_path

    return [_check("photonlive", "OK", f"set up for a paper account ({live_settings_path()})") if live_settings() else
            _check("photonlive", "INFO", "not set up for a paper account", "photontest-live setup")]


def run_checks() -> dict:
    checks = [_python_check(), _photontest_check(), _pandas_check(), *_rust_checks(), _numba_check(),
              _learner_check()]
    machine, workers = _machine_checks()
    checks += machine + _data_root_checks() + _live_checks()
    counts = {status: sum(check["status"] == status for check in checks) for status in ("OK", "WARN", "FAIL")}
    return {
        "status": "fail" if counts["FAIL"] else "ok",
        "counts": counts,
        "recommended_workers": workers,
        "platform": platform.platform(),
        "checks": checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="photontest doctor", description=__doc__.splitlines()[0].strip("`"))
    parser.add_argument("--json", action="store_true", help="emit the checks as JSON")
    parsed = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    report = run_checks()
    if parsed.json:
        print(json.dumps(report, indent=2))
    else:
        for check in report["checks"]:
            print(f"{check['status']:<5} {check['name']:<24} {check['detail']}")
            if check["fix"]:
                print(f"{'':<30} fix: {check['fix']}")
        counts = report["counts"]
        print(f"doctor: {counts['OK']} OK, {counts['WARN']} WARN, {counts['FAIL']} FAIL")
        if report["status"] != "fail":
            print("next: photontest quickstart  (downloads free ETF prices, runs a sample book, writes a report)")
    return 1 if report["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
