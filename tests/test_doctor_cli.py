"""`photontest doctor`: install checks, with a FAIL (exit 1) when the Rust core is missing."""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from photontest import doctor
from photontest.cli import main

GB = 1024 ** 3
HAS_RUST = importlib.util.find_spec("photon_rust_core") is not None


@pytest.fixture(autouse=True)
def _no_stub_flexdata(monkeypatch):
    # Other test files leave a fake flexdata module behind, and find_spec refuses a module without a spec.
    monkeypatch.delitem(sys.modules, "photondata", raising=False)


def _report(capsys, *args: str) -> tuple[int, dict]:
    code = main(["doctor", "--json", *args])
    return code, json.loads(capsys.readouterr().out)


def _by_name(report: dict) -> dict:
    return {check["name"]: check for check in report["checks"]}


@pytest.mark.skipif(not HAS_RUST, reason="needs the Rust core (photon_rust_core)")
def test_doctor_passes_with_the_rust_core_and_runs_a_tiny_rust_backtest(capsys) -> None:
    code, report = _report(capsys)
    checks = _by_name(report)
    assert code == 0 and report["status"] == "ok"
    assert checks["rust core"]["status"] == "OK"
    assert checks["rust run"]["status"] == "OK" and "core_path rust" in checks["rust run"]["detail"]
    for name in ("python", "photontest", "pandas", "numba", "cpu", "memory", "workers", "photontest data", "run results",
                 "PhotonDesk store", "numba cache", "CSV load cache", "settings file", "default data", "flexdata",
                 "learners"):
        assert name in checks
    assert report["recommended_workers"] >= 1
    assert all(check["fix"] for check in report["checks"] if check["status"] in {"WARN", "FAIL"})


def test_missing_rust_core_is_a_fail_with_a_fix(capsys, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "photon_rust_core", None)  # import now raises ImportError
    code, report = _report(capsys)
    rust = _by_name(report)["rust core"]
    assert code == 1 and report["status"] == "fail"
    assert rust["status"] == "FAIL" and "pip install ./rust_core" in rust["fix"]
    assert "pip install photon-rust-core" in rust["fix"]  # the PyPI route for a pip install
    assert "rust run" not in _by_name(report)


def test_text_output_ends_with_counts(capsys, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "photon_rust_core", None)
    assert main(["doctor"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].startswith("doctor: ") and "1 FAIL" in lines[-1]
    assert any(line.startswith("FAIL  rust core") for line in lines)
    assert any("fix: install the Rust core" in line for line in lines)


def test_old_python_warns_and_very_old_python_fails(monkeypatch) -> None:
    monkeypatch.setattr(sys, "version_info", (3, 11, 9, "final", 0))
    check = doctor._python_check()
    assert check["status"] == "WARN" and "3.12+" in check["detail"] and check["fix"]
    monkeypatch.setattr(sys, "version_info", (3, 9, 18, "final", 0))
    assert doctor._python_check()["status"] == "FAIL"


def test_recommended_workers_leave_a_core_and_4_gb_each() -> None:
    assert doctor.recommended_workers(16, 25 * GB) == 6
    assert doctor.recommended_workers(16, 200 * GB) == 15
    assert doctor.recommended_workers(4, None) == 1
    assert doctor.recommended_workers(1, 1 * GB) == 1


def test_unknown_free_memory_warns_and_recommends_one_worker(monkeypatch) -> None:
    from photontest.engine import setup_scheduler

    monkeypatch.setattr(setup_scheduler, "available_memory", lambda: None)
    checks, workers = doctor._machine_checks()
    memory = {check["name"]: check for check in checks}["memory"]
    assert workers == 1
    assert memory["status"] == "WARN" and "unknown" in memory["detail"] and "pip install psutil" in memory["fix"]


def _rust_core_folder(root: Path) -> Path:
    folder = root / "rust_core"
    (folder / "src" / "nested").mkdir(parents=True)
    (folder / "src" / "lib.rs").write_bytes(b"fn a() {}\nfn b() {}\n")
    (folder / "src" / "nested" / "c.rs").write_bytes(b"fn c() {}\n")
    (folder / "Cargo.toml").write_bytes(b"[package]\nname = 'x'\n")
    (folder / "Cargo.lock").write_bytes(b"version = 4\n")
    (folder / "build.rs").write_bytes(b"fn main() {}\n")
    return folder


def test_rust_digest_ignores_crlf_and_timestamps_but_not_a_changed_byte(tmp_path) -> None:
    folder = _rust_core_folder(tmp_path)
    digest = doctor.rust_source_digest(folder)
    assert len(digest) == 16 and int(digest, 16) >= 0

    os.utime(folder / "src" / "lib.rs", (1_000_000, 1_000_000))
    assert doctor.rust_source_digest(folder) == digest

    (folder / "src" / "lib.rs").write_bytes(b"fn a() {}\r\nfn b() {}\r\n")
    assert doctor.rust_source_digest(folder) == digest

    (folder / "src" / "nested" / "c.rs").write_bytes(b"fn d() {}\n")
    assert doctor.rust_source_digest(folder) != digest


def _rust_build_check(monkeypatch, root: Path | None, module) -> dict | None:
    monkeypatch.setitem(sys.modules, "photon_rust_core", module)
    monkeypatch.setattr(doctor, "_rust_extension", lambda: None)
    monkeypatch.setattr(doctor, "source_root", lambda: root)
    monkeypatch.setattr("photontest.reference.builtin_run", lambda name: [{"core_path": "rust", "trades": []}])
    return {check["name"]: check for check in doctor._rust_checks()}.get("rust build")


def test_doctor_compares_the_installed_stamp_with_the_sources(monkeypatch, tmp_path) -> None:
    digest = doctor.rust_source_digest(_rust_core_folder(tmp_path))

    same = _rust_build_check(monkeypatch, tmp_path, SimpleNamespace(SOURCE_DIGEST=digest))
    assert same["status"] == "OK" and digest in same["detail"]

    different = _rust_build_check(monkeypatch, tmp_path, SimpleNamespace(SOURCE_DIGEST="0" * 16))
    assert different["status"] == "WARN" and "different sources" in different["detail"]
    assert different["fix"] == doctor.REBUILD_FIX

    older = _rust_build_check(monkeypatch, tmp_path, SimpleNamespace())
    assert older["status"] == "WARN" and "older build" in older["detail"] and older["fix"] == doctor.REBUILD_FIX


def test_doctor_skips_the_stamp_check_without_a_source_checkout(monkeypatch) -> None:
    assert _rust_build_check(monkeypatch, None, SimpleNamespace(SOURCE_DIGEST="0" * 16)) is None


def test_learners_line_without_lightgbm_is_info_with_the_install(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    check = doctor._learner_check()
    assert check["name"] == "learners" and check["status"] == "INFO"
    assert "ridge and logistic built in" in check["detail"] and "not installed" in check["detail"]
    assert check["fix"] == "pip install 'photontest[ml]'"


def test_learners_line_warns_with_a_fix_when_lightgbm_cannot_load(monkeypatch) -> None:
    real_import = builtins.__import__

    def no_openmp(name, *args, **kwargs):
        if name == "lightgbm":
            raise OSError("libgomp.so.1: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_openmp)
    check = doctor._learner_check()
    assert check["status"] == "WARN" and "libgomp.so.1" in check["detail"]
    assert "apt install libgomp1" in check["fix"] and "brew install libomp" in check["fix"]


def test_learners_line_names_lightgbm_and_the_thread_rule(monkeypatch) -> None:
    lightgbm = pytest.importorskip("lightgbm")
    from photontest.engine import setup_scheduler

    monkeypatch.delenv(setup_scheduler.POOLED_WORKER_ENV, raising=False)
    monkeypatch.setattr(setup_scheduler, "physical_cores", lambda: 12)
    check = doctor._learner_check()
    assert check["status"] == "OK" and f"LightGBM {lightgbm.__version__}" in check["detail"]
    assert "one thread, up to 4 fits at once" in check["detail"]
