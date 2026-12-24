"""`photontest doctor`: install checks, with a FAIL (exit 1) when the Rust core is missing."""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
from pathlib import Path
import sys
import tomllib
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


@pytest.fixture
def core(monkeypatch):
    """core(root, digest, version): this install has that Rust core; ``root`` is its source checkout, None for a wheel."""
    def installed(root: Path | None, digest: str | None, version: str = "0.1.3") -> dict:
        monkeypatch.setitem(sys.modules, "photon_rust_core", SimpleNamespace(**({"SOURCE_DIGEST": digest} if digest else {})))
        monkeypatch.setattr(doctor, "_rust_extension", lambda: None)
        monkeypatch.setattr(doctor, "source_root", lambda: root)
        monkeypatch.setattr(doctor.importlib.metadata, "version", lambda name: version)
        monkeypatch.setattr("photontest.reference.builtin_run", lambda name: [{"core_path": "rust", "trades": []}])
        doctor.wrong_core.cache_clear()
        return doctor._rust_checks()[0]
    yield installed
    monkeypatch.undo()
    doctor.wrong_core.cache_clear()


def test_the_release_names_the_core_it_is_built_with() -> None:
    root = Path(__file__).resolve().parents[1]
    number = tomllib.loads((root / "rust_core" / "pyproject.toml").read_text())["project"]["version"]
    needs = tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
    assert doctor.CORE_VERSION == number and any(need.startswith(f"photon-rust-core=={number};") for need in needs)
    digest = doctor.rust_source_digest(root / "rust_core")
    assert doctor.CORE_DIGEST == digest, f"rust_core/ changed: set CORE_DIGEST in photontest/doctor.py to {digest}"
    # Cargo writes a readme of such a name into the packaged Cargo.toml: a build from the sdist had another digest.
    assert not list((root / "rust_core").glob("README*"))


@pytest.mark.parametrize("digest", ["0" * 16, None])
def test_a_wheel_with_another_core_stops_and_names_the_command(core, digest) -> None:
    import photontest
    from photontest.engine.rust import dispatch

    found = core(None, digest)
    assert found["status"] == "FAIL" and photontest.__version__ in found["detail"]
    assert f"needs the Rust core {doctor.CORE_VERSION}" in found["detail"] and "installed one is 0.1.3" in found["detail"]
    assert found["fix"].endswith(f"photon-rust-core=={doctor.CORE_VERSION}") and "install" in found["fix"]
    for name in ("rust", "rust_only"):  # no quiet Python run for this reason
        with pytest.raises(dispatch.WrongCore, match="Run: ") as stop:
            dispatch.run([], None, 1.0, {"core": name}, lambda *_: pytest.fail("ran on Python"))
        assert found["fix"] in str(stop.value)
    assert core(None, doctor.CORE_DIGEST)["status"] == "OK"


def test_an_order_sheet_does_not_go_to_python_on_another_core(core, tmp_path) -> None:
    from photontest.engine.rust.dispatch import WrongCore
    from photontest.realtest_execution import run_rts

    core(None, "0" * 16)
    (tmp_path / "bars.csv").write_text("Date,Symbol,Open,High,Low,Close,Volume\n" + "\n".join(
        f"2024-01-{day:02d},AAA,10,11,9,10,1000" for day in (2, 3, 4, 5, 8, 9)))
    (tmp_path / "a.rts").write_text("Settings:\n    DataFile: bars.csv\nStrategy: A\n    EntrySetup: C > 1\n    Quantity: 1\n")
    with pytest.raises(WrongCore):
        run_rts(tmp_path / "a.rts", mode="orders")


def test_a_checkout_needs_the_core_of_its_own_sources(core, tmp_path) -> None:
    digest = doctor.rust_source_digest(_rust_core_folder(tmp_path))
    assert core(tmp_path, digest)["status"] == "OK"  # a developer's own build
    other = core(tmp_path, doctor.CORE_DIGEST)
    assert other["status"] == "FAIL" and digest in other["detail"] and str(tmp_path / "rust_core") in other["fix"]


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
