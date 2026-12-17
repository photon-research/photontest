"""The test tooling's single numba target must apply only when core types differ in a harmless flag."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("numba_cpu_target", ROOT / "tools" / "numba_cpu_target.py")
target = importlib.util.module_from_spec(spec)
spec.loader.exec_module(target)
spec = importlib.util.spec_from_file_location("compile_cache_for_target", ROOT / "tools" / "compile_cache.py")
compile_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compile_cache)


def test_a_harmless_difference_gets_one_target_with_the_flag_off() -> None:
    settings = target.shared_target([("goldmont", "+avx2,+wbnoinvd,+fma"), ("goldmont", "+avx2,-wbnoinvd,+fma")])
    assert settings == {"NUMBA_CPU_NAME": "goldmont", "NUMBA_CPU_FEATURES": "+avx2,-wbnoinvd,+fma"}


@pytest.mark.parametrize("groups", [
    [("goldmont", "+avx2,+wbnoinvd")],  # one core type
    [("goldmont", "+avx2,+wbnoinvd"), ("skylake", "+avx2,-wbnoinvd")],  # different CPU names
    [("goldmont", "+avx2,+wbnoinvd"), ("goldmont", "-avx2,-wbnoinvd")],  # a flag that changes compiled code
    [("goldmont", "+avx2"), ("goldmont", "+avx2,+fma")],
])
def test_any_other_cpu_layout_keeps_numba_detection(groups) -> None:
    assert target.shared_target(groups) == {}


@pytest.mark.parametrize("name", ["NUMBA_CPU_NAME", "NUMBA_CPU_FEATURES", "NUMBA_ENABLE_AVX"])
def test_a_setting_already_made_is_left_alone(name, monkeypatch) -> None:
    monkeypatch.setattr(target, "host_groups", lambda: [("a", "+x,+wbnoinvd"), ("a", "+x,-wbnoinvd")])
    monkeypatch.delitem(sys.modules, "numba", raising=False)
    environ = {name: "1"}
    assert target.apply(environ) == {} and environ == {name: "1"}


def test_no_target_once_numba_is_imported(monkeypatch) -> None:
    monkeypatch.setattr(target, "host_groups", lambda: [("a", "+x,+wbnoinvd"), ("a", "+x,-wbnoinvd")])
    monkeypatch.setitem(sys.modules, "numba", object())
    environ: dict[str, str] = {}
    assert target.apply(environ) == {} and environ == {}


def test_a_probe_failure_keeps_detection(monkeypatch) -> None:
    def fail():
        raise OSError("no affinity")
    monkeypatch.setattr(target, "host_groups", fail)
    monkeypatch.delitem(sys.modules, "numba", raising=False)
    environ: dict[str, str] = {}
    assert target.apply(environ) == {} and environ == {}


def test_the_compile_cache_key_includes_the_target(monkeypatch) -> None:
    monkeypatch.delenv("NUMBA_CPU_NAME", raising=False)
    monkeypatch.delenv("NUMBA_CPU_FEATURES", raising=False)
    detected = compile_cache._environment()
    monkeypatch.setenv("NUMBA_CPU_NAME", "goldmont")
    monkeypatch.setenv("NUMBA_CPU_FEATURES", "+avx2,-wbnoinvd")
    fixed = compile_cache._environment()
    assert detected != fixed and fixed["numba_settings"]["NUMBA_CPU_NAME"] == "goldmont"
