"""``photontest warmup`` (TASK F4): its cases reach the one kernel specialization, and it
reports what compiled, the cache and a case that missed the core. The kernel is mocked:
no numba compile happens here."""
from __future__ import annotations

from types import SimpleNamespace

from numba import typeof
import pytest

import photontest.engine.core.bridge as bridge
from photontest import cli
from photontest.engine.core import layout as L
from photontest.engine.core import warmup


def test_every_warmup_case_reaches_the_same_kernel_types(monkeypatch) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_run_bars(P, St, W, t0, t1):
        calls.append(tuple(str(typeof(value)) for value in (P, St, W, t0, t1)))
        return L.ST_UNSUPPORTED  # the loop then runs the case: no kernel compile

    monkeypatch.setattr(bridge, "run_bars", fake_run_bars)
    for label, build, bar_core in warmup.CASES:
        if bar_core == "off":  # the Python loop cases never reach the kernel
            continue
        before = len(calls)
        path = warmup._run_case(build, bar_core)
        assert path.startswith("kernel status"), (label, path)
        assert len(calls) > before, f"{label}: the program did not reach the kernel"
    # One numba specialization of run_bars covers every case: compiling it once is enough.
    assert len(set(calls)) == 1


def _fake_cases(monkeypatch, path="core", compiled=("m.run_bars",), child=0, groups=None
                ) -> list[list[str]]:
    monkeypatch.setattr(warmup, "CASES", (("a", None, "auto"),))
    monkeypatch.setattr(warmup, "_run_case", lambda build, bar_core: path)
    monkeypatch.setattr(warmup, "_compile_stats", lambda: (list(compiled), ["m.helper"]))
    monkeypatch.setattr(warmup, "_cpu_feature_groups", lambda: groups or {})
    children: list[list[str]] = []
    codes = iter(child if isinstance(child, list) else [child] * 9)

    def fake_child(command, **kwargs):
        children.append(command)
        return SimpleNamespace(returncode=next(codes), stdout="compiled 2 numba functions\n",
                               stderr="")

    monkeypatch.setattr(warmup.subprocess, "run", fake_child)
    return children


def test_warmup_reports_what_compiled_and_checks_a_new_process(monkeypatch) -> None:
    children = _fake_cases(monkeypatch)
    lines: list[str] = []
    assert warmup.warmup(lines.append) == 0
    text = "\n".join(lines)
    assert "compiled 1 numba functions, loaded 1 from the cache" in text
    assert "  m: 1 compiled" in text and "numba cache: " in text
    assert children and children[0][-1] == "--check"
    assert lines[-1] == "checked: a new process loads everything from the cache"


def test_warmup_fails_when_a_new_process_still_compiles(monkeypatch) -> None:
    children = _fake_cases(monkeypatch, child=1)
    lines: list[str] = []
    assert warmup.warmup(lines.append) == 1
    assert len(children) == 2
    assert any(line.startswith("cache failure: a new process") for line in lines)
    assert "  compiled 2 numba functions" in lines


def test_warmup_compiles_and_checks_each_kind_of_core(monkeypatch) -> None:
    # A hybrid CPU: the second kind of core misses the cache once, then loads it.
    children = _fake_cases(monkeypatch, child=[0, 1, 0],
                           groups={("cpu", "+wbnoinvd"): 0, ("cpu", "-wbnoinvd"): 14})
    lines: list[str] = []
    assert warmup.warmup(lines.append) == 0
    assert len(children) == 3
    assert any("2 different feature sets" in line for line in lines)
    assert any(line.startswith("a new process on CPU 14: compiled 2") for line in lines)
    assert lines[-1] == "checked: a new process on CPU 14 loads everything from the cache"


def test_cpu_feature_groups_cover_every_allowed_cpu() -> None:
    from numba import config

    if config.CPU_NAME or config.CPU_FEATURES:
        # tests/conftest.py (tools/numba_cpu_target.py) fixes one numba target on hosts whose core types differ only
        # in a harmless flag; then the groups are empty by design and there is nothing to cover.
        pytest.skip("numba's CPU target is fixed by NUMBA_CPU_NAME/NUMBA_CPU_FEATURES")
    groups = warmup._cpu_feature_groups()
    assert 1 <= len(groups) <= len(warmup.os.sched_getaffinity(0))


def test_warmup_fails_when_numba_cache_dir_is_not_used(monkeypatch, tmp_path) -> None:
    from numba import config

    children = _fake_cases(monkeypatch)
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path / "unwritable"))
    lines: list[str] = []
    ran: list[str] = []
    monkeypatch.setattr(warmup, "_run_case", lambda build, bar_core: ran.append(bar_core))
    assert warmup.warmup(lines.append) == 1
    assert any("is not usable" in line for line in lines) and not children and not ran


def test_warmup_fails_when_a_case_misses_the_core(monkeypatch) -> None:
    children = _fake_cases(monkeypatch, path="unsupported: something")
    lines: list[str] = []
    assert warmup.warmup(lines.append) == 1
    assert any("unsupported: something" in line for line in lines) and not children
    assert any(line.startswith("warmup failed") for line in lines)


def test_check_fails_when_anything_compiled(monkeypatch) -> None:
    _fake_cases(monkeypatch)
    assert warmup.check(lambda line: None) == 1
    _fake_cases(monkeypatch, compiled=())
    assert warmup.check(lambda line: None) == 0


def test_cli_dispatches_warmup(monkeypatch) -> None:
    monkeypatch.setattr(warmup, "warmup", lambda out: 7)
    assert cli.main(["warmup"]) == 7


def test_live_restore_loads_core_once_before_activation(monkeypatch):
    monkeypatch.setattr(warmup, "_LIVE_CORE_LOADED", False)
    monkeypatch.setattr(warmup, "CASES", (("native", None, "auto"), ("loop", None, "off")))
    calls = []

    def loaded(build, mode):
        calls.append(mode)
        return "core"

    monkeypatch.setattr(warmup, "_run_case", loaded)
    warmup.load_live_core()
    warmup.load_live_core()
    assert calls == ["auto"]


def test_live_restore_refuses_failed_warmup(monkeypatch):
    monkeypatch.setattr(warmup, "_LIVE_CORE_LOADED", False)
    monkeypatch.setattr(warmup, "CASES", (("native", None, "auto"),))

    def failed(build, mode):
        raise RuntimeError("warm-up failed")

    monkeypatch.setattr(warmup, "_run_case", failed)
    with pytest.raises(RuntimeError, match="warm-up failed"):
        warmup.load_live_core()


def test_failed_partial_warmup_is_retried_before_activation(monkeypatch):
    monkeypatch.setattr(warmup, "_LIVE_CORE_LOADED", False)
    monkeypatch.setattr(warmup, "CASES", (("native", None, "auto"),))
    calls = []

    def partial(build, mode):
        calls.append(mode)
        if len(calls) == 1:
            raise RuntimeError("warm-up failed")
        return "core"

    monkeypatch.setattr(warmup, "_run_case", partial)
    with pytest.raises(RuntimeError):
        warmup.load_live_core()
    warmup.load_live_core()
    assert calls == ["auto", "auto"]
