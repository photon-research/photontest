#!/usr/bin/env python3
"""One numba compile target for test runs on a CPU whose core types differ only in a harmless flag.

Numba keys its cache on the CPU name and feature flags. The owner's laptop has two core types that LLVM reports with the
same name and features except `wbnoinvd`, a privileged cache-flush instruction that compiled numeric code never uses.
So numba compiled the whole engine once per core type. With one target, it compiles once (1,094 s -> 352 s).

Test tooling only: tests/conftest.py and tools/test_lane.py call this. The product, deployed hosts and client installs
keep numba's normal CPU detection. Any other difference between core types, or any numba CPU setting already made,
leaves detection alone. `eval "$(python tools/numba_cpu_target.py)"` gives another command the same target.
"""

from __future__ import annotations

import os
import shlex
import sys
from typing import MutableMapping, Sequence

HARMLESS_FLAGS = frozenset({"wbnoinvd"})
SETTINGS = ("NUMBA_CPU_NAME", "NUMBA_CPU_FEATURES", "NUMBA_ENABLE_AVX")


def shared_target(groups: Sequence[tuple[str, str]]) -> dict[str, str]:
    """The settings for one target over these (CPU name, features) groups, or {} unless they differ only harmlessly."""
    if len(groups) < 2 or len({name for name, _ in groups}) != 1:
        return {}
    flags = [set(features.split(",")) for _, features in groups]
    differing = {flag[1:] for flag in set.union(*flags) - set.intersection(*flags)}
    if not differing or not differing <= HARMLESS_FLAGS:
        return {}
    features = ",".join(f"-{flag[1:]}" if flag[1:] in differing else flag for flag in groups[0][1].split(","))
    return {"NUMBA_CPU_NAME": groups[0][0], "NUMBA_CPU_FEATURES": features}


def host_groups() -> list[tuple[str, str]]:
    """Each distinct (CPU name, features) LLVM reports on the CPUs this process may use. Does not import numba."""
    from llvmlite import binding as llvm

    cpus = os.sched_getaffinity(0)
    groups: list[tuple[str, str]] = []
    try:
        for cpu in sorted(cpus):
            os.sched_setaffinity(0, {cpu})
            group = (llvm.get_host_cpu_name(), llvm.get_host_cpu_features().flatten())
            if group not in groups:
                groups.append(group)
    finally:
        os.sched_setaffinity(0, cpus)
    return groups


def apply(environ: MutableMapping[str, str] = os.environ) -> dict[str, str]:
    """Set the target in ``environ`` when it is safe and can still take effect. Never raises: tests go on detecting."""
    if "numba" in sys.modules or any(name in environ for name in SETTINGS) \
            or not hasattr(os, "sched_setaffinity"):
        return {}
    try:
        target = shared_target(host_groups())
    except (ImportError, OSError, RuntimeError):
        return {}
    environ.update(target)
    return target


if __name__ == "__main__":
    for name, value in apply(dict(os.environ)).items():
        print(f"export {name}={shlex.quote(value)}")
