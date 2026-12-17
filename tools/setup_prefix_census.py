"""Find run_simulation setup values that change for earlier bars when a bar is added.

Usage: python tools/setup_prefix_census.py
For each engine corpus case and a few split points, runs the setup on data
ending at bar D and at bar D+1 and lists every set-once value whose content
over the first D bars differs, or that has no bar axis and differs at all.
Such values must be part of the program the session diffs (plan 4.2).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import photontest.engine.run as run_module  # noqa: E402
from photontest.engine.state_digest import state_digest  # noqa: E402
from tests.engine_corpus import CORPUS  # noqa: E402

_REAL = run_module.run_simulation
_IGNORED_TYPES = ("function", "method", "builtin_function_or_method", "module", "type")


def _setup_locals(case, end) -> tuple[dict, int]:
    captured: dict = {}

    def keep(values: dict) -> None:
        # Copy now: the run changes these objects afterwards.
        for name, value in values.items():
            if type(value).__name__ in _IGNORED_TYPES or name in ("portfolio", "mats", "state", "opts", "options"):
                continue
            try:
                captured[name] = copy.deepcopy(value)
            except Exception:  # noqa: BLE001 - uncopyable diagnostics are skipped
                continue

    def wrapper(portfolio, **kwargs):
        options = dict(kwargs.pop("options", None) or {})
        options["_setup_locals_sink"] = keep
        captured["__bars__"] = len(portfolio.bar_dates)
        return _REAL(portfolio, options=options, **kwargs)

    run_module.run_simulation = wrapper
    try:
        strategies, frame, options = case.build()
        dates = frame.index.get_level_values(0)
        frame = frame[dates <= end]
        # The census reads the Python engine's setup values; run_backtest defaults to the Rust core.
        run_module.run_backtest(strategies, frame, case.initial_capital, {"core": "python", **options})
    finally:
        run_module.run_simulation = _REAL
    return captured, int(captured.pop("__bars__"))


def _differs(a, b, bars: int) -> str | None:
    if type(a).__name__ in _IGNORED_TYPES:
        return None
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        for axis in range(a.ndim):
            if a.shape[axis] == bars and b.shape[axis] == bars + 1:
                other = tuple(s for i, s in enumerate(a.shape) if i != axis)
                if other != tuple(s for i, s in enumerate(b.shape) if i != axis):
                    break
                prefix = np.take(b, np.arange(bars), axis=axis)
                if state_digest(np.ascontiguousarray(a)) != state_digest(np.ascontiguousarray(prefix)):
                    diff = np.flatnonzero(
                        np.any(
                            (np.moveaxis(a, axis, 0) != np.moveaxis(prefix, axis, 0)).reshape(bars, -1)
                            & ~(
                                (np.moveaxis(a, axis, 0) != np.moveaxis(a, axis, 0))
                                & (np.moveaxis(prefix, axis, 0) != np.moveaxis(prefix, axis, 0))
                            ).reshape(bars, -1)
                            if a.dtype.kind == "f"
                            else (np.moveaxis(a, axis, 0) != np.moveaxis(prefix, axis, 0)).reshape(bars, -1),
                            axis=1,
                        )
                    )
                    return f"bar axis {axis}, first changed row {int(diff[0]) if len(diff) else '?'} of {bars}"
                return None
    if state_digest(a) != state_digest(b):
        return "whole value"
    return None


def main() -> int:
    findings: dict[str, set[str]] = {}
    for case in CORPUS:
        strategies, frame, _ = case.build()
        dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
        splits = {len(dates) // 2, (2 * len(dates)) // 3, len(dates) - 3}
        normalized = dates.normalize()
        boundary = np.flatnonzero(normalized[1:] != normalized[:-1])
        if len(boundary):
            splits.add(int(boundary[len(boundary) // 2]))
        for split in sorted(splits):
            old, bars = _setup_locals(case, dates[split])
            new, bars_new = _setup_locals(case, dates[split + 1])
            if bars_new != bars + 1:
                continue
            for name in sorted(set(old) & set(new)):
                reason = _differs(old[name], new[name], bars)
                if reason:
                    findings.setdefault(name, set()).add(f"{case.name}@{split}: {reason}")
    for name, where in sorted(findings.items()):
        print(name)
        for line in sorted(where)[:4]:
            print("   ", line)
    print(f"names={len(findings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
