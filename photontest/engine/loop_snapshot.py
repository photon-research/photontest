"""In-memory snapshots of the bar loop's carried state (plan section 4.4).

A snapshot holds one deep copy of the ``SimulationState`` fields and of the
loop's carried values, taken before a bar. Restoring writes into the objects a
fresh ``run_simulation`` setup created, so the setup's closures keep seeing
them: arrays are copied in place (a prefix copy when the new program has more
bars), lists, dicts and sets are refilled, and immutable values are returned
for the caller to assign. Every restore deep-copies the snapshot again, so one
snapshot can be restored many times; one copy per restore keeps objects that
several containers share (trade records) shared.
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "LoopSnapshot",
    "ResumeRejected",
    "capture_loop_snapshot",
    "check_resume_history",
    "restore_carry",
    "restore_state",
]


class ResumeRejected(ValueError):
    """A whole-history setup value changed before the resume bar; simulate from the start."""


@dataclass(frozen=True)
class LoopSnapshot:
    row: int  # the bar the loop resumes at
    n_bars: int  # program length when the snapshot was taken
    payload: dict[str, Any]

    def materialize(self) -> dict[str, Any]:
        return copy.deepcopy(self.payload)


def capture_loop_snapshot(
    row: int,
    n_bars: int,
    state: Any,
    carry: dict[str, Any],
    loop_values: dict[str, Any],
    history: dict[str, Any],
) -> LoopSnapshot:
    """``carry`` holds values bound before the loop, ``loop_values`` those bound in
    it, and ``history`` the setup values derived from the whole history."""
    state_values = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
    return LoopSnapshot(
        row=int(row),
        n_bars=int(n_bars),
        payload=copy.deepcopy(
            {
                "state": state_values,
                "carry": dict(carry),
                "loop": dict(loop_values),
                "history": dict(history),
            }
        ),
    )


def check_resume_history(snapshot: LoopSnapshot, history: dict[str, Any]) -> None:
    """Raise ``ResumeRejected`` when a whole-history value changed before the resume bar.

    Integer arrays hold rows (``-1`` meaning none): only rows that changed and lie
    before the resume bar matter. Any other value must be unchanged.
    """
    before = snapshot.payload["history"]
    if set(before) != set(history):
        raise ResumeRejected("loop snapshot history values do not match")
    for name, value in history.items():
        old = before[name]
        if isinstance(value, np.ndarray) and value.dtype.kind in "iu":
            if not isinstance(old, np.ndarray) or old.shape != value.shape:
                raise ResumeRejected(f"{name} changed shape")
            changed = old != value
            rows = np.concatenate([old[changed], value[changed]])
            rows = rows[rows >= 0]
            if len(rows) and int(rows.min()) < snapshot.row:
                raise ResumeRejected(f"{name} changed at row {int(rows.min())}")
        elif not _same(old, value):
            raise ResumeRejected(f"{name} changed")


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (
            isinstance(a, np.ndarray)
            and isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and a.tobytes() == b.tobytes()
        )
    return type(a) is type(b) and a == b


def _restore_into(live: Any, value: Any, name: str) -> bool:
    """Write ``value`` into ``live`` in place; False when ``live`` cannot hold it."""
    if isinstance(live, np.ndarray):
        if not isinstance(value, np.ndarray) or live.dtype != value.dtype:
            raise ValueError(f"cannot restore {name}: array type changed")
        if live.shape == value.shape:
            np.copyto(live, value)
        elif (
            live.ndim >= 1
            and live.shape[1:] == value.shape[1:]
            and value.shape[0] <= live.shape[0]
        ):
            live[: value.shape[0]] = value  # bar-indexed history of a longer program
        else:
            raise ValueError(f"cannot restore {name}: shape {value.shape} into {live.shape}")
        return True
    if isinstance(live, list):
        if not isinstance(value, list):
            raise ValueError(f"cannot restore {name}: list replaced by {type(value).__name__}")
        if len(live) == len(value) and all(
            isinstance(a, list) and isinstance(b, list) for a, b in zip(live, value)
        ):
            for index, (inner, inner_value) in enumerate(zip(live, value)):
                _restore_into(inner, inner_value, f"{name}[{index}]")
        else:
            live[:] = value
        return True
    if isinstance(live, (dict, set)):
        if type(value) is not type(live):
            raise ValueError(f"cannot restore {name}: {type(live).__name__} replaced")
        live.clear()
        live.update(value)
        return True
    if dataclasses.is_dataclass(live) and not isinstance(live, type) and type(value) is type(live):
        for f in dataclasses.fields(live):
            inner = getattr(value, f.name)
            if not _restore_into(getattr(live, f.name), inner, f"{name}.{f.name}"):
                setattr(live, f.name, inner)
        return True
    if live is None and value is None:
        return True
    return False


def restore_state(state: Any, values: dict[str, Any]) -> None:
    for f in dataclasses.fields(state):
        value = values[f.name]
        if not _restore_into(getattr(state, f.name), value, f"state.{f.name}"):
            setattr(state, f.name, value)


def restore_carry(live: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Restore carried containers in place; return the values the caller must assign."""
    if set(live) != set(values):
        raise ValueError("loop snapshot does not match the loop's carried names")
    assign: dict[str, Any] = {}
    for name, value in values.items():
        if not _restore_into(live[name], value, name):
            assign[name] = value
    return assign
