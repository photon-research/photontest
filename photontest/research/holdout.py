"""Sealed holdout: the one place research clips its sample or logs a deliberate opening.

With ``holdout_start`` set, the sample ends the bar before it. ``open_holdout="reason"`` keeps the
full range and records the opening in the trial registry; a second opening of the same
``holdout_key`` and start is refused unless ``reopen=True`` (also recorded). No ``holdout_start``
leaves the data untouched. ``project_holdout`` is the memory behind it: one date per script project.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any, Optional, Sequence, Union

import pandas as pd


def apply_holdout(
    data: pd.DataFrame,
    holdout_start: Optional[str] = None,
    *,
    open_holdout: Optional[str] = None,
    reopen: bool = False,
    holdout_key: Optional[str] = None,
    registry_path: Union[str, Path, None] = None,
    config_hash: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return ``(data, info)``; ``info`` is ``{}``, ``{"holdout_start"}`` or adds
    ``holdout_opened`` and ``holdout_opening`` (1 = first look) for an opening."""
    if holdout_start is None:
        if open_holdout or reopen:
            raise ValueError("open_holdout and reopen need holdout_start")
        return data, {}
    if reopen and not open_holdout:
        raise ValueError('reopen needs open_holdout="reason"')
    start_text = pd.Timestamp(str(holdout_start)).date().isoformat()
    dates = data.index.get_level_values(0)
    if not open_holdout:
        cutoff = pd.Timestamp(start_text)
        if getattr(dates, "tz", None) is not None:
            cutoff = cutoff.tz_localize(dates.tz)
        data = data[dates < cutoff]
        if data.empty:
            raise ValueError(f"no data before holdout_start {start_text}")
        return data, {"holdout_start": start_text}
    if registry_path is None or not holdout_key:
        raise ValueError("opening a holdout needs holdout_key and registry_path to log the opening")

    from photontest.research.trial_registry import TrialRegistry

    registry = TrialRegistry(registry_path)
    try:
        opening = registry.open_holdout(
            str(holdout_key), holdout_start=start_text, data_end=str(dates.max()),
            config_hash=str(config_hash), reason=str(open_holdout), reopen=bool(reopen),
        )
    finally:
        registry.close()
    return data, {"holdout_start": start_text, "holdout_opened": True, "holdout_opening": opening}


def project_holdout(keys: Sequence[str], *, start: Optional[str] = None, keep: bool = True, new_project: bool = False
                    ) -> dict[str, Any]:
    """The days a script's run must leave out: ``start`` (or None), ``project``, ``kept`` (the project's own date),
    ``viewed`` (the last day an earlier run showed, when it lies in them), ``opened`` (earlier openings) and ``note``.

    There is one date per project, in this computer's own registry wherever the run counts its tries. ``keys`` name the
    script (``trial_registry.read_project``). ``start`` sets the date (``TrialRegistry.set_aside``); with ``keep`` false it
    only cuts this run, never later than the project's own. A busy file is waited for (``trial_registry.PATIENCE``). Then a
    date that cannot be set stops the run, and one that cannot be read lets it go on with a ``note`` that says so."""
    from photontest.research import trial_registry

    start = None if start is None else pd.Timestamp(str(start)).date().isoformat()
    path, note = trial_registry.default_registry_path(), None
    found = {"project": keys[0], "start": None, "seen": None, "opened": []}
    if path is not None and keep and (start or new_project):
        try:
            registry = trial_registry.TrialRegistry(path)
            try:
                found = registry.set_aside(keys, start, new_project)
            finally:
                registry.close()
        except (OSError, sqlite3.Error, RuntimeError) as exc:
            raise ValueError(f"Nothing was set aside and nothing was run: {path} could not be written ({exc}). Try again.") from exc
    elif path is not None and path.exists():
        try:
            # rw, though nothing is written: after a crash only such a connection can undo a half-made write and read on.
            connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True, timeout=trial_registry.PATIENCE)
            try:
                found = trial_registry.read_project(connection, keys)
            finally:
                connection.close()
        except sqlite3.Error as exc:
            note = (f"Days set aside for this script could not be checked, so the whole period is shown: {path} could not be read "
                    f"({exc}).")
    kept, seen = found["start"], found["seen"]
    start = min(filter(None, (start, kept)), default=None)
    return {"start": start, "project": found["project"], "kept": kept, "note": note, "opened": found["opened"],
            "viewed": seen if start and seen and seen >= start else None}


def record_opening(project: str, start: str, last_day: str, setup: str, reason: str, reopen: bool) -> int:
    """Record that the days from ``start`` on were opened, just before the result is shown; the number of this opening."""
    from photontest.research.trial_registry import TrialRegistry, default_registry_path

    registry = TrialRegistry(default_registry_path())
    try:
        return registry.open_holdout(project, holdout_start=start, data_end=last_day, config_hash=setup, reason=reason, reopen=reopen)
    finally:
        registry.close()


__all__ = ["apply_holdout", "project_holdout", "record_opening"]
