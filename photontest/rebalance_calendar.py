"""Calendar rebalance boundaries (P5 Slice B).

Pure, recon-neutral helpers that answer "is bar *t* the first trading bar of a new calendar period?"
for weekly / monthly / quarterly schedules. The engine's scheduled-rebalance phase (driver.py, gated
on rebalance_mode != "none") uses :func:`rebalance_boundary_mask` to decide on which bars to resize
active positions toward their target weights — built *over* the existing dynamic target-share resizing
(see docs/specs/GAP_REMEDIATION_SPEC O3). Isolated here so the boundary semantics are unit-testable
without running the engine.

Semantics (deliberately calendar-pure, no US-market-week ambiguity): a boundary fires on the first bar
whose calendar period differs from the immediately preceding bar's period. The very first bar of the
series is never a boundary (there is no prior bar to open a "new" period against).
  - ``weekly``    — ISO (year, week) changes
  - ``monthly``   — (year, month) changes
  - ``quarterly`` — (year, quarter) changes
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REBALANCE_FREQUENCIES = ("weekly", "monthly", "quarterly")


def _period_key(idx: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    """Integer period key per timestamp; equal keys ⇒ same calendar period."""
    if frequency == "weekly":
        iso = idx.isocalendar()
        return np.asarray(iso.year.to_numpy(dtype=np.int64) * 100 + iso.week.to_numpy(dtype=np.int64))
    if frequency == "monthly":
        return np.asarray(idx.year.to_numpy(dtype=np.int64) * 100 + idx.month.to_numpy(dtype=np.int64))
    if frequency == "quarterly":
        return np.asarray(idx.year.to_numpy(dtype=np.int64) * 10 + idx.quarter.to_numpy(dtype=np.int64))
    raise ValueError(f"unknown rebalance frequency {frequency!r}; expected one of {REBALANCE_FREQUENCIES}")


def rebalance_boundary_mask(bar_dates, frequency: str) -> np.ndarray:
    """Vectorized (D,) bool mask: True on the first bar of each new calendar period.

    bar_dates: datetime64 array / sequence of the engine's per-bar dates. Bar 0 is always False.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(np.asarray(bar_dates)))
    d = len(idx)
    mask = np.zeros(d, dtype=bool)
    if d <= 1:
        return mask
    key = _period_key(idx, frequency)
    mask[1:] = key[1:] != key[:-1]
    return mask


def is_rebalance_boundary(bar_idx: int, bar_dates, frequency: str) -> bool:
    """Scalar form — True iff bar_idx opens a new calendar period vs bar_idx-1."""
    if bar_idx <= 0:
        return False
    idx = pd.DatetimeIndex(pd.to_datetime(np.asarray(bar_dates)[bar_idx - 1 : bar_idx + 1]))
    key = _period_key(idx, frequency)
    return bool(key[1] != key[0])
