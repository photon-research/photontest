"""Sealed holdout: the one place research clips its sample or logs a deliberate opening.

With ``holdout_start`` set, the sample ends the bar before it. ``open_holdout="reason"`` keeps the
full range and records the opening in the trial registry; a second opening of the same
``holdout_key`` and start is refused unless ``reopen=True`` (also recorded). No ``holdout_start``
leaves the data untouched.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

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


__all__ = ["apply_holdout"]
