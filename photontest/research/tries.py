"""The count of what was tried on this computer: one local file, one identity, one sentence about the search.

A Test, an Optimize, a script sweep and a walk-forward log every setup they run in the trial registry, under the family
``rts_variants.research_identity`` gives the script. Counting never stops or slows a run: a file that is busy or cannot
be written gives a note instead. Nothing is sent anywhere.
"""
from __future__ import annotations

import math
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Mapping

from photontest.metrics.overfitting import _GAMMA, _norm_ppf


#: Finished tries over comparable days (at least half of the run's) below which only the count is shown.
MIN_TRIES = 5


def luck_sharpe(tries: int, years: float) -> float | None:
    """The yearly Sharpe the best of ``tries`` strategies without any edge is expected to show over ``years``.

    Bailey, Borwein, Lopez de Prado and Zhu, "Pseudo-Mathematics and Financial Charlatanism" (2014), the minimum
    backtest length. It reads only the number of tries and the years, so near copies can only raise it. Every try counts
    as if it were independent, so the bar is on the strict side. No edge means an expected return of zero: a long-only
    script in a rising market passes it without skill. None below ``MIN_TRIES``: too few to speak of a search."""
    if tries < MIN_TRIES or not years or not years > 0:
        return None
    return ((1.0 - _GAMMA) * _norm_ppf(1.0 - 1.0 / tries) + _GAMMA * _norm_ppf(1.0 - 1.0 / (tries * math.e))) / math.sqrt(years)


def registry_file(trial_log: Any = None) -> Path | None:
    """The file a run counts in: the given one, the computer's own (None), or none (False, or the variable set to off)."""
    from photontest.research.trial_registry import default_registry_path

    return None if trial_log is False else default_registry_path() if trial_log is None else Path(trial_log)


def script_key(script: Any) -> str:
    """The code a script's path is kept under; none for a text without a file of its own (an unsaved PhotonDesk session)."""
    from photontest.research.trial_registry import strategy_hash

    path = Path(script).expanduser().resolve()
    return "path:" + strategy_hash(str(path)) if path.is_file() else ""


def log_tries(path: Path | None, family: str, tried: Iterable[str] = (), finished: Mapping[str, dict] | None = None, *,
              keys: Iterable[str], last_day: str = "", days: Iterable[str] = (), wait: bool = False
              ) -> tuple[dict[str, Any], str | None]:
    """Log setups of ``family`` as tried and finished (setup: its result); (``TrialRegistry.log_family``'s counts, note).
    ``keys`` and the ``last_day`` a result showed keep the script's project in this computer's own file. ``wait``: a finished
    sweep may wait for a busy file, a Test does not."""
    from photontest.research.trial_registry import TrialRegistry, default_registry_path

    if path is None:
        return {}, None
    tried, own, counts, note = list(tried), default_registry_path(), {}, None
    try:
        for file in dict.fromkeys(filter(None, (path.resolve(), own))):
            registry = TrialRegistry(file, quick=not wait)
            try:
                if file == path.resolve():
                    counts, note = registry.log_family(family, tried, dict(finished or {}), days)
                if file == own:
                    registry.saw(keys, last_day)
            finally:
                registry.close()
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        what = (f"The last day these tests showed ({last_day}) could not be noted" if counts else
                f"These {len(tried)} tests were not counted" if len(tried) > 1 else "This test was not counted")
        note = f"{what}: {file} could not be written ({exc})."
    return counts, note


def tries_words(counts: Mapping[str, Any], what: str = "tries of this script") -> tuple[str | None, str | None]:
    """What a run or a report says about its tries: the sentence to show, with a warning when something was not counted;
    and how the count works, said once per file, for a tooltip or a line of its own."""
    from photontest.research.trial_registry import COUNT_NOTE

    note = counts.get("count_note")
    about = note if note and note.startswith(COUNT_NOTE.split("{")[0]) else None
    line = tries_line(counts, what) + "." if counts.get("n_trials") is not None else None
    return " ".join(filter(None, (line, None if about else note))) or None, about


def tries_line(info: Mapping[str, Any], what: str = "tries of this script") -> str:
    """What a run says about the search behind it."""
    return f"{what}: {info['n_trials']:,}"
