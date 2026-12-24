# SPDX-License-Identifier: MIT
"""``photontest.run_backtest``: the public way to run a backtest.

Every result comes from the Photon V3 engine (``photontest.engine``). ``run_backtest_advanced_fast``
is the older name of the same function and keeps working. The V1/V0 engines were removed on
2026-07-30 (`docs/specs/CLEANUP_PLAN_2026-07-30.md`); asking for one fails loudly.

Engine routing:
    * ``""`` / ``"photon"`` / ``"v3"`` / ``"advanced_fast"`` (deprecated alias) → Photon V3
    * ``"v1"`` / ``"legacy"`` → ``ValueError`` (removed 2026-07-30)
    * ``"v2"`` → ``ValueError`` (retired earlier; its indicator library lives on at
      ``photontest.indicators_v2``)
    * anything else → ``ValueError`` (fail closed)
"""
from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List, Sequence, Union

import pandas as pd

from .advanced_strategy import AdvancedStrategy
from .shared_cache import SharedDataCache

V1_REMOVED_MESSAGE = (
    "the V1 engine was removed on 2026-07-30; results are produced by Photon V3. "
    "Omit `engine` (or use 'photon') — see docs/reference/ENGINE_ARCHITECTURE.md and "
    "docs/specs/CLEANUP_PLAN_2026-07-30.md. Historical V1 behavior is available in git "
    "history; its frozen golden numbers remain in tests/golden/fixtures/."
)


def _warn_unread_period(strategies: Any, opts: Dict[str, Any]) -> None:
    """``start_date`` and ``end_date`` feed the PeriodSelected formula and Learn. Say so when neither reads them."""
    unread = {}
    if opts.get("start_date") is not None and opts.get("analysis_start") is None:
        unread["start_date"] = "use analysis_start to start trading on a date"
    if opts.get("end_date") is not None:
        unread["end_date"] = "cut the data after a date to end the test there"
    if not unread or opts.get("learn"):
        return
    listed = strategies if isinstance(strategies, (list, tuple)) else [strategies]
    formulas = repr([[getattr(strategy, "__dict__", strategy) for strategy in listed],
                     opts.get("library"), opts.get("data_definitions")])
    if not re.search(r"PeriodSelected|__rts_(start|end)date", formulas, re.IGNORECASE):
        warnings.warn(". ".join(f"{key} only sets PeriodSelected; {advice}" for key, advice in unread.items()),
                      UserWarning, stacklevel=3)


def run_backtest(
    strategies: Union[AdvancedStrategy, Sequence[AdvancedStrategy]],
    df_or_cache: Union[pd.DataFrame, SharedDataCache],
    initial_capital: float = 100000.0,
    options: Dict[str, Any] | None = None,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Run a backtest on the Photon V3 engine.

    One strategy returns its result dict; a list returns one result per strategy. ``options`` are the engine
    options (docs/reference/ENGINE_OPTIONS_QUICK_REF.md). ``analysis_start`` starts trading on a date; earlier bars
    only warm up the indicators. To end the test on a date, pass data cut after it.
    """
    opts = options or {}
    _warn_unread_period(strategies, opts)
    engine = str(opts.get("engine", "")).lower().strip()
    if engine in {"", "photon", "v3", "advanced_fast"}:
        from photontest.engine import run_backtest as run_backtest_photon

        return run_backtest_photon(strategies, df_or_cache, initial_capital, opts)
    if engine in {"v1", "legacy"}:
        raise ValueError(f"engine {engine!r}: {V1_REMOVED_MESSAGE}")
    if engine == "v2":
        raise ValueError(
            "engine 'v2' is retired; omit `engine` (Photon V3 is the default). Its "
            "indicator library lives on at photontest.indicators_v2."
        )
    raise ValueError(
        f"unknown engine {engine!r}; omit `engine` or use 'photon' (Photon V3 is the only "
        "engine — the V1 engine was removed 2026-07-30)"
    )


run_backtest_advanced_fast = run_backtest
