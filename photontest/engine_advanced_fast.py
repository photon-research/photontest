# SPDX-License-Identifier: MIT
"""Photon engine dispatch — a legacy-*named* module kept for API stability.

``run_backtest_advanced_fast`` is a name from the V1 era. Since the V3 migration it has been
the stable dispatch entry point, and since **2026-07-30 the V1/V0 engine bodies are removed**
(`docs/specs/CLEANUP_PLAN_2026-07-30.md`): every result this function returns is produced by
the Photon V3 engine (``photontest.engine``). Requesting the removed engines fails loudly —
silent rerouting is how engine-identity confusion grows, and this module exists to end it.

Engine routing:
    * ``""`` / ``"photon"`` / ``"v3"`` / ``"advanced_fast"`` (deprecated alias) → Photon V3
    * ``"v1"`` / ``"legacy"`` → ``ValueError`` (removed 2026-07-30)
    * ``"v2"`` → ``ValueError`` (retired earlier; its indicator library lives on at
      ``photontest.indicators_v2``)
    * anything else → ``ValueError`` (fail closed)

Prefer ``photontest.engine.run.run_backtest`` in new code; this name is kept so existing
call sites and saved configurations keep working.
"""
from __future__ import annotations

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


def run_backtest_advanced_fast(
    strategies: Union[AdvancedStrategy, Sequence[AdvancedStrategy]],
    df_or_cache: Union[pd.DataFrame, SharedDataCache],
    initial_capital: float = 100000.0,
    options: Dict[str, Any] | None = None,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Run a backtest on the Photon V3 engine (legacy-named stable entry point).

    See the module docstring for the routing contract. ``advanced_fast`` is accepted as a
    deprecated alias of the default engine because saved configurations and examples carry
    it; it has routed to the dispatcher default since the V3 migration.
    """
    opts = options or {}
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
