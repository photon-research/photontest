"""The V1/V0 engines are removed; requesting them fails loudly, and nothing reroutes.

Replaces the retired dispatch/relocation/import-guard trio
(test_v1_dispatch_routes_legacy, test_v1_body_relocated, test_legacy_engine_import_guard):
their job was to pin how the V1 body was reached; this pins that it cannot be. Silent
rerouting of a removed engine name is how engine-identity confusion grows
(docs/specs/CLEANUP_PLAN_2026-07-30.md).
"""
from __future__ import annotations

import importlib.util

import pytest


def test_removed_engine_names_raise_with_the_migration_message() -> None:
    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    for name in ("v1", "legacy"):
        with pytest.raises(ValueError, match="removed on 2026-07-30"):
            run_backtest_advanced_fast([], None, options={"engine": name})


def test_advanced_fast_is_an_alias_of_the_default_engine_not_v1() -> None:
    """Saved configs and examples carry engine="advanced_fast"; it routes to Photon V3."""
    import numpy as np
    import pandas as pd

    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    rows = []
    for i in range(25):
        c = 100.0 + np.sin(i / 3.0) + i * 0.1
        rows.append((pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), "AAA",
                     c - 0.5, c + 1.0, c - 1.0, c, 1_000.0))
    frame = (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
             .set_index(["date", "symbol"]).sort_index())
    strategy = AdvancedStrategy(
        name="s", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 2",
        max_positions=1, qty_type="percent", quantity=0.5,
    )
    alias = run_backtest_advanced_fast(strategy, frame, 100_000.0, {"engine": "advanced_fast"})
    default = run_backtest_advanced_fast(strategy, frame, 100_000.0, {})
    assert alias["final_equity"] == default["final_equity"]
    assert alias.get("engine") == default.get("engine")


def test_the_legacy_engine_packages_are_gone() -> None:
    assert importlib.util.find_spec("photontest.legacy") is None
    assert importlib.util.find_spec("photontest.engine_advanced") is None
    assert importlib.util.find_spec("photontest.experimental") is None


def test_the_public_v0_api_is_tombstoned_not_silent() -> None:
    import photontest

    with pytest.raises(AttributeError, match="removed"):
        photontest.run_backtest_advanced
