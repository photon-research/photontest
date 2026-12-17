"""Smoke tests for the seeded engine corpus used by rewind and parity tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.engine_corpus import CORPUS, result_items, run_case

REQUIRED_FEATURES = frozenset(
    {
        "daily",
        "hourly",
        "mixed_clocks",
        "first_observed_daily_clock",
        "realtest_turns",
        "max_per_turn",
        "rt_group_caps",
        "market_next_open_entry",
        "limit_entry",
        "stop_entry",
        "working_orders_creation_time",
        "working_orders_fill_time",
        "day_tif_orders",
        "exit_rule",
        "exit_stop",
        "exit_limit",
        "bars_held_exit",
        "liquidate_on_end",
        "rt_source_lifecycle",
        "liquidate_on_symbol_end",
        "symbol_late_start",
        "symbol_early_end",
        "symbol_gap_reappear",
        "carry_missing",
        "runtime_setup_skip_netexp",
        "runtime_setup_skip_combined_positionsum",
        "extern_shares",
        "max_positions",
        "strategy_allocation",
        "long",
        "short",
        "long_holds",
        "pyramiding",
        "tracker",
        "category_caps",
        "commission_formula",
        "funding_accrual",
    }
)
# Aggregate result rows that are not strategies of their own.
_AGGREGATE_ROWS = {"PORTFOLIO", "UNALLOCATED_CASH"}


def _fingerprint(result: object) -> list[tuple[str, str, bytes]]:
    return [
        (
            str(item.get("strategy_name") or item.get("name")),
            json.dumps(item["trades"], sort_keys=True, default=str),
            np.asarray(item["equity_curve"], dtype=np.float64).tobytes(),
        )
        for item in result_items(result)
    ]


def test_corpus_names_are_unique_and_features_cover_the_required_list() -> None:
    names = [case.name for case in CORPUS]
    assert len(names) == len(set(names))
    covered = set().union(*(case.features for case in CORPUS))
    assert not REQUIRED_FEATURES - covered, sorted(REQUIRED_FEATURES - covered)


@pytest.mark.parametrize("case", CORPUS, ids=lambda case: case.name)
def test_corpus_case_is_deterministic_and_every_strategy_trades(case) -> None:
    first = run_case(case)
    second = run_case(case)

    assert _fingerprint(first) == _fingerprint(second)
    strategies = [
        item
        for item in result_items(first)
        if item.get("strategy_name") not in _AGGREGATE_ROWS
    ]
    assert strategies
    for item in strategies:
        assert item["trades"], f"{case.name}: {item['strategy_name']} has no trades"
    if "long_holds" in case.features:
        held = max(trade["bars_held"] for item in strategies for trade in item["trades"])
        assert held >= 20
