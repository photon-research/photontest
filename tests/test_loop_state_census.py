"""Every name that can carry state across bars must be classified."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "loop_state_census.py"


def _census_module():
    spec = importlib.util.spec_from_file_location("loop_state_census", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("loop_state_census", module)
    spec.loader.exec_module(module)
    return module


def test_every_loop_state_candidate_is_classified() -> None:
    census = _census_module()
    candidates = census.census()
    table = census.load_classification()
    assert sorted(set(candidates) - set(table)) == [], (
        "classify new run_simulation state in tools/loop_state_classification.txt"
    )
    assert sorted(set(table) - set(candidates)) == [], (
        "remove stale entries from tools/loop_state_classification.txt"
    )


def test_census_sees_known_carried_state() -> None:
    census = _census_module()
    candidates = census.census()
    for name in ("order_priority_counter", "pend_entry_priority", "strat_equity_peak"):
        assert name in candidates
    assert "state" in candidates


def test_driver_registries_match_the_classification() -> None:
    import ast

    census = _census_module()
    table = census.load_classification()
    tree = ast.parse(census.DRIVER.read_text(encoding="utf-8"))
    run = census._function_node(tree, "run_simulation")
    carry_keys: set[str] = set()
    loop_names: set[str] = set()
    for node in ast.walk(run):
        if isinstance(node, ast.FunctionDef) and node.name == "_loop_carry":
            returned = next(n for n in ast.walk(node) if isinstance(n, ast.Return))
            carry_keys = {key.value for key in returned.value.keys}
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_LOOP_BOUND_CARRIED"
        ):
            loop_names = {elt.value for elt in node.value.elts}
    expected_carry = {name for name, (category, _) in table.items() if category == "carried"}
    expected_loop = {name for name, (category, _) in table.items() if category == "loop_carried"}
    assert carry_keys == expected_carry, "run tools/sync_loop_carry.py"
    assert loop_names == expected_loop, "run tools/sync_loop_carry.py"
