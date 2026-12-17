from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class _CallInventory(ast.NodeVisitor):
    def __init__(self) -> None:
        self.functions: list[str] = []
        self.calls: Counter[tuple[str, str]] = Counter()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append(node.name)
        self.generic_visit(node)
        self.functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in {
            "price_qualifies_limit",
            "price_qualifies_stop",
            "_price_qualifies_limit",
            "_price_qualifies_stop",
        }:
            owner = self.functions[-1] if self.functions else "<module>"
            self.calls[(owner, node.func.id)] += 1
        self.generic_visit(node)


def _inventory(relative_path: str) -> Counter[tuple[str, str]]:
    source = (ROOT / relative_path).read_text(encoding="utf-8")
    visitor = _CallInventory()
    visitor.visit(ast.parse(source))
    return visitor.calls


def test_trigger_qualification_call_sites_are_explicitly_classified() -> None:
    expected = {
        "photontest/engine/driver_entry_semantics.py": Counter(
            {
                ("_qualifies", "price_qualifies_limit"): 2,
                ("_qualifies", "price_qualifies_stop"): 2,
            }
        ),
        "photontest/engine/driver.py": Counter(
            {
                ("_eval_intrabar_exits", "_price_qualifies_limit"): 1,
                ("_eval_intrabar_exits", "_price_qualifies_stop"): 1,
                ("_eval_open_target_exits", "_price_qualifies_limit"): 1,
                ("_eval_open_target_exits", "_price_qualifies_stop"): 1,
                ("_eval_close_target_exits", "_price_qualifies_limit"): 1,
                ("_eval_close_target_exits", "_price_qualifies_stop"): 1,
            }
        ),
    }
    for path, calls in expected.items():
        assert _inventory(path) == calls

    classifications = {
        ("photontest/engine/driver_entry_semantics.py", "_qualifies"): "entry_trigger_equivalence_eligible",
        ("photontest/engine/driver.py", "_eval_intrabar_exits"): "strict_intrabar_exit_trigger",
        ("photontest/engine/driver.py", "_eval_open_target_exits"): "strict_open_exit_trigger",
        ("photontest/engine/driver.py", "_eval_close_target_exits"): "strict_close_exit_trigger",
    }
    classified_owners = {
        (path, owner)
        for path, calls in expected.items()
        for owner, _callee in calls
    }
    assert set(classifications) == classified_owners
    assert set(classifications.values()) == {
        "entry_trigger_equivalence_eligible",
        "strict_intrabar_exit_trigger",
        "strict_open_exit_trigger",
        "strict_close_exit_trigger",
    }

    engine_files = (ROOT / "photontest" / "engine").glob("*.py")
    unclassified = {
        path.relative_to(ROOT).as_posix(): calls
        for path in engine_files
        if (calls := _inventory(path.relative_to(ROOT).as_posix()))
        and path.relative_to(ROOT).as_posix() not in expected
    }
    assert unclassified == {}


def test_forced_eod_liquidation_bypasses_trigger_qualification(monkeypatch) -> None:
    import numpy as np

    from photontest.engine import driver
    from photontest.engine.compiler import compile_portfolio

    def _unexpected_trigger(*args, **kwargs):
        raise AssertionError("forced liquidation must bypass trigger qualification")

    monkeypatch.setattr(driver, "_price_qualifies_limit", _unexpected_trigger)
    monkeypatch.setattr(driver, "_price_qualifies_stop", _unexpected_trigger)

    prices = np.asarray([[10.0], [11.0], [12.0]], dtype=np.float64)
    entry = np.asarray([[True], [False], [False]])
    mats = {
        "O": prices,
        "H": prices,
        "L": prices,
        "C": prices,
        "is_in_universe": np.ones_like(entry),
        "entry": entry,
    }

    strategy = type(
        "_S",
        (),
        {
            "name": "forced_close",
            "side": "long",
            "max_positions": 1,
            "qty_type": "shares",
            "quantity": 1.0,
            "entry_setup": "entry",
            "setup_score": "1",
            "entry_limit": None,
            "entry_stop": None,
            "exit_rule": "0",
        },
    )()
    portfolio = compile_portfolio(
        [strategy], mats, options={"use_prev_bar_for_entries": False}, initial_capital=100.0
    )
    state = driver.run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"liquidate_on_end": True},
    )
    assert state.trades[0][0]["exit_kind"] == "eod"
