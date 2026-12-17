from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _call_policy(path: Path) -> Counter[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    policies: Counter[str] = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if name != "normalize_photontest_trades_from_results":
            continue
        policies[
            "explicit_selected_field"
            if any(keyword.arg == "pnl_field" for keyword in node.keywords)
            else "default_pnl"
        ] += 1
    return policies


def test_every_production_trade_normalization_caller_has_explicit_policy() -> None:
    expected = {
        "photontest/realtest_evaluation.py": Counter({"default_pnl": 1}),
    }
    for relative_path, policy in expected.items():
        assert _call_policy(ROOT / relative_path) == policy

    actual_paths = {
        path.relative_to(ROOT).as_posix()
        for root in (ROOT / "photontest", ROOT / "data")
        for path in root.rglob("*.py")
        if _call_policy(path)
    }
    assert actual_paths == set(expected)
