"""P3-b7 (row 30): MaxNewPos formula forms on the Rust core.

1. Several MaxNewPos formulas on one strategy: a strategy that is the first member of two StatsGroups with a formula
   each (its own one-member cap and a shared budget). [PY] keeps one rule per group (compiler.py max_new_rules), each
   evaluated for its first member and checked against its own group's count. Rust (``core="rust_only"``) == Python
   loop, bar-exact; the fixture's occupancy differs per group, so each cap binds (the run differs from either cap
   alone).
2. A MaxNewPos formula reading the caller's own position memory (BarsSinceEntry, BarsSinceExit) is refused on Rust.
   The core evaluates the formula once per bar at its best-scored candidate's symbol, [PY] at symbol 0 (driver.py
   j_=0), and the Python loop cannot run these names at all. The RealTest guide gives capacity formulas no symbol
   context ("formulas that don't have a specific symbol context, e.g. MaxPositions, MaxExposure", realtest_guide.txt
   13128; MaxNewPos 16904-16919), so which symbol RealTest reads is NATIVE-PENDING: refused until a native probe.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

CAPITAL = 100_000.0
OWN = {"strategies": ["A"], "max_new_positions": "Max(0, 2 - S.Positions)"}
SHARED = {"strategies": ["A", "B"], "max_new_positions": "Max(0, 4 - Combined(PositionSum(1)))"}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _frame(n=40, symbols=("AAA", "BBB", "CCC", "DDD"), seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    frames = []
    for symbol in symbols:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        frames.append(pd.DataFrame(dict(O=c, H=c * 1.01, L=c * 0.99, C=c, V=1e6),
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


def _strategies():
    return [AdvancedStrategy(name="A", side="long", qty_type="shares", quantity=10, max_positions=3,
                             entry_setup="BarNum % 3 == 1", exit_rule="BarsHeld >= 4"),
            AdvancedStrategy(name="B", side="long", qty_type="shares", quantity=10, max_positions=3,
                             entry_setup="BarNum % 2 == 0", exit_rule="BarsHeld >= 3")]


def _options(groups, core_name):
    return {"liquidate_on_end": True, "selector_mode": "realtest", "allocator_mode": "realtest",
            "stats_groups": groups, "core": core_name, "bar_core": "off"}


def _run(groups, core_name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _rows(run_module.run_backtest(_strategies(), _frame(), CAPITAL, _options(groups, core_name)))


def _entries(rows, name):
    return [(t["entry_date"], t["symbol"]) for row in rows if row["strategy_name"] == name
            for t in row.get("trades") or []]


def _parity(groups):
    loop = _run(groups, "python")
    rust = _run(groups, "rust_only")
    assert all(row["core_path"] == "rust" for row in rust), rust[-1].get("core_fallback")
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, f"rust != Python loop:\n{report.text()}"
    assert _entries(loop, "A") and _entries(loop, "B"), "the fixture made no trades"
    return loop


def test_two_maxnewpos_formulas_on_one_strategy():
    both = _parity({"own": OWN, "shared": SHARED})
    # each group's cap binds against its own count: the run differs from either cap alone
    for groups in ({"own": OWN}, {"shared": SHARED}):
        assert _entries(both, "A") != _entries(_run(groups, "python"), "A")


@pytest.mark.parametrize("groups", [{"own": OWN}, {"shared": SHARED}], ids=["own", "shared"])
def test_one_maxnewpos_formula_control(groups):
    _parity(groups)


@pytest.mark.parametrize("second", [False, True], ids=["first_field", "second_field"])
@pytest.mark.parametrize("name", ["BarsSinceEntry", "BarsSinceExit"])
def test_maxnewpos_reading_the_callers_position_memory_is_refused(name, second):
    # NATIVE-PENDING: the guide gives capacity formulas no symbol context (realtest_guide.txt 13128). With
    # ``second`` the read sits in A's second formula field (max_new_positions_2).
    from photontest.engine.rust.dispatch import RustFallbackRefused
    read = {"strategies": ["A"], "max_new_positions": f"IIF({name} > 2, 1, 2)"}
    groups = {"own": OWN, "read": read} if second else {"read": read}
    with pytest.raises(RustFallbackRefused, match="MaxNewPos formula reading the caller's position"):
        _run(groups, "rust_only")
