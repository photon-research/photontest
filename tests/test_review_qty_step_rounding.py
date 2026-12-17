"""Exact decimal quantity steps and dependency-aware engine Numba caches."""

from __future__ import annotations

import ast
import os
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy

ROOT = Path(__file__).resolve().parents[1]

# (quantity, step): exact multiples whose float quotient floors one step short, small and large
EXACT = [(0.3, 0.1), (0.7, 0.1), (0.043, 0.001), (0.00013, 1e-5), (3e-08, 1e-8),
         (1000000.2, 0.1), (1000000.7, 0.1)]


@pytest.mark.parametrize("quantity,step", EXACT)
def test_round_to_step_keeps_exact_multiples(quantity, step) -> None:
    from photontest.step_rounding import round_to_step

    assert round_to_step(quantity, step) == quantity
    assert round_to_step(quantity, step, True) == quantity


def test_round_to_step_crypto_lot_grid() -> None:
    # every multiple of the common crypto steps, small and large counts, floors to itself
    from photontest.step_rounding import round_to_step

    for step in (0.1, 0.01, 0.001, 1e-5, 1e-8):
        for k in list(range(1, 5_000)) + list(range(10_000_000, 10_005_000)):
            quantity = float(Decimal(k) * Decimal(str(step)))
            assert round_to_step(quantity, step) == quantity, (step, k)
            assert round_to_step(round_to_step(quantity, step), step) == quantity, (step, k)


def test_round_to_step_still_rounds_off_step_values() -> None:
    from photontest.step_rounding import round_to_step

    assert round_to_step(0.35, 0.1) == 0.3
    assert round_to_step(0.31, 0.1, True) == 0.4
    assert round_to_step(0.2999999, 0.1) == 0.2
    assert round_to_step(1000000.25, 0.1) == 1000000.2
    assert np.isnan(round_to_step(float("nan"), 0.1))
    assert round_to_step(float("inf"), 0.1) == float("inf")


def test_target_planner_keeps_exact_multiples() -> None:
    from photontest.engine.core.target_plan import round_delta, toward_zero
    from photontest.engine.target_execution import scaled_target_increase
    from photontest.target_planning import _round_delta

    for target, lot in ((0.3, 0.1), (0.043, 0.001), (1000000.2, 0.1)):
        assert _round_delta(0.0, target, lot) == pytest.approx(target, rel=1e-15)
        assert round_delta(0.0, target, lot) == pytest.approx(target, rel=1e-15)
        assert toward_zero(-target, lot) == pytest.approx(-target, rel=1e-15)
    assert scaled_target_increase(0.0, 2000000.4, 0.5, 0.1) == pytest.approx(1000000.2, rel=1e-15)
    assert scaled_target_increase(0.0, 0.086, 0.5, 0.001) == pytest.approx(0.043, rel=1e-15)


def _force(monkeypatch, bar_core: str) -> list:
    real = run_module.run_simulation
    states: list = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        states.append(state)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    return states


def _entry_shares(monkeypatch, bar_core, *, price=100.0, capital=1e6, options=None, **strategy):
    days = pd.bdate_range("2025-01-06", periods=5)
    frame = pd.DataFrame([{"date": day, "symbol": "AAA", "O": price, "H": price, "L": price,
                           "C": price, "V": 1e12} for day in days]).set_index(["date", "symbol"])
    fields = {"name": "q", "symbols": ["AAA"], "side": "long", "entry_setup": "True",
              "exit_rule": "False", "max_positions": 1, **strategy}
    states = _force(monkeypatch, bar_core)
    result = run_module.run_backtest(AdvancedStrategy(**fields), frame, capital,
                                     {"liquidate_on_end": True, **(options or {})})
    assert [st.core_path for st in states] == (["core"] if bar_core == "auto" else [None])
    return [tr["shares"] for tr in result["trades"]]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("qty_type,quantity,price,step,expected", [
    ("shares", 0.3, 100.0, 0.1, 0.3),
    ("percent", 0.3, 100.0, 0.1, 3000000.0),
    ("money", 30.0, 100.0, 0.1, 0.3),
    ("money", 43.0, 1000.0, 0.001, 0.043),  # BTC-style lot
    ("money", 100000020.0, 100.0, 0.1, 1000000.2),  # large quantity
])
def test_entry_size_keeps_exact_step_multiple(bar_core, monkeypatch, qty_type, quantity, price, step,
                                              expected) -> None:
    shares = _entry_shares(monkeypatch, bar_core, price=price, capital=1e9, qty_type=qty_type,
                           quantity=quantity, options={"qty_round_step": step})
    assert shares == [pytest.approx(expected, rel=1e-12)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_ceil_mode_does_not_add_a_step_to_an_exact_multiple(bar_core, monkeypatch) -> None:
    # 0.56 / 0.01 is 56.00000000000001: ceil made it 0.57
    shares = _entry_shares(monkeypatch, bar_core, qty_type="shares", quantity=0.56,
                           options={"qty_round_step": 0.01, "qty_round_mode": "ceil"})
    assert shares == [pytest.approx(0.56, rel=1e-12)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_qty_final_keeps_exact_step_multiple(bar_core, monkeypatch) -> None:
    shares = _entry_shares(monkeypatch, bar_core, qty_type="shares", quantity=1.0, qty_final="0.3",
                           options={"qty_round_step": 0.1})
    assert shares == [pytest.approx(0.3, rel=1e-12)]


# Allocator / exits / other engine Numba caches ------------------------------------------------

def _engine_stamps():
    from photontest.engine import numba_cache

    return numba_cache.ENGINE_CACHES


def test_every_cached_engine_module_has_a_stamp() -> None:
    # compiler.py's and strategy_clock.py's cached functions call nothing outside their own file
    engine = ROOT / "photontest" / "engine"
    cached = {p.name for p in engine.glob("*.py") if "cache=True" in p.read_text(encoding="utf-8")}
    cached -= {"compiler.py", "strategy_clock.py"}
    assert cached <= set(_engine_stamps()), sorted(cached - set(_engine_stamps()))


# Imported by stamped modules but only read by Python code (driver_accounting sums with
# target_planning.compensated_sum outside its compiled function).
_PYTHON_ONLY = {"photontest/expr_ast.py", "photontest/dsl_field_contract.py",
                "photontest/engine/strategy_clock.py", "photontest/target_planning.py"}


def _module_imports(rel: str) -> set[str]:
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    package = rel.rsplit("/", 1)[0].replace("/", ".")
    found = set()
    for node in tree.body:  # module-level imports only; function-level ones run in Python
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parts = package.split(".")
                module = ".".join(parts[: len(parts) - node.level + 1] + ([module] if module else []))
            targets = [module] if node.module else [f"{module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            targets = [a.name for a in node.names]
        else:
            continue
        for target in targets:
            path = target.replace(".", "/") + ".py"
            if target.startswith("photontest") and (ROOT / path).is_file():
                found.add(path)
    return found


@pytest.mark.parametrize("module", ["allocator.py", "exits.py", "static_percent_sizing.py",
                                    "driver_accounting.py"])
def test_engine_stamp_covers_every_module_compiled_in(module) -> None:
    # The stamp's sources must hold the module and, transitively, every module it imports
    # whose code or constants Numba compiles in.
    sources = {os.path.normpath(f"photontest/engine/{name}") for name in _engine_stamps()[module]}
    assert f"photontest/engine/{module}" in sources
    missing = set()
    for rel in sorted(sources):
        for path in _module_imports(rel):
            if path not in sources and path not in _PYTHON_ONLY:
                missing.add(f"{rel} imports {path}")
    assert not missing, sorted(missing)


@pytest.mark.parametrize("module,edited", [
    ("allocator.py", "codes.py"), ("allocator.py", "target_execution.py"), ("allocator.py", "types.py"),
    ("exits.py", "codes.py"), ("exits.py", "../expr_eval.py"),
    ("static_percent_sizing.py", "target_execution.py"),
])
def test_engine_cache_dropped_when_compiled_in_module_changes(module, edited, monkeypatch, tmp_path) -> None:
    from numba import config
    from numba.core.caching import _CacheLocator

    from photontest.engine import numba_cache

    engine = ROOT / "photontest" / "engine"
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    cache_dir = tmp_path / _CacheLocator.get_suitable_cache_subpath(str(engine / module))
    numba_cache.drop_stale_engine_caches()
    stem = module[:-3]
    stale = cache_dir / f"{stem}.some_fn-10.py312.nbi"
    stale.write_text("compiled before the edit")
    other = cache_dir / "unrelated.some_fn-10.py312.nbi"
    other.write_text("not this module's")
    numba_cache.drop_stale_engine_caches()
    assert stale.exists()  # nothing changed: the cache stays
    target = (engine / edited).resolve()
    original_stat = Path.stat

    def edited_stat(path, *args, **kwargs):
        value = original_stat(path, *args, **kwargs)
        if path == target:
            return SimpleNamespace(st_mtime_ns=value.st_mtime_ns + 1, st_size=value.st_size)
        return value

    monkeypatch.setattr(Path, "stat", edited_stat)
    numba_cache.drop_stale_engine_caches()
    assert not stale.exists()
    assert other.exists()


@pytest.mark.parametrize("cap,step", [
    (np.nextafter(0.3, 0.0), 0.1),
    (1000000.1999999, 0.1),
    (999999999999.75, 1.0),
])
def test_target_rounding_never_exceeds_a_cap(cap, step):
    from photontest.engine.core.target_plan import toward_zero
    from photontest.target_planning import _round_delta

    expected = float((Decimal(str(cap)) // Decimal(str(step))) * Decimal(str(step)))
    assert _round_delta(0.0, cap, step) == expected
    assert toward_zero(cap, step) == expected


def test_target_rounding_returns_the_decimal_multiple():
    from photontest.engine.core.target_plan import toward_zero
    from photontest.target_planning import _round_delta

    assert _round_delta(0.0, 0.3, 0.1) == 0.3
    assert toward_zero(0.3, 0.1) == 0.3


@pytest.mark.parametrize("compiled", [False, True])
def test_round_to_step_matches_decimal_at_boundaries(compiled):
    from decimal import ROUND_CEILING, ROUND_FLOOR
    from numba import njit
    from photontest.step_rounding import round_to_step

    quantize = njit(round_to_step) if compiled else round_to_step
    for step in (1.0, 0.1, 0.05, 0.07, 0.001, 0.00013, 1e-8):
        decimal_step = Decimal(str(step))
        for count in (1, 3, 7, 43, 56, 999, 10000002, 1000000000000):
            exact = float(Decimal(count) * decimal_step)
            for value in (np.nextafter(exact, 0.0), exact, np.nextafter(exact, np.inf)):
                for up, rounding in ((False, ROUND_FLOOR), (True, ROUND_CEILING)):
                    units = (Decimal(str(value)) / decimal_step).to_integral_value(rounding=rounding)
                    expected = float(units * decimal_step)
                    actual = quantize(value, step, up)
                    assert actual == expected, (value, step, up, actual, expected)
                    assert actual >= value if up else actual <= value


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mode", ["floor", "ceil", "round"])
def test_cash_cap_is_never_rounded_up(bar_core, mode, monkeypatch):
    shares = _entry_shares(
        monkeypatch, bar_core, price=1.0, capital=np.nextafter(0.3, 0.0),
        qty_type="shares", quantity=1.0,
        options={"qty_round_step": 0.1, "qty_round_mode": mode},
    )
    assert shares == [0.2]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_rounding_preserves_minimum_quantity(bar_core, monkeypatch):
    shares = _entry_shares(
        monkeypatch, bar_core, qty_type="shares", quantity=0.3,
        options={"qty_round_step": 0.1, "qty_min": 0.4},
    )
    assert shares == []


@pytest.mark.parametrize("projected,target,expected", [(0.2, 0.3, 0.1), (0.3, 0.2, -0.1)])
def test_target_adjustment_subtracts_on_the_decimal_grid(projected, target, expected):
    from photontest.engine.core.target_plan import round_delta
    from photontest.target_planning import _round_delta

    assert _round_delta(projected, target, 0.1) == expected
    assert round_delta(projected, target, 0.1) == expected


@pytest.mark.parametrize("quantity,step", [
    (15241.578750190522, 0.000123456789),
    (123456788.99999999, 0.9999999999999999),
    (10000000.989999999, 0.999999999),
])
def test_large_integer_coefficients_keep_exact_multiples(quantity, step):
    from numba import njit
    from photontest.step_rounding import round_to_step

    for quantize in (round_to_step, njit(round_to_step)):
        assert quantize(quantity, step) == quantity


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_nearest_quantity_uses_decimal_half_even(bar_core, monkeypatch):
    shares = _entry_shares(monkeypatch, bar_core, qty_type="shares", quantity=0.35,
                           options={"qty_round_step": 0.1, "qty_round_mode": "round"})
    assert shares == [0.4]


def test_scaled_reversal_keeps_the_closing_leg_and_decimal_opening():
    from numba import njit
    from photontest.engine.target_execution import scaled_target_increase

    assert scaled_target_increase(0.2, -0.3, 0.5, 0.05) == -0.25
    assert njit(scaled_target_increase)(0.2, -0.3, 0.5, 0.05) == -0.25


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("quantity,expected", [(0.25, 0.2), (0.35, 0.4), (0.3, 0.3)])
def test_nearest_step_ties_and_exact_multiples(compiled, quantity, expected):
    from numba import njit
    from photontest.step_rounding import round_to_step
    quantize = njit(round_to_step) if compiled else round_to_step
    assert quantize(quantity, 0.1, 2) == expected


@pytest.mark.parametrize("target,expected", [(0.9, 0.7), (-0.7, -0.9)])
def test_full_target_plan_keeps_an_already_rounded_delta(target, expected):
    from photontest.target_planning import (
        TargetInstrument, TargetRequest, TargetStrategyInput, plan_targets,
    )
    plan = plan_targets(TargetRequest(
        owner_id="backtest", decision_id="decimal-delta", execution_boundary="next_open",
        session_id="test", capital=1000.0,
        strategies=(TargetStrategyInput(name="s", qty_type="shares", raw_targets={"AAA": target}),),
        prices={"AAA": 1.0}, attributed_positions={("s", "AAA"): 0.2},
        instruments={"AAA": TargetInstrument(lot_size=0.1)},
    ))
    assert plan.adjustments[0].approved_delta == expected
    assert plan.orders[0].quantity == abs(expected)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("target,expected", [(0.9, 0.7), (-0.7, -0.9)])
def test_engine_target_plan_keeps_an_already_rounded_delta(bar_core, target, expected):
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation
    from tests.test_target_mode_engine import _matrices, _strategy, _external_target_quantities

    options = {"use_prev_bar_for_entries": True, "liquidate_on_end": False,
               "qty_round_step": 0.0, "qty_lot_size": 0.1, "bar_core": bar_core}
    portfolio = compile_portfolio([_strategy()], _matrices([0.2, target, target, target], [1.0]*4),
                                  options=options, initial_capital=1000.0)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    assert state.core_path == ("core" if bar_core == "auto" else None)
    assert _external_target_quantities(state)[:2] == [0.2, expected]


@pytest.mark.parametrize("target,expected", [(0.9, 0.6), (-0.7, -1.0)])
def test_working_remainder_does_not_lose_a_target_step(target, expected):
    from photontest.target_planning import (
        TargetInstrument, TargetRequest, TargetStrategyInput, plan_targets,
    )
    plan = plan_targets(TargetRequest(
        owner_id="backtest", decision_id="decimal-working", execution_boundary="next_open",
        session_id="test", capital=1000.0,
        strategies=(TargetStrategyInput(name="s", qty_type="shares", raw_targets={"AAA": target}),),
        prices={"AAA": 1.0}, attributed_positions={("s", "AAA"): 0.1},
        working_orders={("s", "AAA"): 0.2},
        instruments={"AAA": TargetInstrument(lot_size=0.1)},
    ))
    assert plan.adjustments[0].approved_delta == expected
    assert plan.orders[0].quantity == abs(expected)
