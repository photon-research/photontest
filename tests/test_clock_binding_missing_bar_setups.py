"""A Data item on its own clock must not change a daily strategy's trades, also on data with missing bars.

RealTest evaluates a symbol only on its bars, so a setup or a NextOpen exit rule on a row where the symbol has no bar
decides nothing (docs/PHOTONTEST_AND_REALTEST.md, P7-L M2). [PY] applied that rule only to a strategy without a clock
plan (compiler.py for setups; driver.py and core/kernel.py for open exits). Any clock binding (a Data item with its own
bar size, an Extern(~...) Library item) gives every strategy of a daily run the daily grid's own plan, so a setup true
without a bar (a constant) ordered at the next bar (a late lister one bar early, a symbol after each missing bar), and an
exit rule reading a runtime value (RTNumber) exited after a missing bar. The Rust core keeps the rule, so the cores
traded differently (found 2026-12-14: Rust 58 trades, Python 65), even when no rule read the Data item. The BarNum
and calendar setups were never affected (their reads are already false without a bar); they guard the fix.
"""
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.rust_core_codex_g7_cases import final_equity, key
from tests.test_rust_core_clock_gaps import OPTIONS, _frame

pytest.importorskip("photon_rust_core")

BINDINGS = {"data": {"data_definitions": {"DayClose": {"expression": "C", "bar_size": "1d"}}},
            "extern": {"library": {"DayC": "Extern(~Daily, C)"}}}
AVAILABILITY = {"available": {"use_available_bars": True},
                "strict": {"use_available_bars": False, "rt_execution_warmup": False}}


def _trades(core, setup, exit_rule, options):
    strategy = AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule=exit_rule, qty_type="percent",
                                quantity=.1, max_positions=3)
    row = run_backtest([strategy], _frame(), 1e5, {**OPTIONS, **options, "core": core})
    return row.get("core_path"), sorted(map(key, row["trades"])), final_equity(row)


@pytest.mark.parametrize("availability", list(AVAILABILITY))
@pytest.mark.parametrize("binding", ["data", "extern"])
@pytest.mark.parametrize("setup,exit_rule", [("1", "BarsHeld >= 1"), ("1", "C / O > 1.0055"),
                                             ("BarNum % 3 == 0", "BarsHeld >= 2"),
                                             ("DayOfWeek != 3", "C / O > 1.0055")])
def test_a_setup_without_a_bar_orders_nothing_beside_a_clock_binding(availability, binding, setup, exit_rule):
    options = {**AVAILABILITY[availability], **BINDINGS[binding]}
    python = _trades("python", setup, exit_rule, options)
    # the binding is never read: the trades are those of the same book without it, on both cores
    assert python[1:] == _trades("python", setup, exit_rule, AVAILABILITY[availability])[1:]
    assert _trades("rust_only", setup, exit_rule, options) == ("rust",) + python[1:]


@pytest.mark.parametrize("bar_core", ["auto", "off"])
@pytest.mark.parametrize("availability", list(AVAILABILITY))
@pytest.mark.parametrize("binding", ["data", "extern"])
def test_an_exit_rule_without_a_bar_decides_nothing_beside_a_clock_binding(bar_core, availability, binding):
    # The exit twin (driver.py open exits, core/kernel.py): a NextOpen exit rule that reads a runtime value is true
    # on rows where the held symbol has no bar; there it is no exit decision (Python 176 trades with the binding,
    # 166 without it and on Rust). Static exit rules are already false without a bar.
    options = {**AVAILABILITY[availability], "bar_core": bar_core}
    python = _trades("python", "C > 0", "RTNumber % 5 == 3", {**options, **BINDINGS[binding]})
    assert python[1:] == _trades("python", "C > 0", "RTNumber % 5 == 3", options)[1:]
    assert _trades("rust_only", "C > 0", "RTNumber % 5 == 3", {**options, **BINDINGS[binding]}) == ("rust",) + python[1:]
