"""A3 (owner decision 2026-11-15): decision-time caps read equity and prices at the decision close.

A NextOpen order is decided at the close, so its exposure caps value held positions at that close and divide by
that close's equity, never the next open's marks or the costs of exits that fill at that open. Fill-time buying
power keeps executable marks. Equal on the Python loop, the compiled Python core and the Rust core.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_step_inputs import _digest, _simulate


def _frame():
    """AAA: bought on day 1; it gaps from a 100 close to a 150 open on day 3. BBB: flat; its signal is on day 2."""
    dates = pd.date_range("2025-01-06", periods=6)
    aaa_c = np.array([100.0, 100.0, 100.0, 150.0, 150.0, 150.0])
    aaa_o = np.array([100.0, 100.0, 100.0, 150.0, 150.0, 150.0])
    rows = []
    for k, d in enumerate(dates):
        rows.append(dict(date=d, symbol="AAA", O=aaa_o[k], H=max(aaa_o[k], aaa_c[k]) + 1, L=min(aaa_o[k], aaa_c[k]) - 1,
                         C=aaa_c[k], V=1e6, sig=k == 0))
        rows.append(dict(date=d, symbol="BBB", O=50.0, H=51.0, L=49.0, C=50.0, V=1e6, sig=k == 2))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _strategies():
    hold = AdvancedStrategy(name="Hold", side="long", qty_type="percent", quantity=0.2, max_positions=1,
                            symbols=["AAA"], entry_setup="sig", exit_rule="0")
    buy = AdvancedStrategy(name="Buy", side="long", qty_type="percent", quantity=0.1, max_positions=1,
                           symbols=["BBB"], entry_setup="sig", exit_rule="0")
    return [hold, buy]


# Decided at the day-2 close (AAA at 100: 20 % held + 10 % = 30 % <= 32 %); the old open valuation saw AAA at 150 on
# the fill day (30 % of a larger account, plus 10 % = about 37 % > 32 %) and refused it.
OPTIONS = {"use_prev_bar_for_entries": True, "max_gross_exposure": 0.32, "exposure_mode": "weight",
           "liquidate_on_end": True, "selector_mode": "realtest"}


def _buy_trades(result):
    rows = result if isinstance(result, list) else [result]
    return [t for r in rows if r.get("strategy_name") == "Buy" for t in r.get("trades") or []]


def test_python_loop_and_compiled_core_value_caps_at_the_decision_close():
    loop_result, loop, _ = _simulate(_strategies(), _frame(), {**OPTIONS, "bar_core": "off"})
    core_result, core, _ = _simulate(_strategies(), _frame(), {**OPTIONS, "bar_core": "auto"})
    assert core.core_path == "core"
    assert _digest(core) == _digest(loop)
    assert len(_buy_trades(loop_result)) == 1


def test_rust_values_caps_at_the_decision_close():
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    reference = run_backtest(_strategies(), _frame(), 100000.0, {**OPTIONS, "core": "python", "bar_core": "off"})
    result = run_backtest(_strategies(), _frame(), 100000.0, {**OPTIONS, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    assert len(_buy_trades(result)) == 1


# Buying power is a fill-time check: it keeps the open marks. AAA (100 shares) gaps from 100 to 150, so the open account
# is 15,000 and 2x leverage leaves 30,000 - 15,000 = 15,000 for BBB: 300 shares at 50, not the 400 that AAA's 10,000
# decision-close value would leave room for.
LEVERAGE = {"use_prev_bar_for_entries": True, "enable_leverage": True, "max_leverage": 2.0, "liquidate_on_end": True,
            "selector_mode": "realtest"}


def _leverage_strategies():
    hold = AdvancedStrategy(name="Hold", side="long", qty_type="shares", quantity=100.0, max_positions=1,
                            symbols=["AAA"], entry_setup="sig", exit_rule="0")
    buy = AdvancedStrategy(name="Buy", side="long", qty_type="shares", quantity=1000.0, max_positions=1,
                           symbols=["BBB"], entry_setup="sig", exit_rule="0")
    return [hold, buy]


def _buy_shares(result):
    return [t.get("shares", t.get("qty")) for t in _buy_trades(result)]


def test_buying_power_keeps_the_open_marks_on_every_engine():
    loop_result, loop, _ = _simulate(_leverage_strategies(), _frame(), {**LEVERAGE, "bar_core": "off"})
    _, core, _ = _simulate(_leverage_strategies(), _frame(), {**LEVERAGE, "bar_core": "auto"})
    assert core.core_path == "core"
    assert _digest(core) == _digest(loop)
    reference = run_backtest(_leverage_strategies(), _frame(), 10000.0, {**LEVERAGE, "core": "python", "bar_core": "off"})
    assert [abs(s) for s in _buy_shares(reference)] == [pytest.approx(300.0)]
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    result = run_backtest(_leverage_strategies(), _frame(), 10000.0, {**LEVERAGE, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()


def _split_frame():
    """AAA splits 2:1 at day 3 on raw prices (100 -> 50); BBB's signal is on day 2."""
    frame = _frame().copy()
    aaa = frame.index.get_level_values("symbol") == "AAA"
    day3 = frame.index.get_level_values("date") >= frame.index.get_level_values("date").unique()[3]
    for col in ("O", "H", "L", "C"):
        frame.loc[aaa, col] = 100.0 + (frame.loc[aaa, col] - frame.loc[aaa, "C"])  # flat 100 before the split
        frame.loc[aaa & day3, col] = frame.loc[aaa & day3, col] / 2.0
    frame["split_ratio"] = 1.0
    frame.loc[aaa & (frame.index.get_level_values("date") == frame.index.get_level_values("date").unique()[3]),
              "split_ratio"] = 2.0
    return frame


SPLIT = {**OPTIONS, "corporate_action_policy": "separate_actions"}


def test_a_split_reprices_the_decision_close_in_the_new_share_units():
    """200 AAA at a raw 100 close become 400 at the split open: 20,000 (20 %), not 40,000, so BBB's 10 % fits 32 %."""
    loop_result, loop, _ = _simulate(_strategies(), _split_frame(), {**SPLIT, "bar_core": "off"})
    _, core, _ = _simulate(_strategies(), _split_frame(), {**SPLIT, "bar_core": "auto"})
    assert core.core_path == "core"
    assert _digest(core) == _digest(loop)
    assert len(_buy_trades(loop_result)) == 1
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    reference = run_backtest(_strategies(), _split_frame(), 100000.0, {**SPLIT, "core": "python", "bar_core": "off"})
    result = run_backtest(_strategies(), _split_frame(), 100000.0, {**SPLIT, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()


# 8a finding 2: a formula StatsGroup cap (and a MaxNewPos formula) is decided on the book at the decision close, its
# cash too. A (10 AAA bought at 100: cash 9,000 of 10,000) sells at the next open of 150 (cash 10,500); B decides at
# the same close under a cap that reads the account's cash. At that close the cash is 9,000, so the cap is 0.
def _cash_cap_frame():
    dates = pd.date_range("2025-01-06", periods=6, freq="B")
    aaa = [100.0, 100.0, 100.0, 150.0, 150.0, 150.0]
    rows = []
    for k, d in enumerate(dates):
        rows.append(dict(date=d, symbol="AAA", O=aaa[k], H=aaa[k] + 1, L=aaa[k] - 1, C=aaa[k], V=1e6))
        rows.append(dict(date=d, symbol="BBB", O=50.0, H=51.0, L=49.0, C=50.0, V=1e6))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _cash_cap_run(cap, options):
    a = AdvancedStrategy(name="A", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["AAA"],
                         entry_setup="BarNum == 1", exit_rule="BarNum == 3")
    b = AdvancedStrategy(name="B", side="long", qty_type="shares", quantity=10, max_positions=1, symbols=["BBB"],
                         entry_setup="BarNum == 3", exit_rule="0")
    groups = {"g": {"strategies": ["B"], cap: "IIF(Extern(@Combined, Cash) > 10200, 1, 0)"}}
    return run_backtest([a, b], _cash_cap_frame(), 10_000.0,
                        {"liquidate_on_end": True, "selector_mode": "realtest", "allocator_mode": "realtest",
                         "stats_groups": groups, **options})


@pytest.mark.parametrize("cap", ["max_positions", "max_new_positions"])
@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_a_formula_group_cap_reads_the_cash_at_the_decision_close(cap, bar_core):
    result = _cash_cap_run(cap, {"bar_core": bar_core})
    rows = {row["strategy_name"]: row for row in result}
    assert [t["entry_price"] for t in rows["A"]["trades"]] == [100.0]
    assert rows["A"]["trades"][0]["exit_price"] == 150.0
    assert rows["B"]["trades"] == []


@pytest.mark.parametrize("cap", ["max_positions", "max_new_positions"])
def test_rust_reads_the_cash_at_the_decision_close_in_a_formula_group_cap(cap):
    # The Rust core read the live cash after the open's exits (MaxNewPos bought B); it now reads the close book's.
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    reference = _cash_cap_run(cap, {"core": "python", "bar_core": "off"})
    result = _cash_cap_run(cap, {"core": "rust"})
    assert all(row["core_path"] == "rust" for row in result), result[-1].get("core_fallback")
    assert {row["strategy_name"]: row for row in result}["B"]["trades"] == []
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    for left, right in zip(reference, result):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])
