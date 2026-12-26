"""StdDev of a formula or item on a strategy's own slower clock ([PY] clock preparation: expr_eval.eval_row over the
clock's bars, available bars, float64), the ``DayVol: StdDev(ROC(C, 1), 20)`` of a Daily strategy on an hourly test."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.expr_parser import parse_expression
from photontest.tf_resolve import evaluate_tf_expressions
from tests.test_rust_core_stddev_series import AVAILABILITY, RT, panel, parity, trades_by_strategy


def _strategies(clock, vol, **both):
    common = dict(qty_type="percent", quantity=0.2, max_positions=2, decision_timeframe=clock, entry_time="next_open",
                  exit_time="next_open", **both)
    return [AdvancedStrategy(name="Calm", side="long", entry_setup=f"{vol} < {vol}[1] and C > C[1]",
                             exit_rule="BarsHeld >= 2", setup_score=f"0 - {vol}", **common),
            AdvancedStrategy(name="Wild", side="short", entry_setup=f"{vol} > {vol}[1]", exit_rule=f"{vol} < {vol}[1]",
                             setup_score=vol, **common)]


@pytest.mark.parametrize("availability", AVAILABILITY)
@pytest.mark.parametrize("clock,text", [
    ("1d", "StdDev(ROC(C, 1), 5)"), ("1d", "StdDev(C - O, 4)"), ("1d", "StdDev(Ret, 5)"), ("1d", "StdDev(Ret[1] * Ret, 3)"),
    ("4h", "StdDev(ROC(C, 1), 8)"), ("4h", "StdDev(Log(EMA(C, 3) / EMA(C, 7)), 6)")])
def test_a_data_item_on_the_strategy_clock(clock, text, availability):
    definitions = {"Ret": {"expression": "C / C[1] - 1", "bar_size": clock},
                   "Vol": {"expression": text, "bar_size": clock}}
    rows = parity(_strategies(clock, "Vol"), panel("1h", rows=24 * 24),
                  {**RT, **availability, "timeframe": "1h", "market": "crypto", "data_definitions": definitions})
    counts = trades_by_strategy(rows)
    assert counts.get("Calm") and counts.get("Wild"), counts


@pytest.mark.parametrize("clock", ["1d", "4h"])
@pytest.mark.parametrize("form", ["field", "library"])
def test_a_field_and_a_library_item_on_the_strategy_clock(clock, form):
    vol = "StdDev(C / C[1] - 1, 5)"
    options = {**RT, "timeframe": "1h", "market": "crypto"}
    if form == "library":
        options["library"] = {"Ret": "C / C[1] - 1", "Vol": "StdDev(Ret, 5)"}
    strategies = [AdvancedStrategy(name="Calm", side="long", entry_setup=f"{'Vol' if form == 'library' else vol} < 0.05",
                                   exit_rule="BarsHeld >= 2", setup_score="Vol" if form == "library" else vol,
                                   qty_type="percent", quantity=0.2, max_positions=2, decision_timeframe=clock,
                                   entry_time="next_open", exit_time="next_open")]
    assert trades_by_strategy(parity(strategies, panel("1h", rows=24 * 24), options)).get("Calm")


def test_python_reads_a_lagged_formula_over_a_compact_clock_column():
    # The clock evaluator keeps the script's symbol number as a compact column (strategy_clock.ClockRows); a StdDev whose
    # source reads it stopped with "'ClockRows' object has no attribute 'ndim'".
    dates = pd.date_range("2024-01-02", periods=8, freq="h")
    close = np.arange(10., 18.)
    frame = pd.DataFrame({"O": close, "H": close, "L": close, "C": close, "V": 1000.},
                         index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    values = evaluate_tf_expressions(frame, {"vol": parse_expression("StdDev((C * __rts_symbol)[1] + __rts_symbol, 4)")},
                                     ["AAA"], dtype="float64", strict=True)
    expected = (pd.Series(close).shift(1) + 1).rolling(4, min_periods=2).std(ddof=0)
    np.testing.assert_allclose(values["vol"][:, 0], expected)
