"""WS1.1 / Invariant I1: money-path fallbacks are counted + surfaced, never invisible."""
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.fallbacks import (
    FallbackCounter, fallback_summary, is_money_path_fallback, money_path_fallbacks,
)


def _df(d: int = 8) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=d, freq="D")
    rows = [(dt, "AAA", c - 0.1, c + 0.4, c - 0.4, c, 1000.0)
            for dt, c in ((d_, 10.0 + i) for i, d_ in enumerate(dates))]
    return (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"]).sort_index())


def test_fallback_counter_tallies_by_handler_and_action():
    c = FallbackCounter()
    c.record({"handler": "quantity_expr", "fallback_action": "fallback_to_zero"})
    c.record({"handler": "quantity_expr", "fallback_action": "fallback_to_zero"})
    c.record({"handler": "exit_price", "fallback_action": "suppress_exit"})
    assert c.counts == {("quantity_expr", "fallback_to_zero"): 2,
                        ("exit_price", "suppress_exit"): 1}
    assert c.total == 3
    summary = fallback_summary([
        {"handler": "quantity_expr", "fallback_action": "fallback_to_zero"},
    ])
    assert summary == {"quantity_expr/fallback_to_zero": 1}


def test_perf_advisory_is_not_a_money_path_fallback():
    # The native-promotion perf hint (run.py:932) and a 'performance'-stage event
    # must NOT be classified as money-path fallbacks; real fallbacks must be.
    perf = {"stage": "performance", "handler": "ta_large_universe",
            "fallback_action": "native_promotion_recommended"}
    real = {"stage": "runtime", "handler": "quantity_expr",
            "fallback_action": "fallback_to_zero"}
    assert not is_money_path_fallback(perf)
    assert is_money_path_fallback(real)
    kept = money_path_fallbacks([perf, real])
    assert kept == [real]
    assert fallback_summary([perf, real]) == {"quantity_expr/fallback_to_zero": 1}


def test_clean_run_surfaces_empty_fallback_keys():
    # A clean strategy must STILL expose the keys (empty), so callers can assert on them.
    strat = AdvancedStrategy(name="clean", side="long", entry_setup="C > C[1]",
                             exit_rule="bars_held >= 2", max_positions=1,
                             qty_type="percent", quantity=1.0)
    res = run_backtest([strat], _df(), initial_capital=100000.0)
    result = res[0] if isinstance(res, list) else res
    assert result["fallback_counts"] == {}
    assert result["fallback_events"] == []
    # warning_events still exists (mirror of build_warning_details), separate channel.
    assert result["warning_events"] == result.get("build_warning_details", [])


def test_nonfinite_quantity_expr_is_counted_not_invisible():
    # "pow(equity-equity-1, 0.5)" forces the dynamic runtime AST path -> NaN quantity -> counted
    # fallback (x/0 is 0, divide_values).
    strat = AdvancedStrategy(name="bad_qty", side="long", entry_setup="C > C[1]",
                             exit_rule="bars_held >= 2", max_positions=1,
                             qty_type="percent", quantity_expr="pow(equity - equity - 1, 0.5)")
    res = run_backtest([strat], _df(), initial_capital=100000.0)
    result = res[0] if isinstance(res, list) else res
    assert result["fallback_events"], "non-finite quantity must surface as a fallback event"
    assert sum(result["fallback_counts"].values()) >= 1
    # And the fallback must be a real money-path action, not a perf advisory.
    assert all(ev.get("fallback_action") != "native_promotion_recommended"
               for ev in result["fallback_events"])
