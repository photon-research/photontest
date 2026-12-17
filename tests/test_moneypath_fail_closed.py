"""WS1.1.b / Invariant I1: V3 money-path eval failures fail closed under strict_exceptions.

test_strict_* and test_nonstrict_* are CHARACTERIZATION LOCKS of already-landed
behavior (driver.py:545-552 + test_engine_runtime_warning_surfacing_photon.py:73-82).
They are green from the first run by design; their job is regression protection.
test_nonfloat_coercion_error_propagates is the real red->green for THIS task.
"""
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest


def _df(d: int = 8) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=d, freq="D")
    rows = [(dt, "AAA", c - 0.1, c + 0.4, c - 0.4, c, 1000.0)
            for dt, c in ((d_, 10.0 + i) for i, d_ in enumerate(dates))]
    return (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"]).sort_index())


def test_strict_exceptions_raises_on_nonfinite_quantity():  # characterization lock (already green)
    strat = AdvancedStrategy(name="bad_qty", side="long", entry_setup="C > C[1]",
                             exit_rule="bars_held >= 2", max_positions=1,
                             qty_type="percent", quantity_expr="pow(equity - equity - 1, 0.5)")  # NaN; x/0 is 0
    with pytest.raises(RuntimeError):
        run_backtest([strat], _df(), initial_capital=100000.0,
                     options={"strict_exceptions": True})


def test_nonstrict_nonfinite_quantity_is_surfaced_not_silent():  # characterization lock (already green)
    strat = AdvancedStrategy(name="bad_qty", side="long", entry_setup="C > C[1]",
                             exit_rule="bars_held >= 2", max_positions=1,
                             qty_type="percent", quantity_expr="pow(equity - equity - 1, 0.5)")  # NaN; x/0 is 0
    res = run_backtest([strat], _df(), initial_capital=100000.0)
    result = res[0] if isinstance(res, list) else res
    assert result["build_warning_details"], "must surface, not swallow"


class _ExplodingFloat:
    """A value that float() turns into a non-coercion error (KeyError), simulating
    a genuine upstream bug that must not be swallowed by the coercion catch."""
    def __float__(self):
        raise KeyError("genuine non-coercion bug during option coercion")


def test_nonfloat_coercion_error_propagates_not_swallowed():
    # NOTE: the plan first proposed `slippage_bps`, but validate_photon_options
    # (options.py:413 -> _as_nonneg_bps) pre-coerces `slippage_bps` and would
    # swallow the KeyError *before* it reaches the driver helper. `slippage_model_bps`
    # is NOT pre-coerced by validation, so the _ExplodingFloat survives validation
    # untouched and reaches _coerce_runtime_float_option (driver.py:1470). This is
    # exactly the case the plan's note anticipates ("pick another option keyed
    # through _coerce_runtime_float_option that survives validation").
    strat = AdvancedStrategy(name="ok", side="long", entry_setup="C > C[1]",
                             exit_rule="bars_held >= 2", max_positions=1,
                             qty_type="percent", quantity=1.0)
    with pytest.raises(KeyError, match="genuine non-coercion bug"):
        run_backtest([strat], _df(), initial_capital=100000.0,
                     options={"slippage_model_bps": _ExplodingFloat()})
