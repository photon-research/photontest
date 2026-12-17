"""The Rust core computes a strategy's static entry formulas (SetupScore, quantity, EntryScore) on every symbol the
strategy may trade, also on one without any setup: a data error there stops the run."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")


def _frame(flat_bar):
    """Six hourly symbols near 100 and a 10-bar symbol near 1 (never `C > 10`); with `flat_bar` its fifth bar has
    H == L, which Rescale(C, L, H, ...) refuses."""
    dates = pd.date_range("2025-01-06", periods=48, freq="h", tz="UTC")
    parts = []
    for n in range(6):
        close = 100.0 + n + np.arange(48) * 0.1
        parts.append(pd.DataFrame({"O": close, "H": close * 1.01, "L": close * 0.99, "C": close, "V": 1e6},
                                  index=pd.MultiIndex.from_product([dates, [f"S{n}"]], names=["date", "symbol"])))
    close = 1.0 + np.arange(10) * 0.01
    high, low = close * 1.01, close * 0.99
    if flat_bar:
        high[4] = low[4] = close[4]
    parts.append(pd.DataFrame({"O": close, "H": high, "L": low, "C": close, "V": 1e6},
                              index=pd.MultiIndex.from_product([dates[:10], ["TINY"]], names=["date", "symbol"])))
    frame = pd.concat(parts).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


@pytest.mark.parametrize("field", ["setup_score", "quantity_expr", "entry_score"])
def test_entry_formula_error_on_a_symbol_without_setup_stops_the_run(field):
    strategy = AdvancedStrategy(name="entry_formula", side="long", entry_setup="C > 10", exit_rule="BarsHeld >= 2",
                                qty_type="percent", quantity=0.1, max_positions=3,
                                **{field: "Rescale(C, L, H, 0.05, 0.1, 1)"})
    result = run_backtest(strategy, _frame(flat_bar=False), 100_000, {"core": "rust_only"})
    assert result["core_path"] == "rust" and len(result["trades"]) > 0
    with pytest.raises(RustFallbackRefused, match="Rescale requires distinct source bounds"):
        run_backtest(strategy, _frame(flat_bar=True), 100_000, {"core": "rust_only"})
