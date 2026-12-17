"""A symbol Extern over a function of a computed series runs on both cores."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _frame():
    dates = pd.bdate_range("2024-01-02", periods=70)
    rng = np.random.default_rng(5)
    rows = []
    for symbol in ("SPY", "QQQ"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, len(dates))))
        spread = rng.uniform(0.002, 0.03, len(dates))
        rows.append(pd.DataFrame({"O": close, "H": close * (1 + spread), "L": close * (1 - spread), "C": close, "V": 1e6},
                                 index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(rows).sort_index()


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_extern_reads_a_percent_rank_of_a_formula(core):
    strategy = AdvancedStrategy(name="wide", side="long", symbols=["QQQ"], entry_setup="SpyWide", entry_time="next_open",
                                exit_rule="BarsHeld >= 1", max_positions=1, qty_type="shares", quantity=1)
    library = {"WideRange": "PercentRank((Highest(H, 5) - Lowest(L, 5)) / C, 20) > 50",
               "SpyWide": "Extern($SPY, WideRange)"}
    result = run_backtest(strategy, _frame(), 100_000.0, {"core": core, "library": library})
    row = result if isinstance(result, dict) else result[0]
    assert row.get("core_path", "python") == ("rust" if core == "rust_only" else "python")
    # Ten of the first bars have no 20-bar rank yet, and the rule then fires on some bars and not others.
    entries = [int(trade["entry_date"]) for trade in row["trades"]]
    assert entries and min(entries) >= 20 and len(entries) < 50


def test_both_cores_take_the_same_extern_entries():
    def entries(core):
        strategy = AdvancedStrategy(name="wide", side="long", symbols=["QQQ"], entry_setup="SpyWide",
                                    entry_time="next_open", exit_rule="BarsHeld >= 1", max_positions=1,
                                    qty_type="shares", quantity=1)
        library = {"WideRange": "PercentRank((Highest(H, 5) - Lowest(L, 5)) / C, 20) > 50",
                   "SpyWide": "Extern($SPY, WideRange)"}
        result = run_backtest(strategy, _frame(), 100_000.0, {"core": core, "library": library})
        return [int(trade["entry_date"]) for trade in (result if isinstance(result, dict) else result[0])["trades"]]
    assert entries("python") == entries("rust_only")
