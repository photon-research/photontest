import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _make_df():
    dates = pd.date_range("2021-01-01", periods=4, freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for s in symbols:
        for i, d in enumerate(dates):
            c = 100.0 + i
            rows.append((d, s, c, c, c, c, 1000.0))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()


def test_full_rt_compatibility_does_not_change_default_without_flag():
    df = _make_df()
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="C > 0", exit_rule="bars_held >= 99", setup_score="1", max_positions=1, qty_type="percent", quantity=1.0, max_setups=1)
    s2 = AdvancedStrategy(name="s2", side="long", entry_setup="C > 0", exit_rule="bars_held >= 99", setup_score="1", max_positions=1, qty_type="percent", quantity=1.0, max_setups=1)
    res = run_backtest_advanced_fast([s1, s2], df, initial_capital=100000.0, options={"use_arrays_multi": True, "allocator_mode": "realtest", "return_portfolio": True})
    port = next(r for r in res if r["strategy_name"] == "PORTFOLIO")
    assert "allocator_debug" not in port  # not enabled by default


