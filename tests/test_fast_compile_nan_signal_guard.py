import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def make_multi_symbol_df() -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=5, freq="D")
    rows = []
    for symbol, base in [("AAA", 10.0), ("BBB", 20.0)]:
        for i, date in enumerate(dates):
            close = base + float(i)
            rows.append((date, symbol, close - 0.1, close + 0.2, close - 0.2, close, 1000))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide")
@pytest.mark.filterwarnings("ignore:divide by zero encountered in divide")
@pytest.mark.parametrize("expr", ["(C-C)/(C-C)", "C/(C-C)"])
@pytest.mark.parametrize("selector_mode", ["global", "sequential"])
def test_nonfinite_entry_setup_does_not_create_entries(expr: str, selector_mode: str) -> None:
    df = make_multi_symbol_df()
    strategy = AdvancedStrategy(
        name="nan_signal",
        side="long",
        entry_setup=expr,
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )

    result = run_backtest_advanced_fast(
        strategy,
        df,
        initial_capital=1000.0,
        options={
            "use_arrays_multi": True,
            "allocator_mode": "realtest",
            "selector_mode": selector_mode,
        },
    )

    assert result["trades"] == []
