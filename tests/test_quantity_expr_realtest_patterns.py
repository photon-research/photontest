import pytest
import pandas as pd
import numpy as np

from photontest import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*allocator_mode=.*deprecated.*:DeprecationWarning"
)


def _simple_single_symbol_df(price: float = 100.0, periods: int = 3) -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=periods, freq="D")
    rows = []
    for d in dates:
        rows.append((d, "AAA", price, price, price, price, 1000.0))
    df = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"]).sort_index()
    return df


def test_quantity_expr_realtest_rounded_sizing():
    df = _simple_single_symbol_df(price=100.0, periods=3)

    # Use two identical dynamic strategies so that the fast engine takes
    # the multi-strategy path where quantity_expr is evaluated.
    s1 = AdvancedStrategy(
        name="QExpr8_A",
        side="long",
        entry_setup="C >= 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
        quantity_expr="size_factor * 24 / (100 * round(8 * slot_factor, 0))",
    )
    s2 = AdvancedStrategy(
        name="QExpr8_B",
        side="long",
        entry_setup="C >= 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
        quantity_expr="size_factor * 24 / (100 * round(8 * slot_factor, 0))",
    )

    opts = {
        "use_arrays_multi": True,
        "shared_cash": True,
        "allow_multi_strategy_same_symbol": True,
        "allocator_mode": "realtest",
        "max_net_exposure": float("inf"),
        "max_gross_exposure": float("inf"),
        "risk_multipliers": {
            "size_factor": 1.0,
            "slot_factor": 1.0,
        },
    }

    initial_capital = 100000.0
    res = run_backtest_advanced_fast(
        [s1, s2],
        df,
        initial_capital=initial_capital,
        options=opts,
    )
    trades = res[0]["trades"]
    assert trades, "Expected at least one trade"
    first = trades[0]
    # Per-slot percentage: size_factor * 24 / round(8 * slot_factor, 0).
    # with size_factor=1, slot_factor=1, C=100, S.Alloc=100000:
    # position_value = 0.03 * 100000 = 3000 -> shares = 30.
    expected_shares = 30.0
    assert abs(first["shares"] - expected_shares) < 1e-6


def test_quantity_expr_realtest_rounded_sizing_with_multiplier():
    df = _simple_single_symbol_df(price=100.0, periods=3)

    s1 = AdvancedStrategy(
        name="QExpr8x2_A",
        side="long",
        entry_setup="C >= 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
        quantity_expr="size_factor * 24 / (100 * round(8 * slot_factor, 0))",
    )
    s2 = AdvancedStrategy(
        name="QExpr8x2_B",
        side="long",
        entry_setup="C >= 0",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
        quantity_expr="size_factor * 24 / round(8 * slot_factor, 0)",
    )

    opts = {
        "use_arrays_multi": True,
        "shared_cash": True,
        "allow_multi_strategy_same_symbol": True,
        "allocator_mode": "realtest",
        "max_net_exposure": float("inf"),
        "max_gross_exposure": float("inf"),
        "risk_multipliers": {
            "size_factor": 2.0,
            "slot_factor": 1.0,
        },
    }

    initial_capital = 100000.0
    res = run_backtest_advanced_fast(
        [s1, s2],
        df,
        initial_capital=initial_capital,
        options=opts,
    )
    trades = res[0]["trades"]
    assert trades, "Expected at least one trade"
    first = trades[0]
    # size_factor=2 doubles the effective percent to 6% -> 60 shares.
    expected_shares = 60.0
    assert abs(first["shares"] - expected_shares) < 1e-6
