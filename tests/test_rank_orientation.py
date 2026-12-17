"""Focused #rank coverage for Bug 35's corrected integer-rank contract.

The tests cover orientation through the public engine path and exact tie,
partial-NaN, and all-NaN rows through the rank helper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.library import rank_row
from photontest.engine.run import run_backtest


def _frame() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    rows = []
    # Constant per-symbol closes: A=10 < B=20 < C=30, so #rank(C) is 3/2/1 every bar.
    for date in dates:
        for symbol, close in (("A", 10.0), ("B", 20.0), ("CC", 30.0)):
            rows.append(
                {"date": date, "symbol": symbol, "O": close, "H": close + 1,
                 "L": close - 1, "C": close, "V": 1000.0}
            )
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("mode", ["default", "realtest"])
def test_rank_is_integer_one_is_highest(mode: str) -> None:
    df = _frame()
    strat = AdvancedStrategy(
        name="rk", side="long", entry_setup="#rank(C) == 1",
        exit_rule="bars_held >= 1", max_positions=3, qty_type="shares", quantity=1.0,
    )
    result = run_backtest(strat, df, 100_000.0, {"rt_rank_mode": mode})
    symbols = {t["symbol"] for t in result["trades"]}
    assert symbols == {"CC"}, f"rank 1 must be the HIGHEST value; traded {symbols}"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("default", [3.0, 1.5, 1.5, 4.0]),
        ("realtest", [3.0, 1.0, 2.0, 4.0]),
    ],
)
def test_rank_ties_pin_each_mode_policy(mode: str, expected: list[float]) -> None:
    actual = rank_row([10.0, 20.0, 20.0, 5.0], mode=mode, symbols=["z", "a", "b", "d"])
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("mode", ["default", "realtest"])
def test_rank_partial_nan_rows_keep_finite_ranks_contiguous(mode: str) -> None:
    actual = rank_row([np.nan, 30.0, 10.0, 20.0], mode=mode, symbols=["a", "b", "c", "d"])
    assert np.isnan(actual[0])
    np.testing.assert_array_equal(actual[1:], [1.0, 3.0, 2.0])


@pytest.mark.parametrize("mode", ["default", "realtest"])
def test_rank_all_nan_warmup_row_stays_nan(mode: str) -> None:
    actual = rank_row([np.nan, np.nan, np.nan], mode=mode, symbols=["a", "b", "c"])
    assert np.isnan(actual).all()


def test_rank_never_below_one_so_percentile_thresholds_are_wrong() -> None:
    """The V1 percentile idiom (#rank < 0.5) must never match - this is what made
    Bug 35's example exit unreachable."""
    df = _frame()
    strat = AdvancedStrategy(
        name="rk", side="long", entry_setup="#rank(C) < 0.5",
        exit_rule="bars_held >= 1", max_positions=3, qty_type="shares", quantity=1.0,
    )
    result = run_backtest(strat, df, 100_000.0, {})
    assert result["trades"] == []
