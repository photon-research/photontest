"""8a: in a shared-cash multi-strategy run with fee_model 'commission', each strategy row's
headline curve (equity_curve / final_equity) is net of its own fees, and the strategy rows
sum to the account (PORTFOLIO) curve. Before, the rows showed the gross attribution column
and only the PORTFOLIO row paid the fees. Python loop, Numba core and Rust core."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

CORES = [{"bar_core": "off"}, {"bar_core": "auto"}, {"core": "rust"}]


def _frame() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=12)
    rows = []
    for symbol, base in (("AAA", 100.0), ("BBB", 50.0)):
        for i, day in enumerate(dates):
            price = base + i
            rows.append({"date": day, "symbol": symbol, "O": price, "H": price + 1,
                         "L": price - 1, "C": price + 0.5, "V": 1e6})
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _strategy(name: str, setup: str) -> AdvancedStrategy:
    return AdvancedStrategy(name=name, side="long", entry_setup=setup,
                            exit_rule="BarsHeld >= 3", max_positions=1, qty_type="shares",
                            quantity=100)


@pytest.mark.parametrize("core", CORES)
def test_strategy_rows_include_their_own_commissions(core):
    if core.get("core") == "rust":
        pytest.importorskip("photon_rust_core")
    options = {"fee_model": "commission", "commission_rate": 50.0, "commission_fixed": 2.0,
               "liquidate_on_end": True, **core}
    # A trades AAA (above 100), B trades BBB (below 62)
    rows = run_backtest([_strategy("A", "C > 80"), _strategy("B", "C < 80")], _frame(), 100_000.0, options)
    account = next(row for row in rows if row["strategy_name"] == "PORTFOLIO")
    if core.get("core") == "rust":
        assert account["core_path"] == "rust" and not account.get("core_fallback"), account.get("core_fallback")
    strategies = [row for row in rows if row["strategy_name"] in ("A", "B")]
    assert len(strategies) == 2
    total = np.zeros(len(account["equity_curve"]))
    for row in strategies:
        trades = row["trades"]
        fees = sum(t["entry_commission"] + t["exit_commission"] for t in trades)
        assert trades and fees > 0.0
        net = row["initial_capital"] + sum(t["pnl"] for t in trades)  # trade pnl is net of fees
        assert row["final_equity"] == pytest.approx(net)
        assert row["equity_curve"][-1] == pytest.approx(net)
        assert row["equity_curve"] == pytest.approx(row["equity_curve_alloc_net"])
        # the gross attribution column stays available, fees left out
        assert row["equity_curve_alloc"][-1] == pytest.approx(net + fees)
        total += np.asarray(row["equity_curve"], dtype=float)
    assert not [row for row in rows if row["strategy_name"] == "UNALLOCATED_CASH"]
    np.testing.assert_allclose(total, account["equity_curve"], rtol=0, atol=1e-6)
