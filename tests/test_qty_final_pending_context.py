from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run_pending_qty_final(
    *, qty_final: str, close: np.ndarray, low: np.ndarray, entry: np.ndarray,
    allow_missing_bar: bool | None = None,
):
    strategy = AdvancedStrategy(
        name="qty_final_pending",
        side="long",
        max_positions=2,
        qty_type="shares",
        quantity=1,
        entry_setup="entry",
        entry_limit="C - 1",
        qty_final=qty_final,
        entry_time="intraday",
        exit_rule="False",
        allow_missing_bar=allow_missing_bar,
    )
    matrices = {
        "O": close.copy(),
        "H": close + 2.0,
        "L": low,
        "C": close,
        "V": np.full_like(close, 1_000.0),
        "entry": entry,
        "is_in_universe": np.ones_like(entry, dtype=bool),
    }
    results = {}
    for mode in ("creation_time",):
        options = {
            "use_prev_bar_for_entries": True,
            "timeframe": "1d",
            "working_orders_mode": mode,
            "entry_order_days": 3,
            "qty_round_step": 0,
            "liquidate_on_end": False,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
        }
        portfolio = compile_portfolio(
            [strategy], matrices, options=options, initial_capital=100_000.0
        )
        results[mode] = run_simulation(portfolio, options=options)
    return results


def test_pending_qty_final_receives_strategy_period_counts_at_its_mode_event():
    close = np.asarray(
        [
            [100.0, 200.0],
            [100.0, 200.0],
            [100.0, 250.0],
            [100.0, 200.0],
            [100.0, 200.0],
        ]
    )
    low = close.copy()
    low[2, 0] = 98.0  # First order fills and increments StrategyEntries.
    low[2, 1] = 250.0  # Second order rests at its 199 limit.
    low[3, 1] = 198.0  # The pending order fills on the next bar.
    entry = np.zeros_like(close, dtype=bool)
    entry[1, 0] = True
    entry[1, 1] = True

    results = _run_pending_qty_final(
        qty_final="10 + 5 * StrategyEntries",
        close=close,
        low=low,
        entry=entry,
    )

    # Creation-time sizing freezes before either same-bar candidate commits.
    assert results["creation_time"].entry_bar_idx[0, 1] == 3
    assert results["creation_time"].shares[0, 1] == pytest.approx(10.0)


def test_pending_qty_final_keeps_original_setup_row_context():
    close = np.asarray([[100.0], [200.0], [300.0], [200.0]])
    low = close.copy()
    low[1, 0] = 200.0  # The source-row 99 limit does not fill at creation.
    low[2, 0] = 98.0  # It fills as a pending order one bar later.
    entry = np.asarray([[True], [False], [False], [False]])

    results = _run_pending_qty_final(
        qty_final="C / 10",
        close=close,
        low=low,
        entry=entry,
        allow_missing_bar=True,
    )

    for mode, state in results.items():
        assert state.entry_bar_idx[0, 0] == 2, mode
        assert state.shares[0, 0] == pytest.approx(10.0), mode
