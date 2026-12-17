"""Runnable portfolio-context example using deterministic synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from copy import copy

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine import run_backtest


def main() -> None:
    bars, symbols = 8, ["AAA", "BBB", "SPY"]
    close = np.asarray(
        [[100 + row, 80 + 0.5 * row, 400 + 2 * row] for row in range(bars)],
        dtype=np.float64,
    )
    matrices = {
        "O": close.copy(), "H": close.copy(), "L": close.copy(), "C": close,
        "V": np.full_like(close, 1_000_000.0),
        "is_in_universe": np.ones_like(close, dtype=np.bool_),
        "leader_signal": np.asarray([[False] * 3] * 3 + [[True, False, False]] + [[False] * 3] * 4),
        "follower_signal": np.asarray(
            [[False] * 3] * 4 + [[False, True, False]] + [[False] * 3] * 3
        ),
    }
    leader = AdvancedStrategy(
        name="Leader", side="long", entry_setup="leader_signal", exit_rule="False",
        setup_score="Correl(C, Extern(SPY, C), 3)[1]", max_positions=1,
        qty_type="shares", quantity=1,
    )
    follower = AdvancedStrategy(
        name="Follower", side="long", entry_setup="follower_signal", exit_rule="False",
        # Static score is supported but does not reproduce SetupSum's running-count ordering.
        setup_score="1",
        setup_skip="Extern(@Leaders, PositionSum(1)) == 0",
        entry_skip="OrderSum(1) > 1",
        max_positions=1, qty_type="shares", quantity=1,
    )
    options = {
        "use_prev_bar_for_entries": False,
        "rt_selection_mode": "turns",
        "stats_groups": {"Leaders": {"members": ["Leader"]}},
        "allow_multi_strategy_same_symbol": True,
        "liquidate_on_end": False,
    }
    rows = []
    for bar in range(bars):
        for symbol_index, symbol in enumerate(symbols):
            rows.append({
                "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=bar),
                "symbol": symbol,
                **{name: values[bar, symbol_index] for name, values in matrices.items()},
            })
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    results = run_backtest(
        [leader, follower], frame, 100_000.0,
        {**options, "engine": "photon", "allocator_mode": "realtest"},
    )
    context_leader = copy(leader)
    context_leader.setup_score = "1"
    context_portfolio = compile_portfolio(
        [context_leader, follower], matrices, options=options,
        initial_capital=100_000.0, symbols=symbols,
    )
    context_state = run_simulation(
        context_portfolio, selector_mode="realtest", options=options
    )

    # A second compact run proves that yesterday's working order occupies capacity but is
    # absent from today's OrderSum: both limit orders survive as pending.
    working = matrices.copy()
    working["working_signal"] = np.asarray(
        [[True, False, False], [False, True, False]] + [[False] * 3] * 6
    )
    working["limit_px"] = np.full_like(close, 50.0)
    order_state = AdvancedStrategy(
        name="OrderState", side="long", entry_setup="working_signal", exit_rule="False",
        entry_limit="limit_px", setup_score="1", setup_skip="OrderSum(1) > 0",
        max_positions=3, max_per_turn=1, qty_type="shares", quantity=1,
    )
    working_options = {
        **options,
        "entry_order_days": 20, "stats_groups": {},
    }
    working_portfolio = compile_portfolio(
        [order_state], working, options=working_options,
        initial_capital=100_000.0, symbols=symbols,
    )
    working_state = run_simulation(
        working_portfolio, selector_mode="realtest", options=working_options
    )

    strategy_results = [row for row in results if row["strategy_name"] != "PORTFOLIO"]
    portfolio_result = next(row for row in results if row["strategy_name"] == "PORTFOLIO")
    print("open_positions", int(np.count_nonzero(context_state.active)))
    print("scoped_follower_positions", int(np.count_nonzero(context_state.active[1])))
    print("carried_pending_orders", int(np.count_nonzero(working_state.pend_entry)))
    print("trade_count", sum(len(row["trades"]) for row in strategy_results))
    print("final_equity", round(float(portfolio_result["final_equity"]), 2))


if __name__ == "__main__":
    main()
