"""Fixed same-host performance fixture for Photon-native category caps."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc

import numpy as np

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("default", "category"), required=True)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--symbols", type=int, default=12)
    parser.add_argument("--strategies", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 5:
        raise SystemExit("category-cap benchmarks require at least five repetitions")

    d, n = args.rows, args.symbols
    close = 100.0 + np.arange(d, dtype=np.float64)[:, None] * 0.01
    close = np.broadcast_to(close, (d, n)).copy()
    entry = np.zeros((d, n), dtype=np.bool_)
    entry[::20, :] = True
    matrices = {
        "O": close.copy(),
        "H": close + 1.0,
        "L": close - 1.0,
        "C": close,
        "entry": entry,
        "score": np.broadcast_to(np.arange(n, 0, -1), (d, n)).astype(np.float64),
        "category_value": np.broadcast_to(np.arange(n) % 4 - 2, (d, n)).astype(np.float64),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
    }
    strategies = []
    for index in range(args.strategies):
        kwargs = {}
        if args.scenario == "category":
            kwargs = {"category": "category_value", "max_same_cat": 2}
        strategies.append(
            AdvancedStrategy(
                name=f"s{index}", side="long", entry_setup="entry",
                exit_rule="bars_held >= 5", setup_score="score",
                max_positions=n, qty_type="shares", quantity=1.0, **kwargs,
            )
        )
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000_000.0,
    )

    def run_once():
        return run_simulation(
            portfolio,
            selector_mode="global",
            options={"allow_multi_strategy_same_symbol": True},
        )

    run_once()
    elapsed = []
    result = None
    for _ in range(args.repetitions):
        started = time.perf_counter()
        result = run_once()
        elapsed.append(time.perf_counter() - started)
    tracemalloc.start()
    run_once()
    peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    category_matrices = portfolio.category_values_packed
    payload = {
        "scenario": args.scenario,
        "runtime_median_seconds": statistics.median(elapsed),
        "runs": len(elapsed),
        "rows": d,
        "symbols": n,
        "strategies": len(strategies),
        "peak_bytes": peak_bytes,
        "category_unique_matrices": 0 if category_matrices is None else int(category_matrices.shape[0]),
        "category_matrix_bytes": 0 if category_matrices is None else int(category_matrices.nbytes),
        "category_state_bytes": 0 if result.entry_category is None else int(result.entry_category.nbytes),
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
