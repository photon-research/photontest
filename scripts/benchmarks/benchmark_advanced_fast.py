"""
Simple benchmark harness for engine_advanced_fast.

Usage:
    python scripts/benchmarks/benchmark_advanced_fast.py --symbols 50 --days 1260 --strategies 2 --mode single
    python scripts/benchmarks/benchmark_advanced_fast.py --symbols 100 --days 1260 --strategies 3 --mode multi
"""
import argparse
import time
import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def make_synth_df(n_symbols: int, n_days: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    rows = []
    for s in range(n_symbols):
        sym = f"S{s:03d}"
        price = 100.0 + np.cumsum(rng.normal(0, 0.2, size=n_days))
        high = price + rng.uniform(0.0, 0.5, size=n_days)
        low = price - rng.uniform(0.0, 0.5, size=n_days)
        openp = price + rng.normal(0, 0.1, size=n_days)
        high = np.maximum(high, openp)
        low = np.minimum(low, openp)
        vol = rng.integers(1000, 5000, size=n_days)
        for i, d in enumerate(dates):
            rows.append((d, sym, openp[i], high[i], low[i], price[i], vol[i]))
    df = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
    return df


def build_strategies(n: int) -> list[AdvancedStrategy]:
    result = []
    for i in range(n):
        s = AdvancedStrategy(
            name=f"strat_{i}",
            side="long",
            entry_setup="C > C[1]",
            exit_rule="C < C[1]",
            max_positions=5,
            qty_type="percent",
            quantity=0.1,
        )
        result.append(s)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=50)
    ap.add_argument("--days", type=int, default=1260)
    ap.add_argument("--strategies", type=int, default=2)
    ap.add_argument("--mode", choices=["single", "multi"], default="single")
    args = ap.parse_args()

    df = make_synth_df(args.symbols, args.days)
    strategies = build_strategies(args.strategies)

    t0 = time.perf_counter()
    if args.mode == "single":
        results = [run_backtest_advanced_fast(s, df, options={"use_arrays_single": True}) for s in strategies]
    else:
        results = run_backtest_advanced_fast(strategies, df, options={"use_arrays_multi": True})
    dt = time.perf_counter() - t0

    print(f"Ran mode={args.mode} strategies={args.strategies} symbols={args.symbols} days={args.days} in {dt:.3f}s")
    for r in (results if isinstance(results, list) else [results]):
        print(f" - {r['strategy_name']}: final_equity={r['final_equity']:.2f}")


if __name__ == "__main__":
    main()

